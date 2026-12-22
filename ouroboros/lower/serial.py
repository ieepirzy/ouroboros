"""Bit-serial lowering of a quantized MLP: each clock takes one bit of every activation, the lowest first.

A layer with `B`-bit inputs computes `sum over t of 2**t * (W @ x[t])`, where `x[t]` holds bit t of every input. So one
clock needs only the logic for one-bit inputs, and `B` clocks give the exact sum. The numerics are those of the
parallel lowering, on another schedule.

**A neuron** adds the bits of this clock and its running total in one adder tree. Then it halves the total: the lowest
bit cannot change any more, so it leaves, and the rest is the running total of the next clock. The register is
therefore only as wide as one clock's sum, whatever `B` is. The bias, with the rounding offset, is the running
total that the first clock starts from.

**A hidden neuron** hands its activation to the next layer one bit per clock, from a shift register. While that empties
from the bottom, the bits that leave the running total fill it from the top. They are needed until the sum is
complete, and then the new activation takes the place of both.

**Layers form a pipeline.** Each starts when the first bit of its inputs arrives, so several inputs are under way at
once.

Ports of the generated top module `name`:
    clk    input, a clock. Every register loads on its rising edge. There is no reset: see `start`.
    start  input,  1 bit.  High in the clock that brings bit 0 of a new input. The next bits must follow in the next
           clocks. Starts are at least `interval` clocks apart. Before the first one, `start` must have been low
           for `latency` clocks.
    x      input,  1 bit per input.  Bit t of input j is on x[j] in clock t after `start`. Ignored in other clocks.
    y      output, as in the parallel lowering, but good only while `valid` is high.
    valid  output, 1 bit.  High for one clock, `latency` clocks after `start`.

The hierarchies are the same too. A neuron's module has three more ports: clk, and first and last, which are high in
the first and in the last clock of an input. Its output q is one bit of its activation, or the accumulator in the last
layer.
"""

from dataclasses import dataclass
from functools import partial

from xdsl.dialects import comb, hw, seq
from xdsl.dialects.builtin import IntegerType, ModuleOp, StringAttr
from xdsl.ir import Region, SSAValue

from ouroboros.golden.mlp import Layer, QuantizedMLP
from ouroboros.golden.numerics import signed_width
from ouroboros.lower.layer import (
    Adders,
    Builder,
    Hierarchy,
    LayerPlan,
    Signals,
    check_options,
    clamp,
    full_adder_module,
    full_adder_name,
    lower_layer,
    module_ports,
    tree_sum,
    word_sum,
)
from ouroboros.lower.sharing import Signal, unshared
from ouroboros.lower.triples import Goal


@dataclass(frozen=True)
class SerialTiming:
    interval: int  # clocks from one input to the next, at least
    latency: int  # clocks from `start` to `valid`


def serial_timing(model: QuantizedMLP) -> SerialTiming:
    bits = [model.layer_in_bits(k) for k in range(len(model.layers))]
    return SerialTiming(max(bits), sum(bits) - 1)


@dataclass(frozen=True)
class _RunningTotal:
    """The exact ranges a neuron's running total takes."""

    start: int  # before the first clock
    stored: Signal | None  # in the register, between clocks. None if one clock is all there is
    added: Signal  # what the adder tree gets: `start` or the register
    width: int  # of the sum the adder tree gives, two's complement


def _running_total(weights: list[int], start: int, clocks: int) -> _RunningTotal:
    down, up = sum(min(w, 0) for w in weights), sum(max(w, 0) for w in weights)
    lo = hi = start
    before, after = [(lo, hi)], []
    for _ in range(clocks):
        after.append((lo + down, hi + up))
        lo, hi = after[-1][0] >> 1, after[-1][1] >> 1
        before.append((lo, hi))
    before.pop()  # after the last clock nothing is stored

    def cover(ranges: list[tuple[int, int]]) -> tuple[int, int]:
        return min(lo for lo, _ in ranges), max(hi for _, hi in ranges)

    stored = Signal(*cover(before[1:])) if clocks > 1 else None
    return _RunningTotal(start, stored, Signal(*cover(before)), signed_width(*cover(after)))


def _neuron(
    b: Builder,
    signals: Signals,
    i: int,
    clock: SSAValue,
    first: SSAValue,
    last: SSAValue,
    layer: Layer,
    clocks: int,
    is_output: bool,
    totals: list[_RunningTotal],
) -> SSAValue:
    """Its accumulator, in the last clock of an input, if it is an output. Else one bit of its activation."""
    plan, running, bit = signals.plan, totals[i], IntegerType(1)
    width = plan.widths[i]
    if running.stored is None:
        more, total = [], None
    else:
        total = b.register(clock, running.stored.width)
        later = b.emit(comb.XorOp([first, b.const(1, 1)], bit))
        more = []
        for n in range(running.added.width):
            if n < running.stored.width or running.stored.signed:
                stored = b.extract(total.data, min(n, running.stored.width - 1), 1)
            else:
                stored = b.const(0, 1)
            # The starting value is known, so choosing between the two takes one gate.
            choose = comb.OrOp([stored, first], bit) if running.start >> n & 1 else comb.AndOp([stored, later], bit)
            more.append(b.emit(choose))
    if plan.adders == "word":
        acc = word_sum(b, signals, plan, i)
        if more:
            sign = more[-1] if running.added.signed else b.const(0, 1)
            acc = b.add([acc, b.concat([sign] * (width - len(more)) + more[::-1], width)], width)
    else:
        top = len(more) - 1
        acc = tree_sum(b, signals, plan, i, [(v, running.added.signed and n == top) for n, v in enumerate(more)])
    if total is not None:
        total.operands[0] = b.extract(acc, 1, running.stored.width)
    leaving = b.extract(acc, 0, 1)

    if is_output:
        # In the last clock the accumulator is this sum, above the bits that left before.
        if clocks == 1:
            return b.resize(acc, width, plan.out_width)
        left = b.register(clock, clocks - 1)
        left.operands[0] = b.shift_in(left.data, clocks - 1, leaving)
        whole = width + clocks - 1
        return b.resize(b.concat([acc, left.data], whole), whole, plan.out_width)

    # Bits below `shift` only matter for their carries. Of those above, `needed` have left when the last clock comes.
    needed = max(clocks - 1 - layer.shift, 0)
    length = max(layer.out_bits, needed)
    activation = b.register(clock, length)
    whole = b.concat([acc, b.extract(activation.data, length - needed, needed)], width + needed) if needed else acc
    new = clamp(b, whole, width + needed, max(layer.shift - (clocks - 1), 0), layer.out_bits)
    shifted = b.shift_in(activation.data, length, leaving if needed else b.const(0, 1))
    word = IntegerType(layer.out_bits)
    loaded = b.emit(comb.MuxOp(last, new, b.extract(shifted, 0, word.width.data)))
    above = length - layer.out_bits
    activation.operands[0] = b.concat([b.extract(shifted, layer.out_bits, above), loaded], length) if above else loaded
    return b.extract(activation.data, 0, 1)


def lower_serial(
    model: QuantizedMLP,
    name: str = "mlp",
    hierarchy: Hierarchy = "neuron",
    adders: Adders = "tree",
    share_adders: Goal | None = None,
) -> ModuleOp:
    """Lower a quantized MLP to a bit-serial pipeline of `hw` modules. The top module is called `name`.

    `adders` and `share_adders` are those of the parallel lowering. Shared sums of two save nothing on single bits.
    """
    check_options(hierarchy, adders, share_adders)
    fan_in = model.layers[0].weights.shape[1]
    out_width = model.accumulator_widths()[-1]
    ports = [("clk", seq.clock), ("start", 1), ("x", fan_in)]
    outputs = [("y", out_width * len(model.layers[-1].bias)), ("valid", 1)]
    module_type, block = module_ports(ports, *outputs)
    b = Builder()
    clock, start, bus = block.args
    cell = full_adder_name(name)
    children = [full_adder_module(cell)] if adders == "cells" else []
    delayed = [start]  # by 0, 1, 2, ... clocks

    def strobe(clocks: int) -> SSAValue:
        while len(delayed) <= clocks:
            register = b.register(clock, 1)
            register.operands[0] = delayed[-1]
            delayed.append(register.data)
        return delayed[clocks]

    begin = 0
    for k, layer in enumerate(model.layers):
        clocks, is_output = model.layer_in_bits(k), k == len(model.layers) - 1
        rounding = 0 if is_output else 1 << layer.shift >> 1
        totals = [
            _running_total(row, int(bias) + rounding, clocks)
            for row, bias in zip(layer.weights.tolist(), layer.bias, strict=True)
        ]
        # What a tree adds on every clock: the start if there is only one, and the weight of the total's sign bit.
        constants = tuple(
            t.start if t.stored is None else -(1 << (t.added.width - 1)) * (t.added.signed and adders != "word")
            for t in totals
        )
        widths = tuple(t.width for t in totals)
        plan = LayerPlan(
            unshared(layer.weights, 1), 1, out_width if is_output else 1, adders, cell, share_adders, constants, widths
        )
        end = begin + clocks - 1
        controls = [("clk", clock), ("first", strobe(begin)), ("last", strobe(end))]
        neuron = partial(_neuron, layer=layer, clocks=clocks, is_output=is_output, totals=totals)
        bus, modules = lower_layer(b, name, k, plan, bus, controls, neuron, hierarchy)
        children += modules
        begin = end + 1
    block.add_ops([*b.ops, hw.OutputOp([bus, strobe(end)])])
    top = hw.HWModuleOp(StringAttr(name), module_type, Region(block))
    module = ModuleOp([*children, top])
    module.verify()
    return module
