"""Fully parallel lowering of a quantized MLP: every weight is its own wiring and adder inputs.

Each neuron is one sum. A weight contributes one shifted copy of its input per canonical-signed-digit
term, added if the term is positive and subtracted if negative. There are no multipliers. Shifts are
wiring, so they cost no gates.

Three options decide what the adders look like. None changes what is computed.
    share_levels=2      Sums that several neurons of a layer need are computed once (sharing.py), nested at
                        most this deep. More levels save area and cost speed. 0 shares nothing, None sets
                        no limit.
    share_adders=True   Full adders that several neurons need are built once as well (triples.py). This is what
                        saves on one-bit activations, where shared sums of two save nothing. On wide ones
                        it finds little that share_levels=2 has left. Not for adders="word".
    adders="tree"       Each neuron's sum is laid out here as full adders, bit by bit (tree.py).
    adders="cells"      The same trees, with every full adder an instance of one module, `{name}_fa`, whose
                        outputs are inverted. For libraries whose full-adder cell works that way, such as
                        ASAP7: synthesis replaces the module by the cell. Without that it gains nothing.
    adders="word"       Each neuron's sum is one wide `comb.add`, and the synthesis tool arranges it. Meant
                        for targets with their own fast adders, such as FPGA carry chains, and as a reference.

Ports of the generated top module `name`:
    x  input,  in_bits * inputs wide.     Input j occupies bits [j*in_bits +: in_bits].
    y  output, out_width * outputs wide.  Output i occupies bits [i*out_width +: out_width], signed,
       where out_width is the last layer's accumulator width.

Two shapes of the same logic:
    hierarchy="neuron"  One module per neuron, `{name}_l{layer}_n{neuron}`, with ports
                        a (the whole layer input, packed like x) and q (that neuron's output: the
                        requantized activation, or the accumulator in the last layer). The top
                        module only instantiates and wires them. Synthesis and layout tools can then
                        work on one neuron at a time. Shared sums get a module of their own per layer,
                        `{name}_l{layer}_shared`, with ports a and t: t holds the shared sums that neurons
                        read, side by side, and is a second input of every neuron of that layer.
    hierarchy="flat"    Everything in one module.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Literal

import numpy as np
from xdsl.dialects import comb, hw
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, IntegerType, ModuleOp, StringAttr, SymbolRefAttr
from xdsl.ir import Block, Operation, Region, SSAValue

from ouroboros.golden.mlp import Layer, QuantizedMLP
from ouroboros.golden.numerics import accumulator_range, signed_width
from ouroboros.lower.sharing import BLOCK, SharedLayer, share
from ouroboros.lower.tree import Columns, full_adder
from ouroboros.lower.triples import Input, Use, share_adders

IN = hw.DirectionAttr(hw.Direction.INPUT)
OUT = hw.DirectionAttr(hw.Direction.OUTPUT)

Hierarchy = Literal["neuron", "flat"]
Adders = Literal["tree", "cells", "word"]


def port_widths(model: QuantizedMLP) -> tuple[int, int]:
    """(width of x, width of y) for the top module `lower_parallel` generates."""
    widths = model.accumulator_widths()
    return model.in_bits * model.layers[0].weights.shape[1], widths[-1] * model.layers[-1].weights.shape[0]


def neuron_module_name(name: str, layer: int, neuron: int) -> str:
    return f"{name}_l{layer}_n{neuron}"


def shared_module_name(name: str, layer: int) -> str:
    return f"{name}_l{layer}_shared"


def full_adder_name(name: str) -> str:
    return f"{name}_fa"


class _Builder:
    def __init__(self) -> None:
        self.ops: list[Operation] = []
        self._consts: dict[tuple[int, int], SSAValue] = {}

    def emit(self, op: Operation) -> SSAValue:
        self.ops.append(op)
        return op.results[0]

    def const(self, value: int, width: int) -> SSAValue:
        key = (value % (1 << width), width)
        if key not in self._consts:
            self._consts[key] = self.emit(hw.ConstantOp(key[0], width))
        return self._consts[key]

    def extract(self, value: SSAValue, low: int, width: int) -> SSAValue:
        return self.emit(comb.ExtractOp(value, IntegerAttr(low, 32), IntegerType(width)))

    def concat(self, parts: list[SSAValue], width: int) -> SSAValue:
        return parts[0] if len(parts) == 1 else self.emit(comb.ConcatOp(parts, IntegerType(width)))

    def add(self, terms: list[SSAValue], width: int) -> SSAValue:
        return terms[0] if len(terms) == 1 else self.emit(comb.AddOp(terms, IntegerType(width)))

    def full_adder_cell(self, module: str, x: SSAValue, y: SSAValue, z: SSAValue) -> tuple[SSAValue, SSAValue]:
        """(inverted carry, inverted sum) of three bits, as an instance of `module`."""
        inputs, outputs = [("a", x), ("b", y), ("c", z)], [("cn", IntegerType(1)), ("sn", IntegerType(1))]
        inst = hw.InstanceOp("fa", SymbolRefAttr(module), inputs, outputs)
        self.ops.append(inst)
        return inst.outputs[0], inst.outputs[1]

    def pack(self, values: list[SSAValue], each: int) -> SSAValue:
        """One bus with values[i] at bits [i*each +: each]."""
        return self.concat(list(reversed(values)), each * len(values))


def _module(ins: list[tuple[str, int]], *outs: tuple[str, int]) -> tuple[hw.ModuleType, Block]:
    ports = [hw.ModulePort(StringAttr(n), IntegerType(w), IN) for n, w in ins]
    ports += [hw.ModulePort(StringAttr(n), IntegerType(w), OUT) for n, w in outs]
    block = Block(arg_types=[IntegerType(w) for _, w in ins])
    for arg, (n, _) in zip(block.args, ins, strict=True):
        arg.name_hint = n
    return hw.ModuleType(ArrayAttr(ports)), block


@dataclass(frozen=True)
class _LayerPlan:
    """Everything about one layer that its neurons have in common."""

    layer: Layer
    sums: SharedLayer
    act_bits: int
    width: int  # of the accumulator the numerics specification defines for this layer
    last: bool
    adders: Adders
    cell: str  # module to use for full adders if adders is "cells"
    share_adders: bool

    @property
    def fan_in(self) -> int:
        return self.sums.inputs

    @property
    def out_width(self) -> int:
        return self.width if self.last else self.layer.out_bits

    def constant_and_width(self, i: int) -> tuple[int, int]:
        """What neuron i adds to its inputs' sum, and the bits that hold the total."""
        bias = int(self.layer.bias[i])
        if self.last:
            return bias, self.width
        # The specification rounds after ReLU: (max(acc, 0) + half) >> shift. Adding half before ReLU gives the
        # same integer, since a negative acc plus half is below 2**shift. So half joins the bias, and the second
        # adder is gone. The accumulator is internal here, so it can be as narrow as this neuron allows.
        constant = bias + (1 << self.layer.shift >> 1)
        reach = accumulator_range(self.layer.weights[i : i + 1], np.array([constant]), self.act_bits)
        return constant, signed_width(*reach)

    @cached_property
    def bits(self) -> "_Bits":
        return _Bits(self)


class _Bits:
    """The bits each neuron of a layer adds up, after full adders that several neurons need were taken out.

    Every bit of every signal is a wire. The shared full adders' outputs are more wires, numbered after them.
    Some of those outputs exist only inverted, because that is how the cell gives them or because more of the
    adder's inputs were at hand that way.
    """

    def __init__(self, plan: _LayerPlan) -> None:
        signals = plan.sums.signals
        self.wires = [(j, n) for j, signal in enumerate(signals) for n in range(signal.width)]
        number = {wire: k for k, wire in enumerate(self.wires)}
        rows: list[list[Use]] = []
        self.constants: list[int] = []
        for i, row in enumerate(plan.sums.rows):
            constant, width = plan.constant_and_width(i)
            uses = []
            for j, shift, sign in row:
                signal = signals[j]
                for n in range(min(signal.width, width - shift)):
                    counts_negative = signal.signed and n == signal.width - 1
                    inverted = (sign < 0) != counts_negative
                    constant -= inverted << (shift + n)  # subtracting d is adding 1 - d, and subtracting 1
                    uses.append((number[j, n], shift + n, inverted))
            rows.append(uses)
            self.constants.append(constant)
        if plan.share_adders:
            block: list[int] = []
            for j, signal in enumerate(signals):
                block.append(j // BLOCK if signal.parts is None else block[signal.parts[0]])
            shared = share_adders(rows, [block[j] for j, _ in self.wires])
            rows, self.adders = shared.rows, shared.adders
        else:
            self.adders = ()
        self.rows = rows
        self.ready = [signals[j].ready for j, _ in self.wires]
        self.inverted = [False] * len(self.wires)  # whether the wire carries the inverse of its bit
        for adder in self.adders:
            self.ready += [max(self.ready[wire] for wire, _ in adder) + 2] * 2
            self.inverted += [self.adds_inverses(adder) != (plan.adders == "cells")] * 2

    def adds_inverses(self, adder: tuple[Input, Input, Input]) -> bool:
        """Whether to feed a full adder the inverses of its three bits: if that is what most of the wires carry."""
        return sum(self.inverted[wire] != inverted for wire, inverted in adder) >= 2


class _Signals:
    """The signals of a layer as seen from one module. Each is read once, on demand.

    `read` gives a whole signal, `read_output` one output of a shared full adder, by its wire number.
    """

    def __init__(
        self,
        b: _Builder,
        plan: _LayerPlan,
        read: Callable[[int], SSAValue],
        read_output: Callable[[int], SSAValue],
    ) -> None:
        self.b, self.plan, self.sums, self.read, self.read_output = b, plan, plan.sums, read, read_output
        self.values: dict[int, SSAValue] = {}
        self.outputs: dict[int, SSAValue] = {}
        self.bits: dict[tuple[int, int], SSAValue] = {}
        self.words: dict[tuple[int, int, int, int], SSAValue] = {}

    def value(self, i: int) -> SSAValue:
        if i not in self.values:
            self.values[i] = self.read(i)
        return self.values[i]

    def bit(self, i: int, n: int) -> SSAValue:
        if (i, n) not in self.bits:
            whole = self.sums.signals[i].width == 1
            self.bits[i, n] = self.value(i) if whole else self.b.extract(self.value(i), n, 1)
        return self.bits[i, n]

    def wire(self, k: int) -> SSAValue:
        """Wire k of `plan.bits`."""
        wires = self.plan.bits.wires
        if k < len(wires):
            return self.bit(*wires[k])
        if k not in self.outputs:
            self.outputs[k] = self.read_output(k)
        return self.outputs[k]

    def word(self, i: int, low: int, bits: int, at: int, width: int) -> SSAValue:
        """Bits [low +: bits] of signal i, moved to bit `at` of a word that is otherwise zero, cut to `width`."""
        key = (i, low, at, width)
        if key not in self.words:
            b, kept = self.b, min(bits, width - at)
            value = self.value(i)
            parts = [value if kept == self.sums.signals[i].width else b.extract(value, low, kept)]
            if at + kept < width:
                parts.insert(0, b.const(0, width - at - kept))
            if at:
                parts.append(b.const(0, at))
            self.words[key] = b.concat(parts, width)
        return self.words[key]


def _word_sum(b: _Builder, signals: _Signals, row: tuple[tuple[int, int, int], ...], bias: int, width: int) -> SSAValue:
    """One neuron's sum as a wide addition minus a wide addition.

    Arithmetic is modulo 2**width, which is exact because the final sum is known to fit.
    """
    plus: list[SSAValue] = []
    minus: list[SSAValue] = []
    for i, shift, sign in row:
        same, opposite = (plus, minus) if sign > 0 else (minus, plus)
        signal = signals.sums.signals[i]
        magnitude = signal.width - 1 if signal.signed else signal.width
        if magnitude:
            same.append(signals.word(i, 0, magnitude, shift, width))
        if signal.signed and shift + magnitude < width:
            # The top bit counts negatively. Moving it to the other side avoids extending it.
            opposite.append(signals.word(i, magnitude, 1, shift + magnitude, width))
    if bias > 0:
        plus.append(b.const(bias, width))
    elif bias < 0:
        minus.append(b.const(-bias, width))
    pos = b.add(plus, width) if plus else b.const(0, width)
    return b.emit(comb.SubOp(pos, b.add(minus, width), IntegerType(width))) if minus else pos


def _tree_sum(b: _Builder, signals: _Signals, plan: _LayerPlan, i: int, width: int) -> SSAValue:
    """Neuron i's sum as an explicit adder tree. Exact modulo 2**width, like `_word_sum`."""
    bits = plan.bits
    cell = partial(b.full_adder_cell, plan.cell) if plan.adders == "cells" else None
    columns = Columns(b, width, bits.constants[i], cell)
    for wire, column, inverted in bits.rows[i]:
        columns.add_bit(signals.wire(wire), column, inverted != bits.inverted[wire], bits.ready[wire])
    return columns.sum()


def _shared_adders(b: _Builder, plan: _LayerPlan, values: list[SSAValue]) -> dict[int, SSAValue]:
    """The outputs of the layer's shared full adders, by wire number. `values` are its signals."""
    bits, outputs = plan.bits, {}
    signals = _Signals(b, plan, values.__getitem__, outputs.__getitem__)
    inverse: dict[int, SSAValue] = {}
    for n, adder in enumerate(bits.adders):
        adds_inverses = bits.adds_inverses(adder)
        inputs = []
        for wire, inverted in sorted(adder, key=lambda use: bits.ready[use[0]]):  # the last input is the fastest
            value = signals.wire(wire)
            if (bits.inverted[wire] != inverted) != adds_inverses:
                if wire not in inverse:
                    inverse[wire] = b.emit(comb.XorOp([value, b.const(1, 1)], IntegerType(1)))
                value = inverse[wire]
            inputs.append(value)
        add = partial(b.full_adder_cell, plan.cell) if plan.adders == "cells" else partial(full_adder, b)
        carry, total = add(*inputs)
        first = len(bits.wires) + 2 * n
        outputs[first], outputs[first + 1] = total, carry
    return outputs


def _shared_sums(b: _Builder, sums: SharedLayer, inputs: list[SSAValue]) -> list[SSAValue]:
    """The value of every signal of the layer: the inputs as given, then each shared sum at its own width."""
    values = list(inputs)

    def fit(i: int, width: int) -> SSAValue:
        """Signal i as a `width`-bit word: sign-extended, zero-extended or cut."""
        signal = sums.signals[i]
        extra = width - signal.width
        if extra <= 0:
            return values[i] if extra == 0 else b.extract(values[i], 0, width)
        if signal.signed:
            return b.concat([b.extract(values[i], signal.width - 1, 1)] * extra + [values[i]], width)
        return b.concat([b.const(0, extra), values[i]], width)

    for signal in sums.signals[sums.inputs :]:
        first, second, shift, sign = signal.parts
        # Modulo 2**width, which is exact because `width` holds every value the sum can take.
        width = signal.width
        left, right = fit(first, width), fit(second, width - shift)
        if shift:
            right = b.concat([right, b.const(0, shift)], width)
        if sign > 0:
            values.append(b.add([left, right], width))
        else:
            values.append(b.emit(comb.SubOp(left, right, IntegerType(width))))
    return values


def _relu_requantize(b: _Builder, acc: SSAValue, width: int, shift: int, out_bits: int) -> SSAValue:
    """max(acc, 0), divided by 2**shift rounding half up, saturated to `out_bits` unsigned bits."""
    zero = b.const(0, width)
    negative = b.extract(acc, width - 1, 1)
    r = b.emit(comb.MuxOp(negative, zero, acc))
    if shift:
        r = b.emit(comb.AddOp([r, b.const(1 << (shift - 1), width)], IntegerType(width)))
    kept = width - shift  # bits of r >> shift that can be nonzero
    if kept <= out_bits:
        low = b.extract(r, shift, kept)
        return b.concat([b.const(0, out_bits - kept), low], out_bits) if kept < out_bits else low
    high = b.extract(r, shift + out_bits, kept - out_bits)
    overflow = b.emit(comb.ICmpOp(high, b.const(0, kept - out_bits), "ne"))
    return b.emit(comb.MuxOp(overflow, b.const((1 << out_bits) - 1, out_bits), b.extract(r, shift, out_bits)))


def _clamp(b: _Builder, acc: SSAValue, width: int, shift: int, out_bits: int) -> SSAValue:
    """max(acc, 0) divided by 2**shift rounding down, saturated to `out_bits` unsigned bits."""
    kept = width - 1 - shift  # bits of a non-negative acc >> shift that can be nonzero
    if kept <= 0:
        return b.const(0, out_bits)
    one_bit, word = IntegerType(1), IntegerType(out_bits)
    y = b.extract(acc, shift, min(kept, out_bits))
    if kept < out_bits:
        y = b.concat([b.const(0, out_bits - kept), y], out_bits)
    elif kept > out_bits:
        high = b.extract(acc, shift + out_bits, kept - out_bits)
        overflow = b.emit(comb.ICmpOp(high, b.const(0, kept - out_bits), "ne"))
        y = b.emit(comb.OrOp([y, b.concat([overflow] * out_bits, out_bits)], word))
    positive = b.emit(comb.XorOp([b.extract(acc, width - 1, 1), b.const(1, 1)], one_bit))
    return b.emit(comb.AndOp([y, b.concat([positive] * out_bits, out_bits)], word))


def _neuron(b: _Builder, signals: _Signals, plan: _LayerPlan, i: int) -> SSAValue:
    """Neuron i of a layer: its accumulator in the last layer, its requantized activation otherwise."""
    layer = plan.layer
    if plan.adders == "word":
        acc = _word_sum(b, signals, plan.sums.rows[i], int(layer.bias[i]), plan.width)
        return acc if plan.last else _relu_requantize(b, acc, plan.width, layer.shift, layer.out_bits)
    _, width = plan.constant_and_width(i)
    acc = _tree_sum(b, signals, plan, i, width)
    return acc if plan.last else _clamp(b, acc, width, layer.shift, layer.out_bits)


def _inputs(b: _Builder, bus: SSAValue, plan: _LayerPlan) -> list[SSAValue]:
    return [b.extract(bus, j * plan.act_bits, plan.act_bits) for j in range(plan.fan_in)]


class _SharedBus:
    """Where each shared sum and each shared full adder's output that some neuron reads sits on the layer's t bus."""

    def __init__(self, plan: _LayerPlan) -> None:
        sums = plan.sums
        if plan.adders == "word":
            read, outputs = {j for row in sums.rows for j, _, _ in row}, set()
        else:
            wires = plan.bits.wires
            used = {wire for row in plan.bits.rows for wire, _, _ in row}
            read, outputs = {wires[k][0] for k in used if k < len(wires)}, {k for k in used if k >= len(wires)}
        self.offset: dict[int, int] = {}
        self.output_offset: dict[int, int] = {}
        self.width = 0
        for j in sorted(j for j in read if j >= sums.inputs):
            self.offset[j] = self.width
            self.width += sums.signals[j].width
        for k in sorted(outputs):
            self.output_offset[k] = self.width
            self.width += 1


def _full_adder_module(name: str) -> hw.HWModuleOp:
    module_type, block = _module([("a", 1), ("b", 1), ("c", 1)], ("cn", 1), ("sn", 1))
    b = _Builder()
    inverted = [b.emit(comb.XorOp([v, b.const(1, 1)], IntegerType(1))) for v in full_adder(b, *block.args)]
    block.add_ops([*b.ops, hw.OutputOp(inverted)])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def _shared_module(name: str, plan: _LayerPlan, t: _SharedBus) -> hw.HWModuleOp:
    module_type, block = _module([("a", plan.act_bits * plan.fan_in)], ("t", t.width))
    b = _Builder()
    values = _shared_sums(b, plan.sums, _inputs(b, block.args[0], plan))
    parts = [values[j] for j in t.offset]
    if t.output_offset:
        outputs = _shared_adders(b, plan, values)
        parts += [outputs[k] for k in t.output_offset]
    bus = b.concat(parts[::-1], t.width)
    block.add_ops([*b.ops, hw.OutputOp([bus])])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def _neuron_module(name: str, plan: _LayerPlan, i: int, t: _SharedBus) -> hw.HWModuleOp:
    ins = [("a", plan.act_bits * plan.fan_in)] + ([("t", t.width)] if t.width else [])
    module_type, block = _module(ins, ("q", plan.out_width))
    b = _Builder()

    def read(signal: int) -> SSAValue:
        # Only the signals this neuron adds up are read; the rest of each bus is left unconnected inside.
        if signal < plan.fan_in:
            return b.extract(block.args[0], signal * plan.act_bits, plan.act_bits)
        return b.extract(block.args[1], t.offset[signal], plan.sums.signals[signal].width)

    def read_output(wire: int) -> SSAValue:
        return b.extract(block.args[1], t.output_offset[wire], 1)

    q = _neuron(b, _Signals(b, plan, read, read_output), plan, i)
    block.add_ops([*b.ops, hw.OutputOp([q])])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def lower_parallel(
    model: QuantizedMLP,
    name: str = "mlp",
    hierarchy: Hierarchy = "neuron",
    share_levels: int | None = 2,
    adders: Adders = "tree",
    share_adders: bool = False,
) -> ModuleOp:
    """Lower a quantized MLP to combinational `hw` modules. The top module is called `name`."""
    if hierarchy not in ("neuron", "flat"):
        raise ValueError(f"unknown hierarchy {hierarchy!r}")
    if adders not in ("tree", "cells", "word"):
        raise ValueError(f"unknown adders {adders!r}")
    if share_adders and adders == "word":
        raise ValueError('share_adders needs full adders to share: use adders="tree" or "cells"')
    x_width, y_width = port_widths(model)
    widths = model.accumulator_widths()
    module_type, block = _module([("x", x_width)], ("y", y_width))
    b = _Builder()
    cell = full_adder_name(name)
    children = [_full_adder_module(cell)] if adders == "cells" else []
    bus = block.args[0]
    for k, layer in enumerate(model.layers):
        act_bits = model.layer_in_bits(k)
        sums = share(layer.weights, act_bits, share_levels)
        last = k == len(model.layers) - 1
        plan = _LayerPlan(layer, sums, act_bits, widths[k], last, adders, cell, share_adders)
        if hierarchy == "flat":
            values = _shared_sums(b, sums, _inputs(b, bus, plan))
            outputs = _shared_adders(b, plan, values) if share_adders else {}
            signals = _Signals(b, plan, values.__getitem__, outputs.__getitem__)  # read by every neuron of the layer
            outs = [_neuron(b, signals, plan, i) for i in range(len(sums.rows))]
        else:
            t = _SharedBus(plan)
            ins = [("a", bus)]
            if t.width:
                child = shared_module_name(name, k)
                children.append(_shared_module(child, plan, t))
                inst = hw.InstanceOp(f"l{k}_shared", SymbolRefAttr(child), ins, [("t", IntegerType(t.width))])
                b.ops.append(inst)
                ins = [*ins, ("t", inst.outputs[0])]
            outs = []
            for i in range(len(sums.rows)):
                child = neuron_module_name(name, k, i)
                children.append(_neuron_module(child, plan, i, t))
                inst = hw.InstanceOp(f"l{k}_n{i}", SymbolRefAttr(child), ins, [("q", IntegerType(plan.out_width))])
                b.ops.append(inst)
                outs.append(inst.outputs[0])
        bus = b.pack(outs, plan.out_width)
    block.add_ops([*b.ops, hw.OutputOp([bus])])
    top = hw.HWModuleOp(StringAttr(name), module_type, Region(block))
    module = ModuleOp([*children, top])
    module.verify()
    return module
