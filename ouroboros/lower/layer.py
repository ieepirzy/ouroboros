"""What every lowering of a layer needs: sums that neurons share, each neuron's own sum, and modules around both.

A lowering decides what one neuron is (parallel.py, serial.py). `lower_layer` puts the neurons of a layer together,
in one module each or all in one.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Literal

from xdsl.dialects import comb, hw, seq
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, IntegerType, StringAttr, SymbolRefAttr
from xdsl.ir import Attribute, Block, Operation, Region, SSAValue

from ouroboros.lower.sharing import BLOCK, SharedLayer
from ouroboros.lower.tree import CELL_CARRY, CELL_SUM, Columns, full_adder
from ouroboros.lower.triples import LIMITS, Goal, Input, Use, share_adders

IN = hw.DirectionAttr(hw.Direction.INPUT)
OUT = hw.DirectionAttr(hw.Direction.OUTPUT)

Hierarchy = Literal["neuron", "flat"]
Adders = Literal["tree", "cells", "word"]
Neuron = Callable[..., SSAValue]  # (builder, signals, neuron number, *controls) -> its output

# What the buffers and long wires to many neurons add to a shared full-adder cell's delay, in the units of tree.py.
TO_MANY = 5


def neuron_module_name(name: str, layer: int, neuron: int) -> str:
    return f"{name}_l{layer}_n{neuron}"


def shared_module_name(name: str, layer: int) -> str:
    return f"{name}_l{layer}_shared"


def full_adder_name(name: str) -> str:
    return f"{name}_fa"


class Builder:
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

    def resize(self, value: SSAValue, width: int, to: int) -> SSAValue:
        """A two's-complement value of `width` bits in `to` bits: its sign repeated, or its top cut off."""
        if to <= width:
            return value if to == width else self.extract(value, 0, to)
        return self.concat([self.extract(value, width - 1, 1)] * (to - width) + [value], to)

    def shift_in(self, value: SSAValue, width: int, bit: SSAValue) -> SSAValue:
        """`value` shifted down by one, with `bit` on top."""
        return self.concat([bit, self.extract(value, 1, width - 1)], width) if width > 1 else bit

    def add(self, terms: list[SSAValue], width: int) -> SSAValue:
        return terms[0] if len(terms) == 1 else self.emit(comb.AddOp(terms, IntegerType(width)))

    def full_adder_cell(self, module: str, x: SSAValue, y: SSAValue, z: SSAValue) -> tuple[SSAValue, SSAValue]:
        """(inverted carry, inverted sum) of three bits, as an instance of `module`."""
        inputs, outputs = [("a", x), ("b", y), ("c", z)], [("cn", IntegerType(1)), ("sn", IntegerType(1))]
        inst = hw.InstanceOp("fa", SymbolRefAttr(module), inputs, outputs)
        self.ops.append(inst)
        return inst.outputs[0], inst.outputs[1]

    def register(self, clock: SSAValue, width: int) -> seq.CompRegOp:
        """A register without a reset. What it stores may depend on it, so set `operands[0]` later."""
        register = seq.CompRegOp(self.const(0, width), clock)
        self.ops.append(register)
        return register

    def pack(self, values: list[SSAValue], each: int) -> SSAValue:
        """One bus with values[i] at bits [i*each +: each]."""
        return self.concat(list(reversed(values)), each * len(values))


def module_ports(ins: list[tuple[str, int | Attribute]], *outs: tuple[str, int]) -> tuple[hw.ModuleType, Block]:
    """A module's type and its empty body. A port is given by its name and its width, or its type."""
    types = [IntegerType(w) if isinstance(w, int) else w for _, w in ins]
    ports = [hw.ModulePort(StringAttr(n), kind, IN) for (n, _), kind in zip(ins, types, strict=True)]
    ports += [hw.ModulePort(StringAttr(n), IntegerType(w), OUT) for n, w in outs]
    block = Block(arg_types=types)
    for arg, (n, _) in zip(block.args, ins, strict=True):
        arg.name_hint = n
    return hw.ModuleType(ArrayAttr(ports)), block


@dataclass(frozen=True)
class LayerPlan:
    """What the neurons of one layer have in common, and each one's constant and width.

    Neuron i adds `constants[i]` to the sum of its inputs. The total fits `widths[i]` bits, two's complement.
    """

    sums: SharedLayer
    act_bits: int  # of an input, as the sums see it
    out_width: int  # of a neuron's output
    adders: Adders
    cell: str  # module to use for full adders if adders is "cells"
    share_adders: Goal | None  # what to share full adders for, if at all
    constants: tuple[int, ...]
    widths: tuple[int, ...]

    @property
    def fan_in(self) -> int:
        return self.sums.inputs

    @cached_property
    def bits(self) -> "Bits":
        return Bits(self)


class Bits:
    """The bits each neuron of a layer adds up, after full adders that several neurons need were taken out.

    Every bit of every signal is a wire. The shared full adders' outputs are more wires, numbered after them.
    Some of those outputs exist only inverted, because that is how the cell gives them or because more of the
    adder's inputs were at hand that way.
    """

    def __init__(self, plan: LayerPlan) -> None:
        signals = plan.sums.signals
        self.wires = [(j, n) for j, signal in enumerate(signals) for n in range(signal.width)]
        number = {wire: k for k, wire in enumerate(self.wires)}
        rows: list[list[Use]] = []
        self.constants: list[int] = []
        for i, row in enumerate(plan.sums.rows):
            constant, width = plan.constants[i], plan.widths[i]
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
        if plan.share_adders is not None:
            block: list[int] = []
            for j, signal in enumerate(signals):
                block.append(j // BLOCK if signal.parts is None else block[signal.parts[0]])
            shared = share_adders(rows, [block[j] for j, _ in self.wires], plan.share_adders)
            rows, self.adders = shared.rows, shared.adders
        else:
            self.adders = ()
        self.rows = rows
        self.ready = [signals[j].ready for j, _ in self.wires]
        self.inverted = [False] * len(self.wires)  # whether the wire carries the inverse of its bit
        for adder in self.adders:
            ready = max(self.ready[wire] for wire, _ in adder)
            if plan.adders == "cells":
                self.ready += [ready + CELL_SUM + TO_MANY, ready + CELL_CARRY + TO_MANY]
            else:
                self.ready += [ready + 2] * 2
            self.inverted += [self.adds_inverses(adder) != (plan.adders == "cells")] * 2

    def adds_inverses(self, adder: tuple[Input, Input, Input]) -> bool:
        """Whether to feed a full adder the inverses of its three bits: if that is what most of the wires carry."""
        return sum(self.inverted[wire] != inverted for wire, inverted in adder) >= 2


class Signals:
    """The signals of a layer as seen from one module. Each is read once, on demand.

    `read` gives a whole signal, `read_output` one output of a shared full adder, by its wire number.
    """

    def __init__(
        self,
        b: Builder,
        plan: LayerPlan,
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


def word_sum(b: Builder, signals: Signals, plan: LayerPlan, i: int) -> SSAValue:
    """Neuron i's sum as a wide addition minus a wide addition.

    Arithmetic is modulo 2**width, which is exact because the final sum is known to fit.
    """
    bias, width = plan.constants[i], plan.widths[i]
    plus: list[SSAValue] = []
    minus: list[SSAValue] = []
    for j, shift, sign in plan.sums.rows[i]:
        same, opposite = (plus, minus) if sign > 0 else (minus, plus)
        signal = plan.sums.signals[j]
        magnitude = signal.width - 1 if signal.signed else signal.width
        if magnitude:
            same.append(signals.word(j, 0, magnitude, shift, width))
        if signal.signed and shift + magnitude < width:
            # The top bit counts negatively. Moving it to the other side avoids extending it.
            opposite.append(signals.word(j, magnitude, 1, shift + magnitude, width))
    if bias > 0:
        plus.append(b.const(bias, width))
    elif bias < 0:
        minus.append(b.const(-bias, width))
    pos = b.add(plus, width) if plus else b.const(0, width)
    return b.emit(comb.SubOp(pos, b.add(minus, width), IntegerType(width))) if minus else pos


def tree_sum(
    b: Builder, signals: Signals, plan: LayerPlan, i: int, more: Sequence[tuple[SSAValue, bool]] = ()
) -> SSAValue:
    """Neuron i's sum as an explicit adder tree. Exact modulo 2**width, like `word_sum`.

    `more` is one more number to add, from its lowest bit up: each bit and whether to take its inverse.
    """
    bits = plan.bits
    cell = partial(b.full_adder_cell, plan.cell) if plan.adders == "cells" else None
    columns = Columns(b, plan.widths[i], bits.constants[i], cell)
    for wire, column, inverted in bits.rows[i]:
        columns.add_bit(signals.wire(wire), column, inverted != bits.inverted[wire], bits.ready[wire])
    for column, (bit, inverted) in enumerate(more):
        columns.add_bit(bit, column, inverted)
    return columns.sum()


def _shared_adders(b: Builder, plan: LayerPlan, values: list[SSAValue]) -> dict[int, SSAValue]:
    """The outputs of the layer's shared full adders, by wire number. `values` are its signals."""
    bits, outputs = plan.bits, {}
    signals = Signals(b, plan, values.__getitem__, outputs.__getitem__)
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


def _shared_sums(b: Builder, sums: SharedLayer, inputs: list[SSAValue]) -> list[SSAValue]:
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


def clamp(b: Builder, acc: SSAValue, width: int, shift: int, out_bits: int) -> SSAValue:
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


def _inputs(b: Builder, bus: SSAValue, plan: LayerPlan) -> list[SSAValue]:
    return [b.extract(bus, j * plan.act_bits, plan.act_bits) for j in range(plan.fan_in)]


class SharedBus:
    """Where each shared sum and each shared full adder's output that some neuron reads sits on the layer's t bus."""

    def __init__(self, plan: LayerPlan) -> None:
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


def full_adder_module(name: str) -> hw.HWModuleOp:
    module_type, block = module_ports([("a", 1), ("b", 1), ("c", 1)], ("cn", 1), ("sn", 1))
    b = Builder()
    inverted = [b.emit(comb.XorOp([v, b.const(1, 1)], IntegerType(1))) for v in full_adder(b, *block.args)]
    block.add_ops([*b.ops, hw.OutputOp(inverted)])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def _shared_module(name: str, plan: LayerPlan, t: SharedBus) -> hw.HWModuleOp:
    module_type, block = module_ports([("a", plan.act_bits * plan.fan_in)], ("t", t.width))
    b = Builder()
    values = _shared_sums(b, plan.sums, _inputs(b, block.args[0], plan))
    parts = [values[j] for j in t.offset]
    if t.output_offset:
        outputs = _shared_adders(b, plan, values)
        parts += [outputs[k] for k in t.output_offset]
    bus = b.concat(parts[::-1], t.width)
    block.add_ops([*b.ops, hw.OutputOp([bus])])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def _neuron_module(
    name: str, plan: LayerPlan, i: int, t: SharedBus, controls: list[tuple[str, SSAValue]], neuron: Neuron
) -> hw.HWModuleOp:
    ins = [("a", plan.act_bits * plan.fan_in)] + ([("t", t.width)] if t.width else [])
    module_type, block = module_ports([*ins, *((port, value.type) for port, value in controls)], ("q", plan.out_width))
    b = Builder()

    def read(signal: int) -> SSAValue:
        # Only the signals this neuron adds up are read; the rest of each bus is left unconnected inside.
        if signal < plan.fan_in:
            return b.extract(block.args[0], signal * plan.act_bits, plan.act_bits)
        return b.extract(block.args[1], t.offset[signal], plan.sums.signals[signal].width)

    def read_output(wire: int) -> SSAValue:
        return b.extract(block.args[1], t.output_offset[wire], 1)

    q = neuron(b, Signals(b, plan, read, read_output), i, *block.args[len(ins) :])
    block.add_ops([*b.ops, hw.OutputOp([q])])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def lower_layer(
    b: Builder,
    name: str,
    k: int,
    plan: LayerPlan,
    bus: SSAValue,
    controls: list[tuple[str, SSAValue]],
    neuron: Neuron,
    hierarchy: Hierarchy,
) -> tuple[SSAValue, list[hw.HWModuleOp]]:
    """Build layer k in `b`: its outputs side by side, and the modules it needs.

    `neuron(b, signals, i, *controls)` builds the output of neuron i. `controls` are the wires all of them get.
    """
    neurons = range(len(plan.sums.rows))
    if hierarchy == "flat":
        values = _shared_sums(b, plan.sums, _inputs(b, bus, plan))
        outputs = _shared_adders(b, plan, values) if plan.share_adders is not None else {}
        signals = Signals(b, plan, values.__getitem__, outputs.__getitem__)  # read by every neuron of the layer
        return b.pack([neuron(b, signals, i, *(v for _, v in controls)) for i in neurons], plan.out_width), []
    t = SharedBus(plan)
    ins, children = [("a", bus)], []
    if t.width:
        child = shared_module_name(name, k)
        children.append(_shared_module(child, plan, t))
        inst = hw.InstanceOp(f"l{k}_shared", SymbolRefAttr(child), ins, [("t", IntegerType(t.width))])
        b.ops.append(inst)
        ins = [*ins, ("t", inst.outputs[0])]
    outs = []
    for i in neurons:
        child = neuron_module_name(name, k, i)
        children.append(_neuron_module(child, plan, i, t, controls, neuron))
        inst = hw.InstanceOp(
            f"l{k}_n{i}", SymbolRefAttr(child), [*ins, *controls], [("q", IntegerType(plan.out_width))]
        )
        b.ops.append(inst)
        outs.append(inst.outputs[0])
    return b.pack(outs, plan.out_width), children


def check_options(hierarchy: str, adders: str, share_adders: str | None) -> None:
    if hierarchy not in ("neuron", "flat"):
        raise ValueError(f"unknown hierarchy {hierarchy!r}")
    if adders not in ("tree", "cells", "word"):
        raise ValueError(f"unknown adders {adders!r}")
    if share_adders not in (None, *LIMITS):
        raise ValueError(f"unknown goal for share_adders {share_adders!r}")
    if share_adders is not None and adders == "word":
        raise ValueError('share_adders needs full adders to share: use adders="tree" or "cells"')
