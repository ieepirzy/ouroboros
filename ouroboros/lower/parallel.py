"""Fully parallel lowering of a quantized MLP: every weight is its own wiring and adder inputs.

Each neuron is one sum. A weight contributes one shifted copy of its input per canonical-signed-digit
term, added if the term is positive and subtracted if negative. There are no multipliers. Shifts are
wiring, so they cost no gates.

Ports of the generated top module `name`:
    x  input,  in_bits * inputs wide.     Input j occupies bits [j*in_bits +: in_bits].
    y  output, out_width * outputs wide.  Output i occupies bits [i*out_width +: out_width], signed,
       where out_width is the last layer's accumulator width.

Two shapes of the same logic:
    hierarchy="neuron"  One module per neuron, `{name}_l{layer}_n{neuron}`, with ports
                        a (the whole layer input, packed like x) and q (that neuron's output: the
                        requantized activation, or the accumulator in the last layer). The top
                        module only instantiates and wires them. Synthesis and layout tools can then
                        work on one neuron at a time.
    hierarchy="flat"    Everything in one module.
"""

from collections.abc import Mapping
from typing import Literal

from xdsl.dialects import comb, hw
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, IntegerType, ModuleOp, StringAttr, SymbolRefAttr
from xdsl.ir import Block, Operation, Region, SSAValue

from ouroboros.golden.mlp import Layer, QuantizedMLP
from ouroboros.lower.csd import csd

IN = hw.DirectionAttr(hw.Direction.INPUT)
OUT = hw.DirectionAttr(hw.Direction.OUTPUT)

Hierarchy = Literal["neuron", "flat"]


def port_widths(model: QuantizedMLP) -> tuple[int, int]:
    """(width of x, width of y) for the top module `lower_parallel` generates."""
    widths = model.accumulator_widths()
    return model.in_bits * model.layers[0].weights.shape[1], widths[-1] * model.layers[-1].weights.shape[0]


def neuron_module_name(name: str, layer: int, neuron: int) -> str:
    return f"{name}_l{layer}_n{neuron}"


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

    def pack(self, values: list[SSAValue], each: int) -> SSAValue:
        """One bus with values[i] at bits [i*each +: each]."""
        return self.concat(list(reversed(values)), each * len(values))


def _module(name: str, ins: list[tuple[str, int]], out: tuple[str, int]) -> tuple[hw.ModuleType, Block]:
    ports = [hw.ModulePort(StringAttr(n), IntegerType(w), IN) for n, w in ins]
    ports.append(hw.ModulePort(StringAttr(out[0]), IntegerType(out[1]), OUT))
    block = Block(arg_types=[IntegerType(w) for _, w in ins])
    for arg, (n, _) in zip(block.args, ins, strict=True):
        arg.name_hint = n
    return hw.ModuleType(ArrayAttr(ports)), block


class _Shifted:
    """Activations zero-extended to `width` bits and shifted left. Each copy is built once, on demand."""

    def __init__(self, b: _Builder, acts: Mapping[int, SSAValue] | list[SSAValue], act_bits: int, width: int) -> None:
        self.b, self.acts, self.act_bits, self.width = b, acts, act_bits, width
        self.built: dict[tuple[int, int], SSAValue] = {}

    def __call__(self, j: int, s: int) -> SSAValue:
        b, width = self.b, self.width
        if (j, 0) not in self.built:
            pad = width - self.act_bits
            self.built[j, 0] = b.concat([b.const(0, pad), self.acts[j]], width) if pad else self.acts[j]
        if (j, s) not in self.built:
            # Arithmetic is modulo 2**width, which is exact because the final sum is known to fit.
            kept = b.extract(self.built[j, 0], 0, width - s)
            self.built[j, s] = b.concat([kept, b.const(0, s)], width)
        return self.built[j, s]


def _neuron_sum(b: _Builder, term: _Shifted, weights: list[int], bias: int, width: int) -> SSAValue:
    """The exact accumulator of one neuron, `width` bits, two's complement."""
    plus: list[SSAValue] = []
    minus: list[SSAValue] = []
    for j, w in enumerate(weights):
        for s, sign in csd(abs(w)):
            (plus if (sign > 0) == (w > 0) else minus).append(term(j, s))
    if bias > 0:
        plus.append(b.const(bias, width))
    elif bias < 0:
        minus.append(b.const(-bias, width))
    pos = b.add(plus, width) if plus else b.const(0, width)
    return b.emit(comb.SubOp(pos, b.add(minus, width), IntegerType(width))) if minus else pos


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


def _neuron(b: _Builder, term: _Shifted, layer: Layer, i: int, width: int, last: bool) -> SSAValue:
    """Neuron i of a layer: its accumulator in the last layer, its requantized activation otherwise."""
    acc = _neuron_sum(b, term, layer.weights[i].tolist(), int(layer.bias[i]), width)
    return acc if last else _relu_requantize(b, acc, width, layer.shift, layer.out_bits)


def _neuron_module(name: str, layer: Layer, i: int, act_bits: int, width: int, last: bool) -> hw.HWModuleOp:
    fan_in = layer.weights.shape[1]
    out_width = width if last else layer.out_bits
    module_type, block = _module(name, [("a", act_bits * fan_in)], ("q", out_width))
    b = _Builder()
    # Only inputs with a nonzero weight are read; the rest of the bus is left unconnected inside.
    acts = {
        j: b.extract(block.args[0], j * act_bits, act_bits) for j, w in enumerate(layer.weights[i].tolist()) if w != 0
    }
    q = _neuron(b, _Shifted(b, acts, act_bits, width), layer, i, width, last)
    block.add_ops([*b.ops, hw.OutputOp([q])])
    return hw.HWModuleOp(StringAttr(name), module_type, Region(block))


def lower_parallel(model: QuantizedMLP, name: str = "mlp", hierarchy: Hierarchy = "neuron") -> ModuleOp:
    """Lower a quantized MLP to combinational `hw` modules. The top module is called `name`."""
    if hierarchy not in ("neuron", "flat"):
        raise ValueError(f"unknown hierarchy {hierarchy!r}")
    x_width, y_width = port_widths(model)
    widths = model.accumulator_widths()
    module_type, block = _module(name, [("x", x_width)], ("y", y_width))
    b = _Builder()
    neuron_modules: list[hw.HWModuleOp] = []
    bus = block.args[0]
    for k, layer in enumerate(model.layers):
        last = k == len(model.layers) - 1
        act_bits, width = model.layer_in_bits(k), widths[k]
        neurons, fan_in = layer.weights.shape
        out_width = width if last else layer.out_bits
        if hierarchy == "flat":
            acts = [b.extract(bus, j * act_bits, act_bits) for j in range(fan_in)]
            term = _Shifted(b, acts, act_bits, width)  # shared by every neuron of the layer
            outs = [_neuron(b, term, layer, i, width, last) for i in range(neurons)]
        else:
            outs = []
            for i in range(neurons):
                child = neuron_module_name(name, k, i)
                neuron_modules.append(_neuron_module(child, layer, i, act_bits, width, last))
                inst = hw.InstanceOp(f"l{k}_n{i}", SymbolRefAttr(child), [("a", bus)], [("q", IntegerType(out_width))])
                b.ops.append(inst)
                outs.append(inst.outputs[0])
        bus = b.pack(outs, out_width)
    block.add_ops([*b.ops, hw.OutputOp([bus])])
    top = hw.HWModuleOp(StringAttr(name), module_type, Region(block))
    module = ModuleOp([*neuron_modules, top])
    module.verify()
    return module
