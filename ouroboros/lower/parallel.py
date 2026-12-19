"""Fully parallel lowering of a quantized MLP: every weight is its own wiring and adder inputs.

Each neuron is one sum. A weight contributes one shifted copy of its input per canonical-signed-digit
term, added if the term is positive and subtracted if negative. There are no multipliers. Shifts are
wiring: each input's shifted copies are built once per layer and shared by all neurons.

Ports of the generated module `name`:
    x  input,  in_bits * inputs wide.     Input j occupies bits [j*in_bits +: in_bits].
    y  output, out_width * outputs wide.  Output i occupies bits [i*out_width +: out_width], signed,
       where out_width is the last layer's accumulator width.
"""

from xdsl.dialects import comb, hw
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, IntegerType, ModuleOp, StringAttr
from xdsl.ir import Block, Operation, Region, SSAValue

from ouroboros.golden.mlp import QuantizedMLP
from ouroboros.lower.csd import csd

IN = hw.DirectionAttr(hw.Direction.INPUT)
OUT = hw.DirectionAttr(hw.Direction.OUTPUT)


def port_widths(model: QuantizedMLP) -> tuple[int, int]:
    """(width of x, width of y) for the module `lower_parallel` generates."""
    widths = model.accumulator_widths()
    return model.in_bits * model.layers[0].weights.shape[1], widths[-1] * model.layers[-1].weights.shape[0]


class _Builder:
    def __init__(self) -> None:
        self.ops: list[Operation] = []

    def emit(self, op: Operation) -> SSAValue:
        self.ops.append(op)
        return op.results[0]

    def const(self, value: int, width: int) -> SSAValue:
        return self.emit(hw.ConstantOp(value % (1 << width), width))

    def extract(self, value: SSAValue, low: int, width: int) -> SSAValue:
        return self.emit(comb.ExtractOp(value, IntegerAttr(low, 32), IntegerType(width)))

    def concat(self, parts: list[SSAValue], width: int) -> SSAValue:
        return self.emit(comb.ConcatOp(parts, IntegerType(width)))

    def add(self, terms: list[SSAValue], width: int) -> SSAValue:
        return terms[0] if len(terms) == 1 else self.emit(comb.AddOp(terms, IntegerType(width)))


def _layer_sums(b: _Builder, acts: list[SSAValue], act_bits: int, layer, width: int) -> list[SSAValue]:
    """Exact accumulators of one layer, each `width` bits, two's complement."""
    max_shift = max((s for w in layer.weights.ravel().tolist() for s, _ in csd(abs(int(w)))), default=0)
    # shifted[j][s] is input j, zero-extended to `width` bits and shifted left by s. Built on demand, shared.
    shifted: list[dict[int, SSAValue]] = [{} for _ in acts]
    pads = {n: b.const(0, n) for n in range(1, width + 1) if n in {width - act_bits} | set(range(1, max_shift + 1))}

    def term(j: int, s: int) -> SSAValue:
        if s not in shifted[j]:
            if 0 not in shifted[j]:
                pad = width - act_bits
                shifted[j][0] = b.concat([pads[pad], acts[j]], width) if pad else acts[j]
            if s:
                # Arithmetic is modulo 2**width, which is exact because the final sum is known to fit.
                kept = b.extract(shifted[j][0], 0, width - s)
                shifted[j][s] = b.concat([kept, pads[s]], width)
        return shifted[j][s]

    sums = []
    for weights, bias in zip(layer.weights.tolist(), layer.bias.tolist(), strict=True):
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
        acc = b.emit(comb.SubOp(pos, b.add(minus, width), IntegerType(width))) if minus else pos
        sums.append(acc)
    return sums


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


def lower_parallel(model: QuantizedMLP, name: str = "mlp") -> ModuleOp:
    """Lower a quantized MLP to one flat combinational `hw.module`."""
    x_width, y_width = port_widths(model)
    widths = model.accumulator_widths()
    block = Block(arg_types=[IntegerType(x_width)])
    block.args[0].name_hint = "x"
    b = _Builder()
    n_in = model.layers[0].weights.shape[1]
    acts = [b.extract(block.args[0], j * model.in_bits, model.in_bits) for j in range(n_in)]
    for k, layer in enumerate(model.layers):
        sums = _layer_sums(b, acts, model.layer_in_bits(k), layer, widths[k])
        if k == len(model.layers) - 1:
            y = b.concat(list(reversed(sums)), y_width) if len(sums) > 1 else sums[0]
            break
        acts = [_relu_requantize(b, acc, widths[k], layer.shift, layer.out_bits) for acc in sums]
    block.add_ops([*b.ops, hw.OutputOp([y])])
    ports = [
        hw.ModulePort(StringAttr("x"), IntegerType(x_width), IN),
        hw.ModulePort(StringAttr("y"), IntegerType(y_width), OUT),
    ]
    module = ModuleOp([hw.HWModuleOp(StringAttr(name), hw.ModuleType(ArrayAttr(ports)), Region(block))])
    module.verify()
    return module
