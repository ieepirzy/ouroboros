"""Fully parallel lowering of a quantized MLP: every weight is its own wiring and adder inputs.

Each neuron is one sum. A weight contributes one shifted copy of its input per canonical-signed-digit
term, added if the term is positive and subtracted if negative. There are no multipliers. Shifts are
wiring, so they cost no gates.

Three options decide what the adders look like. None changes what is computed.
    share_levels=2      Sums that several neurons of a layer need are computed once (sharing.py), nested at
                        most this deep. More levels save area and cost speed. 0 shares nothing, None sets
                        no limit.
    share_adders="area" Full adders that several neurons need are built once as well (triples.py). This is what
                        saves on one-bit activations, where shared sums of two save nothing. On wide ones
                        it finds little that share_levels=2 has left. Not for adders="word". "energy" shares
                        fewer of them, which takes a little more area and less energy.
    adders="tree"       Each neuron's sum is laid out here as full adders, bit by bit (tree.py).
    adders="cells"      The same trees down to one bit per column, with every full adder an instance of one
                        module, `{name}_fa`, whose outputs are inverted. For libraries whose full-adder cell
                        works that way, such as ASAP7: synthesis replaces the module by the cell. Without that
                        it gains nothing.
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

from functools import partial

import numpy as np
from xdsl.dialects import comb, hw
from xdsl.dialects.builtin import IntegerType, ModuleOp, StringAttr
from xdsl.ir import Region, SSAValue

from ouroboros.golden.mlp import Layer, QuantizedMLP
from ouroboros.golden.numerics import accumulator_range, signed_width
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
from ouroboros.lower.sharing import share
from ouroboros.lower.triples import Goal


def port_widths(model: QuantizedMLP) -> tuple[int, int]:
    """(width of x, width of y) for the top module `lower_parallel` generates."""
    widths = model.accumulator_widths()
    return model.in_bits * model.layers[0].weights.shape[1], widths[-1] * model.layers[-1].weights.shape[0]


def _relu_requantize(b: Builder, acc: SSAValue, width: int, shift: int, out_bits: int) -> SSAValue:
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


def _constant_and_width(layer: Layer, i: int, act_bits: int) -> tuple[int, int]:
    """What neuron i of a hidden layer adds to its inputs' sum, and the bits that hold the total."""
    # The specification rounds after ReLU: (max(acc, 0) + half) >> shift. Adding half before ReLU gives the
    # same integer, since a negative acc plus half is below 2**shift. So half joins the bias, and the second
    # adder is gone. The accumulator is internal here, so it can be as narrow as this neuron allows.
    constant = int(layer.bias[i]) + (1 << layer.shift >> 1)
    return constant, signed_width(*accumulator_range(layer.weights[i : i + 1], np.array([constant]), act_bits))


def _neuron(b: Builder, signals: Signals, i: int, layer: Layer, last: bool) -> SSAValue:
    """Its accumulator in the last layer, its requantized activation otherwise."""
    plan = signals.plan
    word = plan.adders == "word"
    acc = (word_sum if word else tree_sum)(b, signals, plan, i)
    if last:
        return acc
    return (_relu_requantize if word else clamp)(b, acc, plan.widths[i], layer.shift, layer.out_bits)


def lower_parallel(
    model: QuantizedMLP,
    name: str = "mlp",
    hierarchy: Hierarchy = "neuron",
    share_levels: int | None = 2,
    adders: Adders = "tree",
    share_adders: Goal | None = None,
) -> ModuleOp:
    """Lower a quantized MLP to combinational `hw` modules. The top module is called `name`."""
    check_options(hierarchy, adders, share_adders)
    x_width, y_width = port_widths(model)
    module_type, block = module_ports([("x", x_width)], ("y", y_width))
    b = Builder()
    cell = full_adder_name(name)
    children = [full_adder_module(cell)] if adders == "cells" else []
    bus = block.args[0]
    for k, (layer, acc_width) in enumerate(zip(model.layers, model.accumulator_widths(), strict=True)):
        act_bits, last = model.layer_in_bits(k), k == len(model.layers) - 1
        if last or adders == "word":
            sums = [(int(bias), acc_width) for bias in layer.bias]
        else:
            sums = [_constant_and_width(layer, i, act_bits) for i in range(len(layer.bias))]
        constants, widths = zip(*sums, strict=True)
        shared = share(layer.weights, act_bits, share_levels)
        out_width = acc_width if last else layer.out_bits
        plan = LayerPlan(shared, act_bits, out_width, adders, cell, share_adders, constants, widths)
        neuron = partial(_neuron, layer=layer, last=last)
        bus, modules = lower_layer(b, name, k, plan, bus, [], neuron, hierarchy)
        children += modules
    block.add_ops([*b.ops, hw.OutputOp([bus])])
    top = hw.HWModuleOp(StringAttr(name), module_type, Region(block))
    module = ModuleOp([*children, top])
    module.verify()
    return module
