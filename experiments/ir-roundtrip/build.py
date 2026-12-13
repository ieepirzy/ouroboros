"""Build a tiny design in xDSL's hw/comb/seq dialects and print it as MLIR text."""
import sys
from xdsl.dialects import comb, hw, seq
from xdsl.dialects.builtin import ArrayAttr, IntegerType, ModuleOp, StringAttr, SymbolRefAttr
from xdsl.ir import Block, Region
from xdsl.printer import Printer

i8 = IntegerType(8)
IN, OUT = hw.DirectionAttr(hw.Direction.INPUT), hw.DirectionAttr(hw.Direction.OUTPUT)


def port(name, ty, d):
    return hw.ModulePort(StringAttr(name), ty, d)


def module(name, ins, outs, build):
    mtype = hw.ModuleType(ArrayAttr([port(n, t, IN) for n, t in ins] + [port(n, t, OUT) for n, t in outs]))
    block = Block(arg_types=[t for _, t in ins])
    for arg, (n, _) in zip(block.args, ins):
        arg.name_hint = n
    ops, results = build(*block.args)
    block.add_ops([*ops, hw.OutputOp(results)])
    return hw.HWModuleOp(StringAttr(name), mtype, Region(block))


def scale5(x):
    # y = 5*x as shift-and-add: (x << 2) + x. No multiplier anywhere.
    two = hw.ConstantOp(2, 8)
    shl = comb.ShlOp(x, two.result)
    add = comb.AddOp([shl.result, x], i8)
    return [two, shl, add], [add.result]


def neuron(clk, x, b):
    # y <= 5*x + b, registered on clk
    inst = hw.InstanceOp("w0", SymbolRefAttr("scale5"), [("x", x)], [("y", i8)])
    add = comb.AddOp([inst.outputs[0], b], i8)
    reg = seq.CompRegOp(add.result, clk, name="acc")
    return [inst, add, reg], [reg.data]


m = ModuleOp([
    module("scale5", [("x", i8)], [("y", i8)], scale5),
    module("neuron", [("clk", seq.clock), ("x", i8), ("b", i8)], [("y", i8)], neuron),
])
m.verify()
Printer(stream=sys.stdout, print_generic_format="--generic" in sys.argv).print_op(m)
print()
