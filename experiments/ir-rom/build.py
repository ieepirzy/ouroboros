"""A ROM as a black box: an extern module instantiated from xDSL, plus the logic around it.

The design computes a 64-term dot product, one term per clock:
    acc <= acc + rom[count] * x;  count <= count + 1
The ROM has no body in the IR. Its contents live in a side file (weights.hex) and its
behaviour comes from whatever implements the module `rom64x8` downstream: a simulation
model here, a hard macro in a real flow.
"""
import sys

from xdsl.dialects import comb, hw, seq
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, IntegerType, ModuleOp, StringAttr, SymbolRefAttr
from xdsl.ir import Block, Region
from xdsl.printer import Printer

i1, i6, i8, i24 = IntegerType(1), IntegerType(6), IntegerType(8), IntegerType(24)
IN, OUT = hw.DirectionAttr(hw.Direction.INPUT), hw.DirectionAttr(hw.Direction.OUTPUT)


def ports(ins, outs):
    return hw.ModuleType(ArrayAttr([hw.ModulePort(StringAttr(n), t, IN) for n, t in ins]
                                   + [hw.ModulePort(StringAttr(n), t, OUT) for n, t in outs]))


rom = hw.HWModuleExternOp(StringAttr("rom64x8"), ports([("addr", i6)], [("data", i8)]))

ins = [("clk", seq.clock), ("rst", i1), ("x", i8)]
block = Block(arg_types=[t for _, t in ins])
for arg, (n, _) in zip(block.args, ins):
    arg.name_hint = n
clk, rst, x = block.args

zero6, one6, zero24, zero16 = hw.ConstantOp(0, 6), hw.ConstantOp(1, 6), hw.ConstantOp(0, 24), hw.ConstantOp(0, 16)
# Registers feed themselves, so build them on a placeholder input and connect the real one below.
count = seq.CompRegOp(zero6.result, clk, reset=(rst, zero6.result), name="count")
acc = seq.CompRegOp(zero24.result, clk, reset=(rst, zero24.result), name="acc")
inst = hw.InstanceOp("weights", SymbolRefAttr("rom64x8"), [("addr", count.data)], [("data", i8)])
sign = comb.ExtractOp(inst.outputs[0], IntegerAttr(7, 32), i1)
sign16 = comb.ReplicateOp(sign.result, IntegerType(16))
w24 = comb.ConcatOp([sign16.result, inst.outputs[0]], i24)   # sign-extended weight
x24 = comb.ConcatOp([zero16.result, x], i24)                 # zero-extended activation
prod = comb.MulOp([w24.result, x24.result], i24)
acc_next = comb.AddOp([acc.data, prod.result], i24)
count_next = comb.AddOp([count.data, one6.result], i6)
count.operands[0] = count_next.result
acc.operands[0] = acc_next.result

block.add_ops([zero6, one6, zero24, zero16, count, acc, inst, sign, sign16, w24, x24, prod, acc_next, count_next,
               hw.OutputOp([acc.data, count.data])])
top = hw.HWModuleOp(StringAttr("dot64"), ports(ins, [("acc", i24), ("count", i6)]), Region(block))

m = ModuleOp([rom, top])
m.verify()
Printer(stream=sys.stdout).print_op(m)
print()
