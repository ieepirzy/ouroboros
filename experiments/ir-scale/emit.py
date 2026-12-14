"""Emit a fully spatial MLP with constant weights as CIRCT core dialects, built in xDSL.

Usage: emit.py OUT.mlir LAYERS SEED [--weights OUT.npz]
  LAYERS is dash-separated, e.g. 64-16-10.

Numerics are deliberately simple (this probe is about the IR path, not the arithmetic):
8-bit unsigned activations, 4-bit signed weights, exact integer sums, ReLU, then bits [SHIFT+7:SHIFT]
of the sum are kept without saturation. The last layer outputs the full-width sum.
"""
import sys
import time

import numpy as np
from xdsl.dialects import comb, hw
from xdsl.dialects.builtin import ArrayAttr, IntegerAttr, IntegerType, ModuleOp, StringAttr
from xdsl.ir import Block, Region
from xdsl.printer import Printer

ACT_BITS, SHIFT = 8, 4
IN, OUT = hw.DirectionAttr(hw.Direction.INPUT), hw.DirectionAttr(hw.Direction.OUTPUT)


def acc_width(fan_in):
    return ACT_BITS + 4 + (fan_in - 1).bit_length() + 1


def build(sizes, weights):
    ops = []

    def emit(op):
        ops.append(op)
        return op.results[0]

    in_ty = IntegerType(ACT_BITS * sizes[0])
    out_w = acc_width(sizes[-2])
    out_ty = IntegerType(out_w * sizes[-1])
    block = Block(arg_types=[in_ty])
    block.args[0].name_hint = "x"
    act_ty = IntegerType(ACT_BITS)
    acts = [emit(comb.ExtractOp(block.args[0], IntegerAttr(j * ACT_BITS, 32), act_ty)) for j in range(sizes[0])]

    for layer, w in enumerate(weights):
        n_out, n_in = w.shape
        width = acc_width(n_in)
        ty = IntegerType(width)
        pad = emit(hw.ConstantOp(0, width - ACT_BITS))
        zero = emit(hw.ConstantOp(0, width))
        consts = {int(v): emit(hw.ConstantOp(int(v) % (1 << width), width)) for v in np.unique(w) if v != 0}
        wide = [emit(comb.ConcatOp([pad, a], ty)) for a in acts]
        last = layer == len(weights) - 1
        nxt = []
        for i in range(n_out):
            terms = [emit(comb.MulOp([wide[j], consts[int(w[i, j])]], ty)) for j in range(n_in) if w[i, j] != 0]
            total = emit(comb.AddOp(terms, ty)) if terms else zero
            if last:
                nxt.append(total)
                continue
            sign = emit(comb.ExtractOp(total, IntegerAttr(width - 1, 32), IntegerType(1)))
            relu = emit(comb.MuxOp(sign, zero, total))
            nxt.append(emit(comb.ExtractOp(relu, IntegerAttr(SHIFT, 32), act_ty)))
        acts = nxt

    y = emit(comb.ConcatOp(list(reversed(acts)), out_ty))
    block.add_ops([*ops, hw.OutputOp([y])])
    mtype = hw.ModuleType(ArrayAttr([hw.ModulePort(StringAttr("x"), in_ty, IN), hw.ModulePort(StringAttr("y"), out_ty, OUT)]))
    return ModuleOp([hw.HWModuleOp(StringAttr("mlp"), mtype, Region(block))]), len(ops)


def main():
    out, sizes, seed = sys.argv[1], [int(s) for s in sys.argv[2].split("-")], int(sys.argv[3])
    rng = np.random.default_rng(seed)
    weights = [rng.integers(-8, 8, size=(sizes[k + 1], sizes[k])) for k in range(len(sizes) - 1)]
    t0 = time.perf_counter()
    module, n_ops = build(sizes, weights)
    t1 = time.perf_counter()
    module.verify()
    t2 = time.perf_counter()
    with open(out, "w") as f:
        Printer(stream=f).print_op(module)
        f.write("\n")
    t3 = time.perf_counter()
    if "--weights" in sys.argv:
        np.savez(sys.argv[sys.argv.index("--weights") + 1], *weights)
    n_w = sum(w.size for w in weights)
    print(f"weights={n_w} ops={n_ops} build_s={t1-t0:.2f} verify_s={t2-t1:.2f} print_s={t3-t2:.2f}")


if __name__ == "__main__":
    main()
