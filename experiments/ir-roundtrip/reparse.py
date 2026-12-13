"""Parse MLIR text (ours or CIRCT's) into xDSL, verify it, and re-print it.

Usage: reparse.py IN.mlir OUT.mlir
"""
import sys

from xdsl.context import Context
from xdsl.dialects import builtin, comb, hw, seq
from xdsl.parser import Parser
from xdsl.printer import Printer


def main(src: str, dst: str) -> None:
    ctx = Context()
    for dialect in (builtin.Builtin, hw.HW, comb.Comb, seq.Seq):
        ctx.load_dialect(dialect)
    with open(src) as f:
        module = Parser(ctx, f.read()).parse_module()
    module.verify()
    with open(dst, "w") as f:
        Printer(stream=f).print_op(module)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
