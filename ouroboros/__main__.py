"""Command line: `python -m ouroboros compile MODEL.json --out DIR`."""

import argparse
from pathlib import Path

from ouroboros.backend import export_systemverilog
from ouroboros.golden import QuantizedMLP
from ouroboros.lower import lower_parallel, port_widths


def main() -> None:
    parser = argparse.ArgumentParser(prog="ouroboros")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile", help="lower a quantized model to SystemVerilog")
    compile_cmd.add_argument("model", type=Path)
    compile_cmd.add_argument("--out", type=Path, default=Path("build"))
    compile_cmd.add_argument("--name", default="mlp", help="name of the generated module")
    args = parser.parse_args()

    model = QuantizedMLP.from_json(args.model.read_text())
    sv = export_systemverilog(lower_parallel(model, args.name), args.out, args.model.stem)
    x_width, y_width = port_widths(model)
    weights = sum(layer.weights.size for layer in model.layers)
    print(f"{sv}: module {args.name}, {weights} weights, x is {x_width} bits, y is {y_width} bits, fully parallel")


if __name__ == "__main__":
    main()
