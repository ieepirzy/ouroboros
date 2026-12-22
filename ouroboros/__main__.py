"""Command line.

python -m ouroboros compile MODEL.json --out DIR    lower a quantized model to SystemVerilog
python -m ouroboros cost MODEL.json --out DIR       the same, then gate counts and logic depth from Yosys
"""

import argparse
from pathlib import Path

from ouroboros.backend import export_systemverilog
from ouroboros.cost import format_table, measure
from ouroboros.golden import QuantizedMLP
from ouroboros.lower import lower_parallel, port_widths


def main() -> None:
    parser = argparse.ArgumentParser(prog="ouroboros")
    commands = parser.add_subparsers(dest="command", required=True)
    compile_cmd = commands.add_parser("compile", help="lower a quantized model to SystemVerilog")
    compile_cmd.add_argument("--flat", action="store_true", help="one module for everything, not one per neuron")
    cost_cmd = commands.add_parser("cost", help="synthesize a quantized model and print its pre-layout cost")
    for cmd in (compile_cmd, cost_cmd):
        cmd.add_argument("model", type=Path)
        cmd.add_argument("--out", type=Path, default=Path("build"))
        cmd.add_argument("--name", default="mlp", help="name of the generated top module")
        cmd.add_argument(
            "--share-levels",
            type=int,
            default=2,
            help="how deep sums shared between neurons may nest: more is smaller but slower, 0 shares nothing",
        )
        cmd.add_argument(
            "--adders",
            choices=["tree", "cells", "word"] if cmd is compile_cmd else ["tree", "word"],
            default="tree",
            help="lay out each neuron's sum as full adders (cells: as instances of an inverting full-adder cell), "
            "or leave a wide addition to the synthesis tool",
        )
        cmd.add_argument(
            "--share-adders",
            action="store_true",
            help="build full adders that several neurons need once; worth it on one-bit activations",
        )
    args = parser.parse_args()

    model = QuantizedMLP.from_json(args.model.read_text())
    if args.command == "cost":
        options = (args.name, args.share_levels, args.adders, args.share_adders)
        print(format_table(*measure(model, args.out, args.model.stem, *options)))
        print("Pre-layout: NAND, NOR and NOT gates only, 4 or 2 transistors each, wiring not counted.")
        return
    hierarchy = "flat" if args.flat else "neuron"
    module = lower_parallel(model, args.name, hierarchy, args.share_levels, args.adders, args.share_adders)
    sv = export_systemverilog(module, args.out, args.model.stem)
    x_width, y_width = port_widths(model)
    weights = sum(layer.weights.size for layer in model.layers)
    shape = "one module" if args.flat else "one module per neuron"
    print(
        f"{sv}: module {args.name}, {weights} weights, x is {x_width} bits, y is {y_width} bits, "
        f"fully parallel, {shape}"
    )


if __name__ == "__main__":
    main()
