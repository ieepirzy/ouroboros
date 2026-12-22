"""Cell area of one ternary neuron as wide as a language model's, in logic and as the readout of a ROM.

Mapped to ASAP7 and not placed, so there are no wires in it. The ROM's own cells are not counted. Its readout is the
least a digital one needs: two capture registers per column, one adder tree and one running total for the neuron.
It is simulated against the exact sum first.
"""

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np
from run import HERE, synthesize, weights

from ouroboros.backend import export_systemverilog
from ouroboros.golden import Layer, QuantizedMLP
from ouroboros.lower import lower_parallel, lower_serial

INPUTS, ROWS, BITS = 2560, 64, 8
COLUMNS = INPUTS // ROWS
# One row of every column is read per clock. The word lines carry the activation bits, so a bitline gives their product.
READOUT = f"""
module mlp(input clk, input [{COLUMNS - 1}:0] plus, minus, input first, shift, output [21:0] y);
  reg [{COLUMNS - 1}:0] p, n;
  reg first1, shift1;
  reg signed [14:0] total;
  reg [6:0] low;
  wire signed [6:0] sum;
  tree tree(.a({{n, p}}), .q(sum));
  wire signed [14:0] kept = first1 ? 15'sd0 : shift1 ? total >>> 1 : total;
  always @(posedge clk) begin
    p <= plus; n <= minus; first1 <= first; shift1 <= shift;
    total <= kept + sum;
    if (shift1) low <= {{total[0], low[6:1]}};
  end
  assign y = {{total, low}};
endmodule
"""
TESTBENCH = """
module tb;
  reg clk = 0, first, shift; reg [{c}:0] plus, minus; reg [{w}:0] reads [0:{last}]; wire [21:0] y; integer i;
  mlp dut(.clk(clk), .plus(plus), .minus(minus), .first(first), .shift(shift), .y(y));
  always #5 clk = ~clk;
  initial begin
    $readmemh("reads.hex", reads);
    for (i = 0; i <= {last}; i = i + 1) begin {{first, shift, minus, plus}} <= reads[i]; @(posedge clk); end
    repeat (2) @(posedge clk);
    $display("y %0d", $signed(y)); $finish;
  end
endmodule
"""


def check_readout(sv: Path, w: np.ndarray) -> None:
    """Read a ROM that holds `w`, one row after the other for each activation bit, and compare the result."""
    x = np.random.default_rng(2).integers(0, 1 << BITS, size=INPUTS)
    reads = []
    for t in range(BITS):
        for row in range(ROWS):
            bit, weight = x[row::ROWS] >> t & 1, w[row::ROWS]
            lines = np.concatenate([bit & (weight > 0), bit & (weight < 0), [row == 0 and t > 0, row == 0 and t == 0]])
            reads.append(sum(int(v) << i for i, v in enumerate(lines)))
    work = sv.parent
    (work / "reads.hex").write_text("".join(f"{read:x}\n" for read in reads))
    (work / "tb.v").write_text(TESTBENCH.format(c=COLUMNS - 1, w=2 * COLUMNS + 1, last=len(reads) - 1))
    subprocess.run(["iverilog", "-g2012", "-o", "tb.vvp", "tb.v", sv.name], cwd=work, check=True)
    out = subprocess.run(["vvp", "tb.vvp"], cwd=work, check=True, capture_output=True, text=True).stdout
    if int(re.search(r"^y (-?\d+)", out, re.M)[1]) != int(w @ x):
        raise SystemExit(f"the readout is wrong: {out.strip()} instead of {w @ x}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=HERE / "platforms/asap7")
    p.add_argument("--out", type=Path, default=HERE / "out/one_neuron")
    a = p.parse_args()
    library, zero = a.library.resolve(), np.array([0])
    w = weights("ternary", 1, INPUTS)
    layer, requantized = Layer(w, zero, 2), Layer(w, zero, 2, shift=4, out_bits=8)
    signs = np.repeat([[1, -1]], COLUMNS, axis=1)
    adders = {"share_levels": 0, "adders": "cells"}
    tree = lower_parallel(QuantizedMLP(1, (Layer(signs, zero, 2),)), **adders)
    last = Layer(np.array([[1]]), zero, 2)
    designs = {
        "one-bit adders only": lower_parallel(QuantizedMLP(1, (layer,)), **adders),
        "bit-serial neuron": lower_serial(QuantizedMLP(BITS, (layer,)), adders="cells"),
        "bit-serial neuron, requantized": lower_serial(QuantizedMLP(BITS, (requantized, last)), adders="cells"),
        "digital readout of a ROM": tree,
    }
    for name, module in designs.items():
        out = a.out / name.replace(" ", "_").replace(",", "")
        out.mkdir(parents=True, exist_ok=True)
        sv = export_systemverilog(module, out, "neuron")
        rom = module is tree
        text = sv.read_text()
        text = text[: text.index("module mlp(")]  # the top comes last, and the first neuron takes its place
        sv.write_text(text.replace("module mlp_l0_n0(", f"module {'tree' if rom else 'mlp'}(") + READOUT * rom)
        if rom:
            check_readout(sv, w[0])
        net = synthesize(sv, out, library)
        libs = sorted((library / "lib/NLDM").glob("*.lib"))
        script = [f"read_liberty -lib {lib}" for lib in libs] + [f"read_verilog {net}"]
        script.append("stat " + " ".join(f"-liberty {lib}" for lib in libs))
        report = subprocess.run(["yosys", "-p", "; ".join(script)], check=True, capture_output=True, text=True).stdout
        area = float(re.findall(r"Chip area for module '\\mlp': ([\d.]+)", report)[-1])
        registers = len(re.findall(r"^ *DFF\w+", net.read_text(), re.M))
        print(f"{name:32} {area:6.1f} um2, {area / INPUTS:.4f} per weight, {registers} registers", flush=True)


if __name__ == "__main__":
    main()
