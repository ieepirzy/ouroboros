"""Check a placed block gate by gate against the golden model, and measure the energy it switches.

Simulates the placed netlist on random activations: once with every cell and wire delay, so glitches are counted, and
once with none. A combinational block gets a new set of activations every clock, a bit-serial one the next bit of each.
Takes the directory run.py made for the block. Prints one line of JSON.
"""

import argparse
import itertools
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS, CLOCK_PS = 100, 4000
SERIAL_VECTORS, WARM_UP = 8, 2  # the first ones flush the registers, which start unknown, and are not measured
VOLTS = 0.7  # of the library's typical corner
TESTBENCH = """`timescale 1ps/1ps
module tb;
  reg [{x}:0] x, stimulus [0:{last}];
  wire [{y}:0] y;
  integer i;
  mlp dut (.x(x), .y(y));
  initial begin
    {annotate}
    $readmemh("{hex}", stimulus);
    x = 0;
    #{clock} $dumpfile("{vcd}");
    $dumpvars(0, dut);
    for (i = 0; i <= {last}; i = i + 1) begin
      x = stimulus[i];
      #{clock} $display("y %h", y);
    end
    $finish;
  end
endmodule
"""
SERIAL_TESTBENCH = """`timescale 1ps/1ps
module tb;
  reg clk = 0, start = 0;
  reg [{x}:0] x = 0, stimulus [0:{last}];
  wire [{y}:0] y;
  wire valid;
  integer i;
  mlp dut (.clk(clk), .start(start), .x(x), .y(y), .valid(valid));
  always #({clock} / 2) clk = ~clk;
  always @(posedge clk) if (valid === 1) $display("y %h", y);
  // The other inputs come out of registers behind the same clock tree. Without delays they change together with the
  // registers inside: anything later would be a second wave through every adder tree, and count as glitches.
  initial begin
    {annotate}
    $readmemh("{hex}", stimulus);
    repeat ({latency} + 2) @(posedge clk);
    for (i = 0; i <= {last}; i = i + 1) begin
      if (i == {warm_up}) begin $dumpfile("{vcd}"); $dumpvars(0, dut); end
      x <= #{input_delay} stimulus[i];
      start <= #{input_delay} i % {bits} == 0;
      @(posedge clk);
    end
    start <= #{input_delay} 0;
    #1 $dumpoff;
    repeat (2) @(posedge clk);
    $finish;
  end
endmodule
"""
# What the library has no simulation model of: its registers, and a cell without pins.
MODELS = """
module TAPCELL_ASAP7_75t_R; endmodule
module DFFHQNx1_ASAP7_75t_R (QN, D, CLK);
  output QN; input D, CLK; reg q;
  always @(posedge CLK) q <= D;
  not (QN, q);
  specify (CLK => QN) = 0; endspecify
endmodule
"""


def pack(values: np.ndarray, width: int) -> int:
    return sum((int(v) % (1 << width)) << (width * i) for i, v in enumerate(values))


def fold_wires(sdf: Path, to: Path) -> None:
    """Move each wire's delay into the cell input it drives: Icarus cannot annotate wires. Keeps the slowest case."""
    pair = r"\([\d.]+::([\d.]+)\) \([\d.]+::([\d.]+)\)"
    wire, cells = {}, {}
    kind = name = None
    for line in sdf.read_text().splitlines():
        if m := re.search(rf"INTERCONNECT \S+ (\S+)/(\w+) {pair}", line):
            wire[m[1], m[2]] = max(float(m[3]), float(m[4]))
        elif m := re.search(r'CELLTYPE "(\w+)"', line):
            kind = m[1]
        elif m := re.search(r"\(INSTANCE (\S+)\)", line):
            name = m[1]
        elif m := re.match(rf"\s*\(IOPATH (\w+) (\w+) {pair}\)", line):
            paths = cells.setdefault((name, kind), {})
            before = paths.get((m[1], m[2]), (0.0, 0.0))
            paths[m[1], m[2]] = (max(before[0], float(m[3])), max(before[1], float(m[4])))
    with to.open("w") as f:
        f.write('(DELAYFILE (SDFVERSION "3.0") (DIVIDER /) (TIMESCALE 1ps)\n')
        for (name, kind), paths in cells.items():
            f.write(f'(CELL (CELLTYPE "{kind}") (INSTANCE {name}) (DELAY (ABSOLUTE\n')
            for (pin, output), edges in paths.items():
                rise, fall = (f"({edge + wire.get((name, pin), 0):.0f})" for edge in edges)
                f.write(f" (IOPATH {pin} {output} {rise} {fall})\n")
            f.write(")))\n")
        f.write(")\n")


def input_wires(report: str, words: list[int]) -> float:
    """Joules per clock to charge the wires of input x, and the pins on them. `words` is x before and in each clock."""
    nets = re.findall(r"^Net x\[(\d+)\]$.*?Total capacitance: ([\d.]+)(?:-([\d.]+))?", report, re.M | re.S)
    if not nets:
        raise SystemExit("no input wires in the report")
    flips = [before ^ after for before, after in itertools.pairwise(words)]
    farads = {int(k): (float(low) + float(high or low)) / 2 * 1e-15 for k, low, high in nets}
    return sum(c * sum(f >> k & 1 for f in flips) for k, c in farads.items()) * VOLTS**2 / 2 / len(flips)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", type=Path, help="a directory under out/")
    p.add_argument("--library", type=Path, default=HERE / "platforms/asap7")
    a = p.parse_args()
    block, library = a.block.resolve(), a.library.resolve()
    out = block / "power"
    out.mkdir(exist_ok=True)
    result, w = json.loads((block / "result.json").read_text()), np.load(block / "weights.npy")
    bits, serial = result["bits"], result.get("serial", False)

    def openroad(step: str, **env: Path) -> str:
        env = {**os.environ, "PLATFORM_DIR": library, "OUT": out, "STEP": step, "PERIOD_PS": str(CLOCK_PS), **env}
        command = ["openroad", "-no_splash", "-exit", HERE / "power.tcl"]
        return subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout

    report = openroad("export", IN=block / "global_routed.odb")
    fold_wires(out / "gates.sdf", out / "delays.sdf")
    netlist = (out / "gates.v").read_text()
    x_msb, y_msb = (
        int(re.search(rf"^ *{io} \[(\d+):0\] {n};", netlist, re.M)[1]) for io, n in (("input", "x"), ("output", "y"))
    )
    vectors = SERIAL_VECTORS + WARM_UP if serial else VECTORS
    x = np.random.default_rng(3).integers(0, 1 << bits, size=(vectors, w.shape[1]))
    clocks = [row >> t & 1 for row in x for t in range(bits)] if serial else x
    words = [pack(row, 1 if serial else bits) for row in clocks]
    (out / "x.hex").write_text("".join(f"{word:x}\n" for word in words))
    wires = input_wires(report, words[WARM_UP * bits - 1 :] if serial else [0, *words])
    y_bits = (y_msb + 1) // w.shape[0]
    expected = [pack(row, y_bits) for row in x @ w.T]

    # The library's models are in nanoseconds with 10 ps steps, too coarse for one gate.
    models = out / "models.v"
    text = "\n".join(f.read_text() for f in sorted((library / "verilog").glob("*.v")))
    models.write_text("`timescale 1ps/1ps\n" + re.sub(r"`timescale.*", "", text) + MODELS)

    def joules_per_clock(name: str) -> dict[str, float]:
        flag = "-gspecify" if name == "with_glitches" else "-gno-specify"
        vcd, bench, program = (out / f"{name}.{kind}" for kind in ("vcd", "v", "vvp"))
        annotate = f'$sdf_annotate("{out / "delays.sdf"}", dut);' if name == "with_glitches" else ""
        sizes = {"x": x_msb, "y": y_msb, "last": len(clocks) - 1, "clock": CLOCK_PS}
        if serial:
            input_delay = round(result["clock_tree_delay_ns"] * 1000) + 55 if name == "with_glitches" else 0
            sizes |= {"bits": bits, "latency": bits - 1, "warm_up": WARM_UP * bits, "input_delay": input_delay}
        text = SERIAL_TESTBENCH if serial else TESTBENCH
        bench.write_text(text.format(annotate=annotate, hex=out / "x.hex", vcd=vcd, **sizes))
        command = ["iverilog", "-g2012", flag, "-s", "tb", "-o", program, bench, out / "gates.v", models]
        subprocess.run(command, check=True, capture_output=True)
        log = subprocess.run(["vvp", program], check=True, capture_output=True, text=True).stdout
        if "SDF" in log:
            raise SystemExit(f"delays were not applied: {log[:300]}")
        if [int(line[2:], 16) for line in log.splitlines() if line.startswith("y ")] != expected:
            raise SystemExit(f"{block.name}: the placed gates do not compute what the golden model does")
        report = openroad("measure", IN=out / "gates.odb", VCD=vcd)
        if not re.search(r"^unannotated +0$", report, re.M):
            raise SystemExit("some pins have no activity")
        vcd.unlink()
        return {
            kind: float(watts) * CLOCK_PS * 1e-12
            for kind, watts in re.findall(r"^(Total|Sequential|Clock) +\S+ +\S+ +\S+ +(\S+)", report, re.M)
        }

    names = ("glitch_free", "with_glitches")
    with ThreadPoolExecutor(2) as pool:
        runs = dict(zip(names, pool.map(joules_per_clock, names), strict=True))
    energy, parts = {name: runs[name]["Total"] + wires for name in names}, runs["with_glitches"]
    del parts["Total"]
    parts["Input_wires"] = wires
    per_clock = w.size * (1 if serial else bits)
    shares = {f"{kind.lower()}_share": round(e / energy["with_glitches"], 3) for kind, e in parts.items()}
    print(
        json.dumps(
            {
                "case": result["case"],
                "vectors_bit_exact": vectors,
                **{f"{k}_fj_per_weight_bit": round(e / per_clock * 1e15, 3) for k, e in energy.items()},
                **shares,
                "w_per_mm2_at_1ghz": round(energy["with_glitches"] * 1e9 / result["core_um2"] * 1e6, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
