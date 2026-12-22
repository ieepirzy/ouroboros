"""Check a placed block gate by gate against the golden model, and measure the energy it switches.

Simulates the placed netlist on random activations, a new set every clock: once with every cell and wire delay, so
glitches are counted, and once with none. Takes the directory run.py made for the block. Prints one line of JSON.
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VECTORS, CLOCK_PS = 100, 4000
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", type=Path, help="a directory under out/")
    p.add_argument("--library", type=Path, default=HERE / "platforms/asap7")
    a = p.parse_args()
    block, library = a.block.resolve(), a.library.resolve()
    out = block / "power"
    out.mkdir(exist_ok=True)
    result, w = json.loads((block / "result.json").read_text()), np.load(block / "weights.npy")
    bits = result["bits"]

    def openroad(step: str, **env: Path) -> str:
        env = {**os.environ, "PLATFORM_DIR": library, "OUT": out, "STEP": step, **env}
        command = ["openroad", "-no_splash", "-exit", HERE / "power.tcl"]
        return subprocess.run(command, env=env, check=True, capture_output=True, text=True).stdout

    openroad("export", IN=block / "global_routed.odb")
    fold_wires(out / "gates.sdf", out / "delays.sdf")
    netlist = (out / "gates.v").read_text()
    x_msb, y_msb = (
        int(re.search(rf"^ *{io} \[(\d+):0\] {n};", netlist, re.M)[1]) for io, n in (("input", "x"), ("output", "y"))
    )
    x = np.random.default_rng(3).integers(0, 1 << bits, size=(VECTORS, w.shape[1]))
    (out / "x.hex").write_text("".join(f"{pack(row, bits):x}\n" for row in x))
    y_bits = (y_msb + 1) // w.shape[0]
    expected = [pack(row, y_bits) for row in x @ w.T]

    # The library's models are in nanoseconds with 10 ps steps, too coarse for one gate.
    models = out / "models.v"
    text = "\n".join(f.read_text() for f in sorted((library / "verilog").glob("*.v")))
    models.write_text(
        "`timescale 1ps/1ps\n" + re.sub(r"`timescale.*", "", text) + "\nmodule TAPCELL_ASAP7_75t_R; endmodule\n"
    )
    energy = {}
    for name, flag in (("glitch_free", "-gno-specify"), ("with_glitches", "-gspecify")):
        vcd, bench, program = (out / f"{name}.{kind}" for kind in ("vcd", "v", "vvp"))
        annotate = f'$sdf_annotate("{out / "delays.sdf"}", dut);' if name == "with_glitches" else ""
        sizes = {"x": x_msb, "y": y_msb, "last": VECTORS - 1, "clock": CLOCK_PS}
        bench.write_text(TESTBENCH.format(annotate=annotate, hex=out / "x.hex", vcd=vcd, **sizes))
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
        watts = float(re.search(r"^Total +\S+ +\S+ +\S+ +(\S+)", report, re.M)[1])
        energy[name] = watts * CLOCK_PS * 1e-12  # joules per clock
        vcd.unlink()
    print(
        json.dumps(
            {
                "case": result["case"],
                "vectors_bit_exact": VECTORS,
                **{f"{k}_fj_per_weight_bit": round(e / w.size / bits * 1e15, 3) for k, e in energy.items()},
                "w_per_mm2_at_1ghz": round(energy["with_glitches"] * 1e9 / result["core_um2"] * 1e6, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
