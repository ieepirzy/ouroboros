"""Check a placed ROM block gate by gate against the golden model, and measure the energy it switches.

The cells, all wires between them and the wires of the bit lines' outputs come from OpenROAD, with activity from a
simulation of the placed netlist: once with every delay, so glitches are counted, and once with none. What the arrays
use inside comes from read.py's SPICE runs: so much per read, so much per bit line that falls. Where several matrices
share the adders, one of them runs. The arrays of the others get no clock and count as using nothing inside. Leakage of
the arrays is not counted. Then the same for a block that waits after a product. Prints one line of JSON.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from block import BITS, HERE, LOGIC, MODELS, expert, pack, results, stimulus, testbench

sys.path.insert(0, str(LOGIC))
from power import MODELS as REGISTERS  # noqa: E402
from power import fold_wires, input_wires  # noqa: E402

CLOCK_PS, VOLTS = 4000, 0.7
SETTLE, WAIT = 16, 64  # clocks after a product before the power of a waiting block is measured, and for how long


def inside_arrays(w: np.ndarray, x: np.ndarray, rows: int, array: dict, take: int = 1) -> dict[str, float]:
    """Joules per clock inside the arrays while they read the activations x, a row per clock for bit after bit.

    If a read is for several bits, every row is read, whatever its activation.
    """
    columns, passes = w.shape[1] // rows, BITS // take
    before, falls, changes = np.zeros((2, len(w), columns), bool), 0, 0
    if take == 1:
        planes = (x[:, None] >> np.arange(BITS) & 1).reshape(columns, rows, BITS)
    else:
        planes = np.ones((columns, rows, passes), int)
    for bit in range(passes):
        for row in range(rows):
            part = w[:, row::rows] * planes[:, row, bit]
            ones = np.stack([part > 0, part < 0])
            falls += ones.sum()
            changes += (ones != before).sum()
            before = ones
    active = planes.sum()
    control = active * array["active_fj"] + (planes.size - active) * array["idle_fj"]
    lines = falls * array["fall_fj"] + changes * array["change_fj"]
    return {"Array_control": control * 1e-15 / (passes * rows), "Bit_lines": lines * 1e-15 / (passes * rows)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", type=Path, help="a directory under out/")
    p.add_argument("--library", type=Path, default=LOGIC / "platforms/asap7")
    p.add_argument("--timing", type=Path, default=HERE / "timing.json")
    a = p.parse_args()
    block, library = a.block.resolve(), a.library.resolve()
    out = block / "power"
    out.mkdir(exist_ok=True)
    result, w = json.loads((block / "result.json").read_text()), np.load(block / "weights.npy")
    rows, neurons = result["rows"], w.shape[0]
    name = f"rom{rows}x{neurons}"
    array = json.loads(a.timing.read_text())[str(rows)]

    def openroad(step: str, **env: Path) -> str:
        env = {
            **os.environ,
            "PLATFORM_DIR": library,
            "OUT": out,
            "STEP": step,
            "PERIOD_PS": str(CLOCK_PS),
            "ARRAY_LIB": block / f"{name}.lib",
            **env,
        }
        command = ["openroad", "-no_splash", "-exit", HERE / "energy.tcl"]
        r = subprocess.run(command, env=env, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stdout[-2000:] + r.stderr)
        return r.stdout

    report = openroad("export", IN=block / "global_routed.odb")
    fold_wires(out / "gates.sdf", out / "delays.sdf")
    # The arrays' model brings its own delays.
    sdf = (out / "delays.sdf").read_text()
    (out / "delays.sdf").write_text(re.sub(rf'^\(CELL \(CELLTYPE "{name}"\).*?^\)\)\)\n', "", sdf, flags=re.M | re.S))
    netlist = (out / "gates.v").read_text()
    y_bits = int(re.search(r"^ *output \[(\d+):0\] y;", netlist, re.M)[1]) + 1
    share, take, switch = result.get("share", 1), result.get("take", 1), result.get("switch", False)
    # The first vector flushes the registers.
    x = np.random.default_rng(3).integers(0, 1 << BITS, size=(2, w.shape[1] // share))
    chosen = [0, share - 1] if share > 1 else None
    reads = BITS // take * rows
    words = stimulus(x, rows, chosen, take)
    wires = input_wires(report, words[reads - 1 :])
    # The wire that brings the clock, up to the first cell. It charges once per clock, whether the block works or waits.
    low, high = re.search(r"^Net clk$.*?Total capacitance: ([\d.]+)(?:-([\d.]+))?", report, re.M | re.S).groups()
    clock_wire = (float(low) + float(high or low)) / 2 * 1e-15 * VOLTS**2
    used = [expert(w, rows, share, e) for e in chosen or [0, 0]]
    expected = [pack(row @ weights.T, y_bits // neurons) for row, weights in zip(x, used, strict=True)]

    models = out / "models.v"
    register = REGISTERS[REGISTERS.index("module DFF") :]
    registers = REGISTERS + "".join(register.replace("DFFHQNx1", f"DFFHQNx{k}") for k in (2, 3))
    falling = register.replace("posedge", "negedge")
    registers += "".join(falling.replace("DFFHQNx1", f"DFFLQNx{k}") for k in (1, 2, 3))
    registers += falling.replace("DFFHQNx1", "DFFLQx4").replace("QN", "Q").replace("not (", "buf (")
    if take > 1:
        # Registers start unknown. That is too strict here: where a new total starts, mapped logic can have the form
        # old & 1 | ~old & 1, which a simulator does not see is 1. So they are set, all to 0 in one run and all to 1 in
        # the other, once the clock's first level has passed its buffers, which counts as an edge. The simulation before
        # mapping starts from unknown registers.
        registers = registers.replace("reg q;", f"reg q; initial #{CLOCK_PS // 4} q = `START;")
    text = "\n".join(f.read_text() for f in sorted((library / "verilog").glob("*.v")))
    models.write_text("`timescale 1ps/1ps\n" + re.sub(r"`timescale.*", "", text) + registers + MODELS)

    def watts(run: str) -> dict[str, list[float]]:
        """By kind of cell: inside cells, on wires, leakage, all three."""
        delays, waits = run == "with_glitches", run == "waiting"
        folder = out / run  # both runs write their own stimulus
        folder.mkdir(exist_ok=True)
        vcd, bench, program = (out / f"{run}.{kind}" for kind in ("vcd", "v", "vvp"))
        annotate = f'$sdf_annotate("{out / "delays.sdf"}", dut);' if delays else ""
        dump = f'$dumpfile("{vcd}"); $dumpvars(0, dut);'
        delay = round(result["clock_tree_delay_ns"] * 1000) + 55 if delays else 1
        # Slow with delays, so only the vector whose energy is measured. start clears the state, so it is right alone.
        vectors = x[1:] if delays or waits else x
        pause = np.zeros(SETTLE + WAIT, int) if waits else None
        bench.write_text(
            testbench(
                folder,
                vectors,
                rows,
                y_bits,
                CLOCK_PS,
                annotate,
                dump,
                reads + SETTLE if waits else reads * (len(vectors) - 1) + 1,
                delay,
                chosen and chosen[-len(vectors) :],
                share,
                take,
                switch,
                pause,
            )
        )
        command = [
            "iverilog",
            "-g2012",
            "-gspecify" if delays else "-gno-specify",
            f"-DROM_DELAY={int(delays)}",
            f"-DSTART={int(delays)}",
            "-s",
            "tb",
            "-o",
            program,
            bench,
            out / "gates.v",
            models,
            block / f"{name}.v",
        ]
        subprocess.run(command, check=True, capture_output=True)
        log = subprocess.run(["vvp", "-n", program], check=True, capture_output=True, text=True).stdout
        if "SDF" in log or "ERROR" in log:
            raise SystemExit(f"delays or weights were not applied: {log[:300]}")
        # A block with a switch shows its result again after the pause.
        if results(log) != expected[-len(vectors) :] * (2 if waits and switch else 1):
            raise SystemExit(f"{block.name}, {run}: the placed gates do not compute what the golden model does")
        report = openroad("measure", IN=out / "gates.odb", VCD=vcd)
        (out / f"{run}.rpt").write_text(report)
        if not re.search(r"^unannotated +0$", report, re.M):
            raise SystemExit("some pins have no activity")
        # That line does not notice cells that the tool never visits, which it then counts as zero.
        adders = re.findall(r"^ +(\S+) +(\S+) +\S+ +\S+ +\S+$", report[report.index("ADDERS") :], re.M)
        silent = sum(float(internal) + float(switching) == 0 for internal, switching in adders if internal[0].isdigit())
        if not waits and (not adders or silent > len(adders) / 100):
            raise SystemExit(f"{silent} of {len(adders)} adders have no power")
        vcd.unlink()
        lines = re.findall(r"^(Sequential|Combinational|Clock|Macro)((?: +[\d.e+-]+){4})", report, re.M)
        return {kind: [float(number) for number in numbers.split()] for kind, numbers in lines}

    names = ("glitch_free", "with_glitches", "waiting")
    with ThreadPoolExecutor(2) as pool:
        found = dict(zip(names, pool.map(watts, names), strict=True))
    waiting, per_mm2 = found.pop("waiting"), 1e6 / result["core_um2"]
    runs = {run: {kind: w[-1] * CLOCK_PS * 1e-12 for kind, w in kinds.items()} for run, kinds in found.items()}
    # Arrays that share adders get no clock while none is chosen. Those of one matrix go on reading without a switch.
    reading = {} if switch or share > 1 else inside_arrays(used[1], np.zeros_like(x[1]), rows, array, take)
    idle = sum(inside + wires for inside, wires, *_ in waiting.values()) * CLOCK_PS * 1e-12
    idle += sum(reading.values()) + clock_wire
    inside = inside_arrays(used[1], x[1], rows, array, take)
    for r in runs.values():
        r["Array_output_wires"] = r.pop("Macro")
        r.update(inside, Input_wires=wires + clock_wire)
    per_clock = neurons * result["arrays"] // share * take
    energy = {k: sum(r.values()) / per_clock * 1e15 for k, r in runs.items()}
    print(
        json.dumps(
            {
                "case": result["case"],
                "vectors_bit_exact": len(x),
                **{f"{k}_fj_per_weight_bit": round(e, 3) for k, e in energy.items()},
                "parts_fj": {k.lower(): round(e / per_clock * 1e15, 3) for k, e in runs["with_glitches"].items()},
                "w_per_mm2_at_1ghz": round(sum(runs["with_glitches"].values()) * 1e9 * per_mm2, 2),
                "waiting_w_per_mm2_at_1ghz": round(idle * 1e9 * per_mm2, 5),
                "cells_leak_w_per_mm2": round(sum(leak for _, _, leak, _ in waiting.values()) * per_mm2, 5),
            }
        )
    )


if __name__ == "__main__":
    main()
