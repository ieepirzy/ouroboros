"""Lay out one block of a wide layer: a few dozen inputs read by many neurons, with or without shared sums.

A wide layer is this block repeated along its inputs, so the outputs are each neuron's partial sum. Lowers the
block with the compiler, checks the hardware against the golden model, maps it to a cell library with Yosys and
places and routes it with OpenROAD. Prints one line of JSON. See README.md.
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from ouroboros.backend import export_systemverilog
from ouroboros.golden import Layer, QuantizedMLP
from ouroboros.lower import lower_parallel, lower_serial, serial_timing, share
from ouroboros.verify import simulate_combinational, simulate_serial

HERE = Path(__file__).resolve().parent
ABC = "+strash;scorr;dc2;dretime;strash;&get,-n;&dch,-f;&nf;&put"


def weights(kind: str, neurons: int, inputs: int) -> np.ndarray:
    rng = np.random.default_rng(1)
    if kind == "ternary":
        return rng.choice([-1, 0, 1], p=[0.3, 0.4, 0.3], size=(neurons, inputs))
    # Gaussian, scaled so that the largest of many values reaches 7: what a per-tensor 4-bit quantizer gives.
    return np.clip(np.rint(rng.normal(size=(neurons, inputs)) * 2), -7, 7).astype(int)


def synthesize(sv: Path, out: Path, files: Path) -> Path:
    """Map to the library: full adders to its full-adder cell, everything else through ABC."""
    libs = sorted((files / "lib/NLDM").glob("*.lib"))
    flops, gates = ([p for p in libs if ("SEQ" in p.name) == seq] for seq in (True, False))
    adders = HERE / "fa_asap7.v"
    net = out / "net.v"
    script = [
        *(f"read_liberty -lib {p}" for p in libs),
        f"read_verilog -sv {sv}; hierarchy -check -top mlp; techmap -map {adders} */t:mlp_fa",
        "synth -flatten -noabc -top mlp",
        f"extract_fa -fa; opt_clean; techmap -map {adders}; techmap; opt_clean",
        f"dfflibmap -liberty {flops[0]} -dont_use DFFHQx* -dont_use SDF*; opt_clean",
        f"abc {' '.join(f'-liberty {p}' for p in gates)} -dont_use *x1p*_ASAP7* -dont_use *xp*_ASAP7* -script {ABC}",
        "opt_clean -purge; hilomap -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L",
        f"splitnets; opt_clean -purge; write_verilog -noattr -noexpr -nohex -nodec {net}",
    ]
    subprocess.run(["yosys", "-q", "-p", "; ".join(script)], check=True, capture_output=True, text=True)
    return net


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=HERE / "platforms/asap7", help="where fetch.sh put ASAP7")
    p.add_argument("--weights", choices=["ternary", "int4"], default="ternary")
    p.add_argument("--bits", type=int, default=4, help="activation bits that arrive together")
    p.add_argument("--inputs", type=int, default=32)
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--share-levels", type=int, default=2)
    p.add_argument("--share-adders", nargs="?", choices=["area", "energy"], const="area", help="share full adders too")
    p.add_argument("--adders", choices=["tree", "cells"], default="cells")
    p.add_argument("--serial", action="store_true", help="bit-serial neurons: --bits clocks, registers and all")
    p.add_argument("--utilization", type=float, default=70, help="cell area after synthesis over core area, percent")
    p.add_argument("--period-ns", type=float, default=1.0, help="timing target")
    p.add_argument("--max-layer", default="M7", help="highest metal layer signals may use")
    p.add_argument("--stop", choices=["global", "detailed"], default="global")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, default=HERE / "out")
    a = p.parse_args()
    if a.serial:
        a.share_levels = 0  # shared sums of two save nothing on single bits
    tag = f"{a.weights}_b{a.bits}_{a.inputs}x{a.neurons}_s{a.share_levels}_u{a.utilization:g}"
    if a.share_adders:
        tag += "_t" if a.share_adders == "area" else "_te"
    if a.serial:
        tag += "_serial"
    if a.adders != "cells":
        tag += f"_{a.adders}"
    if a.max_layer != "M7":
        tag += f"_{a.max_layer}"
    out = (a.out / tag).resolve()
    out.mkdir(parents=True, exist_ok=True)

    w = weights(a.weights, a.neurons, a.inputs)
    model = QuantizedMLP(a.bits, (Layer(w, np.zeros(a.neurons, dtype=int), 4),))
    if a.serial:
        module = lower_serial(model, adders=a.adders, share_adders=a.share_adders)
    else:
        module = lower_parallel(model, share_levels=a.share_levels, adders=a.adders, share_adders=a.share_adders)
    cells = [op.module_name.root_reference.data for op in module.walk() if op.name == "hw.instance"]
    full_adders = cells.count("mlp_fa")  # zero for --adders tree, which writes them out as gates
    sv = export_systemverilog(module, out, "layer")
    x = np.random.default_rng(2).integers(0, 1 << a.bits, size=(200, a.inputs))
    vectors = (sv, "mlp", x, a.bits, model.forward(x), model.accumulator_widths()[-1])
    if a.serial:
        timing = serial_timing(model)
        check = simulate_serial(*vectors, timing.interval, timing.latency)
    else:
        check = simulate_combinational(*vectors)
    if check.mismatches:
        raise SystemExit(f"{tag}: {check.mismatches} mismatches against the golden model")
    np.save(out / "weights.npy", w)
    net = synthesize(sv, out, a.library.resolve())

    env = {
        **os.environ,
        "PLATFORM_DIR": str(a.library.resolve()),
        "NET": str(net),
        "OUT": str(out),
        "PERIOD_NS": str(a.period_ns),
        "UTILIZATION": str(a.utilization),
        "DENSITY": str(min(a.utilization / 100 + 0.08, 0.95)),
        "THREADS": str(a.threads),
        "STOP": a.stop,
        "MAX_ROUTING_LAYER": a.max_layer,
    }
    log = out / "layout.log"
    with log.open("w") as f:
        command = ["openroad", "-no_splash", "-exit", HERE / "layout.tcl"]
        code = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text()
    result = {
        "case": tag,
        "bits": a.bits,
        "serial": a.serial,
        "weights": w.size,
        "adder_bits": share(w, 1 if a.serial else a.bits, a.share_levels).adder_bits(),
        "full_adders": full_adders,
        "exit": code,
        **{k: json.loads(v) for _, k, v in (line.split() for line in text.splitlines() if line.startswith("RESULT "))},
    }
    # The global router's last congestion table: tracks available, tracks wanted, and where it did not fit.
    total = re.findall(r"^Total\s+(\d+)\s+(\d+)\s+[\d.]+%\s+\d+ /\s*\d+ /\s*(\d+)", text, re.M)
    if total:
        resource, demand, overflow = (int(n) for n in total[-1])
        result |= {"tracks_used": round(demand / resource, 3), "overflow": overflow}
    for name, line in (
        ("global_wire_um", r"GRT-0018\] Total wirelength: (\d+) um"),
        ("routed_wire_um", r"^Total wire length = (\d+) um"),
        ("violations", r"Completing 100% with (\d+) violations"),
    ):
        found = re.findall(line, text, re.M)
        if found:
            result[name] = int(found[-1])
    if "core_um2" in result:
        result["um2_per_weight"] = round(result["core_um2"] / w.size, 3)
    (out / "result.json").write_text(json.dumps(result))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
