"""Read a mask ROM in SPICE: from the clock through the word line and one bit line to the latch behind it.

Writes timing.json, which block.py and energy.py use: delays at a few loads, and energy per read, per bit line that
falls and per output that changes.

Transistors are the ASAP7 models, typical corner, 0.7 V, 25 °C. The gates are library cells with the parasitics that
come with them (extracted by xAct3D). The array's own wires and contacts are not extracted: their capacitance and
resistance per micrometre are those of the same layers inside the library cells.
"""

import argparse
import csv
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VDD = 0.7
ROW = 0.081  # um: a neuron's row, and the average pitch of the word lines
FINS = 2
# A contact couples to the gate beside it with 0.054 fF for every 81 nm of its length (net Y of INVx2). Ours: 54 nm.
SIDE = 0.054 * 54 / 81
DRAIN = 2 * SIDE + 0.006  # fF: a drain contact between two gates, and its fringe
GATE = 2 * SIDE + 0.006  # fF: the word line past one transistor, without the transistor's own
M1_FF, M1_OHM = 0.20, 209  # per um, at the smallest spacing
GATE_OHM = 340  # per um
M2_FF, M2_OHM = 0.18, 60  # control wires along the edges
AND3_PIN = 0.35  # fF, with both other inputs low
VIA, STRAP = 19.4, 150  # ohm: a V0, and the way from a source to the nearest ground line
PRECHARGE_FINS, LATCH_FINS = 1, 2
NMOS, PMOS = "nmos_rvt l=20n nfin={}", "pmos_rvt l=20n nfin={}"
CELL = "_ASAP7_75t_R"
CELLS = ("AND2x2", "AND3x1", "BUFx2", "BUFx8", "HB1xp67", "INVx1", "INVx4", "NAND2xp5", "OR2x2")
SUPPLIES = ("ctl", "wl", "pre", "en", "bl", "sense")

# Capacitance of the array's inputs, fF. They must hold still from before the clock rises to after it falls, ps.
PINS = {"ck_ff": 0.6, "x_ff": 5.5, "select_ff": 0.8, "setup": 20, "hold": 30}

HERE = Path(__file__).resolve().parent
# Delay cells before the latches open, by rows: they wait for the slowest bit line, or an output would flip twice.
WAIT = {16: 4, 64: 6, 256: 11}
LOW, PERIOD = 500, 1100  # ps: the clock is low while the bit lines charge
LOADS = (0.5, 2, 5, 10)  # fF on an output of the array


def prepare(spice: Path, work: Path) -> None:
    """The models and the library cells, in a form that Xyce reads."""
    models = (spice / "7nm_TT_160803.pm").read_text()
    models = re.sub(r"level *= *72", "level=107", models)  # BSIM-CMG by its number in Xyce
    models = re.sub(r"version *= *107", "", models)
    models = re.sub(r"(eotacc *= *)1e-010", r"\g<1>1.0001e-010", models)  # Xyce wants more than 0.1 nm
    (work / "models.pm").write_text(models)
    wanted, keep, inside = {c + CELL for c in CELLS}, [], False
    for line in (spice / "asap7sc7p5t_28_R.sp").read_text().splitlines():
        if line.lower().startswith(".subckt"):
            name = line.split()[1]
            inside = re.sub(r"^PM_", "", name, flags=re.I).split("%")[0] in wanted
        if inside:
            line = re.sub(r"\bW=\S+", "", re.sub(r"\$.*", "", line)).replace("%", "_").rstrip()
            if line and line != "+" and not line.startswith("*"):
                keep.append(line)
        if line.lower().startswith(".ends"):
            inside = False
    (work / "cells.sp").write_text("\n".join(keep) + "\n")


def read_deck(rows: int, neurons: int, on: int, reads: str, load: float) -> str:
    """One bit line with `on` drains. Two word lines take turns, one per clock.

    reads: "10" when only the first word line's transistor is connected to this bit line, "11" when both are, "" when
    the activation bit is 0, so that both word lines stay low.
    """
    a = "vdd" if reads else "0"
    segments = min(rows, 16)
    per = rows / segments
    groups = rows // 8
    drawn = groups if groups <= 8 else 2  # the gates of the other groups only load the clock
    ctl_um, side_um = rows * ROW, neurons * ROW * 1.04
    d = [
        f"* {rows} rows",
        ".include models.pm",
        ".include cells.sp",
        ".options device temp=25",
        "vss vss 0 0",
        f"vdd vdd 0 {VDD}",
    ]
    d += [f"v{s} v{s}p 0 {VDD}" for s in SUPPLIES]
    # rd is high while the array is read.
    d += [
        f"vck ck 0 pulse({VDD} 0 0 15p 15p {LOW - 15}p {PERIOD}p)",
        f"vl l1 0 pulse(0 {VDD} 40p 20p 20p {PERIOD - 20}p {2 * PERIOD}p)",
        f"vl2 l0 0 pulse({VDD} 0 40p 20p 20p {PERIOD - 20}p {2 * PERIOD}p)",
        f"xck0 vss vctlp ck cki INVx1{CELL}",
        f"xck vss vctlp cki rd INVx4{CELL}",
    ]
    # group lines: activation bit & group & rd. Group 0 is the one that is read.
    for g in range(drawn):
        d.append(f"xg{g} vss vctlp rd {a} {'vdd' if g == 0 else '0'} e{g} AND3x1{CELL}")
    if drawn < groups:
        d.append(f"cg rd 0 {AND3_PIN * (groups - drawn)}f")
    d += [f"re e0 e0x {M2_OHM * 8 * ROW}", f"ce e0x 0 {M2_FF * 8 * ROW}f"]
    # low select lines: one falls and one rises each read. Both reach one NAND2 in every group.
    for n in (0, 1):
        d += [
            f"xl{n} vss vctlp l{n} b{n}x BUFx2{CELL}",
            f"rl{n} b{n}x s{n} {M2_OHM * ctl_um / 2}",
            f"cl{n} s{n} 0 {M2_FF * ctl_um + 0.52 * (groups - 1)}f",
        ]
    # the eight word-line drivers of group 0, and the lines of the first two
    for n in range(8):
        d += [
            f"xn{n} vss vwlp e0x {('s0', 's1')[n] if n < 2 else '0'} wn{n} NAND2xp5{CELL}",
            f"xi{n} vss vwlp wn{n} w{n}_0 INVx4{CELL}",
        ]
    for n in (0, 1):
        for i in range(8):
            k = neurons / 8
            fins = round(FINS * k) - (FINS if i == 7 else 0)
            d += [
                f"rw{n}_{i} w{n}_{i} w{n}_{i + 1} {GATE_OHM * side_um / 8}",
                f"cw{n}_{i} w{n}_{i + 1} 0 {GATE * k}f",
                f"mw{n}_{i} 0 w{n}_{i + 1} 0 0 {NMOS.format(fins)}",
            ]
    # precharge is off (p1 high) from the start of a read until after the word line has closed
    d += [
        f"xp1 vss vprep {a} rd pc AND2x2{CELL}",
        f"xp2 vss vprep pc pc1 HB1xp67{CELL}",
        f"xp3 vss vprep pc1 pc2 HB1xp67{CELL}",
        f"xp4 vss vprep pc pc2 pc3 OR2x2{CELL}",
        f"xp5 vss vprep pc3 p0 BUFx8{CELL}",
        f"rp p0 p1 {M2_OHM * side_um / 2}",
        f"cp p1 0 {M2_FF * side_um + SIDE * (2 * neurons - 1)}f",
        f"mpx vdd p1 vdd vdd {PMOS.format(PRECHARGE_FINS * (2 * neurons - 1))}",
    ]
    # the latches open (en high) some time after rd rises, and close as soon as it falls
    wait = WAIT[rows]
    d += [f"xd{i} vss venp {'rd' if i == 0 else f'd{i}'} d{i + 1} HB1xp67{CELL}" for i in range(wait)]
    d += [
        f"xe1 vss venp rd d{wait} en0 AND2x2{CELL}",
        f"xe2 vss venp en0 en1 BUFx8{CELL}",
        f"ren en1 en {M2_OHM * side_um / 2}",
        f"cen en 0 {M2_FF * side_um + SIDE * (2 * neurons - 1)}f",
        f"mex 0 en 0 0 {NMOS.format(LATCH_FINS * (neurons - 1))}",
    ]
    # the bit line, read at its far end
    d += ["rb0 b_0 bq 17", "cb0 bq 0 0.1f"]
    off = on - reads.count("1")
    for i in range(segments):
        k = off * (i + 1) // segments - off * i // segments
        d += [
            f"rb{i + 1} b_{i} b_{i + 1} {M1_OHM * ROW * per}",
            f"cb{i + 1} b_{i + 1} 0 {M1_FF * ROW * per + DRAIN * k}f",
        ]
        if k:
            d.append(f"mo{i} b_{i + 1} 0 0 0 {NMOS.format(FINS * k)}")
    for n, connected in enumerate(reads):
        if connected == "1":
            d += [
                f"rc{n} b_{segments} z{n} {VIA}",
                f"cz{n} z{n} 0 {DRAIN / 2}f",
                f"ma{n} z{n} w{n}_8 so{n} 0 {NMOS.format(FINS)}",
                f"rs{n} so{n} 0 {STRAP}",
            ]
    # precharge, and a keeper that holds the line up while nothing pulls it down
    d += [
        f"mp bq p1 vblp vblp {PMOS.format(PRECHARGE_FINS)}",
        f"cpb bq 0 {2 * SIDE}f",
        f"xk vss vsensep bq bn INVx1{CELL}",
        f"mk1 km bn vsensep vdd {PMOS.format(1)}",
        f"mk2 bq bn km vdd {PMOS.format(1)}",
    ]
    # The latch: a low bit line pulls m up at any time, a high one pulls it down only while en is high. A neuron's two
    # latches share the transistor on en, since a weight is never both plus and minus: only one can have to fall.
    d += [
        f"ml1 m bq vsensep vdd {PMOS.format(LATCH_FINS)}",
        f"ml2 m bq mf 0 {NMOS.format(LATCH_FINS)}",
        f"ml3 mf en 0 0 {NMOS.format(LATCH_FINS)}",
        f"cm m 0 {DRAIN + 0.1}f",
        f"xm vss vsensep m mb INVx1{CELL}",
        f"mf1 fp mb vsensep vdd {PMOS.format(1)}",
        f"mf2 m mb fp vdd {PMOS.format(1)}",
        f"mf3 fn mb 0 0 {NMOS.format(1)}",
        f"mf4 m mb fn 0 {NMOS.format(1)}",
        f"xq vss vsensep mb q INVx1{CELL}",
        f"cq q 0 {load}f",
    ]
    d += [
        f".tran 0.5p {3 * PERIOD}p",
        ".print tran format=csv v(ck) v(w0_8) v(w1_8) v(p1) v(en) v(bq) v(m) v(q) "
        + " ".join(f"i(v{s})" for s in SUPPLIES),
        ".end",
    ]
    return "\n".join(d) + "\n"


def simulate(xyce: str, work: Path, name: str, text: str) -> dict[str, list[float]]:
    deck = work / f"{name}.cir"
    deck.write_text(text)
    out = work / f"{name}.cir.csv"
    out.unlink(missing_ok=True)
    r = subprocess.run([xyce, deck.name], cwd=work, capture_output=True, text=True)
    if r.returncode or not out.exists():
        raise SystemExit(f"{name}: {r.stdout[-1500:]}")
    rows = list(csv.reader(out.open()))
    return {k: [float(x[i]) for x in rows[1:]] for i, k in enumerate(rows[0])}


def crossing(d: dict, node: str, level: float, up: bool, after: float) -> float:
    t, v = d["TIME"], d[f"V({node})"]
    for i in range(1, len(t)):
        if t[i] > after * 1e-12 and (v[i - 1] < level <= v[i] if up else v[i - 1] > level >= v[i]):
            return (t[i - 1] + (level - v[i - 1]) / (v[i] - v[i - 1]) * (t[i] - t[i - 1])) * 1e12
    return float("nan")


def energy(d: dict, supply: str, start: float, end: float) -> float:
    t, i = d["TIME"], d[f"I({supply})"]
    return (
        -VDD
        * 1e15
        * sum((i[k] + i[k - 1]) / 2 * (t[k] - t[k - 1]) for k in range(1, len(t)) if start < t[k] * 1e12 <= end)
    )


def measure(xyce: str, work: Path, name: str, **kw) -> dict[str, float]:
    d = simulate(xyce, work, name, read_deck(**kw))
    half = VDD / 2
    # Two clocks, one read of each word line. Which comes first follows from the lines themselves.
    reads = {}
    for start in (PERIOD + LOW + 7.5, 2 * PERIOD + LOW + 7.5):
        first = crossing(d, "W0_8", half, True, start) < start + PERIOD / 2
        reads["one" if first else "zero"] = start
    out = {s + "_fj": energy(d, f"V{s.upper()}", PERIOD, 3 * PERIOD) / 2 for s in SUPPLIES}
    if kw["reads"] == "10":
        one, zero = reads["one"], reads["zero"]
        closing = one + PERIOD - LOW if one < zero else zero + PERIOD - LOW  # the falling clock edge between the reads
        out |= {
            "word_line": crossing(d, "W0_8", half, True, one) - one,
            "bit_line": crossing(d, "BQ", half, False, one) - one,
            "latch_open": crossing(d, "EN", half, True, one) - one,
            "rise": crossing(d, "Q", half, True, one) - one,
            "fall": crossing(d, "Q", half, False, zero) - zero,
            "rise_slew": crossing(d, "Q", 0.9 * VDD, True, one) - crossing(d, "Q", 0.1 * VDD, True, one),
            "fall_slew": crossing(d, "Q", 0.1 * VDD, False, zero) - crossing(d, "Q", 0.9 * VDD, False, zero),
            "latch_closed": crossing(d, "EN", half, False, closing) - closing,
            "word_line_off": crossing(d, "W0_8" if one < zero else "W1_8", half, False, closing) - closing,
            "precharge_on": crossing(d, "P1", half, False, closing) - closing,
        }
        if one < zero:
            out["precharged"] = crossing(d, "BQ", 0.95 * VDD, True, closing) - closing
    return out


def leakage(xyce: str, work: Path) -> float:
    """Current through a transistor of the array while its word line is low and its bit line charged, in nA."""
    deck = [
        "* one transistor that is off",
        ".include models.pm",
        ".options device temp=25",
        f"vb b 0 {VDD}",
        f"m1 b 0 0 0 {NMOS.format(FINS)}",
        ".tran 1p 100p",
        ".print tran format=csv i(vb)",
        ".end",
    ]
    return -simulate(xyce, work, "leakage", "\n".join(deck) + "\n")["I(VB)"][-1] * 1e9


def against_library(xyce: str, work: Path, platform: Path) -> None:
    """The inverter's delays at four points of the library's own table. That came from other models of the same cell."""
    library = (platform / "lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib").read_text()
    text = library[library.index(f"cell (INVx4{CELL})") :]

    def table(kind: str) -> tuple[list[float], list[float], list[list[float]]]:
        body = text[text.index(f"{kind} (") :]
        slews, loads = ([float(v) for v in re.search(rf'index_{i} \("([^"]+)"', body)[1].split(",")] for i in (1, 2))
        values = re.search(r"values \((.*?)\);", body, re.S)[1]
        return slews, loads, [[float(v) for v in row.split(",")] for row in re.findall(r'"([^"]+)"', values)]

    for i, j in ((1, 3), (2, 2), (2, 4), (3, 6)):
        slews, loads, fall = table("cell_fall")
        rise = table("cell_rise")[2]
        ramp = slews[i] / 0.8  # the library counts from 10% to 90%
        name = f"inverter_{i}_{j}"
        deck = [
            "* INVx4",
            ".include models.pm",
            ".include cells.sp",
            ".options device temp=25",
            f"vdd vdd 0 {VDD}",
            "vss vss 0 0",
            f"va a 0 pulse(0 {VDD} 200p {ramp}p {ramp}p 800p 2000p)",
            f"x1 vss vdd a y INVx4{CELL}",
            f"cl y 0 {loads[j]}f",
            ".tran 0.2p 2000p",
            ".print tran format=csv v(a) v(y)",
            ".end",
        ]
        d = simulate(xyce, work, name, "\n".join(deck) + "\n")
        half = VDD / 2
        down = crossing(d, "Y", half, False, 190) - crossing(d, "A", half, True, 190)
        up = crossing(d, "Y", half, True, 1000) - crossing(d, "A", half, False, 1000)
        falls, rises = f"{down:.1f} ps (library {fall[i][j]:.1f})", f"{up:.1f} ps ({rise[i][j]:.1f})"
        print(f"INVx4, slew {slews[i]:g} ps, load {loads[j]:g} fF: falls in {falls}, rises in {rises}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--xyce", default="Xyce")
    p.add_argument("--library", type=Path, default=HERE.parent / "wide-layer-layout/platforms/asap7")
    p.add_argument("--rows", type=int, nargs="+", default=list(WAIT))
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--work", type=Path, default=HERE / "out/spice")
    p.add_argument("--out", type=Path, default=HERE / "timing.json")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    prepare(HERE / "spice", a.work)
    against_library(a.xyce, a.work, a.library)
    jobs = {}
    for rows in a.rows:
        # 30% of the weights are +1. The slowest line of a few thousand has about four standard deviations more.
        mean, most = round(0.3 * rows), min(rows, round(0.3 * rows + 4 * (0.21 * rows) ** 0.5))
        for load in LOADS:
            jobs[rows, "slowest", load] = {"on": most, "reads": "10", "load": load}
        jobs |= {
            (rows, case, 0): {"on": mean, "reads": reads, "load": 0}
            for case, reads in (("changing", "10"), ("steady", "11"), ("idle", ""))
        }
    with ThreadPoolExecutor(a.jobs) as pool:
        names = {k: "_".join(map(str, k)) for k in jobs}
        done = dict(
            zip(
                jobs,
                pool.map(lambda k: measure(a.xyce, a.work, names[k], rows=k[0], neurons=a.neurons, **jobs[k]), jobs),
                strict=True,
            )
        )
    off = leakage(a.xyce, a.work)
    print(f"a transistor that is off: {off:.4f} nA", flush=True)
    out = json.loads(a.out.read_text()) if a.out.exists() else {}
    for rows in a.rows:
        slowest = [done[rows, "slowest", load] for load in LOADS]
        changing, steady, idle = (done[rows, case, 0] for case in ("changing", "steady", "idle"))
        for name, r in (
            ("slowest line", slowest[0]),
            ("typical line", changing),
            ("typical, always 1", steady),
            ("activation bit 0", idle),
        ):
            print(f"{rows} rows, {name}:", " ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
        entry = {
            "loads_ff": list(LOADS),
            **{k: [r[k] for r in slowest] for k in ("rise", "rise_slew", "fall", "fall_slew")},
            **PINS,
            # Delays for the simulation model. The fewest drains, the mean and the most lie one spread apart.
            "model_rise": round(2 * changing["rise"] - slowest[0]["rise"]),
            "model_spread": round(slowest[0]["rise"] - changing["rise"]),
            "model_fall": round(changing["fall"]),
            # Energy per clock of an array that is read or not, per falling bit line, and per changed output.
            "active_fj": sum(changing[f"{s}_fj"] for s in ("ctl", "wl", "pre", "en")),
            "idle_fj": sum(idle[f"{s}_fj"] for s in ("ctl", "wl", "pre", "en")),
            "fall_fj": steady["bl_fj"] + steady["sense_fj"],
            # In two clocks the line falls once and the output changes twice.
            "change_fj": (2 * (changing["bl_fj"] + changing["sense_fj"]) - (steady["bl_fj"] + steady["sense_fj"])) / 2,
            "off_pa": off * 1000,  # through each transistor on a charged bit line, all the time
        }
        out[str(rows)] = {k: [round(x, 2) for x in v] if isinstance(v, list) else round(v, 2) for k, v in entry.items()}
    a.out.write_text(json.dumps(dict(sorted(out.items(), key=lambda kv: int(kv[0]))), indent=1) + "\n")


if __name__ == "__main__":
    main()
