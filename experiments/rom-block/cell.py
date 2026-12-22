"""Draw a mask-programmed ternary bit cell in ASAP7 and check it against the design rules it touches.

One transistor holds one weight. Its drain is connected to the plus bit line, to the minus bit line, or to neither, by
where a V0 via is placed: that one mask is the whole program. Word lines are gates, 1.5 gate pitches apart: two
transistors share a source, and a gate tied to ground separates the drains of neighbours. Bit lines are M1, along the
fins. The rules are those of the ASAP7 manual (asap7_drm_201207a), by the manual's names. Only the array itself is
checked: not wells, taps, density, or what connects to its edges.
"""

import argparse
from pathlib import Path

import klayout.db as kdb
import numpy as np

# Layer numbers of the manual, table 2.1.1 to 2.3.1. All sizes in nanometres.
LAYERS = {"FIN": 2, "GATE": 7, "ACTIVE": 11, "NSELECT": 12, "SDT": 88, "LISD": 17, "V0": 18, "M1": 19, "BOUNDARY": 100}
CPP, FIN = 54, 27
ROW = 3 * FIN  # one neuron: two fins of transistor, one of space
TRACKS = {1: 22.5, -1: 58.5}  # the two bit lines in a row, by the weight that uses them
GROUND = FIN  # after every GROUND_EVERY neurons, a ground line that ties the source straps
GROUND_EVERY = 8


def array_size(neurons: int, words: int) -> tuple[float, float]:
    """Width along the bit lines, height along the word lines, in nm."""
    return 1.5 * CPP * words, ROW * neurons + GROUND * -(-neurons // GROUND_EVERY)


def draw(weights: np.ndarray) -> kdb.Layout:
    """The array for `weights`, neurons × words. An even number of words."""
    neurons, words = weights.shape
    layout = kdb.Layout()
    layout.dbu = 0.00025
    top = layout.create_cell("rom")
    shapes = {name: top.shapes(layout.layer(number, 0)) for name, number in LAYERS.items()}

    def box(layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        shapes[layer].insert(kdb.DBox(x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000))

    width, height = array_size(neurons, words)
    box("BOUNDARY", 0, 0, width, height)
    box("NSELECT", -CPP, -FIN, width + CPP, height + FIN)
    for i in range(round(height / FIN) + 1):
        y = FIN * i
        box("FIN", -CPP, y - 3.5, width + CPP, y + 3.5)
    for i in range(round(width / CPP)):
        x = CPP * (i + 0.5)
        box("GATE", x - 10, -FIN, x + 10, height + FIN)
    for i in range(words // 2 + 1):  # one source strap for two word lines, along them
        x = 3 * CPP * i
        box("LISD", x - 12, 0, x + 12, height)
    for neuron in range(neurons):
        y = ROW * neuron + GROUND * (neuron // GROUND_EVERY)
        low, high = y + FIN / 2, y + 5 * FIN / 2
        box("ACTIVE", -25 - 10, low, width + 25 + 10, high)
        for track in TRACKS.values():
            box("M1", 0, y + track - 9, width, y + track + 9)
        for i in range(words // 2 + 1):
            box("SDT", 3 * CPP * i - 12, low, 3 * CPP * i + 12, high)
        for word in range(words):
            x = 3 * CPP * (word // 2) + CPP * (1 + word % 2)
            box("SDT", x - 12, low, x + 12, high)
            box("LISD", x - 12, low, x + 12, high)
            if weight := int(weights[neuron, word]):
                box("V0", x - 9, y + TRACKS[weight] - 9, x + 9, y + TRACKS[weight] + 9)
        if neuron % GROUND_EVERY == GROUND_EVERY - 1 or neuron == neurons - 1:
            y += ROW + GROUND / 2
            box("M1", -14, y - 9, width + 14, y + 9)
            for i in range(words // 2 + 1):
                box("V0", 3 * CPP * i - 9, y - 9, 3 * CPP * i + 9, y + 9)
    return layout


def check(layout: kdb.Layout) -> dict[str, int]:
    """Violations of each rule. Straight edges only: the array has no bends."""
    top, dbu = layout.top_cell(), layout.dbu
    r = {name: kdb.Region(top.begin_shapes_rec(layout.layer(n, 0))).merged() for name, n in LAYERS.items()}

    def nm(value: float) -> int:
        return round(value / 1000 / dbu)

    def across(pairs: kdb.EdgePairs, horizontal: bool) -> int:
        """Only pairs of edges that face each other along x (or along y)."""
        return sum((abs(p.first.dy()) > abs(p.first.dx())) == horizontal for p in pairs.each())

    def not_exactly(region: kdb.Region, value: float, horizontal: bool) -> int:
        return sum((s.bbox().width() if horizontal else s.bbox().height()) != nm(value) for s in region.each())

    def off_pitch(region: kdb.Region, value: float, horizontal: bool) -> int:
        c = sorted({(s.bbox().center().x if horizontal else s.bbox().center().y) for s in region.each()})
        return sum(b - a != nm(value) for a, b in zip(c, c[1:], strict=False))

    def outside(inner: kdb.Region, outer: kdb.Region, x: float, y: float) -> int:
        """Shapes of `inner` that stick out of `outer` once they are grown by x and y."""
        return inner.sized(nm(x), nm(y), 2).not_inside(outer).count()

    projection = kdb.Region.Projection
    space = {n: r[n].space_check(nm(31), False, projection) for n in ("ACTIVE", "SDT", "LISD", "M1", "V0")}

    def closer(layer: str, value: float, horizontal: bool, short: bool | None = None) -> int:
        """Facing edges nearer than `value`. short: both edges up to 36 nm (tips), or both longer (sides)."""
        count = 0
        for p in space[layer].each():
            if (abs(p.first.dy()) > abs(p.first.dx())) != horizontal or p.distance() >= nm(value):
                continue
            tips = [e.length() <= nm(36) for e in (p.first, p.second)]
            count += short is None or (all(tips) if short else not any(tips))
        return count

    channel = r["GATE"] & r["ACTIVE"]
    drains = r["LISD"].interacting(r["SDT"])
    return {
        "FIN.W.1": not_exactly(r["FIN"], 7, False),
        "FIN.S.1": off_pitch(r["FIN"], 27, False),
        "GATE.W.1": not_exactly(r["GATE"], 20, True),
        "GATE.S.1": off_pitch(r["GATE"], 54, True),
        "GATE.ACTIVE.EX.1": outside(channel, r["GATE"], 0, 4),
        "GATE.ACTIVE.EX.2": outside(channel, r["ACTIVE"], 25, 0),
        "ACTIVE.W.1": across(r["ACTIVE"].width_check(nm(27)), False),
        "ACTIVE.W.2": sum(s.bbox().height() % nm(27) != 0 for s in r["ACTIVE"].each()),
        "ACTIVE.S.1": closer("ACTIVE", 27, False),
        "ACTIVE.FIN.EX.1": outside(r["FIN"] & r["ACTIVE"], r["ACTIVE"], 0, 10),
        "SDT.W.1": across(r["SDT"].width_check(nm(24)), True),
        "SDT.S.1": closer("SDT", 30, True),
        "SDT.GATE.S.2": r["SDT"].separation_check(r["GATE"], nm(5)).count() + (r["SDT"] & r["GATE"]).count(),
        "SDT.LISD.AUX.4": outside(r["SDT"], r["LISD"], 0, 0),
        "SDT.ACTIVE.AUX.2": outside(r["SDT"], r["ACTIVE"], 0, 0),
        "LISD.W.1": r["LISD"].width_check(nm(24)).count(),
        "LISD.S.1": closer("LISD", 18, True, short=False),
        "LISD.S.3": closer("LISD", 27, False, short=True),
        "LISD.A.1": drains.with_area(0, 648 * nm(1) ** 2, False).count(),
        "V0.W.1": not_exactly(r["V0"], 18, True) + not_exactly(r["V0"], 18, False),
        "V0.S.1": closer("V0", 18, True) + closer("V0", 18, False),
        "V0.S.2": corner(r["V0"], nm(23)),
        "V0.LISD.EN.2": outside(r["V0"], r["LISD"], 3, 0),
        "V0.M1.EN.1": outside(r["V0"], r["M1"], 5, 0),
        "M1.W.1": r["M1"].width_check(nm(18)).count(),
        "M1.S.1": closer("M1", 18, False, short=False),
    }


def read_back(layout: kdb.Layout, neurons: int, words: int) -> np.ndarray:
    """The weights a drawing holds, from the transistors and connections in it. Fails if it holds anything else."""
    top = layout.top_cell()
    l2n = kdb.LayoutToNetlist(kdb.RecursiveShapeIterator(layout, top, []))
    r = {n: l2n.make_layer(layout.layer(LAYERS[n], 0), n) for n in ("GATE", "ACTIVE", "SDT", "LISD", "V0", "M1")}
    channel, ends = r["GATE"] & r["ACTIVE"], r["ACTIVE"] - r["GATE"]
    l2n.register(ends, "ends")
    parts = {"SD": ends, "G": channel, "tS": ends, "tD": ends, "tG": r["GATE"]}
    l2n.extract_devices(kdb.DeviceExtractorMOS3Transistor("nmos"), parts)
    for layer in (ends, *r.values()):
        l2n.connect(layer)
    for a, b in ((ends, r["SDT"]), (r["SDT"], r["LISD"]), (r["LISD"], r["V0"]), (r["V0"], r["M1"])):
        l2n.connect(a, b)
    l2n.extract_netlist()

    def net(layer: str, x: float, y: float) -> int:
        return l2n.probe_net(r[layer], kdb.DPoint(x / 1000, y / 1000)).cluster_id

    lines = {
        net("M1", CPP, ROW * n + GROUND * (n // GROUND_EVERY) + t): (n, w)
        for n in range(neurons)
        for w, t in TRACKS.items()
    }
    gates = {net("GATE", 3 * CPP * (w // 2) + CPP * (0.5 + 2 * (w % 2)), 0): w for w in range(words)}
    ground = net("M1", CPP, ROW * min(neurons, GROUND_EVERY) + GROUND / 2)
    if len(lines) != 2 * neurons or len(gates) != words or ground in lines:
        raise SystemExit("two lines of the array touch")
    weights, transistors, drains = np.zeros((neurons, words), int), 0, set()
    for device in l2n.netlist().circuit_by_name("rom").each_device():
        gate, *sides = (device.net_for_terminal(t).cluster_id for t in ("G", "S", "D"))
        if gate not in gates:
            continue  # between the drains of two neighbours, always off
        if ground not in sides:
            raise SystemExit("a transistor has no ground")
        sides.remove(ground)
        transistors += 1
        drains.add(sides[0])
        if sides[0] in lines:
            neuron, weight = lines[sides[0]]
            weights[neuron, gates[gate]] += weight
    if transistors != neurons * words or len(drains - set(lines)) != (weights == 0).sum():
        raise SystemExit("transistors are missing, or drains touch")
    return weights


def corner(region: kdb.Region, distance: int) -> int:
    """Pairs of shapes nearer than `distance` in a straight line, corners included."""
    return region.space_check(distance, False, kdb.Region.Euclidian).count()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--words", type=int, default=64)
    p.add_argument("--out", type=Path, default=Path("rom.gds"))
    a = p.parse_args()
    weights = np.random.default_rng(1).choice([-1, 0, 1], p=[0.3, 0.4, 0.3], size=(a.neurons, a.words))
    layout = draw(weights)
    layout.write(str(a.out))
    if not np.array_equal(read_back(layout, a.neurons, a.words), weights):
        raise SystemExit("the drawing holds other weights")
    broken = {rule: n for rule, n in check(layout).items() if n}
    width, height = array_size(a.neurons, a.words)
    print(
        f"cell {1.5 * CPP * ROW * 1e-6:.5f} um2, array {width / 1000:.3f} x {height / 1000:.3f} um, "
        f"{width * height / weights.size * 1e-6:.5f} um2 per weight, violations: {broken or 'none'}"
    )


if __name__ == "__main__":
    main()
