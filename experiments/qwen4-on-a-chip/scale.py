"""How many dies does one conversation at 10,000 tokens/s take, and how far does that scale?

An estimate, not a layout. The blocks are those of ../rom-block that read whole activations at once. For every kind of
matrix the script picks how deep its arrays are and whether they read whole activations, so that a token takes the time
it may and the area is the smallest. Dies are cut between layers, and the KV cache is in HBM beside each die.

    python scale.py
"""

import math
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from budget import (
    ARRAY,
    BITS,
    CLOCK,
    DIE_MM2,
    FIVE_LEVELS,
    GROUP,
    LEAK_W,
    MEMORY_GB_S,
    MEMORY_PJ_PER_BIT,
    PER_MATRIX,
    PER_MERGED,
    PER_NEURON,
    PER_READ,
    PICKED,
    SCALE_BITS,
    SHARED_CLOCK,
    SRAM_MIB_PER_MM2,
    Matrix,
)
from together import mean, measured

VOCABULARY = 248320
HBM_GB_S = MEMORY_GB_S["one stack of HBM3"]

# Laid out, whole activations, with a switch for the clock: (rows, inputs, matrices, µm² of the block per weight, clock
# in ns, fJ per weight and activation, W/mm² at 1 GHz of a block that waits, without the switch and with it)
# The block without a switch is 7% smaller with 64 rows. What it takes is spread over the area of the one with it.
WHOLE = [
    (256, 2048, 1, 5509.1 / 131072, 1.138, 53.1, 3.09, 0.00095),
    (64, 2048, 1, 15627.5 / 131072, 1.312, 40.8, 3.25, 0.00039),
    (256, 2048, 16, 31469.2 / 2097152, 1.099, 64.5, 0.273, 0.0002),
    (256, 512, 16, 8364.5 / 524288, 0.891, 92.6, 0.648, 0.00049),
    # Laid out with a switch only. What they would take without one is that of 16 matrices, which is too much.
    (256, 2048, 32, 57030.6 / 4194304, 1.147, 69.4, 0.273, 0.00018),
    (256, 512, 32, 14702.2 / 1048576, 0.971, 96.8, 0.648, 0.00039),
]
ALONE, SHARED = [w for w in WHOLE if w[2] == 1], [w for w in WHOLE if w[2] > 1]
ROWS = (16, 32, 64, 128, 256)
# What the arrays take per weight falls with their depth. Drawn with 64 and 256 rows, the others are on that line.
PER_ROW, DEEP = np.polyfit([1 / rows for rows in ARRAY], list(ARRAY.values()), 1)


def beside_arrays() -> np.ndarray:
    """µm² outside the arrays per neuron: for each weight read at once, and besides. All blocks count the same."""
    terms, found = [], []
    for rows, inputs, share, total, *_ in WHOLE:
        read = inputs / rows
        merging = read * (PER_MERGED / share + PER_MATRIX) if share > 1 else 0
        terms.append(np.array([read, 1]) / share / (total * inputs))
        found.append(((total - ARRAY[rows]) * inputs - merging) / (total * inputs))
    return np.linalg.lstsq(np.array(terms), np.array(found), rcond=None)[0]


WHOLE_READ, WHOLE_NEURON = beside_arrays()
ARRAY_CLOCK = 1.1  # ns, the fastest the arrays were simulated at

# Guesses.
REST_MM2 = 100  # of each die: attention arithmetic, control, interfaces to memory and to the other die
REST_US = 0.25  # per layer, for everything that is neither a matrix product nor the KV cache
CROSSING_US = 0.2  # from one die to the next
START = 6  # clocks to start a product, for the registers on the way and to hand over


@dataclass(frozen=True)
class Model:
    """Shapes from the published configurations of https://huggingface.co/Qwen."""

    name: str
    layers: int  # every fourth has sparse attention, the others linear attention
    hidden: int
    expert: int
    experts: int
    used: int  # experts per token
    linear: int  # heads
    sparse: int
    kv: int  # heads that keep keys and values
    sets: int = 16  # of adders for the experts of a layer
    mixing: bool = True  # Qwen4's mixing of four residual branches, and the index of its sparse attention
    # Ternary digits per weight of the experts, and how many of the weights have them. T-Qwen4's as a default.
    formats: tuple[tuple[int, float], ...] = ((1, 1 - FIVE_LEVELS), (2, FIVE_LEVELS))
    rest: int = 3  # digits per weight of what every token uses
    mixers: int = 0  # digits per weight of the mixing matrices, if not the same

    def parts(self) -> dict[str, tuple[list[Matrix], float]]:
        """Matrices by kind, and how many products of that kind wait for each other. Shapes as in budget.py."""
        n, d = self.layers, self.hidden
        full, wide = n // 4, self.linear * 128
        index = 640 * self.mixing
        found = {
            "attention, in": (
                [
                    Matrix("linear", d, 4096 + 2 * wide + 2 * self.linear, n - full),
                    Matrix("sparse", d, self.sparse * 512 + self.kv * 512 + index, full),
                ],
                n,
            ),
            "attention, out": ([Matrix("linear", wide, d, n - full), Matrix("sparse", self.sparse * 256, d, full)], n),
            "router": ([Matrix("router", d, self.experts, n, digits=6)], n),
            "output head": ([Matrix("head", d, VOCABULARY, 1)], 1),
        }
        if self.mixing:
            times = 2 * n + 1
            found["mixing, down"] = ([Matrix("down", 4 * d, 256, times), Matrix("weights", 4 * d, 4, 2 * n)], times)
            found["mixing, up"] = ([Matrix("up", 256, 4 * d, times)], times)
        share = self.experts // self.sets
        experts = [
            Matrix("shared, up", d, 2 * self.expert + 1, n, self.rest),
            Matrix("shared, down", self.expert, d, n, self.rest),
        ]
        for digits, part in self.formats:
            copies = n * self.experts * part
            experts += [
                Matrix("up", d, 2 * self.expert, copies, digits, share=share),
                Matrix("down", self.expert, d, copies, digits, share=share),
            ]
        for kind, (matrices, times) in found.items():
            digits = self.mixers if self.mixers and kind.startswith("mixing") else self.rest
            found[kind] = ([replace(m, digits=digits) if m.digits == 3 else m for m in matrices], times)
        # The down product of one turn overlaps with the up product of the next.
        found["experts"] = (experts, n * (1 + turns(self.experts, self.sets, self.used)))
        return found

    @property
    def weights(self) -> float:
        """Parameters, with the token embedding and without the n-gram table and what turns it into features."""
        return sum(m.weights for matrices, _ in self.parts().values() for m in matrices) + self.hidden * VOCABULARY

    @property
    def state_mm2(self) -> float:
        """The state of the linear attention of one conversation, 16 bits, in SRAM."""
        return (self.layers - self.layers // 4) * self.linear * 128 * 128 * 2 / 2**20 / SRAM_MIB_PER_MM2

    def cache_bytes(self, context: int) -> int:
        """Keys and values that a token reads from the KV cache, 8 bits each."""
        return self.layers // 4 * 2 * self.kv * 256 * context


QWEN4 = Model("Qwen4-35B-A3B", 40, 2048, 512, 256, 8, 32, 16, 2)
LARGER = [
    Model("Qwen3.5-122B-A10B", 48, 3072, 1024, 256, 8, 64, 32, 2),
    Model("Qwen3.5-397B-A17B", 60, 4096, 1024, 512, 10, 64, 32, 2, sets=32),
    Model("Qwen3.8-2.4T-A95B", 92, 8192, 2048, 512, 10, 128, 64, 4, sets=32),
]


@cache
def by_chance(experts: int, sets: int, used: int) -> float:
    """Turns that a layer takes on average, if every choice of experts were equally likely."""
    share, none = experts // sets, 0.0
    for most in range(used):  # the chance that no set has more than this many of the chosen
        ways = [1] + [0] * used  # to choose 0, 1, … experts from the sets so far
        for _ in range(sets):
            ways = [sum(math.comb(share, i) * ways[n - i] for i in range(min(most, n) + 1)) for n in range(used + 1)]
        none += ways[used] / math.comb(experts, used)
    return used - none


@cache
def turns(experts: int, sets: int, used: int) -> float:
    """As by_chance, less what sets learned from our recording saved for Qwen4 with 16 experts per set."""
    saved = (mean(measured()["by pairs"][16]) - 1) / (by_chance(256, 16, 8) - 1)
    return 1 + (by_chance(experts, sets, used) - 1) * saved


def mm2(m: Matrix, rows: int, take: int) -> float:
    """As Matrix.mm2, for any depth and for arrays that are read for one activation bit or for all 8."""
    read, cells = m.inputs / rows, m.digits + SCALE_BITS / GROUP
    per_read, per_neuron = (WHOLE_READ, WHOLE_NEURON) if take == BITS else (PER_READ, PER_NEURON)
    neuron = m.digits * (per_read * read + per_neuron) + per_neuron
    if m.share > 1:
        neuron += cells * read * (PER_MERGED + PER_MATRIX * m.share)
    return (m.inputs * cells * (DEEP + PER_ROW / rows) + neuron / m.share) * m.outputs * m.copies / 1e6


def clock_ns(m: Matrix, rows: int, take: int) -> float:
    """More weights per read make a deeper adder tree with longer wires. Above 32 that is a guess."""
    if take == 1:
        return SHARED_CLOCK if m.share > 1 else CLOCK[256 if rows == 256 else 64]
    narrow = max(w[4] for w in WHOLE if w[0] == 256)  # 8 weights of each neuron per read, or 2
    wide = max(w[4] for w in WHOLE if w[0] == 64)  # 32
    return max(ARRAY_CLOCK, narrow + (wide - narrow) / 2 * math.log2(m.inputs / rows / 8))


def product_us(matrices: list[Matrix], rows: int, take: int) -> float:
    return max((rows * BITS / take + START) * clock_ns(m, rows, take) for m in matrices) / 1000


@dataclass(frozen=True)
class Plan:
    us: float = 0.0
    mm2: float = 0.0
    chosen: tuple[tuple[str, int, int], ...] = ()  # kind of matrix, rows, activation bits per read


def plans(model: Model, limit_us: float = math.inf) -> list[Plan]:
    """Every plan that no other beats in both time and area, the fastest first."""
    best = [Plan()]
    for kind, (matrices, times) in model.parts().items():
        options = [
            Plan(
                times * product_us(matrices, rows, take),
                sum(mm2(m, rows, take) for m in matrices),
                ((kind, rows, take),),
            )
            for rows in ROWS
            for take in (1, BITS)
            if all(m.inputs >= 2 * rows for m in matrices)
        ]
        joined = [Plan(a.us + b.us, a.mm2 + b.mm2, a.chosen + b.chosen) for a in best for b in options]
        best, least = [], math.inf
        for plan in sorted((j for j in joined if j.us <= limit_us), key=lambda j: (j.us, j.mm2)):
            if plan.mm2 < least:
                best.append(plan)
                least = plan.mm2
    return best


def waiting_us(model: Model, stacks: int, dies: int, context: int = PICKED) -> float:
    """What a token waits for besides matrix products."""
    reading = model.cache_bytes(context) / (stacks * HBM_GB_S) / 1e3
    return reading + REST_US * model.layers + CROSSING_US * (dies - 1)


def dies_for(model: Model, mm2: float) -> int:
    """Whole layers on each die. A layer larger than a die is cut."""
    room, layer = DIE_MM2 - REST_MM2, mm2 / model.layers
    return math.ceil(model.layers / (room // layer)) if layer <= room else math.ceil(mm2 / room)


@cache
def smallest(model: Model, speed: float = 10_000, stacks: int = 1) -> tuple[int, float, Plan] | None:
    """Dies, mm² for weights and state, and the plan. None if no number of dies is fast enough."""
    dies = 1
    while True:
        found = plans(model, 1e6 / speed - waiting_us(model, stacks, dies))
        if not found:
            return None
        area = found[-1].mm2 + model.state_mm2
        if dies_for(model, area) <= dies:
            return dies, area, found[-1]
        dies = dies_for(model, area)


def largest(dies: int, stacks: int, sets: int, most: int = 32) -> Model | None:
    """Qwen4 with as many experts as fit, up to `most` on each set of adders."""
    low, high = 0, most
    while low < high:
        middle = (low + high + 1) // 2
        found = smallest(replace(QWEN4, experts=sets * middle, sets=sets), stacks=stacks)
        low, high = (middle, high) if found and found[0] <= dies else (low, middle - 1)
    return replace(QWEN4, experts=sets * low, sets=sets) if low else None


def nine_levels(part: float, rest: int = 3) -> Model:
    """Qwen4 with this part of the expert weights at nine levels, two digits, and the others ternary."""
    return replace(QWEN4, formats=((1, 1 - part), (2, part)), rest=rest)


def most_nine_levels(stacks: int, rest: int = 3, dies: int = 2) -> float:
    """The largest part of the expert weights, in whole percent, that can have nine levels on this many dies."""
    low, high = 0, 100
    while low < high:
        middle = (low + high + 1) // 2
        found = smallest(nine_levels(middle / 100, rest), stacks=stacks)
        low, high = (middle, high) if found and found[0] <= dies else (low, middle - 1)
    return low / 100


def with_experts(billions: float) -> list[Model]:
    """Qwen4 with only more experts, 16 to 32 on each set of adders."""
    found = []
    for sets in (16, 32, 64, 128):
        enough = (replace(QWEN4, experts=sets * share, sets=sets) for share in range(16, 33))
        found += [next((m for m in enough if m.weights >= (billions - 0.3) * 1e9), None)]
    return [m for m in found if m]


def power(model: Model, plan: Plan) -> tuple[float, float, float, float]:
    """Joules per token in products, watts of blocks that all wait, without switches and with, watts the arrays leak."""
    joules = without = switched = held = 0.0
    chosen = {kind: (rows, take) for kind, rows, take in plan.chosen}
    for kind, (matrices, _) in model.parts().items():
        rows, take = chosen[kind]
        for m in matrices:
            # Between and beyond the layouts: on a line through 1 / inputs if shared, through the depth if not.
            x, laid = (1 / m.inputs, SHARED) if m.share > 1 else (rows, ALONE)
            if m.share > 1:
                laid = [w for w in SHARED if w[2] == (32 if m.share > 16 else 16)]
            at = [1 / w[1] if m.share > 1 else w[0] for w in laid]
            energy, *waiting = (np.polyval(np.polyfit(at, [w[i] for w in laid], 1), x) for i in (5, 6, 7))
            part = model.used / model.experts if m.share > 1 else 1
            joules += m.weights * m.digits * part * energy * 1e-15 * (1 if take == BITS else 126 / 53)
            ghz_mm2 = mm2(m, rows, take) / clock_ns(m, rows, take)
            without, switched = without + ghz_mm2 * waiting[0], switched + ghz_mm2 * waiting[1]
            held += m.weights * (m.digits + SCALE_BITS / GROUP)
    return joules, without, switched, held * LEAK_W


def main() -> None:
    print("µm² per weight, whole activations:  laid out, formula")
    for rows, inputs, share, total, *_ in WHOLE:
        one = Matrix("", inputs, 1, 1, digits=1, share=share)
        # The formula adds what scale factors need, which the laid out blocks do not have.
        extra = inputs * SCALE_BITS / GROUP * (DEEP + PER_ROW / rows) + WHOLE_NEURON / share
        extra += SCALE_BITS / GROUP * inputs / rows * (PER_MERGED + PER_MATRIX * share) / share if share > 1 else 0
        fit = (mm2(one, rows, BITS) * 1e6 - extra) / inputs
        print(f"  {inputs:5} inputs, {rows:3} rows, {share:2} matrices {total:16.4f} {fit:9.4f}")

    print("\nQwen4 at 10,000 tokens/s for one conversation")
    for stacks in (1, 2, 4):
        dies, area, plan = smallest(QWEN4, stacks=stacks)
        joules, without, switched, leak = power(QWEN4, plan)
        moved = QWEN4.cache_bytes(PICKED) * 8 * MEMORY_PJ_PER_BIT * 1e-12
        print(f"  {stacks} stacks of HBM3 per die: {dies} dies, {area:.0f} mm² for weights and state")
        print(f"    {plan.us:.0f} µs of products, {waiting_us(QWEN4, stacks, dies):.0f} µs for the rest")
        print(f"    {joules * 1e3:.2f} mJ in products, {moved * 1e3:.2f} for keys and values, arrays leak {leak:.1f} W")
        print(
            f"    products {joules * 1e4:.1f} W. Blocks that wait: {without:.0f} W, or {switched:.2f} W with switches"
        )
        print("    rows, bits per read: " + ", ".join(f"{k} {rows}, {take}" for k, rows, take in plan.chosen))
        fastest = plans(QWEN4)[0].us + waiting_us(QWEN4, stacks, dies)
        print(f"    with any number of dies at most {1e6 / fastest:,.0f} tokens/s")

    print("\nQwen4 with better weights: digits per expert weight, digits of the rest, mm² and dies")
    print("  stacks per die, experts on each set of adders:   1, 16      2, 16      2, 32")
    ternii = replace(QWEN4, formats=((2, 1 - 26 / 120), (3, 26 / 120)))  # 27 levels in the down matrices of 26 layers
    for name, model in (
        ("T-Qwen4 8.9 GB, as so far", QWEN4),
        ("half of the experts at 9 levels", nine_levels(0.5)),
        ("all experts at 9 levels", nine_levels(1)),
        ("all experts at 9, the rest at 81", nine_levels(1, 4)),
        ("Ternii TR2.54-GK", ternii),
    ):
        digits = sum(digits * part for digits, part in model.formats)
        found = [smallest(replace(model, sets=sets), stacks=stacks) for stacks, sets in ((1, 16), (2, 16), (2, 8))]
        print(f"  {name:34} {digits:.2f}  {model.rest}   " + "   ".join(f"{f[1]:5.0f} {f[0]}" + " " for f in found))
    for stacks in (1, 2):
        most = ", ".join(f"{most_nine_levels(stacks, rest):.0%} if the rest has {3**rest}" for rest in (2, 3, 4))
        print(f"  on 2 dies with {stacks} stacks each, experts at 9 levels: {most}")

    # Ternii's kind of mix, with as many matrices at 27 levels as fit.
    for part in range(30, -1, -1):
        found = smallest(replace(QWEN4, formats=((2, 1 - part / 100), (3, part / 100)), sets=8), stacks=2)
        if found[0] <= 2:
            break
    print(f"  on 2 dies with 2 stacks each and 32 experts per set: {part}% at 27 levels, the others at 9")

    for mixers in (3, 4, 6):
        dies, area, _ = smallest(replace(nine_levels(1), sets=8, mixers=mixers), stacks=2)
        print(f"    all at 9 levels and mixing matrices with {mixers} digits: {area:.0f} mm² on {dies} dies")

    print("\nThe largest Qwen4 with only more experts, up to 32 on each set of adders")
    for dies in (2, 3, 4):
        row = [max(filter(None, (largest(dies, s, n) for n in (16, 32))), key=lambda m: m.weights) for s in (1, 2, 4)]
        print(f"  {dies} dies, 1, 2, 4 stacks each: " + ", ".join(f"{m.weights / 1e9:.0f} B" for m in row))

    print("\nDoubling Qwen4 with only more experts, one stack per die")
    for billions in (35, 70, 140, 280):
        dies, area, model = min((*smallest(m)[:2], m) for m in with_experts(billions))
        share = model.experts // model.sets
        text = f"{dies:2} dies, {area:5.0f} mm², {model.experts} experts per layer, {share} on each set"
        print(f"  {billions:3} B: {text}")

    print(f"\nLarger models as published, if their full attention read only {PICKED} tokens as Qwen4's does")
    for model, speed in zip(LARGER, (10_000, 10_000, 5_000), strict=True):
        model = replace(model, mixing=False)
        for stacks in (1, 2, 4):
            found = smallest(model, speed, stacks)
            text = "not possible"
            if found:
                joules, without, switched, leak = power(model, found[2])
                text = f"{found[0]:3} dies, {found[1]:6.0f} mm², {joules * speed:3.0f} W in products, "
                text += f"arrays leak {leak:.0f} W, blocks that wait {without / 1e3:.1f} kW, "
                text += f"or {switched:.0f} W with switches"
            print(f"  {model.name}, {speed:,} tokens/s, {stacks} stacks per die: {text}")
        slow = 1e6 / waiting_us(model, 4, model.layers, 131072)
        print(f"    reading all of 131,072 tokens instead, 4 stacks: never above {slow:.0f} tokens/s")


if __name__ == "__main__":
    main()
