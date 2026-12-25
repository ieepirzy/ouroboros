"""Does Qwen4-35B-A3B fit on one die, with every weight in mask ROM?

An estimate, not a layout. Shapes come from the published checkpoint, and area and clock from the ROM blocks laid out in
../rom-block. The memory for a conversation and the cost of scale factors are estimates.

    python budget.py             # the tables in the README
    python budget.py --share 8   # list the parts with 8 experts on each set of adders
"""

import argparse
from dataclasses import dataclass, replace

import numpy as np
from together import mean, measured, recorded
from usage import EXPERTS, LAYERS, PER_TOKEN, covered, hottest, load

DIE_MM2 = 815  # Taalas HC1, close to the largest a lithography machine can expose
BITS = 8  # activation bits, one per clock

# Laid out: (rows, inputs, µm² of the whole block per weight, µm² per weight inside the arrays, clock in ns).
# The first two are new, see README.md. The others are in ../rom-block/README.md.
LAYOUTS = [
    (256, 512, 1484.5 / 32768, 0.01156, 1.047),
    (256, 2048, 3057.6 / 131072, 0.01156, 1.385),
    (256, 2560, 3557.3 / 163840, 0.01156, 1.404),
    (64, 2560, 6307.9 / 163840, 0.01691, 1.767),
]
ARRAY = {rows: array for rows, _, _, array, _ in LAYOUTS}
CLOCK = {rows: clock for rows, _, _, _, clock in LAYOUTS}  # the slowest of each depth comes last
# What a neuron needs outside the arrays grows with the weights it reads per clock.
PER_READ, PER_NEURON = np.polyfit(
    *zip(*[(n / rows, (total - array) * n) for rows, n, total, array, _ in LAYOUTS if rows == 256], strict=True), 1
)
# Laid out with several matrices on one set of adders: (inputs, matrices, µm² of the whole block per weight). 256 rows.
SHARED = [
    (512, 4, 2777.7 / 131072),
    (512, 8, 4333.9 / 262144),
    (512, 16, 7614.2 / 524288),
    (2048, 4, 8280.3 / 524288),
    (2048, 8, 14990.6 / 1048576),
    (2048, 16, 28182.9 / 2097152),
]
SHARED_CLOCK = 1.16  # ns, the slowest of them
# Merging the matrices adds registers, and gates for each of them, to every weight that is read.
PER_MERGED, PER_MATRIX = np.linalg.lstsq(
    np.array([[n / 256, share * n / 256] for n, share, _ in SHARED]),
    np.array([(total - ARRAY[256]) * n * share - PER_READ * n / 256 - PER_NEURON for n, share, total in SHARED]),
    rcond=None,
)[0]
# Measured on placed gates: fJ per weight and activation bit, by inputs. 256 rows, one matrix or 16 on a set of adders.
# A narrow matrix pays more, because the running total of a neuron is spread over fewer weights per clock.
ENERGY = {1: {512: 30.0, 2048: 15.8, 2560: 15.7}, 16: {512: 37.7, 2048: 24.8}}
JOULES = {
    share: np.polyfit([256 / n for n in measured], [fj * 1e-15 for fj in measured.values()], 1)
    for share, measured in ENERGY.items()
}
# A bit line is charged even when nothing is read, and every transistor on it leaks: 0.0504 nA at 0.7 V and 25 °C, from
# ../rom-block/read.py. 60% of the ternary weights have one. Drivers and logic leak too and are not counted.
LEAK_W = 0.6 * 0.0504e-9 * 0.7
LOGIC_UM2 = 0.156  # per ternary weight, logic shared for energy

# Estimates.
GROUP, SCALE_BITS = 128, 8  # one 8-bit scale factor per 128 weights, as in T-Qwen4
SRAM_MIB_PER_MM2 = 24.7 / 8  # WikiChip's estimate for TSMC N7

# A conversation is two things. The state of the 30 linear attention layers never grows, and every token reads and
# rewrites all of it. It stays on the die, at 16 bits. The KV cache of the 10 sparse attention layers grows with every
# token. It goes to memory chips beside the die, at 8 bits: a key and a value, and an index entry per 4 tokens.
STATE_BYTES = 30 * 32 * 128 * 128 * 2
KEY_VALUE_BYTES, INDEX_BYTES = 10 * (512 + 512), 10 * 128 // 4  # per token of the conversation
PICKED = 2048  # a layer searches the whole index, then reads the keys and values of this many tokens
CONTEXTS = (8192, 131072, 1048576)  # the last is the longest the model allows
MEMORY_GB_S = {"256 bits of LPDDR5X-8533": 256 / 8 * 8.533, "one stack of HBM3": 1024 / 8 * 6.4}  # peak
MEMORY_PJ_PER_BIT = 3.9  # HBM2, https://doi.org/10.1145/3123939.3124545


@dataclass(frozen=True)
class Matrix:
    name: str
    inputs: int
    outputs: int
    copies: int
    digits: int = 3  # ternary digits per weight: 27 levels, as in T-Qwen4 for everything but the experts
    rows: int = 256
    share: int = 1  # matrices that take turns on one set of adders

    @property
    def weights(self) -> int:
        return self.inputs * self.outputs * self.copies

    @property
    def mm2(self) -> float:
        cells, read = self.digits + SCALE_BITS / GROUP, self.inputs / self.rows
        neuron = self.digits * (PER_READ * read + PER_NEURON)
        neuron += PER_NEURON  # one more running total, to apply the scale factors and join the digits
        if self.share > 1:
            neuron += cells * read * (PER_MERGED + PER_MATRIX * self.share)
        per_output = self.inputs * cells * ARRAY[self.rows] + neuron / self.share
        return per_output * self.outputs * self.copies / 1e6

    @property
    def joules(self) -> float:
        """Energy to use every weight once. Scale factors are not counted."""
        per_bit = np.polyval(JOULES[16 if self.share > 1 else 1], self.rows / self.inputs)
        return self.weights * self.digits * BITS * per_bit


ALWAYS = [
    Matrix("Output head", 2048, 248320, 1),
    Matrix("Linear attention, in", 2048, 8192 + 4096 + 32 + 32, 30),
    Matrix("Linear attention, out", 4096, 2048, 30),
    Matrix("Sparse attention, in", 2048, 8192 + 512 + 512 + 640, 10),
    Matrix("Sparse attention, out", 4096, 2048, 10),
    Matrix("Mixing before each block, down", 8192, 256, 81),
    Matrix("Mixing before each block, up", 256, 8192, 81),
    Matrix("Mixing, weight of each branch", 8192, 4, 80),
    Matrix("Shared expert, up", 2048, 1024 + 1, 40),
    Matrix("Shared expert, down", 512, 2048, 40),
    Matrix("Router", 2048, 256, 40, digits=6),
    Matrix("n-gram features, in", 2048, 8192 + 2048, 1),
]
# From the checkpoint's own tensor list. The n-gram table and the token embedding are read, not multiplied.
VECTORS, EMBEDDING, NGRAM, DRAFT, VISION = 1_717_376, 508_559_360, 20_480_458_752, 858_624_768, 446_571_248
CHECKPOINT = 56_823_261_808
FIVE_LEVELS = 16.8 / (16.8 + 75.1)  # the share of T-Qwen4's expert weights with levels -2 to 2: two digits
EXPERT_BITS = 1.69 * (1 - FIVE_LEVELS) + 2.5 * FIVE_LEVELS  # stored bits per expert weight, scale factors included
HALF = EXPERTS // 2
BROAD = ("unsloth", "bartowski")  # the two texts that spread their use most evenly
WAITS = ("by use", "by pairs", "by pairs, new kind", "writing, by pairs", "writing, by pairs of both")


def experts(share: int, digits: int | None = None) -> list[Matrix]:
    """The routed experts. By default most are ternary and some have five levels."""
    n = LAYERS * EXPERTS
    two = round(n * FIVE_LEVELS)
    kinds = [(n, digits)] if digits else [(n - two, 1), (two, 2)]
    return [
        matrix
        for copies, d in kinds
        for matrix in (
            Matrix(f"Experts, {d} digit{'s' * (d > 1)}, up", 2048, 1024, copies, d, share=share),
            Matrix(f"Experts, {d} digit{'s' * (d > 1)}, down", 512, 2048, copies, d, share=share),
        )
    ]


def mm2(parts: list[Matrix]) -> float:
    return sum(part.mm2 for part in parts)


def token_us(often: np.ndarray, mixing_rows: int = 256, share: int = 16) -> float:
    """Time for one token to pass through the model, matrix products only. often: from together.py.

    In each layer nine products wait for each other: mix (2), attention in and out, mix (2), router, expert up and down.
    A further turn adds one product, not two, because up and down can overlap. The shared expert runs beside the others
    on hardware of its own, so a layer never takes less than its two products.
    """
    product = {rows: rows * BITS * clock / 1000 for rows, clock in CLOCK.items()}
    expert = 256 * BITS * (SHARED_CLOCK if share > 1 else CLOCK[256]) / 1000
    experts_ = often @ np.maximum((1 + np.arange(len(often))) * expert, 2 * product[256])
    layer = 4 * product[mixing_rows] + 3 * product[256] + experts_
    return LAYERS * layer + 2 * product[mixing_rows] + 2 * product[256]  # and a last mix, n-gram features, output head


def cache_reads(context: int) -> tuple[int, int]:
    """Bytes of the KV cache that a token reads: (the index, known ahead; keys and values, known at the last moment)."""
    return INDEX_BYTES * context, KEY_VALUE_BYTES * min(PICKED, context)


def cached_us(compute_us: float, context: int, gb_s: float) -> float:
    """Time for one token when the KV cache is outside. The index can come while other layers work, the rest cannot."""
    index, picked = (size / gb_s / 1e3 for size in cache_reads(context))
    return max(compute_us + picked, index + picked)


def check() -> None:
    counted = sum(m.weights for m in ALWAYS + experts(1)) + VECTORS + EMBEDDING + NGRAM + DRAFT + VISION
    if counted != CHECKPOINT:
        raise SystemExit(f"the shapes add up to {counted:,} parameters, the checkpoint has {CHECKPOINT:,}")
    for rows, n, total, array, _ in LAYOUTS:
        fit = array + (PER_READ * n / rows + PER_NEURON) / n
        print(f"  {rows:4} rows, {n:4} inputs: laid out {total:.4f} µm² per weight, formula {fit:.4f}")
    for n, share, total in SHARED:
        outside = PER_NEURON + n / 256 * (PER_READ + PER_MERGED + PER_MATRIX * share)
        fit = ARRAY[256] + outside / n / share
        print(f"  {share:4} matrices of {n:4} inputs: laid out {total:.4f} µm² per weight, formula {fit:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--share", type=int, default=16, help="experts per set of adders, for the list of parts")
    a = p.parse_args()
    print(f"A neuron needs {PER_NEURON:.1f} + {PER_READ:.2f} x (weights read per clock) µm² outside the arrays")
    check()

    print(f"\nParts, {a.share} experts on each set of adders{'':12}weights   digits     mm²")
    for part in ALWAYS + experts(a.share):
        print(f"  {part.name:44}{part.weights / 1e9:8.3f} B{part.digits:6}{part.mm2:10.1f}")

    usage, always = load(), mm2(ALWAYS)
    state = STATE_BYTES / 2**20 / SRAM_MIB_PER_MM2
    print(f"\nAlways used {always:.0f} mm², state of one conversation {state:.0f} mm², KV cache outside\n")
    found = measured()
    waits = {name: {1: np.eye(PER_TOKEN + 1)[1]} | found[name] for name in WAITS}
    print("Experts per  Experts   Everything  Left on    Turns per layer, sets formed")
    print(f"adder set    mm²       mm²         {DIE_MM2} mm²    " + "".join(f"{name:>27}" for name in waits))
    for share in waits["by use"]:
        area = mm2(experts(share))
        total = area + always + state
        row = "".join(f"{mean(by_share[share]):27.2f}" for by_share in waits.values())
        print(f"{share:<13}{area:<10.0f}{total:<12.0f}{DIE_MM2 - total:<11.0f}{row}")

    print("\nOne conversation, matrix products only (tokens/s)")
    print(f"{'':33}no waiting" + "".join(f"{name:>27}" for name in waits))
    for share in waits["by use"]:
        for rows in (256, 64):
            often = [waits["by use"][1]] + [by_share[share] for by_share in waits.values()]
            ideal, *speeds = (1e6 / token_us(shares, rows, share) for shares in often)
            row = "".join(f"{speed:27.0f}" for speed in speeds)
            print(f"  {share:2} per set, mixing at {rows:3} rows {ideal:11.0f}{row}")
    mixing = [m for m in ALWAYS if m.name.startswith("Mixing before")]
    print(f"  mixing at 64 rows costs {mm2([replace(m, rows=64) for m in mixing]) - mm2(mixing):.0f} mm²")

    both = mm2(experts(16)) + always + state
    print(f"\nWhat would make room, from {both:.0f} mm² with 16 experts per set")
    print(f"  32 experts per set, more than we have laid out: {mm2(experts(32)) - mm2(experts(16)):.0f} mm²")
    print(f"  every expert ternary, none with five levels: {mm2(experts(16, 1)) - mm2(experts(16)):.0f} mm²")
    nine = mm2([replace(m, digits=2) for m in ALWAYS])
    print(f"  nine levels, not 27, for what is always used: {nine - always:.0f} mm²")
    print(f"  these three together: {mm2(experts(32, 1)) + nine + state:.0f} mm²")
    print(f"  the less used half of the experts in memory outside the chip: {-mm2(experts(16)) / 2:.0f} mm²")
    kept = {f"{name}, half chosen on the same text": covered(usage[name], hottest(usage[name], HALF)) for name in BROAD}
    kept |= {name: covered(*use_and_half) for name, use_and_half in recorded().items()}
    for name, share in kept.items():
        away = PER_TOKEN * LAYERS * (1 - share)
        megabytes = away * sum(m.weights for m in experts(1)) / LAYERS / EXPERTS * EXPERT_BITS / 8e6
        print(f"    a token then uses {away:.0f} of its 320 experts from there, {megabytes:.0f} MB ({name})")

    compute = token_us(waits["by pairs"][16])
    print(f"\nThe KV cache in memory outside, {1e6 / compute:.0f} tokens/s without it")
    for context in CONTEXTS:
        stored, read = (KEY_VALUE_BYTES + INDEX_BYTES) * context, sum(cache_reads(context))
        speeds = ", ".join(f"{1e6 / cached_us(compute, context, b):.0f} with {name}" for name, b in MEMORY_GB_S.items())
        energy = f"{read * 8 * MEMORY_PJ_PER_BIT / 1e9:.2f} mJ"
        print(f"  {context:9,} tokens: {stored / 1e9:6.2f} GB, a token reads {read / 1e6:4.0f} MB, {energy}, {speeds}")
    print(f"  of which only known at the last moment: {cache_reads(CONTEXTS[0])[1] / 1e6:.0f} MB")
    moved = 2 * STATE_BYTES
    energy = f"{moved * 8 * MEMORY_PJ_PER_BIT / 1e9:.2f} mJ"
    print(f"  the state outside too: {-state:.0f} mm², {moved / 1e6:.0f} MB more, {energy} more")

    used = sum(m.weights * m.digits for m in ALWAYS)
    everywhere = sum(m.joules for m in ALWAYS)
    joules = everywhere + sum(m.joules for m in experts(16)) * PER_TOKEN / EXPERTS
    print(f"\nEnergy {joules * 1e3:.2f} mJ per token, {1 - everywhere / joules:.0%} of it in the routed experts")
    held = sum(m.weights * (m.digits + SCALE_BITS / GROUP) for m in ALWAYS + experts(16))
    print(f"The arrays leak {held * LEAK_W:.1f} W, busy or not")
    print(f"Always-used weights in logic: {used * LOGIC_UM2 / 1e6:.0f} mm²")
    for name in BROAD:
        hot = covered(usage[name], hottest(usage[name], 8))
        area = 8 / EXPERTS * sum(m.weights * m.digits for m in experts(1)) * LOGIC_UM2 / 1e6
        print(f"The 8 hottest experts of each layer in logic: {area:.0f} mm² for {hot:.0%} of expert uses ({name})")
    print(f"Experts with 27 levels instead, {a.share} per set: {mm2(experts(a.share, 3)):.0f} mm²")


if __name__ == "__main__":
    main()
