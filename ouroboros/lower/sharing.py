"""Shared partial sums (`OPT-02`): terms that several neurons need are added once and reused.

A layer without bias is `W @ x`. Written in signed digits it is, for every neuron, a sum of shifted
inputs. When `x3 + (x7 << 1)` appears in many of those sums, it can be computed once. This pass finds
such pairs greedily: take the pair that saves the most, make it a new signal, replace it everywhere,
repeat. A new signal can be part of later pairs, so shared sums grow to more than two inputs.

What a pair saves is counted in **adder bits**. A full adder turns three bits into two, so summing a
set of values costs about one full adder for every bit that goes in and does not come out. Replacing
a use of `u` and `v` by their sum `t` removes `width(u) + width(v) - width(t)` bits from that neuron.
Two consequences:

- Values that do not overlap save nothing, because putting them side by side was already free.
- One-bit values save nothing either: two of them make a two-bit sum. Pairs help in proportion to
  how wide the activations are. On one bit, share sums of three instead (triples.py).

Every level of nesting puts an adder in front of the neurons, so `levels` trades speed for area: 0 shares
nothing, 1 allows sums of inputs, 2 allows sums of those, None sets no limit.

The pass only rewrites the weight matrix, and the rewrite is checked exactly: expanding every shared
signal must give back the original integers (`SharedLayer.matrix`). The check runs on every call.
"""

from dataclasses import dataclass, replace

import numpy as np

from ouroboros.golden.numerics import signed_width
from ouroboros.lower.csd import csd

HALF_ADDER = 0.5  # cost of a half adder in full adders, by transistor count (14 against 28)
NEVER = np.float32(-1e9)
BLOCK = 64  # inputs searched together


@dataclass(frozen=True)
class Signal:
    """A layer input (`parts` is None) or a shared sum `a + sign * (b << shift)` of two earlier signals."""

    lo: int
    hi: int
    parts: tuple[int, int, int, int] | None = None  # (a, b, shift, sign)
    level: int = 0  # shared sums nested in this one, itself included
    ready: int = 0  # rough time, in gate levels, at which the value is there; adder trees take late bits last

    @property
    def signed(self) -> bool:
        return self.lo < 0

    @property
    def width(self) -> int:
        """Bits that hold every value in [lo, hi]: unsigned if none is negative, else two's complement."""
        return signed_width(self.lo, self.hi) if self.signed else max(self.hi.bit_length(), 1)


@dataclass(frozen=True)
class SharedLayer:
    """`signals` starts with the layer's inputs. `rows[i]` is neuron i: (signal, shift, sign) terms to add up."""

    inputs: int
    signals: tuple[Signal, ...]
    rows: tuple[tuple[tuple[int, int, int], ...], ...]

    def coefficients(self) -> np.ndarray:
        """(signals, inputs): each signal written out as integer multiples of the layer's inputs."""
        coef = np.zeros((len(self.signals), self.inputs), dtype=np.int64)
        coef[: self.inputs] = np.eye(self.inputs, dtype=np.int64)
        for i, signal in enumerate(self.signals):
            if signal.parts is not None:
                a, b, shift, sign = signal.parts
                coef[i] = coef[a] + sign * (coef[b] << shift)
        return coef

    def matrix(self) -> np.ndarray:
        """The weight matrix this layer computes, with every shared signal expanded."""
        coef = self.coefficients()
        out = np.zeros((len(self.rows), self.inputs), dtype=np.int64)
        for i, row in enumerate(self.rows):
            for signal, shift, sign in row:
                out[i] += sign * (coef[signal] << shift)
        return out

    def adder_bits(self) -> int:
        """Estimated full adders: bits entering the neurons' sums, plus bits absorbed in building shared signals.

        Leaves out the bits each neuron's sum hands on, the biases, and half adders.
        """
        width = [signal.width for signal in self.signals]
        built = 0
        for i in range(self.inputs, len(self.signals)):
            a, b, _, _ = self.signals[i].parts
            built += width[a] + width[b] - width[i]
        return built + sum(width[i] for row in self.rows for i, _, _ in row)


def unshared(weights: np.ndarray, in_bits: int) -> SharedLayer:
    """The layer with no shared signals: every weight's signed digits, applied to the inputs directly."""
    rows = tuple(
        tuple((j, s, d if w > 0 else -d) for j, w in enumerate(row) for s, d in csd(abs(w))) for row in weights.tolist()
    )
    return SharedLayer(weights.shape[1], (Signal(0, (1 << in_bits) - 1),) * weights.shape[1], rows)


def share(weights: np.ndarray, in_bits: int, levels: int | None = None, block: int = BLOCK) -> SharedLayer:
    """Find shared partial sums for `weights` (neurons, fan_in), applied to unsigned `in_bits`-bit inputs.

    Inputs are taken `block` at a time and only inputs of the same block are ever paired. That keeps the
    time linear in fan-in, and keeps each shared sum local to a few inputs.
    """
    weights = np.asarray(weights, dtype=np.int64)
    neurons, fan_in = weights.shape
    signals = [Signal(0, (1 << in_bits) - 1)] * fan_in
    rows: list[list[tuple[int, int, int]]] = [[] for _ in range(neurons)]
    for start in range(0, fan_in, block):
        part = _Block(weights[:, start : start + block], in_bits, levels)
        part.run()
        # Block-local signal numbers: inputs first, then shared sums. Move both to their place in the layer.
        new_from = len(signals)
        place = [start + i if i < part.inputs else new_from + i - part.inputs for i in range(len(part.signals))]
        for signal in part.signals[part.inputs :]:
            a, b, shift, sign = signal.parts
            signals.append(replace(signal, parts=(place[a], place[b], shift, sign)))
        for i, signal, shift, sign in part.terms():
            rows[i].append((place[signal], shift, sign))
    shared = SharedLayer(fan_in, tuple(signals), tuple(tuple(row) for row in rows))
    if not np.array_equal(shared.matrix(), weights):
        raise AssertionError("shared partial sums do not reproduce the weight matrix")
    return shared


def _bit_length(v: np.ndarray) -> np.ndarray:
    return np.frexp(np.maximum(v, 0).astype(np.float64))[1]


class _Block:
    """Greedy pairing over one block of inputs.

    `digits[u, i, s]` is +1 or -1 where neuron i uses signal u shifted left by s. `score[u, v, d, k]` is
    what pairing u with v << d saves, added (k = 0) or subtracted (k = 1). One step changes the digits of
    three signals (the two that were paired and the new one), so only their scores are recomputed.
    """

    def __init__(self, weights: np.ndarray, in_bits: int, levels: int | None) -> None:
        self.levels = np.iinfo(np.int64).max if levels is None else levels
        self.neurons, self.inputs = weights.shape
        self.x_max = (1 << in_bits) - 1
        self.signals = [Signal(0, self.x_max)] * self.inputs
        terms = [
            (j, i, s, d if w > 0 else -d)
            for i, row in enumerate(weights.tolist())
            for j, w in enumerate(row)
            for s, d in csd(abs(w))
        ]
        self.shifts = max((s for _, _, s, _ in terms), default=0) + 1
        room = 2 * self.inputs
        self.digits = np.zeros((room, self.neurons, self.shifts), dtype=np.float32)
        for j, i, s, d in terms:
            self.digits[j, i, s] = d
        self.coef = np.zeros((room, self.inputs), dtype=np.int64)
        self.coef[: self.inputs] = np.eye(self.inputs, dtype=np.int64)
        self.lo, self.hi, self.width, self.level = (np.zeros(room, dtype=np.int64) for _ in range(4))
        self.hi[: self.inputs], self.width[: self.inputs] = self.x_max, in_bits
        self.score = np.full((room, room, self.shifts, 2), NEVER, dtype=np.float32)
        self.best = np.full(room, NEVER, dtype=np.float32)  # per u, the highest score and where it is
        self.where = np.zeros(room, dtype=np.int64)

    def run(self) -> None:
        for u in range(self.inputs):
            self._rescore(u)
        self._find_best(np.arange(self.inputs))
        while True:
            u = int(self.best[: len(self.signals)].argmax())
            if self.best[u] <= 0:
                return
            v, shift, k = (int(n) for n in np.unravel_index(self.where[u], (len(self.score), self.shifts, 2)))
            self._pair(u, v, shift, 1 - 2 * k)

    def terms(self) -> list[tuple[int, int, int, int]]:
        """(neuron, signal, shift, sign) for every digit left."""
        used = self.digits[: len(self.signals)]
        return [(int(i), int(u), int(s), int(used[u, i, s])) for u, i, s in zip(*np.nonzero(used), strict=True)]

    def _pair(self, u: int, v: int, shift: int, sign: int) -> None:
        """Make t = u + sign * (v << shift) a signal and use it wherever both digits are present."""
        t = np.zeros((self.neurons, self.shifts), dtype=np.float32)
        for s in range(self.shifts - shift):  # one shift at a time: with u == v, a digit can match only once
            du, dv = self.digits[u, :, s], self.digits[v, :, s + shift]
            hit = (du != 0) & (du * sign == dv)
            t[hit, s] = du[hit]
            du[hit] = 0
            dv[hit] = 0
        if len(self.signals) == len(self.digits):
            self._grow()
        n = len(self.signals)
        self.digits[n] = t
        self.coef[n] = self.coef[u] + sign * (self.coef[v] << shift)
        # Exact range, from the coefficients: u and v may share inputs, so adding their ranges would be loose.
        lo = self.x_max * int(np.minimum(self.coef[n], 0).sum())
        hi = self.x_max * int(np.maximum(self.coef[n], 0).sum())
        signal = Signal(lo, hi, (u, v, shift, sign))
        # A fast adder's depth grows with the logarithm of its width.
        ready = max(self.signals[u].ready, self.signals[v].ready) + 2 + signal.width.bit_length()
        signal = replace(signal, level=1 + max(self.signals[u].level, self.signals[v].level), ready=ready)
        self.signals.append(signal)
        self.lo[n], self.hi[n], self.width[n], self.level[n] = lo, hi, signal.width, signal.level
        for changed in {u, v, n}:
            self._rescore(changed)
        partner = self.where[:n] // (2 * self.shifts)
        stale = np.flatnonzero((partner == u) | (partner == v))
        self._find_best(np.union1d(stale, [u, v, n]))
        self._offer(n)

    def _grow(self) -> None:
        old = len(self.digits)
        for name in ("digits", "coef", "lo", "hi", "width", "level", "best", "where"):
            a = getattr(self, name)
            setattr(self, name, np.concatenate([a, np.zeros_like(a)]))
        self.best[old:] = NEVER
        score = np.full((2 * old, 2 * old, self.shifts, 2), NEVER, dtype=np.float32)
        score[:old, :old] = self.score
        self.score = score  # `where` stays valid: it is an offset within one row, and partners keep their numbers

    def _counts(self, u: int, u_first: bool) -> np.ndarray:
        """(signals, shifts, 2): how often u pairs with each signal at each distance, added and subtracted."""
        n = len(self.signals)
        moved = np.zeros((self.shifts, self.neurons, self.shifts), dtype=np.float32)
        for d in range(self.shifts):
            if u_first:  # u at s, the other at s + d
                moved[d, :, d:] = self.digits[u, :, : self.shifts - d]
            else:  # the other at s, u at s + d
                moved[d, :, : self.shifts - d] = self.digits[u, :, d:]
        moved = moved.reshape(self.shifts, -1).T
        others = self.digits[:n].reshape(n, -1)
        difference, total = others @ moved, np.abs(others) @ np.abs(moved)
        return np.stack([(total + difference) / 2, (total - difference) / 2], axis=-1)

    def _savings(self, u: int, u_first: bool) -> np.ndarray:
        n = len(self.signals)
        d = np.arange(self.shifts)[None, :]
        lo, hi = self.lo[:n, None], self.hi[:n, None]
        if u_first:
            a_lo, a_hi, b_lo, b_hi = self.lo[u], self.hi[u], lo << d, hi << d
        else:
            a_lo, a_hi, b_lo, b_hi = lo, hi, self.lo[u] << d, self.hi[u] << d
        t_lo = np.stack([a_lo + b_lo, a_lo - b_hi], axis=-1)
        t_hi = np.stack([a_hi + b_hi, a_hi - b_lo], axis=-1)
        # For choosing only. The range of a chosen pair is computed exactly in _pair.
        width = np.where(t_lo < 0, np.maximum(_bit_length(-t_lo - 1), _bit_length(t_hi)) + 1, _bit_length(t_hi))
        saved = self.width[u] + self.width[:n, None, None] - width
        cells = np.maximum(width - d[..., None] - 1, saved)
        cost = saved + HALF_ADDER * (cells - saved)
        uses = self._counts(u, u_first)
        allowed = np.maximum(self.level[u], self.level[:n]) < self.levels
        return np.where((saved > 0) & (uses >= 2) & allowed[:, None, None], uses * saved - cost, NEVER)

    def _rescore(self, u: int) -> None:
        n = len(self.signals)
        self.score[u, :n] = self._savings(u, u_first=True)
        self.score[:n, u] = self._savings(u, u_first=False)
        self.score[u, u, 0] = NEVER  # a digit does not pair with itself

    def _find_best(self, rows: np.ndarray) -> None:
        flat = self.score[rows, : len(self.signals)].reshape(len(rows), -1)
        self.where[rows] = flat.argmax(axis=1)
        self.best[rows] = flat[np.arange(len(rows)), self.where[rows]]

    def _offer(self, t: int) -> None:
        """Let every signal consider the new signal t as a partner."""
        flat = self.score[:t, t].reshape(t, -1)
        at = flat.argmax(axis=1)
        value = flat[np.arange(t), at]
        better = np.flatnonzero(value > self.best[:t])
        self.best[better] = value[better]
        self.where[better] = t * 2 * self.shifts + at[better]
