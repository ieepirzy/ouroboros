"""Checks of together.py on made-up choices, where the right answer is known."""

from collections import Counter

import numpy as np
import together
from together import (
    EXPERTS,
    FILE,
    LAYERS,
    PER_TOKEN,
    SHARES,
    WRITTEN,
    by_pairs,
    by_use,
    equally,
    learn_layer,
    mean,
    measured,
    often,
    pairs,
    turns,
)


def choices(rng: np.random.Generator, tokens: int) -> np.ndarray:
    return np.argsort(rng.random((tokens, EXPERTS)), axis=1)[:, :PER_TOKEN].astype(np.uint8)


def test_turns_counts_the_fullest_set():
    rng = np.random.default_rng(0)
    chosen, sets = choices(rng, 500), rng.permutation(EXPERTS) // 32
    assert turns(chosen, sets).tolist() == [max(Counter(sets[token].tolist()).values()) for token in chosen]


def test_pairs_counts_tokens():
    chosen = choices(np.random.default_rng(1), 300)
    together, tokens = pairs(chosen), [set(token.tolist()) for token in chosen]
    for a, b in ((3, 200), (17, 18), (90, 90)):
        assert together[a, b] == sum({a, b} <= token for token in tokens)


def test_sets_by_use_are_equally_busy():
    use = np.random.default_rng(2).permutation(EXPERTS)  # evenly spaced, so perfect balance exists
    for share in SHARES:
        sets = by_use(use, share)
        assert (np.bincount(sets) == share).all()
        assert len(set(np.bincount(sets, weights=use))) == 1


def test_pairs_find_sets_that_never_wait():
    """Every token takes its 8 experts from 8 different ones of 16 hidden sets, so the right sets need one turn."""
    rng = np.random.default_rng(3)
    hidden = rng.permutation(EXPERTS).reshape(16, 16)
    of = np.argsort(rng.random((20_000, 16)), axis=1)[:, :PER_TOKEN]
    chosen = hidden[of, rng.integers(0, 16, of.shape)].astype(np.uint8)
    sets = by_pairs(pairs(chosen[:10_000]), 16)
    assert (np.bincount(sets) == 16).all()
    assert turns(chosen[10_000:], by_use(np.bincount(chosen.ravel(), minlength=EXPERTS), 16)).mean() > 1.5
    assert turns(chosen[10_000:], sets).mean() < 1.01


def test_equally_ignores_which_has_more_tokens():
    a, b = (pairs(choices(np.random.default_rng(seed), 400)) for seed in (4, 5))
    assert (equally(a, 3 * b) == 3 * equally(a, b)).all()
    assert (equally(a, b) == equally(b, a)).all()


def test_sets_learned_from_both_serve_both(monkeypatch):
    """Reading uses one half of the experts and writing the other. Each token takes one from each of 8 hidden sets.

    By chance it would be 2 turns. Swapping two experts at a time stops a little above the 1 that is possible.
    """
    monkeypatch.setattr(together, "SHARES", (16,))
    rng = np.random.default_rng(6)
    hidden = rng.permutation(EXPERTS).reshape(2, 8, 16)
    read, *written = (hidden[n, np.arange(8), rng.integers(0, 16, (8000, 8))].astype(np.uint8) for n in (0, 1, 1))
    count = pairs(read)[None]
    ((from_reading, _, *both),) = learn_layer((count, count, np.array([pairs(own[:4000]) for own in written])))
    assert turns(read, from_reading).mean() < 1.01 and turns(written[0], from_reading).mean() > 1.9
    for sets in both:
        assert max(turns(tokens, sets).mean() for tokens in (read, *written)) < 1.2


def test_recorded_choices_and_sets_are_whole():
    with np.load(FILE) as data:
        unseen, sets, used = data["unseen"], data["sets"], data["used"]
    assert (np.diff(unseen.astype(int), axis=3) > 0).all()  # 8 different experts, sorted
    assert (used.sum(1) == PER_TOKEN * 36_864).all()
    assert (np.sort(-used, axis=1) == -np.sort(used, axis=1)[:, ::-1]).all()  # signed, or -0 would sort as the hottest
    for share, learned in zip(SHARES, sets, strict=True):
        for layers in learned.reshape(-1, EXPERTS):
            assert (np.bincount(layers) == share).all()
    assert abs(often(unseen[0], sets[0, 0]).sum() - 1) < 1e-9 and unseen.shape[2] == LAYERS


def test_written_answers_and_sets_are_whole():
    with np.load(WRITTEN) as data:
        chosen, kind, half, kinds, sets, used = (data[n] for n in ("chosen", "kind", "half", "kinds", "sets", "used"))
    assert (np.diff(chosen.astype(int), axis=2) > 0).all() and chosen.shape[1:] == (LAYERS, PER_TOKEN)
    assert set(kind) == set(range(len(kinds))) and len(kind) == len(half) == len(chosen)
    for own, use in enumerate(used):
        assert len(set(use.sum(1))) == 1  # as many uses in every layer
        assert abs(use[0].sum() / PER_TOKEN / together.SAMPLE / (half == own).sum() - 1) < 0.01
    for share, halves in zip(SHARES, sets, strict=True):
        for layers in halves.reshape(-1, EXPERTS):
            assert (np.bincount(layers) == share).all()


def test_no_answer_is_measured_with_sets_that_have_seen_it():
    with np.load(WRITTEN) as data:
        chosen, half, sets = data["chosen"], data["half"], data["sets"][SHARES.index(16)]
    seen, new = (np.mean([mean(often(chosen[(half == own) == same], sets[own])) for own in (0, 1)]) for same in (1, 0))
    assert seen < new - 0.02
    assert abs(mean(measured()["writing, by pairs of both"][16]) - new) < 1e-9
