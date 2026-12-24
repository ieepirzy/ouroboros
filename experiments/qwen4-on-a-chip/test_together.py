"""Checks of together.py on made-up choices, where the right answer is known."""

from collections import Counter

import numpy as np
from together import EXPERTS, FILE, LAYERS, PER_TOKEN, SHARES, by_pairs, by_use, often, pairs, turns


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
