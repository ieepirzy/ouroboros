"""Which experts does Qwen4-35B-A3B use together, and which should therefore not share adders?

Experts that share a set of adders take turns. When a token needs several of one set, the others wait. So experts that
are often chosen for the same token belong in different sets. Every expert of a layer has the same shape, so which ones
share a set changes the contents of the ROM and nothing else.

together.npz has what the tables need: sets learned from the router choices of the running model while it reads, and a
sample of choices they were not learned from. written.npz has the choices for text the model writes itself, and sets
learned from both. record/ makes the whole recording.

    python together.py                    # the tables in the README, from the two files
    python together.py --trace trace.npz  # learn from a whole recording, write the two files, a few minutes
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from usage import EXPERTS, LAYERS, PER_TOKEN, hottest

FILE = Path(__file__).resolve().parent / "together.npz"
WRITTEN = FILE.with_name("written.npz")
SHARES = (2, 4, 8, 16, 32)  # experts per set
SAMPLE = 8  # the files keep every 8th token that the sets were not learned from
MOST = PER_TOKEN + 1


def turns(chosen: np.ndarray, sets: np.ndarray) -> np.ndarray:
    """How many experts of one set each token needs at most. chosen: tokens x 8. sets: the set of each expert."""
    needed = np.sort(sets[chosen], axis=1)
    run = most = np.ones(len(chosen), int)
    for i in range(1, PER_TOKEN):
        run = np.where(needed[:, i] == needed[:, i - 1], run + 1, 1)
        most = np.maximum(most, run)
    return most


def often(chosen: np.ndarray, sets: np.ndarray) -> np.ndarray:
    """The share of layer passes that need 0, 1, 2, ... turns. chosen: tokens x layers x 8. sets: layers x experts."""
    count = sum(np.bincount(turns(chosen[:, layer], sets[layer]), minlength=MOST) for layer in range(LAYERS))
    return count / count.sum()


def mean(shares: np.ndarray) -> float:
    return float(shares @ np.arange(len(shares)))


def by_use(use: np.ndarray, share: int) -> np.ndarray:
    """Sets that are all used about equally: deal out the experts, most used first, and turn round after each lap."""
    groups = EXPERTS // share
    lap, place = np.divmod(np.argsort(np.argsort(-use)), groups)
    return np.where(lap % 2, groups - 1 - place, place)


def ones(chosen: np.ndarray) -> np.ndarray:
    """tokens x 8 chosen experts as tokens x experts, 1 where chosen."""
    used = np.zeros((len(chosen), EXPERTS), np.float32)
    np.put_along_axis(used, chosen.astype(int), 1, axis=1)
    return used


def pairs(chosen: np.ndarray) -> np.ndarray:
    """How many tokens use both experts, for every two of them. How many use each one is on the diagonal."""
    used = ones(chosen)
    return used.T @ used


def by_pairs(together: np.ndarray, share: int) -> np.ndarray:
    """Sets with few pairs inside. Starts from by_use, then makes the best swap of two experts until none helps."""
    sets = by_use(np.diag(together), share)
    together = together - np.diag(np.diag(together))
    member = sets[:, None] == np.arange(EXPERTS // share)
    with_set = together @ member.astype(np.float32)  # for each expert, pairs with all members of each set
    each = np.arange(EXPERTS)
    while True:
        own, other = with_set[each, sets], with_set[:, sets]
        fewer = own[:, None] + own - other - other.T + 2 * together
        fewer[sets[:, None] == sets] = 0
        a, b = np.unravel_index(fewer.argmax(), fewer.shape)
        if fewer[a, b] <= 0:
            return sets
        moved = together[:, a] - together[:, b]
        with_set[:, sets[a]] -= moved
        with_set[:, sets[b]] += moved
        sets[a], sets[b] = sets[b], sets[a]


def equally(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The sum of two counts by pairs(), as if both had as many tokens. Whole numbers, so that nothing is rounded."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    return a * np.trace(b) + b * np.trace(a)


def learn_layer(counts: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """counts: pairs in the first half of each kind of text, in all of it, and in each half of the written answers.

    Returns sharings x lessons x experts. The lessons: the first halves, all kinds but one for each kind, and the first
    halves together with each half of the answers.
    """
    half, whole, written = counts
    lessons = [half.sum(0)] + [whole.sum(0) - own for own in whole] + [equally(half.sum(0), own) for own in written]
    return np.array([[by_pairs(lesson, share) for lesson in lessons] for share in SHARES], dtype=np.uint8)


def learn(path: Path) -> None:
    with np.load(path) as trace:
        kinds = [name for name in trace.files if "/" not in name]
        chosen = np.stack([trace[kind] for kind in kinds])
        writes = [name for name in trace.files if name.startswith("written/") and name.count("/") == 1]
        written = np.concatenate([trace[name] for name in writes])
        lengths = [trace[name.replace("/", "/lengths/")] for name in writes]
    for part in (chosen, written):
        if part.shape[-2:] != (LAYERS, PER_TOKEN) or not np.diff(np.sort(part).astype(int)).all():
            raise SystemExit(f"{path}: not {PER_TOKEN} different experts for every token and layer")
    cut = chosen.shape[1] // 2
    kind = np.repeat(np.arange(len(writes)), [n.sum() for n in lengths])
    half = np.concatenate([np.repeat(np.arange(len(n)) % 2, n) for n in lengths])  # whole answers, in turn
    lessons = []
    for layer in range(LAYERS):
        first = np.array([pairs(tokens[:cut, layer]) for tokens in chosen])
        whole = first + np.array([pairs(tokens[cut:, layer]) for tokens in chosen])
        lessons.append((first, whole, np.array([pairs(written[half == own, layer]) for own in (0, 1)])))
    with ProcessPoolExecutor() as pool:
        sets = np.stack(list(pool.map(learn_layer, lessons)), axis=2)
    sets, both = sets[:, : 1 + len(kinds)], sets[:, 1 + len(kinds) :]
    np.savez_compressed(
        FILE,
        kinds=kinds,
        used=np.array([np.diag(first.sum(0)) for first, _, _ in lessons], dtype=np.int32),
        sets=sets,
        unseen=np.sort(chosen[:, cut::SAMPLE], axis=3),
    )
    np.savez_compressed(
        WRITTEN,
        kinds=[name.split("/")[1] for name in writes],
        used=np.array([[np.diag(own) for own in answers] for _, _, answers in lessons], np.int32).swapaxes(0, 1),
        sets=both,
        chosen=np.sort(written[::SAMPLE], axis=2),
        kind=kind[::SAMPLE].astype(np.uint8),
        half=half[::SAMPLE].astype(np.uint8),
    )
    print(f"Learned from {cut * len(kinds):,} tokens, or all {chosen.shape[1]:,} of each of five kinds")
    print(f"and from {' or '.join(f'{(half == own).sum():,}' for own in (0, 1))} tokens the model wrote")
    paths(chosen, cut)


def paths(chosen: np.ndarray, cut: int) -> None:
    """How well the choices so far tell the next ones. Needs neighbouring tokens, so not from together.npz."""
    layers = [[ones(tokens[:, layer]) for tokens in chosen] for layer in range(LAYERS)]
    before = np.mean([(used[cut + 1 :] * used[cut:-1]).sum(1).mean() for kinds in layers for used in kinds])
    right = {"from use alone": [], "from the layer before": []}
    for here, there in zip(layers, layers[1:], strict=False):
        known, wanted = (np.concatenate([used[:cut] for used in kinds]) for kinds in (here, there))
        use = wanted.mean(0) + 1e-3
        given = known.T @ wanted / np.maximum(known.sum(0), 1)[:, None] + 1e-3
        known, wanted = (np.concatenate([used[cut:] for used in kinds]) for kinds in (here, there))
        scores = np.log(use) + 0 * known, np.log(use) + known @ np.log(given / use)
        for name, score in zip(right, scores, strict=True):
            guess = np.argpartition(-score, PER_TOKEN, axis=1)[:, :PER_TOKEN]
            right[name].append(np.take_along_axis(wanted, guess, 1).sum(1).mean())
    print(f"Of the 8 experts of a token in a layer, {before:.1f} were also used by the token before")
    print("Guessed right: " + ", ".join(f"{np.mean(hits):.1f} {name}" for name, hits in right.items()) + "\n")


def measured() -> dict[str, dict[int, np.ndarray]]:
    """For three ways to form the sets, and by experts per set: the result of often() on tokens not learned from."""
    with np.load(FILE) as data:
        unseen, used, sets, kinds = (data[name] for name in ("unseen", "used", "sets", "kinds"))
    flat = unseen.reshape(-1, LAYERS, PER_TOKEN)
    result = {"by use": {}, "by pairs": {}} | {f"by pairs, no {kind} seen": {} for kind in kinds}
    for share, (learned, *without) in zip(SHARES, sets, strict=True):
        result["by use"][share] = often(flat, np.array([by_use(use, share) for use in used]))
        result["by pairs"][share] = often(flat, learned)
        for kind, tokens, own in zip(kinds, unseen, without, strict=True):
            result[f"by pairs, no {kind} seen"][share] = often(tokens, own)
    new = [result[f"by pairs, no {kind} seen"] for kind in kinds]
    result["by pairs, new kind"] = {share: np.mean([shares[share] for shares in new], axis=0) for share in SHARES}
    return result | measured_writing(flat, used, sets[:, 0])


def measured_writing(read: np.ndarray, used: np.ndarray, learned: np.ndarray) -> dict[str, dict[int, np.ndarray]]:
    """The same on text the model writes, for sets learned from reading, and from reading and other answers."""
    with np.load(WRITTEN) as data:
        chosen, kind, half, kinds, both = (data[name] for name in ("chosen", "kind", "half", "kinds", "sets"))

    def halves(on: list[np.ndarray]) -> dict[int, np.ndarray]:
        """on: the tokens for sets learned from each half of the answers."""
        return {
            share: np.mean([often(tokens, own) for tokens, own in zip(on, sets, strict=True)], axis=0)
            for share, sets in zip(SHARES, both, strict=True)
        }

    pairs_of_reading = dict(zip(SHARES, learned, strict=True))
    return {
        "writing, by use": {s: often(chosen, np.array([by_use(use, s) for use in used])) for s in SHARES},
        "writing, by pairs": {s: often(chosen, sets) for s, sets in pairs_of_reading.items()},
        **{
            f"writing {name}, by pairs": {s: often(chosen[kind == n], sets) for s, sets in pairs_of_reading.items()}
            for n, name in enumerate(kinds)
        },
        "writing, by pairs of both": halves([chosen[half != own] for own in (0, 1)]),
        "reading, by pairs of both": halves([read, read]),
    }


def recorded() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Use of each expert per layer in tokens not learned from, and the half used most in those learned from."""

    def use(tokens: np.ndarray) -> np.ndarray:
        return np.array([ones(tokens[:, layer]).mean(0) for layer in range(LAYERS)])

    with np.load(FILE) as data:
        reading, used = use(data["unseen"].reshape(-1, LAYERS, PER_TOKEN)), data["used"]
    with np.load(WRITTEN) as data:
        chosen, half, wrote = data["chosen"], data["half"], data["used"]
    from_reading = hottest(used, EXPERTS // 2)
    # One set of layers for each half of the answers.
    from_both = np.concatenate([hottest(used / used.sum(1)[0] + own / own.sum(1)[0], EXPERTS // 2) for own in wrote])
    other_answers = np.concatenate([use(chosen[half != own]) for own in (0, 1)])
    return {
        "reading, half chosen on reading": (reading, from_reading),
        "writing, half chosen on reading": (use(chosen), from_reading),
        "reading, half chosen on both": (np.concatenate([reading, reading]), from_both),
        "writing, half chosen on both": (other_answers, from_both),
    }


def report() -> None:
    print("Turns per layer" + "".join(f"{share:7}" for share in SHARES) + "  experts per set")
    for name, by_share in measured().items():
        print(f"  {name:28}" + "".join(f"{mean(shares):7.2f}" for shares in by_share.values()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trace", type=Path, help="a whole recording, from record/record.sh")
    a = p.parse_args()
    if a.trace:
        learn(a.trace)
    report()


if __name__ == "__main__":
    main()
