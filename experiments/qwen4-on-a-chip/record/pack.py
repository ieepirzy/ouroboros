"""Collect the recordings in one file: python pack.py <read> <written> <out.npz> <tokens per chunk> <kind> ...

For each text it read: <kind> (uint8, tokens x 40 layers x 8, best-scored expert first), tokens/<kind>, nll/<kind>.
For each kind of question it answered: written/<kind>, written/tokens/<kind>, written/lengths/<kind> (one per answer).
"""

import sys
from pathlib import Path

import numpy as np

read, written, out, chunk, kinds = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5:]


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    experts = np.fromfile(f"{path}.experts.u8", np.uint8).reshape(-1, 40, 8)
    tokens = np.fromfile(f"{path}.tokens.i32", np.int32)
    if len(experts) != len(tokens):
        raise SystemExit(f"{path}: {len(experts)} rows, {len(tokens)} tokens")
    return experts, tokens


arrays = {"meta/chunk": np.array(chunk)}
for kind in kinds:
    experts, tokens = load(read / kind)
    nll = np.fromfile(read / f"{kind}.nll.f32", np.float32)
    if len(nll) != len(tokens) or len(tokens) % chunk:
        raise SystemExit(f"{kind}: {len(tokens)} tokens, {len(nll)} losses")
    arrays |= {kind: experts, f"tokens/{kind}": tokens, f"nll/{kind}": nll}
    print(f"read {kind:10}{len(tokens):7} tokens, perplexity {np.exp(np.nanmean(nll)):.2f}")
for path in sorted(written.glob("*.lengths.i32")):
    kind, lengths = path.name.split(".")[0], np.fromfile(path, np.int32)
    experts, tokens = load(written / kind)
    if lengths.sum() != len(tokens):
        raise SystemExit(f"written {kind}: {len(tokens)} tokens, the answers have {lengths.sum()}")
    arrays |= {f"written/{kind}": experts, f"written/tokens/{kind}": tokens, f"written/lengths/{kind}": lengths}
    print(f"written {kind:10}{len(tokens):7} tokens in {len(lengths)} answers")
np.savez_compressed(out, **arrays)
