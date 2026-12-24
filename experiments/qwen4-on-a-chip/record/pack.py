"""Collect the recordings in one file: python -I pack.py <raw directory> <out.npz> <tokens per chunk> <text> ...

For each text: <text> (uint8, tokens x 40 layers x 8, best-scored expert first), tokens/<text>, nll/<text>."""

import sys
from pathlib import Path

import numpy as np

raw, out, chunk, kinds = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
arrays = {"meta/chunk": np.array(chunk)}
for k in kinds:
    x = np.fromfile(raw / f"{k}.experts.u8", np.uint8).reshape(-1, 40, 8)
    tokens, nll = np.fromfile(raw / f"{k}.tokens.i32", np.int32), np.fromfile(raw / f"{k}.nll.f32", np.float32)
    if not len(x) == len(tokens) == len(nll) or len(x) % chunk:
        raise SystemExit(f"{k}: {len(x)} rows, {len(tokens)} tokens, {len(nll)} losses")
    arrays |= {k: x, f"tokens/{k}": tokens, f"nll/{k}": nll}
    print(f"{k:10}{len(x):7} tokens, perplexity {np.exp(np.nanmean(nll)):.2f}")
np.savez_compressed(out, **arrays)
