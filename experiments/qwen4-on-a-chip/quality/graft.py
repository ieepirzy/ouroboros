"""Put the nine-level weights that Ternii published into the 8-bit GGUF file of the original Qwen4.

    python graft.py ORIGINAL_DIR TERNII_FILE OUT_DIR [--nine] [--mixers] [--workers 16]

Ternii stores a weight as a whole number, -4 to 4 or -13 to 13, times one 16-bit scale per 128 weights. Q8_0 has whole
numbers up to 127 and one 16-bit scale per 32 weights, so it holds such weights exactly. Both models then run on the
same unmodified llama.cpp, and differ in nothing but these weights. Everything Ternii keeps at 8 bits or more, and the
n-gram table, stays the original's. Tensors that llama.cpp keeps in BF16 get the nearest BF16 number.

Ternii's mix does not fit on two dies. Two changes make it one that does. They are plain rounding, one scale per 128
weights fitted to the original, without the calibration that Ternii uses, so they show the worst case:
--nine      expert weights that Ternii keeps at 27 levels get nine
--mixers    the mixing matrices get 27 levels, not 8 bits
"""

import argparse
import re
import shutil
import struct
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

Q8_0, BF16, TQ9, TQ27 = 8, 30, 44, 45
GROUP = 128  # weights with one scale
WORDS = 26  # per group, with five digits each
STEP = 1 << 25  # weights that one worker takes at once
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
TEXT, LIST = 8, 9
# llama.cpp stores some of the matrices joined, one below the other.
JOINED = {"attn_qkv": ("attn_qkv_gate", 0), "attn_gate": ("attn_qkv_gate", 8192)}


@dataclass(frozen=True)
class Tensor:
    path: str
    kind: int
    shape: tuple[int, ...]  # the length of a row first
    at: int  # bytes from the start of the file

    @property
    def weights(self) -> int:
        return int(np.prod(self.shape))


def tensors(path: Path) -> dict[str, Tensor]:
    """The tensors of a GGUF file, from its header."""
    with open(path, "rb") as f:

        def take(kind: str):
            return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))[0]

        def text() -> str:
            return f.read(take("Q")).decode("utf8", "replace")

        def value(kind: int):
            if kind == TEXT:
                return text()
            if kind == LIST:
                inner, n = take("I"), take("Q")
                return [value(inner) for _ in range(n)]
            return take(SCALARS[kind])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        take("I")
        count, keys = take("Q"), take("Q")
        about = {}
        for _ in range(keys):
            key = text()
            about[key] = value(take("I"))
        found = {}
        for _ in range(count):
            name = text()
            shape = tuple(take("Q") for _ in range(take("I")))
            found[name] = (take("I"), shape, take("Q"))
        align = about.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
    return {name: Tensor(str(path), kind, shape, start + at) for name, (kind, shape, at) in found.items()}


def bytes_of(kind: int, weights: int) -> int:
    per_group = {Q8_0: 4 * 34, BF16: 2 * GROUP, TQ9: 2 + 2 * WORDS, TQ27: 2 + 3 * WORDS}[kind]
    return weights // GROUP * per_group


def unpack(raw: np.ndarray, kind: int) -> tuple[np.ndarray, np.ndarray]:
    """Scales and whole numbers of TQ9_128 or TQ27_128 groups.

    Each word is a fraction of 2^16 or 2^24 whose first five digits, in base 9 or 27, are weights 0, 26, 52, ... of it.
    """
    levels, bits = (9, 16) if kind == TQ9 else (27, 24)
    raw = raw.reshape(-1, bytes_of(kind, GROUP))
    scales = raw[:, :2].copy().view(np.float16)[:, 0]
    words = raw[:, 2 : 2 + 2 * WORDS].copy().view(np.uint16).astype(np.uint32)
    if bits == 24:
        words |= raw[:, 2 + 2 * WORDS :].astype(np.uint32) << 16
    numbers = np.empty((len(raw), 5, WORDS), np.int8)
    for digit in range(5):
        words *= levels
        numbers[:, digit] = (words >> bits).astype(np.int8) - levels // 2
        words &= (1 << bits) - 1
    return scales, numbers.reshape(len(raw), -1)[:, :GROUP]


def fit(weights: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """One scale per group, and whole numbers from -most to most, with little squared error."""
    largest = np.abs(weights).max(axis=1)
    best = np.full(len(weights), np.inf, np.float32)
    scales, numbers = np.zeros(len(weights), np.float16), np.zeros(weights.shape, np.int8)
    for part in np.linspace(0.4, 1.0, 13):
        scale = np.where(largest > 0, largest * part / most, 1).astype(np.float32)
        number = np.clip(np.rint(weights / scale[:, None]), -most, most)
        square = (number * number).sum(axis=1)
        scale = np.where(square > 0, (weights * number).sum(axis=1) / np.maximum(square, 1), 0).astype(np.float16)
        error = ((weights - scale.astype(np.float32)[:, None] * number) ** 2).sum(axis=1)
        better = error < best
        best[better], scales[better], numbers[better] = error[better], scale[better], number[better]
    return scales, numbers


def read(raw: np.ndarray, kind: int) -> np.ndarray:
    """Weights of Q8_0 or BF16, in groups."""
    if kind == Q8_0:
        raw = raw.reshape(-1, 34)
        found = raw[:, :2].copy().view(np.float16).astype(np.float32) * raw[:, 2:].view(np.int8)
    else:
        found = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return found.reshape(-1, GROUP)


def write(scales: np.ndarray, numbers: np.ndarray, kind: int) -> np.ndarray:
    """The same weights as Q8_0, exactly, or as the nearest BF16."""
    if kind == Q8_0:
        blocks = np.empty((len(scales) * 4, 34), np.uint8)
        blocks[:, :2] = np.repeat(scales, 4)[:, None].view(np.uint8)
        blocks[:, 2:] = numbers.reshape(-1, 32).view(np.uint8)
        return blocks.reshape(-1)
    bits = (scales.astype(np.float32)[:, None] * numbers).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16).reshape(-1).view(np.uint8)


@dataclass(frozen=True)
class Piece:
    """Weights to replace: from Ternii's groups if given, else by rounding the original's."""

    name: str
    old: Tensor
    out: str
    first: int  # weight of the original's tensor
    weights: int
    ternii: Tensor | None
    ternii_first: int = 0
    most: int = 0  # of the whole numbers, if rounded here


def part(tensor: Tensor, first: int, weights: int) -> np.ndarray:
    return np.fromfile(
        tensor.path, np.uint8, bytes_of(tensor.kind, weights), offset=tensor.at + bytes_of(tensor.kind, first)
    )


def replace(piece: Piece) -> tuple[str, float, float]:
    """Write one piece. Returns the squares of the error and of the original."""
    old = read(part(piece.old, piece.first, piece.weights), piece.old.kind)
    if piece.ternii:
        scales, numbers = unpack(part(piece.ternii, piece.ternii_first, piece.weights), piece.ternii.kind)
    else:
        scales, numbers = fit(old, piece.most)
    raw = write(scales, numbers, piece.old.kind)
    with open(piece.out, "r+b") as f:
        f.seek(piece.old.at + bytes_of(piece.old.kind, piece.first))
        f.write(raw.tobytes())
    new = read(raw, piece.old.kind)
    return piece.name, float(((new - old) ** 2).sum()), float((old**2).sum())


def pieces(original: dict[str, Tensor], ternii: dict[str, Tensor], out: Path, nine: bool, mixers: bool) -> list[Piece]:
    todo = []

    def add(name: str, old: Tensor, skip: int, weights: int, new: Tensor | None, most: int = 0) -> None:
        for at in range(0, weights, STEP):
            size = min(STEP, weights - at)
            todo.append(Piece(name, old, str(out / Path(old.path).name), skip + at, size, new, at, most))

    for name, new in ternii.items():
        if new.kind not in (TQ9, TQ27):
            continue
        target, rows = name, 0
        if name not in original:
            kind = name.split(".")[2]
            joined, rows = JOINED[kind]
            target = name.replace(kind, joined)
        old = original[target]
        if old.kind not in (Q8_0, BF16) or old.shape[0] != new.shape[0] or old.weights < new.weights:
            raise ValueError(f"{name} {new.shape} does not go into {target} {old.shape}, type {old.kind}")
        if rows == 0 and target == name and old.shape != new.shape:
            raise ValueError(f"{name} has another shape: {new.shape}, not {old.shape}")
        if nine and new.kind == TQ27 and "_exps." in name:
            add(name, old, 0, new.weights, None, 4)
        else:
            add(name, old, rows * old.shape[0], new.weights, new)
    if mixers:
        for name, old in original.items():
            if re.search(r"(^|[._])hc_", name) and len(old.shape) == 2 and old.kind in (Q8_0, BF16):
                add(name, old, 0, old.weights, None, 13)
    return todo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path)
    parser.add_argument("ternii", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--nine", action="store_true")
    parser.add_argument("--mixers", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    files = sorted(args.original.glob("*.gguf"))
    original = {name: tensor for path in files for name, tensor in tensors(path).items()}
    todo = pieces(original, tensors(args.ternii), args.out, args.nine, args.mixers)
    args.out.mkdir(parents=True, exist_ok=True)
    errors, squares = defaultdict(float), defaultdict(float)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(shutil.copyfile, files, [args.out / path.name for path in files]))
        for name, error, square in pool.map(replace, todo):
            errors[name] += error
            squares[name] += square
    kinds = defaultdict(list)
    for name, error in errors.items():
        kinds[re.sub(r"\d+", "N", name)].append((error / squares[name]) ** 0.5)
    print("relative error of the weights, mean and largest of the tensors")
    for kind, found in kinds.items():
        print(f"  {kind:32s} {len(found):3d}  {np.mean(found):.3f}  {max(found):.3f}")
    # Rows in another order would make this about 1.4.
    wrong = [name for name, error in errors.items() if not error < 0.25 * squares[name]]
    if wrong:
        raise SystemExit(f"these do not look like the same weights: {wrong}")


if __name__ == "__main__":
    main()
