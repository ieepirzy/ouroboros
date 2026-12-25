"""Ternii's weights must arrive exactly, in the right rows, and nothing else may change."""

import struct
from pathlib import Path

import numpy as np
import pytest
from graft import BF16, GROUP, Q8_0, TQ9, TQ27, WORDS, bytes_of, fit, main, read, tensors, unpack

F32 = 0
GATE = 8192  # the first row of the gate in the joined matrix


def pack(scales: np.ndarray, numbers: np.ndarray, kind: int) -> np.ndarray:
    """From the description in Ternii's patch for gguf-py, with Python's own integers."""
    levels, bits = (9, 16) if kind == TQ9 else (27, 24)
    raw = bytearray()
    for scale, group in zip(scales, numbers, strict=True):
        digits = [int(n) + levels // 2 for n in group] + [0] * (5 * WORDS - GROUP)
        words = []
        for word in range(WORDS):
            value = 0
            for digit in range(5):
                value = value * levels + digits[digit * WORDS + word]
            words.append(-(-(value << bits) // levels**5))
        raw += struct.pack("<e", scale) + b"".join(struct.pack("<H", w & 0xFFFF) for w in words)
        if bits == 24:
            raw += bytes(w >> 16 for w in words)
    return np.frombuffer(bytes(raw), np.uint8)


def gguf(path: Path, content: dict[str, tuple[int, tuple[int, ...], np.ndarray]]) -> None:
    def text(s: str) -> bytes:
        return struct.pack("<Q", len(s)) + s.encode()

    head = b"GGUF" + struct.pack("<IQQ", 3, len(content), 2)
    head += text("general.name") + struct.pack("<I", 8) + text("test")
    head += text("some.list") + struct.pack("<IIQ3i", 9, 5, 3, 1, 2, 3)
    data = b""
    for name, (kind, shape, raw) in content.items():
        head += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape)
        head += struct.pack("<IQ", kind, len(data))
        data += raw.tobytes()
        data += bytes(-len(data) % 32)
    path.write_bytes(head + bytes(-len(head) % 32) + data)


def ternii(rng, weights: int, kind: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    most = 4 if kind == TQ9 else 13
    scales = rng.uniform(1e-4, 1e-2, weights // GROUP).astype(np.float16)
    numbers = rng.integers(-most, most + 1, (weights // GROUP, GROUP)).astype(np.int8)
    return scales.astype(np.float32)[:, None] * numbers, scales, numbers


def as_q8(weights: np.ndarray) -> np.ndarray:
    blocks = weights.reshape(-1, 32)
    scale = (np.abs(blocks).max(axis=1) / 127).astype(np.float16)
    raw = np.empty((len(blocks), 34), np.uint8)
    raw[:, :2] = scale[:, None].view(np.uint8)
    raw[:, 2:] = np.rint(blocks / scale[:, None]).clip(-127, 127).astype(np.int8).view(np.uint8)
    return raw.reshape(-1)


def as_bf16(weights: np.ndarray) -> np.ndarray:
    return (weights.astype(np.float32).ravel().view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)


@pytest.mark.parametrize("kind", [TQ9, TQ27])
def test_unpacking_returns_what_was_packed(kind):
    _, scales, numbers = ternii(np.random.default_rng(1), 64 * GROUP, kind)
    numbers[0], numbers[1] = numbers.min(), numbers.max()
    raw = pack(scales, numbers, kind)
    assert len(raw) == bytes_of(kind, 64 * GROUP)
    got_scales, got = unpack(raw, kind)
    assert (got_scales == scales).all() and (got == numbers).all()


@pytest.fixture
def files(tmp_path):
    """A model in two files, and the same with other weights in Ternii's format. All about 5% off."""
    rng = np.random.default_rng(2)
    shapes = {
        "blk.0.ffn_up_exps.weight": (TQ9, Q8_0, (256, 8, 4)),
        "blk.0.ffn_down_exps.weight": (TQ27, Q8_0, (128, 16, 4)),
        "blk.3.indexer.q_proj.weight": (TQ27, BF16, (256, 16)),
        "blk.0.attn_qkv.weight": (TQ27, Q8_0, (128, GATE)),
        "blk.0.attn_gate.weight": (TQ27, Q8_0, (128, GATE // 2)),
    }
    wanted, new, old = {}, {}, {}
    for name, (kind, _, shape) in shapes.items():
        weights = int(np.prod(shape))
        wanted[name], scales, numbers = ternii(rng, weights, kind)
        new[name] = (kind, shape, pack(scales, numbers, kind))
        old[name] = wanted[name] * rng.uniform(0.95, 1.05, wanted[name].shape)
    mixer = rng.normal(0, 0.01, (260 * 1024) // GROUP * GROUP).reshape(-1, GROUP)
    new["blk.0.hc_ffn_down.weight"] = (Q8_0, (1024, 256), as_q8(mixer[: 256 * 8]))
    router = rng.normal(0, 1, 512).astype(np.float32)
    new["blk.0.ffn_gate_inp.weight"] = (F32, (256, 2), router)
    gguf(tmp_path / "ternii.gguf", new)

    (tmp_path / "original").mkdir()
    qkv = np.concatenate([old.pop("blk.0.attn_qkv.weight"), old.pop("blk.0.attn_gate.weight")])
    stored = {
        name: (shapes[name][1], shapes[name][2], (as_q8 if shapes[name][1] == Q8_0 else as_bf16)(weights))
        for name, weights in old.items()
    }
    gguf(tmp_path / "original" / "a-1.gguf", stored)
    rest = {
        "blk.0.hc_ffn_down_inject.weight": (BF16, (1024, 260), as_bf16(mixer)),
        "blk.0.attn_qkv_gate.weight": (Q8_0, (128, GATE * 3 // 2), as_q8(qkv)),
        "blk.0.ffn_gate_inp.weight": (F32, (256, 2), router),
    }
    gguf(tmp_path / "original" / "a-2.gguf", rest)
    return tmp_path, wanted


def run(monkeypatch, folder: Path, *options: str) -> dict[str, np.ndarray]:
    monkeypatch.setattr(
        "sys.argv",
        ["graft", *(str(folder / p) for p in ("original", "ternii.gguf", "out")), "--workers", "2", *options],
    )
    main()
    found = {}
    for path in sorted((folder / "out").glob("*.gguf")):
        for name, t in tensors(path).items():
            size = t.weights * 4 if t.kind == F32 else bytes_of(t.kind, t.weights)
            raw = np.fromfile(path, np.uint8, size, offset=t.at)
            found[name] = raw.view(np.float32) if t.kind == F32 else read(raw, t.kind)
    return found


def test_weights_arrive_exactly_and_nothing_else_changes(files, monkeypatch):
    folder, wanted = files
    before = {p.name: p.read_bytes() for p in (folder / "original").iterdir()}
    found = run(monkeypatch, folder)
    for name in ("blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"):
        assert (found[name] == wanted[name]).all()
    joined = found["blk.0.attn_qkv_gate.weight"]
    assert (joined[:GATE] == wanted["blk.0.attn_qkv.weight"]).all()
    assert (joined[GATE:] == wanted["blk.0.attn_gate.weight"]).all()
    near = "blk.3.indexer.q_proj.weight"
    assert (np.abs(found[near] - wanted[near]) <= np.abs(wanted[near]) * 2**-8).all()
    assert {p.name: p.read_bytes() for p in (folder / "original").iterdir()} == before

    # Outside the replaced tensors every byte is the original's.
    for path in (folder / "original").iterdir():
        old, new = np.frombuffer(before[path.name], np.uint8).copy(), np.fromfile(folder / "out" / path.name, np.uint8)
        for name, t in tensors(path).items():
            if "hc_" not in name and "gate_inp" not in name:
                old[t.at : t.at + bytes_of(t.kind, t.weights)] = new[t.at : t.at + bytes_of(t.kind, t.weights)]
        assert (old == new).all()


def test_the_mix_that_fits(files, monkeypatch):
    folder, wanted = files
    plain = run(monkeypatch, folder)
    found = run(monkeypatch, folder, "--nine", "--mixers")
    levels = {name: max(len(np.unique(group)) for group in weights) for name, weights in found.items()}
    assert levels["blk.0.ffn_down_exps.weight"] <= 9 < 27 >= levels["blk.0.hc_ffn_down_inject.weight"] > 9
    changed = {name for name in found if (found[name] != plain[name]).any()}
    assert changed == {"blk.0.ffn_down_exps.weight", "blk.0.hc_ffn_down_inject.weight"}


def test_other_rows_are_noticed(files, monkeypatch):
    folder, _ = files
    ours = tensors(folder / "ternii.gguf")["blk.0.ffn_up_exps.weight"]
    raw = np.fromfile(folder / "ternii.gguf", np.uint8)
    here = slice(ours.at, ours.at + bytes_of(TQ9, ours.weights))
    raw[here] = np.roll(raw[here], bytes_of(TQ9, GROUP))
    raw.tofile(folder / "ternii.gguf")
    with pytest.raises(SystemExit, match="ffn_up_exps"):
        run(monkeypatch, folder)


@pytest.mark.parametrize("most", [4, 13])
def test_fit_is_close_to_the_best_scale(most):
    weights = np.random.default_rng(3).laplace(0, 0.01, (50, GROUP)).astype(np.float32)
    scales, numbers = fit(weights, most)
    assert numbers.min() >= -most and numbers.max() <= most
    got = ((weights - scales.astype(np.float32)[:, None] * numbers) ** 2).sum(axis=1)
    best = np.full(50, np.inf)
    for part in np.linspace(0.05, 1.2, 2000):
        scale = np.abs(weights).max(axis=1, keepdims=True) * part / most
        best = np.minimum(best, ((weights - scale * np.clip(np.rint(weights / scale), -most, most)) ** 2).sum(axis=1))
    assert (got <= best * 1.05).all() and got.sum() <= best.sum() * 1.01


def test_fit_of_zeros():
    scales, numbers = fit(np.zeros((2, GROUP), np.float32), 4)
    assert (scales.astype(np.float32)[:, None] * numbers == 0).all()
