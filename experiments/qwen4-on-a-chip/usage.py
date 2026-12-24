"""Which experts does Qwen4-35B-A3B use, and does the answer depend on the text?

People who quantize models publish "importance matrix" files: statistics that llama.cpp collected while the model
read a calibration text. For a mixture-of-experts layer they hold how many tokens each expert processed. So real expert
usage can be read without running the model.

    python usage.py          # the tables in the README, from usage.json
    python usage.py --fetch  # read the counters again from Hugging Face, about 2 MB
"""

import argparse
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LAYERS, EXPERTS, PER_TOKEN = 40, 256, 8
HUB = "https://huggingface.co"
TEXTS = {
    "unsloth": (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "imatrix_unsloth.gguf_file",
    ),
    "bartowski": (
        "bartowski/Qwen4-35B-A3B-GGUF",
        "beca70cfdea28322e3ed11e224848936fb0ccfc6",
        "Qwen4-35B-A3B-imatrix.gguf",
    ),
    "mradermacher": (
        "mradermacher/Qwen4-35B-A3B-i1-GGUF",
        "7c2e0ee31170dca44a6d05b2c9fa3a23341b7f65",
        "Qwen4-35B-A3B.imatrix.gguf",
    ),
    "zhangyubin": (
        "zhangyubin/Qwen4-35B-A3B-LowVRAM-imatrix",
        "8debd992833c9ece06bdcfed9455585bbfa021c4",
        "imatrix/imatrix.gguf",
    ),
    "zhangyubin-zhen": (
        "zhangyubin/Qwen4-35B-A3B-LowVRAM-imatrix",
        "8debd992833c9ece06bdcfed9455585bbfa021c4",
        "imatrix/imatrix-zhen.gguf",
    ),
}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
FLOAT32 = 0


def get(url: str, start: int, size: int) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + size - 1}"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        if reply.status != 206:
            raise SystemExit(f"{url}: the server ignored the byte range")
        return reply.read()


class Header:
    """The start of a GGUF file: metadata, then the name, shape, type and offset of every tensor."""

    def __init__(self, raw: bytes):
        self.raw, self.at = raw, 0
        if self.take("I") != struct.unpack("<I", b"GGUF")[0]:
            raise SystemExit("not a GGUF file")
        self.take("I")  # version
        tensors, entries = self.take("Q"), self.take("Q")
        self.meta = {self.string(): self.value(self.take("I")) for _ in range(entries)}
        self.tensors = {}
        for _ in range(tensors):
            name = self.string()
            shape = [self.take("Q") for _ in range(self.take("I"))]
            self.tensors[name] = (shape, self.take("I"), self.take("Q"))
        align = self.meta.get("general.alignment", 32)
        self.data = (self.at + align - 1) // align * align

    def take(self, kind: str):
        (value,) = struct.unpack_from("<" + kind, self.raw, self.at)
        self.at += struct.calcsize("<" + kind)
        return value

    def string(self) -> str:
        size = self.take("Q")
        self.at += size
        return self.raw[self.at - size : self.at].decode()

    def value(self, kind: int):
        if kind == 8:
            return self.string()
        if kind == 9:
            inner, count = self.take("I"), self.take("Q")
            return [self.value(inner) for _ in range(count)]
        return self.take(SCALARS[kind])


def fetch(repo: str, revision: str, path: str) -> dict:
    url = f"{HUB}/{repo}/resolve/{revision}/{path}"
    head = Header(get(url, 0, 400_000))

    def floats(name: str) -> np.ndarray:
        shape, kind, offset = head.tensors[name]
        if kind != FLOAT32:
            raise SystemExit(f"{name}: expected 32-bit floats")
        return np.frombuffer(get(url, head.data + offset, 4 * int(np.prod(shape))), "<f4")

    counts = [floats(f"blk.{layer}.ffn_down_exps.weight.counts").astype(int).tolist() for layer in range(LAYERS)]
    tokens = int(floats("blk.0.ffn_gate_inp.weight.counts")[0])
    return {"text": head.meta["imatrix.datasets"][0].split("/")[-1], "tokens": tokens, "counts": counts}


def load() -> dict[str, np.ndarray]:
    """For each text, the probability that a token uses an expert, by layer and expert."""
    usage = {}
    for name, entry in json.loads((HERE / "usage.json").read_text()).items():
        counts = np.array(entry["counts"], dtype=float)
        if counts.shape != (LAYERS, EXPERTS) or abs(counts.sum() / LAYERS / entry["tokens"] - PER_TOKEN) > 0.01:
            raise SystemExit(f"{name}: these counts are not {PER_TOKEN} experts per token")
        usage[name] = PER_TOKEN * counts / counts.sum(1, keepdims=True)
    return usage


def hottest(p: np.ndarray, n: int) -> np.ndarray:
    return np.argsort(-p, axis=1)[:, :n]


def covered(p: np.ndarray, chosen: np.ndarray) -> float:
    """The share of all expert uses that goes to the chosen experts."""
    return float(np.take_along_axis(p, chosen, 1).sum(1).mean() / PER_TOKEN)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fetch", action="store_true", help="read the counters from Hugging Face again")
    if p.parse_args().fetch:
        got = {name: fetch(*source) for name, source in TEXTS.items()}
        lines = [f'"{name}": {json.dumps(entry, separators=(",", ":"))}' for name, entry in got.items()]
        (HERE / "usage.json").write_text("{\n" + ",\n".join(lines) + "\n}\n")
    usage = load()
    tokens = {name: entry["tokens"] for name, entry in json.loads((HERE / "usage.json").read_text()).items()}

    print("Share of expert uses that goes to the hottest N of 256 experts, mean over 40 layers\n")
    sizes = (8, 32, 64, 128)
    print(f"{'text':16}{'tokens':>9}" + "".join(f"{f'top {n}':>9}" for n in sizes) + f"{'hottest':>9}{'unused':>8}")
    for name, use in usage.items():
        shares = "".join(f"{covered(use, hottest(use, n)):9.0%}" for n in sizes)
        print(f"{name:16}{tokens[name]:9}{shares}{use.max(1).mean():9.0%}{int((use == 0).sum()):8}")
    print(f"{'if all equal':25}" + "".join(f"{n / EXPERTS:9.0%}" for n in sizes) + f"{PER_TOKEN / EXPERTS:9.0%}")

    print("\nThe hottest 64, chosen on one text (row), used on another (column)\n")
    print(" " * 16 + "".join(f"{name[:15]:>16}" for name in usage))
    for name, use in usage.items():
        print(f"{name:16}" + "".join(f"{covered(other, hottest(use, 64)):16.0%}" for other in usage.values()))


if __name__ == "__main__":
    main()
