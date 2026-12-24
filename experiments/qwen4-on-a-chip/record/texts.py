"""Download the texts to record. Public, openly licensed sources; writes texts/<kind>.txt and texts/sources.json.

python texts.py <output directory>
"""

import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
CHARS = {"english": 110_000, "finnish": 80_000, "chinese": 45_000, "math": 75_000, "chat": 110_000, "code": 100_000}
CLIP = 9_000  # characters kept of one document, so that a text has many documents
ROWS = "https://datasets-server.huggingface.co/rows"
CODE = {  # repository, tag, licence, files
    "python/cpython": ("v3.13.1", "PSF-2.0", ["Lib/heapq.py", "Lib/textwrap.py", "Lib/graphlib.py", "Lib/csv.py"]),
    "redis/redis": ("7.2.4", "BSD-3-Clause", ["src/adlist.c", "src/intset.c", "src/bio.c"]),
    "BurntSushi/ripgrep": ("14.1.1", "MIT", ["crates/globset/src/glob.rs", "crates/searcher/src/lines.rs"]),
    "golang/go": (
        "go1.23.4",
        "BSD-3-Clause",
        ["src/container/list/list.go", "src/strings/builder.go", "src/sort/sort.go"],
    ),
    "expressjs/express": ("4.21.2", "MIT", ["lib/router/index.js", "lib/view.js", "lib/utils.js"]),
    "d3/d3-array": ("v3.2.4", "ISC", ["src/bin.js", "src/quantile.js", "src/ticks.js", "src/group.js"]),
}


def get(url: str) -> bytes:
    for attempt in range(6):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "text-fetch/1.0"})
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.read()
        except OSError as error:
            last = error
            time.sleep(2**attempt)
    raise SystemExit(f"{url}: {last}")


def rows(dataset: str, config: str, split: str, offset: int, length: int) -> tuple[list[dict], int]:
    query = dict(dataset=dataset, config=config, split=split, offset=offset, length=length)
    reply = json.loads(get(ROWS + "?" + urllib.parse.urlencode(query)))
    return [entry["row"] for entry in reply["rows"]], reply["num_rows_total"]


def revision(dataset: str) -> str:
    return json.loads(get(f"https://huggingface.co/api/datasets/{dataset}"))["sha"]


def wikipedia(lang: str, rng: random.Random, chars: int) -> tuple[list[str], list[str]]:
    dataset, config = "wikimedia/wikipedia", f"20231101.{lang}"
    total = rows(dataset, config, "train", 0, 1)[1]
    texts, ids, floor = [], [], 1_500 if lang == "zh" else 3_000
    while sum(map(len, texts)) < chars:
        for row in rows(dataset, config, "train", rng.randrange(total - 20), 20)[0]:
            if len(row["text"]) >= floor:  # no stubs; one article per random place
                texts.append(f"{row['title']}\n\n{row['text'][: CLIP if lang != 'zh' else 4_000]}")
                ids.append(row["url"])
                break
    return texts, ids


def math(rng: random.Random, chars: int) -> tuple[list[str], list[str]]:
    dataset, texts, ids = "project-numina/NuminaMath-CoT", [], []
    total = rows(dataset, "default", "train", 0, 1)[1]
    while sum(map(len, texts)) < chars:
        offset = rng.randrange(total - 5)
        for i, row in enumerate(rows(dataset, "default", "train", offset, 5)[0]):
            texts.append(f"Problem: {row['problem']}\n\nSolution: {row['solution']}")
            ids.append(f"{offset + i} ({row['source']})")
    return texts, ids


def chat(rng: random.Random, chars: int) -> tuple[list[str], list[str]]:
    """English conversations, the best-ranked reply at each turn, in the model's chat format."""
    dataset, texts, ids = "OpenAssistant/oasst2", [], []
    total = rows(dataset, "default", "train", 0, 1)[1]
    while sum(map(len, texts)) < chars:
        page = rows(dataset, "default", "train", rng.randrange(total - 100), 100)[0]
        children: dict = {}
        for row in page:
            children.setdefault(row["parent_id"], []).append(row)
        for root in children.get(None, []):
            if root["lang"] != "en" or root["deleted"]:
                continue
            turns, at = [root], root
            while children.get(at["message_id"]):
                at = min(children[at["message_id"]], key=lambda r: 99 if r["rank"] is None else r["rank"])
                turns.append(at)
            if len(turns) % 2:
                turns.pop()  # end on a reply
            if not turns or root["message_id"] in ids:
                continue
            text = ""
            for turn in turns:
                user = turn["role"] == "prompter"
                think = "" if user else "<think>\n\n</think>\n\n"
                text += f"<|im_start|>{'user' if user else 'assistant'}\n{think}{turn['text']}<|im_end|>\n"
            texts.append(text)
            ids.append(root["message_id"])
    return texts, ids


def code(rng: random.Random, chars: int) -> tuple[list[str], list[str]]:
    texts, ids = [], []
    for repo, (tag, licence, files) in CODE.items():
        for path in files:
            url = f"https://raw.githubusercontent.com/{repo}/{tag}/{path}"
            texts.append(get(url).decode()[:CLIP])
            ids.append(f"{url} ({licence})")
    order = rng.sample(range(len(texts)), len(texts))
    return [texts[i] for i in order], [ids[i] for i in order]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    made = {
        "english": (lambda r, n: wikipedia("en", r, n), "wikimedia/wikipedia", "20231101.en", "CC BY-SA 3.0, GFDL"),
        "finnish": (lambda r, n: wikipedia("fi", r, n), "wikimedia/wikipedia", "20231101.fi", "CC BY-SA 3.0, GFDL"),
        "chinese": (lambda r, n: wikipedia("zh", r, n), "wikimedia/wikipedia", "20231101.zh", "CC BY-SA 3.0, GFDL"),
        "math": (math, "project-numina/NuminaMath-CoT", "default", "Apache-2.0"),
        "chat": (chat, "OpenAssistant/oasst2", "default", "Apache-2.0"),
        "code": (code, None, None, "per file"),
    }
    sources = {}
    for seed, (kind, (make, dataset, config, licence)) in enumerate(made.items()):
        texts, ids = make(random.Random(seed), CHARS[kind])
        joined = ("" if kind == "chat" else "\n\n\n").join(texts)
        (OUT / f"{kind}.txt").write_text(joined)
        sources[kind] = dict(dataset=dataset, config=config, licence=licence, documents=ids, characters=len(joined))
        if dataset:
            sources[kind]["revision"] = revision(dataset)
        print(f"{kind}: {len(texts)} documents, {len(joined)} characters")
    (OUT / "sources.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
