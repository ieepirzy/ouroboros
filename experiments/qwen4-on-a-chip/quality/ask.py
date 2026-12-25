"""Ask a llama-server questions with one right answer, let it think first, and compare two models.

    python ask.py questions OUT [--aime 60] [--mmlu 140]
    python ask.py answer QUESTIONS OUT --seed 1 --at-once 32 --most 30000 [--url http://127.0.0.1:8080]
    python ask.py report ORIGINAL OTHER            # answers of both, for the same questions and seeds
    python ask.py lines ANSWERS --answers 32 --most 2048   # for compare.cpp

Questions are the AIME of 2025 and 2026, whose answers are whole numbers, and MMLU-Pro, with up to ten choices. They are
read from Hugging Face and not kept here. Answers are appended to OUT one by one, and those already there are skipped.
"""

import argparse
import json
import random
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROWS = "https://datasets-server.huggingface.co/rows?"
SAMPLING = {"temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.0}  # what Qwen recommends for thinking
NUMBER = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CHOICE = "\n\nPlease reason step by step, and put only the letter of your final answer within \\boxed{}."


def fetch(url: str, body: dict | None = None, timeout: float = 60) -> dict:
    request = urllib.request.Request(
        url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.load(answer)


def rows(dataset: str, split: str, start: int, count: int) -> list[dict]:
    query = {"dataset": dataset, "config": "default", "split": split, "offset": start, "length": count}
    for attempt in range(6):
        try:
            return [r["row"] for r in fetch(ROWS + urllib.parse.urlencode(query))["rows"]]
        except OSError as error:
            print(f"{dataset}: {error}, once more", file=sys.stderr)
            time.sleep(5 * 2**attempt)
    raise SystemExit(f"could not read {dataset}")


def questions(aime: int, mmlu: int) -> list[dict]:
    found = []
    for year in (2025, 2026):
        for r in rows(f"MathArena/aime_{year}", "train", 0, 30)[: (aime + 1) // 2]:
            name = f"aime-{year}-{r['problem_idx']}"
            found.append({"id": name, "kind": "aime", "ask": r["problem"] + NUMBER, "right": str(r["answer"])})
    found = found[:aime]
    # The 12,032 questions are sorted by subject. Short stretches from all over cover them in proportion.
    stretch, pages = 5, -(-mmlu // 5)
    for page in range(pages):
        for r in rows("TIGER-Lab/MMLU-Pro", "test", page * 12_000 // pages, stretch):
            choices = "\n".join(f"{chr(65 + i)}. {option}" for i, option in enumerate(r["options"]))
            found.append(
                {
                    "id": f"mmlu-{r['question_id']}",
                    "kind": "mmlu",
                    "ask": f"{r['question']}\n\n{choices}{CHOICE}",
                    "right": r["answer"],
                }
            )
    return found[: aime + mmlu]


def final(text: str) -> str | None:
    """What stands in the last \\boxed{}."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, inside = 1, ""
    for c in text[start + len("\\boxed{") :]:
        depth += (c == "{") - (c == "}")
        if depth == 0:
            break
        inside += c
    return re.sub(r"\\(text|textbf|mathrm|mathbf)\{([^{}]*)\}", r"\2", inside).strip()


def is_right(kind: str, text: str, right: str) -> bool:
    got = final(text)
    if not got:
        return False
    if kind == "aime":
        number = re.sub(r"\\[,;! ]|[\s$,]|\^?\\circ|\^\{\\circ\}", "", got)
        return number.isdigit() and int(number) == int(right)
    letter = re.match(r"\W*([A-Z])(?![A-Za-z])", got)
    return letter is not None and letter[1] == right


def answer(url: str, question: dict, seed: int, most: int) -> dict:
    def tokens(text: str) -> list[int]:
        return fetch(f"{url}/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    messages = [{"role": "user", "content": question["ask"]}]
    asked = tokens(fetch(f"{url}/apply-template", {"messages": messages})["prompt"])
    body = {"prompt": asked, "n_predict": most, "seed": seed, "return_tokens": True, "cache_prompt": False, **SAMPLING}
    got = fetch(f"{url}/completion", body, timeout=6 * 3600)
    # The end of the thinking is a control token, which the server leaves out of the text.
    written, end = got["tokens"], tokens("</think>")
    thought = end[0] in written if len(end) == 1 else False
    after = written[written.index(end[0]) + 1 :] if thought else []
    text = fetch(f"{url}/detokenize", {"tokens": after})["content"] if after else ""
    return {
        "id": question["id"],
        "kind": question["kind"],
        "seed": seed,
        "right": is_right(question["kind"], text, question["right"]),
        "finished": got["stop_type"] != "limit",
        "thought": thought,  # and came to an end with it
        "got": final(text),
        "wanted": question["right"],
        "tokens": len(written),
        "text": got["content"],
        "asked": asked,
        "written": written,
    }


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def answer_all(url: str, asked: list[dict], out: Path, seed: int, at_once: int, most: int) -> None:
    have = {(a["id"], a["seed"]) for a in load(out)}
    todo = [q for q in asked if (q["id"], seed) not in have]
    lock, start, tokens = threading.Lock(), time.time(), 0
    with ThreadPoolExecutor(at_once) as pool, open(out, "a") as f:
        for n, done in enumerate(as_completed([pool.submit(answer, url, q, seed, most) for q in todo]), 1):
            a = done.result()
            with lock:
                f.write(json.dumps(a) + "\n")
                f.flush()
            tokens += a["tokens"]
            word = "right" if a["right"] else "wrong" if a["finished"] else "cut off"
            passed = time.time() - start
            print(
                f"{n:4d}/{len(todo)} {a['id']:16s} {word:8s}{a['tokens']:6d} tokens  "
                f"{passed:5.0f} s, {tokens / passed:6.0f} tokens/s in all",
                flush=True,
            )


def report(original: list[dict], other: list[dict], draws: int = 10_000) -> list[str]:
    """Only questions and seeds that both answered count. The range is of 95%, drawing questions with replacement."""
    ours, theirs = ({(a["id"], a["seed"]): a for a in answers} for answers in (original, other))
    both = sorted(ours.keys() & theirs.keys())
    out = [f"{'':8s}{'answers':>8s}  {'right':>13s}  {'difference':>22s}  {'finished':>13s}  {'mean tokens':>15s}"]
    for kind in [*dict.fromkeys(ours[k]["kind"] for k in both), "all"]:
        keys = [k for k in both if kind in ("all", ours[k]["kind"])]
        by_question = defaultdict(list)
        for k in keys:
            by_question[k[0]].append(theirs[k]["right"] - ours[k]["right"])
        groups, rng = list(by_question.values()), random.Random(0)
        means = []
        for _ in range(draws):
            drawn = rng.choices(groups, k=len(groups))
            means.append(sum(map(sum, drawn)) / sum(map(len, drawn)))
        means.sort()
        low, high = means[int(draws * 0.025)], means[int(draws * 0.975)]

        def pair(what: str, scale: float = 100, keys=keys) -> tuple[float, float]:
            return tuple(scale * sum(a[k][what] for k in keys) / len(keys) for a in (ours, theirs))

        right, finished, tokens = pair("right"), pair("finished"), pair("tokens", 1)
        out.append(
            f"{kind:8s}{len(keys):8d}  {right[0]:5.1f} → {right[1]:5.1f}  "
            f"{right[1] - right[0]:+5.1f} ({100 * low:+5.1f} to {100 * high:+5.1f})  "
            f"{finished[0]:5.1f} → {finished[1]:5.1f}  {tokens[0]:6.0f} → {tokens[1]:6.0f}"
        )
    return out


def lines(answers: list[dict], count: int, most: int) -> list[str]:
    """Question and the first tokens of the answer, the kinds in turn, one answer per question."""
    kinds = defaultdict(dict)
    for a in answers:
        if a["written"]:
            kinds[a["kind"]].setdefault(a["id"], a)
    queues, chosen = [list(k.values()) for k in kinds.values()], []
    while len(chosen) < count and any(queues):
        chosen += [q.pop(0) for q in queues if q]
    return [" ".join(map(str, [len(a["asked"]), *a["asked"], *a["written"][:most]])) for a in chosen[:count]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("questions")
    p.add_argument("out", type=Path)
    p.add_argument("--aime", type=int, default=60)
    p.add_argument("--mmlu", type=int, default=140)
    p = commands.add_parser("answer")
    p.add_argument("questions", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--at-once", type=int, default=32)
    p.add_argument("--most", type=int, default=30_000)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p = commands.add_parser("report")
    p.add_argument("original", type=Path)
    p.add_argument("other", type=Path)
    p = commands.add_parser("lines")
    p.add_argument("answers_file", type=Path)
    p.add_argument("--answers", type=int, default=32)
    p.add_argument("--most", type=int, default=2048)
    args = parser.parse_args()
    if args.command == "questions":
        found = questions(args.aime, args.mmlu)
        args.out.write_text("".join(json.dumps(q) + "\n" for q in found))
        print(f"{len(found)} questions")
    elif args.command == "answer":
        answer_all(args.url, load(args.questions), args.out, args.seed, args.at_once, args.most)
    elif args.command == "report":
        print("\n".join(report(load(args.original), load(args.other))))
    else:
        print("\n".join(lines(load(args.answers_file), args.answers, args.most)))


if __name__ == "__main__":
    main()
