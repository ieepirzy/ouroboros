"""The right answers must count as right, the others not, and only what comes after the thinking."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from ask import answer, answer_all, final, is_right, lines, load, report


@pytest.mark.parametrize(
    "text, wanted",
    [
        (r"so \boxed{70}.", "70"),
        (r"\boxed{1} no, \boxed{\text{B}}", "B"),
        (r"\boxed{\frac{1}{2}}", r"\frac{1}{2}"),
        (r"\boxed{ (C) }", "(C)"),
        ("70", None),
        (r"\boxed{", ""),
    ],
)
def test_final(text, wanted):
    assert final(text) == wanted


@pytest.mark.parametrize(
    "kind, text, right, wanted",
    [
        ("aime", r"\boxed{070}", "70", True),
        ("aime", r"\boxed{71}", "70", False),
        ("aime", "70", "70", False),
        ("aime", r"\boxed{x=70}", "70", False),
        ("mmlu", r"\boxed{D}", "D", True),
        ("aime", r"\boxed{336^\circ}", "336", True),
        ("aime", r"\boxed{1,\!024}", "1024", True),
        ("aime", r"\boxed{7.0}", "70", False),
        ("mmlu", r"\boxed{D. Dogs}", "D", True),
        ("mmlu", r"\boxed{(D)}", "D", True),
        ("mmlu", r"\boxed{\text{D}}", "D", True),
        ("mmlu", r"\boxed{D: 5}", "D", True),
        ("mmlu", r"\boxed{Dog}", "D", False),
        ("mmlu", r"\boxed{A}", "D", False),
        ("mmlu", r"\boxed{}", "D", False),
    ],
)
def test_is_right(kind, text, right, wanted):
    assert is_right(kind, text, right) is wanted


END, STOP = 1000, 1001  # control tokens, which a llama-server does not show in the text of an answer


def words(tokens):
    return "".join(chr(t) for t in tokens if t < END)


class Server(BaseHTTPRequestHandler):
    """Answers like llama-server, with one token per letter."""

    replies: dict[str, list[int]] = {}
    asked: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/apply-template":
            reply = {"prompt": "<user>" + body["messages"][0]["content"]}
        elif self.path == "/tokenize":
            assert body["parse_special"] and not body["add_special"]
            reply = {"tokens": [END] if body["content"] == "</think>" else [ord(c) for c in body["content"]]}
        elif self.path == "/detokenize":
            reply = {"content": words(body["tokens"])}
        else:
            self.asked.append(body)
            tokens = self.replies[words(body["prompt"])]
            cut = tokens[: body["n_predict"]]
            stop = "limit" if len(cut) < len(tokens) else "eos"
            reply = {"content": words(cut), "tokens": cut, "stop_type": stop}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *_):
        pass


@pytest.fixture
def url():
    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Server.asked = []
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def spell(thinking: str, said: str | None) -> list[int]:
    return [ord(c) for c in thinking] + ([END, *(ord(c) for c in said), STOP] if said is not None else [])


ONE = {"id": "a", "kind": "aime", "ask": "one", "right": "7"}


@pytest.mark.parametrize(
    "thinking, said, most, right, finished, thought",
    [
        ("hm", r"\boxed{7}", 99, True, True, True),
        ("hm", r"\boxed{8}", 99, False, True, True),
        (r"maybe \boxed{7}", "I do not know", 99, False, True, True),
        (r"\boxed{7} " * 9, None, 20, False, False, False),
        ("hm", r"\boxed{7} and then much more", 14, True, False, True),
    ],
)
def test_only_what_follows_the_thinking_counts(url, thinking, said, most, right, finished, thought):
    Server.replies = {"<user>one": spell(thinking, said)}
    a = answer(url, ONE, 5, most)
    assert (a["right"], a["finished"], a["thought"]) == (right, finished, thought)
    assert a["written"] == spell(thinking, said)[:most] and a["tokens"] == len(a["written"])
    assert Server.asked[0]["seed"] == 5 and Server.asked[0]["temperature"] == 1.0


def test_answers_that_exist_are_not_asked_again(url, tmp_path):
    Server.replies = {"<user>one": spell("", r"\boxed{7}"), "<user>two": spell("", r"\boxed{7}")}
    asked = [ONE, ONE | {"id": "b", "ask": "two"}]
    out = tmp_path / "answers.jsonl"
    answer_all(url, asked[:1], out, 1, 2, 99)
    answer_all(url, asked, out, 1, 2, 99)
    answer_all(url, asked, out, 2, 2, 99)
    assert sorted((a["id"], a["seed"]) for a in load(out)) == [("a", 1), ("a", 2), ("b", 1), ("b", 2)]
    assert len(Server.asked) == 4


def made(name, seed, right, tokens=10, kind="aime", finished=True):
    written = list(range(tokens))
    return dict(
        id=name, seed=seed, right=right, tokens=tokens, kind=kind, finished=finished, asked=[9], written=written
    )


def test_report_compares_only_what_both_answered():
    ours = [made(f"q{i}", 1, True) for i in range(10)] + [made("alone", 1, False)]
    theirs = [made(f"q{i}", 1, i >= 3, 30, finished=i > 0) for i in range(10)]
    line = report(ours, theirs, 2000)[-1].split()
    assert line[:5] == ["all", "10", "100.0", "→", "70.0"] and line[5] == "-30.0"
    assert "100.0 →  90.0" in report(ours, theirs, 10)[-1] and "10 →     30" in report(ours, theirs, 10)[-1]


def test_report_draws_questions_not_answers():
    """Ten answers to one question say less than ten to ten questions."""
    few = [[made(f"q{i % 2}", i, right and i % 2 == 0) for i in range(20)] for right in (False, True)]
    many = [[made(f"q{i}", i, right and i % 2 == 0) for i in range(20)] for right in (False, True)]
    assert "( +0.0 to +100.0)" in report(*few, 2000)[-1]
    assert "( +0.0 to +100.0)" not in report(*many, 2000)[-1]


def test_lines_take_the_kinds_in_turn():
    answers = [made(f"m{i}", 1, True, kind="mmlu") for i in range(3)] + [made("a", s, True) for s in (1, 2)]
    got = lines(answers, 3, 4)
    assert got == ["1 9 0 1 2 3"] * 3
    assert len(lines(answers, 9, 4)) == 4
