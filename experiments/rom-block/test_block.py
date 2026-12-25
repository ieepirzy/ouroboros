"""Mistakes made on purpose in small blocks, most with matrices that share adders. The comparison must notice all."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from block import pack, signed_sum, widths

from ouroboros.backend import export_systemverilog

HERE = Path(__file__).resolve().parent
WAKE_UP = re.compile(r"    for \(i = 0; i < 4;.*?    end\n", re.S)
# File, what to replace, and with what.
MISTAKES = {
    "the matrix before is not cleared": ("block.sv", "chosen | recent", "chosen"),
    "nothing is cleared after power-up": ("tb.v", WAKE_UP, ""),
    "sums are added one clock early": ("block.sv", "first <= first_early", "first <= top_row & fresh"),
    "one array is not connected": ("block.sv", ".p0(p0_a[2])", ".p0()"),
    "a matrix has the weights of another": ("tb.dut.rom2.hex", None, "tb.dut.rom3.hex"),
    "a matrix gets its activations in the wrong order": (
        "block.sv",
        re.compile(r"x\[([01])\] & chosen\[1\]"),
        r"x[1-\1] & chosen[1]",
    ),
    "two matrices get each other's clock": ("block.sv", re.compile(r"\.ck\(ck\[([12])\]\)"), r".ck(ck[3-\1])"),
}
SHARED = ("the matrix before is not cleared", "nothing is cleared after power-up", "one array is not connected")
# With several activation bits per read, the activations come in behind the arrays.
SEVERAL_BITS = {name: MISTAKES[name] for name in (*SHARED, "a matrix has the weights of another")} | {
    "weight -1 counts like 1": ("block.sv", "& ~own", "& own"),
    "weight -1 is off by one": ("block.sv", ".a({n, u})", ".a({2'd0, u})"),
    "activations meet the weights of the row before": (
        "block.sv",
        re.compile(r"(\.x\()(x\[\d+:0\])(\), \.held\(merging\).*?\.x\()merging", re.S),
        r"\1\2\3\2",
    ),
    "sums are added one clock early": ("block.sv", "first = firsts[2]", "first = firsts[1]"),
    "arrays get each other's activations": ("block.sv", "own = x[c *", "own = x[(1 - c) *"),
}
SEVERAL_PASSES = {
    "a pass is not shifted enough": (
        "block.sv",
        re.compile(r"{4{total\[(\d+)\]}}, total\[\d+:4\]"),
        r"{3{total[\1]}}, total[\1:3]",
    ),
    "what the shift drops is lost": ("block.sv", "low <= {total[4 - 1:0], low} >> 4", "low <= 0"),
}
# One matrix has no registers behind its arrays.
ALONE = {name: SEVERAL_BITS[name] for name in ("weight -1 counts like 1", "weight -1 is off by one")} | {
    "sums are added one clock early": ("block.sv", "first = firsts[1]", "first = firsts[0]"),
    "activations meet the weights of the row before": (
        "block.sv",
        re.compile(r"hold #\(16\) holds .*?;"),
        "assign held = {4{x[15:0]}};",
    ),
    "arrays get each other's activations": SEVERAL_BITS["arrays get each other's activations"],
}
# With a switch, the number of clocks that a product gets is compared too.
SWITCHED = {
    "the clock stops one clock early": ("block.sv", "reg [2:0] finishing", "reg [1:0] finishing"),
    "the clock stops one clock late": ("block.sv", "reg [2:0] finishing", "reg [3:0] finishing"),
    "the clock never stops": ("block.sv", ".ENA(start | running | |finishing)", ".ENA(1'b1)"),
    "a start does not switch the clock on": ("block.sv", ".ENA(start | ", ".ENA("),
    "a start does not keep the clock on": ("block.sv", "running <= start | ", "running <= "),
    "matrices are cleared without a clock": ("tb.v", "start <= #55 1;", ""),
    "the matrix before is not cleared": MISTAKES["the matrix before is not cleared"],
}
SWITCHED_PASSES = {
    "the clock stops after the first pass": ("block.sv", "pass == 1", "pass == 0"),
    "the passes are not counted from the start": ("block.sv", "pass <= start ? 0 : ", "pass <= "),
}
BLOCKS = {  # bits per read, matrices, further options
    "1": ("1", "4"),
    "4": ("4", "4"),
    "8": ("8", "4"),
    "8, one matrix": ("8", "1"),
    "4, switch": ("4", "4", "--switch"),
    "8, switch": ("8", "4", "--switch"),
}
CASES = [
    *(("1", name, mistake) for name, mistake in MISTAKES.items()),
    *(("8", name, mistake) for name, mistake in SEVERAL_BITS.items()),
    *(("4", name, mistake) for name, mistake in (SEVERAL_BITS | SEVERAL_PASSES).items()),
    *(("8, one matrix", name, mistake) for name, mistake in ALONE.items()),
    *(("4, switch", name, mistake) for name, mistake in (SWITCHED | SWITCHED_PASSES).items()),
    *(("8, switch", name, mistake) for name, mistake in SWITCHED.items()),
]


def simulate(folder: Path) -> list[str]:
    build = ["iverilog", "-g2012", "-DROM_DELAY=1", "-s", "tb", "-o", "tb.vvp"]
    subprocess.run([*build, "tb.v", "models.v", "block.sv", "rom16x64.v"], cwd=folder, check=True)
    log = subprocess.run(["vvp", "-n", "tb.vvp"], cwd=folder, check=True, capture_output=True, text=True).stdout
    return [line for line in log.splitlines() if line.startswith(("y ", "clocks "))]


@pytest.fixture(scope="module")
def blocks(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Blocks with 32 inputs, for 1, 4 and 8 activation bits per read.

    block.py stops with an error unless they match the golden model.
    """
    made = {}
    for name, (take, share, *further) in BLOCKS.items():
        out = tmp_path_factory.mktemp("block")
        options = [
            "--rows",
            "16",
            "--inputs",
            "32",
            "--share",
            share,
            "--take",
            take,
            "--stop",
            "simulate",
            "--out",
            out,
            *further,
        ]
        subprocess.run([sys.executable, HERE / "block.py", *options], check=True)
        made[name] = next(out.iterdir())
    return made


@pytest.mark.parametrize(("kind", "mistake"), [case[::2] for case in CASES], ids=[f"{c[0]}: {c[1]}" for c in CASES])
def test_mistake_is_noticed(kind: str, mistake: tuple, blocks: dict[str, Path], tmp_path: Path) -> None:
    (name, old, new), block = mistake, blocks[kind]
    folder = tmp_path / "broken"
    shutil.copytree(block, folder)
    # The arrays look for their weights where block.py put them.
    model = folder / "rom16x64.v"
    model.write_text(model.read_text().replace(str(block), str(folder)))
    right = simulate(folder)
    # Every product once. With a switch also after a pause, and each time with the clocks so far.
    assert len(right) == (5 if BLOCKS[kind][1] == "4" else 2) * (4 if "--switch" in BLOCKS[kind] else 1)
    text = (folder / name).read_text()
    if old is None:
        broken = (folder / new).read_text()
    else:
        broken = old.sub(new, text) if isinstance(old, re.Pattern) else text.replace(old, new)
    assert broken != text, "the mistake was not made"
    (folder / name).write_text(broken)
    assert simulate(folder) != right


@pytest.mark.parametrize("take", [2, 4, 8])
def test_sum_of_a_read(take: int, tmp_path: Path) -> None:
    """The tree alone, for the reads with the largest and smallest sums and for random ones. It leaves two numbers."""
    columns, rng = 5, np.random.default_rng(take)
    most = (1 << take) - 1
    weights = np.concatenate([rng.integers(-1, 2, (200, columns)), np.repeat([[1], [-1], [-1]], columns, axis=1)])
    x = np.concatenate([rng.integers(0, most + 1, (200, columns)), np.repeat([[most], [most], [0]], columns, axis=1)])
    words = np.where(weights > 0, x, np.where(weights < 0, most - x, 0))
    ports = [pack(w, take) | pack(n, 1) << columns * take for w, n in zip(words, weights < 0, strict=True)]
    export_systemverilog(signed_sum(columns, take), tmp_path, "tree")
    bits, half = columns * (take + 1), widths(1, columns, take)[1]
    show = f'$display("%0d %0d", q[{2 * half - 1}:{half}], q[{half - 1}:0]);'
    checks = "\n".join(f"    a = {bits}'d{port}; #1 {show}" for port in ports)
    (tmp_path / "tb.v").write_text(
        f"module tb;\n  reg [{bits - 1}:0] a;\n  wire [{2 * half - 1}:0] q;\n  tree dut (.a(a), .q(q));\n"
        f"  initial begin\n{checks}\n  end\nendmodule\n"
    )
    subprocess.run(["iverilog", "-g2012", "-o", "tb.vvp", "tb.v", "tree.sv"], cwd=tmp_path, check=True)
    log = subprocess.run(["vvp", "-n", "tb.vvp"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    left = [sum(int(number) for number in line.split()) for line in log.splitlines()]
    assert left == ((weights * x).sum(axis=1) + (columns << take)).tolist()
