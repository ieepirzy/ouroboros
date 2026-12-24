"""Mistakes made on purpose in a small block whose matrices share adders. The comparison must notice every one."""

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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


def simulate(folder: Path) -> list[str]:
    build = ["iverilog", "-g2012", "-DROM_DELAY=1", "-s", "tb", "-o", "tb.vvp"]
    subprocess.run([*build, "tb.v", "models.v", "block.sv", "rom16x64.v"], cwd=folder, check=True)
    log = subprocess.run(["vvp", "-n", "tb.vvp"], cwd=folder, check=True, capture_output=True, text=True).stdout
    return [line for line in log.splitlines() if line.startswith("y ")]


@pytest.fixture(scope="module")
def block(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Four matrices of 32 inputs. block.py stops with an error unless they match the golden model."""
    out = tmp_path_factory.mktemp("block")
    options = "--rows 16 --inputs 32 --share 4 --stop simulate --out".split()
    subprocess.run([sys.executable, HERE / "block.py", *options, out], check=True)
    return next(out.iterdir())


@pytest.mark.parametrize("mistake", MISTAKES)
def test_mistake_is_noticed(mistake: str, block: Path, tmp_path: Path) -> None:
    name, old, new = MISTAKES[mistake]
    folder = tmp_path / "broken"
    shutil.copytree(block, folder)
    # The arrays look for their weights where block.py put them.
    model = folder / "rom16x64.v"
    model.write_text(model.read_text().replace(str(block), str(folder)))
    right = simulate(folder)
    assert len(right) == 5
    text = (folder / name).read_text()
    if old is None:
        broken = (folder / new).read_text()
    else:
        broken = old.sub(new, text) if isinstance(old, re.Pattern) else text.replace(old, new)
    assert broken != text
    (folder / name).write_text(broken)
    assert simulate(folder) != right
