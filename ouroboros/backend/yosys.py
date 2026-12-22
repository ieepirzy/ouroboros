"""Pre-layout cost of generated SystemVerilog, from Yosys.

Each module is synthesized on its own (the hierarchy is kept) and mapped to two-input NAND and NOR
gates plus inverters, and to plain registers. Three figures come back per module: the gates; the
registers, one per bit; and the longest path through the module counted in gates, which starts and ends
at a register if there is one on the way. The transistor count is that of static CMOS: 4 per NAND or
NOR, 2 per inverter, 24 per register. The longest path through the whole design is measured on the same
gates with the hierarchy dissolved: it is shorter than the sum over modules in series, whose worst paths
need not connect. Nothing here includes wiring; these are estimates until the design has been placed and
routed.
"""

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from ouroboros.backend.circt import require

TRANSISTORS = {"$_NAND_": 4, "$_NOR_": 4, "$_NOT_": 2}
# Two latches of transmission gates, with their clock inverters.
REGISTER, REGISTER_TRANSISTORS = "$_DFF_P_", 24

# ABC's default script for gate mapping includes `&fraig -x`. With it, 11 of the 16 first-layer
# neurons of the 8-bit digit classifier did not finish in 60 s, while the rest took 4 to 12 s.
# This is that script without it. On a neuron where both finish, the transistor count differs by 0.3%.
# `synth -noabc` keeps Yosys from running the default script itself.
ABC_SCRIPT = "+strash;scorr;dc2;dretime;strash;&get,-n;&dch,-f;&nf;&put"

SCRIPT = (
    "read_verilog -sv {sv}; hierarchy -check -top {top}; synth -noabc -top {top}; "
    # No registers with a reset or an enable: those would hide gates from the count.
    f"dfflegalize -cell {REGISTER} x; "
    f"abc -g cmos2 -script {ABC_SCRIPT}; opt_clean; "
    "tee -o {stem}.ltp.txt ltp -noff; tee -o {stem}.stat.json stat -json; "
    "flatten; tee -o {stem}.path.txt ltp -noff {top}"
)


@dataclass(frozen=True)
class ModuleCost:
    """One module's own logic, not counting the modules it instantiates."""

    gates: int
    transistors: int  # of the gates and the registers
    depth: int  # gates on the longest path between inputs, registers and outputs
    registers: int = 0  # bits


def _longest_paths(report: Path) -> dict[str, int]:
    found = re.findall(r"Longest topological path in (\S+) \(length=(\d+)\)", report.read_text())
    return {name.lstrip("\\"): int(length) for name, length in found}


def synthesize(sv: Path, top: str, timeout: float | None = None) -> tuple[dict[str, ModuleCost], int]:
    """Synthesize `top` and everything below it.

    Returns the cost of each module by name, and the longest path through the whole design in gates.
    """
    work, stem = sv.parent, sv.stem
    cmd = [require("yosys"), "-q", "-p", SCRIPT.format(sv=sv.name, top=top, stem=stem)]
    result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, check=False, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"yosys failed on {sv}:\n{(result.stdout + result.stderr)[-2000:]}")
    depths = _longest_paths(work / f"{stem}.ltp.txt")
    costs = {}
    for raw_name, stats in json.loads((work / f"{stem}.stat.json").read_text())["modules"].items():
        name = raw_name.lstrip("\\")
        cells = {kind: n for kind, n in stats["num_cells_by_type"].items() if kind.startswith("$")}
        registers = cells.pop(REGISTER, 0)
        unknown = set(cells) - set(TRANSISTORS)
        if unknown:
            raise RuntimeError(f"module {name} has cells outside the NAND/NOR/NOT mapping: {sorted(unknown)}")
        costs[name] = ModuleCost(
            gates=sum(cells.values()),
            transistors=sum(TRANSISTORS[kind] * n for kind, n in cells.items()) + REGISTER_TRANSISTORS * registers,
            depth=depths.get(name, 0),
            registers=registers,
        )
    return costs, _longest_paths(work / f"{stem}.path.txt").get(top, 0)
