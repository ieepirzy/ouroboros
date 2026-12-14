"""Simulate generated SystemVerilog on test vectors and compare with expected outputs, bit for bit."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ouroboros.backend.circt import require

TESTBENCH = """\
module tb;
  logic [{xw}-1:0] x; wire [{yw}-1:0] y;
  logic [{xw}-1:0] xs [0:{n}-1]; logic [{yw}-1:0] ys [0:{n}-1];
  {top} dut(.x(x), .y(y));
  integer i, errs = 0, first = -1;
  initial begin
    $readmemh("{stem}.in.hex", xs); $readmemh("{stem}.out.hex", ys);
    for (i = 0; i < {n}; i++) begin
      x = xs[i]; #1;
      if (y !== ys[i]) begin errs++; if (first < 0) first = i; end
    end
    $display("RESULT vectors=%0d mismatches=%0d first=%0d", {n}, errs, first);
    $finish;
  end
endmodule
"""


@dataclass(frozen=True)
class SimulationResult:
    vectors: int
    mismatches: int
    first_mismatch: int  # index of the first failing vector, or -1


def pack(rows: np.ndarray, bits: int) -> str:
    """One hex word per row; element j of a row occupies bits [j*bits +: bits], two's complement."""
    mask = (1 << bits) - 1
    lines = []
    for row in rows.tolist():
        word = 0
        for j, value in enumerate(row):
            word |= (value & mask) << (j * bits)
        lines.append(f"{word:x}")
    return "\n".join(lines) + "\n"


def simulate_combinational(
    sv: Path, top: str, inputs: np.ndarray, in_bits: int, expected: np.ndarray, out_bits: int
) -> SimulationResult:
    """Drive `top` (ports x, y) with each row of `inputs` and compare y with the matching row of `expected`."""
    if len(inputs) != len(expected):
        raise ValueError("inputs and expected outputs differ in length")
    work, stem = sv.parent, sv.stem
    (work / f"{stem}.in.hex").write_text(pack(inputs, in_bits))
    (work / f"{stem}.out.hex").write_text(pack(expected, out_bits))
    tb = work / f"{stem}.tb.sv"
    tb.write_text(
        TESTBENCH.format(
            xw=in_bits * inputs.shape[1], yw=out_bits * expected.shape[1], n=len(inputs), top=top, stem=stem
        )
    )
    sim = work / f"{stem}.vvp"
    subprocess.run([require("iverilog"), "-g2012", "-o", sim.name, sv.name, tb.name], cwd=work, check=True)
    out = subprocess.run([require("vvp"), sim.name], cwd=work, capture_output=True, text=True, check=True).stdout
    match = re.search(r"RESULT vectors=(\d+) mismatches=(\d+) first=(-?\d+)", out)
    if match is None:
        raise RuntimeError(f"simulation produced no result line:\n{out[-2000:]}")
    vectors, mismatches, first = (int(g) for g in match.groups())
    if vectors != len(inputs):
        raise RuntimeError("simulation ran a different number of vectors than supplied")
    return SimulationResult(vectors, mismatches, first)
