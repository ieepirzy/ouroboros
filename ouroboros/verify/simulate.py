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


SERIAL_TESTBENCH = """\
module tb;
  logic clk = 0, start; logic [{fan_in}-1:0] x; wire [{yw}-1:0] y; wire valid;
  logic [{xw}-1:0] xs [0:{n}-1]; logic [{yw}-1:0] ys [0:{n}-1];
  {top} dut(.clk(clk), .start(start), .x(x), .y(y), .valid(valid));
  integer i, j, t, done = 0, errs = 0, first = -1;
  logic ready = 0; logic [{latency}:0] starts = 0; wire due = {latency} == 0 ? start : starts[{latency} - 1];
  always #5 clk = ~clk;
  always @(posedge clk) begin
    starts <= {{starts, start}};
    if (ready && (valid !== due || (valid && y !== ys[done]))) begin errs++; if (first < 0) first = done; end
    if (ready && valid === 1) done++;
  end
  // Outside an input's own clocks, x is unknown: nothing may depend on it.
  task idle(input integer clocks); begin start <= 0; x <= 'x; repeat (clocks) @(posedge clk); end endtask
  initial begin
    $readmemh("{stem}.in.hex", xs); $readmemh("{stem}.out.hex", ys);
    idle({latency} + 1); ready = 1;
    for (i = 0; i < {n}; i++) begin
      for (t = 0; t < {in_bits}; t++) begin
        start <= t == 0;
        for (j = 0; j < {fan_in}; j++) x[j] <= xs[i][j * {in_bits} + t];
        @(posedge clk);
      end
      idle({interval} - {in_bits} + (i % 4 == 3 ? i % 3 : 0));  // mostly as close as allowed, sometimes later
    end
    idle({latency} + 2);
    $display("RESULT vectors=%0d mismatches=%0d first=%0d", done, errs, first);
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


def _run(sv: Path, testbench: str, inputs: np.ndarray, in_bits: int, expected: np.ndarray, out_bits: int, **more):
    """Fill in `testbench`, write its vectors next to `sv`, and run it in Icarus."""
    if len(inputs) != len(expected):
        raise ValueError("inputs and expected outputs differ in length")
    work, stem = sv.parent, sv.stem
    (work / f"{stem}.in.hex").write_text(pack(inputs, in_bits))
    (work / f"{stem}.out.hex").write_text(pack(expected, out_bits))
    tb = work / f"{stem}.tb.sv"
    xw, yw = in_bits * inputs.shape[1], out_bits * expected.shape[1]
    tb.write_text(testbench.format(xw=xw, yw=yw, n=len(inputs), stem=stem, in_bits=in_bits, **more))
    sim = work / f"{stem}.vvp"
    subprocess.run([require("iverilog"), "-g2012", "-o", sim.name, sv.name, tb.name], cwd=work, check=True)
    out = subprocess.run([require("vvp"), sim.name], cwd=work, capture_output=True, text=True, check=True).stdout
    match = re.search(r"RESULT vectors=(\d+) mismatches=(\d+) first=(-?\d+)", out)
    if match is None:
        raise RuntimeError(f"simulation produced no result line:\n{out[-2000:]}")
    vectors, mismatches, first = (int(g) for g in match.groups())
    if vectors != len(inputs):
        raise RuntimeError(f"{len(inputs)} vectors went in and {vectors} results came out")
    return SimulationResult(vectors, mismatches, first)


def simulate_combinational(
    sv: Path, top: str, inputs: np.ndarray, in_bits: int, expected: np.ndarray, out_bits: int
) -> SimulationResult:
    """Drive `top` (ports x, y) with each row of `inputs` and compare y with the matching row of `expected`."""
    return _run(sv, TESTBENCH, inputs, in_bits, expected, out_bits, top=top)


def simulate_serial(
    sv: Path,
    top: str,
    inputs: np.ndarray,
    in_bits: int,
    expected: np.ndarray,
    out_bits: int,
    interval: int,
    latency: int,
) -> SimulationResult:
    """Stream each row of `inputs` into `top`, a bit-serial design, and compare y with `expected` when it is valid.

    A result that comes in another clock than `latency` after its start counts as a mismatch.
    """
    more = {"top": top, "fan_in": inputs.shape[1], "interval": interval, "latency": latency}
    return _run(sv, SERIAL_TESTBENCH, inputs, in_bits, expected, out_bits, **more)
