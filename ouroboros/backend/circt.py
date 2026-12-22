"""Hand hardware IR to CIRCT as MLIR text and get SystemVerilog back (ADR 0001)."""

import io
import shutil
import subprocess
from pathlib import Path

from xdsl.dialects.builtin import ModuleOp
from xdsl.printer import Printer


class ToolMissing(RuntimeError):
    """A required external tool is not on PATH."""


def require(tool: str) -> str:
    path = shutil.which(tool)
    if path is None:
        raise ToolMissing(f"{tool} not found on PATH; see flake.nix for the pinned toolchain")
    return path


def print_mlir(module: ModuleOp) -> str:
    """The module in xDSL's pretty format, which is the interchange format with CIRCT."""
    out = io.StringIO()
    Printer(stream=out).print_op(module)
    return out.getvalue() + "\n"


def export_systemverilog(module: ModuleOp, out_dir: Path, stem: str) -> Path:
    """Write `stem.mlir` and `stem.sv` into out_dir. Returns the SystemVerilog path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mlir, sv = out_dir / f"{stem}.mlir", out_dir / f"{stem}.sv"
    mlir.write_text(print_mlir(module))
    # Without this, every line ends in a comment naming the MLIR lines it came from. In a large module one such
    # comment can outgrow the 16 kB line buffer of Icarus Verilog.
    style = "--test-apply-lowering-options=options=locationInfoStyle=none"
    cmd = [require("circt-opt"), str(mlir), "--lower-seq-to-sv", style, "--export-verilog", "-o", "/dev/null"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"circt-opt failed on {mlir}:\n{result.stderr[:2000]}")
    sv.write_text(result.stdout)
    return sv
