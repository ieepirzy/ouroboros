"""Scale probe: emit time, text size, circt-opt time and memory, for growing designs.

Usage: run.py [LAYERS ...]      Needs on PATH: circt-opt. Each step is limited to LIMIT seconds (default 600).
"""
import os
import resource
import subprocess
import sys
import threading
import time

LIMIT = int(os.environ.get("LIMIT", "600"))
HERE = os.path.dirname(os.path.abspath(__file__))


def run(cmd, stdout=None):
    """Run a command; return (ok, seconds, peak resident MB of that child, start of stderr)."""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=stdout, stderr=subprocess.PIPE, cwd=HERE)
    killer = threading.Timer(LIMIT, p.kill)
    killer.start()
    try:
        err = p.stderr.read().decode()[:200]
        _, status, usage = os.wait4(p.pid, 0)
    finally:
        timed_out = not killer.is_alive()
        killer.cancel()
    if timed_out:
        err = f"stopped after {LIMIT} s"
    return status == 0, time.perf_counter() - t0, usage.ru_maxrss / 1024, err


def main():
    sizes = sys.argv[1:] or ["64-16-10", "784-128-10", "1024-1024", "2048-2048"]
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    print(f"{'layers':16} {'weights':>10} {'ops':>10} {'emit_s':>7} {'emit_MB':>8} {'mlir_MB':>8} {'circt_s':>8} {'circt_MB':>9} {'sv_MB':>6}")
    for layers in sizes:
        tag = layers.replace("-", "_")
        mlir, sv = f"out/{tag}.mlir", f"out/{tag}.sv"
        with open(os.path.join(HERE, f"out/{tag}.emit.log"), "w") as log:
            ok, es, em, err = run([sys.executable, "emit.py", mlir, layers, "0", "--weights", f"out/{tag}.npz"], stdout=log)
        if not ok:
            print(f"{layers:16} emit failed: {err}")
            continue
        info = dict(kv.split("=") for kv in open(os.path.join(HERE, f"out/{tag}.emit.log")).read().split())
        with open(os.path.join(HERE, sv), "w") as out:
            ok, cs, cm, err = run(["circt-opt", mlir, "--export-verilog", "-o", "/dev/null"], stdout=out)
        mb = lambda f: os.path.getsize(os.path.join(HERE, f)) / 1e6
        if not ok:
            print(f"{layers:16} {info['weights']:>10} {info['ops']:>10} {es:7.1f} {em:8.0f} {mb(mlir):8.1f}  circt-opt failed: {err}")
            continue
        print(f"{layers:16} {info['weights']:>10} {info['ops']:>10} {es:7.1f} {em:8.0f} {mb(mlir):8.1f} {cs:8.1f} {cm:9.0f} {mb(sv):6.1f}")


if __name__ == "__main__":
    main()
