#!/usr/bin/env bash
# ROM-as-black-box probe. Exits non-zero if any step fails.
# Needs on PATH: python3 (xdsl, numpy), circt-opt, iverilog, vvp, yosys.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf out && mkdir out

echo "1. xDSL builds a design that instantiates an extern ROM module"
python3 build.py > out/dot64.mlir

echo "2. circt-opt parses it, lowers the registers and exports SystemVerilog"
circt-opt out/dot64.mlir --lower-seq-to-sv --export-verilog -o out/lowered.mlir > out/dot64.sv
grep -q "rom64x8 weights" out/dot64.sv
! grep -q "^module rom64x8" out/dot64.sv   # the ROM has no body in the output

echo "3. With a simulation model of the ROM, 100 dot products match numpy"
python3 vectors.py 100 1 out
iverilog -g2012 -o out/sim out/dot64.sv rom64x8.sv tb.sv
vvp out/sim | tee out/sim.log | grep checked
grep -q "checked 100 dot products, 0 mismatches" out/sim.log

echo "4. Negative control: different ROM contents must fail"
python3 vectors.py 100 2 out/ 2>/dev/null; cp out/weights.hex out/other.hex; python3 vectors.py 100 1 out; cp out/other.hex out/weights.hex
vvp out/sim | grep checked | tee out/neg.log
! grep -q " 0 mismatches" out/neg.log

echo "5. Yosys synthesizes the logic around the ROM, keeping it as a black box"
yosys -q -l out/yosys.log -p "read_verilog -sv out/dot64.sv; read_verilog rom64x8_blackbox.v; hierarchy -top dot64; synth; stat"
grep -E "rom64x8|cells$" out/yosys.log | tail -3

echo "PASS"
