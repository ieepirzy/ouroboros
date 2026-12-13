#!/usr/bin/env bash
# xDSL -> circt-opt -> SystemVerilog round trip. Exits non-zero if any step fails.
# Needs on PATH: python3 (with xdsl), circt-opt, iverilog, vvp, yosys.
set -euo pipefail
cd "$(dirname "$0")"
out=out
rm -rf "$out" && mkdir "$out"

echo "1. xDSL builds and prints the design"
python3 build.py > "$out/xdsl.mlir"

echo "2. circt-opt parses xDSL's text"
circt-opt "$out/xdsl.mlir" -o "$out/circt.mlir"

echo "3. xDSL parses CIRCT's text; CIRCT's view of it is unchanged (fixed point)"
python3 reparse.py "$out/circt.mlir" "$out/xdsl2.mlir"
circt-opt "$out/xdsl2.mlir" -o "$out/circt2.mlir"
cmp "$out/circt.mlir" "$out/circt2.mlir"

echo "4. CIRCT lowers registers and exports SystemVerilog"
circt-opt "$out/xdsl.mlir" --lower-seq-to-sv --export-verilog -o "$out/lowered.mlir" > "$out/neuron.sv"

echo "5. Simulation matches (5*x + b) mod 256 for all 65536 inputs"
iverilog -g2012 -o "$out/sim" "$out/neuron.sv" tb.sv
vvp "$out/sim" | tee "$out/sim.log"
grep -q "checked 65536 vectors, 0 mismatches" "$out/sim.log"

echo "6. Yosys reads the SystemVerilog and synthesizes it"
yosys -q -l "$out/yosys.log" -p "read_verilog -sv $out/neuron.sv; hierarchy -top neuron; synth -flatten; stat"
grep -E '^\s+[0-9]+ cells$' "$out/yosys.log" | tail -1

echo "7. Known gap: xDSL's generic format is NOT accepted by CIRCT"
python3 build.py --generic > "$out/xdsl.generic.mlir"
if circt-opt "$out/xdsl.generic.mlir" -o /dev/null 2> "$out/generic.err"; then
  echo "   generic format now parses: the gap is closed, update the ADR"
else
  echo "   still rejected: $(head -1 "$out/generic.err" | cut -d' ' -f2-)"
fi

echo "PASS"
