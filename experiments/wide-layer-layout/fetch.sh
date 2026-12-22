#!/usr/bin/env bash
# Download the ASAP7 cell library and its layout files, about 45 MB unpacked, into platforms/asap7.
# They come from OpenROAD-flow-scripts at a fixed commit, and keep their own licences.
set -euo pipefail

commit=4d6cab2e7afe6b3eeb96b0dc625e405772aa4a92
from=https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/$commit/flow/platforms/asap7
to=$(cd "$(dirname "$0")" && pwd)/platforms/asap7

files=(
  lef/asap7_tech_1x_201209.lef
  lef/asap7sc7p5t_28_R_1x_220121a.lef
  lib/NLDM/asap7sc7p5t_AO_RVT_TT_nldm_211120.lib.gz
  lib/NLDM/asap7sc7p5t_INVBUF_RVT_TT_nldm_220122.lib.gz
  lib/NLDM/asap7sc7p5t_OA_RVT_TT_nldm_211120.lib.gz
  lib/NLDM/asap7sc7p5t_SEQ_RVT_TT_nldm_220123.lib
  lib/NLDM/asap7sc7p5t_SIMPLE_RVT_TT_nldm_211120.lib.gz
  openRoad/make_tracks.tcl
  openRoad/pdn/global_connect.tcl
  openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl
  openRoad/tapcell.tcl
  fastroute.tcl
  setRC.tcl
  rcx_patterns.rules
)
for file in "${files[@]}"; do
  mkdir -p "$to/$(dirname "$file")"
  curl -fsSL --retry 3 -o "$to/$file" "$from/$file"
done
mkdir -p "$to/verilog"
for kind in AO INVBUF OA SIMPLE; do
  curl -fsSL --retry 3 -o "$to/verilog/$kind.v" "$from/verilog/stdcell/asap7sc7p5t_${kind}_RVT_TT_201020.v"
done
gunzip -f "$to"/lib/NLDM/*.gz
