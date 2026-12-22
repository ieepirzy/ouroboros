#!/usr/bin/env bash
# Download what read.py simulates: the ASAP7 transistor models and the library cells with their extracted parasitics,
# about 11 MB, into spice/. Both come from fixed commits, and keep their own licences.
set -euo pipefail

from=https://raw.githubusercontent.com/The-OpenROAD-Project
to=$(cd "$(dirname "$0")" && pwd)/spice

mkdir -p "$to"
curl -fsSL --retry 3 -o "$to/7nm_TT_160803.pm" \
  "$from/asap7_pdk_r1p7/58d72c9d291e186a77468586ab0c43d8a21eda6a/models/hspice/7nm_TT_160803.pm"
curl -fsSL --retry 3 -o "$to/asap7sc7p5t_28_R.sp" \
  "$from/asap7sc7p5t_28/97f13d43256d3c43e76688d90e6d4f708669351c/CDL/xAct3D_extracted/asap7sc7p5t_28_R.sp"
