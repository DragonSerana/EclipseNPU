#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <top_module> <sv_file1> [sv_file2 ...]" >&2
  exit 2
fi

TOP="$1"
shift

YOSYS_CMD="read_verilog -sv $*; hierarchy -check -top ${TOP}; proc; opt; stat"
echo "[yosys_check] top=${TOP} files=$*"
yosys -q -p "${YOSYS_CMD}"
echo "[yosys_check] PASS (${TOP})"
