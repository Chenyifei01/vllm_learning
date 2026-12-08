#!/usr/bin/env bash
# 采集 sinh_simd.py / sinh_simt.py 的 CCE 源码与 msopprof 性能数据。
# msprof op 就是 msopprof 子命令；kernel 名固定为 main_kernel。
set -euo pipefail
cd "$(dirname "$0")"

rm -rf msprof_simd msprof_simt

msprof op --output=msprof_simd --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simd.py

msprof op --output=msprof_simt --kernel-name=main_kernel \
  --aic-metrics=Default,PipeTimeline python sinh_simt.py

echo
echo "结果目录："
ls -d msprof_simd/OPPROF_* msprof_simt/OPPROF_*
