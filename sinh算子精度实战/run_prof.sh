#!/usr/bin/env bash
# 采集 sinh_simd.py / sinh_simt.py 的 CCE 源码与 msopprof 性能数据。
# msprof op 就是 msopprof 子命令；kernel 名固定为 main_kernel。
# 采集时确保设备上没有其它 NPU 任务，否则 PMU 数据可能串列（vec/mte 被清零）。
# 采完先对账：PipeUtilization.csv 的 pipe 时间要能和 trace.json 的时间线对上。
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
