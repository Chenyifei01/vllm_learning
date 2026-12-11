#!/usr/bin/env bash
# 为离线镜像包生成 image-manifest.txt（大小、sha256、版本清单）。
# 用法: bash scripts/write-manifest.sh <image.tar.gz> [输出文件]
set -euo pipefail

TAR="${1:?用法: $0 <image.tar.gz> [输出文件]}"
OUT="${2:-$(dirname "$TAR")/image-manifest.txt}"

[ -f "$TAR" ] || { echo "找不到 $TAR" >&2; exit 1; }

SHA=$(sha256sum "$TAR" | awk '{print $1}')
SIZE=$(du -h "$TAR" | awk '{print $1}')
TAG="cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04"

cat > "$OUT" <<EOF
CANN + TileLang 镜像清单
========================
生成时间   : $(date -u '+%Y-%m-%d %H:%M:%S UTC')
镜像标签   : $TAG
镜像文件   : $(basename "$TAR")
文件大小   : $SIZE
SHA256     : $SHA

版本
----
基础系统   : Ubuntu 24.04.1 LTS (x86_64)
CANN       : 9.3.0 weekly.20260930.01（toolkit + 950 ops）
CANN 路径  : /usr/local/Ascend/cann-9.3.0
Python     : 3.12.3（/opt/venv）
torch      : 2.10.0+cpu
torch_npu  : 2.10.0
TileLang   : 0.1.16+git640fdcae
TileLang 示例: /opt/tilelang-examples/ascend/example_vecadd.py（SIMT/SIMD）
驱动验证   : 7.0.t9.0.B827（宿主机，镜像内不含驱动）

关键 Python 包
--------------
apache-tvm-ffi 0.1.12, z3-solver 4.15.4.0, numpy 2.5.3,
torch-c-dlpack-ext 0.1.5, cmake 4.4.4, ninja 1.13.2

镜像不含
--------
NPU 驱动、npu-smi、/home、/root、/tmp、pip/npm 缓存、git/ssh 凭据、
个人 AI 工具（Claude Code / opencode）。

校验与加载
----------
  sha256sum -c $(basename "$TAR").sha256
  docker load -i $(basename "$TAR")

TileLang 算子验证
----------------
  cd /opt/tilelang-examples/ascend
  python example_vecadd.py --no-bench
  # 期望：vecadd (simt)/(simd): correctness passed

合规提醒
--------
含华为内部 CANN weekly 包，仅限公司内部流转，请勿上传公网。
EOF

echo "已生成 $OUT"
