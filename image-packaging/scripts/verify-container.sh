#!/usr/bin/env bash
# 容器内冒烟测试：版本、CANN 环境、torch_npu、真实 NPU 计算。
# 用法: bash scripts/verify-container.sh
set -euo pipefail

echo "== 版本 =="
python -V
python - <<'PY'
import torch
import torch_npu
import tilelang

print("torch      :", torch.__version__)
print("torch_npu  :", torch_npu.__version__)
print("tilelang   :", tilelang.__version__)
print("npu 可用   :", torch.npu.is_available())
PY

echo
echo "== CANN 环境 =="
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<未设置>}"
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    echo "set_env.sh   : OK"
else
    echo "set_env.sh   : MISSING" >&2
fi

echo
echo "== NPU 计算冒烟 =="
python - <<'PY'
import torch
import torch_npu

x = torch.randn(1024, 1024, device="npu")
y = (x + 1).cpu()
torch.npu.synchronize()
print("npu add OK:", tuple(y.shape), float(y.mean()))
PY

echo
echo "== TileLang 算子冒烟（SIMT + SIMD vecadd）=="
if [ -f /opt/tilelang-examples/ascend/example_vecadd.py ]; then
    (
        cd /opt/tilelang-examples/ascend
        TILELANG_CACHE_DIR=/tmp/tilelang-verify-cache \
            python example_vecadd.py --no-bench
    )
else
    echo "未找到 /opt/tilelang-examples/ascend/example_vecadd.py，跳过"
fi

echo
echo "== npu-smi =="
if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info
else
    echo "镜像内没有 npu-smi（驱动侧工具未打包）。"
    echo "请在宿主机执行 npu-smi info，或启动容器时挂载宿主机 npu-smi。"
fi
