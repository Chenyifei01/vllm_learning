#!/usr/bin/env bash
# 启动 CANN + TileLang 开发容器。
#
# 用法:
#   bash scripts/run-container.sh
#   ASCEND_VISIBLE_DEVICES=0,1 WORKDIR=/host/code bash scripts/run-container.sh
#
# 有 ascend-docker-runtime 时用 --runtime=ascend；否则手动挂载设备与驱动。
set -euo pipefail

IMAGE="${IMAGE:-cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04}"
WORKDIR="${WORKDIR:-$PWD}"
NAME="${NAME:-tl-dev}"

command -v docker >/dev/null || { echo "未找到 docker" >&2; exit 1; }

ENV_ARGS=()
if [ -n "${ASCEND_VISIBLE_DEVICES:-}" ]; then
    ENV_ARGS+=(-e "ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES}")
fi

# 优先使用昇腾容器运行时。
if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"ascend"'; then
    echo "[info] 使用 --runtime=ascend"
    exec docker run -it --rm --name "$NAME" \
        --runtime=ascend \
        --ipc=host \
        "${ENV_ARGS[@]}" \
        -v "$WORKDIR":/workspace \
        "$IMAGE" "$@"
fi

echo "[warn] 未检测到 ascend-docker-runtime，改用手动挂载设备/驱动" >&2

DEVICE_ARGS=()
for d in /dev/davinci* /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [ -e "$d" ] && DEVICE_ARGS+=(--device="$d")
done

MOUNT_ARGS=()
for p in /usr/local/Ascend/driver /usr/local/dcmi /etc/ascend_install.info; do
    [ -e "$p" ] && MOUNT_ARGS+=(-v "$p:$p:ro")
done
NPU_SMI="$(command -v npu-smi || true)"
[ -n "$NPU_SMI" ] && MOUNT_ARGS+=(-v "$NPU_SMI:$NPU_SMI:ro")

exec docker run -it --rm --name "$NAME" \
    --ipc=host \
    "${DEVICE_ARGS[@]}" \
    "${MOUNT_ARGS[@]}" \
    "${ENV_ARGS[@]}" \
    -v "$WORKDIR":/workspace \
    "$IMAGE" "$@"
