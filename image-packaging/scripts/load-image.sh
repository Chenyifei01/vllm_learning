#!/usr/bin/env bash
# 校验并加载离线镜像包。
# 用法: bash scripts/load-image.sh <image.tar.gz>
set -euo pipefail

TAR="${1:-}"
if [ -z "$TAR" ]; then
    TAR="$(ls -1 dist/*.tar.gz 2>/dev/null | head -1 || true)"
fi
[ -n "$TAR" ] && [ -f "$TAR" ] || {
    echo "用法: $0 <image.tar.gz>" >&2
    exit 1
}

if [ -f "$TAR.sha256" ]; then
    echo "[info] 校验 $TAR.sha256"
    ( cd "$(dirname "$TAR")" && sha256sum -c "$(basename "$TAR").sha256" )
else
    echo "[warn] 未找到 $TAR.sha256，跳过校验" >&2
fi

echo "[info] docker load -i $TAR"
docker load -i "$TAR"

echo "[info] 已加载的镜像："
docker images --format 'table {{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.Size}}' \
    | grep -E 'REPOSITORY|cann-tilelang' || true
