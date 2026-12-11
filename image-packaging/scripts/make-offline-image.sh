#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 在「没有 docker 命令的容器内部」，把当前根文件系统快照成 docker load 可用的
# 镜像包（legacy docker-archive 格式，外层 gzip）。
#
# 用法：
#   sudo IMAGE_TAG=cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 \
#        OUT_DIR=/path/to/dist \
#        bash scripts/make-offline-image.sh
#
# 产物：
#   $OUT_DIR/<NAME>.tar.gz           # docker load -i 可直接加载
#   $OUT_DIR/<NAME>.tar.gz.sha256    # 校验和
#
# 原理：
#   1) tar 打包 /（排除 /home /root /tmp /proc /sys /dev /run、宿主驱动等）
#   2) 层 tar 的 sha256 即 rootfs.diff_ids
#   3) 生成 config JSON + manifest.json，组成 docker-archive
#   4) 外层 gzip 压缩（docker load 会自动识别）
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="${IMAGE_TAG:-cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04}"
NAME="${NAME:-cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../dist}"
BUILD_DIR="$OUT_DIR/build"
LAYER_TAR="$BUILD_DIR/layer.tar"
OUT_TAR="$OUT_DIR/$NAME.tar.gz"
CONFIG_JSON="$BUILD_DIR/config.json"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }

[ "$(id -u)" -eq 0 ] || { echo "请用 root 运行（需要读取整个根文件系统）" >&2; exit 1; }
command -v tar >/dev/null || { echo "缺少 tar" >&2; exit 1; }
command -v gzip >/dev/null || { echo "缺少 gzip" >&2; exit 1; }

mkdir -p "$BUILD_DIR"
rm -f "$LAYER_TAR" "$OUT_TAR" "$OUT_TAR.sha256" "$BUILD_DIR/manifest.json" "$CONFIG_JSON" \
      "$BUILD_DIR"/*.json.tmp 2>/dev/null || true

# ---------------------------------------------------------------------------
# 1. 打包根文件系统
#    - 保留空目录：/home /root /tmp /run /var/log ...（只排除目录内容）
#    - 宿主驱动 /usr/local/Ascend/driver 不打包，运行时由 ascend 容器运行时挂载
#    - 个人/凭据相关目录与文件一律排除
# ---------------------------------------------------------------------------
log "开始打包根文件系统 -> $LAYER_TAR"
EXCLUDES=(
    './proc' './sys' './dev' './run/*'
    './tmp/*'
    './home/*'
    './root/*'
    './usr/local/Ascend/driver/*'
    './etc/hosts' './etc/hostname' './etc/resolv.conf' './etc/mtab'
    './etc/ssh/ssh_host_*' './etc/machine-id'
    './var/log/*' './var/cache/*' './var/tmp/*'
    './var/lib/apt/lists/*'
    './var/lib/dpkg/lock*' './var/lib/dpkg/lock-frontend'
    './usr/local/lib/node_modules/@anthropic-ai'
    './usr/local/lib/node_modules/opencode-ai'
    './usr/local/bin/claude' './usr/local/bin/claude.exe' './usr/local/bin/opencode'
    './opt/venv/lib/python3.12/site-packages/tilelang-0.1.16+git640fdcae.dist-info/direct_url.json'
    './.dockerenv'
)

TAR_ARGS=()
for p in "${EXCLUDES[@]}"; do TAR_ARGS+=(--exclude="$p"); done

set +e
tar -C / \
    --one-file-system \
    --numeric-owner \
    --xattrs --xattrs-include='*' --acls \
    --warning=no-file-changed \
    "${TAR_ARGS[@]}" \
    -cf "$LAYER_TAR" .
rc=$?
set -e
if [ "$rc" -ne 0 ] && [ "$rc" -ne 1 ]; then
    echo "tar 打包失败，退出码 $rc" >&2
    exit "$rc"
fi
log "根文件系统打包完成（tar 退出码 $rc，1 表示有文件在读取过程中变化，可忽略）"

LAYER_SIZE=$(du -sh "$LAYER_TAR" | awk '{print $1}')
DIFF_ID=$(sha256sum "$LAYER_TAR" | awk '{print $1}')
log "层大小: $LAYER_SIZE, diff_id: sha256:$DIFF_ID"

# ---------------------------------------------------------------------------
# 2. 生成镜像 config（环境变量与交互式登录保持一致）
# ---------------------------------------------------------------------------
log "生成镜像 config"
/usr/bin/python3 - "$CONFIG_JSON" "$DIFF_ID" "$IMAGE_TAG" <<'PY'
import datetime
import json
import sys

path, diff_id, tag = sys.argv[1], sys.argv[2], sys.argv[3]
created = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

cann = "/usr/local/Ascend/cann-9.3.0"
env = [
    f"PATH={cann}/bin:{cann}/tools/ccec_compiler/bin:{cann}/tools/profiler/bin:"
    f"{cann}/tools/ascend_system_advisor/asys:{cann}/tools/show_kernel_debug_data:"
    f"{cann}/tools/msobjdump:/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "VIRTUAL_ENV=/opt/venv",
    f"ASCEND_HOME_PATH={cann}",
    f"ASCEND_TOOLKIT_HOME={cann}",
    f"ASCEND_OPP_PATH={cann}/opp",
    f"ASCEND_AICPU_PATH={cann}",
    f"TOOLCHAIN_HOME={cann}/toolkit",
    f"PYTHONPATH={cann}/python/site-packages:{cann}/opp/built-in/op_impl/ai_core/tbe",
    "LD_LIBRARY_PATH="
    f"{cann}/lib64:{cann}/lib64/plugin/opskernel:{cann}/lib64/plugin/nnengine:"
    f"{cann}/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64:"
    "/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:"
    f"/usr/local/Ascend/driver/lib64/driver:{cann}/devlib",
    f"CMAKE_PREFIX_PATH={cann}/toolkit/tools/tikicpulib/lib/cmake:{cann}/lib64/cmake",
    "LANG=C.UTF-8",
    "LC_ALL=C.UTF-8",
    "HOME=/root",
]

cfg = {
    "architecture": "amd64",
    "os": "linux",
    "created": created,
    "docker_version": "27.0.0",
    "config": {
        "User": "root",
        "Env": env,
        "Cmd": ["/bin/bash", "--login"],
        "WorkingDir": "/workspace",
        "Labels": {
            "org.opencontainers.image.title": "CANN + TileLang 开发运行环境",
            "org.opencontainers.image.description":
                "Ubuntu 24.04 + CANN 9.3.0 (Ascend 950) + Python 3.12 venv "
                "+ torch 2.10.0+cpu + torch_npu 2.10.0 + TileLang 0.1.16+git640fdcae",
            "org.opencontainers.image.created": created,
            "com.huawei.cann.version": "9.3.0",
            "com.huawei.cann.package": "weekly.20260930.01",
            "org.tilelang.version": "0.1.16+git640fdcae",
            "org.pytorch.version": "2.10.0+cpu",
            "org.torch_npu.version": "2.10.0",
        },
    },
    "rootfs": {"type": "layers", "diff_ids": ["sha256:" + diff_id]},
    "history": [{
        "created": created,
        "created_by": "offline rootfs snapshot: CANN 9.3.0 + torch_npu + TileLang",
        "comment": f"built without docker from a running container; tag {tag}",
    }],
}

with open(path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, ensure_ascii=False, indent=2)
    f.write("\n")
PY

CONFIG_SHA=$(sha256sum "$CONFIG_JSON" | awk '{print $1}')
mv "$CONFIG_JSON" "$BUILD_DIR/$CONFIG_SHA.json"

printf '[{"Config":"%s.json","RepoTags":["%s"],"Layers":["layer.tar"]}]\n' \
    "$CONFIG_SHA" "$IMAGE_TAG" > "$BUILD_DIR/manifest.json"

# ---------------------------------------------------------------------------
# 3. 组装 docker-archive 并压缩
# ---------------------------------------------------------------------------
log "组装并压缩镜像包（这一步最慢，取决于磁盘和 CPU）"
tar -C "$BUILD_DIR" --numeric-owner --owner=0 --group=0 \
    -czf "$OUT_TAR" manifest.json "$CONFIG_SHA.json" layer.tar

( cd "$OUT_DIR" && sha256sum "$(basename "$OUT_TAR")" > "$(basename "$OUT_TAR").sha256" )
rm -f "$LAYER_TAR"

OUT_SIZE=$(du -sh "$OUT_TAR" | awk '{print $1}')
log "完成: $OUT_TAR ($OUT_SIZE)"
log "校验: $OUT_TAR.sha256"
log "加载: docker load -i $OUT_TAR"
log "镜像标签: $IMAGE_TAG"
