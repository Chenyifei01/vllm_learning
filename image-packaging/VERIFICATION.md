# 镜像打包与验证记录

记录时间：2026-12-11（UTC）
执行环境：Ascend 950 开发容器（Ubuntu 24.04.1，CANN 9.3.0 weekly，驱动 7.0.t9.0.B827）

---

## 1. 产物

| 项目 | 值 |
| --- | --- |
| 镜像标签 | `cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04` |
| 离线包 | `cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz` |
| 大小 | 5,843,923,567 bytes（5.5GB） |
| SHA256 | `d8164f10ac8b7a03dcab9c6b7727b042199e553e2235c5dcf2cab17a0506fd56` |
| 镜像层 | 15.31 GiB，174,435 个条目 |
| 层 diff_id | `sha256:80b9965f6af0b5331379e04a4b5863386b555503cd5d646a8154b6496495dfac` |
| 格式 | legacy docker-archive（单层），外层 gzip |

打包时间线：

- 02:20:25 开始 tar 根文件系统
- 02:39:52 tar 完成（16G）
- 02:46:41 计算 diff_id、生成 config
- 03:05:56 外层 gzip 完成（5.5G）

## 2. 组件版本

| 组件 | 版本 |
| --- | --- |
| Ubuntu | 24.04.1 LTS (x86_64) |
| CANN Toolkit | 9.3.0 weekly.20260930.01 |
| CANN 950 Ops | 9.3.0 weekly.20260930.01 |
| Python | 3.12.3（/opt/venv） |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0 |
| TileLang | 0.1.16+git640fdcae |
| 驱动（宿主机） | 7.0.t9.0.B827 |

镜像**不含**：NPU 驱动、npu-smi、`/home`、`/root`、`/tmp`、pip/npm 缓存、git/ssh 凭据、
个人 AI 工具（Claude Code / opencode）。

## 3. 验证记录

### 3.1 校验和

```
$ sha256sum -c cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz.sha256
cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz: OK
```

### 3.2 归档结构校验（不依赖 docker）

工具：`scripts/inspect-image.py`

```
镜像标签   : ['cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04']
config     : 5ee9246b9b6dec187af7d01c9874e6bec1763444410b5097aadefec726c74258.json
layer      : layer.tar
层大小     : 15.31 GiB
层条目数   : 174435
diff_id    : 80b9965f6af0b5331379e04a4b5863386b555503cd5d646a8154b6496495dfac
实际 sha256: 80b9965f6af0b5331379e04a4b5863386b555503cd5d646a8154b6496495dfac
diff_id 校验: OK
Cmd        : ['/bin/bash', '--login']
WorkingDir : /workspace
关键路径:
  OK   etc/profile.d/ascend-cann.sh
  OK   opt/venv/bin/python
  OK   opt/venv/lib/python3.12/site-packages/tilelang/__init__.py
  OK   usr/local/Ascend/cann
  OK   usr/local/Ascend/cann-9.3.0/bin
  OK   usr/local/Ascend/cann-9.3.0/set_env.sh
  OK   workspace
结果: PASS
```

### 3.3 rootfs 冒烟测试（CANN + torch_npu + NPU）

把镜像层解包到临时目录，在挂载了宿主机 `/dev`、`/proc`、`/sys` 和
`/usr/local/Ascend/driver` 的 chroot 中执行：

```
ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0
torch      : 2.10.0+cpu
torch_npu  : 2.10.0
tilelang   : 0.1.16+git640fdcae
npu 可用   : True
npu add OK : (256, 256) 1.0034587383270264
```

### 3.4 TileLang 算子验证（冷缓存）

示例：镜像自带 `/opt/tilelang-examples/ascend/example_vecadd.py`（SIMT + SIMD）。

当前环境，强制空缓存：

```
$ TILELANG_CACHE_DIR=/tmp/tl-cache-cold python example_vecadd.py --no-bench
...
vecadd (simt): correctness passed
...
vecadd (simd): correctness passed
```

镜像 rootfs 内（从最终 tar 重新解出，`/root/.tilelang` 为空，冷缓存）：

```
torch 2.10.0+cpu | torch_npu 2.10.0 | tilelang 0.1.16+git640fdcae
2026-12-11 03:27:30  TileLang begins to compile kernel `main`
2026-12-11 03:27:42  TileLang completes to compile kernel `main`
vecadd (simt): correctness passed
2026-12-11 03:27:44  TileLang begins to compile kernel `main`
2026-12-11 03:27:56  TileLang completes to compile kernel `main`
vecadd (simd): correctness passed
```

每个 kernel 冷编译约 11–12 秒；SIMT 与 SIMD 结果均与 `a + b` 一致。

## 4. 未覆盖项

- **未执行 `docker load`**：当前容器内没有 docker CLI/socket。包为标准 legacy
  docker-archive，已通过 manifest/config/diff_id 和层内容校验；建议在目标机
  首次加载时确认。
- **未测试 `--bench`**：`example_vecadd.py --bench` 使用 `msprof` 做性能采集，
  本次只验证了 `--no-bench` 的正确性路径。
- **未在其它硬件/驱动上验证**：本次为 Ascend 950 + 驱动 `7.0.t9.0.B827`。

## 5. 复现命令

```bash
# 1) 校验 + 结构检查
sha256sum -c cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz.sha256
python3 scripts/inspect-image.py cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz

# 2) 加载并启动（目标机有 docker 时）
docker load -i cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz
docker run -it --rm --name tl-dev --runtime=ascend --ipc=host \
  -e ASCEND_VISIBLE_DEVICES=0 -v "$PWD":/workspace \
  cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04

# 3) 容器内验证
bash scripts/verify-container.sh          # torch / torch_npu / NPU / TileLang vecadd
# 或手动
cd /opt/tilelang-examples/ascend && python example_vecadd.py --no-bench
```

## 6. 相关文件

```
image-packaging/
├── README.md             # 打包 / 分发 / 使用教程
├── VERIFICATION.md       # 本文件
├── Dockerfile            # 可复现构建参考配方
├── image-manifest.txt    # 版本与校验清单
└── scripts/
    ├── make-offline-image.sh   # 容器内 rootfs 快照 → docker-archive
    ├── load-image.sh           # 校验 + docker load
    ├── run-container.sh        # 启动容器
    ├── verify-container.sh     # 容器内冒烟测试（含 TileLang vecadd）
    ├── inspect-image.py        # 归档结构校验
    └── write-manifest.sh       # 生成清单
```

离线产物目录：

```
image-packages/
├── cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz
├── cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz.sha256
├── README-镜像使用说明.txt
├── image-manifest.txt
├── VERIFICATION.md
├── build.log
└── inspect.log
```
