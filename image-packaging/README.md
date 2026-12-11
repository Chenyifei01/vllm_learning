# CANN + TileLang 开发镜像：打包、分发与使用

> 第一次接触 / 要给别人讲课：先读 [教程-镜像打包与部署.md](教程-镜像打包与部署.md)。
> 本文档作为参考手册，查具体参数和细节。

本文档配套的镜像包：

| 项目 | 值 |
| --- | --- |
| 镜像标签 | `cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04` |
| 离线包 | `cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz` |
| 离线包大小 | 5.5GB（5,843,923,567 bytes） |
| SHA256 | `d8164f10ac8b7a03dcab9c6b7727b042199e553e2235c5dcf2cab17a0506fd56` |
| 校验文件 | 同名 `.sha256` |
| 架构 | `linux/amd64` |
| 验证硬件 | Ascend 950（驱动 `7.0.t9.0.B827`） |

> 当前环境没有 docker 命令，也不能访问 Docker Hub，因此本包采用
> **「容器内 rootfs 快照 → 生成 docker-archive」** 的方式制作，
> 产物可以直接用 `docker load` / `podman load` 加载。
> 可复现的 Dockerfile 方案见第 3.2 节（参考配方，本机无 docker 未实测）。
>
> **合规提醒**：镜像内含华为内部 CANN weekly 包（`9.3.0~weekly.20260930.01`），
> 仅限公司内部流转；请勿上传到 Docker Hub、公共网盘或任何公网服务。

---

## 1. 镜像里有什么

| 组件 | 版本 / 路径 |
| --- | --- |
| 操作系统 | Ubuntu 24.04.1 LTS (x86_64) |
| CANN Toolkit | 9.3.0 weekly.20260930.01 → `/usr/local/Ascend/cann-9.3.0` |
| CANN 950 Ops | 9.3.0 weekly.20260930.01 |
| Python | 3.12.3，虚拟环境 `/opt/venv` |
| PyTorch | 2.10.0+cpu（Ascend 支持由 torch_npu 提供） |
| torch_npu | 2.10.0 |
| TileLang | 0.1.16+git640fdcae（已装进 `/opt/venv`） |
| 关键 Python 依赖 | apache-tvm-ffi 0.1.12、z3-solver 4.15.4.0、numpy 2.5.3、torch-c-dlpack-ext 0.1.5、cmake 4.4.4、ninja 1.13.2 |
| 编译工具链 | gcc / g++ / make / cmake / ninja / python3-dev 等（TileLang JIT 需要） |
| 自带示例 | `/opt/tilelang-examples/ascend/example_vecadd.py`（SIMT/SIMD 向量加，可直接运行验证） |

镜像**不包含**：

- NPU 驱动（`/usr/local/Ascend/driver` 在运行时从宿主机挂载）；
- `npu-smi` 等驱动侧工具（需要时从宿主机挂载或由 `ascend-docker-runtime` 注入）；
- 你的代码、`/home`、`/root`、pip/npm 缓存、git 凭据。

镜像内已经默认设置好 CANN 与 venv 的环境变量，`bash --login` 会自动生效；
非登录 shell 可手动 `source /usr/local/Ascend/cann/set_env.sh`。

---

## 2. 快速开始（拿到 tar 包的人）

### 2.1 校验并加载

```bash
# 1) 校验（必须通过再往下走）
sha256sum -c cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz.sha256

# 2) 加载镜像（需要约 30GB 空闲磁盘；加载后镜像约 15GB）
docker load -i cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz

# 3) 确认
docker images | grep cann-tilelang
```

加载前也可以不依赖 docker 做结构校验（检查 manifest、diff_id、关键路径）：

```bash
python3 scripts/inspect-image.py cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz
```

没有 docker 的 containerd 环境也可以：

```bash
ctr -n k8s.io images import cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz
```

### 2.2 启动容器（推荐：ascend-docker-runtime）

宿主机需要安装 `ascend-docker-runtime`（昇腾官方容器运行时）。确认：

```bash
docker info --format '{{json .Runtimes}}' | grep -o '"ascend"'
```

启动：

```bash
docker run -it --rm --name tl-dev \
  --runtime=ascend \
  --ipc=host \
  -e ASCEND_VISIBLE_DEVICES=0 \
  -v "$PWD":/workspace \
  cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04
```

- `ASCEND_VISIBLE_DEVICES=0` 指定使用 0 号卡；用多卡可写 `0,1`，不写则默认全部可见。
- `--ipc=host` 方便多进程 / HCCL；单卡调试可去掉。

### 2.3 启动容器（没有 ascend-docker-runtime 时手动挂载）

```bash
docker run -it --rm --name tl-dev \
  --device=/dev/davinci0 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$PWD":/workspace \
  cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04
```

说明：

- `/dev/devmm_svm` 在部分机器上不存在，按实际存在与否增删；
- 多卡时增加 `/dev/davinci1`、`/dev/davinci2` …；
- 如果 `npu-smi` 不在 `/usr/local/bin`，用 `command -v npu-smi` 找到宿主机路径再挂载。

### 2.4 验证

进入容器后：

```bash
# 版本与环境
echo "$ASCEND_HOME_PATH"
python -V
python -c "import torch, torch_npu, tilelang; \
print('torch', torch.__version__); \
print('torch_npu', torch_npu.__version__); \
print('tilelang', tilelang.__version__)"

# 真实跑一个 NPU 算子
python - <<'PY'
import torch
import torch_npu  # 注册 NPU 后端

x = torch.randn(1024, 1024, device="npu")
y = (x + 1).cpu()
torch.npu.synchronize()
print("NPU OK", y.shape, float(y.mean()))
PY

# TileLang 算子：镜像自带 Ascend vecadd 示例（SIMT + SIMD）
cd /opt/tilelang-examples/ascend
python example_vecadd.py --no-bench
# 期望输出：
#   vecadd (simt): correctness passed
#   vecadd (simd): correctness passed

# 驱动与设备（镜像内没有 npu-smi 时，在宿主机执行，或按 2.3 挂载）
npu-smi info
```

> 本包实测：在从镜像包解出的 rootfs 中、`~/.tilelang` 为空（冷缓存）的情况下，
> 上述两个 kernel 各约 12 秒编译完成，NPU 结果校验均通过。

也可以直接运行随包脚本：

```bash
bash scripts/verify-container.sh
```

---

## 3. 自己打包镜像

### 3.1 方法 A：在容器内做快照（本包使用的方式，无需 docker）

适用场景：你只有一个正在运行的开发容器，里面装好了 CANN / venv / TileLang，
但容器内没有 docker，也不能访问外网镜像仓库。

脚本：`scripts/make-offline-image.sh`

```bash
# 在开发容器内、以 root 执行
IMAGE_TAG=cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 \
OUT_DIR=/path/to/dist \
bash scripts/make-offline-image.sh
```

产物：

```
$OUT_DIR/cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz
$OUT_DIR/cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz.sha256
```

脚本做了三件事：

1. `tar` 打包整个根文件系统（保留权限、软硬链接、xattr/ACL）；
2. 以层 tar 的 sha256 作为 `rootfs.diff_ids`，生成镜像 config JSON；
3. 生成 `manifest.json`，组成 legacy `docker-archive`，外层 gzip 压缩。

关键排除项（务必按需保留）：

| 排除路径 | 原因 |
| --- | --- |
| `/proc` `/sys` `/dev` `/run` | 内核伪文件系统 |
| `/home/*` `/root/*` | 个人代码、shell 历史、git/ssh 凭据、缓存 |
| `/tmp/*` | 临时文件、pip 构建目录 |
| `/usr/local/Ascend/driver/*` | 宿主驱动，运行时挂载，不能打进镜像 |
| `/usr/local/lib/node_modules/@anthropic-ai`、`opencode-ai` | 个人 AI 工具，减小体积 |
| `/var/log/*` `/var/cache/*` `/var/lib/apt/lists/*` | 缓存与日志 |
| `/etc/hosts` `/etc/hostname` `/etc/resolv.conf` `/etc/machine-id` | 由容器运行时生成 |
| `/etc/ssh/ssh_host_*` | 主机密钥 |
| `tilelang-*.dist-info/direct_url.json` | 源码路径里的个人目录 |

注意：

- 脚本会**保留** `/home`、`/root`、`/tmp`、`/var/log` 等空目录，只是不打包内容；
- `OUT_DIR` 建议放在 `/home` 等被排除的挂载点，避免把产物自身打进层里；
- 打出来的是**单层扁平镜像**，不会复用基础镜像的层，体积约为整个根文件系统；
- 打包期间尽量避免在容器里大量写文件（可能出现 “file changed as we read it”，
  脚本会容忍 tar 退出码 1）。

### 3.2 方法 B：Dockerfile 可复现构建

适用场景：有 docker 的宿主机、需要长期维护和 CI 构建。

本目录提供了参考 `Dockerfile`。它需要以下构建上下文（放在 Dockerfile 同级）：

```
Ascend-cann-toolkit_9.3.0~weekly.20260930.01_linux-x86_64.run   # ~1.4GB
Ascend-cann-950-ops_9.3.0~weekly.20260930.01_linux-x86_64.run   # ~3.4GB
torch-2.10.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl          # ~189MB
torch_npu-2.10.0-cp312-cp312-manylinux_2_28_x86_64.whl          # ~36MB
tilelang/                                                       # TileLang 源码，commit 640fdcae
```

安装包来源：

- CANN toolkit / ops：内部 CANN weekly 构建（本环境为 `20260930.01`）；
- `torch-2.10.0+cpu`：PyTorch 官方 CPU 轮子或内部镜像源；
- `torch_npu-2.10.0`：昇腾 PyTorch 发布件；
- TileLang：内部 fork / 官方仓库，`git checkout 640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1`。

构建：

```bash
docker build -t cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 .
docker save cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 | gzip -6 \
  > cann-tilelang-9.3.0-tl0.1.16-ubuntu24.04.tar.gz
```

> 说明：该 Dockerfile 是根据仓库内已验证的基础镜像配方整理的两阶段构建，
> **当前机器没有 docker，未在本机实测**。首次构建时请重点关注：
> CANN 安装包版本、torch/torch_npu wheel 的 Python 版本（cp312）、
> TileLang 的 `USE_ASCEND=ON` 是否会去找 CANN 头文件。
> 如果公司内网有 `ascendhub` 基础镜像，也可以把第一阶段替换成
> `FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:<version>-950-ubuntu24.04-py3.12`。

### 3.3 方法 C：宿主机有 docker 时直接 commit

```bash
# 在宿主机执行；<container> 是正在运行的开发容器
docker commit <container> cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04
docker save cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 | gzip -6 > image.tar.gz
```

commit 会把容器里**所有**改动都打进去，打包前请清理：

- `~/.bash_history`、`~/.gitconfig`、`~/.ssh`、`~/.docker/config.json`、`.netrc`；
- 代码仓库 `.git/config` 里带 token 的 remote URL；
- pip / npm / conda 缓存，`/tmp`；
- 大文件、数据集、模型权重（建议放 volume）。

### 3.4 打包前检查清单

```bash
# 1) 版本确认
python -c "import torch, torch_npu, tilelang; print(torch.__version__, torch_npu.__version__, tilelang.__version__)"
cat /usr/local/Ascend/driver/version.info

# 2) 凭据扫描（应无输出）
grep -rIl -E "ghp_[A-Za-z0-9]{20,}|snts[A-Za-z0-9]{10,}|AKIA[0-9A-Z]{16}" \
  /etc /opt /usr/local/Ascend 2>/dev/null | head

# 3) 确认 driver 不会被误打包
mount | grep -E "/usr/local/Ascend/driver"

# 4) 磁盘空间
df -h /            # 至少留出「根文件系统大小 + 压缩包大小」的空间

# 5) 体积预估
du -shx /
```

---

## 4. 分发镜像

### 4.1 离线包（本包采用）

```bash
# 生成校验和
sha256sum image.tar.gz > image.tar.gz.sha256

# 大文件分片传输（可选，每片 2GB）
split -b 2G -d image.tar.gz image.tar.gz.part-
# 对方合并
cat image.tar.gz.part-* > image.tar.gz
sha256sum -c image.tar.gz.sha256
```

### 4.2 推到华为云 SWR（有仓库凭据时）

```bash
REGISTRY=swr.cn-north-4.myhuaweicloud.com
ORG=<你的组织名>
IMAGE=$REGISTRY/$ORG/cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04

docker login -u cn-north-4@<AK> -p <SK> $REGISTRY
docker tag cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 $IMAGE
docker push $IMAGE
```

其他人：

```bash
docker login -u cn-north-4@<AK> -p <SK> swr.cn-north-4.myhuaweicloud.com
docker pull $IMAGE
```

### 4.3 放到 OBS / 共享盘

```bash
obsutil cp image.tar.gz obs://<bucket>/images/ -f
obsutil cp image.tar.gz.sha256 obs://<bucket>/images/ -f
```

下载后先 `sha256sum -c`，再 `docker load`。

---

## 5. 运行参数详解

### 5.1 环境变量

镜像 config 已内置以下变量（`docker exec` 直接可用）：

```
ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.3.0
ASCEND_TOOLKIT_HOME=/usr/local/Ascend/cann-9.3.0
ASCEND_OPP_PATH=/usr/local/Ascend/cann-9.3.0/opp
ASCEND_AICPU_PATH=/usr/local/Ascend/cann-9.3.0
TOOLCHAIN_HOME=/usr/local/Ascend/cann-9.3.0/toolkit
PYTHONPATH=/usr/local/Ascend/cann-9.3.0/python/site-packages:...
LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.3.0/lib64:...:/usr/local/Ascend/driver/lib64...
CMAKE_PREFIX_PATH=/usr/local/Ascend/cann-9.3.0/toolkit/tools/tikicpulib/lib/cmake:...
VIRTUAL_ENV=/opt/venv
PATH=...:/opt/venv/bin:...
```

手工设置的 shell（非登录）里如果 `import torch_npu` 找不到库：

```bash
source /usr/local/Ascend/cann/set_env.sh
```

### 5.2 设备与驱动

- 镜像内没有驱动。宿主机驱动通过 `--runtime=ascend` 或手动 `-v` 挂载；
- 宿主机驱动版本需要与 CANN 9.3.0 兼容（本环境验证的是 `7.0.t9.0.B827`）；
- 多卡：`ASCEND_VISIBLE_DEVICES=0,1,2,3`，同时挂载对应 `/dev/davinciN`；
- 设备权限：容器内默认 root 可直接访问；非 root 运行时需要加入设备所属组
  （通常是 `HwHiAiUser`，uid/gid 1000）或使用 `--group-add`；
- 本镜像默认以 root 运行。若用 `--user` 切到非 root，请同时把 `HOME` 指到可写目录
  （例如 `-e HOME=/tmp`），否则 TileLang 缓存目录 `/root/.tilelang` 不可写。

### 5.3 数据与代码

```bash
-v /host/code:/workspace          # 代码
-v /host/data:/data               # 数据/模型
-v /host/.cache/tilelang:/root/.tilelang   # 复用 TileLang 编译缓存（可选）
```

TileLang 首次编译会把 kernel 缓存写到 `~/.tilelang`（root 用户即 `/root/.tilelang`）；
挂载出来可以跨容器复用，显著减少重复编译时间。

---

## 6. 常见问题

**Q1：`npu-smi: command not found`**
镜像不打包驱动侧工具。宿主机执行，或启动时加
`-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro`（路径以宿主机为准）。

**Q2：`ImportError: libascendcl.so: cannot open shared object file`**
CANN 环境变量没生效。执行 `source /usr/local/Ascend/cann/set_env.sh`，
确认 `echo $ASCEND_HOME_PATH` 和 `echo $LD_LIBRARY_PATH` 正常；
再确认容器能看到 `/dev/davinci0` 与 `/usr/local/Ascend/driver`。

**Q3：torch_npu 报驱动版本不匹配**
宿主机驱动与 CANN 9.3.0 不兼容。检查 `cat /usr/local/Ascend/driver/version.info`，
换用匹配的驱动，或使用与驱动匹配的 CANN 镜像。

**Q4：`docker load` 报 `invalid tar header` / `unexpected EOF`**
下载不完整或 gzip 损坏。重新下载并 `sha256sum -c`；分片传输时确认
`cat part-*` 的顺序和完整性。

**Q5：镜像太大（约 15GB 加载后）**
CANN 自身约 13GB。可以按需裁剪：不装 ops 包可减小数 GB，但 torch_npu 的
算子会缺失；删除 `opp/test-ops`、`tools/simulator` 等非必需子目录也能瘦身。
本包已排除 `/home`、`/root`、`/tmp` 和 AI 工具（约 13GB 个人/缓存数据）。

**Q6：容器里 pip install 很慢**
镜像没有配置 pip 源。可临时加：

```bash
pip install -i https://repo.huaweicloud.com/repository/pypi/simple <pkg>
```

**Q7：可以把这个镜像再做成 Dockerfile 吗？**
可以，但快照是「结果」，Dockerfile 是「过程」。长期维护建议以 3.2 节的
Dockerfile 为准，快照仅用于一次性分发。

---

## 7. 文件说明

```
image-packaging/
├── README.md                          # 本文档（参考手册）
├── 教程-镜像打包与部署.md             # 面向教学的完整教程（推荐先读）
├── VERIFICATION.md                    # 本次打包与验证记录（含实测输出）
├── Dockerfile                         # 可复现构建参考配方（未在本机实测）
└── scripts/
    ├── make-offline-image.sh          # 方法 A：容器内快照 → docker-archive
    ├── load-image.sh                  # 校验 + docker load
    ├── run-container.sh               # 启动容器（自动选择 runtime / 手动挂载）
    ├── verify-container.sh            # 容器内冒烟测试
    ├── inspect-image.py               # 不依赖 docker 校验镜像包结构
    └── write-manifest.sh              # 生成 image-manifest.txt
```

打包产物默认输出到 `dist/`（已加入 `.gitignore`），本环境实际输出在
`/home/y00936642/image-packages/`。
