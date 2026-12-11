# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# 可复现构建：Ubuntu 24.04 + CANN 9.3.0 (Ascend 950) + torch_npu + TileLang
#
# 构建上下文（与本文件同级）：
#   Ascend-cann-toolkit_9.3.0~weekly.20260930.01_linux-x86_64.run
#   Ascend-cann-950-ops_9.3.0~weekly.20260930.01_linux-x86_64.run
#   torch-2.10.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl
#   torch_npu-2.10.0-cp312-cp312-manylinux_2_28_x86_64.whl
#   tilelang/    （git checkout 640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1，
#                  需保留 .git，版本号 0.1.16+git640fdcae 由 git 推导；
#                  建议用干净 clone，不要带 build/、__pycache__ 等构建产物）
#
# 构建：
#   docker build -t cann-tilelang:9.3.0-tl0.1.16-ubuntu24.04 .
#
# .dockerignore 建议：
#   *
#   !Dockerfile
#   !Ascend-cann-toolkit*.run
#   !Ascend-cann-950-ops*.run
#   !torch-*.whl
#   !torch_npu-*.whl
#   !tilelang
#   !tilelang/**
#
# 注意：当前开发机没有 docker，本文件未在本机实测。基础阶段（CANN + torch）
# 来自同环境已验证的 Dockerfile；TileLang 阶段按官方源码构建流程整理。
# ---------------------------------------------------------------------------
FROM ubuntu:24.04 AS base

ARG CANN_TOOLKIT_PACKAGE=Ascend-cann-toolkit_9.3.0~weekly.20260930.01_linux-x86_64.run
ARG CANN_OPS_PACKAGE=Ascend-cann-950-ops_9.3.0~weekly.20260930.01_linux-x86_64.run
ARG CANN_INSTALL_PATH=/usr/local/Ascend
ARG PYTORCH_WHEEL=torch-2.10.0+cpu-cp312-cp312-manylinux_2_28_x86_64.whl
ARG TORCH_NPU_WHEEL=torch_npu-2.10.0-cp312-cp312-manylinux_2_28_x86_64.whl
ARG PIP_INDEX_URL=https://repo.huaweicloud.com/repository/pypi/simple

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# 编译 / 运行依赖。TileLang JIT 需要 gcc、cmake、ninja、Python 头文件。
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        cmake \
        curl \
        g++ \
        gcc \
        gfortran \
        git \
        kmod \
        libblas-dev \
        libffi-dev \
        libgomp1 \
        liblapack-dev \
        libssl-dev \
        libsqlite3-dev \
        make \
        net-tools \
        ninja-build \
        pciutils \
        pkg-config \
        procps \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
        unzip \
        wget \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

# 独立 venv，避免污染系统 Python。
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --upgrade pip setuptools wheel

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

COPY ${CANN_TOOLKIT_PACKAGE} /tmp/cann/${CANN_TOOLKIT_PACKAGE}
COPY ${CANN_OPS_PACKAGE} /tmp/cann/${CANN_OPS_PACKAGE}

# --quiet 表示接受 CANN EULA 并以非交互方式安装。
RUN bash "/tmp/cann/${CANN_TOOLKIT_PACKAGE}" \
        --quiet --install --install-for-all \
        --install-path="${CANN_INSTALL_PATH}" \
    && bash "/tmp/cann/${CANN_OPS_PACKAGE}" \
        --quiet --install --install-for-all \
        --install-path="${CANN_INSTALL_PATH}" \
    && test -f "${CANN_INSTALL_PATH}/cann/set_env.sh" \
    && rm -rf /tmp/cann

ENV ASCEND_HOME_PATH=/usr/local/Ascend/cann

COPY ${PYTORCH_WHEEL} /tmp/wheels/${PYTORCH_WHEEL}
COPY ${TORCH_NPU_WHEEL} /tmp/wheels/${TORCH_NPU_WHEEL}

# torch 用 CPU 版，NPU 能力由 torch_npu 提供。
RUN pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" \
        --trusted-host repo.huaweicloud.com \
        "/tmp/wheels/${PYTORCH_WHEEL}" \
    && pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" \
        --trusted-host repo.huaweicloud.com \
        "/tmp/wheels/${TORCH_NPU_WHEEL}" \
        protobuf==3.20.3 \
        numpy==2.5.3 \
        PyYAML==6.0.2 \
    && pip check \
    && rm -rf /tmp/wheels

# TileLang 0.1.16 的构建期依赖（与运行环境版本对齐）。
RUN pip install --no-cache-dir \
        --index-url "${PIP_INDEX_URL}" \
        --trusted-host repo.huaweicloud.com \
        apache-tvm-ffi==0.1.12 \
        z3-solver==4.15.4.0 \
        cloudpickle==3.1.2 \
        ml-dtypes==0.6.0 \
        psutil==7.2.2 \
        torch-c-dlpack-ext==0.1.5 \
        tqdm==4.70.1 \
        typing_extensions==4.16.0 \
        cmake==4.4.4 \
        ninja==1.13.2 \
        scikit-build-core==1.1.1 \
        setuptools==84.0.0 \
        setuptools-scm==10.3.4 \
        Cython==3.3.0 \
        vcs-versioning==2.6.0

# 交互式登录 shell 自动加载 CANN 环境。
RUN printf '%s\n' \
        'if [ -f /usr/local/Ascend/cann/set_env.sh ]; then' \
        '    source /usr/local/Ascend/cann/set_env.sh' \
        'fi' \
        > /etc/profile.d/ascend-cann.sh \
    && chmod 0644 /etc/profile.d/ascend-cann.sh

WORKDIR /workspace
CMD ["/bin/bash", "--login"]

# ---------------------------------------------------------------------------
# TileLang 构建阶段：只产出 wheel，最终镜像不保留源码和 build 目录。
# ---------------------------------------------------------------------------
FROM base AS tilelang-build

COPY tilelang /src/tilelang

RUN source /usr/local/Ascend/cann/set_env.sh \
    && cd /src/tilelang \
    && CMAKE_ARGS="-DUSE_ASCEND=ON" \
       pip wheel . --no-build-isolation --no-deps -w /wheels

# ---------------------------------------------------------------------------
# 运行镜像
# ---------------------------------------------------------------------------
FROM base

COPY --from=tilelang-build /wheels /tmp/tilelang-wheels

RUN pip install --no-cache-dir /tmp/tilelang-wheels/tilelang-*.whl \
    && rm -rf /tmp/tilelang-wheels

CMD ["/bin/bash", "--login"]
