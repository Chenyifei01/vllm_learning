"""TileLang Ascend 版 Tanh：从 AscendC TanhCustom 移植，并保留四种计算路径用于精度对比。

原始 AscendC 算子：/home/y00936642/TanhCustom（fp16 输入输出，8 核，8 tile，双缓冲，
内部升 fp32 用 (e^x - e^-x)/(e^x + e^-x) 计算，最后 CAST_RINT 回 fp16）。

本文件的四个 mode 对应四种“在哪一精度、用哪个公式算”的选择：

    fp16      全程 fp16，演示反面教材：|x| > ~11 时 exp 溢出，近零处严重抵消
    exp32     忠实移植原来的 (e^x - e^-x)/(e^x + e^-x)，fp32 计算：
              |x| > ~88.7 时 exp 溢出，结果是 NaN
    stable    fp32 稳定式 (1 - e^-2|x|)/(1 + e^-2|x|) * sign(x)：全范围无溢出
    intrinsic fp32 下调用 T.tanh 硬件指令：全范围无溢出，且实测与 fp16 正确舍入一致

fp16 输入 / fp16 输出是上游算子的契约；“计算精度”不改变接口，只改变中间表示。
"""

import functools

import torch
import tilelang
import tilelang.ascend.language as T

FP16 = "float16"
FP32 = "float32"

# 与原始 AscendC 算子的 tiling 对应：8 个 AI Core，每个 core 每次搬 2048 个元素。
DEFAULT_NUM_BLOCKS = 8
DEFAULT_TILE = 2048
DEFAULT_THREADS = 512
DEFAULT_STAGES = 2

MODES = ("fp16", "exp32", "stable", "intrinsic")


def tanh_kernel(
    n,
    mode="intrinsic",
    num_blocks=DEFAULT_NUM_BLOCKS,
    tile=DEFAULT_TILE,
    threads=DEFAULT_THREADS,
    num_stages=DEFAULT_STAGES,
):
    """构造一个一维、fp16 输入输出的 tanh prim_func。

    n 必须是 num_blocks * tile 的整数倍；主机侧包装函数会负责 padding。
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if n <= 0 or n % (num_blocks * tile) != 0:
        raise ValueError(f"n={n} must be a positive multiple of num_blocks*tile={num_blocks * tile}")
    iterations = n // (num_blocks * tile)

    @T.prim_func
    def main(
        X: T.Tensor((n,), FP16),
        Y: T.Tensor((n,), FP16),
    ):
        with T.Kernel(num_blocks) as bx:
            x = T.alloc_shared((tile,), FP16)
            xf = T.alloc_shared((tile,), FP32)
            yf = T.alloc_shared((tile,), FP32)
            y = T.alloc_shared((tile,), FP16)
            # 与 AscendC 的 TQue double buffer 对应：输入、输出各开 num_stages 份。
            T.annotate_buffer_versions({x: num_stages, y: num_stages})

            for step in T.Pipelined(iterations, num_stages=num_stages):
                begin = (step * num_blocks + bx) * tile
                T.copy(X[begin : begin + tile], x)

                with T.SimtVF(threads=threads):
                    if mode == "fp16":
                        # 反面教材：fp16 下 exp(x) 在 x > 11.09 时溢出为 inf。
                        for i in T.Parallel(tile):
                            y[i] = (T.exp(x[i]) - T.exp(-x[i])) / (T.exp(x[i]) + T.exp(-x[i]))
                    else:
                        for i in T.Parallel(tile):
                            xf[i] = T.Cast(FP32, x[i])

                        if mode == "exp32":
                            # 忠实移植：公式与 AscendC 版本一致，但没有处理 exp 溢出。
                            for i in T.Parallel(tile):
                                yf[i] = (T.exp(xf[i]) - T.exp(-xf[i])) / (T.exp(xf[i]) + T.exp(-xf[i]))
                        elif mode == "stable":
                            # 稳定式：指数只取 e^-2|x| <= 1，不存在上溢。
                            for i in T.Parallel(tile):
                                yf[i] = (1.0 - T.exp(-2.0 * T.abs(xf[i]))) / (1.0 + T.exp(-2.0 * T.abs(xf[i])))
                            for i in T.Parallel(tile):
                                yf[i] = T.if_then_else(xf[i] >= 0.0, yf[i], -yf[i])
                        else:
                            # 硬件 tanh，若目标后端支持，这是最省事也最准的写法。
                            for i in T.Parallel(tile):
                                yf[i] = T.tanh(xf[i])

                        for i in T.Parallel(tile):
                            y[i] = T.Cast(FP16, yf[i])

                T.copy(y, Y[begin : begin + tile])

    return main


@functools.lru_cache(maxsize=None)
def _compiled(n, mode):
    return tilelang.compile(tanh_kernel(n, mode=mode), out_idx=-1)


def tanh(x, mode="intrinsic"):
    """对任意形状的 fp16 张量做 tanh；内部按 num_blocks*tile 对齐后 padding。"""
    if x.dtype != torch.float16:
        raise TypeError(f"tanh expects float16 input, got {x.dtype}")
    if x.device.type != "npu":
        raise ValueError(f"this kernel targets Ascend NPU, got device {x.device}")

    shape = x.shape
    flat = x.reshape(-1)
    n = flat.numel()
    granule = DEFAULT_NUM_BLOCKS * DEFAULT_TILE
    padded_n = (n + granule - 1) // granule * granule

    if padded_n != n:
        # tanh(0) = 0，用 0 padding 不会污染有效输出。
        padded = torch.zeros(padded_n, dtype=x.dtype, device=x.device)
        padded[:n] = flat
    else:
        padded = flat

    out = _compiled(padded_n, mode)(padded)
    return out[:n].reshape(shape)


if __name__ == "__main__":
    # 复现原始算子的测试形态：[8, 2048]、U(-3, 3)、fp16。
    import torch_npu  # noqa: F401  (注册 npu 设备)

    torch.manual_seed(0)
    x = (torch.rand(8, 2048, device="npu", dtype=torch.float16) * 6.0 - 3.0)
    golden = torch.tanh(x.cpu().double())

    for mode in MODES:
        y = tanh(x, mode=mode).cpu().double()
        diff = (y - golden).abs()
        print(f"{mode:9s} max_abs_err={diff.max().item():.3e}  nan={torch.isnan(y).sum().item()}")
