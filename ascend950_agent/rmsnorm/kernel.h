#pragma once

#include "kernel_operator.h"

namespace rms_detail {
constexpr uint32_t kWidth = 4096;
constexpr uint32_t kLanes = 64;
constexpr uint32_t kRowBytes = kWidth * sizeof(float);

// One row stays in UB for both passes. The reduction result never leaves VF.
template<bool Multi>
__simd_vf__ inline void Normalize(__ubuf__ float* x, __ubuf__ float* gamma,
                                  __ubuf__ float* y)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<float>();
    RegTensor<float> a, b, c, d;
    Duplicate(a, 0.0f);
    if constexpr (Multi) {
        Duplicate(b, 0.0f);
        Duplicate(c, 0.0f);
        Duplicate(d, 0.0f);
    }
    constexpr uint16_t step = Multi ? 4 * kLanes : kLanes;
    for (uint16_t i = 0; i < kWidth / step; ++i) {
        RegTensor<float> x0, x1, x2, x3;
        LoadAlign(x0, x + i * step);
        Mul(x0, x0, x0, mask);
        Add(a, a, x0, mask);
        if constexpr (Multi) {
            LoadAlign(x1, x + i * step + kLanes);
            LoadAlign(x2, x + i * step + 2 * kLanes);
            LoadAlign(x3, x + i * step + 3 * kLanes);
            Mul(x1, x1, x1, mask);
            Mul(x2, x2, x2, mask);
            Mul(x3, x3, x3, mask);
            Add(b, b, x1, mask);
            Add(c, c, x2, mask);
            Add(d, d, x3, mask);
        }
    }
    if constexpr (Multi) {
        Add(a, a, b, mask);
        Add(c, c, d, mask);
        Add(a, a, c, mask);
    }
    RegTensor<float> sum, mean, invWidth, eps, one, scale;
    Reduce<ReduceType::SUM>(sum, a, mask);
    Duplicate(mean, sum, mask);
    Duplicate(invWidth, 1.0f / kWidth);
    Duplicate(eps, 1.0e-6f);
    Duplicate(one, 1.0f);
    Mul(mean, mean, invWidth, mask);
    Add(mean, mean, eps, mask);
    Sqrt(mean, mean, mask);
    Div(scale, one, mean, mask);

    for (uint16_t i = 0; i < kWidth / kLanes; ++i) {
        RegTensor<float> value, weight;
        LoadAlign(value, x + i * kLanes);
        LoadAlign(weight, gamma + i * kLanes);
        Mul(value, value, scale, mask);
        Mul(value, value, weight, mask);
        StoreAlign(y + i * kLanes, value, mask);
    }
}

// Each launch chooses one compile-time specialization. Only v0 reloads gamma.
template<bool Reuse, int Buffers, bool Multi, int Tile>
__aicore__ inline void Run(AscendC::TPipe& pipe, AscendC::GlobalTensor<float>& x,
                           AscendC::GlobalTensor<float>& gamma, AscendC::GlobalTensor<float>& y,
                           uint32_t first, uint32_t limit)
{
    constexpr uint32_t tile = Tile;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> input, weights;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> output;
    // At most 2 * 2 * 2 + 1 rows = 144 KiB of UB.
    pipe.InitBuffer(input, Buffers, tile * kRowBytes);
    pipe.InitBuffer(output, Buffers, tile * kRowBytes);
    pipe.InitBuffer(weights, 1, kRowBytes);
    auto loadingWeights = weights.AllocTensor<float>();
    AscendC::DataCopy(loadingWeights, gamma, kWidth);
    weights.EnQue(loadingWeights);
    auto g = weights.DeQue<float>();
    for (uint32_t row = first; row < limit; row += tile) {
        const uint32_t count = (limit - row < tile ? limit - row : tile) * kWidth;
        auto loading = input.AllocTensor<float>();
        AscendC::DataCopy(loading, x[row * kWidth], count);
        input.EnQue(loading);
        auto source = input.DeQue<float>();
        auto result = output.AllocTensor<float>();
        auto src = (__ubuf__ float*)source.GetPhyAddr();
        auto w = (__ubuf__ float*)g.GetPhyAddr();
        auto dst = (__ubuf__ float*)result.GetPhyAddr();
        asc_vf_call<Normalize<Multi>>(src, w, dst);
        if constexpr (tile == 2) {
            if (count == 2 * kWidth) {
                asc_vf_call<Normalize<Multi>>(src + kWidth, w, dst + kWidth);
            }
        }
        output.EnQue(result);
        input.FreeTensor(source);
        auto ready = output.DeQue<float>();
        AscendC::DataCopy(y[row * kWidth], ready, count);
        output.FreeTensor(ready);
        if constexpr (!Reuse) {
            if (row + 1 < limit) {
                weights.FreeTensor(g);
                auto reload = weights.AllocTensor<float>();
                AscendC::DataCopy(reload, gamma, kWidth);
                weights.EnQue(reload);
                g = weights.DeQue<float>();
            }
        }
    }
    weights.FreeTensor(g);
}
}  // namespace rms_detail

__global__ __aicore__ void rms_norm(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                                     uint32_t rows, uint32_t variant)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace rms_detail;
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t id = AscendC::GetBlockIdx();
    if (rows == 0 || rows > 8192 || variant > 8 || id >= rows) return;
    const uint32_t share = rows / blocks;
    const uint32_t extra = rows % blocks;
    const uint32_t first = id * share + (id < extra ? id : extra);
    const uint32_t limit = first + share + (id < extra ? 1u : 0u);
    AscendC::GlobalTensor<float> src, w, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), rows * kWidth);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma), kWidth);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), rows * kWidth);
    AscendC::TPipe pipe;
    switch (variant) {
        case 0: Run<false, 1, false, 1>(pipe, src, w, dst, first, limit); break;
        case 1: Run<true, 1, false, 1>(pipe, src, w, dst, first, limit); break;
        case 2: Run<true, 2, false, 1>(pipe, src, w, dst, first, limit); break;
        case 3: Run<true, 2, true, 1>(pipe, src, w, dst, first, limit); break;
        case 4: Run<true, 2, true, 2>(pipe, src, w, dst, first, limit); break;
        case 5: Run<true, 1, true, 1>(pipe, src, w, dst, first, limit); break;
        case 6: Run<true, 1, true, 2>(pipe, src, w, dst, first, limit); break;
        case 7: Run<true, 2, false, 2>(pipe, src, w, dst, first, limit); break;
        case 8: Run<true, 1, false, 2>(pipe, src, w, dst, first, limit); break;
    }
}
