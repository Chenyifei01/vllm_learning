#pragma once

#include "kernel_operator.h"

namespace vf_probe_detail {
// One 256-byte FP32 register per chain on Ascend 950PR/DT.
constexpr uint32_t kLanes = 64;
constexpr uint32_t kCapacity = 8 * kLanes;

template <int Chains>
__simd_vf__ inline void Accumulate(__ubuf__ float* src, __ubuf__ float* dst,
                                   uint16_t rounds, float step)
{
    using namespace AscendC::Reg;
    MaskReg mask = CreateMask<float>();
    RegTensor<float> one;
    Duplicate(one, step);

    // Explicit registers avoid dynamic indexing or a second loop in the VF.
    RegTensor<float> a, b, c, d, e, f, g, h;
    LoadAlign(a, src);
    if constexpr (Chains == 8) {
        LoadAlign(b, src + kLanes);
        LoadAlign(c, src + 2 * kLanes);
        LoadAlign(d, src + 3 * kLanes);
        LoadAlign(e, src + 4 * kLanes);
        LoadAlign(f, src + 5 * kLanes);
        LoadAlign(g, src + 6 * kLanes);
        LoadAlign(h, src + 7 * kLanes);
    }
    for (uint16_t r = 0; r < rounds; ++r) {
        Add(a, a, one, mask);
        if constexpr (Chains == 8) {
            Add(b, b, one, mask);
            Add(c, c, one, mask);
            Add(d, d, one, mask);
            Add(e, e, one, mask);
            Add(f, f, one, mask);
            Add(g, g, one, mask);
            Add(h, h, one, mask);
        }
    }
    StoreAlign(dst, a, mask);
    if constexpr (Chains == 8) {
        StoreAlign(dst + kLanes, b, mask);
        StoreAlign(dst + 2 * kLanes, c, mask);
        StoreAlign(dst + 3 * kLanes, d, mask);
        StoreAlign(dst + 4 * kLanes, e, mask);
        StoreAlign(dst + 5 * kLanes, f, mask);
        StoreAlign(dst + 6 * kLanes, g, mask);
        StoreAlign(dst + 7 * kLanes, h, mask);
    }
}
}  // namespace vf_probe_detail

__global__ __aicore__ void vf_probe(GM_ADDR input, GM_ADDR output, uint32_t rounds, uint32_t chains)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace vf_probe_detail;
    if ((chains != 1 && chains != 8) || rounds == 0 || rounds > 65535u) {
        return;
    }
    const uint32_t count = chains * kLanes;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> in;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> out;
    pipe.InitBuffer(in, 1, kCapacity * sizeof(float));
    pipe.InitBuffer(out, 1, kCapacity * sizeof(float));
    AscendC::GlobalTensor<float> x, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), count);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), count);
    auto loading = in.AllocTensor<float>();
    AscendC::DataCopy(loading, x, count);
    in.EnQue(loading);
    auto source = in.DeQue<float>();  // MTE2 -> V
    auto result = out.AllocTensor<float>();
    auto src = (__ubuf__ float*)source.GetPhyAddr();
    auto dst = (__ubuf__ float*)result.GetPhyAddr();
    const uint16_t repeats = static_cast<uint16_t>(rounds);
    if (chains == 1) {
        asc_vf_call<Accumulate<1>>(src, dst, repeats, 1.0f);
    } else {
        asc_vf_call<Accumulate<8>>(src, dst, repeats, 1.0f);
    }
    out.EnQue(result);
    in.FreeTensor(source);
    auto ready = out.DeQue<float>();  // V -> MTE3
    AscendC::DataCopy(y, ready, count);
    out.FreeTensor(ready);
}
