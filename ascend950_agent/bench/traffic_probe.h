#pragma once

#include "kernel_operator.h"

// Three disjoint, contiguous FP32 allocations. Pattern 3 needs 2 * elements
// floats in out. Each block owns a multiple of 256 bytes, even in its tail.
namespace traffic_detail {
constexpr uint32_t kGroup = 64;
constexpr uint32_t kTile = 4096;
constexpr uint32_t kBytes = kTile * sizeof(float);
using Bridge = AscendC::TQueBind<AscendC::TPosition::VECIN, AscendC::TPosition::VECOUT, 1>;

__aicore__ inline void Move(Bridge& bridge, AscendC::GlobalTensor<float>& src,
                            AscendC::GlobalTensor<float>& dst, uint32_t offset,
                            uint32_t dstBase, uint32_t count)
{
    // EnQue/DeQue order MTE2 -> MTE3. FreeTensor/AllocTensor protect reuse.
    auto loading = bridge.AllocTensor<float>();
    AscendC::DataCopy(loading, src[offset], count);
    bridge.EnQue(loading);
    auto storing = bridge.DeQue<float>();
    AscendC::DataCopy(dst[dstBase + offset], storing, count);
    bridge.FreeTensor(storing);
}

__aicore__ inline void StreamAdd(AscendC::TPipe& pipe, AscendC::GlobalTensor<float>& x,
                                 AscendC::GlobalTensor<float>& y, AscendC::GlobalTensor<float>& out,
                                 uint32_t first, uint32_t limit)
{
    // Six 16 KiB buffers. This probe includes the cost of the Add.
    AscendC::TQue<AscendC::TPosition::VECIN, 1> left, right;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> result;
    pipe.InitBuffer(left, 2, kBytes);
    pipe.InitBuffer(right, 2, kBytes);
    pipe.InitBuffer(result, 2, kBytes);
    for (uint32_t pos = first; pos < limit; pos += kTile) {
        const uint32_t count = limit - pos < kTile ? limit - pos : kTile;
        auto a = left.AllocTensor<float>();
        auto b = right.AllocTensor<float>();
        AscendC::DataCopy(a, x[pos], count);
        AscendC::DataCopy(b, y[pos], count);
        left.EnQue(a);
        right.EnQue(b);
        auto lhs = left.DeQue<float>();
        auto rhs = right.DeQue<float>();
        auto sum = result.AllocTensor<float>();
        AscendC::Add(sum, lhs, rhs, static_cast<int32_t>(count));
        result.EnQue(sum);
        left.FreeTensor(lhs);
        right.FreeTensor(rhs);
        auto ready = result.DeQue<float>();
        AscendC::DataCopy(out[pos], ready, count);
        result.FreeTensor(ready);
    }
}
}  // namespace traffic_detail

__global__ __aicore__ void traffic_probe(GM_ADDR x, GM_ADDR y, GM_ADDR out,
                                         uint32_t elements, uint32_t pattern)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace traffic_detail;
    const uint32_t blocks = AscendC::GetBlockNum();
    const uint32_t id = AscendC::GetBlockIdx();
    const uint32_t groups = elements / kGroup;
    const uint32_t share = groups / blocks;
    const uint32_t extra = groups % blocks;
    const uint32_t first = (id * share + (id < extra ? id : extra)) * kGroup;
    const uint32_t limit = first + (share + (id < extra ? 1u : 0u)) * kGroup;
    if (first == limit) {
        return;
    }

    AscendC::TPipe pipe;
    AscendC::GlobalTensor<float> lhs, rhs, dst;
    lhs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x), elements);
    rhs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y), elements);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out), pattern == 3 ? elements * 2 : elements);
    if (pattern == 2) {
        StreamAdd(pipe, lhs, rhs, dst, first, limit);
    } else {
        Bridge bridge;
        pipe.InitBuffer(bridge, 2, kBytes);
        for (uint32_t pos = first; pos < limit; pos += kTile) {
            const uint32_t count = limit - pos < kTile ? limit - pos : kTile;
            Move(bridge, lhs, dst, pos, 0, count);
            if (pattern == 3) {
                Move(bridge, rhs, dst, pos, elements, count);
            }
        }
    }
}
