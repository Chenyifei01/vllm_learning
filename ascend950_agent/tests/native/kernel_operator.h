#pragma once

// Synchronous CPU doubles for the microbenchmarks and the RMSNorm kernel.
// No event, overlap, instruction scheduling, or ACL behavior is modeled.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>

#define __aicore__
#define __global__
#define __gm__
#define __ubuf__
#define __simd_vf__
#define GM_ADDR uint8_t*
#define KERNEL_TASK_TYPE_DEFAULT(type)

template<auto Kernel, class... Args>
void asc_vf_call(Args... args) { Kernel(args...); }

namespace AscendC {
inline uint32_t blocks, block;
inline float unwritten = -1.0f;
struct TransferStats {
    uint32_t reads = 0, writes = 0, elementsRead = 0, bufferBytes = 0;
};
inline TransferStats stats;
inline uint32_t GetBlockNum() { return blocks; }
inline uint32_t GetBlockIdx() { return block; }

template<class T>
struct GlobalTensor {
    T* data;
    uint32_t length;
    void SetGlobalBuffer(T* p, uint32_t n) { data = p; length = n; }
    GlobalTensor operator[](uint32_t i) const {
        assert(i < length);
        return {data + i, length - i};
    }
};

struct Local {
    float* data;
    size_t length;
    float* GetPhyAddr() const { return data; }
};
enum class TPosition { VECIN, VECOUT };
struct Queue {
    std::vector<float> storage;
    int state = 0;
    template<class T> Local AllocTensor() {
        assert(!storage.empty() && state == 0);
        state = 1;
        return {storage.data(), storage.size()};
    }
    void EnQue(Local x) { assert(x.data == storage.data() && state == 1); state = 2; }
    template<class T> Local DeQue() {
        assert(state == 2);
        state = 3;
        return {storage.data(), storage.size()};
    }
    void FreeTensor(Local x) { assert(x.data == storage.data() && state == 3); state = 0; }
    ~Queue() { assert(state == 0); }
};
template<TPosition, int> using TQue = Queue;
template<TPosition, TPosition, int> using TQueBind = Queue;
struct TPipe {
    void InitBuffer(Queue& q, unsigned count, uint32_t bytes) {
        assert(count > 0 && bytes % 32 == 0 && q.storage.empty());
        stats.bufferBytes += count * bytes;
        q.storage.resize(bytes / sizeof(float));
    }
};
inline void DataCopy(Local dst, GlobalTensor<float> src, uint32_t n) {
    assert(n && n % 8 == 0 && n <= src.length && n <= dst.length);
    ++stats.reads;
    stats.elementsRead += n;
    std::copy_n(src.data, n, dst.data);
}
inline void DataCopy(GlobalTensor<float> dst, Local src, uint32_t n) {
    assert(n && n % 8 == 0 && n <= src.length && n <= dst.length);
    ++stats.writes;
    for (uint32_t i = 0; i < n; ++i) {
        assert(dst.data[i] == unwritten);  // one writer per output, including tail tiles
        dst.data[i] = src.data[i];
    }
}
inline void Add(Local out, Local x, Local y, uint32_t n) {
    assert(n <= x.length && n <= y.length && n <= out.length);
    for (uint32_t i = 0; i < n; ++i) out.data[i] = x.data[i] + y.data[i];
}

namespace Reg {
struct MaskReg {};
template<class T> MaskReg CreateMask() { return {}; }
template<class T> using RegTensor = std::array<T, 64>;
using F32 = RegTensor<float>;
inline void Duplicate(F32& dst, float x) { dst.fill(x); }
inline void Duplicate(F32& dst, const F32& x, MaskReg) { dst.fill(x[0]); }
inline void LoadAlign(F32& dst, const float* src) { std::copy_n(src, 64, dst.begin()); }
inline void StoreAlign(float* dst, const F32& src, MaskReg) { std::copy_n(src.begin(), 64, dst); }
inline void Add(F32& out, const F32& x, const F32& y, MaskReg) {
    for (size_t i = 0; i < 64; ++i) out[i] = x[i] + y[i];
}
inline void Mul(F32& out, const F32& x, const F32& y, MaskReg) {
    for (size_t i = 0; i < 64; ++i) out[i] = x[i] * y[i];
}
inline void Div(F32& out, const F32& x, const F32& y, MaskReg) {
    for (size_t i = 0; i < 64; ++i) out[i] = x[i] / y[i];
}
inline void Sqrt(F32& out, const F32& x, MaskReg) {
    for (size_t i = 0; i < 64; ++i) out[i] = std::sqrt(x[i]);
}
enum class ReduceType { SUM };
template<ReduceType>
inline void Reduce(F32& out, F32 x, MaskReg) {
    for (size_t n = x.size(); n > 1; n /= 2) {
        for (size_t i = 0; i < n / 2; ++i) x[i] = x[2 * i] + x[2 * i + 1];
    }
    out.fill(0);
    out[0] = x[0];
}
}  // namespace Reg
}  // namespace AscendC
