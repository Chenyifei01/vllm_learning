// Run every specialization of the real kernel against a scalar FP64 reference.
#include <limits>
#include <random>
#include "kernel.h"

namespace {
constexpr uint32_t width = 4096;

void checkBlock(uint32_t rows, uint32_t v) {
    const auto& s = AscendC::stats;
    if (!rows) {
        assert(!s.reads && !s.writes && !s.bufferBytes);
        return;
    }
    const unsigned tile = (v == 4 || v >= 6) ? 2 : 1;
    const unsigned buffers = ((v >= 2 && v <= 4) || v == 7) ? 2 : 1;
    const unsigned gammaReads = v == 0 ? rows : 1;
    assert(s.writes == (rows + tile - 1) / tile);
    assert(s.reads == s.writes + gammaReads);
    assert(s.elementsRead == (rows + gammaReads) * width);
    assert(s.bufferBytes == (2 * buffers * tile + 1) * width * sizeof(float));
}

void checkShape(uint32_t rows) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2, 2);
    std::vector<float> x(rows * width), gamma(width), y(x.size());
    for (float& value : x) value = dist(rng);
    for (float& value : gamma) value = dist(rng);
    if (rows > 1) std::fill_n(x.begin() + width, width, 0.0f);
    if (rows > 2) std::fill_n(x.begin() + 2 * width, width, 1e-7f);
    if (rows > 3) std::fill_n(x.begin() + 3 * width, width, 12345.678f);
    if (rows > 4) {
        std::fill_n(x.begin() + 4 * width, width, 0.0f);
        x[5 * width - 1] = -1000.0f;
    }
    std::vector<double> expected(x.size());
    for (uint32_t start = 0; start < x.size(); start += width) {
        double ss = 0;
        for (unsigned j = 0; j < width; ++j) {
            double value = x[start + j];
            ss += value * value;
        }
        double rms = std::sqrt(ss / width + 1e-6);
        for (unsigned j = 0; j < width; ++j) expected[start + j] = x[start + j] / rms * gamma[j];
    }
    for (unsigned blocks : {1, 3, 28, 56}) {
        AscendC::blocks = blocks;
        for (unsigned v = 0; v <= 8; ++v) {
            std::fill(y.begin(), y.end(), AscendC::unwritten);
            for (unsigned b = 0; b < blocks; ++b) {
                AscendC::block = b;
                AscendC::stats = {};
                rms_norm(reinterpret_cast<uint8_t*>(x.data()), reinterpret_cast<uint8_t*>(gamma.data()),
                         reinterpret_cast<uint8_t*>(y.data()), rows, v);
                checkBlock(rows / blocks + (b < rows % blocks), v);
            }
            // Same absolute and relative limits as rmsnorm/golden.py.
            for (size_t i = 0; i < y.size(); ++i) {
                assert(std::isfinite(y[i]));
                assert(std::abs(y[i] - expected[i]) <= 2e-6 + 1e-5 * std::abs(expected[i]));
            }
        }
    }
}
}  // namespace

int main() {
    AscendC::unwritten = std::numeric_limits<float>::infinity();
    AscendC::blocks = 1;
    AscendC::block = 0;
    rms_norm(nullptr, nullptr, nullptr, 0, 0);
    rms_norm(nullptr, nullptr, nullptr, 8193, 0);
    rms_norm(nullptr, nullptr, nullptr, 1, 9);
    checkBlock(0, 0);
    // Include idle blocks, unequal partitions, and an odd tail on every block.
    for (unsigned rows : {1, 2, 3, 7, 55, 56, 57, 113, 168, 225}) checkShape(rows);
}
