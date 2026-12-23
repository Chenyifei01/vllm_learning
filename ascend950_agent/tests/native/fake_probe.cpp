// CPU-only protocol assertions. Synthetic timings never leave the process.
#include <cstring>
#include <limits>
#include <sstream>
#include "driver.h"
#include "traffic_probe.h"
#include "vf_probe.h"

struct CPU {
    uint32_t cores = 56, launches = 0, syncs = 0, batches = 0, downloads = 0;
    uint32_t spoil = 0;
    bool folded = false, skipTimedBatch = false;
    float duration = 1.25f;
    std::vector<float> storage;
    struct Memory { uint8_t* data; };
    Memory allocate(size_t bytes) {
        assert(bytes <= (1u << 20));
        storage.resize(bytes / sizeof(float));
        return {reinterpret_cast<uint8_t*>(storage.data())};
    }
    void upload(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
    void download(void* dst, const void* src, size_t n) {
        std::memcpy(dst, src, n);
        if (n > sizeof(float) && ++downloads == spoil) static_cast<float*>(dst)[0] = -2;
    }
    void launch(const bench::Job& job, uint8_t* x, uint8_t* y, uint8_t* out) {
        auto base = reinterpret_cast<uint8_t*>(storage.data());
        assert(x == base + (launches % job.slots) * job.slotBytes());
        assert(out + job.outputs() * job.elements * sizeof(float) == x + job.slotBytes());
        ++launches;
        if (skipTimedBatch && syncs && batches == 3) return;
        float* result = reinterpret_cast<float*>(out);
        std::fill_n(result, job.elements * job.outputs(), -1.0f);
        if (job.pattern == 4) {
            vf_probe(x, out, job.rounds, job.chains);
            if (folded) result[0] = *reinterpret_cast<float*>(x) + job.rounds;
            for (unsigned i = 64 * job.chains; i < job.elements; ++i) assert(result[i] == -1);
        } else {
            AscendC::blocks = job.blocks;
            for (unsigned b = job.blocks; b > 0; --b) {
                AscendC::block = b - 1;
                traffic_probe(x, y, out, job.elements, job.pattern);
            }
        }
    }
    void sync() { ++syncs; }
    template<class Launch> float timeMs(Launch launch) {
        assert(syncs == 1);
        uint32_t before = launches;
        launch();
        assert(launches == before + 2);
        ++batches;
        return duration;
    }
};

static void check(const std::string& geometry, uint32_t slots, uint32_t downloads) {
    CPU cpu;
    std::istringstream input("1 12 2 1 " + geometry);
    std::ostringstream output;
    bench::run(cpu, input, output);
    assert(cpu.launches == slots + 24 && cpu.batches == 12 && cpu.downloads == downloads);
    std::string expected = "VERIFIED " + geometry;
    for (int n = 0; n < 12; ++n) expected += " 1.25";
    assert(output.str() == expected + "\n");
}

template<class Error>
static void reject(CPU& cpu, const std::string& plan) {
    std::istringstream input(plan);
    std::ostringstream output;
    try {
        bench::run(cpu, input, output);
        assert(false);
    } catch (const Error&) {
        assert(output.str().empty());
    }
}

int main() {
    for (int pattern : {1, 2, 3}) {
        auto prefix = std::to_string(pattern) + " ";
        uint32_t outputs = pattern == 3 ? 2 : 1;
        check(prefix + "64 1 1 0 0", 1, outputs);
        check(prefix + "4096 1 2 0 0", 2, outputs * 2);
        check(prefix + "12352 3 2 0 0", 2, outputs * 2);  // one extra group in block 0
        check(prefix + "8192 56 1 0 0", 1, outputs);
    }
    check("4 512 1 1 19 1", 1, 1);
    check("4 512 1 1 33 8", 1, 1);
    const std::string header = "1 12 2 1 ";
    CPU bad;
    reject<std::invalid_argument>(bad, "1 11 2 1 1 64 1 1 0 0");
    for (auto invalid : {"", "1 65 1 1 0 0", "1 64 0 1 0 0", "1 4096 57 1 0 0",
                         "1 64 1 3 0 0", "3 67108864 1 2 0 0", "4 512 1 1 65536 1",
                         "4 512 1 1 1 2", "4 512 2 1 1 1", "5 64 1 1 0 0"}) {
        reject<std::invalid_argument>(bad, header + invalid);
    }
    assert(bad.storage.empty());
    for (float value : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
        CPU timer;
        timer.duration = value;
        reject<std::runtime_error>(timer, header + "1 64 1 1 0 0");
    }
    CPU broken;
    broken.spoil = 4;  // second slot, second output
    reject<std::runtime_error>(broken, header + "3 64 1 2 0 0");
    CPU collapsed;
    collapsed.folded = true;
    reject<std::runtime_error>(collapsed, header + "4 512 1 1 33 8");
    CPU stale;
    stale.skipTimedBatch = true;
    reject<std::runtime_error>(stale, header + "1 64 1 1 0 0");
}
