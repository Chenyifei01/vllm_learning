#pragma once

// Shared by the ACL executable and a deterministic host-side protocol test.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace bench {
struct Job {
    uint32_t pattern, elements, blocks, slots, rounds, chains;

    uint32_t outputs() const { return pattern == 3 ? 2 : 1; }
    uint32_t inputs() const { return pattern == 2 || pattern == 3 ? 2 : 1; }
    size_t slotBytes() const { return size_t(elements) * sizeof(float) * (inputs() + outputs()); }

    void validate(uint32_t available, uint32_t repeats) const
    {
        bool traffic = pattern >= 1 && pattern <= 3 && rounds == 0 && chains == 0;
        bool vector = pattern == 4 && blocks == 1 && elements == 512 && slots == 1 &&
                      rounds >= 3 && rounds <= 65535 && (chains == 1 || chains == 8);
        if (!(traffic || vector) || elements > (1U << 26) || elements % 64 != 0 ||
            blocks == 0 || blocks > std::min(available, elements / 64) ||
            slots == 0 || slots > 16 || repeats % slots != 0 || slotBytes() * slots > (1ULL << 30)) {
            throw std::invalid_argument("invalid launch geometry or allocation over 1 GiB");
        }
    }
};

// Small integers keep the ordinary lanes exact for all allowed round counts.
inline float value(uint32_t index, uint32_t slot, uint32_t source)
{
    uint32_t v = index + 0x9e3779b9u * (slot * 2 + source + 1);
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return float((v ^ (v >> 16)) & 0xfffffu);
}

template<class Backend>
void measure(Backend &device, const Job &job, uint32_t batches, uint32_t repeats,
             uint32_t warmup, std::ostream &out)
{
    job.validate(device.cores, repeats);
    const size_t bytes = job.elements * sizeof(float);
    auto memory = device.allocate(job.slotBytes() * job.slots);
    std::vector<float> buffer(job.elements);
    for (uint32_t slot = 0; slot < job.slots; ++slot) {
        auto base = memory.data + slot * job.slotBytes();
        for (uint32_t src = 0; src < job.inputs(); ++src) {
            for (uint32_t i = 0; i < job.elements; ++i) {
                buffer[i] = value(i, slot, src);
            }
            // At 2^25 one FP32 ulp is 4. Repeated +1 rounds back to the same
            // value, while folding the loop into a single +rounds would not.
            if (job.pattern == 4) {
                for (uint32_t i = 0; i < job.elements; i += 64) buffer[i] = 33554432.0f;
            }
            device.upload(base + src * bytes, buffer.data(), bytes);
        }
        std::fill(buffer.begin(), buffer.end(), -1.0f);
        for (uint32_t dst = 0; dst < job.outputs(); ++dst) {
            device.upload(base + (job.inputs() + dst) * bytes, buffer.data(), bytes);
        }
    }
    auto launch = [&](uint32_t i) {
        auto x = memory.data + (i % job.slots) * job.slotBytes();
        auto y = job.inputs() == 2 ? x + bytes : x; // unused by the copy and VF paths
        device.launch(job, x, y, x + job.inputs() * bytes);
    };
    for (uint32_t i = 0; i < warmup * job.slots; ++i) {
        launch(i);
    }
    device.sync();
    const uint32_t count = job.pattern == 4 ? job.chains * 64 : job.elements;
    auto expected = [&](uint32_t i, uint32_t slot, uint32_t dst) {
        float v = value(i, slot, dst);
        if (job.pattern == 2) return v + value(i, slot, 1);
        if (job.pattern == 4) return i % 64 == 0 ? 33554432.0f : v + job.rounds;
        return v;
    };
    auto output = [&](uint32_t slot, uint32_t dst) {
        return memory.data + slot * job.slotBytes() + (job.inputs() + dst) * bytes;
    };
    std::vector<float> elapsed(batches);
    for (uint32_t batch = 0; batch < batches; ++batch) {
        // Avoid accepting stale results from warm-up or another batch.
        // All sentinel transfers are outside the timed interval.
        const uint32_t lane = (batch * 71) % count;
        const float sentinel = -1.0f;
        for (uint32_t slot = 0; slot < job.slots; ++slot) {
            for (uint32_t dst = 0; dst < job.outputs(); ++dst) {
                device.upload(output(slot, dst) + lane * sizeof(float), &sentinel, sizeof(float));
            }
        }
        float &ms = elapsed[batch];
        ms = device.timeMs([&] {
            for (uint32_t i = 0; i < repeats; ++i) {
                launch(i);
            }
        });
        if (!std::isfinite(ms) || ms <= 0) {
            throw std::runtime_error("invalid event duration");
        }
        for (uint32_t slot = 0; slot < job.slots; ++slot) {
            for (uint32_t dst = 0; dst < job.outputs(); ++dst) {
                float actual = sentinel;
                device.download(&actual, output(slot, dst) + lane * sizeof(float), sizeof(float));
                if (actual != expected(lane, slot, dst)) throw std::runtime_error("batch validation failed");
            }
        }
    }
    for (uint32_t slot = 0; slot < job.slots; ++slot) {
        for (uint32_t dst = 0; dst < job.outputs(); ++dst) {
            device.download(buffer.data(), output(slot, dst), bytes);
            for (uint32_t i = 0; i < count; ++i) {
                if (buffer[i] != expected(i, slot, dst)) throw std::runtime_error("probe output mismatch");
            }
        }
    }
    out << "VERIFIED " << job.pattern << ' ' << job.elements << ' ' << job.blocks << ' '
        << job.slots << ' ' << job.rounds << ' ' << job.chains << std::setprecision(9);
    for (float ms : elapsed) out << ' ' << ms;
    out << std::endl;
}

template<class Backend>
void run(Backend &device, std::istream &in, std::ostream &out)
{
    uint32_t count, batches, repeats, warmup;
    if (!(in >> count >> batches >> repeats >> warmup) || count == 0 || count > 512 ||
        batches < 12 || batches > 256 || repeats < 1 || repeats > 1024 || warmup < 1 || warmup > 128) {
        throw std::invalid_argument("invalid sampling plan");
    }
    for (uint32_t i = 0; i < count; ++i) {
        Job job{};
        if (!(in >> job.pattern >> job.elements >> job.blocks >> job.slots >> job.rounds >> job.chains)) {
            throw std::invalid_argument("missing probe parameters");
        }
        measure(device, job, batches, repeats, warmup, out);
    }
}
} // namespace bench
