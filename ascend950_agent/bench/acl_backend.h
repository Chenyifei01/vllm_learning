#pragma once

#include <acl/acl.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void check(aclError status, const char *where)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(where) + " failed, ACL code " + std::to_string(status));
    }
}
#define BENCH_CHECK(call) check((call), #call)

struct Allocation {
    uint8_t *data;
    explicit Allocation(size_t bytes)
    {
        void *ptr = nullptr;
        BENCH_CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        data = static_cast<uint8_t *>(ptr);
    }
    Allocation(const Allocation &) = delete;
    ~Allocation() { aclrtFree(data); }
};

struct Stamp {
    aclrtEvent event{};
    Stamp() { BENCH_CHECK(aclrtCreateEventWithFlag(&event, ACL_EVENT_TIME_LINE)); }
    Stamp(const Stamp &) = delete;
    ~Stamp() { aclrtDestroyEvent(event); }
};

struct AclSession {
    aclrtStream stream{};
    uint32_t cores{};
    bool initialized = false;
    bool selected = false;

    void start()
    {
        BENCH_CHECK(aclInit(nullptr));
        initialized = true;
        BENCH_CHECK(aclrtSetDevice(0));
        selected = true;
        int64_t arch = 0;
        int64_t available = 0;
        BENCH_CHECK(aclrtGetDeviceInfo(0, ACL_DEV_ATTR_NPU_ARCH, &arch));
        BENCH_CHECK(aclrtGetDeviceInfo(0, ACL_DEV_ATTR_VECTOR_CORE_NUM, &available));
        const char *soc = aclrtGetSocName();
        if (!soc || arch != 3510 || available <= 0 || available > 1024) {
            throw std::runtime_error("expected Ascend 950 with available AIV cores");
        }
        BENCH_CHECK(aclrtCreateStream(&stream));
        BENCH_CHECK(aclrtGetStreamResLimit(stream, ACL_RT_DEV_RES_VECTOR_CORE, &cores));
        if (cores == 0 || cores > available) throw std::runtime_error("invalid AIV stream limit");
        std::cout << "DEVICE " << arch << ' ' << cores << ' ' << soc << std::endl;
    }
    ~AclSession()
    {
        if (stream) aclrtDestroyStream(stream);
        if (selected) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    }
    Allocation allocate(size_t bytes) { return Allocation(bytes); }
    void upload(void *dst, const void *src, size_t bytes)
    {
        BENCH_CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    void download(void *dst, const void *src, size_t bytes)
    {
        BENCH_CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    }
    void sync()
    {
        BENCH_CHECK(aclrtSynchronizeStream(stream));
        BENCH_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    }

    template<class Launch>
    float timeMs(Launch launch)
    {
        Stamp start, stop;
        BENCH_CHECK(aclrtRecordEvent(start.event, stream));
        launch();
        BENCH_CHECK(aclrtRecordEvent(stop.event, stream));
        sync();
        float elapsed = 0;
        BENCH_CHECK(aclrtEventElapsedTime(&elapsed, start.event, stop.event));
        return elapsed;
    }
};
} // namespace
#undef BENCH_CHECK
