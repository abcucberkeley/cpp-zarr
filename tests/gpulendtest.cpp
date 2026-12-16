// GPU reads and writes given GPU memory lent for their GPU buffers (GpuZarrScratch, gpureadzarr.h), with blocks from
// cuMemAlloc (Linux, an NVIDIA GPU; skipped without one). Usage: gpuLendTest <scratch folder>. Reads go in parts of 8 MB
// of stored bytes (CPPZARR_GPU_PART_MB=8, set here): several parts, two in flight, laid out from both ends of a block.
// With CPPZARR_GDS=1 a read's stored bytes stay in its slot's buffer (registered with cuFile) in every mode: L1 counts
// the free memory less that buffer's growth, and L5 the slots' other buffers.
//   L1 a read and a write with no block and keep false: the values, and the device's free memory after as before
//      (within 2 MiB: the buffers they made are freed at their end); needed reported
//   L2 5 warm reads and 5 warm writes with a block of what they needed: the values, used > 0 and needed <= bytes, the
//      free memory as before, and no allocation or free of GPU memory (the library's table of driver functions counted)
//   L3 a block too small (a third): the values, needed > bytes, the free memory as before
//   L4 keep true with no block: the slots keep what a call with no scratch keeps
//   L5 a small keep-true read, a lent read, the small read again: the slots' buffers as they were, and the second small
//      read allocates nothing
//   L6 a block of host memory, and of another CUDA context: the call fails before anything is queued (out unchanged,
//      no GPU memory allocated)
//   L7 40 warm lent calls (20 reads, 20 writes) make no allocation, free or free-memory control call of the driver:
//      counted by this executable's own ioctl (exported, so that the driver library's calls of ioctl come here; x86-64
//      Linux), by request and command, calibrated by 16 cuMemGetInfo calls and 8 allocations and frees (as cpp-tiff's
//      tests/gpuwarm.cpp counts them), and by the library's table
//   L8 a read lent a block that times out (CPPZARR_GPU_TIMEOUT 1 us): its error says its work may still write into out,
//      no slot holds a pointer into the block, and once that work has ended reads work again with the same block
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <cerrno>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#endif
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"

namespace fs = std::filesystem;
using namespace czcuda;

// ---- the driver's control calls, counted by key: (kind << 44) | (request number << 32) | command or class
#if defined(__linux__) && defined(__x86_64__)
#define CZ_COUNT_IOCTL 1
namespace {
std::atomic<int> countOn{0};
const int NKeys = 4096;
struct KeyCount { std::atomic<uint64_t> key; std::atomic<uint64_t> n; };
KeyCount keyCounts[NKeys];
std::atomic<unsigned long long> uvmDev{0};
void countKey(uint64_t key){
    const uint64_t h = (key*0x9E3779B97F4A7C15ull) >> 52;
    for(int i = 0; i < NKeys; i++){
        KeyCount &s = keyCounts[(h+(uint64_t)i) % NKeys];
        uint64_t k = s.key.load();
        if(k == 0){
            uint64_t zero = 0;
            k = s.key.compare_exchange_strong(zero, key) ? key : zero;
        }
        if(k == key){ s.n++; return; }
    }
}
}  // namespace
// (the driver library's calls of ioctl resolve to this one, the executable's; every call is forwarded unchanged)
extern "C" int ioctl(int fd, unsigned long request, ...) noexcept {
    va_list ap;
    va_start(ap, request);
    void* arg = va_arg(ap, void*);
    va_end(ap);
    const long r = syscall(SYS_ioctl, fd, request, arg);
    const int err = errno;
    if(countOn.load(std::memory_order_relaxed)){
        // (/dev/nvidiactl: kind 255; /dev/nvidia<N>: N; /dev/nvidia-uvm: 256)
        int kind = -1;
        struct stat st;
        if(!fstat(fd, &st) && S_ISCHR(st.st_mode)){
            if(major(st.st_rdev) == 195) kind = minor(st.st_rdev) == 255 ? 255 : (int)(minor(st.st_rdev) & 0xff);
            else if(uvmDev.load() && st.st_rdev == (dev_t)uvmDev.load()) kind = 256;
            else if(!uvmDev.load()){
                char path[64], link[128];
                std::snprintf(path, sizeof path, "/proc/self/fd/%d", fd);
                const ssize_t n = readlink(path, link, sizeof link-1);
                if(n > 0){
                    link[n] = 0;
                    if(std::strstr(link, "nvidia-uvm")){ uvmDev = (unsigned long long)st.st_rdev; kind = 256; }
                }
            }
        }
        if(kind >= 0){
            unsigned nr = 0, sub = 0;
            if(kind <= 255){
                nr = (unsigned)(request & 0xff);
                const unsigned size = (unsigned)((request >> 16) & 0x3fff);
                const uint32_t* w = (const uint32_t*)arg;
                if(w && nr == 0x2A && size >= 12) sub = w[2];        // (RM_CONTROL: the command)
                else if(w && nr == 0x2B && size >= 16) sub = w[3];   // (RM_ALLOC: the class)
            }
            else nr = (unsigned)(request & 0xfff);
            countKey(((uint64_t)kind << 44) | ((uint64_t)nr << 32) | sub);
        }
    }
    errno = err;
    return (int)r;
}
#endif

namespace {
typedef std::map<uint64_t, uint64_t> Counts;
Counts snap(){
    Counts m;
#ifdef CZ_COUNT_IOCTL
    for(int i = 0; i < NKeys; i++){
        const uint64_t k = keyCounts[i].key.load();
        if(k) m[k] = keyCounts[i].n.load();
    }
#endif
    return m;
}
Counts minus(const Counts &b, const Counts &a){
    Counts d;
    for(const auto &kv : b){
        auto it = a.find(kv.first);
        const uint64_t was = it == a.end() ? 0 : it->second;
        if(kv.second > was) d[kv.first] = kv.second-was;
    }
    return d;
}
uint64_t sumOf(const Counts &d, const std::set<uint64_t> &keys){
    uint64_t n = 0;
    for(const auto &kv : d) if(keys.count(kv.first)) n += kv.second;
    return n;
}

const Api* A = nullptr;
int total = 0, failures = 0;
void ck(CUresult r, const char* what){
    if(r){ std::printf("ERROR %s: %s\n", what, errorText(A, r).c_str()); std::fflush(stdout); std::exit(2); }
}
void check(const bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if(!ok) failures++;
}
const uint64_t MiB = uint64_t(1) << 20;
std::string mib(int64_t b){ return std::to_string(b/(int64_t)MiB)+" MiB"; }

// (the library's table of driver functions: allocations and frees of GPU memory and free-memory queries counted)
std::atomic<int> allocs{0}, frees{0}, infos{0};
CUresult (*realAlloc)(CUdeviceptr*, size_t) = nullptr;
CUresult (*realFree)(CUdeviceptr) = nullptr;
CUresult (*realInfo)(size_t*, size_t*) = nullptr;
void countTable(const bool on){
    Api* t = const_cast<Api*>(A);
    if(on){
        t->cuMemAlloc = [](CUdeviceptr* p, size_t n){ allocs++; return realAlloc(p, n); };
        t->cuMemFree = [](CUdeviceptr p){ frees++; return realFree(p); };
        t->cuMemGetInfo = [](size_t* f, size_t* tt){ infos++; return realInfo(f, tt); };
    }
    else{
        t->cuMemAlloc = realAlloc;
        t->cuMemFree = realFree;
        t->cuMemGetInfo = realInfo;
    }
    allocs = frees = infos = 0;
}
// (an environment variable set, or removed with an empty value)
void setEnv(const char* name, const char* value){
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if(*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}
int64_t freeMem(){
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    size_t f = 0, t = 0;
    ck(realInfo(&f, &t), "cuMemGetInfo");
    return (int64_t)f;
}
// (the context's state: taken once the first call has made it, as context() refuses while lost work may run)
Ctx* theCtx = nullptr;
// (GPUDirect Storage asked for: a read's stored bytes go to its slot's own buffer, registered with cuFile, in every mode)
bool gds(){
    const char* e = std::getenv("CPPZARR_GDS");
    return e && *e && std::atoi(e) != 0;
}
// The GPU memory the context's read slots hold for stored bytes (with GDS: kept, grown, in every mode), each buffer
// rounded up to the driver's 2 MiB granules, which is what it takes of the device's free memory
uint64_t compBytes(){
    Ctx &cx = *theCtx;
    std::lock_guard<std::mutex> g(cx.m);
    uint64_t n = 0;
    for(auto &s : cx.slots) n += (s->compBytes+(2*MiB-1))/(2*MiB)*(2*MiB);
    return n;
}
// The GPU buffers the context's read and write slots hold
uint64_t slotBytes(){
    Ctx &cx = *theCtx;
    std::lock_guard<std::mutex> g(cx.m);
    uint64_t n = 0;
    for(auto &s : cx.slots) n += s->compBytes+s->decBytes+s->workBytes+s->tempBytes;
    for(auto &s : cx.writeSlots) n += s->dinBytes+s->uncBytes+s->compBytes+s->workBytes+s->tempBytes+s->dopsBytes+s->packedBytes;
    return n;
}
// The slots' GPU buffers (those they have)
std::vector<CUdeviceptr> slotPointers(){
    Ctx &cx = *theCtx;
    std::lock_guard<std::mutex> g(cx.m);
    std::vector<CUdeviceptr> v;
    for(auto &s : cx.slots) for(CUdeviceptr p : {gds() ? 0 : s->comp, s->dec, s->work, s->temp}) if(p) v.push_back(p);
    for(auto &s : cx.writeSlots) for(CUdeviceptr p : {s->din, s->unc, s->comp, s->work, s->temp, s->dops, s->packed}) if(p) v.push_back(p);
    return v;
}
}  // namespace

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
    if(!gpuReadAvailable(why)){ std::printf("GPU lending tests skipped: %s\n", why.c_str()); return 0; }
    A = api(&why);
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    realAlloc = A->cuMemAlloc;
    realFree = A->cuMemFree;
    realInfo = A->cuMemGetInfo;
    setEnv("CPPZARR_GPU_PART_MB", "8");

    // The arrays: B 64 MiB of uint16 (256 x 256 x 512, blosc zstd chunks of 64^3), S one chunk of it (a small read)
    const std::vector<uint64_t> shape = {256, 256, 512}, zero = {0, 0, 0}, small = {64, 64, 64};
    const uint64_t elems = 256*256*512, bytes = elems*2;
    std::vector<uint16_t> data(elems);
    for(uint64_t i = 0; i < elems; i++) data[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
    const std::string path = dir+"/lend_b.zarr", wpath = dir+"/lend_w.zarr";
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::remove_all(wpath, ec);
    try{
        zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        Zw.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(Zw, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
        zarr Zo(wpath, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
        Zo.write_zarray();
    }
    catch(const std::string &e){ std::printf("FAIL  the arrays: %s\n", e.c_str()); return 1; }
    CUdeviceptr out = 0, src = 0, sout = 0;
    ck(A->cuMemAlloc(&out, bytes), "cuMemAlloc");
    ck(A->cuMemAlloc(&src, bytes), "cuMemAlloc");
    ck(A->cuMemAlloc(&sout, 64*64*64*2), "cuMemAlloc");
    ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    auto read = [&](GpuZarrScratch* s, std::string &err, CUdeviceptr to = 0, const std::vector<uint64_t> &end = {256, 256, 512}){
        zarr Z(path);
        Z.set_chunkInfo(zero, end);
        std::vector<GpuRegion> regions{{&Z, zero, end, (void*)(uintptr_t)(to ? to : out)}};
        err.clear();
        return gpuReadZarr(regions, false, nullptr, 4, err, false, s);
    };
    auto right = [&](){
        std::vector<uint16_t> back(elems);
        ck(A->cuMemcpyDtoHAsync(back.data(), out, bytes, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        return back == data;
    };
    auto clearOut = [&](){
        ck(A->cuMemsetD8Async(out, 0x5a, bytes, nullptr), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    };
    auto untouched = [&](){
        std::vector<uint8_t> back(bytes);
        ck(A->cuMemcpyDtoHAsync(back.data(), out, bytes, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        for(uint8_t b : back) if(b != 0x5a) return false;
        return true;
    };
    auto write = [&](GpuZarrScratch* s, std::string &err){
        zarr Z(wpath);
        Z.set_chunkInfo(zero, shape);
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)src, zero, shape, shape, {1, 256, 65536}, 16, true, false, true, nullptr, s);
        err = r ? Z.get_errString() : "";
        return r;
    };
    auto wroteRight = [&](){
        zarr Z(wpath);
        Z.set_chunkInfo(zero, shape);
        std::vector<uint16_t> back(elems);
        if(parallelReadZarr(Z, back.data(), zero, shape, shape, 16)) return false;
        return back == data;
    };
    std::string err;
    char t[512];

    // ---- L1: no block, keep false
    {
        if(read(nullptr, err) || !right() || write(nullptr, err) || !wroteRight()){ std::printf("FAIL  warm-up: %s\n", err.c_str()); return 1; }
        theCtx = &context(A, ctx);
        gpuReleaseBuffers();
        const int64_t f0 = freeMem(), c0 = (int64_t)compBytes();
        GpuZarrScratch s;
        clearOut();
        const uint8_t r = read(&s, err);
        const bool ok = !r && right();
        // (with GDS, less what the slots' stored bytes' buffers grew: kept in every mode)
        const int64_t f1 = freeMem()+((int64_t)compBytes()-c0);
        std::snprintf(t, sizeof t, "L1 a read with no block, keep false: %s, needed %s, used %llu, free memory %s after (as before within 2 MiB)",
                      r ? err.c_str() : ok ? "the values" : "different values", mib(s.needed).c_str(), (unsigned long long)s.used, mib(f1-f0).c_str());
        check(ok && s.needed > 0 && s.used == 0 && std::llabs(f1-f0) <= (int64_t)(2*MiB), t);
        GpuZarrScratch w;
        const uint8_t rw = write(&w, err);
        const bool okw = !rw && wroteRight();
        const int64_t f2 = freeMem()+((int64_t)compBytes()-c0);
        std::snprintf(t, sizeof t, "L1 a write with no block, keep false: %s, needed %s, free memory %s after", rw ? err.c_str() : okw ? "the values" : "different values",
                      mib(w.needed).c_str(), mib(f2-f0).c_str());
        check(okw && w.needed > 0 && w.used == 0 && std::llabs(f2-f0) <= (int64_t)(2*MiB), t);
    }

    // ---- L2: warm lent calls with blocks of what they needed
    GpuZarrScratch learnR, learnW;
    read(&learnR, err);
    write(&learnW, err);
    CUdeviceptr blockR = 0, blockW = 0;
    ck(A->cuMemAlloc(&blockR, learnR.needed), "cuMemAlloc (block)");
    ck(A->cuMemAlloc(&blockW, learnW.needed), "cuMemAlloc (block)");
    auto lentR = [&](){ GpuZarrScratch s; s.base = (void*)(uintptr_t)blockR; s.bytes = learnR.needed; return s; };
    auto lentW = [&](){ GpuZarrScratch s; s.base = (void*)(uintptr_t)blockW; s.bytes = learnW.needed; return s; };
    {
        // (one each first: the slots' pinned host buffers)
        GpuZarrScratch s = lentR(), w = lentW();
        read(&s, err);
        write(&w, err);
        const int64_t f0 = freeMem();
        countTable(true);
        bool ok = true;
        uint64_t used = 0, needed = 0;
        for(int i = 0; i < 5 && ok; i++){
            GpuZarrScratch a = lentR(), b = lentW();
            clearOut();
            ok = !read(&a, err) && right() && a.used > 0 && a.needed <= a.bytes && !write(&b, err) && wroteRight() && b.used > 0 && b.needed <= b.bytes;
            used = a.used;
            needed = a.needed;
        }
        const int al = allocs, fr = frees, in = infos;
        countTable(false);
        const int64_t f1 = freeMem();
        std::snprintf(t, sizeof t, "L2 5 warm lent reads and writes (blocks of %s and %s): %s, the read used %s of it and needed %s; %d allocations, "
                      "%d frees, %d free-memory queries; free memory %s after", mib(learnR.needed).c_str(), mib(learnW.needed).c_str(),
                      ok ? "the values" : err.empty() ? "different values or sizes" : err.c_str(), mib(used).c_str(), mib(needed).c_str(), al, fr, in,
                      mib(f1-f0).c_str());
        check(ok && !al && !fr && !in && std::llabs(f1-f0) <= (int64_t)(2*MiB), t);
    }

    // ---- L3: a block too small
    {
        const int64_t f0 = freeMem();
        GpuZarrScratch s = lentR(), w = lentW();
        s.bytes /= 3;
        w.bytes /= 3;
        clearOut();
        const bool ok = !read(&s, err) && right() && s.needed > s.bytes;
        const bool okw = !write(&w, err) && wroteRight() && w.needed > w.bytes;
        const int64_t f1 = freeMem();
        std::snprintf(t, sizeof t, "L3 a block of a third of the need: read %s (needed %s of %s, used %s), write %s (needed %s of %s); free memory %s after",
                      ok ? "the values" : err.c_str(), mib(s.needed).c_str(), mib(s.bytes).c_str(), mib(s.used).c_str(), okw ? "the values" : err.c_str(),
                      mib(w.needed).c_str(), mib(w.bytes).c_str(), mib(f1-f0).c_str());
        check(ok && okw && std::llabs(f1-f0) <= (int64_t)(2*MiB), t);
    }

    // ---- L4: keep true with no block keeps what a call with no scratch keeps
    {
        gpuReleaseBuffers();
        read(nullptr, err);
        write(nullptr, err);
        const uint64_t kDev = slotBytes();
        gpuReleaseBuffers();
        GpuZarrScratch s, w;
        s.keep = w.keep = true;
        clearOut();
        const bool ok = !read(&s, err) && right() && !write(&w, err) && wroteRight();
        const uint64_t kKeep = slotBytes();
        std::snprintf(t, sizeof t, "L4 keep true, no block: %s; the slots keep %s (with no scratch: %s); needed %s and %s",
                      ok ? "the values" : err.c_str(), mib(kKeep).c_str(), mib(kDev).c_str(), mib(s.needed).c_str(), mib(w.needed).c_str());
        check(ok && kKeep == kDev && kDev > 0 && s.needed == learnR.needed && w.needed == learnW.needed, t);
    }

    // ---- L5: a small keep-true read, a lent read, the small read again
    {
        gpuReleaseBuffers();
        GpuZarrScratch s1;
        s1.keep = true;
        const bool a = !read(&s1, err, sout, small);
        const std::vector<CUdeviceptr> before = slotPointers();
        const uint64_t kBefore = slotBytes();
        GpuZarrScratch big = lentR();
        clearOut();
        const bool b = !read(&big, err) && right();
        const std::vector<CUdeviceptr> after = slotPointers();
        countTable(true);
        GpuZarrScratch s2;
        s2.keep = true;
        const bool c = !read(&s2, err, sout, small);
        const int al = allocs;
        countTable(false);
        std::snprintf(t, sizeof t, "L5 small keep-true read (needed %s, slots %s), lent read, the small read again: %s; slots' pointers %s; "
                      "%d allocations in the second small read", mib(s1.needed).c_str(), mib(kBefore).c_str(), a && b && c ? "all worked" : err.c_str(),
                      before == after ? "as they were" : "changed", al);
        check(a && b && c && before == after && kBefore > 0 && al == 0, t);
    }

    // ---- L6: a block that is not device memory of the outputs' context
    {
        bool ok = true;
        std::string said;
        void* host = nullptr;
        ck(A->cuMemHostAlloc(&host, 64*MiB, 0), "cuMemHostAlloc");
        std::vector<uint8_t> plain(64*MiB);
        for(void* hp : {host, (void*)plain.data()}){
            clearOut();
            countTable(true);
            GpuZarrScratch s;
            s.base = hp;
            s.bytes = 64*MiB;
            const uint8_t r = read(&s, err);
            const int al = allocs;
            countTable(false);
            said = err;
            ok = ok && r && err.find("GpuZarrScratch") != std::string::npos && err.find("not GPU device memory") != std::string::npos &&
                 !isGpuText(err) && al == 0 && untouched();
            GpuZarrScratch w;
            w.base = hp;
            w.bytes = 64*MiB;
            ok = ok && write(&w, err) && err.find("not GPU device memory") != std::string::npos;
        }
        A->cuMemFreeHost(host);
        std::snprintf(t, sizeof t, "L6 a block of host memory (pinned, pageable): the read fails before anything is queued (out unchanged, nothing "
                      "allocated): %s", said.c_str());
        check(ok, t);
#ifdef __linux__
        // (another context: made with the driver's cuCtxCreate, which the library's table has not)
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if(!lib) lib = dlopen("libcuda.so.1", RTLD_NOW);
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned int, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        CtxCreate create = lib ? (CtxCreate)dlsym(lib, "cuCtxCreate_v2") : nullptr;
        CtxDestroy destroy = lib ? (CtxDestroy)dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        if(create && destroy){
            CUcontext c2 = nullptr;
            ck(create(&c2, 0, dev), "cuCtxCreate");
            CUdeviceptr other = 0;
            ck(A->cuMemAlloc(&other, 64*MiB), "cuMemAlloc (another context)");
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            clearOut();
            GpuZarrScratch s;
            s.base = (void*)(uintptr_t)other;
            s.bytes = 64*MiB;
            countTable(true);
            const uint8_t r = read(&s, err);
            const int al = allocs;
            countTable(false);
            const std::string e1 = err;
            GpuZarrScratch w;
            w.base = s.base;
            w.bytes = s.bytes;
            const uint8_t rw = write(&w, err);
            const bool ok2 = r && e1.find("another CUDA context") != std::string::npos && al == 0 && untouched() && rw &&
                             err.find("another CUDA context") != std::string::npos;
            ck(A->cuCtxSetCurrent(c2), "cuCtxSetCurrent");
            A->cuMemFree(other);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(c2);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::snprintf(t, sizeof t, "L6 a block of another CUDA context: the read and the write fail before anything is queued: %s", e1.c_str());
            check(ok2, t);
        }
        else std::printf("note  L6 another context not tried: no cuCtxCreate_v2\n");
#endif
    }

    // ---- L7: 40 warm lent calls, counted at the driver
    {
        std::set<uint64_t> freeKeys, allocKeys;
        bool driverCounts = false;
#ifdef CZ_COUNT_IOCTL
        countOn = 1;
        Counts s0 = snap();
        for(int i = 0; i < 16; i++){ size_t f = 0, tt = 0; realInfo(&f, &tt); }
        const Counts dq = minus(snap(), s0);
        for(const auto &kv : dq) if(kv.second >= 16 && kv.second % 16 == 0 && kv.second <= 64) freeKeys.insert(kv.first);
        s0 = snap();
        for(int i = 0; i < 8; i++){
            CUdeviceptr p = 0;
            ck(realAlloc(&p, 64*MiB), "cuMemAlloc");
            ck(realFree(p), "cuMemFree");
        }
        const Counts da = minus(snap(), s0);
        for(const auto &kv : da) if(kv.second >= 8 && !freeKeys.count(kv.first)) allocKeys.insert(kv.first);
        driverCounts = !freeKeys.empty() && !allocKeys.empty();
        std::printf("calibration: %zu free-memory keys, %zu allocation keys\n", freeKeys.size(), allocKeys.size());
#endif
        // (warm: one of each first)
        GpuZarrScratch s = lentR(), w = lentW();
        read(&s, err);
        write(&w, err);
        countTable(true);
        const Counts c0 = snap();
        bool ok = true;
        for(int i = 0; i < 20 && ok; i++){
            GpuZarrScratch a = lentR(), b = lentW();
            ok = !read(&a, err) && !write(&b, err);
        }
        const Counts d = minus(snap(), c0);
        const int al = allocs, fr = frees, in = infos;
        countTable(false);
        ok = ok && right() && wroteRight();
        const uint64_t nFree = sumOf(d, freeKeys), nAlloc = sumOf(d, allocKeys);
        if(driverCounts){
            std::snprintf(t, sizeof t, "L7 40 warm lent calls: %s; at the driver %llu free-memory and %llu allocation control calls; in the table %d "
                          "allocations, %d frees, %d free-memory queries", ok ? "the values" : err.c_str(), (unsigned long long)nFree,
                          (unsigned long long)nAlloc, al, fr, in);
            check(ok && !nFree && !nAlloc && !al && !fr && !in, t);
        }
        else{
            std::printf("note  L7 the driver's control calls are not visible to this test: counted by the library's table only\n");
            std::snprintf(t, sizeof t, "L7 40 warm lent calls: %s; in the table %d allocations, %d frees, %d free-memory queries",
                          ok ? "the values" : err.c_str(), al, fr, in);
            check(ok && !al && !fr && !in, t);
        }
        // (and the count sees allocations: a call with no block and keep false makes and frees its buffers)
        const Counts c1 = snap();
        GpuZarrScratch nb;
        read(&nb, err);
        const uint64_t seen = sumOf(minus(snap(), c1), allocKeys);
#ifdef CZ_COUNT_IOCTL
        countOn = 0;
#endif
        if(driverCounts){
            std::snprintf(t, sizeof t, "L7 a read with no block makes its buffers: %llu allocation control calls seen", (unsigned long long)seen);
            check(seen > 0, t);
        }
    }

    // ---- L8: a lent read that times out
    {
        GpuZarrScratch s = lentR();
        const char* old = std::getenv("CPPZARR_GPU_TIMEOUT");
        const std::string was = old ? old : "";
        setEnv("CPPZARR_GPU_TIMEOUT", "0.000001");
        const uint8_t r = read(&s, err);
        setEnv("CPPZARR_GPU_TIMEOUT", was.c_str());
        const std::string e0 = err;
        const bool said = r && saysWorkMayRun(err);
        bool into = false;
        for(CUdeviceptr p : slotPointers()) into = into || (p >= blockR && p < blockR+learnR.needed);
        // (once the work has ended, which the calls before then fail at once for: the set-aside slots go back to use at
        // the next call's start)
        bool after = false;
        const auto t0 = std::chrono::steady_clock::now();
        while(!after && std::chrono::steady_clock::now()-t0 < std::chrono::seconds(20)){
            GpuZarrScratch s2 = lentR();
            clearOut();
            after = !read(&s2, err) && right();
            if(!after) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        err = e0;
        std::snprintf(t, sizeof t, "L8 a lent read with a timeout of 1 us: %s; a slot points into the block: %s; the read after the work ended: %s",
                      said ? "its work may still write into out" : (r ? e0.c_str() : "it worked"), into ? "yes" : "no",
                      after ? "the values" : "fails");
        check(said && !into && after, t);
    }

    A->cuMemFree(blockR);
    A->cuMemFree(blockW);
    A->cuMemFree(out);
    A->cuMemFree(src);
    A->cuMemFree(sout);
    fs::remove_all(path, ec);
    fs::remove_all(wpath, ec);
    std::printf("\n%d of %d lending checks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
