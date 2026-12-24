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
//   G1-G5 least, the smallest block worth lending (G5: G1 to G4 for a read): G1 a one-part write (one chunk read) with
//      no block: least equals needed; G2 a write in 4 parts of 16 MB (the read in parts of 8 MB) at ease: least < needed
//      <= 2 least - 8 KiB; G3 the same lent a block of exactly least with a quarter of a part free beside it: right, the
//      block used, no GPU allocation; G4 no block with 0.85 of least free, or an eighth of the way from least to a
//      one-chunk part's need when that is more (its first part cut): least within 5% of G2's. Without nvCOMP a write's
//      slabs are one planned set: least is needed in G2, and in G4 the slabs are halved. G6 (GpuZarrScratch's tight):
//      false in G2, true in G4 and in a call that then fails with nothing free, false again at ease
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
//   L9 the turn and the entry gate are a context's (one GPU, two contexts, as two GPUs would have): in a second context,
//      a read under way for 2 s (its stream behind a spinning kernel) and a read short of GPU memory (4 MiB free) that
//      waits for its turn; meanwhile a warm read in the first context does not wait at its gate (under 0.3 s), and the
//      starved read gets its turn once the first read in its context ends, frees that context's idle buffers and works
//   L10 the entry gate's limit with CPPZARR_GPU_TIMEOUT=0 (gateSeconds without a GPU, then): a read under way for 40 s, a
//      64 MiB read short of memory (4 MiB free) waiting for its turn beside it, and a warm small read that comes to the gate
//      meanwhile: it goes on after 30 s, and the starved read works. The scene is waited for (the held read counted as
//      under way, then the gate up, each within 20 s); a scene that does not form fails as such, not as a check of the gate.
//      CZ_LEND_ONLY=L10 (a list) runs only those checks after L1's warm-up
//   L11 the same scene with a 2 s read: a capture begun (relaxed) on the third read's stream while it waits at the gate:
//      the read is refused with the capture error, and the capture ends valid and replays right
//   L12 the ladder gap, as cpp-tiff's gpuMemTest C7: a read, and then a write, whose slots hold an earlier call's buffers
//      (parts of 256 MB), short of memory beside another call held on its stream by cuLaunchHostFunc, which is let go at 6
//      times after it began, for a part of two chunks (512 MiB for the read, 384 for the write) that it must cut to one,
//      with the free memory set from the measured need: no more than the call's own buffers freed would leave; right in 6
//      of 6 timings. It passes without the fix too: on an A100 the timings did not reproduce the failure the sibling
//      library cpp-tiff saw on a TITAN V (its first form here was sized below the part's need and failed with the fix as
//      well); it checks that the calls work with it. The write's events: as many destroyed as made in each call (a write
//      that plans its parts again after its turn let two leak)
//   S1 (no GPU, a stand-in driver table) a call's setup short of GPU memory (setupWithRoom, a stand-in cuStreamCreate):
//      out of memory once, alone: room made (the call's own and the idle slots' GPU buffers freed), the setup done; beside
//      another call: it waits for that call's end first; out of memory twice: the sized error ("... (N MiB of GPU memory
//      free, for its setup): ..."), noMemory set; another error: thrown as it is, not tried again
//   S1b the same out of memory twice in a call that passed lent memory (scratched): the error ends with the setup's
//      give-back words; a second such call in the same context within the second: none (at most once a second)
//   S2 a read whose setup gets no pinned host memory (its check buffer's cuMemHostAlloc refused through the driver table):
//      the error names pinned host memory, not GPU memory
//   L13 4 reads at once without nvCOMP (CPPZARR_NVCOMP=0) with about 21 MiB free, each run a process of its own (slots
//      keep their streams for the life of a process), 12 runs: no "cuStreamCreate: out of memory" or other setup error;
//      the reads right or failed with the sized error (CZ_L13_FREE_MB changes the free memory). It passes without the
//      setup ladder too: on an A100 cuStreamCreate did not run out of memory before a part's buffers did (the sibling
//      library cpp-tiff saw it on a TITAN V); it checks that nothing fails with the ladder
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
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
// (the library's events made and destroyed, counted through its table: on for a check, see L12)
std::atomic<long> evMade{0}, evGone{0};
std::thread::id evThread;   // (only the events of calls on this thread: other calls under way meanwhile make and end theirs)
CUresult (*realEventCreate)(CUevent*, unsigned int) = nullptr;
CUresult (*realEventDestroy)(CUevent) = nullptr;
void countEvents(const bool on){
    Api* t = const_cast<Api*>(A);
    if(on){
        if(!realEventCreate){ realEventCreate = t->cuEventCreate; realEventDestroy = t->cuEventDestroy; }
        evThread = std::this_thread::get_id();
        t->cuEventCreate = [](CUevent* e, unsigned int f){
            const CUresult r = realEventCreate(e, f);
            if(!r && std::this_thread::get_id() == evThread) evMade++;
            return r;
        };
        t->cuEventDestroy = [](CUevent e){ if(std::this_thread::get_id() == evThread) evGone++; return realEventDestroy(e); };
    }
    else if(realEventCreate){
        t->cuEventCreate = realEventCreate;
        t->cuEventDestroy = realEventDestroy;
    }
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

// S1: setupWithRoom with a stand-in driver table
int setupUnit(){
    static std::string log;
    static std::vector<CUresult> answers;
    static Api t{};
    t.cuMemFree = +[](CUdeviceptr) -> CUresult { log += 'f'; return 0; };
    t.cuMemFreeHost = +[](void*) -> CUresult { log += 'h'; return 0; };
    t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)3 << 20; *tot = (size_t)1 << 30; return 0; };
    t.cuGetErrorString = +[](CUresult, const char** s) -> CUresult { *s = "a stand-in error"; return 0; };
    t.cuStreamCreate = +[](CUstream* s, unsigned int) -> CUresult {
        const CUresult r = answers.empty() ? (CUresult)0 : answers.front();
        if(!answers.empty()) answers.erase(answers.begin());
        log += r ? 'X' : 'S';
        if(!r) *s = (CUstream)(uintptr_t)0x4321;
        return r;
    };
    auto run = [&](std::vector<CUresult> a, const bool otherCall, std::string &err, bool &noMemory, double &secs){
        Ctx c;
        c.slots.emplace_back(new Slot());
        c.slots.back()->comp = 0x100; c.slots.back()->compBytes = 1;   // (an idle slot's GPU buffer)
        Slot own;
        own.busy = true;
        own.dec = 0x200; own.decBytes = 1;
        answers = a;
        log.clear();
        err.clear();
        noMemory = false;
        bool freedIdle = false;
        std::vector<uint64_t> dev, host;
        CtxCall self; self.enter(c);
        std::thread other;
        std::atomic<bool> started{false};
        if(otherCall) other = std::thread([&](){ CtxCall cf; cf.enter(c); started = true; std::this_thread::sleep_for(std::chrono::milliseconds(60)); });
        while(otherCall && !started.load()) std::this_thread::yield();
        RoomTurn turn(&t);
        const auto t0 = std::chrono::steady_clock::now();
        try{
            setupWithRoom(&t, c, [&](){ CUstream s = nullptr; ckSetup(&t, t.cuStreamCreate(&s, 1), "cuStreamCreate"); },
                          [&](std::vector<uint64_t> &d){ dropDevice(own, d); }, turn, 5, "read", false, dev, host, freedIdle, noMemory);
        }
        catch(const std::exception &e){ err = e.what(); }
        secs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        if(other.joinable()) other.join();
        return !c.slots.back()->comp && !own.dec;
    };
    std::string err;
    bool noMemory = false;
    double secs = 0;
    const bool freed1 = run({(CUresult)2}, false, err, noMemory, secs);
    check(err.empty() && log.find('X') == 0 && log.rfind('S') == log.size()-1 && log.find('f') != std::string::npos && log.find('f') < log.find('S') &&
          freed1 && !noMemory, "S1 a setup out of memory once, alone: room made (the call's and the idle slots' GPU buffers freed), then the setup tried "
          "again and done ("+log+")");
    const bool freed2 = run({(CUresult)2}, true, err, noMemory, secs);
    check(err.empty() && log.rfind('S') == log.size()-1 && secs >= 0.04 && freed2 && !noMemory,
          "S1 the same beside another call: it waits for that call's end ("+std::to_string(secs)+" s), frees, and the setup is done ("+log+")");
    run({(CUresult)2, (CUresult)2}, false, err, noMemory, secs);
    check(log.size() >= 2 && log.front() == 'X' && log.back() == 'X' && noMemory &&
          err.find("Not enough GPU memory for this read (3 MiB of GPU memory free, for its setup): cpp-zarr freed its own kept GPU buffers first") != std::string::npos,
          "S1 out of memory twice: the sized error, noMemory set: \""+err.substr(0, 120)+"...\" ("+log+")");
    run({(CUresult)1}, false, err, noMemory, secs);
    check(log == "X" && !noMemory && err.find("cuStreamCreate") != std::string::npos && err.find("Not enough") == std::string::npos,
          "S1 another error of the setup is thrown as it is, not tried again: \""+err+"\"");
    // S1b: a call that passed lent memory, its setup out of memory twice: the setup's words, once a second in its context
    {
        const std::string setupWords = "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to "
                                       "the device and calls once more (asked at most once a second for this GPU)";
        Ctx c;
        auto lentSetup = [&](){
            answers = {(CUresult)2, (CUresult)2};
            log.clear();
            bool freedIdle = false, nm = false;
            std::vector<uint64_t> dev, host;
            CtxCall self; self.enter(c);
            RoomTurn turn(&t);
            std::string e;
            try{
                setupWithRoom(&t, c, [&](){ CUstream s = nullptr; ckSetup(&t, t.cuStreamCreate(&s, 1), "cuStreamCreate"); },
                              [&](std::vector<uint64_t>&){}, turn, 5, "read", false, dev, host, freedIdle, nm, true, 0, true);
            }
            catch(const std::exception &x){ e = x.what(); }
            return e;
        };
        const std::string e1 = lentSetup(), e2 = lentSetup();
        const bool ends = e1.size() > setupWords.size() && e1.compare(e1.size()-setupWords.size(), setupWords.size(), setupWords) == 0;
        check(ends && e1.find("Not enough GPU memory for this read (3 MiB of GPU memory free, for its setup)") != std::string::npos &&
              e2.find("Not enough GPU memory for this read") != std::string::npos && e2.find("gives that back") == std::string::npos,
              "S1b a lent call's setup out of memory twice: the setup's give-back words ("+std::to_string(ends)+"), a second within the second none: ..."+
              e1.substr(e1.size() > 100 ? e1.size()-100 : 0));
    }
    return 0;
}

#ifdef __linux__
// L13's child (gpuLendTest --setup-once <dir>, CPPZARR_NVCOMP=0): a read at ease, its buffers released (the slots it made
// keep their streams), the device filled to CZ_L13_FREE_MB (21) MiB free, then 4 reads at once, each of its own array of
// one chunk, so that new slots and their streams are made short of memory; prints a line for each read
int setupOnce(const std::string &dir){
    std::string why;
    if(!gpuReadAvailable(why)){ std::printf("SKIP %s\n", why.c_str()); return 0; }
    A = api(&why);
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    const std::vector<uint64_t> sh = {128, 128, 64}, zero = {0, 0, 0};
    const uint64_t el = 128*128*64;
    std::vector<uint16_t> v(el);
    for(uint64_t i = 0; i < el; i++) v[i] = (uint16_t)(i % 3001);
    std::vector<std::string> paths;
    std::error_code ec;
    for(int k = 0; k < 4; k++){
        paths.push_back(dir+"/setup_"+std::to_string(getpid())+"_"+std::to_string(k)+".zarr");
        fs::remove_all(paths.back(), ec);
        zarr Z(paths.back(), {128, 128, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Z.write_zarray();
        Z.set_chunkInfo(zero, sh);
        if(parallelWriteZarr(Z, v.data(), zero, sh, sh, 16, false, false, false)){ std::printf("SETUP-ERROR the arrays\n"); return 1; }
    }
    std::vector<CUdeviceptr> outs(4);
    for(auto &o : outs) ck(A->cuMemAlloc(&o, el*2), "cuMemAlloc");
    auto readOne = [&](int k, std::string &e){
        zarr Z(paths[k]);
        Z.set_chunkInfo(zero, sh);
        std::vector<GpuRegion> regions{{&Z, zero, sh, (void*)(uintptr_t)outs[k]}};
        return gpuReadZarr(regions, false, nullptr, 2, e);
    };
    std::string e0;
    if(readOne(0, e0)){ std::printf("SETUP-ERROR the read at ease: %s\n", e0.c_str()); return 1; }
    gpuReleaseBuffers();
    const uint64_t leave = std::strtoull(std::getenv("CZ_L13_FREE_MB") ? std::getenv("CZ_L13_FREE_MB") : "21", nullptr, 10)*MiB;
    std::vector<CUdeviceptr> fill;
    for(uint64_t step = uint64_t(1) << 30; step >= MiB; ){
        size_t f = 0, tt = 0;
        A->cuMemGetInfo(&f, &tt);
        CUdeviceptr q = 0;
        if(f < leave+step || A->cuMemAlloc(&q, step)){ step /= 2; continue; }
        fill.push_back(q);
    }
    size_t f0 = 0, tt = 0;
    A->cuMemGetInfo(&f0, &tt);
    std::vector<std::string> errs(4);
    std::vector<uint8_t> rs(4, 1);
    std::vector<std::thread> th;
    for(int k = 0; k < 4; k++) th.emplace_back([&, k]{ ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent"); rs[k] = readOne(k, errs[k]); });
    for(auto &x : th) x.join();
    for(CUdeviceptr q : fill) A->cuMemFree(q);
    for(int k = 0; k < 4; k++){
        bool right = false;
        if(!rs[k]){
            std::vector<uint16_t> back(el);
            ck(A->cuMemcpyDtoHAsync(back.data(), outs[k], el*2, nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            right = back == v;
        }
        std::printf("SETUP %d free=%llu %s %s\n", k, (unsigned long long)(f0 >> 20), rs[k] ? "FAILED" : right ? "RIGHT" : "WRONG", errs[k].substr(0, 300).c_str());
        fs::remove_all(paths[k], ec);
    }
    return 0;
}
#endif

int main(int argc, char** argv){
#ifdef __linux__
    if(argc > 2 && std::string(argv[1]) == "--setup-once") return setupOnce(argv[2]);
#endif
    setupUnit();
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
    if(!gpuReadAvailable(why)){
        std::printf("GPU lending tests skipped: %s\n", why.c_str());
        std::printf("\n%d of %d lending checks passed\n", total-failures, total);
        return failures ? 1 : 0;
    }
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
    // (CZ_LEND_ONLY=L9,L10,...: only those checks after L1, which warms up: for repeating one)
    const char* onlyEnv = std::getenv("CZ_LEND_ONLY");
    auto want = [&](const char* name){
        if(!onlyEnv || !*onlyEnv) return true;
        const std::string all = std::string(",")+onlyEnv+",";
        return all.find(std::string(",")+name+",") != std::string::npos;
    };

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
    if(want("L2"))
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
    if(want("L3"))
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

    // ---- G1-G5: least, the smallest block worth lending a call (one part at its planned size, laid out)
    if(want("G"))
    {
        // (the device filled to leave bytes free, in blocks of the driver's own; freed by the caller)
        auto fillTo = [&](const uint64_t leave){
            std::vector<CUdeviceptr> fill;
            for(uint64_t step = uint64_t(1) << 30; step >= 2*MiB; ){
                CUdeviceptr q = 0;
                if((uint64_t)freeMem() < leave+step || realAlloc(&q, step)){ step /= 2; continue; }
                fill.push_back(q);
            }
            return fill;
        };
        auto unfill = [&](std::vector<CUdeviceptr> &fill){ for(CUdeviceptr q : fill) realFree(q); fill.clear(); };
        // (without nvCOMP a write compresses on the CPU and its GPU buffers are its slabs', one set planned as one part:
        // its least is its need)
        std::string nvv, nvwhy;
        const bool nv = gpuZarrNvcompVersion(nvv, nvwhy);
        for(const bool w : {true, false}){
            const char* what = w ? "write" : "read";
            gpuReleaseBuffers();
            // G1: one part (a write of the default parts, 256 MB: one; a read of one chunk), no block: least is needed
            GpuZarrScratch g1;
            clearOut();
            const bool ok1 = w ? !write(&g1, err) && wroteRight() : !read(&g1, err, sout, small);
            std::snprintf(t, sizeof t, "G1 a one-part %s, no block: %s, least %s, needed %s", what, ok1 ? "right" : err.c_str(),
                          mib(g1.least).c_str(), mib(g1.needed).c_str());
            check(ok1 && g1.least > 0 && g1.least == g1.needed, t);
            // G2: several parts (writes of 16 MB parts: 4; reads of 8 MB of stored bytes), at ease, no block: least is one
            // part's need with the alignment's room, needed two in flight: least < needed <= 2 least - 8192 (a write
            // without nvCOMP, its slabs: least is needed)
            const bool slabs = w && !nv;
            if(w) setEnv("CPPZARR_GPU_WRITE_PART_MB", "16");
            gpuReleaseBuffers();
            GpuZarrScratch g2;
            clearOut();
            const bool ok2 = w ? !write(&g2, err) && wroteRight() : !read(&g2, err) && right();
            std::snprintf(t, sizeof t, "G2 a %s in parts, at ease, no block: %s, least %s, needed %s (%.3f times least)", what,
                          ok2 ? "right" : err.c_str(), mib(g2.least).c_str(), mib(g2.needed).c_str(), g2.least ? (double)g2.needed/(double)g2.least : 0.0);
            check(ok2 && !g2.tight && g2.least > 8192 && (slabs ? g2.least == g2.needed : g2.least < g2.needed && g2.needed <= 2*g2.least-8192), t);
            // G3: the same with a block of exactly least bytes, the device filled to a quarter of a part beside it (no part
            // can be made beside the block): right, the block used, and no GPU allocation (no buffers of its own for a part)
            {
                gpuReleaseBuffers();
                CUdeviceptr blk = 0;
                ck(realAlloc(&blk, g2.least), "cuMemAlloc (block of least)");
                std::vector<CUdeviceptr> fill = fillTo(g2.least/4);
                const int64_t f0 = freeMem();
                GpuZarrScratch g3;
                g3.base = (void*)(uintptr_t)blk;
                g3.bytes = g2.least;
                clearOut();
                countTable(true);
                const uint8_t r3 = w ? write(&g3, err) : read(&g3, err);
                const int al = allocs;
                countTable(false);
                unfill(fill);
                realFree(blk);
                const bool ok3 = !r3 && (w ? wroteRight() : right());
                std::snprintf(t, sizeof t, "G3 the %s lent a block of least (%s) with %s free beside it: %s, used %s, needed %s, %d GPU allocations",
                              what, mib(g2.least).c_str(), mib(f0).c_str(), r3 ? err.c_str() : ok3 ? "right" : "different values",
                              mib(g3.used).c_str(), mib(g3.needed).c_str(), al);
                check(ok3 && g3.used > 0 && g3.used <= g3.bytes && al == 0, t);
            }
            // G4: no block, the device filled below one part, so that its first part is cut: least is still the planned
            // part's (within 5% of G2's: its first part's, where G2's is the most of all its parts), not the cut one's. The
            // level: 0.85 of least, or an eighth of the way from least down to the need of a part of one chunk when that is
            // more (a write with nvCOMP: its zstd compressor's work memory makes a one-chunk part need most of a 32-chunk
            // one's)
            {
                // (a write without nvCOMP: its slabs, halved when short, which are not planned and do not count)
                uint64_t one = slabs ? 0 : g1.least;
                if(w && !slabs){
                    setEnv("CPPZARR_GPU_WRITE_PART_MB", "0.5");
                    gpuReleaseBuffers();
                    GpuZarrScratch g0;
                    if(!write(&g0, err)) one = g0.least;
                    setEnv("CPPZARR_GPU_WRITE_PART_MB", "16");
                }
                // (an eighth of the way below least, not halfway: on an A100 a write's one-chunk part took up to 32 MiB
                // more than its own figure in every other process (halfway left 28 MiB: 5 of 10 runs short by 4 MiB))
                const uint64_t level = std::max<uint64_t>(g2.least*85/100, g2.least-(g2.least-std::min(one, g2.least))/8);
                gpuReleaseBuffers();
                std::vector<CUdeviceptr> fill = fillTo(level);
                const int64_t f0 = freeMem();
                GpuZarrScratch g4;
                clearOut();
                const uint8_t r4 = w ? write(&g4, err) : read(&g4, err);
                const bool tight4 = g4.tight;
                unfill(fill);
                const bool ok4 = !r4 && (w ? wroteRight() : right());
                const double ratio = g2.least ? (double)g4.least/(double)g2.least : 0.0;
                std::snprintf(t, sizeof t, "G4 the %s with %s free, below one part (%s; one chunk's part %s), no block: %s, least %s (%.3f times G2's), "
                              "needed %s", what, mib(f0).c_str(), mib(g2.least).c_str(), mib(one).c_str(), r4 ? err.c_str() : ok4 ? "right" : "different values",
                              mib(g4.least).c_str(), ratio, mib(g4.needed).c_str());
                check(ok4 && (uint64_t)f0 < g2.least && one < g2.least && ratio >= 0.95 && ratio <= 1.0, t);
                // G6: that call said tight (it cut its first part); one that lacks the memory for its smallest part says so
                // too, with its error (a write without nvCOMP halves its slabs down to one plane, and works in what is
                // left: right, and tight); and the same scratch at ease after them says it did not
                fill = fillTo(0);
                const int64_t f5 = freeMem();
                std::string e5;
                const uint8_t r5 = w ? write(&g4, e5) : read(&g4, e5);
                const bool tight5 = g4.tight;
                unfill(fill);
                const bool said5 = r5 ? e5.find("Not enough GPU memory") != std::string::npos : slabs && wroteRight();
                clearOut();
                const bool ok6 = w ? !write(&g4, err) && wroteRight() : !read(&g4, err) && right();
                std::snprintf(t, sizeof t, "G6 the %s cut to the free memory: tight %d; with %s free: tight %d, %s; at ease again: tight %d, %s", what,
                              (int)tight4, mib(f5).c_str(), (int)tight5, r5 ? e5.substr(0, 60).c_str() : "worked", (int)g4.tight, ok6 ? "right" : err.c_str());
                check(tight4 && said5 && tight5 && ok6 && !g4.tight, t);
            }
            if(w) setEnv("CPPZARR_GPU_WRITE_PART_MB", "");
        }
    }

    // ---- L4: keep true with no block keeps what a call with no scratch keeps
    if(want("L4"))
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
    if(want("L5"))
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
    if(want("L6"))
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
    if(want("L7"))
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
    if(want("L8"))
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

    // ---- L9: the turn and the gate are a context's
#ifdef __linux__
    if(want("L9"))
    {
        void* lib = dlopen("libcuda.so.1", RTLD_NOW);
        typedef CUresult (*CtxCreate)(CUcontext*, unsigned int, CUdevice);
        typedef CUresult (*CtxDestroy)(CUcontext);
        CtxCreate create = lib ? (CtxCreate)dlsym(lib, "cuCtxCreate_v2") : nullptr;
        CtxDestroy destroy = lib ? (CtxDestroy)dlsym(lib, "cuCtxDestroy_v2") : nullptr;
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry cz_lend_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        if(create && destroy){
            gpuReleaseBuffers();
            CUcontext c2 = nullptr;
            ck(create(&c2, 0, dev), "cuCtxCreate");
            CUmodule mod = nullptr;
            CUfunction spin = nullptr;
            CUstream sB = nullptr;
            ck(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
            ck(A->cuModuleGetFunction(&spin, mod, "cz_lend_spin"), "cuModuleGetFunction");
            ck(A->cuStreamCreate(&sB, 1), "cuStreamCreate");
            CUdeviceptr outB = 0, srcB = 0, soutB = 0, soutB2 = 0;
            ck(A->cuMemAlloc(&outB, bytes), "cuMemAlloc");
            ck(A->cuMemAlloc(&srcB, bytes), "cuMemAlloc");
            ck(A->cuMemAlloc(&soutB, 64*64*64*2), "cuMemAlloc");
            ck(A->cuMemAlloc(&soutB2, 64*64*64*2), "cuMemAlloc");
            ck(A->cuMemcpyHtoDAsync(srcB, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            auto readIn = [&](CUdeviceptr to, const std::vector<uint64_t> &end, CUstream st, std::string &e){
                zarr Z(path);
                Z.set_chunkInfo(zero, end);
                std::vector<GpuRegion> regions{{&Z, zero, end, (void*)(uintptr_t)to}};
                return gpuReadZarr(regions, false, st, 2, e);
            };
            std::string e1, e2, e3;
            // (warm: the second context's small reads and a write's buffers kept there, idle; the first context's small read)
            bool warm = !readIn(soutB, small, sB, e1) && !readIn(soutB2, small, nullptr, e1);
            {
                zarr Z(wpath);
                Z.set_chunkInfo(zero, shape);
                warm = warm && !gpuWriteZarr(Z, (const void*)(uintptr_t)srcB, zero, shape, shape, {1, 256, 65536}, 16, true, false, true, nullptr);
            }
            ck(A->cuStreamSynchronize(sB), "cuStreamSynchronize");
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            warm = warm && !readIn(sout, small, nullptr, e1);
            std::vector<CUdeviceptr> fill;
            for(uint64_t step = uint64_t(1) << 30; step >= 2*MiB; ){
                CUdeviceptr q = 0;
                if((uint64_t)freeMem() < 4*MiB+step || realAlloc(&q, step)){ step /= 2; continue; }
                fill.push_back(q);
            }
            // (in the second context: a read under way for 2 s, then the starved read)
            ck(A->cuCtxSetCurrent(c2), "cuCtxSetCurrent");
            uint64_t ns = 2000000000ull;
            void* args[] = {&ns};
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, sB, args, nullptr), "cuLaunchKernel (spin)");
            uint8_t r1 = 1, r2 = 1, r3 = 1;
            double t2 = 0, t3 = 0;
            std::thread held([&]{ ck(A->cuCtxSetCurrent(c2), "cuCtxSetCurrent"); r1 = readIn(soutB, small, sB, e1); });
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            std::thread starved([&]{
                ck(A->cuCtxSetCurrent(c2), "cuCtxSetCurrent");
                const auto t0 = std::chrono::steady_clock::now();
                r2 = readIn(outB, shape, nullptr, e2);
                t2 = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            {
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                const auto t0 = std::chrono::steady_clock::now();
                r3 = readIn(sout, small, nullptr, e3);
                t3 = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            }
            held.join();
            starved.join();
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            for(CUdeviceptr q : fill) realFree(q);
            ck(A->cuCtxSetCurrent(c2), "cuCtxSetCurrent");
            std::vector<uint16_t> back(elems);
            ck(A->cuMemcpyDtoHAsync(back.data(), outB, bytes, nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            const bool right = back == data;
            gpuReleaseBuffers();
            for(CUdeviceptr q : {outB, srcB, soutB, soutB2}) A->cuMemFree(q);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            destroy(c2);
            ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
            std::snprintf(t, sizeof t, "L9 a warm read in the first context while a read in the second waits for its turn: %.3f s (%s); the "
                          "starved read in the second context %.2f s (%s), the read held under way there %s",
                          t3, r3 ? e3.c_str() : "worked", t2, r2 ? e2.substr(0, 120).c_str() : right ? "the values" : "different values",
                          r1 ? e1.c_str() : "worked");
            check(warm && !r1 && !r2 && right && !r3 && t3 < 0.3 && t2 > 1.0, t);
        }
        else std::printf("note  L9 not tried: no cuCtxCreate_v2\n");
    }
#endif

    // ---- L10-L12: the entry gate's limit, a capture begun during a gate wait, the ladder gap (one context: the primary)
#ifdef __linux__
    {
        void* drv = dlopen("libcuda.so.1", RTLD_NOW);
        typedef CUresult (*LaunchHostFunc)(CUstream, void (*)(void*), void*);
        const LaunchHostFunc launchHost = drv ? (LaunchHostFunc)dlsym(drv, "cuLaunchHostFunc") : nullptr;
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry cz_gate_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ck(A->cuModuleGetFunction(&spin, mod, "cz_gate_spin"), "cuModuleGetFunction");
        CUstream sB = nullptr, s3 = nullptr;
        ck(A->cuStreamCreate(&sB, 1), "cuStreamCreate");
        ck(A->cuStreamCreate(&s3, 1), "cuStreamCreate");
        const int nSmall = 6;
        std::vector<CUdeviceptr> souts(nSmall+1);
        for(auto &o : souts) ck(A->cuMemAlloc(&o, 64*64*64*2), "cuMemAlloc");
        auto readIn = [&](CUdeviceptr to, const std::vector<uint64_t> &end, CUstream st, std::string &e){
            zarr Z(path);
            Z.set_chunkInfo(zero, end);
            std::vector<GpuRegion> regions{{&Z, zero, end, (void*)(uintptr_t)to}};
            return gpuReadZarr(regions, false, st, 2, e);
        };
        // The scene of L10 and L11: a write's buffers kept idle and nSmall small reads' slots warm, the device filled to 4 MiB
        // free; a small read held under way on sB behind a kernel spinning for ns; a 64 MiB read, short of memory beside it,
        // waits for its turn (the gate up); then gated(), a third call, comes to the gate. Returns the held and the starved
        // read's results once both have ended.
        struct Scene { uint8_t held = 1, starved = 1; std::string eh, es; bool right = false; double starvedSecs = 0; std::string diag, setup; };
        auto scene = [&](const uint64_t ns, const std::function<void()> &gated){
            Scene sc;
            gpuReleaseBuffers();
            bool warm = true;
            {
                std::vector<std::thread> th;
                std::vector<uint8_t> rs(nSmall, 1);
                for(int i = 0; i < nSmall; i++) th.emplace_back([&, i]{ ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent"); std::string e; rs[i] = readIn(souts[i], small, nullptr, e); });
                for(auto &t : th) t.join();
                for(uint8_t r : rs) warm = warm && !r;
                std::string e;
                warm = warm && !write(nullptr, e);
            }
            std::vector<CUdeviceptr> fill;
            for(uint64_t step = uint64_t(1) << 30; step >= 2*MiB; ){
                CUdeviceptr q = 0;
                if((uint64_t)freeMem() < 4*MiB+step || realAlloc(&q, step)){ step /= 2; continue; }
                fill.push_back(q);
            }
            // (the device's free memory (not synchronized) at points of the scene, the calls under way, and when the
            // held and the starved read ended)
            auto freeNow = [&](){ size_t f = 0, tt = 0; realInfo(&f, &tt); return (unsigned long long)(f >> 20); };
            const auto ts = std::chrono::steady_clock::now();
            auto since = [&](){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-ts).count(); };
            double heldEnd = -1;
            char db[400];
            std::snprintf(db, sizeof db, "free after fill %llu MiB (%zu blocks)", freeNow(), fill.size());
            sc.diag = db;
            // (out cleared before the spin starts: from then until the held read ends the test puts nothing on the legacy
            // default stream, whose work can wait behind the held read's slot stream for the whole hold (README.md))
            clearOut();
            void* args[] = {(void*)&ns};
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, sB, args, nullptr), "cuLaunchKernel (spin)");
            std::thread held([&]{ ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent"); sc.held = readIn(souts[nSmall], small, sB, sc.eh); heldEnd = since(); });
            // (the held read counted as under way before the 64 MiB read starts: until then that read, alone, frees the
            // write's idle buffers and does not run short. Waited for, not slept for: its start reads the array's metadata,
            // which on network storage (CTest's folder) can take longer than any fixed sleep)
            double heldIn = -1;
            while(since() < 20){
                if(theCtx->inFlight.load() >= 1){ heldIn = since(); break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            std::snprintf(db, sizeof db, "; the held read under way at %.3f s, free %llu MiB", heldIn, freeNow());
            sc.diag += db;
            if(heldIn < 0) sc.setup = "the held read was not under way 20 s after it began";
            std::thread starved([&]{
                ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                const auto t0 = std::chrono::steady_clock::now();
                sc.starved = read(nullptr, sc.es);
                sc.starvedSecs = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            });
            // (the 64 MiB read short of memory, waiting for its turn: the gate up. Waited for, up to 20 s)
            double upAt = -1;
            const double t1 = since();
            while(sc.setup.empty() && since() < t1+20){
                if(theCtx->roomWanted.load() > 0){ upAt = since(); break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            const bool up = upAt >= 0;
            std::snprintf(db, sizeof db, "; the gate up at %.3f s, free %llu MiB, under way %d, waiting %d", upAt, freeNow(), theCtx->inFlight.load(),
                          theCtx->waiting.load());
            sc.diag += db;
            if(sc.setup.empty() && !up) sc.setup = "the 64 MiB read did not wait for its turn within 20 s (it was not short of memory)";
            // (the third call only once the scene has formed; else the check fails as the scene's, not the gate's)
            if(sc.setup.empty()) gated();
            held.join();
            starved.join();
            std::snprintf(db, sizeof db, "; the held read ended at %.2f s, the starved read took %.2f s", heldEnd, sc.starvedSecs);
            sc.diag += db;
            for(CUdeviceptr q : fill) realFree(q);
            sc.right = right();
            if(!warm) sc.setup = "the warm-up failed"+(sc.setup.empty() ? std::string() : "; "+sc.setup);
            return sc;
        };
        // ---- L10: the gate's limit under CPPZARR_GPU_TIMEOUT=0 (no limit for a call's own GPU work): the read's default, 30 s
        if(want("L10"))
        {
            const bool noGpuCheck = gateSeconds(0, 30) == 30 && gateSeconds(5, 30) == 5 && gateSeconds(0, 30+64e6/50e6) > 31.2;
            setEnv("CPPZARR_GPU_TIMEOUT", "0");
            uint8_t r3 = 1;
            std::string e3;
            double t3 = 0;
            const Scene sc = scene(40000000000ull, [&](){
                const auto t0 = std::chrono::steady_clock::now();
                r3 = readIn(souts[0], small, s3, e3);
                t3 = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            });
            setEnv("CPPZARR_GPU_TIMEOUT", "");
            char t10[1500];
            std::snprintf(t10, sizeof t10, "L10 with CPPZARR_GPU_TIMEOUT=0 a read held at the entry gate (a 64 MiB read waiting for its turn beside a read under "
                          "way for 40 s) goes on after the gate's default 30 s: it took %.2f s (%s); the starved read %.1f s (%s), "
                          "the held read %s; gateSeconds(0, 30) is 30 (no GPU): %s [%s]", t3, r3 ? e3.substr(0, 100).c_str() : "worked", sc.starvedSecs,
                          sc.starved ? sc.es.substr(0, 100).c_str() : sc.right ? "the values" : "different values", sc.held ? sc.eh.substr(0, 100).c_str() : "worked",
                          noGpuCheck ? "yes" : "NO", sc.diag.c_str());
            if(!sc.setup.empty()) check(false, std::string("L10 its scene did not form (not a check of the gate): ")+sc.setup+" ["+sc.diag+"]");
            else check(noGpuCheck && !r3 && t3 > 29.5 && t3 < 33 && !sc.held && !sc.starved && sc.right && sc.starvedSecs > 39, t10);
        }
        // ---- L11: a capture begun on a call's stream while it waits at the gate: the call is refused with the capture error,
        // and the capture stays valid and replays
        if(want("L11"))
        {
            uint8_t r3 = 1;
            std::string e3;
            bool begun = false, ended = false, replayed = false;
            CUdeviceptr flag = 0;
            ck(A->cuMemAlloc(&flag, 4096), "cuMemAlloc");
            ck(A->cuMemsetD8Async(flag, 0, 4096, nullptr), "cuMemsetD8Async");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            const Scene sc = scene(2000000000ull, [&](){
                std::thread gated([&]{ ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent"); r3 = readIn(souts[0], small, s3, e3); });
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                begun = A->cuStreamBeginCapture && !A->cuStreamBeginCapture(s3, 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */);
                if(begun) ck(A->cuMemsetD8Async(flag, 7, 4096, s3), "cuMemsetD8Async (captured)");
                gated.join();
                void* graph = nullptr;
                ended = begun && !A->cuStreamEndCapture(s3, &graph) && graph;
                if(ended){
                    void* exec = nullptr;
                    if(!A->cuGraphInstantiate(&exec, graph, 0) && exec){
                        ck(A->cuGraphLaunch(exec, s3), "cuGraphLaunch");
                        ck(A->cuStreamSynchronize(s3), "cuStreamSynchronize");
                        uint8_t back[4096];
                        ck(A->cuMemcpyDtoHAsync(back, flag, 4096, s3), "cuMemcpyDtoHAsync");
                        ck(A->cuStreamSynchronize(s3), "cuStreamSynchronize");
                        replayed = std::all_of(back, back+4096, [](uint8_t v){ return v == 7; });
                        A->cuGraphExecDestroy(exec);
                    }
                    A->cuGraphDestroy(graph);
                }
            });
            A->cuMemFree(flag);
            std::snprintf(t, sizeof t, "L11 a capture begun on a read's stream while it waited at the entry gate: the read %s; the capture %s, %s; "
                          "the starved read %s, the held read %s", r3 ? e3.substr(0, 140).c_str() : "WORKED", begun ? "begun" : "NOT BEGUN",
                          ended ? (replayed ? "ended and replayed right" : "ended, replay WRONG") : "NOT VALID", sc.starved ? sc.es.substr(0, 100).c_str() :
                          sc.right ? "worked" : "different values", sc.held ? sc.eh.substr(0, 100).c_str() : "worked");
            if(!sc.setup.empty()) check(false, std::string("L11 its scene did not form (not a check of the capture): ")+sc.setup+" ["+sc.diag+"]");
            else check(r3 && e3.find("is being captured") != std::string::npos && begun && ended && replayed && !sc.held && !sc.starved && sc.right, t);
        }
        for(auto &o : souts) A->cuMemFree(o);
        // ---- L12: the ladder gap, as cpp-tiff's gpuMemTest C7. A read (then a write) whose slot holds an earlier call's
        // big buffers runs short beside another call, held on its stream by a host function (cuLaunchHostFunc) that the
        // test lets go at 6 times after the call began, and short again for its smallest part (one chunk) once that call
        // has ended. The free memory is set from what was measured: the smallest part needs more than is free with the
        // slot's too-small buffers freed, and no more than with all of the call's own buffers freed (half the big buffer
        // to spare). Through the commit before, a call whose first shortfall came beside the other call and whose later
        // ones came after it ended could fail "Not enough GPU memory ... freed its own kept GPU buffers first" holding them.
        if(!launchHost) std::printf("note  L12 not run: the driver has no cuLaunchHostFunc\n");
        else if(want("L12")){
            struct Gate { std::atomic<bool> open{false}, gaveUp{false}; };
            auto hold = [&](CUstream st, Gate &g){
                ck(launchHost(st, [](void* p){
                    Gate* gt = static_cast<Gate*>(p);
                    const auto t0 = std::chrono::steady_clock::now();
                    while(!gt->open.load()){
                        if(std::chrono::steady_clock::now()-t0 > std::chrono::seconds(30)){ gt->gaveUp = true; return; }
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }, &g), "cuLaunchHostFunc");
            };
            // (I: noise, chunks of 128^3, stored about as big as it is: 192 MiB for the read's warm-up, one part of 256 MB,
            // 512 MiB for the write's, two parts of 256; M: two chunks of 512 MiB (a read) or 384 MiB (a write) of data
            // that stores in about a third)
            const std::vector<uint64_t> shIr = {512, 512, 384}, shIw = {512, 512, 1024}, shMr = {2048, 512, 512}, chMr = {1024, 512, 512},
                                        shMw = {1536, 512, 512}, chMw = {768, 512, 512};
            auto elems = [](const std::vector<uint64_t> &v){ return v[0]*v[1]*v[2]; };
            const uint64_t elI = elems(shIw), elMr = elems(shMr), elMw = elems(shMw);
            const std::string pNr = dir+"/lend_ir.zarr", pNw = dir+"/lend_iw.zarr", pMr = dir+"/lend_mr.zarr", pMw = dir+"/lend_mw.zarr",
                              pX = dir+"/lend_x.zarr";
            std::vector<uint16_t> vI(elI), vM(elMr);
            for(uint64_t i = 0; i < elI; i++) vI[i] = (uint16_t)((i*2654435761u) >> 13);
            for(uint64_t i = 0; i < elMr; i++) vM[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
            bool made = true;
            auto makeArray = [&](const std::string &pp, const std::vector<uint64_t> &ch, const std::vector<uint64_t> &sh, const uint16_t* v){
                fs::remove_all(pp, ec);
                zarr Z(pp, ch, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
                Z.write_zarray();
                Z.set_chunkInfo(zero, sh);
                if(v && parallelWriteZarr(Z, const_cast<uint16_t*>(v), zero, sh, sh, 16, false, false, false)) made = false;
            };
            try{
                makeArray(pNr, {128, 128, 128}, shIr, vI.data());
                makeArray(pNw, {128, 128, 128}, shIw, nullptr);
                makeArray(pMr, chMr, shMr, vM.data());
                makeArray(pMw, chMw, shMw, nullptr);
                makeArray(pX, small, small, nullptr);
            }
            catch(...){ made = false; }
            CUdeviceptr oI = 0, oM = 0, dI = 0, dM = 0, oX = 0;
            ck(A->cuMemAlloc(&oI, elI*2), "cuMemAlloc");
            ck(A->cuMemAlloc(&oM, elMr*2), "cuMemAlloc");
            ck(A->cuMemAlloc(&dI, elI*2), "cuMemAlloc");
            ck(A->cuMemAlloc(&dM, elMr*2), "cuMemAlloc");
            ck(A->cuMemAlloc(&oX, 64*64*64*2), "cuMemAlloc");
            ck(A->cuMemcpyHtoDAsync(dI, vI.data(), elI*2, nullptr), "cuMemcpyHtoDAsync");
            ck(A->cuMemcpyHtoDAsync(dM, vM.data(), elMr*2, nullptr), "cuMemcpyHtoDAsync");
            ck(A->cuMemsetD8Async(oX, 1, 64*64*64*2, nullptr), "cuMemsetD8Async");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            CUstream s2 = nullptr;
            ck(A->cuStreamCreate(&s2, 1), "cuStreamCreate");
            auto readFile = [&](const std::string &pp, const std::vector<uint64_t> &sh, CUdeviceptr to, std::string &e, GpuZarrScratch* sc = nullptr){
                zarr Z(pp);
                Z.set_chunkInfo(zero, sh);
                std::vector<GpuRegion> regions{{&Z, zero, sh, (void*)(uintptr_t)to}};
                e.clear();
                return gpuReadZarr(regions, false, nullptr, 4, e, false, sc);
            };
            auto writeFile = [&](const std::string &pp, const std::vector<uint64_t> &sh, CUdeviceptr from, CUstream st, std::string &e,
                                 GpuZarrScratch* sc = nullptr){
                zarr Z(pp);
                Z.set_chunkInfo(zero, sh);
                const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)from, zero, sh, sh, {1, sh[0], sh[0]*sh[1]}, 16, true, false, true, st, sc);
                e = r ? Z.get_errString() : "";
                return r;
            };
            auto slotsOf = [&](const bool w){
                Ctx &cx = *theCtx;
                std::lock_guard<std::mutex> g(cx.m);
                uint64_t n = 0;
                if(w) for(auto &q : cx.writeSlots) n += q->dinBytes+q->uncBytes+q->compBytes+q->workBytes+q->tempBytes+q->dopsBytes+q->packedBytes;
                else for(auto &q : cx.slots) n += q->compBytes+q->decBytes+q->workBytes+q->tempBytes;
                return n;
            };
            auto readMRight = [&](){
                std::vector<uint16_t> back(elMr);
                ck(A->cuMemcpyDtoHAsync(back.data(), oM, elMr*2, nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                return back == vM;
            };
            auto wroteMRight = [&](){
                zarr Z(pMw);
                Z.set_chunkInfo(zero, shMw);
                std::vector<uint16_t> back(elMw);
                return !parallelReadZarr(Z, back.data(), zero, shMw, shMw, 16) && std::equal(back.begin(), back.end(), vM.begin());
            };
            // (a read's part of both chunks of M, cut to one at the least: CPPZARR_GPU_PART_MB 1.5 times a chunk's stored
            // bytes, so that a part holds two and its least (a quarter) is less than one)
            uint64_t storedMr = 0;
            for(const auto &f : fs::recursive_directory_iterator(pMr, ec)) if(f.is_regular_file(ec) && f.path().filename().string()[0] != '.') storedMr += f.file_size(ec);
            const std::string partMr = std::to_string(std::max<uint64_t>(8, (storedMr/2*3/2) >> 20));
            for(const bool writing : {false, true}){
                // (what the call's smallest part needs: a call at ease of one chunk a part, two in flight, given no block)
                gpuReleaseBuffers();
                std::string em;
                GpuZarrScratch need;
                if(writing){
                    setEnv("CPPZARR_GPU_WRITE_PART_MB", "384");
                    if(writeFile(pMw, shMw, dM, nullptr, em, &need)) made = false;
                }
                else{
                    setEnv("CPPZARR_GPU_PART_MB", "8");
                    setEnv("CPPZARR_GPU_PART_MAX_MB", "8");
                    if(readFile(pMr, shMr, oM, em, &need)) made = false;
                }
                const uint64_t partNeed = need.needed/2;
                int good = 0, evenEvents = 0;
                std::string seen;
                const double at[] = {0.005, 0.01, 0.02, 0.05, 0.1, 0.25};
                uint64_t big = 0, own = 0, other = 0, leave = 0;
                for(const double releaseAt : at){
                    gpuReleaseBuffers();
                    std::string ew, ex, e2;
                    // (the warm-up: the slots' big buffers, at ease, in parts of 256 MB; the other call warmed too, so that it
                    // needs no memory when it runs: a small write beside a read, a small read beside a write)
                    setEnv(writing ? "CPPZARR_GPU_WRITE_PART_MB" : "CPPZARR_GPU_PART_MB", "256");
                    setEnv("CPPZARR_GPU_PART_MAX_MB", "256");
                    const uint8_t w0 = writing ? writeFile(pNw, shIw, dI, nullptr, ew) : readFile(pNr, shIr, oI, ew);
                    big = slotsOf(writing);
                    own = writing ? big/2 : big;
                    other = writing ? big-own : 0;
                    const uint64_t cb = writing ? 0 : compBytes();
                    const uint8_t x0 = writing ? readIn(oX, small, s2, ex) : writeFile(pX, small, oX, s2, ex);
                    ck(A->cuStreamSynchronize(s2), "cuStreamSynchronize");
                    // (its parts: a read's of both chunks (by their stored bytes), a write's of both)
                    setEnv("CPPZARR_GPU_PART_MB", partMr.c_str());
                    setEnv("CPPZARR_GPU_PART_MAX_MB", partMr.c_str());
                    setEnv("CPPZARR_GPU_WRITE_PART_MB", "768");
                    // (free: the part's need less all the call's own buffers, and half its big stored-bytes buffer more (a
                    // read: room only once that buffer goes too), or half the other slot's less (a write: room only once that
                    // slot's buffers go))
                    const int64_t want = (int64_t)partNeed-(int64_t)own+(writing ? -(int64_t)(other/2) : (int64_t)(cb/2));
                    leave = (uint64_t)std::max<int64_t>(want, (int64_t)(16*MiB));
                    std::vector<CUdeviceptr> fill;
                    for(uint64_t step = uint64_t(1) << 30; step >= 2*MiB; ){
                        CUdeviceptr q = 0;
                        if((uint64_t)freeMem() < leave+step || realAlloc(&q, step)){ step /= 2; continue; }
                        fill.push_back(q);
                    }
                    Gate g2;
                    std::atomic<bool> in2{false};
                    uint8_t r2 = 1;
                    // (oM cleared before the other call is held: from then until it ends the test puts nothing on the legacy
                    // default stream, whose work can wait behind that call's slot stream until its hold ends (README.md))
                    ck(A->cuMemsetD8Async(oM, 0, elMr*2, nullptr), "cuMemsetD8Async");
                    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                    auto tStart = std::chrono::steady_clock::now();
                    double t2End = 0;
                    // (the driver table's event functions swapped to counting ones before the other call's thread starts,
                    // and back after it has ended: only the calling thread's events are counted)
                    countEvents(true);
                    std::thread oth([&]{
                        ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                        hold(s2, g2);
                        in2 = true;
                        r2 = writing ? readIn(oX, small, s2, e2) : writeFile(pX, small, oX, s2, e2);
                        t2End = std::chrono::duration<double>(std::chrono::steady_clock::now()-tStart).count();
                    });
                    while(!in2.load()) std::this_thread::yield();
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    tStart = std::chrono::steady_clock::now();
                    std::thread opener([&]{ std::this_thread::sleep_for(std::chrono::duration<double>(releaseAt)); g2.open = true; });
                    // (the main call's events counted: as many destroyed as made, a write's parts planned again after its
                    // turn among them)
                    evMade = 0;
                    evGone = 0;
                    // (a write strict, where nvCOMP is there: through host memory for want of GPU memory it would show nothing)
                    const char* const sw = std::getenv("CPPZARR_GPU_STRICT");
                    const std::string strictWas = sw ? sw : "";
                    std::string nvV, nvWhy;
                    if(writing && gpuZarrNvcompVersion(nvV, nvWhy)) setEnv("CPPZARR_GPU_STRICT", "1");
                    const uint8_t rm = writing ? writeFile(pMw, shMw, dM, nullptr, em) : readFile(pMr, shMr, oM, em);
                    setEnv("CPPZARR_GPU_STRICT", strictWas.c_str());
                    const long netEvents = evMade.load()-evGone.load();
                    evenEvents += netEvents == 0;
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now()-tStart).count();
                    opener.join();
                    oth.join();
                    countEvents(false);
                    for(CUdeviceptr q : fill) realFree(q);
                    setEnv("CPPZARR_GPU_PART_MB", "");
                    setEnv("CPPZARR_GPU_PART_MAX_MB", "");
                    setEnv("CPPZARR_GPU_WRITE_PART_MB", "");
                    const bool rightM = !rm && (writing ? wroteMRight() : readMRight());
                    const bool ok = made && !w0 && !x0 && !rm && rightM && !r2 && !g2.gaveUp;
                    good += ok;
                    char b[700];
                    std::snprintf(b, sizeof b, " [let go at %.3f s, ended at %.3f s; the %s %.2f s, %ld events left: %s]", releaseAt, t2End, writing ? "write" : "read", dt,
                                  netEvents,
                                  !made ? "the arrays could not be made" : w0 ? ("warm-up: "+ew).substr(0, 120).c_str() : x0 ? ("the other's warm-up: "+ex).substr(0, 120).c_str() :
                                  rm ? em.substr(0, 170).c_str() : !rightM ? "DIFFERENT values" : r2 ? ("the other call: "+e2).substr(0, 120).c_str() : g2.gaveUp ? "held 30 s" : "OK");
                    seen += b;
                }
                gpuReleaseBuffers();
                std::snprintf(t, sizeof t, "L12 a %s whose slot%s hold%s an earlier call's buffers (%s), short beside another call and again after it, a part "
                              "of one chunk needing %s (parts of %s MB), %s free: right in %d of 6 timings:", writing ? "write" : "read", writing ? "s" : "", writing ? "" : "s",
                              mib(big).c_str(), mib(partNeed).c_str(), writing ? "768" : partMr.c_str(), mib(leave).c_str(), good);
                check(good == 6 && evenEvents == 6, std::string(t)+seen);
            }
            for(CUdeviceptr q : {oI, oM, dI, dM, oX}) A->cuMemFree(q);
            for(const std::string &pp : {pNr, pNw, pMr, pMw, pX}) fs::remove_all(pp, ec);
        }
    }
#endif

    // ---- S2: a read whose setup gets no pinned host memory (cuMemHostAlloc of its 4 KiB check buffer refused through the
    // driver table): its error names pinned host memory, not GPU memory, so the Python wrapper does not run it again
    if(want("S2"))
    {
        static CUresult (*realHostAlloc)(void**, size_t, unsigned int) = nullptr;
        Api* tb = const_cast<Api*>(A);
        gpuReleaseBuffers();
        realHostAlloc = tb->cuMemHostAlloc;
        tb->cuMemHostAlloc = [](void** p, size_t n, unsigned int f) -> CUresult { return n == 4096 ? (CUresult)2 : realHostAlloc(p, n, f); };
        std::string e;
        const uint8_t r = read(nullptr, e);
        tb->cuMemHostAlloc = realHostAlloc;
        check(r && e.find("Not enough pinned host memory for this read (cuMemHostAlloc, for its setup)") != std::string::npos &&
              e.rfind("GPU: Not enough GPU memory", 0) == std::string::npos,
              "S2 a read whose setup gets no pinned host memory: \""+e.substr(0, 160)+"\"");
        gpuReleaseBuffers();
    }

    // ---- L13: setup short of memory, 12 processes of 4 reads at once without nvCOMP
#ifdef __linux__
    if(want("L13"))
    {
        int setupErrors = 0, sized = 0, right = 0, other = 0, runs = 0, reads = 0;
        std::string first;
        setEnv("CPPZARR_NVCOMP", "0");
        // (without nvCOMP on purpose: not CPPZARR_GPU_STRICT's case)
        const char* strict = std::getenv("CPPZARR_GPU_STRICT");
        const std::string strictWas = strict ? strict : "";
        setEnv("CPPZARR_GPU_STRICT", "");
        for(int run = 0; run < 12; run++){
            const std::string cmd = std::string(argv[0])+" --setup-once '"+dir+"' 2>&1";
            FILE* pf = popen(cmd.c_str(), "r");
            if(!pf) break;
            char line[1024];
            bool any = false;
            while(std::fgets(line, sizeof line, pf)){
                const std::string l(line);
                if(l.rfind("SETUP ", 0) != 0){
                    if(l.find("SETUP-ERROR") != std::string::npos && first.empty()) first = l;
                    continue;
                }
                any = true;
                reads++;
                const bool setupErr = l.find("cuStreamCreate") != std::string::npos || l.find("cuEventCreate") != std::string::npos ||
                                      l.find("cuMemHostAlloc") != std::string::npos;
                if(setupErr){ setupErrors++; if(first.empty()) first = l; }
                else if(l.find(" RIGHT ") != std::string::npos) right++;
                else if(l.find("Not enough GPU memory") != std::string::npos) sized++;
                else{ other++; if(first.empty()) first = l; }
            }
            pclose(pf);
            runs += any;
        }
        setEnv("CPPZARR_NVCOMP", "");
        setEnv("CPPZARR_GPU_STRICT", strictWas.c_str());
        std::snprintf(t, sizeof t, "L13 4 reads at once without nvCOMP with about 21 MiB free, 12 processes (%d ran): %d of %d reads right, %d failed with the "
                      "sized error, %d with a setup error (cuStreamCreate, cuEventCreate, cuMemHostAlloc), %d otherwise%s%s", runs, right, reads, sized,
                      setupErrors, other, first.empty() ? "" : "; ", first.substr(0, 300).c_str());
        check(runs == 12 && reads == 48 && setupErrors == 0 && other == 0, t);
    }
#endif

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
