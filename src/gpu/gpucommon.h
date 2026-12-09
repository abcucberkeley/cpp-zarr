// What GPU reads (gpureadzarr.cpp) and GPU writes (gpuwritezarr.cpp) share: host threads, each
// CUDA context's kernels and reusable buffers, and finding the context GPU memory belongs to.
// Internal to the library (not installed).
#ifndef CPPZARR_GPUCOMMON_H
#define CPPZARR_GPUCOMMON_H
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "cudaapi.h"
#include "../gpureadzarr.h"

namespace czcuda {

// ---------------------------------------------------------------- host threads
// A pool of threads that persist between calls (so that small reads do not start threads), on
// which a call runs fn(i) for i in [0, n) with up to `width` threads, the calling one among
// them. Several calls can use it at once.
class Pool {
    struct Job {
        const std::function<void(int64_t)>* fn = nullptr;
        int64_t n = 0;
        std::atomic<int64_t> next{0}, done{0};
        int want = 0, joined = 0;
        std::mutex dm;
        std::condition_variable dcv;
        std::string error;
    };
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> jobs;
    std::vector<std::thread> threads;

    static void work(Job &j);
    void worker();
public:
    ~Pool(){ for(auto &t : threads) t.detach(); }
    // Runs fn for every i; returns the first error an fn threw, or ""
    std::string run(const int64_t n, int width, const std::function<void(int64_t)> &fn);
};
Pool& pool();

// ---------------------------------------------------------------- GPU state
// A GPU read's part's reusable buffers
struct Slot {
    bool busy = false;
    bool lost = false;               // (its GPU work may still run: its buffers are not reused until it has ended)
    // (a lost slot's work: an event recorded after it on the stream it was queued on, that stream, and whether that
    // stream synchronizes with the legacy default stream; see lostWorkBlocks)
    CUevent lostDone = nullptr;
    CUstream lostStream = nullptr;
    bool lostBlocking = true;
    uint8_t* host = nullptr;         // pinned staging: stored bytes, chunks decoded on the host, tables
    size_t hostBytes = 0;
    uint8_t* small = nullptr;        // pinned: the decompression checks' results
    CUdeviceptr comp = 0, dec = 0, work = 0, temp = 0;
    size_t compBytes = 0, decBytes = 0, workBytes = 0, tempBytes = 0;
    bool compRegistered = false;     // (comp registered with cuFile, which then reads into it directly)
};
// A GPU write's part's reusable buffers: pinned host memory for what goes to the GPU (tables and
// the current contents of chunks the write cuts) and what comes back (the compressed sizes, then
// the stored chunks); GPU memory for the chunks put together, compressed and stored
struct WriteSlot {
    bool busy = false;
    bool lost = false;               // (its GPU work may still run: its buffers are not reused until it has ended)
    CUevent lostDone = nullptr;      // (as Slot's)
    CUstream lostStream = nullptr;
    bool lostBlocking = true;
    uint8_t* hin = nullptr;
    uint8_t* hres = nullptr;
    uint8_t* hops = nullptr;
    uint8_t* hout = nullptr;
    size_t hinBytes = 0, hresBytes = 0, hopsBytes = 0, houtBytes = 0;
    CUdeviceptr din = 0, unc = 0, comp = 0, work = 0, temp = 0, dops = 0, packed = 0;
    size_t dinBytes = 0, uncBytes = 0, compBytes = 0, workBytes = 0, tempBytes = 0, dopsBytes = 0, packedBytes = 0;
};
// The kernels and reusable buffers of one CUDA context
struct Ctx {
    CUcontext ctx = nullptr;
    // A small allocation and its buffer ID: once the context is reset (MATLAB's reset(gpuDevice),
    // cudaDeviceReset) or destroyed, the allocation is gone or another's (the handle comes back
    // the same), and the kernels and buffers here went with it (see context)
    CUdeviceptr sentinel = 0;
    unsigned long long sentinelId = 0;
    bool stale = false;
    CUmodule mod = nullptr;
    CUfunction scatter32 = nullptr, scatter64 = nullptr, resolve = nullptr, fill = nullptr, check = nullptr;
    CUfunction gather32 = nullptr, gather64 = nullptr, pack = nullptr;
    int sms = 1;
    int cc = 0;                      // (its device's compute capability, major * 10 + minor)
    CUstream copyStream = nullptr;   // (GDS reads: the stored bytes' copies to the host, on their own)
    std::mutex m;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::unique_ptr<WriteSlot>> writeSlots;
};

struct Fail : std::runtime_error { using std::runtime_error::runtime_error; };

// Throws Fail (what: the driver's error) unless r is 0
void ck(const Api* a, CUresult r, const char* what);

// The context's kernels and buffers (loading its kernels the first time, and again after the
// context was reset or destroyed); c must be current
Ctx& context(const Api* a, CUcontext c);

// Frees the buffers of every context's slots that no read or write is using (gpuReleaseBuffers)
void releaseGpuBuffers(const Api* a);

// A read's or a write's slot of the context, free until it is given back (busy = false, under c.m)
Slot& takeSlot(Ctx &c);
WriteSlot& takeWriteSlot(Ctx &c);

// GPU memory of at least need bytes in p (have of them), its contents not kept
void growDevice(const Api* a, CUdeviceptr &p, size_t &have, const size_t need);

// Pinned host memory of at least need bytes in p (have of them), keeping its first keep bytes
void growPinned(const Api* a, uint8_t* &p, size_t &have, const size_t need, const size_t keep);

// The CUDA context GPU memory belongs to: the one it was allocated in, or for memory that belongs to
// none (allocated through CUDA's virtual memory API or a stream-ordered memory pool, as PyTorch's
// expandable segments and CuPy's async pool are) its device's primary context, the one the CUDA
// runtime uses
CUcontext memoryContext(const Api* a, const void* p);

// Whether p is GPU memory (device or managed)
bool isGpuMemory(const Api* a, const void* p);

// A thread with ctx current for a cuFile call, and its own context current again after it (cuFile's
// compatibility mode can leave another one, or none, current: the copies after the reads then
// failed with an invalid context)
struct CtxFor {
    const Api* a;
    CUcontext was = nullptr;
    CtxFor(const Api* api, CUcontext c) : a(api){ a->cuCtxGetCurrent(&was); a->cuCtxSetCurrent(c); }
    ~CtxFor(){ a->cuCtxSetCurrent(was); }
    CtxFor(const CtxFor&) = delete;
    CtxFor& operator=(const CtxFor&) = delete;
};

// 16-byte aligned
inline uint64_t al16(uint64_t n){ return (n+15) & ~uint64_t(15); }

// Why a GPU of compute capability cc (major * 10 + minor) cannot run cpp-zarr's GPU code: its kernels are PTX
// for compute capability 7.0 (Volta), which an older GPU cannot load
static inline std::string oldGpuText(const int cc){
    return "the NVIDIA GPU (compute capability "+std::to_string(cc/10)+"."+std::to_string(cc%10)+") is older than cpp-zarr's GPU "
           "code needs (compute capability 7.0, Volta, or newer)";
}

// What an nvCOMP status that a build which cannot run here gives (10, invalid value, or 1000, a CUDA error inside
// nvCOMP: a build for CUDA 13 gave 1000 on a Volta GPU) may mean, after "nvCOMP could not start ...ing (status n, path)";
// verb: "decompress" or "compress"
static inline std::string nvcompCannotRunHint(const int status, const char* verb){
    if(status != 10 && status != 1000) return "";
    return std::string(": that nvCOMP may not run on this GPU or with this driver (a build for CUDA 13 needs a GPU of compute "
                       "capability 7.5, Turing, or newer and a driver for CUDA 13): install the CUDA 12 build (pip install "
                       "\"cpp-zarr[gpu]\"), or set CPPZARR_NVCOMP_LIBRARY to one, or CPPZARR_NVCOMP=0 to ")+verb+" on the CPU";
}

// Whether the loaded nvCOMP runs on a GPU of compute capability cc (major * 10 + minor; 0 when not known) under this
// driver: a build of it for CUDA 13 or later (nvcompGetProperties' CUDA version) needs 7.5 (Turing) or newer, the
// oldest CUDA 13 supports (it failed on a Volta GPU, TITAN V or V100, with status 1000 at its first call), and a
// driver for that CUDA version or a later one (cuDriverGetVersion); why says so when not. (Where it does not run,
// GPU reads and writes on that GPU do without nvCOMP.) (A later CUDA version that drops Turing too would pass this
// check and fail at its first call, as an error: its floor is not known yet.)
static inline bool nvcompRunsOn(const Api* a, const int cc, std::string &why){
    if(a->nv.cudaVersion < 13000) return true;
    const int built = (int)(a->nv.cudaVersion/1000);
    const char* const hint = ": install the CUDA 12 build (pip install \"cpp-zarr[gpu]\", or set CPPZARR_NVCOMP_LIBRARY to a CUDA 12 build)";
    if(a->driverVersion > 0 && a->driverVersion/1000 < built){
        why = std::string("nvCOMP ")+a->nv.version+" (a CUDA "+std::to_string(built)+" build) needs an NVIDIA driver for CUDA "+
              std::to_string(built)+" or newer, and this one is for CUDA "+std::to_string(a->driverVersion/1000)+"."+
              std::to_string(a->driverVersion%1000/10)+hint;
        return false;
    }
    if(cc <= 0 || cc >= 75) return true;
    why = std::string("nvCOMP ")+a->nv.version+" (a CUDA "+std::to_string(built)+" build) does not run on this GPU (compute capability "+
          std::to_string(cc/10)+"."+std::to_string(cc%10)+"; it needs 7.5 or newer)"+hint;
    return false;
}

// A failure of the GPU path itself (see CPPZARR_GPU_ERROR_PREFIX): m with that prefix; and whether a message has it
static inline std::string gpuText(const std::string &m){ return CPPZARR_GPU_ERROR_PREFIX+m; }
static inline bool isGpuText(const std::string &m){ return m.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0; }

// The error of a read or write ("read", "write") whose GPU work did not finish within timeout seconds: it starts with
// "the GPU did not finish this <what> within CPPZARR_GPU_TIMEOUT (<timeout> s); its work may still write into out" (a
// write: "read the data"), the words cpp-tiff's reads and writes use, so that callers can match them
static inline std::string timeoutText(const char* what, const double timeout){
    char t[64];
    std::snprintf(t, sizeof t, "%g", timeout);
    const bool read = !std::strcmp(what, "read");
    return std::string("the GPU did not finish this ")+what+" within CPPZARR_GPU_TIMEOUT ("+t+" s); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, never to be used again; damaged data can make nvCOMP hang)";
}

// The error of a read or write whose wait for its GPU work ended in a CUDA error (cudaError) rather than the clock:
// "could not confirm that the GPU finished this <what> (<error>); its work may still write into out" (a write: "read
// the data")
static inline std::string unconfirmedText(const char* what, const std::string &cudaError){
    const bool read = !std::strcmp(what, "read");
    return std::string("could not confirm that the GPU finished this ")+what+" ("+cudaError+"); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, never to be used again)";
}

// Whether message says that a call's GPU work may still run (timeoutText, unconfirmedText)
static inline bool saysWorkMayRun(const std::string &message){
    return message.find("its work may still write into out") != std::string::npos ||
           message.find("its work may still read the data") != std::string::npos;
}

// The error a GPU read or write returns: err, after "<lostWhy>: " when the call's GPU work may still run (lostWhy
// set) and err does not say so already, with CPPZARR_GPU_ERROR_PREFIX in front when err had it or lostWhy is set
static inline std::string gpuCallError(std::string err, const std::string &lostWhy){
    bool gpu = !lostWhy.empty();
    if(isGpuText(err)){
        gpu = true;
        err.erase(0, std::strlen(CPPZARR_GPU_ERROR_PREFIX));
    }
    if(!lostWhy.empty() && !saysWorkMayRun(err)) err = lostWhy+": "+err;
    return gpu ? gpuText(err) : err;
}

// Waits for the GPU's work up to ev, failing after timeout seconds (0: no limit) with timeoutText, and with
// unconfirmedText if a query of an event fails; with after, the clock starts once after has completed (the caller's
// work queued before the call: only the call's own work is timed). what: "read" or "write". (Polled, 50 us apart.)
static inline void waitFor(const Api* a, CUevent ev, const double timeout, const char* what, CUevent after = nullptr){
    auto t0 = std::chrono::steady_clock::now();
    bool started = after == nullptr;
    int polls = 0;
    for(;;){
        const CUresult r = a->cuEventQuery(ev);
        if(r == 0) return;
        // (a CUDA error, not the clock: whether the work has ended is not known)
        if(r != 600 /* CUDA_ERROR_NOT_READY */) throw Fail(unconfirmedText(what, errorText(a, r)));
        // (the clock starts once the caller's work before the call is done: only the call's own work is timed)
        if(!started){
            const CUresult q = a->cuEventQuery(after);
            if(q == 0){ started = true; t0 = std::chrono::steady_clock::now(); }
            else if(q != 600) throw Fail(unconfirmedText(what, errorText(a, q)));
        }
        else if(timeout > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() > timeout)
            throw Fail(timeoutText(what, timeout));
        // (a short wait spins a little first, as before)
        if(++polls > 1000) std::this_thread::sleep_for(std::chrono::microseconds(50));
        else std::this_thread::yield();
    }
}

// Whether stream s is the legacy default stream (0, or CU_STREAM_LEGACY), and whether it synchronizes with it: the
// legacy and the per-thread default streams (CU_STREAM_PER_THREAD) and streams made without CU_STREAM_NON_BLOCKING
// (or whose flags cannot be read) do
static inline bool legacyStream(CUstream s){ return (uintptr_t)s <= 1; }
static inline bool blockingStream(const Api* a, CUstream s){
    if((uintptr_t)s <= 2) return true;
    unsigned int f = 0;
    if(!a->cuStreamGetFlags || a->cuStreamGetFlags(s, &f)) return true;
    return !(f & 1 /* CU_STREAM_NON_BLOCKING */);
}

// Sets a read's slot aside whose GPU work, queued on stream s, may still run: an event recorded after that work
// tells when it has ended (lostWorkBlocks). Under the context's lock.
static inline void setAsideRead(const Api* a, Slot &sl, CUstream s){
    sl.lost = true;
    sl.lostStream = s;
    sl.lostBlocking = blockingStream(a, s);
    if(sl.lostDone) return;
    if(a->cuEventCreate(&sl.lostDone, 0x2 /* CU_EVENT_DISABLE_TIMING */)) sl.lostDone = nullptr;
    else if(a->cuEventRecord(sl.lostDone, s)){
        a->cuEventDestroy(sl.lostDone);
        sl.lostDone = nullptr;
    }
}

// As setAsideRead, for a write's slot
static inline void setAsideWrite(const Api* a, WriteSlot &sl, CUstream s){
    sl.lost = true;
    sl.lostStream = s;
    sl.lostBlocking = blockingStream(a, s);
    if(sl.lostDone) return;
    if(a->cuEventCreate(&sl.lostDone, 0x2 /* CU_EVENT_DISABLE_TIMING */)) sl.lostDone = nullptr;
    else if(a->cuEventRecord(sl.lostDone, s)){
        a->cuEventDestroy(sl.lostDone);
        sl.lostDone = nullptr;
    }
}

// The error of a call that lostWorkBlocks stops
static inline std::string lostWorkText(){
    return "GPU work of an earlier cpp-zarr read or write on this GPU, set aside after it did not finish within "
           "CPPZARR_GPU_TIMEOUT or its end could not be confirmed, has not finished, and this call's work would wait "
           "behind it on its stream (the GPU may be stuck): GPU reads and writes on that stream cannot run until that "
           "work ends (a call on a stream made with CU_STREAM_NON_BLOCKING can)";
}

// At the start of a read or write on stream s, before anything is queued: the context's set-aside slots whose work
// has ended are given back; true when work that is still running would hold this call's work back: on the same
// stream, or where one of the two streams is the legacy default stream and the other synchronizes with it. (Work
// queued on a stream after lost work that never ends would wait for it with no limit: the clock of a call starts
// once the work before it on its stream is done.) Slots without an event (its record failed) stay aside.
template <typename S>
static inline bool lostWorkOf(const Api* a, S &sl, CUstream s, bool &blocked){
    if(!sl.lost || !sl.lostDone) return false;
    if(a->cuEventQuery(sl.lostDone) == 0){
        a->cuEventDestroy(sl.lostDone);
        sl.lostDone = nullptr;
        sl.lost = false;
        sl.busy = false;
        return false;
    }
    if(sl.lostStream == s || (legacyStream(s) && sl.lostBlocking) || (legacyStream(sl.lostStream) && blockingStream(a, s))) blocked = true;
    return true;
}
static inline bool lostWorkBlocks(const Api* a, Ctx &c, CUstream s){
    std::lock_guard<std::mutex> g(c.m);
    bool blocked = false;
    for(auto &sl : c.slots) lostWorkOf(a, *sl, s, blocked);
    for(auto &sl : c.writeSlots) lostWorkOf(a, *sl, s, blocked);
    return blocked;
}

// The seconds a GPU read or write waits for its own GPU work before it fails: CPPZARR_GPU_TIMEOUT (0: no limit), or
// dflt when it is not set or not a number of 0 or more (said once in a process on stderr)
static inline double gpuTimeout(const Api* a, const double dflt){
    const char* e = std::getenv("CPPZARR_GPU_TIMEOUT");
    if(!e || !*e) return dflt;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    if(end == e || *end || !(v >= 0) || v > 1e9){
        if(!a->timeoutWarned.exchange(true)) std::fprintf(stderr, "cpp-zarr: CPPZARR_GPU_TIMEOUT=\"%s\" is not a number of seconds of 0 (no limit) or more: %.0f s is used\n", e, dflt);
        return dflt;
    }
    return v;
}

// Whether an environment variable is set to a number other than 0 (CPPZARR_GPU_STRICT=1)
static inline bool envOn(const char* name){
    const char* e = std::getenv(name);
    return e && *e && std::atoi(e) != 0;
}

}  // namespace czcuda
#endif
