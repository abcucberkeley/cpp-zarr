// What GPU reads (gpureadzarr.cpp) and GPU writes (gpuwritezarr.cpp) share: host threads, each
// CUDA context's kernels and reusable buffers, and finding the context GPU memory belongs to.
// Internal to the library (not installed).
#ifndef CPPZARR_GPUCOMMON_H
#define CPPZARR_GPUCOMMON_H
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "cudaapi.h"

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
    bool lost = false;               // (its GPU work never finished: its buffers are never reused)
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

// Whether an environment variable is set to a number other than 0 (CPPZARR_GPU_STRICT=1)
static inline bool envOn(const char* name){
    const char* e = std::getenv(name);
    return e && *e && std::atoi(e) != 0;
}

}  // namespace czcuda
#endif
