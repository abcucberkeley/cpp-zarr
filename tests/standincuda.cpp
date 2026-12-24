// A stand-in for the NVIDIA driver and for nvCOMP, for the checks of tests/gpuslots.cpp that make whole GPU reads and writes
// without a GPU (gpuSlotTest --calls; Linux). Built with the driver's own name (libcuda.so.1), so that the library's load of
// the driver finds it once the test has loaded it. GPU memory is host memory of a set size, given out in pages of 2 MiB as the
// driver does (buffers of up to 1 MiB share them). Work is queued by stream, in order, with its events and waits: copies and
// fills are made, kernels do nothing (but the one that makes nvCOMP's pointer arrays), a decompression says that it worked, a compression that each stream came to 64
// bytes. What a call asks of the driver, and when, is so seen exactly; the values are not (the GPU tests check them).
// While standinStall is on no work starts, as on a GPU that never runs it: a free then waits for ever in the driver, and here
// is counted (standinBeside) and made
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#define ZSTDWORK_NAMESPACE standin_zstdwork
#include "gpu/zstdwork.h"
#define API extern "C" __attribute__((visibility("default")))

namespace {
std::recursive_mutex m;
const size_t page = (size_t)2 << 20;
// (its tables are never destroyed: a process may end while calls of other threads use them)
std::map<uint64_t, size_t> &blocks = *new std::map<uint64_t, size_t>(), &pinned = *new std::map<uint64_t, size_t>();  // (GPU buffers and pinned host memory: their bytes, by address)
size_t device = (size_t)8 << 30, big = 0, small = 0;
uint64_t epoch = 0, handles = 0x1000;
struct Op { std::function<bool()> run; bool work; };        // (run: false while it waits for an event)
std::map<void*, std::deque<Op>> &queues = *new std::map<void*, std::deque<Op>>();
std::map<void*, std::pair<long, long>> &events = *new std::map<void*, std::pair<long, long>>();              // (recorded, reached)
bool stall = false;
long launches = 0;                              // (> 0: the launch from now that nothing is run from)
long beside = 0;
long hookIn = 0;
bool scarce = false, barred = false;            // (see standinScarceEvents; whether an event is refused now)
long noEvent = 0;                               // (events refused)
void (*hook)() = nullptr, (*stopped)() = nullptr;
thread_local void* current = nullptr;
void* const theCtx = (void*)(uintptr_t)0xC0;
typedef std::lock_guard<std::recursive_mutex> Lock;
size_t held(){ return big+(small+page-1)/page*page; }
void* handle(){ Lock g(m); return (void*)(uintptr_t)(handles += 16); }
void runAll(){
    for(bool any = true; any;){
        any = false;
        for(auto &q : queues) while(!q.second.empty() && !(stall && q.second.front().work) && q.second.front().run()){ q.second.pop_front(); any = true; }
    }
}
bool queued(){ for(auto &q : queues) if(!q.second.empty()) return true; return false; }
int push(void* s, std::function<bool()> f, bool work = true){ Lock g(m); queues[s].push_back({std::move(f), work}); return 0; }
// (what the zstd decompressions made so far were given and what their frames need: see standinWork)
long zstdCalls = 0, zstdMore = 0, zstdShort = 0;
long streamsRun = 0, streamsEmpty = 0;         // (see standinEmpty)
uint64_t zstdLast[4] = {0, 0, 0, 0};            // (the last one's: see standinWorkLast)
void zstdWork(const void* const* in, const size_t* bytes, const size_t* cap, size_t n, size_t temp){
    standin_zstdwork::Work w;
    uint64_t total = 0;
    for(size_t i = 0; i < n; i++){ addFrame(w, static_cast<const uint8_t*>(in[i]), bytes[i], cap[i]); total += cap[i]; }
    const uint64_t today = (uint64_t)(3.21*(double)total), need = workBytes(w, 6100, today);
    zstdLast[0] = temp; zstdLast[1] = today; zstdLast[2] = workBytes(w, 6100, 0); zstdLast[3] = workBytes(w, 0, 0);
    zstdCalls++;
    zstdMore += need > today;
    zstdShort += !w.known || temp < need;
}
std::map<void*, std::string> &kernels = *new std::map<void*, std::string>();           // (the functions given out: their names)
struct Opts { char b[64]; };
struct Alignments { size_t input, output, temp; };
}  // namespace

// ---- for the test
// The device's size, so that n bytes are free now
API void standinFree(size_t n){ Lock g(m); device = held()+n; }
API void standinStall(int on){ Lock g(m); stall = on != 0; launches = 0; runAll(); }
// (from the n-th launch of a kernel from now on; f, if any, called then)
API void standinStallAt(long n, void (*f)()){ Lock g(m); launches = n; stopped = f; }
// The zstd decompressions so far, those whose frames need more work memory than nvCOMP's size call says, and those given less
// than their frames need (or frames that cannot be counted)
API void standinWork(long* calls, long* more, long* less){ Lock g(m); *calls = zstdCalls; *more = zstdMore; *less = zstdShort; }
// The last one's bytes: given; by nvCOMP's size call; what its frames need with nvCOMP 6.1; the careful size, for an nvCOMP not known
API void standinWorkLast(uint64_t* v){ Lock g(m); std::copy(zstdLast, zstdLast+4, v); }
// The streams of the decompressions run so far, and those of them of 0 bytes
API long standinEmpty(long* all){ Lock g(m); if(all) *all = streamsRun; return streamsEmpty; }
// (frees of GPU or pinned memory, and copies to host memory that is not pinned, made beside queued work that had not ended)
API long standinBeside(){ Lock g(m); return beside; }
// f called once, at the end of the n-th allocation of GPU memory from now
API void standinHook(long n, void (*f)()){ Lock g(m); hookIn = n; hook = f; }
// Whether events are refused, for want of memory, from each launch of growBegin's kernel to the next buffer made or freed: as a
// driver may that is short of memory just then. Returns how many were so far
API long standinScarceEvents(int on){ Lock g(m); scarce = on != 0; barred = false; return noEvent; }
// The context as after a reset: its buffers gone, those made later with other IDs
API void standinReset(){
    Lock g(m);
    stall = scarce = barred = false;
    launches = 0;
    runAll();
    for(auto &b : blocks) std::free((void*)(uintptr_t)b.first);
    blocks.clear();
    big = small = 0;
    device = (size_t)8 << 30;
    epoch += (uint64_t)1 << 48;
}

// ---- the driver
API int cuInit(unsigned){ return 0; }
API int cuDriverGetVersion(int* v){ *v = 12080; return 0; }
API int cuGetErrorString(int r, const char** s){ *s = r == 2 ? "out of memory" : "a stand-in error"; return 0; }
API int cuMemAlloc_v2(unsigned long long* p, size_t n){
    void (*f)() = nullptr;
    {
        Lock g(m);
        size_t &sum = n > page/2 ? big : small;
        const size_t was = held(), b = n > page/2 ? (n+page-1)/page*page : n;
        sum += b;
        void* q = held() > device && held() > was ? nullptr : std::calloc(1, n);
        if(!q){ sum -= b; return 2; }
        blocks[(uint64_t)(uintptr_t)q] = n;
        barred = false;
        *p = (uint64_t)(uintptr_t)q;
        if(hookIn > 0 && --hookIn == 0) f = hook;
    }
    if(f) f();
    return 0;
}
API int cuMemFree_v2(unsigned long long p){
    Lock g(m);
    runAll();
    if(queued()) beside++;
    auto it = blocks.find(p);
    if(it == blocks.end()) return 1;
    barred = false;
    if(it->second > page/2) big -= (it->second+page-1)/page*page;
    else small -= it->second;
    // (the work queued still names it: its memory is left alone then)
    if(!queued()) std::free((void*)(uintptr_t)p);
    blocks.erase(it);
    return 0;
}
API int cuMemGetInfo_v2(size_t* f, size_t* t){ Lock g(m); *f = device > held() ? device-held() : 0; *t = device; return 0; }
API int cuPointerGetAttribute(void* out, int what, unsigned long long p){
    Lock g(m);
    auto it = blocks.upper_bound(p);
    if(it == blocks.begin() || (--it, p >= it->first+it->second)) return 1;
    if(what == 1) *(void**)out = theCtx;
    else if(what == 2) *(unsigned*)out = 2;
    else if(what == 7) *(unsigned long long*)out = it->first+epoch;
    else if(what == 9) *(int*)out = 0;
    else return 1;
    return 0;
}
API int cuCtxGetCurrent(void** c){ *c = current; return 0; }
API int cuCtxSetCurrent(void* c){ current = c; return 0; }
API int cuCtxPushCurrent_v2(void* c){ current = c; return 0; }
API int cuCtxPopCurrent_v2(void** c){ *c = current; current = nullptr; return 0; }
API int cuCtxGetDevice(int* d){ *d = 0; return 0; }
API int cuDeviceGet(int* d, int n){ *d = 0; return n ? 101 : 0; }
API int cuDevicePrimaryCtxRetain(void** c, int){ *c = theCtx; return 0; }
API int cuDeviceGetAttribute(int* v, int what, int){ *v = what == 75 ? 8 : what == 16 ? 80 : 0; return 0; }
API int cuModuleLoadDataEx(void** o, const void*, unsigned, int*, void**){ *o = handle(); return 0; }
API int cuModuleGetFunction(void** o, void*, const char* name){ *o = handle(); Lock g(m); kernels[*o] = name; return 0; }
API int cuModuleGetLoadingMode(int* mode){ *mode = 2; return 0; }
API int cuLaunchKernel(void* f, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void* s, void** args, void**){
    Lock g(m);
    // (growBegin's kernel, which has nothing to do: its arguments are 0)
    barred = scarce && !*(const uint64_t*)args[0];
    if(launches > 0 && --launches == 0){
        runAll();
        stall = true;
        if(stopped) stopped();
    }
    if(kernels[f] == "cz_resolve"){
        uint64_t v[7];
        for(int k = 0; k < 7; k++) v[k] = *static_cast<const uint64_t*>(args[k]);
        return push(s, [=](){
            const uint64_t* const from[2] = {(const uint64_t*)(uintptr_t)v[0], (const uint64_t*)(uintptr_t)v[1]};
            uint64_t* const to[2] = {(uint64_t*)(uintptr_t)v[2], (uint64_t*)(uintptr_t)v[3]};
            for(uint64_t i = 0; i < v[6]; i++){ to[0][i] = v[4]+from[0][i]; to[1][i] = v[5]+from[1][i]; }
            return true;
        });
    }
    return push(s, [](){ return true; });
}
API int cuMemHostAlloc(void** p, size_t n, unsigned){
    if(!(*p = std::calloc(1, n))) return 2;
    Lock g(m);
    pinned[(uint64_t)(uintptr_t)*p] = n;
    return 0;
}
API int cuMemFreeHost(void* p){
    Lock g(m);
    runAll();
    pinned.erase((uint64_t)(uintptr_t)p);
    if(queued()) beside++;
    else std::free(p);
    return 0;
}
API int cuMemcpyHtoDAsync_v2(unsigned long long d, const void* s, size_t n, void* st){ return push(st, [=](){ std::memcpy((void*)(uintptr_t)d, s, n); return true; }); }
// (into host memory that is not pinned the driver waits for the stream and copies before it returns: for ever beside work that
// never ends, counted as a free there is)
API int cuMemcpyDtoHAsync_v2(void* d, unsigned long long s, size_t n, void* st){
    Lock g(m);
    auto it = pinned.upper_bound((uint64_t)(uintptr_t)d);
    if(it != pinned.begin() && (--it, (uint64_t)(uintptr_t)d < it->first+it->second))
        return push(st, [=](){ std::memcpy(d, (void*)(uintptr_t)s, n); return true; });
    runAll();
    if(!queues[st].empty()) beside++;
    std::memcpy(d, (void*)(uintptr_t)s, n);
    return 0;
}
API int cuMemcpyDtoDAsync_v2(unsigned long long d, unsigned long long s, size_t n, void* st){ return push(st, [=](){ std::memmove((void*)(uintptr_t)d, (void*)(uintptr_t)s, n); return true; }); }
API int cuMemsetD8Async(unsigned long long d, unsigned char v, size_t n, void* st){ return push(st, [=](){ std::memset((void*)(uintptr_t)d, v, n); return true; }); }
API int cuStreamCreate(void** o, unsigned){ *o = handle(); return 0; }
API int cuStreamSynchronize(void*){ Lock g(m); runAll(); return 0; }
API int cuStreamQuery(void* s){ Lock g(m); runAll(); return queues[s].empty() ? 0 : 600; }
API int cuEventCreate(void** o, unsigned){ { Lock g(m); if(barred){ noEvent++; return 2; } } *o = handle(); Lock g(m); events[*o] = {0, 0}; return 0; }
API int cuEventRecord(void* e, void* s){
    Lock g(m);
    const long n = ++events[e].first;
    return push(s, [=](){ events[e].second = std::max(events[e].second, n); return true; }, false);
}
API int cuStreamWaitEvent(void* s, void* e, unsigned){
    Lock g(m);
    const long n = events[e].first;
    return push(s, [=](){ return events[e].second >= n; }, false);
}
API int cuEventQuery(void* e){ Lock g(m); runAll(); return events[e].second >= events[e].first ? 0 : 600; }
API int cuEventSynchronize(void*){ Lock g(m); runAll(); return 0; }
API int cuEventDestroy_v2(void*){ return 0; }
API int cuEventElapsedTime(float* t, void*, void*){ *t = 0; return 0; }

// ---- nvCOMP 6.1 (or the version STANDIN_NVCOMP_VERSION; built with 6.1's build id, or as standinOther with another, or as
// standinNoBuild with none): zstd, lz4, deflate and gzip (a zstd decompression's temporary memory 3.21 times the decoded bytes, as nvCOMP 6.1 asks)
API int nvcompGetProperties(uint32_t* p){ const char* v = std::getenv("STANDIN_NVCOMP_VERSION"); p[0] = v ? (uint32_t)std::atoi(v) : 6100; p[1] = 12090; return 0; }
#define NVCOMP(CODEC, DTEMP) \
API int nvcompBatched##CODEC##DecompressGetRequiredAlignments(Opts, Alignments* a){ *a = {1, 1, 1}; return 0; } \
API int nvcompBatched##CODEC##DecompressGetTempSize(size_t, size_t, Opts, size_t* t, size_t total, void*){ *t = (size_t)(DTEMP*(double)total); return 0; } \
API int nvcompBatched##CODEC##DecompressAsync(const void* const* in, const size_t* bytes, const size_t* cap, size_t*, size_t n, void*, size_t temp, void* const*, Opts, int* status, void* s){ \
    return push(s, [=](){ streamsRun += (long)n; streamsEmpty += (long)std::count(bytes, bytes+n, (size_t)0); if(#CODEC[0] == 'Z') zstdWork(in, bytes, cap, n, temp); std::fill(status, status+n, 0); return true; }); } \
API int nvcompBatched##CODEC##CompressGetRequiredAlignments(Opts, Alignments* a){ *a = {1, 1, 1}; return 0; } \
API int nvcompBatched##CODEC##CompressGetMaxOutputChunkSize(size_t n, Opts, size_t* b){ *b = n+n/255+64; return 0; } \
API int nvcompBatched##CODEC##CompressGetTempSize(size_t, size_t, Opts, size_t* t, size_t total, void*){ *t = total; return 0; } \
API int nvcompBatched##CODEC##CompressAsync(const void* const*, const size_t*, size_t, size_t n, void*, size_t, void* const*, size_t* bytes, Opts, int* status, void* s){ \
    return push(s, [=](){ std::fill(bytes, bytes+n, (size_t)64); if(status) std::fill(status, status+n, 0); return true; }); }
NVCOMP(Zstd, 3.21)
NVCOMP(LZ4, 0)
NVCOMP(Deflate, 1)
NVCOMP(Gzip, 1)
NVCOMP(Snappy, 1)
