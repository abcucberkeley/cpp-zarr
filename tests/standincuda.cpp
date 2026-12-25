// A stand-in for the NVIDIA driver and for nvCOMP, for the checks of tests/gpuslots.cpp that make whole GPU reads and writes
// without a GPU (gpuSlotTest --calls; Linux). Built with the driver's own name (libcuda.so.1), so that the library's load of
// the driver finds it once the test has loaded it. GPU memory is host memory of a set size, given out in pages of 2 MiB as the
// driver does (buffers of up to 1 MiB share them). Work is queued by stream, in order, with its events and waits: copies and
// fills are made, kernels do nothing (but the one that makes nvCOMP's pointer arrays), a decompression says that it worked, a compression that each stream came to 64
// bytes. What a call asks of the driver, and when, is so seen exactly; the values are not (the GPU tests check them).
// While standinStall is on no work starts, as on a GPU that never runs it: a free then waits for ever in the driver, and here
// is counted (standinBeside) and made.
// With standinReal(1) (tests/gpuagain.cpp) the values are real too: the kernels run, one block after another, from their own
// source (src/gpu/kernels.cu), and zstd streams are decompressed by zstd itself; standinFail then makes nvCOMP fail on some
// of them. A compression then stores each stream as it is, so that the files written hold the data (tests/gpushort.cpp)
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <zstd.h>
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
int ended = 0;                                  // (the error that ended the context: see standinEnd)
bool scarce = false, barred = false;            // (see standinScarceEvents; whether an event is refused now)
long noEvent = 0;                               // (events refused)
void (*hook)() = nullptr, (*stopped)() = nullptr;
thread_local void* current = nullptr;
void* const theCtx = (void*)(uintptr_t)0xC0;
bool taken = false;
int noEvents = 0;     // (see standinTaken, standinNoEvents)
size_t pinRefused = 0;
long pinTwice = -1;                             // (see standinPinTwice)
bool noPageable = false;                        // (see standinNoPageable)
long pageable = 0;                              // (copies to host memory that is not pinned)
typedef std::lock_guard<std::recursive_mutex> Lock;
size_t held(){ return big+(small+page-1)/page*page; }
std::set<void*> &live = *new std::set<void*>();   // (the events there are: a call with another one, or with none, is an error, as the driver's)
bool noEventOf(void* e){ return !live.count(e); }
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
long decompressions = 0;                       // (asked for: see standinAsked)
void gave(){ Lock g(m); decompressions++; }
uint64_t zstdLast[4] = {0, 0, 0, 0};            // (the last one's: see standinWorkLast)
void zstdWork(const void* const* in, const size_t* bytes, const size_t* cap, size_t n, size_t temp){
    standin_zstdwork::Work w;
    uint64_t total = 0;
    for(size_t i = 0; i < n; i++){
        const uint8_t* const f = static_cast<const uint8_t*>(in[i]);
        addFrame(w, f, bytes[i], cap[i]);
        // (a frame that does not tell its size can have more room than it decodes to: what nvCOMP's size call says of it is not known here)
        if(bytes[i] > 4 && f[4] >> 5) total += cap[i];
    }
    const uint64_t today = (uint64_t)(3.21*(double)total), need = workBytes(w, 6100, today);
    zstdLast[0] = temp; zstdLast[1] = today; zstdLast[2] = workBytes(w, 6100, 0); zstdLast[3] = workBytes(w, 0, 0);
    zstdCalls++;
    zstdMore += need > today;
    zstdShort += !w.known || temp < need;
}
// The fewest bytes behind the decoded bytes of a decompression up to the end of their buffer or to anything else given with it, and in front
// of them from the start of their buffer on, since standinSpare was called (and the decompressions looked at)
size_t spareLeast = ~size_t(0), frontLeast = ~size_t(0);
long spareSeen = 0;
void spareBehind(const void* const* in, const size_t* cap, size_t n, std::vector<const void*> others, void* const* out){
    uint64_t last = 0;
    for(size_t i = 0; i < n; i++){ last = std::max(last, (uint64_t)(uintptr_t)out[i]+cap[i]); others.push_back(in[i]); }
    auto b = blocks.upper_bound(last-1);
    if(!n || b == blocks.begin()) return;
    --b;
    uint64_t end = std::max(last, b->first+b->second);
    for(const void* p : others) if(p && (uint64_t)(uintptr_t)p >= last) end = std::min(end, (uint64_t)(uintptr_t)p);
    spareLeast = std::min<size_t>(spareLeast, end-last);
    for(size_t i = 0; i < n; i++) frontLeast = std::min<size_t>(frontLeast, (uint64_t)(uintptr_t)out[i] < b->first ? 0 : (uint64_t)(uintptr_t)out[i]-b->first);
    spareSeen++;
}
// What every decompression must hold, or the process ends: its outputs lie apart, and a zstd frame that does not tell its size has room for what
// its blocks can hold
void roomFor(const bool zstd, const void* const* in, const size_t* bytes, const size_t* cap, size_t n, void* const* out){
    std::vector<std::pair<const char*, size_t>> at;
    for(size_t i = 0; i < n; i++){
        at.push_back({static_cast<const char*>(out[i]), cap[i]});
        const uint8_t* const f = static_cast<const uint8_t*>(in[i]);
        if(!zstd || bytes[i] < 9 || (f[4] >> 5)) continue;             // (its size told)
        const size_t w = (size_t)1 << (10+(f[5] >> 3)), whole = std::min<size_t>(w+w/8*(f[5] & 7), 1 << 17);
        size_t q = 6, most = 0;
        for(bool last = false; !last && q+3 <= bytes[i];){
            const uint32_t h = f[q] | f[q+1] << 8 | f[q+2] << 16, type = (h >> 1) & 3;
            last = h & 1;
            most += type < 2 ? h >> 3 : whole;
            q += 3+(type == 1 ? 1 : h >> 3);
        }
        if(most > cap[i]){ std::fprintf(stderr, "stand-in: a frame's blocks can hold %zu bytes, its room is %zu\n", most, cap[i]); std::fflush(stderr); std::abort(); }
    }
    std::sort(at.begin(), at.end());
    for(size_t i = 1; i < n; i++) if(at[i-1].first+at[i-1].second > at[i].first){ std::fprintf(stderr, "stand-in: two outputs of a decompression overlap\n"); std::fflush(stderr); std::abort(); }
}
std::map<void*, std::string> &kernels = *new std::map<void*, std::string>();           // (the functions given out: their names)
struct Opts { char b[64]; };
// A stream as it is: for zstd in a frame of raw blocks, for lz4 with a size that says it did not get smaller. Its bytes
size_t stored(const bool zstd, const uint8_t* in, const size_t n, uint8_t* out){
    if(!zstd) return n+1;
    const uint8_t head[5] = {0x28, 0xB5, 0x2F, 0xFD, 0xE0};
    const uint64_t size = n;
    std::memcpy(out, head, 5);
    std::memcpy(out+5, &size, 8);
    size_t o = 13;
    for(size_t at = 0;;){
        const size_t b = std::min<size_t>(n-at, 128 << 10);
        const uint32_t h = (uint32_t)(b << 3)|(at+b == n);
        std::memcpy(out+o, &h, 3);
        std::memcpy(out+o+3, in+at, b);
        o += 3+b;
        at += b;
        if(at == n) return o;
    }
}
struct Alignments { size_t input, output, temp; };

// ---- the kernels, run here: each block's 4 threads one after another, the last first (cz_gather's thread 0 needs what the
// others found)
struct Dim { unsigned x; };
thread_local Dim blockIdx{0}, blockDim{4}, gridDim{1}, threadIdx{0};
thread_local unsigned found = 0;
void atomicAdd(unsigned long long* p, unsigned long long v){ *p += v; }
void atomicMin(unsigned long long* p, unsigned long long v){ *p = std::min(*p, v); }
void atomicOr(unsigned int* p, unsigned int v){ *p |= v; }
unsigned __syncthreads_or(unsigned v){ return found |= v; }
#define __global__
#define __device__
#define __forceinline__ inline
#include "gpu/kernels.cu"
#undef __global__
#undef __device__
#undef __forceinline__
template <class... A, size_t... I> std::function<bool()> bound(void (*f)(A...), unsigned grid, void** args, std::index_sequence<I...>){
    const std::tuple<std::remove_cv_t<A>...> v{*static_cast<std::remove_cv_t<A>*>(args[I])...};
    return [=](){
        gridDim.x = grid;
        for(blockIdx.x = 0; blockIdx.x < grid; blockIdx.x++){
            found = 0;
            for(unsigned t = blockDim.x; t-- > 0;){ threadIdx.x = t; std::apply(f, v); }
        }
        return true;
    };
}
template <class... A> std::function<bool()> bound(void (*f)(A...), unsigned grid, void** args){ return bound(f, grid, args, std::index_sequence_for<A...>()); }
bool real = false;
char* lateAt = nullptr;                          // (see standinFail)
std::function<bool()> placing(const std::function<bool()> &f){
    return [=](){ if(!f()) return false; if(lateAt) std::memset(lateAt, 0xab, 4); lateAt = nullptr; return true; };
}
std::function<bool()> kernel(void* f, unsigned grid, void** args){
    const std::string &n = kernels[f];
    if(n == "cz_scatter32") return placing(bound(cz_scatter32, grid, args));
    if(n == "cz_scatter64") return placing(bound(cz_scatter64, grid, args));
    if(n == "cz_resolve") return bound(cz_resolve, grid, args);
    if(n == "cz_fill") return bound(cz_fill, grid, args);
    if(n == "cz_check") return bound(cz_check, grid, args);
    if(n == "cz_gather32") return bound(cz_gather32, grid, args);
    if(n == "cz_gather64") return bound(cz_gather64, grid, args);
    if(n == "cz_pack") return bound(cz_pack, grid, args);
    std::abort();
}

// ---- zstd's own decompression in nvCOMP's place, and its failures (see standinFail)
int failHow = 0;
bool spoilNext = false;
long failAt = 0, asked = 0;
void decompressReal(const void* const* in, const size_t* bytes, const size_t* cap, size_t* got, size_t n, void* const* out, int* status){
    std::vector<size_t> past;
    int more = 0;
    const bool spoilNow = spoilNext;
    spoilNext = false;
    for(size_t i = 0; i < n; i++){
        const long at = asked++;
        const int how = failHow && (failAt < 0 || at == failAt) ? failHow : 0;
        if(how == 2) continue;
        const size_t d = ZSTD_decompress(out[i], cap[i], in[i], bytes[i]);
        if(how == 1 || ZSTD_isError(d)){ std::memset(out[i], 0xab, cap[i]); got[i] = 0; status[i] = 11; continue; }
        got[i] = d;
        status[i] = 0;
        if(how == 3){ std::memset(static_cast<char*>(out[i])+d/2, 0xab, d-d/2); got[i] = d/2; }
        if(how == 4){ got[i] = d+512; past.push_back(i+1); }
        if(how == 5){ got[i] = d+512; spoilNext = true; }
        if(how == 8) std::memset(static_cast<char*>(out[i])+cap[i], 0xab, 4);
        if(how == 6 || how == 7 || how == 9) more = how;
    }
    if(more){
        size_t last = 0;
        for(size_t i = 1; i < n; i++) if(out[i] > out[last]) last = i;
        char* const end = static_cast<char*>(out[last])+cap[last];
        if(more == 6) std::memset(end, 0xab, 4);
        if(more == 7) std::memset(end, 0xab, 128 << 10);
        if(more == 9) lateAt = end;
    }
    for(const size_t i : past) if(i < n) std::memset(out[i], 0xab, std::min<size_t>(cap[i], 512));
    if(spoilNow && n) std::memset(out[0], 0xab, std::min<size_t>(cap[0], 512));
}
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
API long standinSpare(size_t* least, size_t* front){ Lock g(m); const long was = spareSeen; *least = spareLeast; *front = frontLeast; spareLeast = frontLeast = ~size_t(0); spareSeen = 0; return was; }
// Whether the kernels and the zstd decompressions are real, and compressions store their streams as they are
API void standinReal(int on){ Lock g(m); real = on != 0; }
// Real zstd decompressions from now on: the stream number `at` from now (-1: every stream) fails, in one of the ways 1 to 5, or a check of the output does (6 to 9); 0: none.
// Compressions: 2: nothing is said about them. The streams given to the decompressor since the last call
API long standinFail(int how, long at){ Lock g(m); const long was = asked; asked = 0; failHow = how; failAt = at; spoilNext = false; lateAt = nullptr; return was; }
// The streams of the decompressions run so far, and those of them of 0 bytes
API long standinEmpty(long* all){ Lock g(m); if(all) *all = streamsRun; return streamsEmpty; }
// The decompressions asked for so far
API long standinAsked(){ Lock g(m); return decompressions; }
// (frees of GPU or pinned memory, and copies to host memory that is not pinned, made beside queued work that had not ended)
API long standinBeside(){ Lock g(m); return beside; }
// f called once, at the end of the n-th allocation of GPU memory from now
API void standinHook(long n, void (*f)()){ Lock g(m); hookIn = n; hook = f; }
// Whether events are refused, for want of memory, from each launch of growBegin's kernel to the next buffer made or freed: as a
// driver may that is short of memory just then. Returns how many were so far
API long standinScarceEvents(int on){ Lock g(m); scarce = on != 0; barred = false; return noEvent; }
// The context ended by error r (a kernel's, such as 719): from now on its launches, events, queries and buffers fail with it
API void standinEnd(int r){ Lock g(m); ended = r; }
// Whether GPU memory that is freed is other code's at once; and whether no event can be made, as on a GPU with nothing free
// (-n: the next n)
API void standinTaken(int on){ Lock g(m); taken = on != 0; }
API void standinNoEvents(int on){ Lock g(m); noEvents = on; }
// The copies so far to host memory that is not pinned (a write that goes through host memory makes them), and the bytes free
API long standinPageable(){ Lock g(m); return pageable; }
// Whether they fail
API void standinNoPageable(int on){ Lock g(m); noPageable = on != 0; }
// Pinned memory of 1 MiB and more is refused, but for a request that follows a larger one that was (on; the refusals so far, -1: off)
API long standinPinTwice(int on){ Lock g(m); const long was = pinTwice; pinTwice = on ? 0 : -1; pinRefused = 0; return was; }
API size_t standinNowFree(){ Lock g(m); return device > held() ? device-held() : 0; }
// The context as after a reset: its buffers gone, those made later with other IDs
API void standinReset(){
    Lock g(m);
    stall = scarce = barred = taken = false;
    noEvents = 0;
    ended = 0;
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
        if(ended) return ended;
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
    const size_t was = held();
    if(it->second > page/2) big -= (it->second+page-1)/page*page;
    else small -= it->second;
    if(taken) device -= std::min(device, was-held());
    // (the work queued still names it: its memory is left alone then)
    if(!queued()) std::free((void*)(uintptr_t)p);
    blocks.erase(it);
    return 0;
}
API int cuMemGetInfo_v2(size_t* f, size_t* t){ Lock g(m); *f = device > held() ? device-held() : 0; *t = device; return 0; }
API int cuPointerGetAttribute(void* out, int what, unsigned long long p){
    Lock g(m);
    if(ended) return ended;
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
API int cuLaunchKernel(void* f, unsigned grid, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void* s, void** args, void**){
    Lock g(m);
    if(ended) return ended;
    // (growBegin's kernel, cz_resolve with nothing to do: its arguments are 0)
    barred = scarce && kernels[f] == "cz_resolve" && !*(const uint64_t*)args[0];
    if(launches > 0 && --launches == 0){
        runAll();
        stall = true;
        if(stopped) stopped();
    }
    if(real || kernels[f] == "cz_resolve") return push(s, kernel(f, grid, args));
    return push(s, [](){ return true; });
}
API int cuMemHostAlloc(void** p, size_t n, unsigned){
    Lock g(m);
    if(pinTwice >= 0 && n >= (1 << 20) && n >= pinRefused){ pinRefused = n; pinTwice++; return 2; }
    pinRefused = 0;
    if(!(*p = std::calloc(1, n))) return 2;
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
    pageable++;
    if(noPageable) return 999;
    runAll();
    if(!queues[st].empty()) beside++;
    std::memcpy(d, (void*)(uintptr_t)s, n);
    return 0;
}
API int cuMemcpyDtoDAsync_v2(unsigned long long d, unsigned long long s, size_t n, void* st){ return push(st, [=](){ std::memmove((void*)(uintptr_t)d, (void*)(uintptr_t)s, n); return true; }); }
API int cuMemsetD8Async(unsigned long long d, unsigned char v, size_t n, void* st){ return push(st, [=](){ std::memset((void*)(uintptr_t)d, v, n); return true; }); }
API int cuStreamCreate(void** o, unsigned){ *o = handle(); return 0; }
API int cuStreamSynchronize(void*){ Lock g(m); runAll(); return 0; }
API int cuStreamQuery(void* s){ Lock g(m); if(ended) return ended; runAll(); return queues[s].empty() ? 0 : 600; }
API int cuEventCreate(void** o, unsigned){ { Lock g(m); if(ended) return ended; if(barred || noEvents){ noEvent++; if(noEvents < 0) noEvents++; return 2; } } *o = handle(); Lock g(m); events[*o] = {0, 0}; live.insert(*o); return 0; }
API int cuEventRecord(void* e, void* s){
    Lock g(m);
    if(ended) return ended;
    if(noEventOf(e)) return 400;
    const long n = ++events[e].first;
    return push(s, [=](){ events[e].second = std::max(events[e].second, n); return true; }, false);
}
API int cuStreamWaitEvent(void* s, void* e, unsigned){
    Lock g(m);
    if(noEventOf(e)) return 400;
    const long n = events[e].first;
    return push(s, [=](){ return events[e].second >= n; }, false);
}
API int cuEventQuery(void* e){ Lock g(m); if(ended) return ended; if(noEventOf(e)) return 400; runAll(); return events[e].second >= events[e].first ? 0 : 600; }
API int cuEventSynchronize(void* e){ Lock g(m); if(noEventOf(e)) return 400; runAll(); return 0; }
API int cuEventDestroy_v2(void* e){ Lock g(m); return live.erase(e) ? 0 : 400; }
API int cuEventElapsedTime(float* t, void* e, void* f){ Lock g(m); if(noEventOf(e) || noEventOf(f)) return 400; *t = 0; return 0; }

// ---- nvCOMP 6.1 (or the version STANDIN_NVCOMP_VERSION; built with 6.1's build id, or as standinOther with another, or as
// standinNoBuild with none): zstd, lz4, deflate and gzip (a zstd decompression's temporary memory 3.21 times the decoded bytes, as nvCOMP 6.1 asks)
API int nvcompGetProperties(uint32_t* p){ const char* v = std::getenv("STANDIN_NVCOMP_VERSION"); p[0] = v ? (uint32_t)std::atoi(v) : 6100; p[1] = 12090; return 0; }
#define NVCOMP(CODEC, DTEMP) \
API int nvcompBatched##CODEC##DecompressGetRequiredAlignments(Opts, Alignments* a){ *a = {1, 1, 1}; return 0; } \
API int nvcompBatched##CODEC##DecompressGetTempSize(size_t, size_t, Opts, size_t* t, size_t total, void*){ *t = (size_t)(DTEMP*(double)total); return 0; } \
API int nvcompBatched##CODEC##DecompressAsync(const void* const* in, const size_t* bytes, const size_t* cap, size_t* got, size_t n, void* tempAt, size_t temp, void* const* out, Opts, int* status, void* s){ \
    gave(); \
    return push(s, [=](){ streamsRun += (long)n; streamsEmpty += (long)std::count(bytes, bytes+n, (size_t)0); spareBehind(in, cap, n, {in, bytes, cap, got, out, status, temp ? tempAt : nullptr}, out); roomFor(#CODEC[0] == 'Z', in, bytes, cap, n, out); if(#CODEC[0] == 'Z') zstdWork(in, bytes, cap, n, temp); if(real && #CODEC[0] == 'Z') decompressReal(in, bytes, cap, got, n, out, status); else std::fill(status, status+n, 0); return true; }); } \
API int nvcompBatched##CODEC##CompressGetRequiredAlignments(Opts, Alignments* a){ *a = {1, 1, 1}; return 0; } \
API int nvcompBatched##CODEC##CompressGetMaxOutputChunkSize(size_t n, Opts, size_t* b){ *b = n+n/255+64; return 0; } \
API int nvcompBatched##CODEC##CompressGetTempSize(size_t, size_t, Opts, size_t* t, size_t total, void*){ *t = total; return 0; } \
API int nvcompBatched##CODEC##CompressAsync(const void* const* in, const size_t* len, size_t, size_t n, void*, size_t, void* const* out, size_t* bytes, Opts, int* status, void* s){ \
    return push(s, [=](){ if(failHow == 2) return true; if(real) for(size_t i = 0; i < n; i++) bytes[i] = stored(#CODEC[0] == 'Z', (const uint8_t*)in[i], len[i], (uint8_t*)out[i]); else std::fill(bytes, bytes+n, (size_t)64); if(status) std::fill(status, status+n, 0); return true; }); }
NVCOMP(Zstd, 3.21)
NVCOMP(LZ4, 0)
NVCOMP(Deflate, 1)
NVCOMP(Gzip, 1)
NVCOMP(Snappy, 1)
