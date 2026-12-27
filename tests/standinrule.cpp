// A stand-in for the NVIDIA driver and for nvCOMP, for tests/gpurule.cpp on systems without a GPU. GPU memory is host memory of
// a set size, given out in pages of 2 MiB as the driver does (buffers of up to 1 MiB share them; down to the last page it counts
// as free, or not that one, standinLastPage; pinned host memory and streams take some of it, take()). Copies, kernels and
// decompressions are queued on their streams and run late, when the library asks whether they have ended (standinLag), or never
// (standinStall). Each names the memory it uses: memory that is not there, or that is the program's and was not lent for the
// call, is counted (standinBad). Whether they do anything is up to the test (standinPlace): the values take time. The driver
// refuses, or a launch or copy fails, where the test says so. Built as libcuda.so.1, the name the library opens
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>
#include <zstd.h>
#define ZSTDWORK_NAMESPACE standin_zstdwork
#include "gpu/zstdwork.h"

extern "C" { static void holdUp(useconds_t); static int64_t clockNow(); }          // (by the process's clock, below)
namespace {
typedef unsigned long long Ptr;
std::recursive_mutex m;                                 // (all of the stand-in's state)
struct Lock { std::lock_guard<std::recursive_mutex> g; Lock() : g(m) {} };
struct Block { size_t bytes; bool big, program; bool roomy = false; };   // (roomy: with room around it, see STANDIN_ROOM)
std::map<uint64_t, Block> blocks;                       // (GPU buffers, by address)
struct Pin { size_t bytes, room; bool program; };
std::map<uint64_t, Pin> pins;
const size_t page = (size_t)2 << 20, M = (size_t)1 << 20;
size_t deviceBytes = (size_t)8 << 30, bigBytes = 0, smallBytes = 0, pinnedBytes = 0, pinnedLib = 0, reserveBytes = 0;
size_t low = ~size_t(0);
long refuseAt = 0, failKernel = 0, failCopy = 0;
bool lastPage = true;                                   // (whether a buffer may take the last page that counts as free)
// (made, refused, freed, questions for the free memory, parts, pinned buffers made, streams, events alive)
size_t lie = 0;                                         // (what the driver says is free beyond what it gives)
long counts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
long early = 0, launches = 0;                           // (see StandinState)
// (the library's calls that make, free, ask or queue anything, in their order with their sizes, as one number: see standinCalls)
uint64_t said = 0;
thread_local bool program = false;
void noteCall(const char* const what, const uint64_t n){
    if(program) return;
    Lock g;
    for(const char* c = what; *c; c++) said = (said^(uint64_t)*c)*0x100000001B3ull;
    said = (said^n)*0x100000001B3ull;
    said ^= said >> 29;
}
long bad = 0;
char badWhat[200] = "";
bool place = false, trace = std::getenv("STANDIN_TRACE") != nullptr;
struct Lent { uint64_t p; size_t n; long uses; };
std::vector<Lent> lent;                                 // (the program's memory that calls may use now: outputs, blocks)
void* const theCtx = (void*)(uintptr_t)0xC0;
thread_local void* current = nullptr;

// GPU memory the driver takes for pinned host memory and streams, as measured on one: 2 MiB for each pinStep of host memory pinned in the process
// after 880 MiB, taken when a buffer is made, only if they are free then (else nothing is taken and the buffer is made all the same), and
// not given back when the buffer is freed. cost 2, harsher: 2 MiB with every pinned buffer there is. The same way 2 MiB for each stream (cost 1: after the first two)
int cost = 1;
size_t pinStep = 1024*M, taken = 0;                     // (taken: in all; pinTaken, streamTaken: for which)
size_t pinTaken = 0, streamTaken = 0;
size_t pinCost(){ return taken; }
// (the memory the driver keeps for a context's kernels, 0: not looked at. A launch takes it where it is not there, or finds no memory; a request that has
// no room else gets it, see kernelArea in gpucommon.h. atLaunch: the bytes of the library's buffers as a kernel was launched last)
size_t areaNeed = 0, atLaunch = 0, pinMost = 0, pinSum = 0;
bool areaThere = false;
long areaLost = 0, areaRefused = 0;
size_t sharedBytes = 0;                                 // (of bigBytes: the blocks that lie in such room)
size_t held(){ return bigBytes+(smallBytes+page-1)/page*page+pinCost()+(areaThere ? areaNeed : 0); }
size_t freeNow(){ return deviceBytes > held() ? deviceBytes-held() : 0; }
void take(size_t &has, const size_t want){ while(has < want && freeNow() >= page){ has += page; taken += page; } low = std::min(low, freeNow()); }
void takeForPins(){ take(pinTaken, cost == 2 ? pins.size()*page : pinnedBytes > 880*M ? (pinnedBytes-880*M+pinStep-1)/pinStep*page : 0); }
void takeForStreams(){ take(streamTaken, cost == 2 ? (size_t)counts[6]*page : counts[6] > 2 ? (size_t)(counts[6]-2)*page : 0); }
void* handle(){ static uint64_t n = 0x1000; Lock g; return (void*)(uintptr_t)(n += 16); }
long ordered = 0, beside = 0, atOnce = 0;                          // (the calls whose work memory lay in lent memory; what other parts had queued behind them there)
void isBad(const char* what, const uint64_t p){
    if(!bad++) std::snprintf(badWhat, sizeof(badWhat), "%s (%llx)", what, (Ptr)p);
    if(trace) std::fprintf(stderr, "STANDIN BAD: %s %llx\n", what, (Ptr)p);
}
// (memory a piece of GPU work uses: n bytes at p, GPU memory or (host) pinned)
struct Use { uint64_t p; size_t n; };
// (whether they lie in one range of addresses with room, and that work other than the check of a new one uses them, see STANDIN_ROOM)
bool (*inRoom)(Ptr p, size_t n) = nullptr;
void (*useRoom)(Ptr p) = nullptr;
std::function<bool()> (*fillsRoom)(Ptr d, unsigned char v, size_t n) = nullptr;   // (what a fill of that check is to do)
void good(const Use &u, const char* what){
    if(!u.n || (!std::strcmp(what, "check") && inRoom && inRoom(u.p, u.n))) return;
    if(useRoom) useRoom(u.p);
    auto b = blocks.upper_bound(u.p);
    if(b != blocks.begin() && (--b, u.p < b->first+b->second.bytes)){
        if(u.p+u.n > b->first+b->second.bytes) return isBad((std::string(what)+": past its buffer's end").c_str(), u.p);
        if(!b->second.program) return;
        for(auto &l : lent) if(u.p >= l.p && u.p+u.n <= l.p+l.n){ l.uses++; return; }
        return isBad((std::string(what)+": the program's memory, not lent").c_str(), u.p);
    }
    auto q = pins.upper_bound(u.p);
    if(q != pins.begin() && (--q, u.p < q->first+q->second.bytes)){
        if(u.p+u.n > q->first+q->second.bytes) isBad((std::string(what)+": past its pinned buffer's end").c_str(), u.p);
        return;
    }
    isBad((std::string(what)+": memory that is not there").c_str(), u.p);
}

// The work queued on the streams
struct Op { std::function<bool()> run; std::vector<Use> uses; const char* what; };   // (run: false: it waits for an event)
struct Event { long want = 0, done = 0, polls = 0; void* on = nullptr; long at = 0; };
std::map<void*, std::deque<Op>> queues;
std::map<void*, Event> events;
// Copies to the host that it has not waited for yet, by stream (counted there: made and waited for)
struct Result { uint64_t p; size_t n; void* on; long at; };
std::vector<Result> results;
std::map<void*, std::array<long, 2>> copied;
void waited(void* s, const long at){
    long &w = copied[s][1];
    w = std::max(w, at);
    results.erase(std::remove_if(results.begin(), results.end(), [&](const Result &r){ return r.on == s && r.at <= w; }), results.end());
}
int lag = 0;
useconds_t makes = 0, freeTakes = 0;
void making(){ if(makes && !program) holdUp(makes); }
long stallAfter = -1;                                   // (-1: no stall; n: n more pieces of work run, then none)
// (streams whose work goes on without an end, while the others' runs)
std::map<void*, bool> endless;
std::map<void*, bool> gone;                             // (streams and events of a context that was reset: every call with one fails)
const int Destroyed = 709;
std::vector<Op> orphans;                                // (such work whose context was reset)
// (somebody else's work keeps the GPU busy until these times: the fills of a new room's check, its copies, and all other work of the library's; 0: does not. See standinHold)
const int64_t ForGood = INT64_MAX;
int64_t heldTo[3] = {0, 0, 0};
bool heldNow(const int k){ return heldTo[k] && (heldTo[k] == ForGood || clockNow() < heldTo[k]); }
bool heldUp(const Op &o){ return heldNow(!std::strcmp(o.what, "check") && inRoom && inRoom(o.uses.back().p, o.uses.back().n) ? o.uses.size() > 1 : 2); }
// (the program's own stream, the default one, is never stalled: the library's time limit begins once its work has ended)
// (upTo: no further than until that event is through)
bool runStream(void* s, std::deque<Op> &q, const Event* const upTo = nullptr){
    bool any = false;
    const bool own = (uintptr_t)s <= 2;
    while(!q.empty() && !(upTo && upTo->done >= upTo->want)){
        Op &o = q.front();
        // (events and waits for them are no work: they go on until they come to some)
        const bool work = std::strcmp(o.what, "wait") && std::strcmp(o.what, "event");
        if(work && !own && (!stallAfter || endless.count(s) || heldUp(o))) break;
        const long was = bad;
        for(const Use &u : o.uses) good(u, o.what);
        if(bad != was){ q.pop_front(); any = true; continue; }   // (its memory may be gone)
        if(!o.run()) break;
        if(!own && stallAfter > 0 && work) stallAfter--;
        q.pop_front();
        any = true;
    }
    return any;
}
void runAll(){ for(bool any = true; any; ){ any = false; for(auto &q : queues) any = runStream(q.first, q.second) || any; } }
bool stuck(){ if(stallAfter && endless.empty() && std::none_of(heldTo, heldTo+3, [](const int64_t to){ return to == ForGood; })) return false; runAll(); for(auto &q : queues) if(!q.second.empty()) return true; return false; }
int push(void* s, const char* what, std::vector<Use> uses, std::function<bool()> f){
    noteCall(what, uses.size());
    for(const auto &u : uses) noteCall(what, u.n);
    Lock g;
    if(gone.count(s)) return Destroyed;
    for(const Use &u : uses) good(u, what);
    queues[s].push_back({std::move(f), std::move(uses), what});
    if(!lag) runAll();
    return 0;
}

// lz4's block format: the decoded bytes, or -1
long unlz4(const uint8_t* s, const size_t n, uint8_t* d, const size_t cap){
    const uint8_t* const e = s+n;
    size_t o = 0;
    while(s < e){
        const unsigned t = *s++;
        size_t l = t >> 4;
        if(l == 15){ unsigned c; do{ if(s >= e) return -1; c = *s++; l += c; } while(c == 255); }
        if(l > (size_t)(e-s) || o+l > cap) return -1;
        std::memcpy(d+o, s, l);
        s += l; o += l;
        if(s == e) return (long)o;
        if(e-s < 2) return -1;
        const size_t off = s[0]+256u*s[1];
        s += 2;
        l = t & 15;
        if(l == 15){ unsigned c; do{ if(s >= e) return -1; c = *s++; l += c; } while(c == 255); }
        l += 4;
        if(!off || off > o || o+l > cap) return -1;
        for(size_t i = 0; i < l; i++, o++) d[o] = d[o-off];
    }
    return -1;
}
// deflate data (raw) or gzip's: the decoded bytes, or -1
long inflated(const bool raw, const uint8_t* s, const size_t n, uint8_t* d, const size_t cap){
    z_stream z{};
    if(inflateInit2(&z, raw ? -15 : 31) != Z_OK) return -1;
    z.next_in = const_cast<uint8_t*>(s); z.avail_in = (unsigned)n;
    z.next_out = d; z.avail_out = (unsigned)cap;
    const int r = inflate(&z, Z_FINISH);
    const long got = r == Z_STREAM_END ? (long)z.total_out : -1;
    inflateEnd(&z);
    return got;
}
struct Opts { char b[64]; };
struct Alignments { size_t input, output, temp; };
enum { Scatter32, Scatter64, Resolve, Check, Fill, NKernels };
void* kernel[NKernels];
}  // namespace

// The kernels themselves, as C++: a thread of a block at a time
#define __global__
#define __device__
#define __forceinline__ inline
struct Dim { unsigned int x; };
static thread_local Dim blockIdx, threadIdx, blockDim, gridDim;
// f of 0 to n-1, by up to 4 threads, as a GPU does them beside each other: one after the other they took most of the tests' time. (The three others are made once
// and stay: the tests count the process's threads. While they work for one stream's call another's goes on alone)
struct Team {
    std::mutex one, m;
    std::condition_variable go, done;
    const std::function<void()>* job = nullptr;
    unsigned turn = 0;
    int left = 0, others = 0;
    const pid_t made = getpid();   // (a forked child has none of the three)
    Team(){
        others = (int)std::min(4u, std::max(1u, std::thread::hardware_concurrency()))-1;
        for(int i = 0; i < others; i++) std::thread([this]{
            std::unique_lock<std::mutex> l(m);
            for(unsigned seen = 0;;){
                go.wait(l, [&]{ return turn != seen; });
                seen = turn;
                const std::function<void()> &f = *job;
                l.unlock();
                f();
                l.lock();
                if(!--left) done.notify_one();
            }
        }).detach();
    }
    void run(const std::function<void()> &f){
        if(getpid() != made){ f(); return; }
        std::unique_lock<std::mutex> mine(one, std::try_to_lock);
        if(!mine || !others){ f(); return; }
        { std::lock_guard<std::mutex> l(m); job = &f; left = others; turn++; }
        go.notify_all();
        f();
        std::unique_lock<std::mutex> l(m);
        done.wait(l, [&]{ return !left; });
    }
};
static Team* team(){ static Team* const t = new Team; return t; }   // (one for all that is spread, whatever its type)
template<class F> static void spread(const size_t n, const F &f){
    std::atomic<size_t> next{0};
    const std::function<void()> work = [&]{ for(size_t i; (i = next++) < n; ) f(i); };
    if(n > 1) team()->run(work); else work();
}
template<typename T, typename U> static T atomicAdd(T* p, U v){ const T w = *p; *p = w+(T)v; return w; }
template<typename T, typename U> static T atomicMin(T* p, U v){ const T w = *p; if((T)v < w) *p = (T)v; return w; }
template<typename T, typename U> static T atomicOr(T* p, U v){ const T w = *p; *p = w|(T)v; return w; }
static int __syncthreads_or(int v){ return v; }
#ifndef KERNELS
#define KERNELS "../src/gpu/kernels.cu"
#endif
#include KERNELS

extern "C" {
// ---- for the test
struct StandinState {
    size_t free, libBytes, libPinned, pinCost, low;
    uint64_t libHash;                                   // (of the sizes of the library's GPU buffers, whatever their order)
    long libBuffers, streams, events, bad, counts[6];
    long early;                                         // (of counts' questions for the free memory: those before the first kernel)
};
void standinProgram(const int on){ program = on != 0; }
void standinFree(const size_t freeB){ Lock g; deviceBytes = held()+freeB; low = freeB; }
// (the next check of nvCOMP's output that has a guard beside the last one finds its first one changed. Returns whether that is still to come)
static bool spoil = false;
int standinSpoil(const int on){ Lock g; const bool was = spoil; spoil = on != 0; return was; }
void standinReserve(const size_t b){ Lock g; reserveBytes = b; }
void standinArea(const size_t n){ Lock g; areaNeed = n; areaThere = false; areaLost = areaRefused = 0; }
void standinAreaState(long* lost, long* refused){ Lock g; *lost = areaLost; *refused = areaRefused; }
size_t standinAtLaunch(){ Lock g; return atLaunch; }
// (f runs once, as the kernel of that number, from 1 in names' order, is about to be launched the next time: what the program does at that moment)
static std::atomic<void (*)()> before{nullptr};
static std::atomic<int> beforeKernel{0};
// (k: from 1 on, the kernel in the order of its names; 0: any)
void standinBefore(const int k, void (*f)()){ beforeKernel = k; before = f; }
// (f runs each time, on the thread that calls, where reads side by side wait for each other: with a kernel's number as it is about to be launched, and with 0 as an event is
// recorded on the default stream, which a read given no stream does first of all once it counts as under way beside the others)
static std::atomic<void (*)(int)> each{nullptr};
void standinEach(void (*f)(int)){ each = f; }
void standinRefuseAt(const long k){ Lock g; refuseAt = k; }
// (from now on every launch of the kernel of that number, from 1 in names' order, fails, or every launch with 6; every copy to the GPU with
// copies. Not the k-th launch: a read that borrows launches others than one that does not, so that would be another failure)
void standinFail(const long which, const long copies){ Lock g; failKernel = which; failCopy = copies; }
void standinLie(const size_t bytes){ Lock g; lie = bytes; }   // the driver says so much more is free than it gives
void standinPinMost(const size_t n){ Lock g; pinMost = n; }   // (a larger piece of pinned memory is refused; 0: none)
void standinPinSum(const size_t n){ Lock g; pinSum = n; }     // (one with which the library's would come to more is refused; 0: none)
void standinLastPage(const int given){ Lock g; lastPage = given != 0; }
void standinCost(const int how, const size_t step){ Lock g; cost = how; pinStep = step; }
void standinPlace(const int on){ place = on != 0; }
void standinLag(const int n){ lag = n; }
static bool lazy = false;
void standinLazy(const int on){ lazy = on != 0; }        // (a wait for an event runs no more of the queued work than it needs to)
// (each buffer of the library's, of the GPU's memory or pinned, takes so many ms to make and to free)
void standinMaking(const double ms){ makes = (useconds_t)(1e3*ms); }
void standinLooking(const double ms){ freeTakes = (useconds_t)(1e3*ms); }   // the library's calls for the free memory take that long
// (on: the work queued now never ends, and what is queued on other streams runs again; 0: it ends)
void standinEndless(const int on){ Lock g; endless.clear(); if(on) for(const auto &q : queues) if(!q.second.empty() && (uintptr_t)q.first > 2) endless[q.first] = true; stallAfter = -1; runAll(); }
void standinStall(const long after){ Lock g; stallAfter = after; if(after < 0) runAll(); }
// (work of the program's on its stream, the default one, that takes so many ms from now: standinBusy, with the clock below)
void standinBusy(double ms);
long standinOrdered(){ Lock g; return ordered; }
long standinBeside(){ Lock g; return beside; }
// (the calls that were queued while another stream had one of its own queued, in whatever memory)
// (what the library has called until now: equal for two processes whose calls were the same, each of the same size)
uint64_t standinCalls(){ Lock g; return said; }
long standinAtOnce(){ Lock g; return atOnce; }
// (that stream is being captured into a graph; the next k-th wait of a stream for an event fails)
static int captured = 0;
static long failWait = 0;
void standinCapture(const int on){ Lock g; captured = on; }
void standinFailWait(const long k){ Lock g; failWait = k; }
static long looks = 0;
long standinLooks(){ Lock g; return looks; }   // (how often a call asked whether a stream is captured, which each does as it starts)
int cuStreamIsCapturing(void* s, int* status){ Lock g; looks++; *status = !s && captured ? 1 : 0; return 0; }
// (how often the current context was asked for)
std::atomic<long> currentAsked{0};
long standinCurrentAsked(){ return currentAsked; }
long standinQueued(){ Lock g; long n = 0; for(auto &q : queues) n += (long)q.second.size(); return n; }
// (memory of the program's that the calls from now on may use, and no more)
void standinLend(const Ptr p, const size_t n){ Lock g; lent.push_back({p, n, 0}); }
// (standinTake: how many times GPU work used it)
long standinTake(const Ptr p){ Lock g; for(size_t i = 0; i < lent.size(); i++) if(lent[i].p == p){ const long n = lent[i].uses; lent.erase(lent.begin()+(long)i); return n; } return 0; }
// (whether work that is queued still uses it)
int standinUses(const Ptr p, const size_t n){
    Lock g;
    for(auto &q : queues) for(auto &o : q.second) for(auto &u : o.uses) if(u.p < p+n && p < u.p+u.n) return 1;
    return 0;
}
// (whether there is queued work, and all of it such that uses no memory: the launch of nothing that comes before a new stream's first one, say)
int standinNone(){ Lock g; bool any = false; for(auto &q : queues) for(auto &o : q.second){ if(!o.uses.empty()) return 0; any = true; } return any; }
const char* standinBadWhat(){ return badWhat; }
void standinLow(){ Lock g; low = freeNow(); }
void standinState(StandinState* s, const int clear){
    Lock g;
    s->free = freeNow(); s->libBytes = 0; s->libHash = 0; s->libBuffers = 0;
    for(auto &b : blocks) if(!b.second.program){
        s->libBytes += b.second.big ? (b.second.bytes+page-1)/page*page : b.second.bytes;
        uint64_t h = b.second.bytes*0x9E3779B97F4A7C15ull; h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
        s->libHash += h; s->libBuffers++;
    }
    s->libBytes += sharedBytes;
    s->libPinned = pinnedLib; s->pinCost = pinCost(); s->low = low; s->streams = counts[6]; s->events = counts[7]; s->bad = bad;
    for(int k = 0; k < 6; k++){ s->counts[k] = counts[k]; if(clear) counts[k] = 0; }
    s->early = early;
    if(clear){ low = freeNow(); early = launches = 0; }
}
// (the sizes of the library's GPU buffers above 1 MiB, in KiB)
void standinList(char* to, const size_t n){
    Lock g;
    std::vector<size_t> v;
    for(auto &b : blocks) if(!b.second.program && b.second.big) v.push_back(b.second.bytes >> 10);
    std::sort(v.begin(), v.end());
    size_t o = 0; to[0] = 0;
    for(size_t x : v) if(o+16 < n) o += (size_t)std::snprintf(to+o, n-o, "%s%zu", o ? "+" : "", x);
}

// ---- the process's clock (steady_clock's): the library acts by it (for 1 s after nvCOMP's start found no room it does not ask again), so what a read
// does would depend on the machine's speed. From standinClock on, slow times slower than it is, and standinWait's milliseconds later. Slowed so, it goes on by steps, so that what a read
// takes is counted, not timed: standinSteps' milliseconds for each MiB that a read places and for each look at an event, before it answers. standinClock(1): at its own pace again, never back
static std::atomic<int64_t> clockFrom{0}, clockMore{0};
static std::atomic<int64_t> placeStep{0}, lookStep{0}, readStep{0};
static std::atomic<int> clockSlow{0};
static int64_t realNow(){ timespec t; syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec*1000000000+t.tv_nsec; }
void standinClock(const int slow){ clockFrom = realNow(); clockSlow = slow; }
void standinWait(const double ms){ clockMore += (int64_t)(1e6*ms); }
void standinSteps(const double placed, const double look){ placeStep = (int64_t)(1e6*placed); lookStep = (int64_t)(1e6*look); }
// (and so many ms for each time that somebody reads the clock: what the library does between two of its readings takes no counted time else)
void standinReading(const double ms){ readStep = (int64_t)(1e6*ms); }
static int64_t clockNow(){ return clockSlow ? clockFrom+(realNow()-clockFrom)/clockSlow+clockMore : realNow(); }
int clock_gettime(clockid_t c, timespec* t) noexcept{
    if(c != CLOCK_MONOTONIC || !clockSlow) return (int)syscall(SYS_clock_gettime, c, t);
    clockMore += readStep;
    const int64_t n = clockNow();
    t->tv_sec = n/1000000000; t->tv_nsec = n%1000000000;
    return 0;
}

static void holdUp(const useconds_t us){ if(clockSlow > 1) clockMore += 1000*(int64_t)us; else usleep(us); }

static int64_t busyUntil = 0;                           // (by the process's clock)
void standinBusy(const double ms){ const int64_t until = clockNow()+(int64_t)(1e6*ms); { Lock g; busyUntil = std::max(busyUntil, until); } push(nullptr, "wait", {}, [until]{ return clockNow() >= until; }); }
// (the GPU busy with somebody else's work from the next check of a new room on, as it queues its first fill: for so many ms the check's fills do not run, its copies, and the library's
// other work; -1: until this is called again, 0: they do. standinHoldNow: all from now on. By standinClock's counted time each look at a stream or an event takes half a
// millisecond meanwhile)
static double holdMs[3] = {0, 0, 0};
static void lookHeld(){ if(!program && clockSlow > 1 && (heldNow(0) || heldNow(1) || heldNow(2))) clockMore += 500000; }
void standinHold(const double fills, const double copies, const double others){
    Lock g;
    const double ms[3] = {fills, copies, others};
    for(int k = 0; k < 3; k++){ holdMs[k] = ms[k]; heldTo[k] = 0; }
    runAll();
}
static void holdFrom(const double (&ms)[3]){
    for(int k = 0; k < 3; k++) if(ms[k]) heldTo[k] = ms[k] < 0 ? ForGood : clockNow()+(int64_t)(1e6*ms[k]);
    for(const int64_t to : heldTo) if(to != ForGood) busyUntil = std::max(busyUntil, to);
}
void standinHoldNow(const double ms){ Lock g; const double all[3] = {ms, ms, ms}; holdFrom(all); }
// (what waits for all GPU work waits for that too)
static void drain(){ for(int64_t n = busyUntil-clockNow(); n > 0; n = busyUntil-clockNow()) if(clockSlow > 1) clockMore += n; else usleep((useconds_t)(n/1000+1)); runAll(); }

// ---- the driver
int cuInit(unsigned){ return 0; }
int cuDriverGetVersion(int* v){ *v = 12080; return 0; }
int cuGetErrorString(int r, const char** s){ *s = r == 2 ? "out of memory" : "a stand-in error"; return 0; }
int cuMemAlloc_v2(Ptr* p, size_t n){
    noteCall("make", n);
    making();
    Lock g;
    const bool big = n > page/2;
    if(areaThere && freeNow() < (big ? (n+page-1)/page*page : n)){ areaThere = false; areaLost++; }
    const size_t was = held(), b = big ? (n+page-1)/page*page : n;
    const bool refused = big && !program && refuseAt && !--refuseAt;
    (big ? bigBytes : smallBytes) += b;
    void* q = refused || (held() > was && held()+(lastPage ? 0 : page)+(program ? 0 : reserveBytes) > deviceBytes) ? MAP_FAILED :
              mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if(q == MAP_FAILED){
        (big ? bigBytes : smallBytes) -= b;
        if(!program) counts[1]++;
        if(trace) std::fprintf(stderr, "STANDIN %s refused %.2f, free %.2f\n", program ? "program" : "library", (double)n/M, (double)freeNow()/M);
        return 2;
    }
    blocks[(uint64_t)(uintptr_t)q] = {n, big, program};
    *p = (uint64_t)(uintptr_t)q;
    if(!program) counts[0]++;
    low = std::min(low, freeNow());
    if(trace) std::fprintf(stderr, "STANDIN %s made %.4f, free %.2f\n", program ? "program" : "library", (double)n/M, (double)freeNow()/M);
    return 0;
}
// (nvCOMP's decompressors cannot start: each call for one says so, and queues nothing. From the first on another program takes the device's free memory, but
// for left bytes, and what the library frees)
static long noStart = -1, noStarts = 0;
static void takenByOthers(){ if(noStarts) deviceBytes = std::min(deviceBytes, held()+(size_t)noStart); }
int cuMemFree_v2(Ptr p){
    making();
    Lock g;
    // (a free waits for the context's work: beside work that never ends it would not return. The program's own may: it gives back what it likes)
    if(stuck()){ if(!program) isBad("cuMemFree beside work that does not end", p); } else drain();
    auto it = blocks.find(p);
    if(it == blocks.end()){ isBad("cuMemFree of what is not there", p); return 1; }
    if(it->second.roomy){ isBad("cuMemFree of a buffer with room around it", p); return 1; }
    if(it->second.program != program) isBad("cuMemFree of the other side's memory", p);
    const size_t n = it->second.bytes;
    noteCall("free", n);
    if(it->second.big) bigBytes -= (n+page-1)/page*page;
    else smallBytes -= n;
    if(!program) counts[2]++;
    if(trace) std::fprintf(stderr, "STANDIN %s freed %.4f, free %.2f\n", program ? "program" : "library", (double)n/M, (double)freeNow()/M);
    munmap((void*)(uintptr_t)p, n);
    blocks.erase(it);
    if(!program) takenByOthers();
    return 0;
}
int cuMemGetInfo_v2(size_t* f, size_t* t){ noteCall("ask", 0); if(freeTakes && !program) holdUp(freeTakes); Lock g; *f = freeNow()+lie; *t = deviceBytes; counts[3]++; early += !launches; return 0; }
// (the next so many questions for a buffer's ID fail, with an error that is not the one of a buffer that is gone)
static long noAnswer = 0;
void standinNoAnswer(const long n){ Lock g; noAnswer = n; }
static Ptr resets = 0;                                  // (a buffer's ID: another one after a reset, at the same address too)
// (how often the library asked about a stream or a buffer; and about a stream of a context that was reset)
static long asked = 0, goneAsked = 0;
long standinAsked(){ Lock g; return asked; }
long standinGoneAsked(){ Lock g; return goneAsked; }
int cuPointerGetAttribute(void* out, int what, Ptr p){
    Lock g;
    asked += !program;
    auto it = blocks.upper_bound(p);
    if(it == blocks.begin() || (--it, p >= it->first+it->second.bytes)) return 1;
    if(what == 7 && noAnswer && !program){ noAnswer--; return 999; }
    if(what == 1) *(void**)out = theCtx;
    else if(what == 2) *(unsigned*)out = 2;
    else if(what == 7) *(Ptr*)out = it->first+resets;
    else if(what == 9) *(int*)out = 0;
    else return 1;
    return 0;
}
int cuCtxGetCurrent(void** c){ currentAsked++; *c = current; return 0; }
int cuCtxSetCurrent(void* c){ current = c; return 0; }
int cuCtxPushCurrent_v2(void* c){ current = c; return 0; }
int cuCtxPopCurrent_v2(void** c){ *c = current; current = nullptr; return 0; }
int cuCtxGetDevice(int* d){ *d = 0; return 0; }
int cuDeviceGet(int* d, int){ *d = 0; return 0; }
int cuDevicePrimaryCtxRetain(void** c, int){ *c = theCtx; return 0; }
static std::atomic<long> attributes{0};
long standinAttributes(){ return attributes; }   // (how often the driver was asked about the device)
// (STANDIN_CC: the compute capability's major number, else 8)
int cuDeviceGetAttribute(int* v, int what, int){
    attributes++;
    const char* cc = std::getenv("STANDIN_CC");
    *v = what == 75 ? cc ? std::atoi(cc) : 8 : what == 16 ? 108 : what == 13 ? 1410000 : 0;
    return 0;
}
int cuModuleLoadDataEx(void** o, const void*, unsigned, int*, void**){ *o = handle(); return 0; }
int cuModuleGetFunction(void** o, void*, const char* name){
    static const char* const names[NKernels] = {"cz_scatter32", "cz_scatter64", "cz_resolve", "cz_check", "cz_fill"};
    *o = handle();
    for(int k = 0; k < NKernels; k++) if(!std::strcmp(name, names[k])) kernel[k] = *o;
    return 0;
}
static uint64_t placedFrom = 0;
uint64_t standinPlaced(){ Lock g; return placedFrom; }   // (the bytes that kernels were asked to place from the host's memory, whether they have run or not)
// (the next check of the marks finds one changed: 1, one of those before the last, 2, the last)
static int guardSays = 0;
void standinGuard(const int which){ Lock g; guardSays = which; }
int cuLaunchKernel(void* f, unsigned grid, unsigned, unsigned, unsigned threads, unsigned, unsigned, unsigned, void* st, void** v, void**){
    int k = 0, says = 0;
    while(k < NKernels && f != kernel[k]) k++;
    if(!beforeKernel || k+1 == beforeKernel) if(void (*const now)() = before.exchange(nullptr)) now();
    if(void (*const now)(int) = each.load()) now(k+1);
    {
        Lock g;
        atLaunch = 0;
        for(const auto &b : blocks) if(!b.second.program) atLaunch += b.second.bytes;
        if(areaNeed && !areaThere){ if(freeNow() < areaNeed){ areaRefused++; return 2; } areaThere = true; }
    }
    if(k == Check){ Lock g; std::swap(guardSays, says); }
    { Lock g; launches++; if(failKernel && (failKernel > NKernels || failKernel == k+1)) return 999; }
    if(k == NKernels) return push(st, "another kernel", {}, []{ return true; });
    static const int n[NKernels] = {18, 18, 13, 13, 5};
    static const size_t scatter[18] = {8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4}, fill[5] = {8, 8, 4, 8, 8};
    std::vector<uint64_t> a(18, 0);
    for(int i = 0; i < n[k]; i++) std::memcpy(&a[i], v[i], k < 2 ? scatter[i] : k == Fill ? fill[i] : 8);
    if(k < 2){
        // (the tables of what the CPU decompressed are in pinned memory as well: the elements of each piece, and their size)
        Lock g;
        auto p = pins.upper_bound(a[1]);
        if(p != pins.begin() && a[1] < (--p)->first+p->second.bytes) for(unsigned b = 0; b < grid; b++) placedFrom += ((const unsigned*)(uintptr_t)a[1])[b]*a[15];
    }
    std::vector<Use> uses;
    // (the bytes on the host, and the decoded ones: a part may have none of either)
    if(k < 2) for(int i = 0; i < 14; i++){ if(i < 12 || a[i]) uses.push_back({a[i], 1}); }
    else if(k == Resolve){ if(a[6]) for(int i = 0; i < 4; i++) uses.push_back({a[i], (size_t)a[6]*8}); if(a[8]) uses.push_back({a[7], (size_t)a[8]*8}); }
    else if(k == Check){ if(a[3]) for(int i = 0; i < 3; i++) uses.push_back({a[i], (size_t)a[3]*(i ? 8 : 4)}); if(a[3]) uses.push_back({a[4], 16});
                          if(a[7]){ uses.push_back({a[6], (size_t)a[7]*8}); uses.push_back({a[8], 16}); } }
    else uses.push_back({a[0], (size_t)(a[1]*(uint64_t)(int)a[2])});
    // (the decode buffer: nvCOMP writes into it from here on, the tables alone name where)
    if(k == Resolve && useRoom){ Lock g; useRoom(a[5]); }
    static const char* const what[NKernels] = {"scatter", "scatter", "resolve", "check", "fill"};
    return push(st, what[k], uses, [=]{
        if(!place) return true;
        blockDim.x = threads; gridDim.x = grid;
        const std::vector<uint64_t> &b = a;
        if(says) ((unsigned long long*)(uintptr_t)b[8])[says-1]++;
        // (the marks behind the decoded blocks, each 16 bytes: in memory that the call may use)
        if(k == Resolve) for(uint64_t i = 0; i < b[8]; i++){
            const long was = bad;
            good({b[5]+((const uint64_t*)(uintptr_t)b[7])[i], 16}, "a mark behind the decoded blocks");
            if(bad != was) return true;
        }
        if(k < 2 && placeStep){
            uint64_t n = 0;
            for(unsigned i = 0; i < grid; i++) n += ((const unsigned*)(uintptr_t)b[1])[i]*b[15];
            clockMore += (int64_t)((double)n/M*(double)placeStep);
        }
        // (what each piece is placed from: from the host's bytes, or from the decoded ones)
        if(k < 2) for(unsigned i = 0; i < grid; i++){
            const uint64_t from = ((const uint64_t*)(uintptr_t)b[0])[i];
            const long was = bad;
            good({(from >> 63) ? b[12]+(from & ~(uint64_t(1) << 63)) : b[13]+from, (size_t)(((const unsigned*)(uintptr_t)b[1])[i]*b[15])}, "a piece's bytes");
            if(bad != was) return true;
        }
        #define A(i, T) (T)b[i]
        #define RUN(NAME) NAME(A(0, const Ptr*), A(1, const unsigned*), A(2, const Ptr*), A(3, const unsigned*), A(4, const unsigned char*), \
                               A(5, const unsigned*), A(6, const long long*), A(7, const Ptr*), A(8, const long long*), A(9, const long long*), \
                               A(10, const long long*), A(11, const int*), A(12, const unsigned char*), A(13, const unsigned char*), \
                               (int)b[14], (int)b[15], (int)b[16], (int)b[17])
        if(k < 2) spread(grid, [&](const size_t block){
            blockDim.x = threads; gridDim.x = grid; blockIdx.x = (unsigned)block;
            for(threadIdx.x = 0; threadIdx.x < threads; threadIdx.x++) if(k == Scatter32) RUN(cz_scatter32); else RUN(cz_scatter64);
        });
        else for(blockIdx.x = 0; blockIdx.x < grid; blockIdx.x++) for(threadIdx.x = 0; threadIdx.x < threads; threadIdx.x++){
            if(k == Resolve) cz_resolve(A(0, const Ptr*), A(1, const Ptr*), A(2, Ptr*), A(3, Ptr*), b[4], b[5], b[6],
                                                  A(7, const Ptr*), b[8], b[9], b[10], b[11], b[12]);
            else if(k == Check){
                { Lock g; if(spoil && b[7] > 1 && !blockIdx.x && !threadIdx.x){ *((unsigned char*)(uintptr_t)b[5]+*(A(6, const Ptr*))) ^= 1; spoil = false; } }
                cz_check(A(0, const int*), A(1, const Ptr*), A(2, const Ptr*), b[3], A(4, Ptr*),
                                              b[5], A(6, const Ptr*), b[7], A(8, Ptr*), b[9], b[10], b[11], b[12]);
            }
            else cz_fill(A(0, unsigned char*), b[1], (int)b[2], b[3], b[4]);
        }
        #undef RUN
        #undef A
        return true;
    });
}
// The context reset: its GPU buffers are gone, but for those with room around them, whose memory is the device's; so is the work queued on its streams
void standinReset(){
    Lock g;
    resets++;
    // (but for what never ends: it goes on in the memory that is left)
    for(auto &q : queues) if((uintptr_t)q.first > 2){ if(endless.count(q.first)) for(Op &o : q.second) orphans.push_back(std::move(o)); q.second.clear(); }
    endless.clear();
    for(const auto &q : queues) if((uintptr_t)q.first > 2) gone[q.first] = true;
    for(const auto &e : events) gone[e.first] = true;
    for(auto b = blocks.begin(); b != blocks.end(); ){
        if(b->second.program || b->second.roomy){ ++b; continue; }
        if(b->second.big) bigBytes -= (b->second.bytes+page-1)/page*page;
        else smallBytes -= b->second.bytes;
        munmap((void*)(uintptr_t)b->first, b->second.bytes);
        b = blocks.erase(b);
    }
}
// (zstd frames that decompressions were given, and those of them that did not fill their room; and set to none)
static long framesGiven = 0, framesWrong = 0;
void standinFrames(long* given, long* wrong){ Lock g; *given = framesGiven; *wrong = framesWrong; framesGiven = framesWrong = 0; }

#ifdef STANDIN_ROOM
// ---- the driver's virtual memory calls: memory files mapped at many addresses. A buffer's own memory is told from what lies around it by its handle, which
// is given back before its range is made accessible
struct Handle { int file; size_t bytes; };
struct Piece { size_t bytes; int file; };
struct File { long users; size_t bytes; bool named; };  // (named: its handle is still there)
static std::map<Ptr, Handle> handles;
static std::map<Ptr, size_t> ranges;
static std::map<Ptr, Piece> maps;
static std::map<int, File> files;
static long roomRefuse = 0, roomCalls = 0, roomsMade = 0, roomsGone = 0;
static const char* refusedWhat = "";
static bool refusedNow(const char* const what){ if(program || ++roomCalls != roomRefuse) return false; refusedWhat = what; return true; }
static void shareAnew(){ sharedBytes = 0; for(const auto &f : files) if(f.second.named) sharedBytes += f.second.bytes; }
static void letFile(const int f){ if(--files[f].users) return; bigBytes -= files[f].bytes; files.erase(f); close(f); }
static std::set<Ptr> usedRanges;                        // (those that work other than the check used)
static std::map<Ptr, size_t>::iterator rangeOf(const Ptr p){ auto r = ranges.upper_bound(p); return r == ranges.begin() || (--r, p >= r->first+r->second) ? ranges.end() : r; }
static const bool roomSet = (inRoom = [](const Ptr p, const size_t n){ const auto r = rangeOf(p); return r != ranges.end() && p+n <= r->first+r->second; }) != nullptr &&
                            (useRoom = [](const Ptr p){ const auto r = rangeOf(p); if(r != ranges.end()) usedRanges.insert(r->first); }) != nullptr;
// (the check of a new buffer with room, which fills and copies in it: 0 as the driver does it, 1 the room lies on the buffer's own memory, more: its work ends only after
// so many milliseconds; f is called before its first fill. How many buffers were checked)
static int checkHow = 0;
static long checks = 0;
static void (*atCheck)() = nullptr;
static std::set<Ptr> checked;
void standinCheck(const int how, void (*f)()){ Lock g; checkHow = how; atCheck = f; }
long standinChecks(){ Lock g; return checks; }
static std::function<bool()> checkFill(const Ptr d, const unsigned char v, const size_t n){
    void (*f)() = nullptr;
    bool first = false;
    int64_t until = 0;
    Ptr own = 0;
    size_t bytes = 0;
    {
        Lock g;
        const Ptr from = rangeOf(d)->first;
        if(checked.insert(from).second){
            checks++;
            first = true;
            std::swap(f, atCheck);
            if(checkHow > 1) busyUntil = std::max(busyUntil, clockNow()+1000000*(int64_t)checkHow);
        }
        if(checkHow > 1) until = busyUntil;
        const auto b = blocks.lower_bound(from);
        if(checkHow == 1 && !(d >= b->first && d < b->first+b->second.bytes)){ own = b->first; bytes = std::min(n, b->second.bytes); }
    }
    if(f) f();
    if(first){ Lock g; holdFrom(holdMs); for(double &ms : holdMs) ms = 0; }
    return [=]{
        if(clockNow() < until) return false;
        std::memset((void*)(uintptr_t)d, v, n);
        if(own) std::memset((void*)(uintptr_t)own, v, bytes);
        return true;
    };
}
static const bool fillSet = (fillsRoom = checkFill) != nullptr;
// (which call it was that was refused last)
const char* standinRoomRefused(){ Lock g; return refusedWhat; }
// (the k-th of these calls from now fails, 0: none; how many there were since then, how many buffers were made with room, what of it all is there)
void standinRoomRefuse(const long k){ Lock g; roomRefuse = k; roomCalls = 0; }
long standinRoomCalls(){ Lock g; return roomCalls; }
long standinRoomsMade(){ Lock g; return roomsMade; }
long standinRoomsGone(){ Lock g; return roomsGone; }
long standinRoomLeft(){ Lock g; return (long)(handles.size()+ranges.size()+maps.size()+files.size()); }
// (the bytes of the largest block repeated in the rooms there are, 0: none)
size_t standinRoomBlock(){ Lock g; size_t n = 0; for(const auto &h : handles) n = std::max(n, h.second.bytes); return n; }
int cuMemAddressReserve(Ptr* p, size_t n, size_t, Ptr, unsigned long long){
    Lock g;
    if(refusedNow("reserve")) return 801;
    void* const q = mmap(nullptr, n+page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if(q == MAP_FAILED) return 2;
    const Ptr from = (Ptr)(uintptr_t)q, a = (from+page-1)/page*page;
    if(a > from) munmap(q, a-from);
    munmap((void*)(uintptr_t)(a+n), from+page-a);
    ranges[*p = a] = n;
    return 0;
}
int cuMemAddressFree(Ptr p, size_t n){
    Lock g;
    auto r = ranges.find(p);
    auto x = maps.lower_bound(p);
    if(r == ranges.end() || r->second != n || (x != maps.end() && x->first < p+n)){ isBad("cuMemAddressFree of what is not there, or is mapped", p); return 1; }
    ranges.erase(r);
    usedRanges.erase(p);
    checked.erase(p);
    roomsGone++;
    munmap((void*)(uintptr_t)p, n);
    return 0;
}
int cuMemCreate(Ptr* h, size_t n, const void*, unsigned long long){
    Lock g;
    if(n % page){ isBad("cuMemCreate of no whole pages", n); return 1; }
    if(refusedNow("create") || held()+n+(lastPage ? 0 : page)+reserveBytes > deviceBytes){ counts[1]++; return 2; }
    const int f = memfd_create("room", 0);
    if(f < 0 || ftruncate(f, (off_t)n)) return 999;
    bigBytes += n;
    files[f] = {1, n, true};
    handles[*h = (Ptr)(uintptr_t)handle()] = {f, n};
    low = std::min(low, freeNow());
    shareAnew();
    return 0;
}
int cuMemRelease(Ptr h){
    Lock g;
    auto x = handles.find(h);
    if(x == handles.end()){ isBad("cuMemRelease of what is not there", h); return 1; }
    const int f = x->second.file;
    handles.erase(x);
    files[f].named = false;
    letFile(f);
    shareAnew();
    return refusedNow("release") ? 1 : 0;
}
int cuMemMap(Ptr p, size_t n, size_t, Ptr h, unsigned long long){
    Lock g;
    if(refusedNow("map")) return 1;
    auto x = handles.find(h);
    if(x == handles.end() || n > x->second.bytes || n % page || p % page) return 1;
    if(mmap((void*)(uintptr_t)p, n, PROT_NONE, MAP_SHARED | MAP_FIXED | MAP_NORESERVE, x->second.file, 0) == MAP_FAILED) return 999;
    files[x->second.file].users++;
    maps[p] = {n, x->second.file};
    return 0;
}
int cuMemSetAccess(Ptr p, size_t n, const void*, size_t){
    Lock g;
    if(refusedNow("access")) return 801;
    if(mprotect((void*)(uintptr_t)p, n, PROT_READ | PROT_WRITE)) return 1;
    for(auto x = maps.lower_bound(p); x != maps.end() && x->first < p+n; ++x) if(!files[x->second.file].named) blocks[x->first] = {x->second.bytes, true, false, true};
    roomsMade++;
    counts[0]++;
    return 0;
}
int cuMemUnmap(Ptr p, size_t n){
    Lock g;
    // (it waits for no work: none of the library's may be queued; beside a buffer that nothing but its check used, none of that)
    const auto uses = [&](const Op &o){ for(const Use &u : o.uses) if(u.p < p+n && u.p+u.n > p) return true; return false; };
    const bool any = usedRanges.count(p) > 0;
    for(const auto &q : queues) for(const Op &o : q.second)
        if((uintptr_t)q.first > 2 && std::strcmp(o.what, "wait") && std::strcmp(o.what, "event") && (any || uses(o))){ isBad("cuMemUnmap beside work that is queued", p); break; }
    for(const Op &o : orphans) for(const Use &u : o.uses) if(u.p < p+n && u.p+u.n > p){ isBad("cuMemUnmap of memory that work of a context found reset uses", p); break; }
    if(refusedNow("unmap")) return 1;
    counts[2]++;
    for(auto x = maps.lower_bound(p); x != maps.end() && x->first < p+n; ){
        blocks.erase(x->first);
        letFile(x->second.file);
        x = maps.erase(x);
    }
    mmap((void*)(uintptr_t)p, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    return 0;
}
int cuMemGetAllocationGranularity(size_t* n, const void*, int){ *n = page; Lock g; return refusedNow("granularity") ? 801 : 0; }
#endif

static std::multimap<size_t, void*> spare;              // (freed pinned memory, handed out again: making it takes time)
int cuMemHostAlloc(void** p, size_t n, unsigned){
    noteCall("pin", n);
    making();
    Lock g;
    if(!program && ((pinMost && n > pinMost) || (pinSum && pinnedLib+n > pinSum))) return 2;
    if(!program) counts[5]++;
    auto it = spare.lower_bound(n);
    size_t bytes = n;
    if(it != spare.end() && it->first <= 2*n+M){ *p = it->second; bytes = it->first; spare.erase(it); }
    else{
        void* q = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if(q == MAP_FAILED) return 2;
        *p = q;
    }
    // (counted as asked for: what is spare is the stand-in's own business)
    pins[(uint64_t)(uintptr_t)*p] = {n, bytes, program};
    pinnedBytes += n;
    if(!program) pinnedLib += n;
    takeForPins();
    return 0;
}
int cuMemFreeHost(void* p){
    making();
    Lock g;
    if(stuck()) isBad("cuMemFreeHost beside work that does not end", (uint64_t)(uintptr_t)p); else drain();
    auto it = pins.find((uint64_t)(uintptr_t)p);
    if(it == pins.end()){ isBad("cuMemFreeHost of what is not there", (uint64_t)(uintptr_t)p); return 1; }
    results.erase(std::remove_if(results.begin(), results.end(), [&](const Result &r){ return r.p >= it->first && r.p < it->first+it->second.room; }), results.end());
    pinnedBytes -= it->second.bytes;
    if(!it->second.program) pinnedLib -= it->second.bytes;
    spare.insert({it->second.room, p});
    pins.erase(it);
    return 0;
}
// (of much, a word in every 512 bytes: a sum of all would take ms of the GPU's clock)
static uint64_t sumOf(const void* const s, const size_t n){
    uint64_t h = n, w = 0;
    for(size_t i = 0; i+8 <= n; i += n > 65536 ? 512 : 8){ std::memcpy(&w, (const char*)s+i, 8); h = (h^w)*0x9E3779B97F4A7C15ull; }
    if(n%8){ w = 0; std::memcpy(&w, (const char*)s+n/8*8, n%8); h = (h^w)*0x9E3779B97F4A7C15ull; }
    return h;
}
static long long sentBytes = 0;
long long standinSent(){ Lock g; return sentBytes; }   // (all bytes copied to the GPU so far)
int cuMemcpyHtoDAsync_v2(Ptr d, const void* s, size_t n, void* st){
    { Lock g; if(failCopy) return 999; sentBytes += (long long)n; }
    // (its bytes stay as they are until the copy has run)
    const uint64_t was = sumOf(s, n);
    return push(st, "copy to the GPU", {{d, n}, {(uint64_t)(uintptr_t)s, n}}, [=]{
        if(sumOf(s, n) != was) isBad("copy to the GPU: its bytes were changed before it ran", d);
        if(place) std::memcpy((void*)(uintptr_t)d, s, n);
        return true;
    });
}
int cuMemcpyDtoHAsync_v2(void* d, Ptr s, size_t n, void* st){
    // (the check of a new buffer with room reads some of it back into memory of its own that is not pinned)
    const bool check = inRoom && inRoom(s, n);
    if(!check){
        Lock g;
        const uint64_t p = (uint64_t)(uintptr_t)d;
        for(const Result &r : results) if(r.on != st && r.p < p+n && p < r.p+r.n) isBad("copy to the host: over another stream's that was not waited for", p);
        results.push_back({p, n, st, ++copied[st][0]});
    }
    return push(st, check ? "check" : "copy to the host", {{(uint64_t)(uintptr_t)d, check ? 0 : n}, {s, n}}, [=]{ std::memcpy(d, (void*)(uintptr_t)s, n); return true; });
}
int cuMemcpyDtoDAsync_v2(Ptr d, Ptr s, size_t n, void* st){
    return push(st, "copy on the GPU", {{d, n}, {s, n}}, [=]{ if(place) std::memmove((void*)(uintptr_t)d, (void*)(uintptr_t)s, n); return true; });
}
int cuMemsetD8Async(Ptr d, unsigned char v, size_t n, void* st){
    if(inRoom && inRoom(d, n)) return push(st, "check", {{d, n}}, fillsRoom(d, v, n));
    return push(st, "fill", {{d, n}}, [=]{ if(place || n < M) std::memset((void*)(uintptr_t)d, v, n); return true; });
}
// (no stream can be made from now on for want of memory)
static int noStream = 0;
void standinNoStream(const int on){ Lock g; noStream = on; }
int cuStreamCreate(void** o, unsigned){ noteCall("stream", 0); Lock g; if(noStream) return 2; counts[6]++; takeForStreams(); *o = handle(); queues[*o]; return 0; }
// (the next so many looks at a stream say that its work goes on, and to wait for it meanwhile is reported)
static long linger = 0;
void standinLinger(const long n){ Lock g; linger = n; }
int cuStreamSynchronize(void* s){ Lock g; if(gone.count(s)) return Destroyed; if(linger && !program) isBad("cuStreamSynchronize of a stream whose work goes on", 0); runAll(); if(stuck() && !queues[s].empty()) isBad("cuStreamSynchronize beside work that does not end", 0); else waited(s, copied[s][0]); return 0; }
int cuStreamQuery(void* s){ Lock g; asked += !program; if(gone.count(s)){ goneAsked += !program; return Destroyed; } lookHeld(); runAll(); if(linger && !program){ linger--; return 600; } if(!queues[s].empty()) return 600; waited(s, copied[s][0]); return 0; }
int cuStreamWaitEvent(void* s, void* e, unsigned){
    Lock g;
    if(gone.count(e) || gone.count(s)) return Destroyed;
    if(failWait && !--failWait) return 999;
    const long w = events[e].want;
    return push(s, "wait", {}, [=]{ auto it = events.find(e); return it == events.end() || it->second.done >= w; });
}
int cuEventCreate(void** o, unsigned){ Lock g; *o = handle(); events[*o] = Event(); counts[7]++; return 0; }
int cuEventRecord(void* e, void* s){
    if(!s) if(void (*const now)(int) = each.load()) now(0);
    Lock g;
    if(gone.count(e) || gone.count(s)) return Destroyed;
    if(!s && captured) isBad("an event recorded into a capture", 0);
    Event &v = events[e];
    const long w = ++v.want;
    v.polls = 0;
    v.on = s;
    v.at = copied[s][0];
    return push(s, "event", {}, [=]{ auto it = events.find(e); if(it != events.end()) it->second.done = std::max(it->second.done, w); return true; });
}
int cuEventSynchronize(void* e){ Lock g; if(gone.count(e)) return Destroyed; runAll(); const Event &v = events[e]; if(v.done < v.want) isBad("cuEventSynchronize beside work that does not end", 0); else waited(v.on, v.at); return 0; }
int cuEventQuery(void* e){
    Lock g;
    if(gone.count(e)) return Destroyed;
    Event &v = events[e];
    clockMore += lookStep;
    lookHeld();
    if(v.done >= v.want){ waited(v.on, v.at); return 0; }
    if(stallAfter < 0 && ++v.polls < lag) return 600;
    if(lazy) runStream(v.on, queues[v.on], &v);
    if(v.done < v.want) runAll();
    if(v.done < v.want) return 600;
    waited(v.on, v.at);
    return 0;
}
// (f runs once, as the library is next done with an event: what the program does just then)
static void (*atDone)() = nullptr;
void standinAtDone(void (*f)()){ Lock g; atDone = f; }
int cuEventDestroy_v2(void* e){ void (*f)() = nullptr; { Lock g; std::swap(f, atDone); } if(f) f(); Lock g; if(events.erase(e)) counts[7]--; return 0; }
int cuEventElapsedTime(float* t, void*, void*){ *t = 0; return 0; }

// ---- nvCOMP 6.1: zstd's temporary memory is 3.21 times the decoded bytes, gzip's 256 bytes a stream, lz4 and deflate need none
// (standinTemp: so many times them, for a size call that says less than the frames need: what is given is held against their headers)
static double tempTimes = 3.21;
void standinTemp(double times){ Lock g; tempTimes = times; }
// The k-th zstd decompression from now says that its first stream failed (0: none; -k: that one and every one after it)
static long errorAt = 0;
void standinError(const long k){ Lock g; errorAt = k; }
void standinNoStart(const long left){ Lock g; noStart = left; }
int nvcompGetProperties(uint32_t* p){ p[0] = 6100; p[1] = 12090; return 0; }
int nvcompBatchedZstdDecompressGetRequiredAlignments(Opts, Alignments* a){ *a = {1, 1, 1}; return 0; }
int nvcompBatchedLZ4DecompressGetRequiredAlignments(Opts, Alignments* a){ *a = {1, 1, 1}; return 0; }
// (STANDIN_AFFINE: with a part that does not grow with the bytes, so that a smaller part needs more for each)
int nvcompBatchedZstdDecompressGetTempSize(size_t n, size_t, Opts, size_t* temp, size_t total, void*){
    static const bool affine = std::getenv("STANDIN_AFFINE") != nullptr;
    *temp = affine ? (size_t)(2.9*(double)total)+2500000+4000*n : (size_t)(tempTimes*(double)total);
    return 0;
}
int nvcompBatchedLZ4DecompressGetTempSize(size_t, size_t, Opts, size_t* temp, size_t, void*){ *temp = 0; return 0; }
int nvcompBatchedDeflateDecompressGetRequiredAlignments(Opts, Alignments* a){ *a = {4, 1, 1}; return 0; }
int nvcompBatchedGzipDecompressGetRequiredAlignments(Opts, Alignments* a){ *a = {4, 1, 1}; return 0; }
int nvcompBatchedDeflateDecompressGetTempSize(size_t, size_t, Opts, size_t* temp, size_t, void*){ *temp = 0; return 0; }
int nvcompBatchedGzipDecompressGetTempSize(size_t n, size_t, Opts, size_t* temp, size_t, void*){ *temp = 256*n; return 0; }
enum How { ZstdFrames, Lz4Blocks, DeflateData, GzipFiles };
static int decompress(const How how, const void* const* from, const size_t* bytes, const size_t* room, size_t* got, const size_t n, void* temp,
                      const size_t tempBytes, void* const* to, int* status, void* st){
    const bool plain = how != ZstdFrames;
    static const char* const names[] = {"zstd", "lz4", "deflate", "gzip"};
    {
        Lock g;
        if(noStart >= 0){ noStarts++; takenByOthers(); return 1000; }
        counts[4]++;
        for(auto &q : queues) if(q.first != st && std::any_of(q.second.begin(), q.second.end(), [&](const Op &o){ return std::any_of(std::begin(names), std::end(names), [&](const char* const w){ return !std::strcmp(o.what, w); }); })){ atOnce++; break; }
    }
    std::vector<Use> uses{{(uint64_t)(uintptr_t)from, 8*n}, {(uint64_t)(uintptr_t)bytes, 8*n}, {(uint64_t)(uintptr_t)to, 8*n}, {(uint64_t)(uintptr_t)status, 4*n}};
    if(temp && tempBytes) uses.push_back({(uint64_t)(uintptr_t)temp, tempBytes});
    return push(st, names[how], uses, [=]{
        if(!place) return true;
        standin_zstdwork::Work w;
        for(size_t i = 0; i < n && !plain; i++) addFrame(w, static_cast<const uint8_t*>(from[i]), bytes[i], room[i]);
        // (64 bytes more than they need where it is less than the size call says: each frame counted)
        size_t asks = 0, all = 0;
        for(size_t i = 0; i < n; i++) all += room[i];
        if(!plain) nvcompBatchedZstdDecompressGetTempSize(n, 0, Opts{}, &asks, all, nullptr);
        const size_t needs = plain || !w.known ? 0 : workBytes(w, 6100, 0);
        if(tempBytes < needs || (needs && tempBytes < asks && tempBytes < needs+64)) {
            std::fprintf(stderr, "given %zu, needs %zu, asks %zu, %zu frames\n", tempBytes, needs, asks, n);
            isBad("less temporary memory than the frames need", tempBytes);
        }
        // (in lent memory the work memory comes behind the decoded blocks, and no pointers or results behind those. The stored bytes and the tables come
        // before them, or, of a part at the block's end, 1 MiB behind them at the least, as another part's memory does)
        auto of = [](const void* p) -> const Lent* { for(const Lent &l : lent) if((uint64_t)(uintptr_t)p >= l.p && (uint64_t)(uintptr_t)p < l.p+l.n) return &l; return nullptr; };
        if(const Lent* const l = temp && tempBytes ? of(temp) : nullptr){
            const void* dec = nullptr;
            for(size_t i = 0; i < n; i++) if(of(to[i]) == l && (!dec || to[i] < dec)) dec = to[i];
            if(dec && dec > temp) isBad("the decoded blocks behind the work memory", (uint64_t)(uintptr_t)dec);
            for(const void* p : {(const void*)from, (const void*)to, (const void*)got, (const void*)status})
                if(dec && p && p > dec && of(p) == l) isBad("pointers or results behind the decoded blocks", (uint64_t)(uintptr_t)p);
            ordered += dec != nullptr;
            // (another part in the same memory, whose copies and calls are queued already: 1 MiB behind these blocks at least)
            uint64_t end = 0;
            for(size_t i = 0; i < n; i++) if(of(to[i]) == l) end = std::max(end, (uint64_t)(uintptr_t)to[i]+room[i]);
            const auto close = [&](const void* p){ return dec && p > dec && of(p) == l && (uint64_t)(uintptr_t)p < end+M; };
            if(close(bytes) || close(room)) isBad("a table close behind the decoded blocks", (uint64_t)(uintptr_t)bytes);
            for(size_t i = 0; i < n; i++) if(close(from[i])) isBad("stored bytes close behind the decoded blocks", (uint64_t)(uintptr_t)from[i]);
            for(auto &q : queues) for(const Op &o : q.second){
                const bool copy = !std::strcmp(o.what, "copy to the GPU"), call = std::any_of(std::begin(names), std::end(names), [&](const char* const w){ return !std::strcmp(o.what, w); });
                for(size_t k = 0; dec && k < std::min<size_t>(o.uses.size(), copy ? 1 : call ? 4 : 0); k++){
                    const uint64_t p = o.uses[k].p;
                    if(p < l->p || p >= l->p+l->n || p <= (uint64_t)(uintptr_t)dec) continue;
                    beside++;
                    if(p < end+M) isBad("another part close behind the decoded blocks", p);
                }
            }
        }
        // (with zstd 1 MiB behind the decoded blocks that nothing else of the call is in, up to the end of their buffer)
        if(!plain && n){
            uint64_t last = 0;
            for(size_t i = 0; i < n; i++) last = std::max(last, (uint64_t)(uintptr_t)to[i]+room[i]);
            uint64_t end = 0;
            { Lock g; auto b = blocks.upper_bound(last-1); if(b != blocks.begin()){ --b; end = b->first+b->second.bytes; } }
            for(const void* p : {(const void*)from, (const void*)bytes, (const void*)room, (const void*)to, (const void*)got, (const void*)status, (const void*)temp})
                if(p && (uint64_t)(uintptr_t)p >= last) end = std::min(end, (uint64_t)(uintptr_t)p);
            for(size_t i = 0; i < n; i++) if((uint64_t)(uintptr_t)from[i] >= last) end = std::min(end, (uint64_t)(uintptr_t)from[i]);
            if(const Lent* const l = of((const void*)(uintptr_t)(last-1))) end = std::min<uint64_t>(end, l->p+l->n);
            if(end < last+M) isBad("less than 1 MiB behind the decoded blocks", last);
            // (and in front of them, from the start of their buffer on: of the lent memory, where they are in it)
            uint64_t first = last, start = 0;
            for(size_t i = 0; i < n; i++) first = std::min(first, (uint64_t)(uintptr_t)to[i]);
            { Lock g; auto b = blocks.upper_bound(first); if(b != blocks.begin()){ --b; start = b->first; } }
            if(const Lent* const l = of((const void*)(uintptr_t)first)) start = std::max<uint64_t>(start, l->p);
            if(first < start+M) isBad("less than 1 MiB in front of the decoded blocks", first);
        }
        // (all of the temporary memory is written, so that nothing else may lie in it)
        if(temp && tempBytes) std::memset(temp, 0xAA, tempBytes);
        std::vector<char> fine(n);
        for(size_t i = 0; i < n; i++){
            const long was = bad;
            good({(uint64_t)(uintptr_t)from[i], bytes[i]}, "a stream"); good({(uint64_t)(uintptr_t)to[i], room[i]}, "a decoded block");
            fine[i] = bad == was;
            if(fine[i] && plain && how != Lz4Blocks && (uintptr_t)from[i] % 4) isBad("a stream that does not start at a multiple of 4", (uint64_t)(uintptr_t)from[i]);
        }
        spread(n, [&](const size_t i){
            if(!fine[i]) return;
            long r;
            if(how == Lz4Blocks) r = unlz4((const uint8_t*)from[i], bytes[i], (uint8_t*)to[i], room[i]);
            else if(plain) r = inflated(how == DeflateData, (const uint8_t*)from[i], bytes[i], (uint8_t*)to[i], room[i]);
            else{ const size_t z = ZSTD_decompress(to[i], room[i], from[i], bytes[i]); r = ZSTD_isError(z) ? -1 : (long)z; }
            if(got) got[i] = r < 0 ? 0 : (size_t)r;
            if(status) status[i] = r < 0 ? 12 : 0;
        });
        if(!plain) for(size_t i = 0; i < n; i++){
            framesGiven++;
            framesWrong += got && got[i] != room[i];
        }
        if(n && fine[0] && !plain && status && errorAt && (errorAt > 0 ? !--errorAt : errorAt == -1 || !++errorAt)) status[0] = 12;
        return true;
    });
}
int nvcompBatchedLZ4DecompressAsync(const void* const* f, const size_t* b, const size_t* r, size_t* g, size_t n, void* t, size_t tb, void* const* to, Opts, int* s, void* st){
    return decompress(Lz4Blocks, f, b, r, g, n, t, tb, to, s, st); }
int nvcompBatchedZstdDecompressAsync(const void* const* f, const size_t* b, const size_t* r, size_t* g, size_t n, void* t, size_t tb, void* const* to, Opts, int* s, void* st){
    return decompress(ZstdFrames, f, b, r, g, n, t, tb, to, s, st); }
int nvcompBatchedDeflateDecompressAsync(const void* const* f, const size_t* b, const size_t* r, size_t* g, size_t n, void* t, size_t tb, void* const* to, Opts, int* s, void* st){
    return decompress(DeflateData, f, b, r, g, n, t, tb, to, s, st); }
int nvcompBatchedGzipDecompressAsync(const void* const* f, const size_t* b, const size_t* r, size_t* g, size_t n, void* t, size_t tb, void* const* to, Opts, int* s, void* st){
    return decompress(GzipFiles, f, b, r, g, n, t, tb, to, s, st); }
}
