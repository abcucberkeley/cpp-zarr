// GPU reads short of GPU memory that ask their caller for idle memory and run in it (GpuZarrScratch::Lender; CPPZARR_GPU_ASK): every answer of a
// lender and every way out, what is told it, what the library uses of its memory and when, and what it holds afterwards: as after a read that was
// lent nothing. On a stand-in for the driver and nvCOMP (tests/standinrule.cpp; Linux, no GPU). gpuLentTest [--parts] [--blocks] <folder>: with --parts
// reads of several parts (run with CPPZARR_GPU_PART_MB and CPPZARR_GPU_PART_MAX_MB at 4), with --blocks only every block that is offered
// (gpuLentOtherTest: the same, on a stand-in for an nvCOMP of a build that the library does not know)
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <zstd.h>
#include "gpureadzarr.h"
#include "parallelwritezarr.h"
#include "bloscblocks.h"
#include "looseframes.h"
// (the forecast's own steps, for what is held against its times)
#define BORROWFORECAST_NAMESPACE cppzarr_forecast
#pragma GCC visibility push(hidden)
#include "gpu/borrowforecast.h"
#pragma GCC visibility pop

typedef unsigned long long Ptr;
typedef std::vector<uint64_t> Vec;
typedef GpuZarrScratch Z;
extern "C" {
struct StandinState { size_t free, libBytes, libPinned, pinCost, low; uint64_t libHash; long libBuffers, streams, events, bad, counts[6]; long early; };
void standinProgram(int);
void standinFree(size_t);
void standinState(StandinState*, int);
void standinLend(Ptr, size_t);
long standinTake(Ptr);
int standinUses(Ptr, size_t);
int standinNone();
void standinPlace(int);
void standinLag(int);
void standinLazy(int);
void standinBusy(double);
void standinLooking(double);
void standinMaking(double);
void standinClock(int);
void standinWait(double);
void standinSteps(double, double);
void standinReading(double);
void standinStall(long);
void standinLie(size_t);
void standinFail(long, long);
void standinError(long);
void standinArea(size_t);
int standinSpoil(int);
void standinTemp(double);
void standinCapture(int);
void standinFailWait(long);
void standinNoStream(int);
long standinOrdered();
long standinBeside();
long standinAtOnce();
void standinLie(size_t);
long long standinSent();
void standinFrames(long* given, long* wrong);
// (zstd's own reader of a Huffman tree's description: of its static library)
size_t HUF_readStats(unsigned char* weights, size_t size, unsigned* ranks, unsigned* symbols, unsigned* log, const void* src, size_t n);
const char* standinBadWhat();
long standinCurrentAsked();
int cuMemAlloc_v2(Ptr*, size_t);
int cuCtxSetCurrent(void*);
int cuCtxGetCurrent(void**);
int cuMemsetD8Async(Ptr, unsigned char, size_t, void*);
// (what the library reads of the files)
std::atomic<long long> fileBytes{0};
__attribute__((visibility("default"))) ssize_t pread(int fd, void* p, size_t n, off_t at){
    const ssize_t r = (ssize_t)syscall(SYS_pread64, fd, p, n, at);
    if(r > 0) fileBytes += r;
    return r;
}
// (the threads that were started; the one of the number refused is not: there is no room for one more)
std::atomic<long> started{0}, refused{-1};
__attribute__((visibility("default"))) int pthread_create(pthread_t* t, const pthread_attr_t* a, void* (*f)(void*), void* x) noexcept {
    typedef int (*Create)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
    static const Create next = (Create)dlsym(RTLD_NEXT, "pthread_create");
    if(++started == refused) return EAGAIN;
    return next(t, a, f, x);
}
__attribute__((visibility("default"))) ssize_t pread64(int fd, void* p, size_t n, off_t at){ return pread(fd, p, n, at); }
}
namespace {
const size_t MiB = size_t(1) << 20;
void* const theCtx = (void*)(uintptr_t)0xC0;
int failed = 0, checks = 0;
void check(const bool ok, const std::string &what){
    checks++;
    if(ok) return;
    if(failed++ < 30) std::printf("FAIL %s\n", what.c_str());
}
struct Array { std::string path, cname; uint64_t chunk, shard, side; std::vector<uint16_t> v; };
// (noise: so many of its eighths, from the start, are noise that does not compress)
// (noise, which does not compress: in the first eighths of the array, or, with Few, in the first three chunks along the first axis and along the last)
constexpr uint64_t Few = 9, Most = 10, Thin = 11, Short = 12;   // (Short: pieces of 8 bytes in random order: little stored for much decoded and much of nvCOMP's memory. Most: 12 bits of 16 all over the array: it compresses by a quarter. Thin: next to nothing stored)
void write(Array &a, const uint64_t noise = 0){
    a.v.resize(a.side*a.side*a.side);
    uint32_t x = 7;
    const auto noisy = [&](const uint64_t i){
        if(noise == Most) return true;
        if(noise != Few) return i < a.v.size()/8*noise;
        const uint64_t c[3] = {i%a.side/a.chunk, i/a.side%a.side/a.chunk, i/a.side/a.side/a.chunk};
        return !c[1] && ((!c[2] && c[0] < 3) || (!c[0] && c[2] < 3));
    };
    uint32_t h = 0;
    for(uint64_t i = 0; i < a.v.size(); i++){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; if(i%4 == 0) h = (x >> 9) & 63; a.v[i] = noise == Short ? (uint16_t)(400+(h*(i%4+1)*2657 & 0x3FFF)) : noise == Thin ? (uint16_t)(400+(i >> 12)%200) : noisy(i) ? (uint16_t)((x >> 7) & (noise == Most ? 0xFFF : 0xFFFF)) : (uint16_t)(400+(i >> 9)%200+(x & 63)); }
    const Vec shape{a.side, a.side, a.side};
    zarr w;
    w.set_fileName(a.path);
    if(a.shard) w.set_zarr_format(3);
    w.set_cname(a.cname);
    w.set_clevel(1);
    if(a.shard){ w.set_order("C"); w.set_chunks({a.shard, a.shard, a.shard}); w.set_shard(true); w.set_chunk_shape({a.chunk, a.chunk, a.chunk}); }
    else w.set_chunks({a.chunk, a.chunk, a.chunk});
    w.set_dtype("<u2");
    w.set_shape(shape);
    w.write_zarray();
    w.set_chunkInfo({0, 0, 0}, shape);
    if(parallelWriteZarr(w, a.v.data(), {0, 0, 0}, shape, shape, 16, false, false, true)){ std::printf("could not write %s: %s\n", a.path.c_str(), w.get_errString().c_str()); std::exit(9); }
}
Ptr out = 0, idle = 0;
const size_t idleBytes = 400*MiB;

// A lender with one idle piece of the program's memory, filled with a pattern: gives the first offer that fits room bytes of it
struct Pool {
    size_t room = idleBytes;
    // (what it does in lend after it took the piece, or in place of it: its answer; and in back)
    std::function<uint64_t(const Z::Need&, Z::Piece*, uint64_t)> before;
    std::function<void()> inBack;
    // what it saw
    int lends = 0, backs = 0;
    uint64_t state = 99, reason = 99, given = 0, count = 0, rest = 99, part = 99, look = 99;
    double zeroMs = -1;
    bool inOrder = true, patternKept = true, usedInBack = false, noneInBack = false, context = false, sameThread = true;
    std::thread::id thread;
    long uses = 0;
    Z::Lender l;
    Pool(){
        l.arg = this;
        l.lend = [](void* p, const Z::Need* n, Z::Piece* to) -> uint64_t { return static_cast<Pool*>(p)->lend(*n, to); };
        l.back = [](void* p, uint64_t s, uint64_t r){ static_cast<Pool*>(p)->back(s, r); };
    }
    uint64_t lend(const Z::Need &n, Z::Piece* to){
        lends++;
        thread = std::this_thread::get_id();
        count = n.count; rest = n.restReads; part = n.part; look = n.onlyLook; zeroMs = n.zeroMs;
        void* now = nullptr;
        cuCtxGetCurrent(&now);
        context = now == theCtx && n.context == theCtx && n.size == sizeof(Z::Need) && n.stream == nullptr && (!n.callerContext || n.callerContext == theCtx);
        for(uint64_t i = 1; i < n.count; i++) inOrder = inOrder && n.offers[i].bytes < n.offers[i-1].bytes;
        uint64_t k = 0;
        for(uint64_t i = 0; i < n.count && !k; i++) if(n.offers[i].bytes <= room && n.offers[i].pieces == 1) k = i+1;
        given = 0;
        if(k){
            given = n.offers[k-1].bytes;
            std::memset((void*)(uintptr_t)idle, 0x5A, given);
            to[0].base = (void*)(uintptr_t)idle;
            to[0].bytes = given;
            standinLend(idle, given);
        }
        return before ? before(n, to, k) : k;
    }
    void back(const uint64_t s, const uint64_t r){
        backs++;
        sameThread = sameThread && thread == std::this_thread::get_id();
        state = s; reason = r;
        usedInBack = standinUses(idle, idleBytes) != 0;
        noneInBack = standinNone() != 0;
        // (memory that work may still use stays lent for good)
        if(s != Z::MayRun) uses += standinTake(idle);
        if(s == Z::Unused) for(size_t i = 0; i < given && patternKept; i += 97) patternKept = ((const unsigned char*)(uintptr_t)idle)[i] == 0x5A;
        if(inBack) inBack();
    }
};
struct Step { std::string err; bool values = true; StandinState s{}; long long bytes = 0, sent = 0; };
void ask(const char* const how){ if(how) setenv("CPPZARR_GPU_ASK", how, 1); else unsetenv("CPPZARR_GPU_ASK"); }
void room(const size_t total){
    StandinState s;
    standinState(&s, 0);
    const size_t held = (s.libBytes+2*MiB-1)/(2*MiB)*(2*MiB);
    standinFree(total > held ? total-held : 0);
}
// What the reads of f print in the profile
std::string profiled(const std::string &file, const std::function<void()> &f){
    std::fflush(stderr);
    const int old = dup(2), to = open(file.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    dup2(to, 2);
    setenv("CPPZARR_GPU_PROFILE", "1", 1);
    f();
    unsetenv("CPPZARR_GPU_PROFILE");
    std::fflush(stderr);
    dup2(old, 2);
    close(old);
    close(to);
    std::ifstream in(file);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
// (scratch as the Python wrapper gives it: one only where there is a lender, and the read's own buffers are kept)
Step read(const Array &a, const Vec &at, const uint64_t n, Z::Lender* const l, Z* const with = nullptr, const Ptr to = 0){
    Step r;
    StandinState z;
    standinState(&z, 1);
    zarr f(a.path);
    GpuRegion g;
    g.start = at;
    g.end = {at[0]+n, at[1]+n, at[2]+n};
    f.set_chunkInfo(g.start, g.end);
    g.array = &f;
    const Ptr o = to ? to : out;
    g.out = (void*)(uintptr_t)o;
    std::memset(g.out, 0, 2*n*n*n);
    std::vector<GpuRegion> v{g};
    Z s;
    Z &scratch = with ? *with : s;
    scratch.lender = l;
    const long long was = fileBytes, sent = standinSent();
    if(gpuReadZarr(v, false, nullptr, 2, r.err, false, l || with ? &scratch : nullptr) && r.err.empty()) r.err = "failed without a word";
    r.bytes = fileBytes-was;
    r.sent = standinSent()-sent;
    standinState(&r.s, 1);
    const uint16_t* p = (const uint16_t*)(uintptr_t)o;
    for(uint64_t k = 0; k < n && r.values; k++) for(uint64_t j = 0; j < n && r.values; j++) r.values = !std::memcmp(p+n*(j+n*k), &a.v[at[0]+a.side*(at[1]+j+a.side*(at[2]+k))], 2*n);
    return r;
}
// (the stack below the caller, as the program's next calls use it)
__attribute__((noinline)) void overwrite(){
    volatile unsigned char x[256*1024];
    for(size_t i = 0; i < sizeof(x); i++) x[i] = 0xEE;
}
// The first sides[i]^3 of arrays[i], in one call
Step readAll(const std::vector<const Array*> &arrays, const std::vector<uint64_t> &sides, Z::Lender* const l){
    Step r;
    StandinState z;
    standinState(&z, 1);
    std::vector<zarr> f;
    std::vector<uint64_t> at(arrays.size()+1, 0);
    for(size_t i = 0; i < arrays.size(); i++){
        const uint64_t n = sides[i];
        f.emplace_back(arrays[i]->path);
        f.back().set_chunkInfo({0, 0, 0}, {n, n, n});
        at[i+1] = at[i]+n*n*n;
    }
    std::vector<GpuRegion> v(arrays.size());
    std::memset((void*)(uintptr_t)out, 0, 2*at.back());
    for(size_t i = 0; i < v.size(); i++){ v[i].array = &f[i]; v[i].start = {0, 0, 0}; v[i].end = {sides[i], sides[i], sides[i]}; v[i].out = (void*)(uintptr_t)(out+2*at[i]); }
    Z s;
    s.lender = l;
    const long long was = fileBytes, sent = standinSent();
    if(gpuReadZarr(v, false, nullptr, 2, r.err, false, l ? &s : nullptr) && r.err.empty()) r.err = "failed without a word";
    r.bytes = fileBytes-was;
    r.sent = standinSent()-sent;
    standinState(&r.s, 1);
    for(size_t i = 0; i < v.size(); i++) for(uint64_t n = sides[i], k = 0; k < n && r.values; k++) for(uint64_t j = 0; j < n && r.values; j++)
        r.values = !std::memcmp((const uint16_t*)(uintptr_t)out+at[i]+n*(j+n*k), &arrays[i]->v[arrays[i]->side*(j+arrays[i]->side*k)], 2*n);
    return r;
}
Step readAll(const std::vector<const Array*> &arrays, const uint64_t n, Z::Lender* const l){ return readAll(arrays, std::vector<uint64_t>(arrays.size(), n), l); }
std::string say(const Pool &p){
    return "state "+std::to_string(p.l.state)+", reason "+std::to_string(p.l.reason)+", asked "+std::to_string(p.lends)+", back "+std::to_string(p.backs)+" ("+std::to_string(p.state)+", "+std::to_string(p.reason)+"), given "+
           std::to_string(p.given/MiB)+" MiB of "+std::to_string(p.count)+" offers, used "+std::to_string(p.uses);
}
// (b: the read with nobody to ask. Where that decodes nothing on the GPU, it makes no pinned buffer for the results there, which
// a read in lent memory needs: 4,096 bytes a slot, made once and kept)
bool alike(const Step &a, const Step &b){
    return a.s.free == b.s.free && a.s.libBytes == b.s.libBytes && a.s.libHash == b.s.libHash && a.s.libBuffers == b.s.libBuffers && a.s.libPinned <= b.s.libPinned+(b.s.counts[4] ? 0 : 4096) && a.s.events == b.s.events;
}
std::string memory(const Step &a){ return std::to_string(a.s.free/MiB)+" MiB free, "+std::to_string(a.s.libBuffers)+" buffers of "+std::to_string(a.s.libBytes)+" bytes, "+std::to_string(a.s.libPinned)+" pinned, "+std::to_string(a.s.events)+" events"; }
void bad(const std::string &name){
    static long was = 0;
    StandinState s;
    standinState(&s, 0);
    check(s.bad == was, name+": "+standinBadWhat());
    was = s.bad;
}
}  // namespace

int main(int argc, char** argv){
    const bool several = argc > 2 && !std::strcmp(argv[1], "--parts"), blocks = argc > 2 && !std::strcmp(argv[argc-2], "--blocks");
    if(argc != 2+several+blocks) return 2;
    const std::string dir = argv[argc-1], pre = dir+(blocks ? "/lento_" : several ? "/lentp_" : "/lent_");
    std::vector<Array> all{{pre+"z64.zarr", "zstd", 64, 0, 256, {}}, {pre+"shard.zarr", "zstd", 64, 128, 256, {}}, {pre+"z32.zarr", "zstd", 32, 0, 256, {}}, {pre+"l64.zarr", "lz4", 64, 0, 256, {}}, {pre+"z256.zarr", "zstd", 256, 0, 256, {}}};
    for(Array &a : all) write(a);
    const Array &z = all[0], &z32 = all[2], &large = all[4];
    cuCtxSetCurrent(theCtx);
    standinProgram(1);
    standinFree(size_t(8) << 30);
    const size_t outBytes = 2*(several ? 384*384*384 : 256*256*256)+4096;
    cuMemAlloc_v2(&out, outBytes);
    cuMemAlloc_v2(&idle, idleBytes);
    standinProgram(0);
    standinLend(out, outBytes);
    standinPlace(1);
    standinLag(2);
    const Vec zero{0, 0, 0};
    ask("never");
    // The long form: every size and every block that is offered for it, and longer rows. Else those that differ in what the plan does (see below)
    const char* const longer = std::getenv("CPPZARR_TEST_LONG");
    const bool isLong = longer && std::atoi(longer);
    // (Counted time until the rows of a program that has nothing to lend are done, see there. The first of them needs that no read before it knew how long the program's work took. One that
    // is short of memory and finds the program's stream empty within 1 ms does know, and the first read below takes about that long. So 2 ms for each look, and 10 for each MiB placed, until then)
    const bool counted = !several && !blocks;
    if(counted){ standinClock(10000); standinSteps(10, 2); }
    // Before nvCOMP has started, with too little room for that: a read that gives a lender goes on as one that gives nothing, one that was lent
    // nothing is told to have its caller's caches given back
    // (the library looks at the profile's switch once, at the first read: with it on here)
    std::string line;
    {
        gpuReleaseBuffers();
        room(40*MiB);
        Pool p;
        Step with, without;
        line = profiled(pre+"line.txt", [&]{ with = read(z, zero, 64, &p.l); without = read(z, zero, 64, nullptr); });
        check(with.err.empty() && with.values && !p.lends && without.err.empty() && without.values, "nvCOMP's start without room, a lender given: "+with.err+" / "+without.err+"; "+say(p));
        Z none;
        const Step s = read(z, zero, 64, nullptr, &none);
        check(!s.err.empty(), "nvCOMP's start without room, a call that was lent nothing: no error");
        room(size_t(8) << 30);
    }
    {
        gpuReleaseBuffers();
        line += profiled(pre+"line.txt", [&]{ read(z, zero, 64, nullptr); read(z, zero, 64, nullptr); });
        std::printf("%s", line.c_str());
        const char* const w = "cppzarr GPU: forecast prices: measured for this card (compute capability 8.0, 108 multiprocessors, clock 1.410 GHz; prices for 1.410 GHz)\n";
        check(line.find(w) != std::string::npos && line.find("forecast prices", line.find(w)+strlen(w)) == std::string::npos, "whether the forecast's prices are this card's, once: "+line);
    }
    // Two parts at once, while the context has one stream yet and the driver refuses a second: one after the other, and what is left is as with nobody to ask
    if(several){
        ask("always");
        bool asked = false;
        for(size_t mib = 60; mib >= 12 && !asked; mib -= 4){
            gpuReleaseBuffers();
            room(mib*MiB);
            Pool p;
            standinNoStream(1);
            Step s, as;
            const std::string said = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
            asked = p.lends > 0;
            if(asked){ gpuReleaseBuffers(); room(mib*MiB); as = read(z, zero, 256, nullptr); }
            standinNoStream(0);
            if(!asked) continue;
            check(s.err.empty() && s.values && p.l.state == Z::Used && said.find(" | two parts at once, ") != std::string::npos && as.err.empty(), "no second stream, "+std::to_string(mib)+" MiB: "+s.err+"; "+say(p)+"; "+said);
            // (the first part ends before the next one starts)
            check(said.find(" | two parts at once, 1 waited") != std::string::npos, "no second stream: "+said);
            check(alike(s, as), "no second stream: left "+memory(s)+", else "+memory(as));
        }
        check(asked, "no second stream: never asked");
        bad("no second stream");
        ask("never");
    }
    // (with room for what is left of nvCOMP's start)
    gpuReleaseBuffers();
    room(size_t(8) << 30);
    for(const Array &a : all){ const Step s = read(a, zero, 128, nullptr); check(s.err.empty() && s.values, "warm-up: "+s.err); }

    // Each read begins with nothing held and 60 MiB free; as: the same one with nobody to ask
    const auto fresh = [&](const size_t mib){ gpuReleaseBuffers(); room(mib*MiB); };
    // A program that has nothing to lend, or whose threads run, with work of its own queued before each read: the library waits for that work only where it then
    // asks. After each question in vain it asks nobody for a time twice as long, and after the second OthersRun in a row for one as long each time; without that
    // rule each read waits. What put a question off is said beside NotAsked, and nothing of a read with room. (First of all: the rows below teach the forecast what this
    // driver's stand-in takes, and nobody would be asked then. The time is counted, not taken from the machine: on a busy one a read may take so long that the next one's pause is over,
    // or lose so much by one question that the forecast allows no more. As on a quiet machine: 2.5 ms for each MiB placed, 80 ms a read, and 0.04 ms for each look: less than half of the 0.1 ms that the library gives the stream to be empty)
    if(counted) standinSteps(2.5, 0.04);
    // The first row's program begins with nothing known of its own way. From one read to the next the forecast is sure of more offers, and of smaller ones, and the pause holds for all of them
    if(counted) for(const int how_ : {3, 0, 1, 2, 4, 5}){
        ask("forecast");
        const bool runs = how_ == 1, always = how_ == 2 || how_ >= 4, learns = how_ == 3, noPrices = how_ == 4, none = how_ == 5;
        const std::string name = runs ? "the program's threads run" : always ? std::string("nothing to lend, asked wherever there is an offer")+(noPrices ? ", no prices for the data" : none ? ", and nothing cached" : "") : learns ? "nothing to lend, from the first read on" : "nothing to lend";
        const Array &a_ = noPrices ? all[3] : z;
        // (without lent memory such a read goes in smaller parts, never in rounds or to the CPU: with less room than its smallest part takes it would fail, and then it always asks)
        const size_t left = noPrices ? 30 : none ? 60 : always ? 120 : 6;
        Pool p;
        p.room = 0;
        p.l.kind = always ? 2 : how_;
        // (a lender has four kinds, and all are taken: the last rows' pauses go with a loan, once they are over)
        if(noPrices || none){
            standinWait(6000);
            fresh(left);
            Pool q;
            q.l.kind = p.l.kind;
            q.l.when = Z::AskAlways;
            const Step s = read(a_, zero, 256, &q.l);
            check(s.err.empty() && s.values && q.l.state == Z::Used, name+": a loan first, "+say(q)+" "+s.err);
        }
        p.l.when = always ? Z::AskAlways : Z::ByForecast;
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t) -> uint64_t { standinWait(runs ? 0.8 : 1); if(runs) p.l.reason = Z::OthersRun; return 0; };
        // (the first read beside such work asks nobody: how long that work takes is not timed yet)
        if(learns){ fresh(6); standinBusy(2); const Step s = read(z, zero, 256, &p.l); check(s.err.empty() && !p.lends, name+": the first read, "+say(p)); }
        // (a caller that says that nothing is cached has its read done as with no lender, asked or not: in as many decompressions)
        fresh(left);
        const long alone = none ? read(a_, zero, 256, nullptr).s.counts[4] : 0;
        long fewest = LONG_MAX, highest = 0;
        std::string e, how;
        const int reads = isLong ? 40 : 24;
        int values = 0, asked = 0, said = 0, inRow = 0, most = 0;
        for(int i = 0; i < reads; i++){
            fresh(left);
            standinBusy(2);
            const int was = p.lends;
            Z with;
            with.nothingCached = true;
            const Step s = read(a_, zero, 256, &p.l, none ? &with : nullptr);
            fewest = std::min(fewest, s.s.counts[4]);
            highest = std::max(highest, s.s.counts[4]);
            e += s.err;
            values += s.values;
            const bool a = p.lends > was;
            asked += a;
            how += a ? 'A' : '-';
            inRow = a ? inRow+1 : 0;
            most = std::max(most, i < 2 ? 0 : inRow);
            said += a ? p.l.state == Z::Nothing && p.l.reason == (runs ? Z::OthersRun : Z::NoReason) : p.l.state == Z::NotAsked && p.l.reason == (runs ? Z::OthersRun : Z::NoRoom);
        }
        std::printf("%s: %d of %d reads waited and asked: %s\n", name.c_str(), asked, reads, how.c_str());
        check(e.empty() && values == reads && !p.backs, name+": "+std::to_string(values)+" of "+std::to_string(reads)+" right; "+e);
        // (the threads run: a refusal here costs 0.8 ms and, with the wait before it, 2 to 3, so that 100 to 150 ms pass without a question: one read of 80 ms at the least. The second question comes right after the
        // first: so little uses up nothing of the 20 ms that the account allows)
        check(asked >= 3 && asked <= (runs ? reads/2+1 : 10) && how[0] == 'A' && (how[1] == 'A') == runs && most < 2, name+": asked "+std::to_string(asked)+" times in "+std::to_string(reads)+" reads, "+how);
        check(said == reads, name+": the state and the reason, "+std::to_string(said)+" of "+std::to_string(reads));
        if(none){
            std::printf("%s: %ld to %ld decompressions a read, %ld with no lender\n", name.c_str(), fewest, highest, alone);
            check(alone > 1 && fewest == alone && highest == alone, name+": "+std::to_string(fewest)+" to "+std::to_string(highest)+" decompressions a read, "+std::to_string(alone)+" with no lender");
        }
        room(size_t(8) << 30);
        const Step s = read(z, zero, 256, &p.l);
        check(s.err.empty() && p.l.state == Z::NotAsked && p.l.reason == Z::NoReason, name+": a read with room, "+say(p));
        bad(name);
    }
    // The driver holds up one kind of call before the question, by 2, 20 or 80 ms each: looks at the free memory, or the making of buffers (nothing is held, so that the pinned one for the
    // stored bytes is made then). None of that brings the read's own way any further. So a lender, which takes all the time gone by off what it hears of that way, finds as much left of it
    // as without, and answers the same
    if(counted){
        ask("always");
        double without = 0;
        const double step = cppzarr_forecast::inside::from12(1)-cppzarr_forecast::inside::from12(0);
        fresh(28);
        Pool none;
        none.room = 0;
        read(z, zero, 256, &none.l);                      // (so that the forecast knows this way's time)
        for(const double held : {0., 2., 20., 80.}) for(const bool making : {false, true}){
            const std::string name = std::string(making ? "making a buffer" : "a look at the free memory")+" is held up for "+std::to_string((int)held)+" ms: ";
            fresh(28);
            Pool p;
            p.room = 0;
            double left = 0, offer = 0;
            long calls = 0;
            const auto began = std::chrono::steady_clock::now();
            p.before = [&](const Z::Need &n, Z::Piece*, uint64_t) -> uint64_t {
                StandinState q;
                standinState(&q, 0);
                calls = making ? q.counts[1]+q.counts[2]+q.counts[5] : q.counts[3];
                left = n.zeroMs-std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-began).count();
                offer = n.offers[0].ms;
                for(uint64_t i = 1; i < n.count; i++) offer = std::min(offer, n.offers[i].ms);
                return 0;
            };
            making ? standinMaking(held) : standinLooking(held);
            const Step s = read(z, zero, 256, &p.l);
            making ? standinMaking(0) : standinLooking(0);
            if(!(held > 0) && !making) without = left;
            std::printf("%s%ld such calls, %.2f ms left of its own way (%.2f more or less allowed), an offer of %.2f: %s\n", name.c_str(), calls, left, 0.1+step*without, offer, offer < left ? "lent" : "not now");
            check(s.err.empty() && s.values && p.lends == 1 && calls > 0, name+s.err+"; "+say(p));
            // (one step more: the forecast keeps how far off it is, a logarithm, in steps, and a few hundredths of a ms more or less for a read before, as a busy machine makes them, can bring the next one)
            check(offer < left && std::fabs(left-without) < 0.1+step*without, name+std::to_string(left)+" ms left, "+std::to_string(without)+" with nothing held up, an offer of "+std::to_string(offer));
            bad(name);
        }
    }
    // CPPZARR_GPU_STRICT=1, and another program takes the memory between each look at it and the buffers made then (the driver says 28 MiB and has 1): the forecast's comparison fails, for want
    // of memory. A lender would have served that read, so the ones after it ask, whatever is due: all borrow, one after the other. And once that program has let go, a read without lent memory serves
    // again, and the forecast compares again. Without CPPZARR_GPU_STRICT the same comparison goes to the CPU after all: it has a time, and the next read is no other than before.
    // (By the time that is counted: 80 ms for its own way, 3 in lent memory)
    if(counted){
        ask("forecast");
        standinWait(6000);
        Pool p;
        p.l.kind = 3;
        p.l.when = Z::ByForecast;
        // (each look takes less than half of the 0.1 ms that the library gives the stream's event to be seen as done, which the stand-in's is at the second look)
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t k) -> uint64_t { if(k) standinSteps(0.1, 0.04); return k; };
        std::string how, e;
        // (L: borrowed, -: its own way, F: failed for want of memory, W: wrong values)
        const auto one = [&](const bool idle, const bool lies){
            p.room = idle ? idleBytes : 0;
            fresh(lies ? 1 : 28);
            standinSteps(2.5, 0.1);
            standinLie(lies ? 27*MiB : 0);
            const int was = p.backs;
            const Step s = read(z, zero, 256, &p.l);
            standinLie(0);
            how += !s.err.empty() ? 'F' : !s.values ? 'W' : p.backs > was && p.l.state == Z::Used ? 'L' : '-';
            if(!s.err.empty() && s.err.find("Not enough GPU memory") == std::string::npos) e += s.err;
        };
        for(int i = 0; i < 40 && how.find("L-") == std::string::npos; i++) one(true, true);
        const size_t compared = how.size();
        const std::string next = profiled(pre+"line.txt", [&]{ one(true, true); });
        check(compared < 40 && how.find('F') == std::string::npos && next.find("without lent memory ") != std::string::npos && next.find("without lent memory failing") == std::string::npos,
              "a comparison refused that may go to the CPU: "+how+"; the next read"+next);
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        for(int i = 0; i < 40 && how.find('F') == std::string::npos; i++) one(true, true);
        const size_t failed = how.size();
        // (the short form: 8, the rule itself for 200 in tests/gpuaskwhen.cpp)
        const size_t reads = isLong ? 200 : 8;
        for(size_t i = 0; i < reads; i++) one(true, true);
        const std::string after = how.substr(failed);
        one(false, false);
        one(true, false);
        one(true, false);
        std::printf("a comparison refused: %s\n", how.c_str());
        check(e.empty() && how.find('W') == std::string::npos, "a comparison refused: "+how+"; "+e);
        check(compared < 40 && how[failed-1] == 'F' && after == std::string(reads, 'L'), "a comparison refused: the reads after it "+after+", of "+how);
        // (the comparison had no time, so it is still to be made: by the read after the one served without lent memory, and then they borrow again)
        check(how.substr(failed+reads) == "--L", "a comparison refused: compared again once one was served without lent memory, "+how);
        unsetenv("CPPZARR_GPU_STRICT");
        bad("a comparison refused");
        // One that fails before it first uses what it was lent (no kernel can be launched until it is given back; 1 ms before the answer, for which the pause after it is over before the next read): that short time is not what the read takes without, so the
        // own way's price stays and loans go on, and it goes into the account once.
        Pool early;
        bool failsEarly = false;
        double answerMs = 1;
        std::string went, errors;
        double own = 0, lossOf = 0;       // (as the last loan was told)
        early.l.kind = 3;
        early.l.when = Z::ByForecast;
        early.before = [&](const Z::Need&, Z::Piece*, uint64_t k) -> uint64_t { if(k) standinSteps(0.1, 0.04); if(k && failsEarly){ standinWait(answerMs); standinFail(6, 0); } return k; };
        early.inBack = []{ standinFail(0, 0); standinSteps(2.5, 0.1); };
        const auto oneMore = [&]{
            const long was = early.lends;
            fresh(28);
            standinSteps(2.5, 0.1);
            Step s;
            const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &early.l); });
            errors += s.err+(s.values ? "" : "wrong values");
            went += early.lends == was ? '-' : early.l.state == Z::Used ? 'L' : early.l.state == Z::Unused ? 'u' : '?';
            const size_t at = line.find(" of it lost; ");
            if(early.lends > was && (at == std::string::npos || std::sscanf(line.c_str()+at, " of it lost; %lf ms lost by it so far", &lossOf) != 1)) errors += "no account in the profile: "+line;
            if(early.lends > was) own = early.zeroMs;
        };
        for(int i = 0; i < 40; i++) oneMore();
        const double ownWas = own, lostWas = lossOf;
        failsEarly = true;
        for(int i = 0; i < 40 && went.back() != 'u'; i++) oneMore();
        failsEarly = false;
        const double by = lossOf-lostWas;
        const size_t from = went.size();
        for(int i = 0; i < 10; i++) oneMore();
        const std::string later = went.substr(from);
        const std::string earlyName = "a run that failed before it used what it was lent: ";
        std::printf("%s%s, then %s; %.3f ms lost by it, %.3f by the ones after it; its own way told %.3f ms before, %.3f after\n", earlyName.c_str(), went.substr(0, from).c_str(), later.c_str(), by, lossOf-lostWas-by, ownWas, own);
        check(errors.empty() && went[from-1] == 'u', earlyName+went+"; "+errors);
        check(later == std::string(10, 'L'), earlyName+"the reads after it "+later);
        check(by >= 1 && by < 1.6 && std::abs(lossOf-lostWas-by) < 0.001, earlyName+std::to_string(by)+" ms lost by it, not 1 and little more, and "+std::to_string(lossOf-lostWas-by)+" by the ones after it");
        check(ownWas > 0 && std::abs(own-ownWas) < 0.02*ownWas, earlyName+"the own way was told "+std::to_string(ownWas)+" ms, and "+std::to_string(own)+" after it");
        bad("a run that failed before it used what it was lent");
        // A read that fails in lent memory and is made once more: what the first run took goes into the forecast's account of lost time, once: from the question on, not the second run.
        // Here 50 ms before the answer, and 80 for the 32 MiB that it places (2.5 a MiB): nvCOMP's word that a chunk failed is looked at after that. The looks at events are the little more, 0.1 each
        // Before it a question that is refused after 12 ms, because the program's other threads run: all of that too, once
        const auto lost = [&](const bool fails, const bool refused = false) -> double {
            Pool q;
            q.l.kind = 3;
            q.l.when = Z::ByForecast;
            q.before = [&](const Z::Need&, Z::Piece*, uint64_t k) -> uint64_t {
                if(refused){ standinWait(12); q.l.reason = Z::OthersRun; return 0; }
                // (from the answer on, looks well below the 0.1 ms that the library waits there for an event: a busy machine's own time comes on top, and the loan would go back unused)
                if(k) standinSteps(2.5, 0.04);
                if(k && fails){ standinWait(50); standinError(1); }
                return k;
            };
            for(int i = 0; i < 40 && !q.lends; i++){
                fresh(28);
                standinSteps(2.5, 0.1);
                Step s;
                const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &q.l); });
                standinError(0);
                check(s.err.empty() && s.values && (!q.lends || q.l.state == (refused ? Z::Nothing : fails ? Z::Again : Z::Used)), std::string(refused ? "a question refused" : "a loan")+(fails ? " that fails: " : ": ")+say(q)+"; "+s.err);
                double ms = -1;
                const size_t at = line.find(" of it lost; ");
                if(q.lends && at != std::string::npos && std::sscanf(line.c_str()+at, " of it lost; %lf ms lost by it so far", &ms) == 1) return ms;
            }
            return -1e9;
        };
        const double before = lost(false), was = lost(false, true), then = lost(true);
        std::printf("a question that was refused after 12 ms: %.3f ms lost before it, %.3f after it\n", before, was);
        check(before >= 0 && was-before >= 12 && was-before < 13, "a question that was refused: "+std::to_string(was-before)+" ms lost by it, not 12 and little more");
        std::printf("a run that failed in lent memory after 50 ms: %.3f ms lost before it, %.3f after it\n", was, then);
        check(was >= 0 && then-was >= 130 && then-was < 135, "a run that failed in lent memory: "+std::to_string(then-was)+" ms lost by it, not 130 and little more");
        // Where each loan ends before it used what it was lent, the pauses and the account leave most of them out: from the first one on no more is lost than 2 % of the time, or 20 ms
        answerMs = 5;
        failsEarly = true;
        for(int i = 0; i < 200 && went.back() != 'u'; i++) oneMore();
        const size_t begin = went.size();
        const auto t = std::chrono::steady_clock::now();
        const double lostThen = lossOf, ownThen = own;
        for(int i = 0; i < 60; i++) oneMore();
        const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count(), more = lossOf-lostThen;
        const std::string each = went.substr(begin);
        const long loans = (long)std::count(each.begin(), each.end(), 'u');
        std::printf("each loan fails so: %s, %.3f ms lost of %.0f; its own way told %.3f ms\n", each.c_str(), more, took, own);
        check(errors.empty() && loans > 0 && loans < 30 && more < std::max(20.0, 0.02*took), earlyName+"each one, "+std::to_string(loans)+" of 60 reads: "+each+", "+std::to_string(more)+" ms lost of "+std::to_string(took)+"; "+errors);
        check(std::abs(own-ownThen) < 0.05*ownThen, earlyName+"each one, the own way was told "+std::to_string(ownThen)+" ms, and "+std::to_string(own)+" after them");
        room(size_t(8) << 30);
        bad("a run that failed in lent memory");
    }
    if(counted){ standinSteps(0, 0); standinClock(1); }

    // With CPPZARR_GPU_STRICT=1, around the edge at every half MiB: a read that would end in the error for want of memory always asks, and is served where the lender has it
    // (once the plan and the limit differed by a page: in the 2 MiB below the edge it was not taken for one that fails, and nobody was asked)
    // (several parts: only in the long form)
    if(!blocks && (isLong || !several)) for(const Array* const a : {&z, (const Array*)&all[3], &large}){
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        ask("forecast");
        int fail = 0, asked = 0, served = 0;
        std::string none;
        for(int half = a == &large ? 120 : 4; half <= (a == &large ? 200 : 24); half += a == &large && (half < 160 || half >= 180) ? 4 : 1){
            gpuReleaseBuffers();
            room((size_t)half*MiB/2);
            const Step without = read(*a, zero, 256, nullptr);
            if(without.err.empty()) continue;
            fail++;
            gpuReleaseBuffers();
            room((size_t)half*MiB/2);
            Pool p;
            const Step s = read(*a, zero, 256, &p.l);
            asked += p.lends > 0;
            served += s.err.empty() && s.values;
            if(!p.lends || !s.err.empty()) none += " "+std::to_string(half/2)+(half%2 ? ".5" : "");
        }
        std::printf("strict, %s, chunks of %d^3: %d reads that fail alone, %d asked, %d served\n", a->cname.c_str(), (int)a->chunk, fail, asked, served);
        check(fail >= 2 && asked == fail && served == fail, "strict, chunks of "+std::to_string(a->chunk)+"^3: of "+std::to_string(fail)+" reads that fail alone "+std::to_string(asked)+" asked and "+std::to_string(served)+" were served; not in MiB:"+none);
        unsetenv("CPPZARR_GPU_STRICT");
        ask("never");
    }

    // Chunks whose frames get more room than they decode to, which a read short of memory decompresses on the CPU alone: with a loan and without the same
    // memory is held afterwards, though the loan had room for them
    for(const int loose : {1, 2}){
        Array a{pre+"loose.zarr", "zstd", 64, 0, 128, {}};
        a.v = looseframes::cube(a.path, 64, loose, looseframes::Room);
        int used = 0;
        for(size_t mib = 6; mib <= 14; mib++){
            Step r[2];
            Pool p;
            for(const bool lend : {false, true}){
                ask(lend ? "always" : "never");
                fresh(mib);
                r[lend] = read(a, zero, 128, lend ? &p.l : nullptr);
            }
            const std::string name = std::to_string(loose)+" of 8 chunks with more room, "+std::to_string(mib)+" MiB: ";
            check(r[0].err.empty() && r[1].err.empty() && r[0].values && r[1].values, name+r[0].err+" / "+r[1].err);
            check(alike(r[1], r[0]), name+"left "+memory(r[1])+", else "+memory(r[0])+"; "+say(p));
            used += p.l.state == Z::Used;
        }
        if(!blocks) check(used == 9, std::to_string(loose)+" of 8 chunks with more room: "+std::to_string(used)+" of 9 reads lent memory");
        bad("chunks with more room");
        std::filesystem::remove_all(a.path);
    }

    // Work of the program's on the stream as the read begins: the library waits for it before it asks, and tells what each way takes from then on. The offers
    // are those of an empty stream, whatever that wait was forecast to be (as the longest of the last three) and was. What the library tells follows the times of
    // its reads: so the two of one question are held against each other, as they are in one on an empty stream just before it. (The lender finds nothing, so that nothing is learnt of loans. The time is
    // counted, as above: 2.5 ms for each MiB placed, 0.04 for each look)
    if(!blocks){
        standinClock(10000);
        standinSteps(2.5, 0.04);
        std::string e;
        const auto reads = [&](const int n, const double busy){
            ask("never");
            for(int k = 0; k < n; k++){ fresh(28); standinBusy(busy); const Step s = read(z, zero, 256, nullptr); if(!s.values) e += "wrong values "; e += s.err; }
            ask("always");
        };
        struct Told { double ms = -1, zero = -1; bool busy = false; };
        const auto question = [&](const std::string &name, const double now, const bool more, const bool first = false){
            fresh(28);
            Pool p;
            if(!more) p.room = 0;
            Told t;
            double gone = 0;
            std::chrono::steady_clock::time_point from;
            p.before = [&](const Z::Need &n, Z::Piece*, uint64_t k){ t.ms = n.offers[0].ms; gone = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-from).count(); if(more) standinBusy(now); return k; };
            standinBusy(now);
            from = std::chrono::steady_clock::now();
            std::thread other;
            std::atomic<bool> done{false};
            // (more of it: during that wait, and, where the thread comes too late for that, before the lender answers)
            if(more) other = std::thread([&]{ while(!done && std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-from).count() < now/2) usleep(20); standinBusy(now); });
            const Step s = read(z, zero, 256, &p.l);
            done = true;
            if(other.joinable()) other.join();
            t.zero = p.zeroMs;
            t.busy = p.l.state == Z::Unused && p.l.reason == Z::Busy;
            check(e.empty() && s.err.empty() && s.values && p.lends == 1 && (t.ms > 0 || (first && t.ms == 0)) && gone >= now-1, name+e+s.err+"; "+say(p)+", asked after "+std::to_string(gone)+" ms");
            bad(name);
            return t;
        };
        // (only reads that may ask show how long they take)
        ask("always");
        // (what a question takes is not in the offers' time, by the middle one of the last five: in the rows above they took 20 ms, as long as a loan here. Five more, and they are forgotten)
        for(int i = 0; i < 5; i++) question("the first questions, ", 0, false, true);
        struct Row { double lately, now; bool more; };
        for(const Row &w : std::vector<Row>{{100, 100, false}, {100, 40, false}, {100, 180, false}, {0, 100, false}, {100, 100, true}}){
            if(w.more && several) continue;
            const std::string name = "the program's work of "+std::to_string((int)w.now)+" ms, "+std::to_string((int)w.lately)+" lately"+(w.more ? ", and more of it queued meanwhile: " : ": ");
            int busy = 0;
            for(int i = 0; i < (w.more ? 3 : 1); i++){
                // (three reads beside next to no work: the last three are what counts)
                reads(3, 1);
                const Told none = question(name+"on an empty stream, ", 0, false);
                reads(3, w.lately > 0 ? w.lately : 1);
                const Told t = question(name, w.now, w.more);
                std::printf("%san offer of %.2f ms, the own way %.2f; on an empty stream %.2f and %.2f\n", name.c_str(), t.ms, t.zero, none.ms, none.zero);
                // (the work, and then as many times the offer as with an empty stream; what the own way does beside the work makes it less: 2.5 ms here)
                const double own = none.zero/none.ms*t.ms, off = t.zero-(w.now+own), most = 5+0.05*own;
                busy += t.busy;
                check(std::abs(off) < most, name+"the own way is told "+std::to_string(off)+" ms off what goes with the offer, "+std::to_string(most)+" allowed");
            }
            if(w.more) check(busy == 3, name+"found "+std::to_string(busy)+" times of 3");
        }
        ask("never");
        standinSteps(0, 0);
        standinClock(1);
    }
    // A block lent from the beginning, larger than needed: each part's work memory behind its decoded blocks, its tables and results before them
    // (standinrule.cpp looks at every call)
    if(!blocks) for(const Array &a : all) for(const bool keep : {false, true}){
        fresh(60);
        Z block;
        block.keep = keep;
        block.base = (void*)(uintptr_t)idle;
        block.bytes = 200*MiB;
        standinLend(idle, idleBytes);
        const long was = standinOrdered();
        const Step s = read(a, zero, 256, nullptr, &block);
        const std::string name = a.path.substr(pre.size())+", a block: ";
        check(s.err.empty() && s.values, name+"values; "+s.err);
        check(standinTake(idle) > 0 && (a.cname != "zstd" || standinOrdered() > was), name+"not used");
        bad(name);
    }
    // One of just the size the read says it needs, so that two parts lie in it end to end
    if(!blocks) for(const Array &a : all){
        // (the size it says: of a call that was lent nothing, which needs the room for it)
        fresh(2000);
        Z none, block;
        const Step n = read(a, zero, 256, nullptr, &none);
        fresh(60);
        block.base = (void*)(uintptr_t)idle;
        block.bytes = none.needed;
        standinLend(idle, none.needed);
        const long was = standinBeside();
        const Step s = read(a, zero, 256, nullptr, &block);
        const std::string name = a.path.substr(pre.size())+", a block of "+std::to_string(none.needed)+" bytes, "+std::to_string(block.used)+" used, "+std::to_string(standinBeside()-was)+" of other parts looked at, then "+std::to_string(block.needed)+": ";
        check(n.err.empty() && s.err.empty() && s.values, name+"values; "+n.err+s.err);
        check(standinTake(idle) > 0 && block.needed == none.needed && (!several || a.chunk > 64 || standinBeside() > was), name+"two parts at once");
        bad(name);
    }
    // Every block that is offered, in as many rounds as it is offered for, and every codec: the read is done in it, and not a byte in front of it or behind
    // it changes. A block of buffers that do not hold what the read lays into them is an error here (CPPZARR_GPU_ROUNDS=2), as the read looks
    // before it queues anything; else it would give the block back, and be right without it. (stood: how many are taken with rounds)
    {
        std::vector<Array> more{{pre+"gzip.zarr", "gzip", 64, 0, 256, {}}, {pre+"zlib.zarr", "zlib", 64, 0, 256, {}}, {pre+"l32.zarr", "lz4", 32, 0, 256, {}}};
        for(Array &a : more) write(a);
        struct Row { const Array* a; double temp; bool offered; };
        // (temp: what nvCOMP's size call says for zstd, in decoded bytes; 0.1: less than what the frames' count says, so that the call's is taken)
        std::vector<Row> rows;
        for(const Array &a : all) rows.push_back({&a, 3.21, true});
        rows.push_back({&z, 0.1, true});
        // (Blosc's zlib streams start two bytes behind a zlib header, and are moved to where nvCOMP takes them: such parts are not done in rounds, and
        // nobody is asked for them)
        for(const Array &a : more) rows.push_back({&a, 3.21, a.cname != "zlib"});
        ask("always");
        setenv("CPPZARR_GPU_ROUNDS", "2", 1);
        for(const Row &r : rows){
            const Array &a = *r.a;
            standinTemp(r.temp);
            long taken = 0, stood = 0, outside = 0, unused = 0, wrong = 0;
            std::string first;
            // (nvCOMP's start for the codec, with room for that)
            fresh(2000);
            const Step w = read(a, zero, 128, nullptr);
            check(w.err.empty() && w.values && w.s.counts[4] > 0, a.path.substr(pre.size())+": not decoded by nvCOMP: "+w.err);
            // (the short form: sizes with 2 and 4 chunks of 64^3 along an axis, cut ones and all of the array; of each the block for one round, the next one,
            // the one in the middle and the one for the most rounds, as the read plans them)
            for(uint64_t n = 100; n <= 256; n += isLong ? 12 : n < 196 ? 96 : 60) for(uint64_t pick = 0, count = 16; pick < count; pick++){
                if(!isLong && pick > 1 && pick != count/2 && pick != count-1) continue;
                fresh(10);
                const size_t front = MiB+(pick%2 ? 1000 : 0), behind = MiB;
                unsigned char* const mem = (unsigned char*)(uintptr_t)idle;
                Pool p;
                p.room = 0;
                p.l.when = Z::AskAlways;
                size_t bytes = 0;
                p.before = [&](const Z::Need &q, Z::Piece* to, uint64_t) -> uint64_t {
                    count = q.count;
                    if(pick >= q.count || front+q.offers[pick].bytes+behind > idleBytes) return 0;
                    bytes = q.offers[pick].bytes;
                    std::memset(mem, 0x5A, front+bytes+behind);
                    to[0].base = mem+front;
                    to[0].bytes = bytes;
                    standinLend(idle+front, bytes);
                    return pick+1;
                };
                const Step s = read(a, zero, n, &p.l);
                standinTake(idle+front);
                if(!bytes) break;
                taken++;
                stood += p.l.batches > (several ? p.rest+1 : 1);
                size_t changed = 0;
                for(size_t i = 0; i < front; i++) changed += mem[i] != 0x5A;
                for(size_t i = 0; i < behind; i++) changed += mem[front+bytes+i] != 0x5A;
                outside += changed > 0;
                unused += p.l.state != Z::Used || !s.err.empty();
                wrong += s.err.empty() && !s.values;
                if(first.empty() && (changed || p.l.state != Z::Used || !s.err.empty() || !s.values))
                    first = "; first: "+std::to_string(n)+"^3, block "+std::to_string(pick+1)+" of "+std::to_string(p.count)+", "+std::to_string(bytes)+" bytes, "+std::to_string(p.l.batches)+" rounds, "+
                            std::to_string(changed)+" bytes changed outside; "+say(p)+"; "+s.err;
            }
            const std::string name = a.path.substr(pre.size())+(r.temp < 1 ? ", its count saves nothing" : "")+", every block offered: ";
            std::printf("%s%ld taken, %ld of them with rounds\n", name.c_str(), taken, stood);
            check(!outside && !unused && !wrong, name+std::to_string(taken)+", "+std::to_string(outside)+" with bytes changed outside, "+std::to_string(unused)+" not used, "+std::to_string(wrong)+" wrong"+first);
            check(r.offered ? taken > 0 && (stood > 0 || a.chunk == 256) : !taken, name+std::to_string(taken)+" taken, "+std::to_string(stood)+" of them with rounds");
            bad(name);
        }
        standinTemp(3.21);
        unsetenv("CPPZARR_GPU_ROUNDS");
    }
    const auto done = [&]{
        std::printf("%d checks, %d failed\n", checks, failed);
        if(!failed) std::printf("GPU reads in lent memory: PASSED\n");
        std::fflush(stdout);
        return failed ? 1 : 0;
    };
    if(blocks) return done();
    ask("always");
    // The room in which a read of an array is short of memory: the largest of these at which it asks (0: at none). Of several parts: at which its first
    // part is short, so that it asks for more than room for two at once
    // (looked for once for each array and part size)
    std::map<std::string, size_t> askedAt;
    const auto asksAt = [&](const Array &a){
        const char* const mb = std::getenv("CPPZARR_GPU_PART_MB");
        size_t &at = askedAt[a.path+" "+(mb ? mb : "")];
        for(size_t mib = at ? 0 : 60; mib >= 4; mib -= 4){
            fresh(mib);
            Pool p;
            p.room = 0;
            const Step s = read(a, zero, a.side, &p.l);
            check(s.err.empty() && s.values, a.path.substr(pre.size())+" with "+std::to_string(mib)+" MiB: "+s.err);
            if(p.lends && (!several || p.count > 1)){ at = mib; break; }
        }
        return at;
    };
    std::vector<size_t> shortAt;
    for(const Array &a : all) shortAt.push_back(asksAt(a));
    for(size_t i = 0; i < all.size(); i++){
        std::printf("%s asks with %zu MiB free\n", all[i].path.substr(pre.size()).c_str(), shortAt[i]);
        check(&all[i] == &large || shortAt[i] > 0, all[i].path.substr(pre.size())+" never asks");
    }
    const size_t few = shortAt[0];
    for(const Array &a : all){
        if(&a == &large) continue;
        const size_t few = shortAt[(size_t)(&a-&all[0])];
        fresh(few);
        const Step as = read(a, zero, 256, nullptr);
        for(const size_t can : {idleBytes, 100*MiB, 40*MiB}){
            fresh(few);
            const long was = standinOrdered();
            Pool p;
            p.room = can;
            const Step s = read(a, zero, 256, &p.l);
            const std::string name = a.path.substr(pre.size())+", "+std::to_string(can/MiB)+" MiB idle: ";
            check(s.err.empty() && s.values, name+"values; "+s.err);
            check(p.lends == 1 && p.count >= 1 && p.inOrder && p.context && p.part == 0 && p.look == 0 && (several ? p.rest > 0 : p.rest == 0), name+"asked once, and rightly: "+say(p)+", "+std::to_string(p.rest)+" parts to read");
            if(p.given){
                check(p.l.state == Z::Used && p.backs == 1 && p.state == Z::Used && p.reason == Z::NoReason && p.uses > 0 && !p.usedInBack && p.sameThread && p.l.batches >= 1 && (a.cname != "zstd" || standinOrdered() > was), name+"used and given back: "+say(p));
                check(s.bytes == as.bytes, name+"files read once: "+std::to_string(s.bytes)+" bytes, else "+std::to_string(as.bytes));
            }
            else check(p.l.state == Z::Nothing && !p.backs, name+"nothing: "+say(p));
            check(alike(s, as), name+"left "+memory(s)+", else "+memory(as));
            bad(name);
        }
    }

    // Which lenders count as none: of those nothing is asked, called or written; and which sizes are asked
    {
        fresh(shortAt[0]);
        const Step as = read(z, zero, 256, nullptr);
        // (past the struct: what a later library's, or a program's own, has there)
        struct Longer { Z::Lender l; uint64_t more[4] = {7, 7, 7, 7}; };
        static_assert(offsetof(Z::Lender, ending) == Z::LenderLeast && sizeof(Z::Lender) == 112, "the lender's sizes");
        struct { const char* what; uint64_t size; int lacks; uint64_t kind; bool asked; } const lenders[] = {
            {"size 0", 0, 0, 0, false}, {"size 103", 103, 0, 0, false}, {"no lend", 112, 1, 0, false}, {"no back", 112, 2, 0, false}, {"neither", 104, 3, 0, false},
            {"kind 4", 112, 0, 4, false}, {"kind 7", 104, 0, 7, false}, {"a kind of more than 32 bits", 112, 0, uint64_t(1) << 32, false},
            {"kind 3", 112, 0, 3, true}, {"size 104, without ending", 104, 0, 0, true}, {"size 112, with ending", 112, 0, 0, true}, {"size 111, which does not hold all of ending", 111, 0, 0, true},
            {"a later struct's size", sizeof(Longer), 0, 0, true}};
        for(const auto &c : lenders){
            const std::string name = std::string("a lender, ")+c.what+": ";
            fresh(shortAt[0]);
            Pool p;
            Longer longer;
            Z::Lender &l = c.size > sizeof(Z::Lender) ? longer.l : p.l;
            l.arg = &p; l.lend = c.lacks & 1 ? nullptr : p.l.lend; l.back = c.lacks & 2 ? nullptr : p.l.back;
            l.size = c.size; l.kind = c.kind;
            // (nobody is to write there)
            l.state = 77; l.reason = 78; l.ownBatches = l.batches = 79; l.askMs = l.backMs = 80;
            static std::atomic<int> endings;
            endings = 0;
            l.ending = [](void*){ endings++; return false; };
            // (longer than the pauses in which ending is asked; where it is, until it was: a busy machine's caller can wake late)
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ for(int ms = 0; ms < (c.size >= 112 ? 5000 : 70) && !endings; ms++) std::this_thread::sleep_for(std::chrono::milliseconds(1)); return k; };
            const Step s = read(z, zero, 256, &l);
            const std::string got = "state "+std::to_string(l.state)+", reason "+std::to_string(l.reason)+", "+say(p)+", ending asked "+std::to_string(endings.load());
            check(s.err.empty() && s.values, name+"values; "+s.err);
            check(alike(s, as), name+"left "+memory(s)+", else "+memory(as));
            if(!c.asked) check(!p.lends && !p.backs && !endings && l.state == 77 && l.reason == 78 && l.ownBatches == 79 && l.batches == 79 && l.askMs == 80 && l.backMs == 80 && l.claim == Z::Untouched, name+"let alone: "+got);
            else check(p.lends == 1 && p.backs == 1 && l.state == Z::Used && l.batches >= 1 && l.batches != 79 && (endings > 0) == (c.size >= 112), name+"asked: "+got);
            check(longer.more[0] == 7 && longer.more[1] == 7 && longer.more[2] == 7 && longer.more[3] == 7, name+"nothing behind the struct");
            bad(name);
        }
    }

    // One that counts as none is no scratch at all, whatever room the GPU has, down to none: the same values, memory, driver calls,
    // threads and profile. The struct ends where memory ends that can be read, and stays as it was
    {
        const size_t page = (size_t)sysconf(_SC_PAGESIZE);
        char* const pages = (char*)mmap(nullptr, 2*page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(pages != MAP_FAILED && !mprotect(pages+page, page, PROT_NONE), "a page that cannot be read");
        struct { const char* what; uint64_t size; int lacks; uint64_t kind; } const none[] = {
            {"8 bytes long", 8, 0, 0}, {"96 bytes long", 96, 0, 0}, {"with no lend", 112, 1, 0}, {"with no back", 112, 2, 0}, {"of kind 4", 112, 0, 4}};
        struct Seen { Step s; std::string line; long threads, current; };
        const auto seen = [&](const Array &a, const size_t mib, Z::Lender* const l, Z* const with){
            Seen r;
            fresh(mib);
            const long t = started, c = standinCurrentAsked();
            r.line = profiled(pre+"line.txt", [&]{ r.s = read(a, zero, 256, l, with); });
            r.threads = started-t;
            r.current = standinCurrentAsked()-c;
            // (but for what it took, the prices, which each read makes a little better known, and the thread's number)
            const auto cut = [&r](const char* const a, const char* const b){
                const size_t from = r.line.find(a), to = from == std::string::npos ? from : r.line.find(b, from);
                if(to != std::string::npos) r.line.erase(from, to-from);
            };
            cut(" | find ", " | GPU buffers kept");
            cut(" | told ", "\n");
            cut("; lent ", "\n");
            cut(", thread ", "\n");
            return r;
        };
        const auto text = [](const Seen &r){
            std::string t = (r.s.err.empty() ? r.s.values ? "right" : "other values" : r.s.err)+"; "+memory(r.s)+", "+std::to_string(r.s.s.streams)+" streams; "+std::to_string(r.threads)+" threads; driver calls";
            for(const long c : r.s.s.counts) t += " "+std::to_string(c);
            return t+" "+std::to_string(r.current)+"; "+r.line;
        };
        int errors = 0, lines = 0, looked = 0, turn = 0;
        // (the short form: every room, each with one of the arrays; in several parts one room each)
        for(const Array* const a : {&all[0], &all[3], &all[4]}) for(const size_t mib : {60, 32, 16, 8, 4, 2, 0}){
            if(!isLong && turn++%(several ? 8 : 3)) continue;
            looked++;
            const Seen as = seen(*a, mib, nullptr, nullptr);
            const std::string where = a->path.substr(pre.size())+" with "+std::to_string(mib)+" MiB, ", want = text(as);
            const std::string twice = text(seen(*a, mib, nullptr, nullptr));
            check(twice == want, where+"no scratch, twice: "+twice+"\n  else "+want);
            errors += !as.s.err.empty();
            lines += !as.line.empty();
            for(const auto &c : none) for(const uint64_t when : {Z::ByForecast, Z::AskAlways}){
                Pool p;
                p.l.size = c.size; p.l.kind = c.kind; p.l.when = when;
                if(c.lacks & 1) p.l.lend = nullptr;
                if(c.lacks & 2) p.l.back = nullptr;
                char* const at = pages+page-c.size;
                std::memcpy(at, (const void*)&p.l, c.size);
                const std::string was(at, c.size);
                Z scratch;
                scratch.needed = scratch.used = scratch.least = 7;
                const std::string got = text(seen(*a, mib, (Z::Lender*)at, &scratch)), name = where+"a lender "+c.what+(when ? ", always: " : ": ");
                check(got == want, name+got+"\n  else "+want);
                check(!p.lends && !p.backs && !std::memcmp(at, was.data(), c.size), name+"asked, or written to");
                check(!scratch.needed && !scratch.used && !scratch.least && !scratch.tight && !scratch.startShort, name+"the scratch says that something was needed");
            }
            bad(where);
        }
        std::printf("lenders that count as none: %d of %d reads failed, %d said what they did\n", errors, looked, lines);
        check(lines > 0, "no line of the profile");
        munmap(pages, 2*page);
    }

    // Every answer that is no use, and why; the read is then as one that was lent nothing, the memory as it was
    fresh(few);
    const Step as = read(z, zero, 256, nullptr);
    struct Case { const char* what; uint64_t state, reason; int backs; std::function<uint64_t(const Z::Need&, Z::Piece*, uint64_t, Pool&)> f; };
    std::vector<Case> cases{
        {"nothing idle", Z::Nothing, Z::NoReason, 0, [](const Z::Need&, Z::Piece*, uint64_t, Pool&) -> uint64_t { standinTake(idle); return 0; }},
        {"other threads run", Z::Nothing, Z::OthersRun, 0, [](const Z::Need&, Z::Piece*, uint64_t, Pool &p) -> uint64_t { standinTake(idle); p.l.reason = Z::OthersRun; return 0; }},
        {"lend throws", Z::Nothing, Z::Threw, 0, [](const Z::Need&, Z::Piece*, uint64_t, Pool&) -> uint64_t { standinTake(idle); throw std::runtime_error("no"); }},
        {"an offer that is not there", Z::Nothing, Z::Threw, 1, [](const Z::Need &n, Z::Piece*, uint64_t, Pool&) -> uint64_t { return n.count+1; }},
        {"a piece too small", Z::Unused, Z::TooSmall, 1, [](const Z::Need&, Z::Piece* to, uint64_t k, Pool&){ to[0].bytes--; return k; }},
        {"no piece", Z::Unused, Z::TooSmall, 1, [](const Z::Need&, Z::Piece* to, uint64_t k, Pool&){ to[0].base = nullptr; return k; }},
        {"host memory", Z::Unused, Z::NotGpuMemory, 1, [](const Z::Need&, Z::Piece* to, uint64_t k, Pool &p){ static std::vector<char> host; host.resize(p.given); to[0].base = host.data(); return k; }},
        {"taken back", Z::Unused, Z::TakenBack, 1, [](const Z::Need&, Z::Piece*, uint64_t k, Pool &p){ p.l.claim = Z::TakenByLender; return k; }},
        {"a capture begun meanwhile", Z::Unused, Z::Capture, 1, [](const Z::Need&, Z::Piece*, uint64_t k, Pool&){ standinCapture(1); return k; }},
        // (the driver has dropped the kernels' memory meanwhile, and until the pieces are back it has no room for it)
        {"no memory for the kernels", Z::Unused, Z::NoRoom, 1, [](const Z::Need&, Z::Piece*, uint64_t k, Pool &p){ standinArea(size_t(1) << 40); p.inBack = []{ standinArea(0); }; return k; }},
    };
    if(!several) cases.push_back({"work on the caller's stream", Z::Unused, Z::Busy, 1, [](const Z::Need&, Z::Piece*, uint64_t k, Pool&){ standinBusy(20); return k; }});
    // (between the claim and the first use: the read is made once more, without)
    cases.push_back({"a failure before the first use", Z::Unused, Z::NoReason, 1, [](const Z::Need&, Z::Piece*, uint64_t k, Pool&){ standinFailWait(1); return k; }});
    cases.push_back({"no kernel can be launched until they are back", Z::Unused, Z::NoReason, 1, [](const Z::Need&, Z::Piece*, uint64_t k, Pool &p){ standinFail(6, 0); p.inBack = []{ standinFail(0, 0); }; return k; }});
    // (what it prints of a question that lent nothing: one word that says why, once)
    const auto why = [](const std::string &line, const uint64_t reason){
        static const char* const words[] = {"nothing", "context", "memory", "size", "room", "capture", "aside", "thread", "threw", "off", "unread", "busy", "back", "not now", "ending"};
        const std::string word = std::string(" | not lent: ")+words[reason];
        const size_t at = line.find(word);
        return at != std::string::npos && (at+word.size() == line.size() || std::strchr(" \n", line[at+word.size()])) && line.find(" | not lent: ", at+1) == std::string::npos;
    };
    for(const Case &c : cases){
        fresh(few);
        Pool p;
        p.before = [&](const Z::Need &n, Z::Piece* to, uint64_t k){ return c.f(n, to, k, p); };
        Step s;
        // (by counted time, 0.04 ms a look: else a busy machine's program may come to look when the stream's 20 ms are over)
        const bool byLooks = c.reason == Z::Busy;
        if(byLooks){ standinClock(10000); standinSteps(0, 0.04); }
        const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
        if(byLooks){ standinSteps(0, 0); standinClock(1); }
        standinCapture(0);
        const std::string name = std::string(c.what)+": ";
        check(s.err.empty() && s.values, name+"values; "+s.err);
        check(p.lends == 1 && p.l.state == c.state && p.l.reason == c.reason && p.backs == c.backs && (!c.backs || (p.state == Z::Unused && p.reason == c.reason)), name+say(p));
        check(p.patternKept && !p.uses && !p.usedInBack, name+"the pieces as they were: "+say(p));
        check(why(line, c.reason), name+"the profile's word: "+line);
        // (and from the files what a read that asks nobody reads, but for one that is made once more: that reads them again)
        const bool again = c.state == Z::Unused && c.reason == Z::NoReason;
        check(again ? s.bytes > as.bytes : s.bytes == as.bytes, name+std::to_string(s.bytes)+" bytes read, else "+std::to_string(as.bytes));
        check(alike(s, as), name+"left "+memory(s)+", else "+memory(as));
        bad(name);
    }
    // No thread can be started for the question (the last one that was, where the same read asks): nobody is asked
    {
        long number = 0, last = 0;
        Step s;
        for(int i = 0; i < 2; i++){
            fresh(few);
            Pool p;
            const long was = started;
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t) -> uint64_t { number = started-was; standinTake(idle); return 0; };
            s = read(z, zero, 256, &p.l);
            check(s.err.empty() && p.lends == 1 && number > 0, "the question's thread: "+say(p)+"; "+s.err);
        }
        fresh(few);
        Pool p;
        refused = last = started+number;
        const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
        refused = -1;
        const std::string name = "no thread can be started: ";
        check(started >= last, name+"none was refused");
        check(s.err.empty() && s.values, name+"values; "+s.err);
        check(!p.lends && !p.backs && p.l.state == Z::Nothing && p.l.reason == Z::NoThread, name+say(p));
        check(why(line, Z::NoThread), name+"the profile's word: "+line);
        check(s.bytes == as.bytes, name+std::to_string(s.bytes)+" bytes read, else "+std::to_string(as.bytes));
        check(alike(s, as), name+"left "+memory(s)+", else "+memory(as));
        bad(name);
    }
    // While the question is open another call's work does not end, and is set aside until the pieces are back: what was lent is not used
    // (how much it reads of the files is not held against another read: none can begin beside such work)
    {
        fresh(few);
        Pool p;
        Step other;
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){
            standinStall(2);
            setenv("CPPZARR_GPU_TIMEOUT", "0.2", 1);
            other = read(z, zero, 64, nullptr);
            unsetenv("CPPZARR_GPU_TIMEOUT");
            return k;
        };
        p.inBack = []{ standinStall(-1); };
        Step s;
        const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); }), name = "another call's work set aside: ";
        standinStall(-1);
        check(other.err.find("may still") != std::string::npos, name+"the other call: "+other.err);
        check(s.err.empty() && s.values, name+"values; "+s.err);
        check(p.lends == 1 && p.backs == 1 && p.l.state == Z::Unused && p.l.reason == Z::SetAside && p.state == Z::Unused && p.reason == Z::SetAside, name+say(p));
        check(p.patternKept && !p.uses && !p.usedInBack, name+"the pieces as they were: "+say(p));
        check(why(line, Z::SetAside), name+"the profile's word: "+line);
        // (its slot goes back, and with it its buffers)
        read(z, zero, 64, nullptr);
        gpuReleaseBuffers();
        StandinState left;
        standinState(&left, 1);
        check(left.libPinned == 0 && left.libBuffers <= 1, name+std::to_string(left.libPinned)+" bytes pinned and "+std::to_string(left.libBuffers)+" buffers left");
        bad(name);
    }

    // What a read says that it needs, by which a caller chooses the block for the next one: held against the same read with room. One short of memory needs no less than
    // its largest part as planned, with all that nvCOMP asks for, however small its own parts were cut and however little the count of its frames came to; and the same least.
    // With one part, just as much; with several that go one by one, one part's, never more than with room, and its least may be that of a smaller part, as the later ones were cut
    // before they were planned. Nothing at all, and never something in between, only where the CPU decompresses it from its first part on: no call that may be lent a block does,
    // it needs what one with room does, though it fails (the short form: every way for one array, and for the others and with the limit some of them; three rooms.
    // With limit 0 one read, whose only part is cut in two and those once more: two of its pieces are not what is in flight at ease)
    {
        struct How { const char* what; bool keep, cached, lender; uint64_t when; bool lends; const char* ask; };
        const std::vector<How> hows{{"nothing lent", false, false, false, 0, false, nullptr}, {"nothing lent, nothing cached", false, true, false, 0, false, nullptr}, {"its buffers kept", true, true, false, 0, false, nullptr},
            {"asked in vain", false, false, true, Z::AskAlways, false, nullptr}, {"asked in vain, its buffers kept", true, true, true, Z::AskAlways, false, nullptr}, {"asked, and lent", false, true, true, Z::AskAlways, true, nullptr},
            {"by the forecast, nothing idle", false, false, true, Z::ByForecast, false, nullptr}, {"by the forecast, asked in vain", false, true, true, Z::ByForecast, false, "always"},
            {"by the forecast, lent", false, true, true, Z::ByForecast, true, "always"}, {"switched off", false, true, true, Z::ByForecast, false, "never"}};
        long rows = 0, onCpu = 0, fails = 0, cut = 0, turn = 0;
        double lowest = 1, highest = 0;
        for(const char* const limit : {(const char*)nullptr, "2", "0"}){
            const bool one = limit && *limit == '0' && !isLong;
            if(limit) setenv("CPPZARR_GPU_LIMIT", limit, 1); else unsetenv("CPPZARR_GPU_LIMIT");
            for(const Array &a : all) for(const uint64_t n : {256, 128}) for(const How &h : hows){
                if(one && !(n == 128 && &a == &all[3] && h.cached && !h.keep && !h.lender)) continue;
                if(!isLong && !one && (n == 128 || &a == &z32 || ((limit || &a != &z) && turn++%5))) continue;
                const std::string name = a.path.substr(pre.size())+", "+std::to_string(n)+"^3, "+h.what+(limit ? std::string(", limit ")+limit : "")+", ";
                Z roomy;
                std::string line;
                for(const size_t mib : {2000, 130, 110, 60, 40, 28, 16, 10, 6, 3, 1}){
                    if(!isLong && mib != 2000 && mib != 110 && mib != 28 && mib != 3) continue;
                    fresh(mib);
                    ask(h.ask);
                    Pool p;
                    if(!h.lends) p.room = 0;
                    p.l.when = h.when;
                    Z with;
                    with.keep = h.keep;
                    with.nothingCached = h.cached;
                    const Step s = read(a, zero, n, h.lender ? &p.l : nullptr, &with);
                    if(mib == 2000){
                        roomy.needed = with.needed;
                        roomy.least = with.least;
                        check(s.err.empty() && with.least > 0 && with.needed >= with.least && (several || with.needed == with.least), name+"with room: "+std::to_string(with.needed)+" and "+std::to_string(with.least)+"; "+s.err);
                        continue;
                    }
                    rows++;
                    // (a call that was lent nothing, or whose lender is always asked, never goes to the CPU by itself)
                    const bool mayCpu = h.keep ? h.cached : h.lender && h.when == Z::ByForecast, none = !with.needed && !with.least;
                    onCpu += none;
                    fails += !s.err.empty();
                    if(s.err.empty() && !none){ const double of = (double)with.needed/(double)roomy.needed; lowest = std::min(lowest, of); highest = std::max(highest, of); }
                    cut += with.tight && !none;
                    if(!(none ? mayCpu && s.err.empty() && !s.s.counts[4] : (several ? with.least > 0 && with.least <= roomy.least : with.least == roomy.least) && with.needed >= with.least && with.needed <= roomy.needed))
                        line += "; "+std::to_string(mib)+" MiB free: "+std::to_string(with.needed)+" and "+std::to_string(with.least)+", "+std::to_string(s.s.counts[4])+" batches, "+say(p)+" "+s.err;
                }
                check(line.empty(), name+"needs with room "+std::to_string(roomy.needed)+" bytes, "+std::to_string(roomy.least)+" at least"+line);
            }
        }
        unsetenv("CPPZARR_GPU_LIMIT");
        ask("always");
        std::printf("what reads short of memory need: %ld, %ld of them done in smaller parts or rounds, %ld on the CPU, %ld failed; between %.3f and %.3f of what one with room does\n", rows, cut, onCpu, fails, lowest, highest);
        check(cut > 10 && onCpu > 3 && fails > 3, "what reads short of memory need: too few of a kind");
        bad("what reads short of memory need");
    }
    // A read refused 1, 3 and 20 times, in every way, and done its own way each time, with the buffers of that left for the next; then the block is there: each question
    // names the blocks that the first one of all did, with nothing held (but for those that its own way does as well by now), and the last read runs in the same one as if nobody had been refused. (Asked whatever the
    // forecast says, so that no pause and nothing learnt comes between them. The short form: three arrays, one or two rooms each, and refused 6 times at the most)
    {
        struct No { const char* what; std::function<uint64_t(const Z::Need&, Z::Piece*, uint64_t, Pool&)> f; };
        const std::vector<No> nos{
            {"nothing idle", [](const Z::Need&, Z::Piece*, uint64_t, Pool&) -> uint64_t { standinTake(idle); return 0; }},
            {"other threads run", [](const Z::Need&, Z::Piece*, uint64_t, Pool &p) -> uint64_t { standinTake(idle); p.l.reason = Z::OthersRun; return 0; }},
            {"a piece too small", [](const Z::Need&, Z::Piece* to, uint64_t k, Pool&){ if(k) to[0].bytes--; return k; }}};
        long rows = 0, choice = 0, kept = 0, others = 0, later = 0;
        for(const Array &a : all) for(const size_t mib : {6, 10, 16, 22, 28, 40}) for(const No &no : nos){
            if(!isLong && !(&a == &z && (mib == 10 || mib == 22)) && !(&a == &large && mib == 10) && !(a.cname == "lz4" && mib == 40)) continue;
            const std::string name = a.path.substr(pre.size())+", "+std::to_string(mib)+" MiB free, "+no.what+": ";
            std::vector<uint64_t> first;
            uint64_t own = 0, given = 0, batches = 0, one = 0;
            // (the block for one part, whole: the first offer to a read asked always. With no room for one, or it is not asked)
            {
                fresh(6);
                Pool p;
                p.l.when = Z::AskAlways;
                p.before = [&](const Z::Need &n, Z::Piece*, uint64_t k){ one = n.count ? n.offers[0].bytes : 0; return k; };
                const Step s = read(a, zero, 256, &p.l);
                check(s.err.empty() && s.values && one > 0 && p.backs == p.lends, name+"asked always: "+s.err+"; "+say(p));
            }
            for(const int times : {0, 1, isLong ? 3 : 6, 20}){
                if(!isLong && times > 6) continue;
                fresh(mib);
                std::string e, what;
                size_t held = 0;
                uint64_t seen = 0;
                for(int i = 0; i <= times; i++){
                    Pool p;
                    std::vector<uint64_t> offers;
                    p.before = [&](const Z::Need &n, Z::Piece* to, uint64_t k){ for(uint64_t o = 0; o < n.count; o++) offers.push_back(n.offers[o].bytes); return i < times ? no.f(n, to, k, p) : k; };
                    const Step s = read(a, zero, 256, &p.l);
                    e += s.err;
                    if(!s.values) e += " wrong values";
                    if(!times){ first = offers; own = p.l.ownBatches; given = p.given; batches = p.l.batches; }
                    others += p.l.ownBatches != own;
                    // (kept buffers may let its own way take fewer batches than the first one's: then no more is asked for than what takes fewer still, from the front)
                    // (one offer for each count of batches below its own way's; before them, to a read of several parts, offers[0] is the one for two parts at once)
                    const bool ahead = !offers.empty() && offers[0] > one;
                    const size_t two = ahead && p.rest;
                    if(ahead && !p.rest) what += "; two parts at once offered to a read of one";
                    // (the first read was not asked: room for a part whole, but too close to tell. With its buffers there the next ones are sure of one part at
                    // a time, and are asked for two at once, the same block each time)
                    if(seen && offers.empty()) what += "; not asked any more, "+std::to_string(i);
                    if(times && first.empty() && !offers.empty() && two && p.l.ownBatches == 1 && i){
                        if(offers.size() != 1 || offers[0] < 2*one || (seen && offers[0] != seen) || (i == times && (p.given != offers[0] || p.l.state != Z::Used)))
                            what += "; asked from the second read on, "+std::to_string(i)+": "+std::to_string(offers.size())+" offers, the first "+std::to_string(offers[0])+" bytes, before "+std::to_string(seen)+", one part "+std::to_string(one)+", "+say(p);
                        seen = offers[0];
                        later++;
                        held = s.s.libBytes;
                        kept += i < times && held > MiB;
                        continue;
                    }
                    const bool same = p.l.ownBatches == own ? offers == first : !offers.empty() && offers.size()-two < p.l.ownBatches && offers.size() <= first.size() && std::equal(offers.begin(), offers.end(), first.begin());
                    if(!same || (i == times && times && (p.given != given || p.l.batches != batches || (p.l.state == Z::Used) != (given > 0))))
                        what += "; "+std::string(i == times ? "lent after " : "refused before ")+std::to_string(i)+": "+std::to_string(offers.size())+" offers, else "+std::to_string(first.size())+", the first "+std::to_string(offers.empty() ? 0 : offers[0])+
                                " bytes, else "+std::to_string(first.empty() ? 0 : first[0])+", its own way "+std::to_string(p.l.ownBatches)+" batches, else "+std::to_string(own)+", "+std::to_string(held)+" bytes held before, "+say(p);
                    held = s.s.libBytes;
                    kept += i < times && held > MiB;
                }
                rows++;
                check(e.empty() && what.empty(), name+std::to_string(times)+" times"+what+" "+e);
            }
            choice += first.size() > 1;
            bad(name);
        }
        std::printf("refused, and then lent: %ld rows, %ld with several offers, %ld reads that left buffers, %ld whose own way took another number of batches than the first, %ld asked though the first was not\n", rows, choice, kept, others, later);
        check(!isLong || (later > 0) == several, "refused, and then lent: "+std::to_string(later)+" reads asked though the first was not");
        check(choice > 2 && kept > (isLong ? 50 : 30), "refused, and then lent: too few of a kind");
    }

    // Lent less than its first offer asks for: more rounds, and what it tells the forecast is held against the time told for those
    if(!several){
        // (so little that the read's own way takes several rounds: with 60 MiB 2 do, and 1 is the only offer)
        const size_t few = 30;
        // (the time is counted, as above: on a busy machine a question can take longer than a loan here, and the lender is then told 0 for every offer. 1 ms a question; those before are forgotten.
        // 0.05 ms for each reading of the clock until the question: what the read does since the decision)
        standinClock(10000);
        standinSteps(2.5, 0.04);
        standinWait(6000);
        fresh(few);
        Pool p;
        std::vector<Z::Offer> offers;
        size_t took = 0;
        p.before = [&](const Z::Need &n, Z::Piece*, uint64_t k){ standinReading(0); standinWait(1); offers.assign(n.offers, n.offers+n.count); took = (size_t)k; return k; };
        std::string e;
        const auto line_ = [&]{ return profiled(pre+"line.txt", [&]{ standinReading(0.05); e = read(z, zero, 256, &p.l).err; standinReading(0); }); };
        std::string line = line_();
        std::printf("borrowed: %s\n", line.c_str());
        check(e.empty() && offers.size() > 1, "a line: "+e+", "+std::to_string(offers.size())+" offers");
        if(offers.size() > 1){
            fresh(few);
            p.room = offers[1].bytes;
            line = line_();
            std::printf("borrowed, a later offer: %s\n", line.c_str());
            // (that forecast has the program's work in it as it was expected, at least until the question; the offers have none of it, once it has ended)
            // (nor what the read did since the decision, nor what a question takes)
            double before = -1, forecast = -1, wait = -1, work = -1, gone = -1, asking = -1;
            const size_t less = line.find("to the lender without ");
            if(less != std::string::npos) std::sscanf(line.c_str()+less, "to the lender without %lf ms since that and %lf", &gone, &asking);
            const size_t asked = line.find("after a wait of ");
            if(asked != std::string::npos) std::sscanf(line.c_str()+asked, "after a wait of %lf ms (%lf forecast", &wait, &work);
            const size_t at = line.find("of its own ("), to = line.find("forecast ", at == std::string::npos ? 0 : at);
            if(at != std::string::npos) std::sscanf(line.c_str()+at, "of its own (%lf", &before);
            if(to != std::string::npos) std::sscanf(line.c_str()+to, "forecast %lf", &forecast);
            const double told = offers[1].ms+gone+asking;
            check(e.empty() && took == 2 && p.l.state == Z::Used && work >= 0 && gone >= 0.05 && asking >= 1 && asking < 2 && forecast-before-told > -0.02 && forecast-before-told < std::max(0.0, work-before)+0.02 && std::fabs(offers[1].ms-offers[0].ms) > 0.02,
                  "told by the offer it ran in: offer "+std::to_string(took)+", forecast "+std::to_string(forecast)+" with "+std::to_string(before)+" before it, "+std::to_string(gone)+" since and "+std::to_string(asking)+" of asking, "+std::to_string(offers[0].ms)+" and "+std::to_string(offers[1].ms)+" for the first two, the program's work "+std::to_string(work));
        }
        p.room = 0;
        fresh(few);
        std::printf("asked in vain: %s\n", line_().c_str());
        // Questions that take 5 ms more: what the next ones cost, by the middle one of the last five, is not in the offers' time
        if(offers.size() > 1){
            const auto quick = p.before;
            p.before = [&](const Z::Need &n, Z::Piece* to, uint64_t k){ standinWait(5); return quick(n, to, k); };
            for(int i = 0; i < 4; i++){ fresh(few); line_(); }
            p.before = quick;
            fresh(few);
            line = line_();
            double asking = -1, gone = -1, told = -1;
            const size_t less = line.find("to the lender without "), at = line.find("; told ");
            if(less != std::string::npos) std::sscanf(line.c_str()+less, "to the lender without %lf ms since that and %lf", &gone, &asking);
            if(at != std::string::npos) std::sscanf(line.c_str()+at, "; told %lf", &told);
            check(e.empty() && asking >= 6 && asking < 7 && gone >= 0 && std::fabs(offers[0].ms-std::max(0.0, told-gone-asking)) < 0.01,
                  "after questions of 6 ms the lender is told "+std::to_string(offers.empty() ? -1 : offers[0].ms)+" ms, of "+std::to_string(told)+" from the decision on, "+std::to_string(gone)+" since and "+std::to_string(asking)+" of asking");
        }
        p.room = idleBytes;
        p.before = [](const Z::Need&, Z::Piece*, uint64_t k){ standinReading(0); standinFail(1, 0); return k; };
        p.inBack = []{ standinFail(0, 0); };
        fresh(few);
        std::printf("failed in it: %s\n", line_().c_str());
        standinSteps(0, 0);
        standinClock(1);
        bad("the profile's line");
    }

    // The driver holds up each look at the device's free memory for 180 ms (gpuaskwhen has 50 too, without a clock): a read asks for it as often in lent memory as by its own way, and none of
    // that time is told, before the question or after it, whatever way it takes. What the lender takes is told in full. (Three reads in a row, the first with nothing held. How long a read
    // takes says nothing on a busy machine: the same one told 110 to 370 ms, looks or not. So the times of one read are held against each other. What it tells and all
    // its looks lie apart, and together they are no more than the time it took: with a look told as well they are 180 ms more. With CPPZARR_TEST_TIMES=1, on a quiet machine, also against
    // reads whose looks take no time, of three such rows the least each)
    if(!blocks){
        struct Told { double ms = 1e9, before = 1e9, zero = 1e9; long looks = 0; };
        const char* const byTime = std::getenv("CPPZARR_TEST_TIMES");
        const bool timed = byTime && std::atoi(byTime);
        const auto msTo = [](const std::chrono::steady_clock::time_point t){ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count(); };
        // (left: how many looks a read leaves out; one that found nothing looks once more)
        const auto row = [&](const std::string &way, const size_t mib, const double held, const double lends){
            std::array<Told, 3> t;
            const int left = way == "nothing found" ? 2 : 1;
            for(int k = 0; k < (timed ? 3 : 1); k++){
                fresh(mib);
                double over = 1e9;
                for(int i = 0; i < 3; i++){
                    Told &u = t[(size_t)i];
                    Pool p;
                    if(way == "nothing found") p.room = 0;
                    double wall = 0, wallThen = 0;
                    std::chrono::steady_clock::time_point began;
                    p.before = [&](const Z::Need&, Z::Piece*, uint64_t n){ wallThen = msTo(began); if(lends > 0) usleep((useconds_t)(1e3*lends)); return n; };
                    Step s;
                    standinLooking(held);
                    const std::string l = profiled(pre+"line.txt", [&]{ began = std::chrono::steady_clock::now(); s = read(z, zero, 256, way == "nobody" ? nullptr : &p.l); wall = msTo(began); });
                    standinLooking(0);
                    const std::string name = way+", "+std::to_string(mib)+" MiB, read "+std::to_string(i)+(lends > 0 ? ", the lender takes " : ", looks of ")+std::to_string(lends > 0 ? lends : held)+" ms: ";
                    check(s.err.empty() && s.values && (way != "borrowed" || p.l.state == Z::Used), name+s.err+"; "+say(p));
                    double ms = -1, before = -1, out = -1, own = -1;
                    const size_t at = l.find(" | told "), to = l.find(" batches; ", at == std::string::npos ? 0 : at), by = l.find(" ms, its own way ");
                    if(at != std::string::npos) std::sscanf(l.c_str()+at, " | told %lf ms of its own (%lf before", &ms, &before);
                    if(to != std::string::npos) std::sscanf(l.c_str()+to, " batches; %lf ms of asking for the free memory left out", &out);
                    if(by != std::string::npos) std::sscanf(l.c_str()+by, " ms, its own way %lf", &own);
                    std::printf("%stold %.2f ms (%.2f before the question, which came after %.2f), %.2f left out, of %.2f; %ld looks; its own way %.3f, forecast %.3f\n", name.c_str(), ms, before, wallThen, out, wall, s.s.counts[3], p.zeroMs, own);
                    check(ms > 0 && before >= 0 && out >= 0 && s.s.counts[3] > 0, name+"not told: "+l);
                    check(out >= left*held && ms+(double)s.s.counts[3]*held <= wall+0.01, name+"told "+std::to_string(ms)+" ms, "+std::to_string(out)+" left out, "+std::to_string(s.s.counts[3])+" looks, of "+std::to_string(wall)+" ms");
                    check(ms >= lends, name+"told "+std::to_string(ms)+" ms");
                    if(way != "nobody"){
                        // (one look came before the question. The lender counts from the read's beginning, so that look is in what it hears of the read's own way, and so is what the read's
                        // buffers took to make: together no more than the time gone by until the question without the read's own until then. The buffers take some us, on a busy machine more: how
                        // much is not told. So that nothing else is in it: at the least in one of the three reads it is not 0.1 ms more than the looks)
                        check(p.lends == 1 && before+held <= wallThen+0.01, name+"told "+std::to_string(before)+" ms before the question, which came after "+std::to_string(wallThen));
                        check(own > 0 && p.zeroMs-own >= held-0.01 && p.zeroMs-own <= wallThen-before+0.01, name+"the lender hears of "+std::to_string(p.zeroMs)+" ms by its own way, forecast "+std::to_string(own)+", asked after "+std::to_string(wallThen)+" ms, "+std::to_string(before)+" of its own");
                        over = std::min(over, p.zeroMs-own-out);
                    }
                    u.ms = std::min(u.ms, ms);
                    u.before = std::min(u.before, before);
                    if(p.lends) u.zero = std::min(u.zero, p.zeroMs);
                    u.looks = std::max(u.looks, s.s.counts[3]);
                    bad(name);
                }
                check(way == "nobody" || over < 0.1, way+", "+std::to_string(mib)+" MiB"+(lends > 0 ? ", a slow lender" : "")+": the lender hears of "+std::to_string(over)+" ms and more by the read's own way that are neither forecast nor looks");
            }
            return t;
        };
        // (30 MiB: its own way is rounds; 3: the CPU's. alone: with nobody to ask, in the same room)
        std::array<Told, 3> alone;
        const double held = 180;
        for(const auto &w : std::vector<std::pair<std::string, size_t>>{{"nobody", 3}, {"nobody", 30}, {"nothing found", 30}, {"borrowed", 30}}){
            const std::string name = w.first+", "+std::to_string(w.second)+" MiB: ";
            const auto t = row(w.first, w.second, held, 0);
            if(w.first == "nobody") alone = t;
            for(size_t i = 0; i < 3; i++) check(w.first == "nothing found" || t[i].looks == alone[i].looks, name+std::to_string(t[i].looks)+" looks, by its own way "+std::to_string(alone[i].looks));
            const auto slow = w.first == "borrowed" ? row(w.first, w.second, 0, held) : t;
            if(!timed) continue;
            const auto quiet = row(w.first, w.second, 0, 0);
            for(size_t i = 0; i < 3; i++){
                check(std::fabs(t[i].ms-quiet[i].ms) < held/2 && std::fabs(t[i].before-quiet[i].before) < held/2, name+"told "+std::to_string(t[i].ms)+" ms, "+std::to_string(t[i].before)+" before the question; else "+std::to_string(quiet[i].ms)+", "+std::to_string(quiet[i].before));
                if(w.first != "nobody") check(std::fabs(t[i].zero-quiet[i].zero-held) < held/2, name+"the lender hears of "+std::to_string(t[i].zero)+" ms by its own way, else "+std::to_string(quiet[i].zero));
                if(w.first == "borrowed") check(std::fabs(slow[i].ms-quiet[i].ms-held) < held/2 && std::fabs(slow[i].before-quiet[i].before) < held/2, name+"told "+std::to_string(slow[i].ms)+" ms with a slow lender, else "+std::to_string(quiet[i].ms));
            }
        }
    }

    // Others take or free GPU memory while the lender looks, and the read runs in what it is lent: it leaves the buffers that its own way would have left by
    // what was free before the question, or, where the device no longer has the room, others that fit. No error, and never more than by its own way
    // (the short form: every fourth of them)
    const std::vector<std::pair<size_t, size_t>> changes{{140, 110}, {120, 90}, {100, 70}, {80, 50}, {60, 30}, {50, 20}, {40, 10}, {36, 6}, {34, 4}, {110, 140}, {90, 120}, {70, 100}, {50, 80}, {30, 60}, {24, 54}, {16, 46}, {10, 40}};
    if(!blocks) for(size_t c = 0; c < changes.size(); c += isLong ? 1 : 4) for(const bool later : {false, true}){
        const auto &w = changes[c];
        fresh(w.second);
        const Step then = read(z, zero, 256, nullptr);
        fresh(w.first);
        if(later) read(z, zero, 256, nullptr);
        const Step own = read(z, zero, 256, nullptr);
        fresh(w.first);
        if(later) read(z, zero, 256, nullptr);
        Pool p;
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ room(w.second*MiB); return k; };
        const Step s = read(z, zero, 256, &p.l);
        const std::string name = std::to_string(w.first)+" MiB free, "+std::to_string(w.second)+" once the lender has looked"+(later ? ", a later read: " : ": ");
        if(!p.lends) continue;   // (in parts, with room for them)
        std::printf("%sleft %.1f MiB of buffers in %ld, %.1f free; its own way %.1f in %ld, %.1f free, and with what there is now %.1f in %ld\n", name.c_str(), (double)s.s.libBytes/(double)MiB, s.s.libBuffers, (double)s.s.free/(double)MiB, (double)own.s.libBytes/(double)MiB, own.s.libBuffers, (double)own.s.free/(double)MiB, (double)then.s.libBytes/(double)MiB, then.s.libBuffers);
        check(own.err.empty() && s.err.empty() && s.values && p.l.state == Z::Used, name+s.err+"; "+say(p));
        // (a part whose buffers are not planned is tried whole first, and cut where the device refuses that: then as by its own way with the room there is now)
        const bool now = several && w.second > w.first && s.s.libHash == then.s.libHash && s.s.libBuffers == then.s.libBuffers;
        check((now || s.s.libBytes <= own.s.libBytes) && (later || s.s.libBytes <= w.second*MiB), name+std::to_string(s.s.libBytes)+" bytes left, by its own way "+std::to_string(own.s.libBytes));
        if(w.second > w.first && !now) check(s.s.libHash == own.s.libHash && s.s.libBuffers == own.s.libBuffers, name+"other buffers than its own way leaves: "+memory(s)+", else "+memory(own));
        const Step next = read(z, zero, 256, nullptr);
        check(next.err.empty() && next.values, name+"the read after it: "+next.err);
        bad(name);
    }
    // Reads in a row while the program takes and frees GPU memory between them: after each, as much is free as after the same read without a lender
    // (the short form: of one array)
    if(!blocks) for(const Array* a : {&all[0], &all[1]}) if(isLong || a == &all[0]){
        const std::vector<size_t> has = several ? std::vector<size_t>{30, 26, 20, 22, 15, 12, 12, 16, 24, 30, 28, 16, 16, 16, 20, 30} : std::vector<size_t>{60, 52, 40, 44, 30, 20, 12, 26, 48, 60, 34, 16, 100, 80, 28, 130};
        std::vector<Step> was;
        int borrowed = 0;
        for(const bool lent : {false, true}){
            fresh(has[0]);
            for(size_t i = 0; i < has.size(); i++){
                room(has[i]*MiB);
                Pool p;
                const Step s = read(*a, zero, 256, lent ? &p.l : nullptr);
                const std::string name = a->path.substr(pre.size())+", read "+std::to_string(i)+" in a row, "+std::to_string(has[i])+" MiB: ";
                check(s.err.empty() && s.values, name+s.err+"; "+say(p));
                if(!lent){ was.push_back(s); continue; }
                borrowed += p.l.state == Z::Used;
                check(s.s.free >= was[i].s.free && alike(s, was[i]), name+memory(s)+", without a lender "+memory(was[i]));
                bad(name);
            }
        }
        std::printf("%s: %d of %zu reads in a row borrowed\n", a->path.substr(pre.size()).c_str(), borrowed, has.size());
        check(borrowed > (several ? 5 : 10), "too few reads borrowed");
    }

    // The device's memory taken by others while the lender looks, and nothing found: the read goes by what there is now
    for(const size_t left : {40, 24, 12, 6}) if(left < few){
        fresh(few);
        Pool p;
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t) -> uint64_t { standinTake(idle); room(left*MiB); return 0; };
        const Step s = read(z, zero, 256, &p.l);
        check(s.err.empty() && s.values && p.lends == 1 && p.l.state == Z::Nothing, "memory taken meanwhile, "+std::to_string(left)+" MiB left: "+s.err+"; "+say(p));
        bad("memory taken meanwhile");
    }

    // nvCOMP says that a stream failed: the pieces go back, and the read is made once more with everything decoded on the host, nothing borrowed
    // and nvCOMP not called again. With CPPZARR_GPU_STRICT=1 it fails, once. (Two parts at once: the same. Only with CPPZARR_GPU_STRICT=1 it is made
    // once more as with nobody to ask, whose part finds the same with its bytes there, and tells of them: its error, word for word)
    for(const long call : {1, 2, 3}) for(const bool strict : {false, true}){
        if(!several && call > 2) continue;
        const std::string name = "nvCOMP's error in its call "+std::to_string(call)+(strict ? ", CPPZARR_GPU_STRICT=1: " : ": ");
        if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
        fresh(few);
        Pool p;
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ standinError(several ? -call : call); return k; };
        long called = -1;
        p.inBack = [&]{ StandinState s; standinState(&s, 0); called = s.counts[4]; };
        Step s;
        const std::string said = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
        standinError(0);
        if(!several) unsetenv("CPPZARR_GPU_STRICT");
        if(p.l.state == Z::Used && !several && call > 1) continue;   // (one call served it)
        check(strict ? s.err.find("CPPZARR_GPU_STRICT is set, and nvCOMP") != std::string::npos : s.err.empty() && s.values, name+s.err);
        check(p.lends == 1 && p.backs == 1 && p.l.state == Z::Again && p.state == Z::Again && !p.usedInBack, name+say(p));
        if(several && call == 1 && !strict) check(said.find(" reported an error in a read of 64 chunks; such a read is made on the CPU instead") != std::string::npos, name+"not said: "+said);
        if(several){
            fresh(few);
            standinError(-1);
            const Step w = read(z, zero, 256, nullptr);
            standinError(0);
            unsetenv("CPPZARR_GPU_STRICT");
            check(s.err == w.err && alike(s, w), name+s.err+" / "+w.err+"; left "+memory(s)+", else "+memory(w));
        }
        if(!several || !strict) check(called > 0 && s.s.counts[4] == called, name+std::to_string(s.s.counts[4])+" calls of nvCOMP, "+std::to_string(called)+" before the pieces were back");
        fresh(few);
        const Step next = read(z, zero, 256, nullptr);
        check(next.err.empty() && next.values, name+"the read after it: "+next.err);
        bad(name);
    }

    // Begun in the lent memory and failed there: made once more without it. Every launch of the kernel that places the decoded bytes fails until the pieces are back
    {
        fresh(few);
        Pool p;
        p.before = [](const Z::Need&, Z::Piece*, uint64_t k){ standinFail(1, 0); return k; };
        p.inBack = []{ standinFail(0, 0); };
        const Step s = read(z, zero, 256, &p.l);
        check(s.err.empty() && s.values && p.lends == 1 && p.backs == 1 && p.l.state == Z::Again && p.state == Z::Again && !p.usedInBack, "failed in it: "+say(p)+"; "+s.err);
        check(alike(s, as), "failed in it: left "+memory(s)+", else "+memory(as));
        // (one that fails the second time too: the error of a read that was lent nothing)
        fresh(few);
        standinFail(1, 0);
        const Step w = read(z, zero, 256, nullptr);
        standinFail(0, 0);
        fresh(few);
        Pool q;
        q.before = p.before;
        const Step t = read(z, zero, 256, &q.l);
        standinFail(0, 0);
        check(!t.err.empty() && t.err == w.err && q.lends == 1 && q.backs == 1, "failed twice: "+t.err+" / "+w.err+"; "+say(q));
        bad("failed in it");
    }

    // A read inside lend and back, with the library's buffers let go there, and another thread's read begun meanwhile: none waits for the other
    {
        fresh(few);
        Pool p;
        std::string e1, e2, e3;
        Ptr other = 0, third = 0;
        standinProgram(1);
        standinFree(200*MiB);
        cuMemAlloc_v2(&other, 2*64*64*64);
        cuMemAlloc_v2(&third, 2*64*64*64);
        standinProgram(0);
        standinLend(other, 2*64*64*64);
        standinLend(third, 2*64*64*64);
        fresh(few);
        const auto inside = [&](std::string &e){ gpuReleaseBuffers(); room(few*MiB); e = read(z, zero, 64, nullptr, nullptr, other).err; gpuReleaseBuffers(); room(few*MiB); };
        std::thread t;
        p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ inside(e1); t = std::thread([&]{ e3 = read(z, zero, 64, nullptr, nullptr, third).err; }); return k; };
        p.inBack = [&]{ inside(e2); };
        const auto from = std::chrono::steady_clock::now();
        const Step s = read(z, zero, 256, &p.l);
        if(t.joinable()) t.join();
        const double took = std::chrono::duration<double>(std::chrono::steady_clock::now()-from).count();
        check(p.lends == 1 && s.err.empty() && s.values && e1.empty() && e2.empty() && e3.empty() && took < 5, "reads inside lend and back: "+s.err+e1+e2+e3+", "+std::to_string(took)+" s; "+say(p));
        bad("reads inside lend and back");
    }

    // Whom the lender wants asked. Always: as a call that was lent nothing, whose own buffers go at its end; needed as without a lender
    {
        fresh(200);
        Z none;
        const Step n = read(z, zero, 256, nullptr, &none);
        fresh(few);
        Pool p;
        p.l.when = Z::AskAlways;
        Z with;
        const Step s = read(z, zero, 256, &p.l, &with);
        check(s.err.empty() && s.values && n.err.empty() && p.lends == 1 && p.l.state == Z::Used, "always: "+s.err+"; "+say(p));
        check(s.s.libBytes <= n.s.libBytes, "always: left "+memory(s)+", else "+memory(n));
        check(with.used > 0 && with.needed > 0 && with.needed >= with.used/2, "always: needed "+std::to_string(with.needed)+", used "+std::to_string(with.used));
        fresh(2000);
        Pool q;
        q.l.when = Z::AskAlways;
        const Step r = read(z, zero, 256, &q.l);
        check(r.err.empty() && r.values && !q.lends && q.l.state == Z::NotAsked, "always, with room: "+say(q));
        // (and once it is through nothing more is made for it: no pass that leaves the buffers of a read whose caller was not asked)
        fresh(few);
        Pool once;
        long made = -1;
        once.l.when = Z::AskAlways;
        once.before = [&](const Z::Need&, Z::Piece*, const uint64_t k){ StandinState now; standinState(&now, 0); made = now.counts[0]; return k; };
        const Step o1 = read(z, zero, 256, &once.l);
        check(o1.err.empty() && o1.values && once.l.state == Z::Used && o1.s.counts[0] == made, "always: "+std::to_string(o1.s.counts[0]-made)+" buffers of its own after the question; "+say(once));
        // (a lender that holds the offers' times against what the read takes without them, as the wrapper's does: gone ms of it are over, and the program's
        // other threads need work ms of the time in which they would stand still. Asked for always, it lends whatever an offer takes; by the forecast it
        // declines one that is slower than the rest of the read's own way, and one for which the others would stand still too long. What an offer
        // takes is only known by the forecast: a read that asks for always does not count its own way's parts, and tells 0 for both)
        for(const bool always : {true, false}) for(const auto &c : std::vector<std::pair<double, double>>{{1e6, 0}, {0, 1e6}}){
            ask("always");
            fresh(few);
            Pool rule;
            rule.l.when = always ? Z::AskAlways : Z::ByForecast;
            double ms = 0;
            rule.before = [&](const Z::Need &n, Z::Piece*, const uint64_t k) -> uint64_t {
                ms = n.offers[k ? k-1 : 0].ms;
                if(!(n.zeroMs > 0) || ms < n.zeroMs-c.first-c.second) return k;
                rule.l.reason = Z::OthersRun;
                standinTake(idle);   // (declined: nothing is out)
                return 0;
            };
            const Step w = read(z, zero, 256, &rule.l);
            check(w.err.empty() && w.values && rule.lends == 1 && (always ? ms == 0 : ms > 0) && rule.given > 0 && (always ? rule.zeroMs == 0 && rule.l.state == Z::Used : rule.zeroMs > 0 && rule.l.state == Z::Nothing && rule.l.reason == Z::OthersRun),
                  std::string(always ? "asked for always" : "by the forecast")+(c.first > 0 ? ", an offer slower than the rest of its own way: " : ", other threads that need the time: ")+w.err+"; told "+
                  std::to_string(ms)+" ms, its own way "+std::to_string(rule.zeroMs)+"; "+say(rule));
        }
        // (with room, and nothing cached: the device is asked for its free memory as often as where something may be)
        long looks[2] = {0, 0};
        for(const int k : {0, 1}){
            fresh(2000);
            Pool q;
            q.room = 0;
            q.l.when = Z::AskAlways;
            Z with;
            with.nothingCached = k;
            const Step s = read(z, zero, 256, &q.l, &with);
            check(s.err.empty() && s.values && !q.lends, "always, with room: "+s.err+" "+say(q));
            looks[k] = s.s.counts[3];
        }
        check(looks[0] > 0 && looks[1] == looks[0], "always, with room: "+std::to_string(looks[1])+" looks at the free memory where nothing is cached, else "+std::to_string(looks[0]));
        // (asked in vain, and the program gave the device memory back meanwhile: the read goes by what is free then)
        fresh(2000);
        const Step roomy = read(z, zero, 256, nullptr);
        fresh(few);
        const Step tight = read(z, zero, 256, nullptr);
        fresh(few);
        Pool freed;
        freed.room = 0;
        freed.before = [&](const Z::Need&, Z::Piece*, uint64_t) -> uint64_t { room(2000*MiB); return 0; };
        const Step then = read(z, zero, 256, &freed.l);
        check(then.err.empty() && then.values && freed.lends == 1 && roomy.s.counts[4] != tight.s.counts[4] && then.s.counts[4] == roomy.s.counts[4],
              "memory given back as it was asked: "+std::to_string(then.s.counts[4])+" calls of nvCOMP, "+std::to_string(roomy.s.counts[4])+" with room, "+std::to_string(tight.s.counts[4])+" without; "+say(freed));
        // (nobody lends, and no room for a chunk: the error, with what it wanted; called again with no scratch it is right)
        fresh(4);
        Pool nobody;
        nobody.room = 0;
        nobody.l.when = Z::AskAlways;
        Z wanted;
        const Step refused = read(z, zero, 256, &nobody.l, &wanted);
        fresh(4);
        const Step again = read(z, zero, 256, nullptr);
        check(refused.err.find("Not enough GPU memory") != std::string::npos && nobody.l.state == Z::Nothing && wanted.needed > 4*MiB, "always, nobody lends: "+refused.err+", needed "+std::to_string(wanted.needed)+"; "+say(nobody));
        check(again.err.empty() && again.values, "always, nobody lends, called again with no scratch: "+again.err);
        // (only where the read would fail else: never where it has another way)
        fresh(few);
        Pool e;
        e.l.when = Z::ElseFails;
        const Step t = read(z, zero, 256, &e.l);
        check(t.err.empty() && t.values && !e.lends && e.l.state == Z::NotAsked, "only where it would fail, and it does not: "+say(e));
        setenv("CPPZARR_GPU_LIMIT", "0", 1);
        fresh(4);
        const Step u = read(z, zero, 256, nullptr);
        fresh(4);
        const Step v = read(z, zero, 256, &e.l);
        check(!u.err.empty() && v.err.empty() && v.values && e.lends == 1 && e.zeroMs == 0 && e.l.state == Z::Used, "only where it would fail, and it does: "+u.err+" / "+v.err+"; "+say(e));
        unsetenv("CPPZARR_GPU_LIMIT");
        ask("never");
        fresh(few);
        Pool o;
        const Step w = read(z, zero, 256, &o.l);
        check(w.err.empty() && w.values && !o.lends && o.l.state == Z::NotAsked && o.l.reason == Z::Off, "switched off: "+say(o));
        bad("whom the lender wants asked");
    }

    // The switch not set: as with "forecast" for a caller that can lend, and it does lend; one that cannot is not told a word, nor is anything looked at for it
    if(!several){
        std::string said[2];
        int lent[2] = {0, 0};
        for(const int k : {0, 1}){
            ask(k ? nullptr : "forecast");
            // (what was told of reads in memory lent always does not count)
            // (the last read has no way without lent memory, so that it asks whatever the forecast tells)
            for(const size_t mib : {size_t(60), size_t(14), size_t(4)}){
                if(mib == 4) setenv("CPPZARR_GPU_LIMIT", "0", 1);
                fresh(mib);
                Pool p;
                const Step s = read(z, zero, 256, &p.l);
                check(s.err.empty() && s.values, "the switch not set: "+s.err);
                lent[k] += p.l.state == Z::Used;
                said[k] += std::to_string(p.lends)+" "+std::to_string(p.l.state)+", ";
            }
            unsetenv("CPPZARR_GPU_LIMIT");
        }
        check(said[0] == said[1] && lent[1] > 0, "the switch not set: asked and state "+said[1]+"with \"forecast\" "+said[0]+"lent "+std::to_string(lent[1]));
        fresh(30);
        const std::string line = profiled(pre+"line.txt", [&]{ read(z, zero, 256, nullptr); });
        check(line.find("| would ask") == std::string::npos && line.find("| asks nobody") == std::string::npos && line.find("| told") == std::string::npos && line.find("cppzarr GPU read") != std::string::npos, "nobody to ask, the switch not set: "+line);
        bad("the switch not set");
    }

    // Chunks of sizes that the forecast was not fitted to: never asked, whatever was spent before.
    // (Two guards say so: gpuaskwhen fails without mayAsk's, the rows of chunks that have no room, below, without decide's)
    ask("forecast");
    for(const Array* a : {&large, &z32}){
        fresh(60);
        Pool p;
        for(int i = 0; i < 12; i++){ const Step s = read(*a, zero, 256, &p.l); check(s.err.empty() && s.values, "no forecast: "+s.err); }
        check(!p.lends && p.l.state == Z::NotAsked, a->path.substr(pre.size())+", for which there is no forecast: "+say(p));
    }
    // (but where the GPU has no room for a chunk of theirs: then before the read goes to the CPU, as it is asked where that is switched off. l64: one
    // chunk, whose large buffers have room and whose small ones may have none)
    if(!several) for(const auto &c : std::vector<std::pair<uint64_t, size_t>>{{64, 1}, {130, 2}, {256, 2}, {0, 2}}){
        const Array &a = c.first ? z32 : all[3];
        const uint64_t n = c.first ? c.first : 64;
        const std::string name = "no room for a chunk, "+a.path.substr(pre.size())+", "+std::to_string(n)+"^3, "+std::to_string(c.second)+" MiB: ";
        int asked[2] = {0, 0};
        for(const bool limited : {false, true}){
            if(!limited) setenv("CPPZARR_GPU_LIMIT", "0", 1);
            fresh(c.second);
            Pool p;
            const Step s = read(a, zero, n, &p.l);
            unsetenv("CPPZARR_GPU_LIMIT");
            asked[limited] = p.lends;
            check(s.err.empty() && s.values, name+s.err+"; "+say(p));
        }
        check(asked[0] == 1 && asked[1] == 1, name+"asked "+std::to_string(asked[1])+" times, "+std::to_string(asked[0])+" without the way to the CPU");
    }
    bad("no room for a chunk");

    // Memory freed just before, with work of the program's that still uses it: where the read has more to do than its own work, that waits
    if(several){
        ask("always");
        for(int i = 0; i < 3; i++){
            fresh(few);
            Pool p;
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ standinBusy(30); cuMemsetD8Async(idle, 0x33, p.given, nullptr); return k; };
            const Step s = read(z, zero, 256, &p.l);
            check(s.err.empty() && s.values && p.l.state == Z::Used, "work of the program's still in the memory: "+s.err+"; "+say(p));
        }
        bad("work of the program's still in the memory");
    }

    // Buffers of rounds stay for one more read once a part has room whole again, but no second beside it. Nobody asked, that read is told as what it is, one in rounds, and not as
    // one whole part at a time, which is what it was looked at for. (Counted time: every way takes as long, so that nobody is asked)
    if(several){
        standinClock(10000);
        standinSteps(2.5, 0.04);
        int inRounds = 0;
        for(size_t mib = 54; mib <= 64; mib += 2){
            ask("never");
            fresh(20);
            read(z, zero, 256, nullptr);
            ask(nullptr);
            room(mib*MiB);
            Pool p;
            Step s;
            const std::string l = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
            const std::string name = "room for one part again, "+std::to_string(mib)+" MiB: ";
            check(s.err.empty() && s.values, name+s.err);
            if(p.lends || l.find(" rounds (") == std::string::npos) continue;
            inRounds++;
            check(p.l.ownBatches > 1 && l.find("without lent memory in rounds") != std::string::npos, name+"told as "+std::to_string(p.l.ownBatches)+" batches: "+l);
        }
        standinSteps(0, 0);
        standinClock(1);
        std::printf("room for one part again: %d of 6 reads in rounds, nobody asked\n", inRounds);
        check(inRounds > 0, "room for one part again: no read in rounds with nobody asked");
        bad("room for one part again");
    }

    // Reads of several parts whose first part is refused whole before the caller is asked, and what came after them in the row below: from the same start,
    // nothing held or the buffers of the read before, each leaves the same memory with and without lent memory. Refused though the driver said there was
    // room for it, in the last ones: it has fewer MiB than it says
    if(several){
        struct Case { const Array* a; uint64_t n; Vec at; size_t mib, fewer; bool lends; };
        const Array &sh = all[1], &l = all[3];
        const std::vector<Case> row{{&large, 131, {40, 31, 15}, 37, 0, false}, {&sh, 198, {42, 58, 16}, 37, 0, false}, {&l, 209, {34, 32, 24}, 37, 0, false},
                                    {&sh, 246, {3, 4, 7}, 37, 0, false}, {&large, 181, {1, 71, 32}, 37, 0, false}, {&sh, 223, {7, 24, 14}, 37, 0, false},
                                    {&z, 113, {96, 98, 53}, 28, 0, false}, {&l, 246, {5, 9, 1}, 28, 0, false}, {&sh, 198, {42, 58, 16}, 36, 0, true},
                                    {&sh, 223, {7, 24, 14}, 36, 0, true}, {&sh, 107, {7, 7, 27}, 32, 6, true}, {&sh, 144, {7, 7, 27}, 34, 8, true},
                                    {&sh, 198, {7, 7, 27}, 30, 10, true}};
        for(size_t i = 0; i < row.size(); i++) for(const bool after : {false, true}){
            if(after && !i) continue;
            const Case &c = row[i];
            Step r[2];
            Pool p;
            long refused = 0;
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ StandinState t; standinState(&t, 0); refused = t.counts[1]; return k; };
            for(const bool lend : {false, true}){
                ask("never");
                gpuReleaseBuffers();
                if(after){ room(row[i-1].mib*MiB); read(*row[i-1].a, row[i-1].at, row[i-1].n, nullptr); }
                ask(lend ? "always" : "never");
                room(c.mib*MiB);
                standinLie(c.fewer*MiB);
                r[lend] = read(*c.a, c.at, c.n, lend ? &p.l : nullptr);
                standinLie(0);
            }
            const std::string name = c.a->path.substr(pre.size())+", "+std::to_string(c.n)+", "+std::to_string(c.mib)+" MiB"+(c.fewer ? ", "+std::to_string(c.fewer)+" fewer than said" : "")+(after ? ", after another read" : "")+": ";
            check(r[0].err.empty() && r[1].err.empty() && r[0].values && r[1].values, name+r[0].err+" / "+r[1].err);
            check(alike(r[1], r[0]), name+"left "+memory(r[1])+", else "+memory(r[0])+"; "+say(p));
            if(c.lends) check(p.l.state == Z::Used, name+"not lent: "+say(p));
            // (from nothing held: asked once the part was refused)
            if(c.fewer && !after) check(refused > 0, name+"nothing refused before the caller was asked");
        }
        // and where a read whose first part was refused before the question then fails in what it was lent, and is made once more without it: no kernel
        // that places decoded bytes can be launched until the pieces are back, or nvCOMP reports an error. It leaves what it leaves lent nothing, or,
        // where nvCOMP failed, after the same error
        // (the free memory at which that is so, and how much more the driver says: looked for, as it moves with what a part needs)
        for(const auto &c : std::vector<std::pair<uint64_t, uint64_t>>{{246, 2}, {210, 2}, {223, 0}, {250, 1}}){
            const uint64_t n = c.first, far = 256-n;
            const Vec at = c.second == 0 ? Vec{0, 0, 0} : c.second == 1 ? Vec{far/2, far/3, far/4} : Vec{far, far, far};
            size_t mib = 0, fewer = 0;
            for(const size_t less : {4, 8, 12, 2, 6, 0}) for(size_t m = 28; !mib && m <= 56; m += 2){
                long refused = 0;
                Pool p;
                p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ StandinState q; standinState(&q, 0); refused = q.counts[1]; return k; };
                ask("always");
                fresh(m);
                standinLie(less*MiB);
                read(sh, at, n, &p.l);
                standinLie(0);
                if(p.lends == 1 && p.l.state == Z::Used && refused > 0){ mib = m; fewer = less; }
            }
            check(mib, "a refusal before the question, "+std::to_string(n)+": at no size");
            if(mib) for(const bool nvcomp : {false, true}){
                Step r[2];
                Pool p;
                long before = -1;
                p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){
                    StandinState q;
                    standinState(&q, 0);
                    before = q.counts[1];
                    if(nvcomp) standinError(-1);
                    else standinFail(1, 0);
                    return k;
                };
                p.inBack = []{ standinFail(0, 0); };
                for(const bool lend : {false, true}){
                    ask(lend ? "always" : "never");
                    fresh(mib);
                    if(nvcomp && !lend) standinError(-1);
                    standinLie(fewer*MiB);
                    r[lend] = read(sh, at, n, lend ? &p.l : nullptr);
                    standinLie(0);
                    standinFail(0, 0);
                    standinError(0);
                }
                const std::string name = std::string(nvcomp ? "nvCOMP's error" : "a launch that fails")+" in lent memory after a refusal, "+std::to_string(n)+" in "+std::to_string(mib)+" MiB: ";
                check(r[0].err.empty() && r[1].err.empty() && r[0].values && r[1].values, name+r[0].err+" / "+r[1].err);
                check(p.l.state == Z::Again && p.lends == 1 && p.backs == 1 && before > 0, name+say(p)+", refused before "+std::to_string(before));
                check(alike(r[1], r[0]), name+"left "+memory(r[1])+", else "+memory(r[0]));
            }
        }
        bad("several parts from the same start");
    }

    // (the block in which z's parts run one at a time)
    uint64_t oneAtATime = 0;
    // Room for two parts, or not: a read whose parts have it asks nobody, and one whose second part has none beside its first asks for room for two at
    // once, and for nothing else. One of a single part, with room, asks nobody
    if(several){
        ask("always");
        const size_t most = isLong ? 200 : 136;
        int single = 0, roomy = 0, wrong = 0, edges = 0;
        size_t lastTwo = 0;
        std::string first;
        for(const Array* const a : std::vector<const Array*>{&z, &all[1]}) for(size_t mib = most; mib >= 24; mib -= isLong ? 4 : a == &z ? 24 : 32){
            if(mib == most) lastTwo = 0;
            const std::string name = a->path.substr(pre.size())+", "+std::to_string(mib)+" MiB: ";
            ask("never");
            fresh(mib);
            const long was = standinAtOnce();
            const Step as = read(*a, zero, 256, nullptr);
            const bool two = standinAtOnce() > was;
            ask("always");
            fresh(mib);
            Pool p;
            p.room = 0;
            const Step in_vain = read(*a, zero, 256, &p.l);
            check(as.err.empty() && in_vain.err.empty() && in_vain.values && alike(in_vain, as), name+"asked in vain: "+in_vain.err+"; left "+memory(in_vain)+", else "+memory(as));
            // (the second part, taken to be like the first, may need a little less)
            if(p.lends > 0 && two && (lastTwo = mib)) edges++;
            else if((p.lends > 0) == two && !wrong++) first = name+"asked "+std::to_string(p.lends)+" times, two at once with nobody to ask: "+std::to_string(two);
            check(!two || !lastTwo || lastTwo == mib, name+"two at once with nobody to ask, and not with "+std::to_string(lastTwo)+" MiB");
            roomy += two;
            if(p.count != 1) continue;
            single++;
            fresh(mib);
            Pool q;
            const long beside_ = standinBeside();
            Step s;
            const std::string line = profiled(pre+"line.txt", [&]{ s = read(*a, zero, 256, &q.l); });
            check(s.err.empty() && s.values && q.lends == 1 && q.count == 1 && q.l.state == Z::Used && !q.usedInBack, name+s.err+"; "+say(q));
            check(line.find(" | two parts at once, 0 waited") != std::string::npos && standinBeside() > beside_, name+line);
            // (with nobody to ask the second part is read once more where it finds no room)
            check(alike(s, as) && s.bytes <= as.bytes, name+"left "+memory(s)+", else "+memory(as)+"; read "+std::to_string(s.bytes)+" of "+std::to_string(as.bytes));
            check(line.find("; without lent memory one whole part at a time, "+std::to_string(q.rest+1)+" batches") != std::string::npos, name+line);
            // (its first part alone has room there)
            fresh(mib);
            Pool o;
            const Step alone = read(*a, zero, 64, &o.l);
            check(alone.err.empty() && alone.values && !o.lends, name+"one part, with room: "+say(o));
            bad(name);
        }
        // (the driver says that more is free than it gives: the first part has no room after all, and the read goes on as with nobody to ask)
        int rounds = 0, inVain = 0, untold = 0;
        for(size_t mib = 76; mib >= 8; mib -= isLong ? 4 : 24) for(const size_t more : {4, 12, 24}){
            if(!isLong && more == 12) continue;
            const std::string name = std::to_string(mib)+" MiB, "+std::to_string(more)+" more said than given, asked in vain: ";
            Step got[3];
            Pool p, f;
            p.room = f.room = 0;
            for(int asks = 0; asks < 3; asks++){
                ask(asks == 2 ? "forecast" : asks ? "always" : "never");
                fresh(mib);
                standinLie(more*MiB);
                got[asks] = read(z, zero, 256, asks == 2 ? &f.l : asks ? &p.l : nullptr);
                standinLie(0);
            }
            // (nobody asked by the forecast, of a read that would have been asked for: as with nobody to ask, too)
            if(p.lends && !f.lends){
                untold++;
                check(got[0].err == got[2].err && got[2].values == got[0].values && alike(got[2], got[0]) && got[2].s.counts[4] == got[0].s.counts[4], name+"by the forecast not at all: "+got[2].err+"; left "+memory(got[2])+", "+
                      std::to_string(got[2].s.counts[4])+" decompressions, else "+memory(got[0])+", "+std::to_string(got[0].s.counts[4]));
            }
            check(got[0].err == got[1].err && got[1].values == got[0].values && alike(got[1], got[0]) && got[1].s.counts[4] == got[0].s.counts[4], name+say(p)+"; "+got[1].err+"; left "+memory(got[1])+", "+std::to_string(got[1].s.counts[4])+
                  " decompressions, else "+memory(got[0])+", "+std::to_string(got[0].s.counts[4]));
            inVain += p.lends;
            rounds += got[0].s.counts[4] > 5;
        }
        std::printf("more said than given: %d asked in vain, %d in rounds or smaller parts, %d not by the forecast\n", inVain, rounds, untold);
        check(inVain && rounds, "more said than given: "+std::to_string(inVain)+" asked, "+std::to_string(rounds)+" in rounds or smaller parts");
        std::printf("room for one part at a time: %d of the sizes, for two: %d, %d of them asked\n", single, roomy, edges);
        check(!wrong && edges <= 2 && single > 1 && roomy > 1, std::to_string(single)+" with room for one, "+std::to_string(roomy)+" for two, "+std::to_string(wrong)+" asked wrongly; "+first);
    }

    // Two parts at once, one from the block's start and one from its end: the same values, files read once, nothing more held or pinned than with nobody
    // to ask, and the profile says it. With a smaller block, one after the other
    if(several){
        ask("always");
        // (the later parts of this one, whose first chunks are noise but for one, need more of nvCOMP's memory than its first part tells)
        Array late{pre+"late.zarr", "zstd", 64, 0, 256, {}};
        write(late, Few);
        std::vector<const Array*> ones{&z, &all[1], &late};
        const auto in = [](const std::string &line, const char* const w){ const size_t at = line.find(w); return at == std::string::npos ? -1 : std::atoi(line.c_str()+at+std::strlen(w)); };
        int waited = 0;
        for(const Array* const a : ones){
            const std::string name = a->path.substr(pre.size())+", two parts at once: ";
            const size_t few = asksAt(*a);
            check(few > 0, name+"never asks");
            fresh(few);
            const Step as = read(*a, zero, 256, nullptr);
            std::vector<uint64_t> offers;
            int needed[2] = {0, 0};
            Step with[2];
            for(const char* const how : {"the block", "a page less", "again"}){
                fresh(few);
                Pool p;
                if(!std::strcmp(how, "a page less") && !offers.empty()) p.room = offers[0]-1;
                p.before = [&](const Z::Need &n, Z::Piece*, uint64_t k){ offers.clear(); for(uint64_t i = 0; i < n.count; i++) offers.push_back(n.offers[i].bytes); return k; };
                Step s;
                const long was = standinBeside();
                const std::string line = profiled(pre+"line.txt", [&]{ s = read(*a, zero, 256, &p.l); });
                const int waits = in(line, " | two parts at once, ");
                if(waits < 0 && a == &z) oneAtATime = p.given;
                needed[waits < 0] = in(line, ", needed ");
                with[waits < 0] = s;
                std::printf("%s%s: %zu offers, the first two %llu and %llu MiB, %d waited of %llu parts\n", name.c_str(), how, offers.size(), (unsigned long long)(offers.empty() ? 0 : offers[0]/MiB),
                            (unsigned long long)(offers.size() < 2 ? 0 : offers[1]/MiB), waits, (unsigned long long)(p.rest+1));
                check(s.err.empty() && s.values && p.l.state == Z::Used && p.backs == 1 && !p.usedInBack, name+how+": "+s.err+"; "+say(p));
                check(s.bytes == as.bytes && alike(s, as), name+how+": left "+memory(s)+", else "+memory(as)+"; read "+std::to_string(s.bytes)+" of "+std::to_string(as.bytes));
                check((waits >= 0) == (p.room == idleBytes), name+how+": "+line);
                check(waits < 0 || waits == (int)p.rest || standinBeside() > was, name+how+": no two parts beside each other");
                check(waits < 0 || in(line, " waited, ") == 0, name+how+": "+line);
                if(a != &late) check(waits <= 0, name+how+": "+std::to_string(waits)+" parts waited");
                else if(waits > 0) waited += waits;
                bad(name+how);
            }
            check(with[0].s.libPinned == with[1].s.libPinned && with[0].s.counts[5] == with[1].s.counts[5], name+std::to_string(with[0].s.libPinned)+" bytes pinned in "+std::to_string(with[0].s.counts[5])+
                  " buffers, one at a time "+std::to_string(with[1].s.libPinned)+" in "+std::to_string(with[1].s.counts[5]));
            // (the stored bytes go to the GPU once: also those that are sent before their part is laid out)
            std::printf("%ssent %lld bytes, one at a time %lld\n", name.c_str(), with[0].sent, with[1].sent);
            check(a == &late || with[0].sent == with[1].sent, name+"sent "+std::to_string(with[0].sent)+" bytes, one at a time "+std::to_string(with[1].sent));
            check(needed[0] > 0 && needed[0] == needed[1], name+"needed "+std::to_string(needed[0])+" MiB, one at a time "+std::to_string(needed[1]));
        }
        // (2 parts and more, small last ones among them)
        {
            std::string seen;
            const size_t wasFew = few;
            for(const char* const mb : {"2", "3", "4", "6"}) for(uint64_t n = 128; n <= 256; n += 32) for(const uint64_t at : {uint64_t(0), 256-n}){
                if(!isLong && (at || !((n == 256 && (*mb == '2' || *mb == '6')) || (n == 192 && *mb == '6')))) continue;
                setenv("CPPZARR_GPU_PART_MB", mb, 1);
                setenv("CPPZARR_GPU_PART_MAX_MB", mb, 1);
                const size_t few = std::atoi(mb) <= 4 ? wasFew*(size_t)std::atoi(mb)/4 : wasFew;
                fresh(few);
                const Step as = read(z, {at, at, at}, n, nullptr);
                fresh(few);
                Pool p;
                Step s;
                const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, {at, at, at}, n, &p.l); });
                const std::string name = std::to_string(n)+"^3 in parts of "+mb+" MB, two at once: ";
                const int waits = in(line, " | two parts at once, ");
                check(s.err.empty() && s.values && alike(s, as) && s.bytes == as.bytes, name+s.err+"; "+say(p)+"; left "+memory(s)+", else "+memory(as));
                if(waits < 0) continue;
                check(in(line, " waited, ") == 0, name+line);
                seen += " "+std::to_string(p.rest+1);
                check(!waits, name+line);
                bad(name);
            }
            std::printf("two parts at once, reads of%s parts\n", seen.c_str());
            setenv("CPPZARR_GPU_PART_MB", "4", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
            check(seen.find(" 2") != std::string::npos && seen.find(" 3") != std::string::npos && seen.find(" 8") != std::string::npos, "two parts at once, reads of"+seen+" parts");
        }
        // (later parts of other arrays: with chunks that the host decodes, streams that are moved to where nvCOMP takes them, checksums)
        {
            Array host{pre+"blosclz.zarr", "blosclz", 64, 0, 256, {}}, moved{pre+"zlib2.zarr", "zlib", 64, 0, 256, {}};
            write(host);
            write(moved);
            Array thin{pre+"thin.zarr", "zstd", 64, 0, 256, {}};
            write(thin, Thin);
            fresh(2000);
            const Step start = read(moved, zero, 128, nullptr);
            check(start.err.empty() && start.values && start.s.counts[4] > 0, "a decompressor's start: "+start.err);
            // (rows 3 and 4: nvCOMP needs far more memory for a stream of zstd than for one of lz4, by which the later parts are told. In row 4 the last part
            // has no room whole even alone, and is done in rounds)
            int inRounds = 0, larger = 0;
            const std::vector<std::vector<const Array*>> orders{{&z, &host, &moved, &all[1]}, {&z, &moved, &z, &host, &z}, {&z, &all[1], &all[3], &z}, {&all[3], &z, &z}, {&all[3], &thin, &thin, &thin, &thin, &thin, &thin}};
            for(size_t i = 0; i < orders.size(); i++){
                int beside = 0;
                for(const uint64_t n : {128, 144}) for(size_t mib = 64; mib >= 16; mib -= 8){
                    if(!isLong && (n == 128 || mib != 16)) continue;
                    const std::string name = "arrays of several kinds, row "+std::to_string(i)+", "+std::to_string(n)+"^3 each, "+std::to_string(mib)+" MiB: ";
                    fresh(mib);
                    const Step as = readAll(orders[i], n, nullptr);
                    fresh(mib);
                    Pool p;
                    Step s;
                    const std::string line = profiled(pre+"line.txt", [&]{ s = readAll(orders[i], n, &p.l); });
                    const int waits = in(line, " | two parts at once, ");
                    if(waits >= 0) std::printf("%s%d waited, %d with larger tables, of %llu; %s\n", name.c_str(), waits, in(line, " waited, "), (unsigned long long)(p.rest+1), (say(p)+", "+std::to_string(p.l.batches)+" rounds").c_str());
                    check(as.err.empty() && as.values && s.err.empty() && s.values && alike(s, as) && s.bytes <= as.bytes, name+as.err+s.err+"; "+say(p)+"; left "+memory(s)+", else "+memory(as)+"; read "+std::to_string(s.bytes)+" of "+
                          std::to_string(as.bytes)+", values "+std::to_string(s.values)+std::to_string(as.values));
                    beside += waits >= 0;
                    waited += waits > 0;
                    larger += in(line, " waited, ") > 0;
                    if(waits >= 0) inRounds += p.l.batches > p.rest+1;
                    bad(name);
                }
                check(beside > 0, "arrays of several kinds, row "+std::to_string(i)+": never two at once");
            }
            // (a first part with next to nothing for nvCOMP, by which the ones after it are told: of the last two of these the second has no room whole, even alone, and goes in rounds.
            // And with a GPU that does its work as late as it can, so that bytes written over before they are sent are seen)
            Array raw{pre+"raw.zarr", "none", 64, 0, 128, {}};
            write(raw);
            Array flat{pre+"flat.zarr", "zstd", 64, 0, 256, {}}, pieces{pre+"pieces.zarr", "zstd", 64, 0, 256, {}};
            write(flat, Thin);
            write(pieces, Short);
            // (then: two reads of 128^3 more, so that parts follow the one in rounds)
            struct Unlike { const Array *first, *last; int times; uint64_t n; size_t mib; const Array* then; };
            for(const Unlike &u : {Unlike{&flat, &pieces, 1, 192, 8, nullptr}, Unlike{&flat, &z, 1, 256, 16, nullptr}, Unlike{&all[3], &flat, 2, 192, 16, nullptr}, Unlike{&all[3], &pieces, 2, 128, 16, nullptr}, Unlike{&all[3], &flat, 2, 256, 16, nullptr},
                                    Unlike{&flat, &flat, 2, 192, 8, &pieces}}) for(const int slow : {0, 1}){
                if(!isLong && !slow) continue;
                std::vector<const Array*> of{u.first, &raw};
                std::vector<uint64_t> sides{64, 128};
                for(int i = 0; i < u.times; i++){ of.push_back(u.last); sides.push_back(u.n); }
                for(int i = 0; i < 2 && u.then; i++){ of.push_back(u.then); sides.push_back(128); }
                const size_t mib = u.mib;
                const std::string name = "a first part unlike the rest, "+u.last->path.substr(pre.size())+" "+std::to_string(u.n)+"^3, "+std::to_string(mib)+" MiB"+(u.then ? " and others" : "")+(slow ? ", late: " : ": ");
                fresh(mib);
                const Step as = readAll(of, sides, nullptr);
                fresh(mib);
                Pool p;
                standinLag(slow);
                standinLazy(slow);
                Step s;
                const std::string line = profiled(pre+"line.txt", [&]{ s = readAll(of, sides, &p.l); });
                standinLag(0);
                standinLazy(0);
                const int waits = in(line, " | two parts at once, ");
                std::printf("%s%d waited of %d; %s, %d rounds\n", name.c_str(), waits, (int)p.rest+1, say(p).c_str(), (int)p.l.batches);
                check(as.err.empty() && as.values && s.err.empty() && s.values && alike(s, as), name+as.err+s.err+"; "+say(p)+"; left "+memory(s)+", else "+memory(as));
                inRounds += waits >= 0 && p.l.batches > p.rest+1;
                bad(name);
            }
            check(inRounds > 0, "two parts at once: no later part in rounds");
            check(waited > 0 && larger > 0, "two parts at once: no later part was larger than told");
        }
        // A read of several parts with room, whose buffers are kept: the driver's calls are those with nobody to ask. Short of memory, one more look at the most
        for(const char* const how : {"always", "forecast"}) for(const size_t mib : {2000, 100, 60, 44, 36}){
            if(!isLong && (how[0] == 'f' || (mib != 44 && mib != 2000))) continue;
            const std::string name = std::string("the driver's calls, ")+how+", "+std::to_string(mib)+" MiB: ";
            std::vector<long> looks[2], all_[2];
            int asked = 0;
            for(int asks = 0; asks < 2; asks++){
                ask(asks ? how : "never");
                fresh(mib);
                for(int i = 0; i < 4; i++){
                    Pool p;
                    p.room = 0;
                    const Step s = read(z, zero, 256, asks ? &p.l : nullptr);
                    check(s.err.empty() && s.values, name+s.err);
                    asked += p.lends;
                    looks[asks].push_back(s.s.counts[3]);
                    long n = 0;
                    for(const long c : s.s.counts) n += c;
                    all_[asks].push_back(n);
                }
            }
            std::string words;
            for(size_t i = 0; i < 4; i++) words += " "+std::to_string(looks[0][i])+"/"+std::to_string(looks[1][i])+" of "+std::to_string(all_[0][i])+"/"+std::to_string(all_[1][i]);
            std::printf("%s%d asked, looks%s\n", name.c_str(), asked, words.c_str());
            check(mib >= 100 || how[0] != 'a' || asked == 4, name+std::to_string(asked)+" of 4 reads asked");
            for(size_t i = 0; i < 4; i++) check(mib >= 100 ? !asked && looks[0][i] == looks[1][i] && all_[0][i] == all_[1][i] : looks[1][i] <= looks[0][i]+1 && all_[1][i] <= all_[0][i]+1, name+words);
        }
        // (a read that goes one whole part at a time, with nobody asked by the forecast, is told as that with fresh buffers as with kept ones, and not as one with room)
        {
            int looked = 0;
            for(const size_t mib : {44, 60, 52, 36, 30}){
                if(!isLong && mib != 44) continue;
                const std::string name = "nobody asked by the forecast, "+std::to_string(mib)+" MiB: ";
                ask("always");
                fresh(mib);
                Pool p;
                p.room = 0;
                read(z, zero, 256, &p.l);
                const bool isShort = p.lends > 0;
                ask("forecast");
                for(int i = 0; i < 3 && isShort; i++){
                    fresh(mib);
                    Pool q;
                    q.room = 0;
                    Step s;
                    const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &q.l); });
                    check(s.err.empty() && s.values && line.find("it has room") == std::string::npos, name+s.err+line);
                    looked++;
                }
            }
            std::printf("nobody asked by the forecast: %d reads short of room for two parts\n", looked);
            check(looked > 0, "nobody asked by the forecast: at no size");
        }
        ask("always");
        // (a damaged chunk in the first part, the second or a later one: the same error, word for word, as with nobody to ask)
        int again = 0;
        for(const char* const at : {"0/0/0", "3/3/0", "1/2/1", "0/0/2", "2/1/3", "3/3/3"}) for(const bool strict : {false, true}){
            // (the short form: the first part, the second and the last)
            if(!isLong && std::strcmp(at, "0/0/0") && std::strcmp(at, "1/2/1") && std::strcmp(at, "3/3/3")) continue;
            Array hurt = z;
            hurt.path = pre+"hurt"+at[0]+at[2]+at[4]+".zarr";
            if(!strict){
                write(hurt);
                std::fstream f(hurt.path+"/"+at, std::ios::in | std::ios::out | std::ios::binary);
                f.seekg(0, std::ios::end);
                const std::streamoff n = f.tellg();
                f.seekp(n/2);
                f << std::string((size_t)(n-n/2), '\xFF');
                check(f.good() && n > 1000, std::string("a chunk to damage: ")+at);
            }
            if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
            fresh(few);
            const Step as = read(hurt, zero, 256, nullptr);
            fresh(few);
            Pool p;
            const Step s = read(hurt, zero, 256, &p.l);
            unsetenv("CPPZARR_GPU_STRICT");
            const std::string name = std::string("chunk ")+at+" damaged"+(strict ? ", CPPZARR_GPU_STRICT=1: " : ": ");
            if(!strict) std::printf("%s%s\n", name.c_str(), s.err.c_str());
            check(!as.err.empty() && s.err == as.err && as.err.find(at) != std::string::npos, name+s.err+" / "+as.err);
            // (found in the first part before the question: nobody is asked)
            check((p.lends ? p.lends == 1 && p.backs == 1 && p.l.state == Z::Again : p.l.state == Z::NotAsked) && !p.usedInBack && alike(s, as), name+say(p)+"; left "+memory(s)+", else "+memory(as));
            again += p.lends > 0;
            bad(name);
        }
        check(again >= (isLong ? 8 : 4), "damaged chunks: "+std::to_string(again)+" reads made once more");
        // (and with a few bytes changed anywhere, at places drawn from a fixed seed: the same error, word for word, the block given back, no less free and no more held)
        int lent = 0;
        for(const char* const at : {"0/0/0", "3/3/3"}){
            Array hurt = z;
            hurt.path = pre+"hurt"+at[0]+".zarr";
            write(hurt, Short);
            const std::string chunk = hurt.path+"/"+at;
            std::ifstream in_(chunk, std::ios::binary);
            const std::string sound((std::istreambuf_iterator<char>(in_)), std::istreambuf_iterator<char>());
            in_.close();
            const size_t few = asksAt(hurt);
            check(few > 0 && sound.size() > 1000, std::string("a chunk to damage: ")+at);
            std::mt19937 draw(5);
            int errors = 0;
            bool last = false;
            for(int j = 0; j < 40 && errors < 6 && !last && sound.size() > 1000; j++){
                std::string b = sound;
                const size_t from = draw()%(b.size()-8);
                for(size_t k = 0; k < 8; k++) b[from+k] = (char)(b[from+k]^(draw()%255+1));
                std::ofstream(chunk, std::ios::binary | std::ios::trunc).write(b.data(), (std::streamsize)b.size());
                for(const bool strict : {false, true}){
                    if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
                    fresh(few);
                    const Step w = read(hurt, zero, 256, nullptr);
                    // (a chunk that decodes all the same: the next draw)
                    if(w.err.empty()){ unsetenv("CPPZARR_GPU_STRICT"); break; }
                    // (the errors have two endings; one draw with this one is enough)
                    last = last || w.err.find("start a new process") != std::string::npos;
                    fresh(few);
                    Pool p;
                    const Step s = read(hurt, zero, 256, &p.l);
                    unsetenv("CPPZARR_GPU_STRICT");
                    const std::string name = std::string("a damaged chunk, ")+at+", draw "+std::to_string(j)+(strict ? ", CPPZARR_GPU_STRICT=1: " : ": ");
                    std::printf("%s%s; %s; left %s, else %s\n", name.c_str(), s.err.c_str(), say(p).c_str(), memory(s).c_str(), memory(w).c_str());
                    check(w.err.find(at) != std::string::npos && s.err == w.err, name+s.err+" / "+w.err);
                    check(p.lends <= 1 && p.backs == p.lends && !p.usedInBack && (!p.lends || p.l.state == Z::Again), name+say(p));
                    check(s.s.free >= w.s.free && s.s.libBytes <= w.s.libBytes && s.s.libPinned <= w.s.libPinned, name+"left "+memory(s)+", else "+memory(w));
                    // (one part at a time: the same error, or, where that one has the longer ending, one that names the chunk as well)
                    if(!strict){
                        fresh(few);
                        Pool q;
                        q.l.when = Z::AskAlways;
                        const Step one = read(hurt, zero, 256, &q.l);
                        const bool longer = w.err.find("start a new process") != std::string::npos;
                        check((longer ? one.err.find(at) != std::string::npos : one.err == w.err) && q.backs == q.lends && one.s.free >= w.s.free, name+"one part at a time: "+one.err+"; left "+memory(one));
                    }
                    errors += !strict;
                    lent += p.lends > 0;
                    bad(name);
                }
            }
            std::printf("damaged chunks drawn, %s: %d, %d reads lent memory so far\n", at, errors, lent);
            check(errors > 0, std::string("damaged chunks drawn, ")+at+": none was found");
        }
        check(lent > 0, "damaged chunks drawn: no read was lent memory");
        // (asked always, as a call that was lent nothing: one at a time)
        {
            fresh(few);
            Pool p;
            p.l.when = Z::AskAlways;
            Step s;
            const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
            check(s.err.empty() && s.values && p.l.state == Z::Used && p.given <= oneAtATime && in(line, " | two parts at once, ") < 0, "two parts at once, asked always: given "+std::to_string(p.given)+
                  " bytes, one at a time "+std::to_string(oneAtATime)+": "+s.err+"; "+line);
            bad("two parts at once, asked always");
        }
        // (another thread's reads, begun once the memory is lent: none gets a slot of the two before the last part has ended)
        for(int i = 0; i < (isLong ? 4 : 2); i++){
            const size_t few = asksAt(z);
            fresh(few);
            Pool p;
            std::atomic<bool> done{false};
            std::atomic<int> reads{0};
            Step o;
            std::thread other;
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){
                // (with room for them, so that they wait for no turn)
                room(400*MiB);
                other = std::thread([&]{
                    cuCtxSetCurrent(theCtx);
                    do{ o = read(z, {64, 128, 64}, 64, nullptr, nullptr, out+2*256*256*256); reads++; }while(o.err.empty() && o.values && !done);
                });
                return k;
            };
            // (work that runs late: what it takes from pinned memory lies there for longer)
            standinLag(i % 2 ? 40 : 2);
            const Step s = read(z, zero, 256, &p.l);
            const int during = reads;
            done = true;
            if(other.joinable()) other.join();
            standinLag(2);
            check(s.err.empty() && s.values && p.l.state == Z::Used, "two parts at once beside another thread's reads: "+s.err+"; "+say(p));
            check(during > 1 && o.err.empty() && o.values, "another thread's reads beside two parts at once, "+std::to_string(during)+" reads: "+o.err);
            bad("two parts at once beside another thread's reads");
        }
        // (two slots that have pinned memory of their own, with another read's bytes in it: the parts' bytes are in the first one's all the same)
        for(const Array* const x : {(const Array*)&z, (const Array*)&all[1]}){
            const std::string name = "two parts at once after a read of small parts, "+x->path.substr(pre.size())+": ";
            const size_t few = asksAt(*x);
            fresh(few);
            setenv("CPPZARR_GPU_PART_MB", "1", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "1", 1);
            const Step w = read(all[3], zero, 128, nullptr);
            setenv("CPPZARR_GPU_PART_MB", "4", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
            Pool p;
            Step s;
            const std::string line = profiled(pre+"line.txt", [&]{ s = read(*x, zero, 256, &p.l); });
            check(w.err.empty() && w.values && w.s.libPinned >= 2*64*MiB, name+w.err+"; "+std::to_string(w.s.libPinned)+" bytes pinned before it");
            check(s.err.empty() && s.values && p.l.state == Z::Used && in(line, " | two parts at once, ") >= 0, name+s.err+"; values "+std::to_string(s.values)+", "+say(p));
            bad(name);
        }
        // (nvCOMP that fails on a stream, and a check of its output that fails too: that ends the read with CPPZARR_GPU_STRICT=1, and nothing is made again)
        for(const bool strict : {false, true}){
            if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
            fresh(24);
            Pool p;
            long called = -1;
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ standinError(-1); standinSpoil(1); return k; };
            p.inBack = [&]{ StandinState q; standinState(&q, 0); called = q.counts[4]; };
            const Step s = readAll({&z, &z}, 128, &p.l);
            standinError(0);
            const bool still = standinSpoil(0);
            unsetenv("CPPZARR_GPU_STRICT");
            const std::string name = std::string("two parts at once, nvCOMP's error and a failed check")+(strict ? ", CPPZARR_GPU_STRICT=1: " : ": ");
            check(strict ? s.err.find("CPPZARR_GPU_STRICT is set, and a check of nvCOMP") != std::string::npos : s.err.empty() && s.values, name+s.err);
            check(!still && p.rest == 1, name+"no guard changed, "+say(p));
            check(p.l.state == Z::Again && !p.usedInBack && s.s.counts[4] == called, name+say(p)+", "+std::to_string(s.s.counts[4])+" calls of nvCOMP, "+std::to_string(called)+" before the pieces were back");
            bad(name);
        }
        // (a first part that was refused before the question: the block's parts go two at once all the same)
        {
            int found = 0, one = 0;
            for(const size_t less : {4, 8, 12, 2, 6}) for(size_t m = 16; m <= 56 && found < 3; m += 2){
                long refused = 0, was = 0;
                Pool p;
                p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ StandinState q; standinState(&q, 0); refused = q.counts[1]; was = standinBeside(); return k; };
                fresh(m);
                standinLie(less*MiB);
                Step s;
                const std::string line = profiled(pre+"line.txt", [&]{ s = read(z, zero, 256, &p.l); });
                standinLie(0);
                check(s.err.empty() && s.values, "after a refusal, two parts at once: "+s.err);
                if(p.l.state != Z::Used || !refused || in(line, " | two parts at once, ") < 0) continue;
                found++;
                one += standinBeside() == was;
            }
            std::printf("a refusal before two parts at once: %d reads\n", found);
            check(found > 0 && !one, "after a refusal, two parts at once: "+std::to_string(found)+" reads, "+std::to_string(one)+" of them one part at a time");
            bad("two parts at once after a refusal");
        }
        // (nvCOMP that fails in the first, second or third part: once more, without)
        for(const long call : {1, 2, 3}){
            fresh(few);
            Pool p;
            p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ standinError(call); return k; };
            const Step s = read(z, zero, 256, &p.l);
            standinError(0);
            check(s.err.empty() && s.values && p.l.state == Z::Again && !p.usedInBack, "two parts at once, nvCOMP's error in call "+std::to_string(call)+": "+s.err+"; "+say(p));
            bad("two parts at once, nvCOMP's error");
        }
        // (larger parts: no more is pinned, and none waits)
        {
            setenv("CPPZARR_GPU_PART_MB", "14", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "14", 1);
            Step s[2];
            Pool p;
            std::string line;
            const size_t few = asksAt(z);
            check(few > 0, "two larger parts at once: never asks");
            for(const int k : {0, 1}){
                fresh(few);
                line = profiled(pre+"line.txt", [&]{ s[k] = read(z, zero, 256, k ? &p.l : nullptr); });
            }
            std::printf("parts of 14 MB: %d waited; pinned %zu, else %zu\n", in(line, " | two parts at once, "), s[1].s.libPinned, s[0].s.libPinned);
            check(in(line, " | two parts at once, ") == 0, "two larger parts at once: "+line);
            check(s[1].err.empty() && s[1].values && alike(s[1], s[0]), "two larger parts at once: "+s[1].err+"; left "+memory(s[1])+", else "+memory(s[0]));
            setenv("CPPZARR_GPU_PART_MB", "4", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
            bad("two larger parts at once");
        }
        // (parts whose stored bytes are more than half the pinned memory: each has all of it in turn, and none waits)
        {
            Array wide{pre+"wide.zarr", "zstd", 64, 0, 384, {}};
            write(wide, Most);
            for(const char* const mb : {"84", "36"}){
                setenv("CPPZARR_GPU_PART_MB", mb, 1);
                setenv("CPPZARR_GPU_PART_MAX_MB", mb, 1);
                const std::string name = std::string("two parts of ")+mb+" MB at once: ";
                const uint64_t n = *mb == '8' ? 384 : 320;
                const Vec at = *mb == '8' ? zero : Vec{32, 32, 0};
                const size_t few = asksAt(wide);
                check(few > 0, name+"never asks");
                Step s[2];
                Pool p;
                std::string line;
                for(const int k : {0, 1}){
                    fresh(few);
                    line = profiled(pre+"line.txt", [&]{ s[k] = read(wide, at, n, k ? &p.l : nullptr); });
                }
                const int waits = in(line, " | two parts at once, ");
                std::printf("%s%d waited of %llu; pinned %zu, else %zu; %s", name.c_str(), waits, (unsigned long long)(p.rest+1), s[1].s.libPinned, s[0].s.libPinned, line.c_str());
                check(s[1].err.empty() && s[1].values && alike(s[1], s[0]) && !waits && p.rest, name+s[1].err+"; "+std::to_string(waits)+" waited; left "+memory(s[1])+", else "+memory(s[0]));
                bad(name);
            }
            setenv("CPPZARR_GPU_PART_MB", "4", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
        }
    }

    // 24 reads in a row (40 of several parts, 200 with CPPZARR_TEST_LONG=1), of all kinds, on a device whose room changes, some lent memory and some not: values and errors, and after each the same memory
    // free, held and pinned (at most) as with nobody to ask
    const int reads = isLong ? 200 : several ? 40 : 24;
    // (and as the forecast has it, which asks nobody of some: those go as with nobody to ask, whatever the reads before them left)
    int alone = 0;
    for(const uint32_t seed : several ? isLong ? std::vector<uint32_t>{4711, 815, 1234, 15838, 23757} : std::vector<uint32_t>{15838} : std::vector<uint32_t>{4711}){
    std::vector<Step> was;
    for(const char* const how : {"never", "always", "forecast"}){
        if(!isLong && !several && how[0] == 'f') continue;
        const bool lend = std::strcmp(how, "never"), always = !std::strcmp(how, "always");
        ask(how);
        gpuReleaseBuffers();
        uint32_t x = seed;
        const auto dice = [&](const uint32_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x%n; };
        size_t mibs = 60;
        int used = 0, asked = 0;
        for(int i = 0; i < reads; i++){
            const Array &a = all[dice(5)];
            const uint64_t n = 96+dice(161);
            const Vec at{dice((uint32_t)(256-n+1)), dice((uint32_t)(256-n+1)), dice((uint32_t)(256-n+1))};
            if(!dice(3)) mibs = 6+dice(several ? 110 : 180);
            const size_t can = dice(3) ? idleBytes : (size_t)dice(120)*MiB;
            room(mibs*MiB);
            Pool p;
            p.room = can;
            const Step r = read(a, at, n, lend ? &p.l : nullptr);
            if(!lend){ was.push_back(r); check(r.values || !r.err.empty(), "values, read "+std::to_string(i)); continue; }
            asked += p.lends;
            used += p.l.state == Z::Used;
            alone += !always && !p.lends && r.s.counts[4];
            const Step &w = was[(size_t)i];
            const std::string name = std::string(how)+" ("+std::to_string(seed)+"), read "+std::to_string(i)+" ("+a.path.substr(pre.size())+", "+std::to_string(n)+", "+std::to_string(mibs)+" MiB; "+say(p)+"): ";
            check((r.err == w.err || (r.err.empty() && r.values)) && (r.values || !r.err.empty()), name+"error or values: "+r.err+" / "+w.err);
            check(alike(r, w), name+"left "+memory(r)+", else "+memory(w));
            check(p.lends == 0 || p.l.state == Z::Used || p.l.state == Z::Nothing, name+"what became of it");
        }
        if(lend){
            std::printf("%d reads in a row, %s: %d asked, %d lent memory\n", reads, how, asked, used);
            if(always) check(used > reads*3/20 && asked > used, std::to_string(asked)+" asked, "+std::to_string(used)+" lent memory");
        }
        bad("reads in a row");
    }
    }
    check(alone > 0 || (!isLong && !several), "reads in a row: the forecast asks always");

    // Small chunks with room for a few at a time: a read that would decompress next to nothing at a time goes to the CPU (gpurounds::dribbles), whoever could lend and whatever came of
    // it: nothing there, nobody asked, refused, or too little lent. Lent enough, it runs in that
    if(!several && !blocks){
        int paused = 0, unasked = 0;
        // (which of them: 6, 7 and 8 MiB. With 4 the GPU has no room for a chunk, from 10 on it takes 512 KiB or more at a time)
        for(const size_t mib : {4, 6, 7, 8, 10, 12, 14}){
            const bool little = mib >= 6 && mib <= 8;
            const std::string at = "a few small chunks at a time, "+std::to_string(mib)+" MiB: ";
            setenv("CPPZARR_GPU_LIMIT", "0", 1);
            ask("never");
            fresh(mib);
            const Step gpu = read(z32, zero, 256, nullptr);
            unsetenv("CPPZARR_GPU_LIMIT");
            fresh(mib);
            const Step cpu = read(z32, zero, 256, nullptr);
            const long times = gpu.s.counts[4];
            check(cpu.err.empty() && cpu.values && gpu.err.empty() == (mib > 4) && (times >= 8 && 32*MiB/(size_t)times < MiB/2) == little && (cpu.s.counts[4] == 0) == (mib <= 8),
                  at+"with nobody to ask: "+std::to_string(cpu.s.counts[4])+" decompressions, "+std::to_string(times)+" without the limit; "+cpu.err+" / "+gpu.err);
            if(!little) continue;
            enum Case { Nothing, Never, Forecast, Refused, TooLittle, Enough, Paused, Always, AlwaysPaused, Nowhere };
            const char* const names[] = {"nothing idle", "asking switched off", "asked by the forecast", "refused", "lent too little", "lent enough", "in a pause", "asked always and refused", "asked always, in a pause", "to run in lent memory, and nobody lends"};
            for(int c = Nothing; c <= Nowhere; c++){
                const std::string t = at+names[c]+": ";
                Pool p;
                p.l.kind = 1;
                Z with;
                Z* scratch = nullptr;
                const bool pause = c == Paused || c == AlwaysPaused;
                if(c == Nothing || c == Refused || c >= Paused) p.room = 0;
                if(c == TooLittle) p.before = [](const Z::Need&, Z::Piece* to, const uint64_t k) -> uint64_t { to[0].bytes /= 2; return k; };
                if(c == Nowhere) p.l.kind = 3;
                if(c >= Always){
                    p.l.when = Z::AskAlways;
                    with.nothingCached = true;
                    with.keep = c != Nowhere;
                    scratch = &with;
                }
                ask(c == Never ? "never" : c == Forecast || c == Nothing || pause || c == Nowhere ? "forecast" : "always");
                // (a question that took so long keeps the next one off)
                if(pause){
                    p.before = [](const Z::Need&, Z::Piece*, uint64_t) -> uint64_t { std::this_thread::sleep_for(std::chrono::milliseconds(600)); return 0; };
                    p.l.kind = c == Paused ? 0 : 2;
                    fresh(mib);
                    read(z32, zero, 256, &p.l, scratch);
                }
                const int was = p.lends;
                fresh(mib);
                const Step r = read(z32, zero, 256, &p.l, scratch);
                const std::string how = r.err+"; "+std::to_string(r.s.counts[4])+" decompressions, "+std::to_string(gpu.s.counts[4])+" without the limit; "+say(p);
                std::printf("  %s%s\n", t.c_str(), how.c_str());
                if(c == Enough || (c == Forecast && p.l.state == Z::Used)){
                    check(r.err.empty() && r.values && p.lends == 1 && p.l.state == Z::Used && r.s.counts[4] > 0 && r.s.counts[4] < 8, t+how);
                    continue;
                }
                if(c == Refused || c == TooLittle || c == Always || c == Nowhere) check(p.lends == 1 && p.l.state == (c == TooLittle ? Z::Unused : Z::Nothing), t+"not asked as it should be: "+how);
                if(c == Never) check(!p.lends, t+how);
                // (reason: what the forecast would have asked for, had there been no pause. Where it asks nobody anyway, there is none)
                if(pause){
                    check(p.lends == was && p.l.state == Z::NotAsked && (p.l.reason == Z::NoRoom || (c == Paused && p.l.reason == Z::NoReason)), t+"asked in a pause: "+how);
                    (c == Paused ? unasked : paused) += p.l.reason == Z::NoRoom;
                }
                // (one to run in lent memory would fail without, and asks in a pause too. It is refused, for its caller to make it again with nothing passed)
                if(c == Nowhere) check(r.err.find("Not enough GPU memory") != std::string::npos, t+how);
                else check(r.err.empty() && r.values && !r.s.counts[4], t+how);
            }
        }
        // One to run in lent memory that would do it in rounds of a few chunks each is refused too, where the CPU takes the one with nothing passed: chunks of 8 KiB, with 10 MiB
        {
            Array tiny{pre+"s16.zarr", "zstd", 16, 64, 256, {}};
            write(tiny);
            ask("never");
            Z with;
            with.keep = false;
            with.nothingCached = true;
            Step r[3];
            for(const int k : {0, 1, 2}){
                if(!k) setenv("CPPZARR_GPU_LIMIT", "0", 1);
                fresh(10);
                r[k] = read(tiny, zero, 256, nullptr, k == 2 ? &with : nullptr);
                unsetenv("CPPZARR_GPU_LIMIT");
            }
            const std::string how = "a few small chunks at a time, 8 KiB each, 10 MiB: "+std::to_string(r[0].s.counts[4])+" decompressions without the limit, "+std::to_string(r[1].s.counts[4])+" with it, "+
                                    std::to_string(r[2].s.counts[4])+" lent nothing; ";
            std::printf("  %s\n", how.c_str());
            check(r[0].err.empty() && r[0].values && r[0].s.counts[4] > 64 && r[1].err.empty() && r[1].values && !r[1].s.counts[4], how+r[0].err+" / "+r[1].err);
            check(r[2].err.find("Not enough GPU memory") != std::string::npos && !r[2].s.counts[4], how+r[2].err);
        }
        std::printf("a few small chunks at a time: %d reads in a pause, and %d of those that only the forecast asks for\n", paused, unasked);
        check(paused == 3 && unasked > 0, "a few small chunks at a time: "+std::to_string(paused)+" and "+std::to_string(unasked)+" reads in a pause");
        bad("a few small chunks at a time");
    }

    // A lender whose thread stays in lend, or in back: the read goes on without it, and what the thread does once the read has returned touches nothing of the read's. A hundred reads
    // (the short form: 16) with other lenders then go as after a read whose lender answered: values, what is left, what is held
    ask("always");
    for(const bool inBack : {false, true}){
        static std::atomic<bool> there, go;
        std::vector<Step> as;
        for(const bool late : {false, true}){
            const std::string name = std::string(inBack ? "back" : "lend")+(late ? " that stays away: " : " that answers: ");
            there = go = false;
            fresh(few);
            Pool* const p = new Pool;                       // (for good: the thread may use it at any time)
            const auto stay = [](){ there = true; while(!go) std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
            if(late) p->l.ending = [](void*) -> bool { return there; };
            if(inBack) p->inBack = [=]{ if(late) stay(); };
            else p->before = [=](const Z::Need &n, Z::Piece* to, const uint64_t k) -> uint64_t {
                if(!late){ standinTake(idle); return 0; }
                stay();
                // (its own copy of the question, and its own places)
                uint64_t sum = n.size;
                for(uint64_t i = 0; i < n.count; i++) sum += n.offers[i].bytes;
                to[0].bytes = sum ? p->given : 0;
                return k;
            };
            const Step s = read(z, zero, 256, &p->l);
            check(s.err.empty() && s.values && p->lends == 1, name+"values; "+s.err+"; "+say(*p));
            check(p->l.state == (inBack ? Z::Used : Z::Nothing) && (p->l.reason == Z::Ending) == late, name+say(*p));
            as.push_back(s);
            // (the read's stack is used again before the thread goes on)
            overwrite();
            go = true;
            if(late) std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if(late && !inBack) standinTake(idle);
            bad(name+"afterwards");
            for(int i = 0; i < (isLong ? 100 : 16); i++){
                const Array &a = all[(size_t)i%4];
                const uint64_t n = 96+(uint64_t)(i*37)%161;
                room((6+(size_t)(i*53)%(several ? 50 : 180))*MiB);
                Pool q;
                q.room = i%3 ? idleBytes : (size_t)(i*31%120)*MiB;
                const Step r = read(a, zero, n, &q.l);
                as.push_back(r);
                check(r.values || !r.err.empty(), name+"values of read "+std::to_string(i)+" after it");
                if(!late) continue;
                const Step &w = as[(size_t)i+1];
                check(r.err == w.err && alike(r, w), name+"read "+std::to_string(i)+" after it left "+memory(r)+", else "+memory(w)+"; "+r.err+" / "+w.err);
            }
            bad(name+"the reads after it");
        }
    }

    // Frames with a changed tree in an array of 64 chunks, zstd's and Blosc's: in a block lent from the beginning, in one too small for the parts as
    // planned, which are cut and made again, in a loan with room and in the smallest one that is offered, which takes rounds. In several parts: two of
    // them side by side in the block, a loan for all, and one for two parts at once, where a chunk of the second part is changed too; that
    // also with the host buffers of older reads in both slots. Sound: the right values, on that way. The first chunk's tree or the last one's changed: nvCOMP
    // is never given that frame, and the read fails as the CPU says, with the chunk's name.
    ask("always");
    // Short: frames whose headers allow more than their place holds, one of them 2 bytes short, which is followed first, in the first
    // of two parts at once and in the second. nvCOMP is not given that frame either.
    if(!blocks) for(const std::string kind : {"zstd", "blosc", "short"}){
        const uint64_t c = 64, side = 256;
        const bool blosc = kind == "blosc", brief = kind == "short";
        if(brief && !several) continue;
        Array t{pre+"trees_"+kind+".zarr", "zstd", c, 0, side, {}};
        {
            zarr w;
            w.set_fileName(t.path); w.set_cname("zstd"); w.set_clevel(1); w.set_chunks({c, c, c}); w.set_dtype("<u2"); w.set_shape({side, side, side});
            w.write_zarray();
            std::ofstream(t.path+"/.zarray", std::ios::trunc) << R"({"zarr_format": 2, "shape": [256, 256, 256], "chunks": [64, 64, 64], "dtype": "<u2", "compressor": {"id": )" <<
                (blosc ? R"("blosc", "cname": "zstd", "clevel": 1, "shuffle": 1, "blocksize": 0)" : R"("zstd", "level": 1)") << R"(}, "fill_value": 0, "order": "F", "dimension_separator": ".", "filters": null})";
        }
        t.v.resize(side*side*side);
        const auto put = [&](const std::string &key, const bloscblocks::Bytes &b){ std::ofstream(t.path+"/"+key, std::ios::binary | std::ios::trunc).write((const char*)b.data(), (std::streamsize)b.size()); };
        // (sound: the chunks to be changed; changed: with a byte of a tree changed, so that zstd refuses the tree)
        const std::string keys[3] = {"0.0.0", "3.3.3", "0.3.0"};
        bloscblocks::Bytes sound[3], changed[3];
        uint64_t x = 88172645463325252ull;
        const auto next = [&]{ x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x >> 16; };
        for(uint64_t k = 0; k < 64; k++){
            const uint64_t at[3] = {k%4, k/4%4, k/16};
            std::vector<uint8_t> raw(2*c*c*c);
            if(brief) for(uint64_t i = 0; i < raw.size(); i += 2){
                // (runs, noise and words again)
                const uint64_t z = i/(2*c*c)%32;
                const uint16_t v = (uint16_t)(!z ? 0 : z > 8 ? next() : i%8 ? (raw[i-2] | raw[i-1] << 8)*31+7 : 1+next()%200);
                raw[i] = (uint8_t)v;
                raw[i+1] = (uint8_t)(v >> 8);
            }
            else for(uint8_t &b : raw){ int n = 0; while(n < 250 && next()%25) n++; b = (uint8_t)n; }
            for(uint64_t i = 0; i < c*c; i++) std::memcpy(&t.v[at[0]*c+side*(at[1]*c+i%c+side*(at[2]*c+i/c))], &raw[2*c*i], 2*c);
            const size_t each = blosc ? 1 << 17 : raw.size(), n = raw.size()/each;
            bloscblocks::Bytes b(blosc ? 16+4*n : 0);
            if(blosc){ b[0] = 2; b[1] = 1; b[2] = 4 << 5 | 0x10; b[3] = 2; bloscblocks::wr(b, 4, (uint32_t)raw.size()); bloscblocks::wr(b, 8, (uint32_t)each); }
            size_t frame = 0;
            for(size_t j = 0; j < n; j++){
                std::vector<uint8_t> f(ZSTD_compressBound(each));
                f.resize(ZSTD_compress(f.data(), f.size(), &raw[j*each], each, 1));
                if(blosc){ bloscblocks::wr(b, 16+4*j, (uint32_t)b.size()); b.resize(b.size()+4); bloscblocks::wr(b, b.size()-4, (uint32_t)f.size()); }
                frame = b.size();
                b.insert(b.end(), f.begin(), f.end());
            }
            if(blosc) bloscblocks::wr(b, 12, (uint32_t)b.size());
            const std::string key = std::to_string(at[0])+"."+std::to_string(at[1])+"."+std::to_string(at[2]);
            put(key, b);
            // (the last frame's last tree)
            for(int e = 0; e < 3 && !brief; e++) if(key == keys[e]){
                sound[e] = b;
                const std::vector<size_t> trees = bloscblocks::treesOf(&b[frame]);
                for(int turn = 0; !trees.empty() && turn < 200 && changed[e].empty(); turn++){
                    bloscblocks::Bytes d = b;
                    uint8_t* const tree = &d[frame+trees.back()];
                    tree[1+tree[0]/2+next()%(tree[0]-tree[0]/2)] ^= (uint8_t)(1+next()%255);
                    unsigned char weights[256];
                    unsigned ranks[16], symbols = 0, log = 0;
                    if(!ZSTD_isError(HUF_readStats(weights, sizeof(weights), ranks, &symbols, &log, tree, 1+(size_t)tree[0]))) continue;
                    // (one that only the second look sees)
                    put(key, d);
                    fresh(2000);
                    long given = 0, wrong = 0;
                    standinFrames(&given, &wrong);
                    const std::string err = read(t, {at[0]*c, at[1]*c, at[2]*c}, c, nullptr).err;
                    standinFrames(&given, &wrong);
                    put(key, b);
                    if(wrong == 1 && !err.empty()) changed[e] = d;
                }
            }
        }
        const bool found = brief || (!changed[0].empty() && !changed[1].empty() && !changed[2].empty());
        check(found, "trees, "+kind+": no tree to change");
        if(!found) continue;
        fresh(2000);
        Z none;
        const Step own = read(t, zero, side, nullptr, &none);
        check(own.err.empty() && own.values && none.needed > 0, "trees, "+kind+", its own memory: "+own.err);
        // (as much memory as the first part of several has room in, and the second beside it has not)
        size_t forOne = 0;
        // (older: reads before it have left both slots their pinned host buffers, with bytes of other parts, and no GPU memory)
        const auto start = [&](const size_t mib, const bool older){
            fresh(older ? 2000 : mib);
            if(!older) return;
            setenv("CPPZARR_GPU_PART_MB", "2", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "2", 1);
            const Step one = read(t, zero, side, nullptr);
            setenv("CPPZARR_GPU_PART_MB", "4", 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
            room(mib*MiB);
            Z gives;
            gives.nothingCached = true;
            const Step two = read(t, zero, side, nullptr, &gives);
            StandinState now;
            standinState(&now, 0);
            check(one.err.empty() && two.err.empty() && one.values && two.values && now.libBytes < MiB, "trees, "+kind+", reads before: "+std::to_string(now.libBytes)+" bytes held; "+one.err+" / "+two.err);
            room(mib*MiB);
        };
        const auto twoAt = [&](const size_t mib, const bool older, Step &step, Pool &p){
            start(mib, older);
            long given = 0, wrong = 0;
            standinFrames(&given, &wrong);
            const std::string line = profiled(pre+"line.txt", [&]{ step = read(t, zero, side, &p.l); });
            return p.lends == 1 && line.find(" | two parts at once, ") != std::string::npos;
        };
        for(size_t mib = 136; several && mib >= 24 && !forOne; mib -= 8){
            Step step;
            Pool p;
            if(twoAt(mib, false, step, p)) forOne = mib;
        }
        // (each of the first chunks, in the order that they are read, 2 bytes short in turn, its frame without its size)
        if(brief){
            for(const bool older : {false, true}){
                // (in: the first part's, the second one's; before the second there are the first part's frames alone, given in the loan and in the read made again)
                int in[2] = {0, 0}, later = 0, others = 0;
                long front = 0;
                std::string places;
                for(uint64_t k = 0; k < 32; k++){
                    const std::string key = std::to_string(k/16)+"."+std::to_string(k/4%4)+"."+std::to_string(k%4);
                    std::ifstream i(t.path+"/"+key, std::ios::binary);
                    const bloscblocks::Bytes whole((std::istreambuf_iterator<char>(i)), std::istreambuf_iterator<char>());
                    std::vector<uint8_t> raw(2*c*c*c), f(ZSTD_compressBound(raw.size()));
                    ZSTD_decompress(raw.data(), raw.size(), whole.data(), whole.size());
                    ZSTD_CCtx* const cc = ZSTD_createCCtx();
                    ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, 1);
                    ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 0);
                    f.resize(ZSTD_compress2(cc, f.data(), f.size(), raw.data(), raw.size()-2));
                    ZSTD_freeCCtx(cc);
                    Step step;
                    Pool p;
                    p.inBack = [&]{ room(2000*MiB); };
                    start(forOne, older);
                    put(key, bloscblocks::Bytes(f.begin(), f.end()));
                    long given = 0, wrong = 0;
                    standinFrames(&given, &wrong);
                    step = read(t, zero, side, &p.l);
                    standinFrames(&given, &wrong);
                    put(key, whole);
                    const std::string name = "short, "+std::string(older ? "after other reads, " : "")+"chunk "+key+": "+std::to_string(given)+" frames given, "+std::to_string(wrong)+" short; "+say(p)+"; "+step.err;
                    check(!step.err.empty() && step.err.find(key) != std::string::npos && p.lends == 1 && p.backs == 1, name);
                    if(wrong) others++;
                    else{
                        if(!given) front = (long)k+1;
                        (!given ? in[0] : given == 2*front ? in[1] : later)++;
                        places += " "+key+" ("+std::to_string(given)+")";
                    }
                    bad(name);
                }
                const std::string name = "short, "+std::string(older ? "after other reads, " : "")+"two parts at once with "+std::to_string(forOne)+" MiB: followed first in the first part "+std::to_string(in[0])+", in the second "+std::to_string(in[1])+", in later ones "+std::to_string(later)+
                                         ", given to nvCOMP "+std::to_string(others)+";"+places;
                std::printf("%s\n", name.c_str());
                check(forOne > 0 && in[0] > 0 && in[0] == front && in[1] > 0 && !others, name);
            }
            continue;
        }
        int ways = 0;
        for(int k = 0; k < 6; k++){
            const char* const way = std::array<const char*, 6>{"a block", "a block too small for the parts as planned", "a loan", "the smallest loan", "a loan for two parts at once", "a loan for two parts at once after other reads"}[(size_t)k];
            const bool small = k == 1, lent = k >= 2, smallest = k == 3, two = k >= 4, older = k == 5;
            if(two && !several) continue;
            // (parts of 4 MiB are not cut further)
            if(small && several) continue;
            ways++;
            long calls = 0;
            for(int e = -1; e < (two ? 3 : 2); e++){
                if(two) start(forOne, older);
                else fresh(lent ? 10 : 60);
                if(e >= 0) put(keys[e], changed[e]);
                const size_t bytes = small ? none.needed*5/8 : none.needed;
                Z block;
                Pool p;
                if(lent){
                    if(!two) p.l.when = Z::AskAlways;
                    // (a read that fails in it is made again without it, and has room then)
                    if(e >= 0) p.inBack = [&]{ room(2000*MiB); };
                    if(smallest) p.before = [&](const Z::Need &q, Z::Piece* to, uint64_t k) -> uint64_t {
                        if(!k) return 0;
                        to[0].bytes = p.given = q.offers[q.count-1].bytes;
                        standinTake(idle);
                        standinLend(idle, p.given);
                        return q.count;
                    };
                }
                else{
                    block.base = (void*)(uintptr_t)idle;
                    block.bytes = bytes;
                    standinLend(idle, bytes);
                }
                long given = 0, wrong = 0;
                standinFrames(&given, &wrong);
                const long beside = standinBeside();
                Step s;
                bool atOnce = true;
                if(two && e < 0) atOnce = twoAt(forOne, older, s, p);
                else s = read(t, zero, side, lent ? &p.l : nullptr, lent ? nullptr : &block);
                standinFrames(&given, &wrong);
                const long now = s.s.counts[4];
                if(!lent) standinTake(idle);
                const std::string name = "trees, "+kind+", "+way+(e < 0 ? ", sound: " : e == 2 ? ", one of the second part's changed: " : e ? ", the last chunk's changed: " : ", the first chunk's changed: ")+std::to_string(given)+" frames given, "+std::to_string(wrong)+" of them changed, "+std::to_string(now)+" calls"+
                                         (lent ? ", "+std::to_string(p.l.batches)+" rounds, "+std::to_string(p.rest)+" parts to come; "+say(p) : ", "+std::to_string(standinBeside()-beside)+" of other parts looked at")+"; "+s.err;
                std::printf("%s\n", name.c_str());
                if(e < 0){
                    calls = now;
                    check(s.err.empty() && s.values && !wrong && given == (blosc ? 256 : 64), name);
                    check(two ? atOnce && p.lends == 1 && p.l.state == Z::Used && standinBeside() > beside : lent ? p.lends == 1 && p.l.state == Z::Used && (several ? p.rest > 0 : p.rest == 0) && (!smallest || p.l.batches > (several ? p.rest+1 : 1)) :
                                 block.used > 0 && (several ? standinBeside() > beside : small ? now > 1 : now == 1), name+": another way");
                }
                else{
                    check(!wrong && !s.err.empty() && s.err.rfind("GPU: ", 0) != 0 && s.err.find(keys[e]) != std::string::npos, name);
                    // (where the first of several parts is sound, that is on the way too; after a loan the read is made again, all its parts)
                    check((!lent || (p.lends == 1 && p.backs == 1)) && (!several || !e || (given > 0 && now < calls*(lent ? 2 : 1))), name+": another way");
                    // (the first part's frames alone, of its ten chunks, in the loan and in the read made again)
                    check(e != 2 || (given > 0 && given <= 2*(blosc ? 40 : 10)), name+": not the second part");
                    put(keys[e], sound[e]);
                }
                bad(name);
            }
        }
        check(ways == (several ? 5 : 4), "trees: "+std::to_string(ways)+" ways");
        // (the first chunk changed, of two parts at once: the first part is tried again, its bytes go into the lent memory at once, and the host cannot decode the
        // chunk: the read fails before anything else of it is there. Its work ends in time first, and then stops after so many pieces, until the read has no more: the
        // lender hears whether it may still use the memory)
        if(several){
            put(keys[0], changed[0]);
            int inUse = 0, after = 0;
            long long once = 0;
            for(int stall = 0; stall < 2; stall++) for(after = 0; after < (stall ? 200 : 1); after++){
                start(forOne, false);
                Pool p;
                p.before = [&](const Z::Need&, Z::Piece*, uint64_t k){ if(stall) standinStall(after); return k; };
                // (what is made once more has room, and its work ends)
                p.inBack = [&]{ if(p.state != Z::MayRun && !p.noneInBack){ standinStall(-1); room(2000*MiB); } };
                if(stall) setenv("CPPZARR_GPU_TIMEOUT", "0.2", 1);
                long given = 0, wrong = 0;
                standinFrames(&given, &wrong);
                const Step s = read(t, zero, side, &p.l);
                standinFrames(&given, &wrong);
                unsetenv("CPPZARR_GPU_TIMEOUT");
                const std::string name = "trees, "+kind+", the first part's bytes sent and the read failed, "+(stall ? "work that stops after "+std::to_string(after)+" pieces: " :
                                         "work that ends: ")+(p.usedInBack ? "in use" : "not in use")+", "+std::to_string(given)+" frames given; "+say(p)+"; "+s.err;
                check(p.lends == 1 && p.backs == 1 && !s.err.empty() && !given && (p.state == Z::MayRun) == p.usedInBack, name);
                // (with none of its work left it is made once more without the memory, and that one's error is the read's)
                const bool ended = !p.usedInBack && !p.noneInBack;
                if(ended) check(p.state == Z::Again && p.uses > 0 && s.err.rfind("GPU: ", 0) != 0 && s.err.find(keys[0]) != std::string::npos, name+": another end");
                if(p.usedInBack){ inUse++; once = s.bytes; }
                else if(stall && ended) check(s.bytes > once, name+": "+std::to_string(s.bytes)+" bytes read, "+std::to_string(once)+" where it was not made once more");
                standinStall(-1);
                standinTake(idle);
                read(z, zero, 64, nullptr);
                gpuReleaseBuffers();
                StandinState left;
                standinState(&left, 1);
                check(left.libPinned == 0 && left.libBuffers <= 1, name+": "+std::to_string(left.libPinned)+" bytes pinned and "+std::to_string(left.libBuffers)+" buffers left");
                bad(name);
                if(stall && ended) break;
            }
            put(keys[0], sound[0]);
            check(inUse > 0 && after < 200, "trees, "+kind+", the first part's bytes sent and the read failed: the memory in use at "+std::to_string(inUse)+" places of "+std::to_string(after));
            std::printf("trees, %s, the first part's bytes sent and the read failed: the memory in use at %d of %d places where its work stops\n", kind.c_str(), inUse, after);
        }
    }

    // Work that does not end in the lent memory: said so, once, nothing made again; the memory still in use as it is told. Of two parts at once in the
    // first, the second or a later one (after 2 pieces of work, 12, 22, ..., until the read has no more than that); no slot goes back to use before
    // both have ended
    ask("always");
    setenv("CPPZARR_GPU_TIMEOUT", isLong ? "1" : "0.2", 1);
    int stalls = 0, none = 0;
    // (and in a read of two parts, whose last one goes in the second slot, its bytes and results in the first one's pinned memory)
    int stallsOf[2] = {0, 0};
    for(const int two : {0, 1}) for(long after = 2; after < 500 && (!two || several); after += two ? isLong ? 2 : 6 : isLong ? 10 : 30){
        fresh(two ? 24 : few);
        Pool p;
        p.before = [after](const Z::Need&, Z::Piece*, uint64_t k){ standinStall(after); return k; };
        const Step s = two ? readAll({&z, &z}, 128, &p.l) : read(z, zero, 256, &p.l);
        const std::string name = std::string("work that does not end, ")+(two ? "in one of two parts, " : "")+"after "+std::to_string(after)+" pieces: ";
        if(p.l.state == Z::Used){
            standinStall(-1);
            check(s.err.empty() && s.values && stallsOf[two] && (!two || p.rest == 1), name+say(p)+"; "+s.err);
            break;
        }
        stallsOf[two]++;
        stalls++;
        // (the second stream begins with a launch of nothing: once, at the most, that alone is what does not end)
        none += p.noneInBack;
        check(!s.err.empty() && p.lends == 1 && p.backs == 1 && p.l.state == Z::MayRun && p.state == Z::MayRun && (p.usedInBack || p.noneInBack), name+say(p)+"; "+s.err);
        // (and no question while it may run)
        Pool q;
        read(z, zero, 128, &q.l);
        check(!q.lends, name+"asked beside it: "+say(q));
        // (and once some of it has run, the work of one of two parts perhaps: no other read gets a slot whose pinned memory the rest still takes from)
        for(int i = 0; i < 24; i++){
            standinStall(1);
            gpuReleaseBuffers();
            read(z, zero, 64, nullptr);
        }
        standinStall(-1);
        standinTake(idle);
        // (all of it ended: every slot goes back, and with it its buffers)
        read(z, zero, 64, nullptr);
        gpuReleaseBuffers();
        StandinState left;
        standinState(&left, 1);
        check(left.libPinned == 0 && left.libBuffers <= 1, name+std::to_string(left.libPinned)+" bytes pinned and "+std::to_string(left.libBuffers)+" buffers left");
        bad(name);
        if(!several) break;
    }
    std::printf("work that does not end: at %d places, %d of them in a read of two parts\n", stalls, stallsOf[1]);
    check(!several || stallsOf[1] > 3, "work that does not end: in a read of two parts at "+std::to_string(stallsOf[1])+" places");
    check(stalls-none >= (several ? 3 : 1) && none <= 2*several, "work that does not end: at "+std::to_string(stalls)+" places alone, "+std::to_string(none)+" of them with no work in the memory");
    return done();
}
