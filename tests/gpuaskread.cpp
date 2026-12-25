// GPU reads short of GPU memory that put the question whether to borrow (CPPZARR_GPU_ASK; src/gpu/gpuaskwhen.h): what they say,
// the time they tell of themselves beside slow files and work of the program's, and that the question changes nothing. Most of
// them have no lender, and say what they would ask one for; reads that a lender answers: gpulent.cpp
// On a stand-in for the driver and nvCOMP (tests/standinrule.cpp; Linux, no GPU). gpuAskReadTest <folder> [long]: long, more reads and longer work, about four times
// the time (it starts itself again with other second words, for what a context without a past shows)
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <ctime>
#include <fcntl.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include "gpureadzarr.h"
#include "parallelwritezarr.h"
#include "gpu/gpucrew.h"

typedef unsigned long long Ptr;
typedef std::vector<uint64_t> Vec;
extern "C" {
struct StandinState { size_t free, libBytes, libPinned, pinCost, low; uint64_t libHash; long libBuffers, streams, events, bad, counts[6]; long early; };
void standinProgram(int);
void standinFree(size_t);
void standinState(StandinState*, int);
void standinLend(Ptr, size_t);
long standinTake(Ptr);
long standinLooks();
long standinAttributes();
uint64_t standinPlaced();
void standinPlace(int);
void standinClock(int);
void standinWait(double);
void standinSteps(double, double);
void standinLag(int);
void standinRefuseAt(long);
void standinArea(size_t);
void standinAreaState(long*, long*);
size_t standinAtLaunch();
void standinBefore(int, void (*)());
void standinFail(long, long);
void standinLie(size_t);
void standinBusy(double);
void standinMaking(double);
const char* standinBadWhat();
int cuMemAlloc_v2(Ptr*, size_t);
int cuMemFree_v2(Ptr);
int cuCtxSetCurrent(void*);
// (the files' reads, the library's too: each takes slowMs more)
std::atomic<int> slowMs{0};
// (on the stand-in's counted clock, rather than the wall's)
std::atomic<bool> countIt{false};
// (doors that the test opens: closed, whoever reads the file of door 0, and any file above 1 MiB at door 1, waits there. stand: how many came to it)
std::atomic<bool> closed[2] = {{false}, {false}};
std::atomic<long> stand[2] = {{0}, {0}};
std::atomic<uint64_t> doorFile{0};
// (the bytes of GPU buffers that the library held as a file was read last)
std::atomic<size_t> heldAtRead{0};
void atDoor(const int d){
    stand[d]++;
    for(int ms = 0; closed[d] && ms < 100000; ms++) usleep(1000);
}
__attribute__((visibility("default"))) ssize_t pread(int fd, void* p, size_t n, off_t at){
    struct stat of;
    StandinState now;
    standinState(&now, 0);
    heldAtRead = now.libBytes;
    if((closed[0] || closed[1]) && !fstat(fd, &of)){
        if(closed[0] && of.st_ino == doorFile) atDoor(0);
        if(closed[1] && of.st_size > (1 << 20)) atDoor(1);
    }
    if(slowMs && countIt) standinWait(slowMs);
    else if(slowMs) usleep((useconds_t)(1000*slowMs));
    return (ssize_t)syscall(SYS_pread64, fd, p, n, at);
}
__attribute__((visibility("default"))) ssize_t pread64(int fd, void* p, size_t n, off_t at){ return pread(fd, p, n, at); }
}
namespace {
const size_t MiB = size_t(1) << 20;
int failed = 0, checks = 0;
void check(const bool ok, const std::string &what){
    checks++;
    if(ok) return;
    if(failed++ < 20) std::printf("FAIL %s\n", what.c_str());
}
struct Array { std::string path, cname; uint64_t chunk, shard, side; std::vector<uint16_t> v; bool half = false, few = false, noisy = false; };
// (half: every second layer of chunks is noise, which Blosc stores as it is. few: 3 of 128 values of a line are not 0: stored in less than a twelfth. noisy: stored in more than 0.7 of its size)
void write(Array &a){
    a.v.resize(a.side*a.side*a.side);
    uint32_t x = 7;
    for(uint64_t i = 0; i < a.v.size(); i++){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; a.v[i] = a.half && i/(a.side*a.side)/a.chunk%2 ? (uint16_t)(x >> 7) : a.few && i%128 > 2 ? (uint16_t)0 : (uint16_t)(400+(i >> 9)%200+(x & (a.noisy ? 2047 : 63))); }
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
Ptr out = 0;
std::string profilePath;
int profileFd = -1;
// What a read did, and what it said of the question
struct Step { std::string err, says, line, would, did; bool otherwise = false; double pieces = 0, atWait = -1; bool values = true; double told = -1, before = -1, lent = -1, busy = -1, wall = -1, forecast = -1, decoded = -1, frames = -1, after = -1, ahead = -9; std::string own; long batches = -1; StandinState s{}; };
void ask(const char* const how){ if(how) setenv("CPPZARR_GPU_ASK", how, 1); else unsetenv("CPPZARR_GPU_ASK"); }
void room(const size_t total){
    StandinState s;
    standinState(&s, 0);
    const size_t held = (s.libBytes+2*MiB-1)/(2*MiB)*(2*MiB);
    standinFree(total > held ? total-held : 0);
}
// (then: a second array, read whole in the same call, its first half in z. beside: other threads read too)
bool beside = false;
std::function<void()> atStart;   // (just before the program's work begins)
int cpus = 2;
bool turns = false;               // (fewer chunks to a turn of the CPU's than threads, however many the read has)
// The blocks of a's first chunk, by its Blosc header: what threads that share it decompress one by one. 0: it cannot be read
double blocksOf(const Array &a){
    std::ifstream c(a.path+"/0/0/0", std::ios::binary);
    uint32_t h[4] = {};
    c.read((char*)h, 16);
    return c.good() && h[2] ? std::ceil((double)h[1]/h[2]) : 0;
}
// The CPUs that this process may use; 0: not known
int cpusHere(){
    cpu_set_t may;
    CPU_ZERO(&may);
    return sched_getaffinity(0, sizeof(may), &may) ? 0 : CPU_COUNT(&may);
}
Step read(const Array &a, const Vec &at, const uint64_t n, const double busyMs = 0, const bool values = false, GpuZarrScratch* const lent = nullptr, void* const to = nullptr, const Array* const then = nullptr){
    Step r;
    StandinState z;
    standinState(&z, 1);
    if(ftruncate(profileFd, 0)) std::exit(9);
    lseek(profileFd, 0, SEEK_SET);
    zarr f(a.path);
    GpuRegion g;
    g.start = at;
    g.end = {at[0]+n, at[1]+n, at[2]+n};
    f.set_chunkInfo(g.start, g.end);
    g.array = &f;
    g.out = to ? to : (void*)(uintptr_t)out;
    if(then) g.end[2] = at[2]+n/2;
    if(then) f.set_chunkInfo(g.start, g.end);
    std::vector<GpuRegion> v{g};
    zarr f2(then ? then->path : a.path);
    if(then){
        g.array = &f2;
        g.start = {0, 0, 0};
        g.end = {n, n, n/2};
        f2.set_chunkInfo(g.start, g.end);
        g.out = (void*)(uintptr_t)(out+n*n*n);
        v.push_back(g);
    }
    if(atStart) atStart();
    if(busyMs > 0) standinBusy(busyMs);
    if(gpuReadZarr(v, false, nullptr, cpus, r.err, false, lent) && r.err.empty()) r.err = "failed without a word";
    standinState(&r.s, 1);
    std::ifstream in(profilePath);
    std::string all((std::istreambuf_iterator<char>(in)), {});
    const auto from = [&](const char* const what){ const size_t p = all.find(what); return p == std::string::npos ? std::string() : all.substr(p+std::strlen(what)); };
    // (the way it went, by what it did and not by what it had planned)
    int inParts = 0;
    std::sscanf(from(" streams in ").c_str(), "%d parts", &inParts);
    r.did = !r.err.empty() ? "failing" : all.find("decompressed on the CPU") != std::string::npos ? "on the CPU" : all.find(" rounds (all but") != std::string::npos ? "in rounds" : inParts > 1 ? "in smaller parts" : "whole";
    for(const char* const w : {" | would ask: ", " | asks nobody: "}) if(!from(w).empty()) r.says = w+from(w).substr(0, from(w).find_first_of("|\n"));
    std::sscanf(from("placed from pinned host memory (").c_str(), "%lf bytes decompressed at its first wait", &r.atWait);
    // (one line a read, of this form)
    // (this thread's: others may read beside it)
    const std::string mine = ", thread "+std::to_string(syscall(SYS_gettid));
    const auto endsMine = [&](const std::string &l){ return l.size() >= mine.size() && !l.compare(l.size()-mine.size(), mine.size(), mine); };
    for(size_t p = all.find("short: "); p != std::string::npos; p = all.find("short: ", p+1)) if(!beside || endsMine(all.substr(p, all.find('\n', p)-p))) r.line += (r.line.empty() ? "" : "|")+all.substr(p, all.find('\n', p)-p);
    static const std::regex form("short: (yes|no) \\((wants \\d+ MiB(, \\d+ counted)?, \\d+ MiB free|not asked)\\)[^\\n|]*?, borrowed: (yes|no), batches: (\\d+), thread (\\d+)");
    std::smatch m;
    check(std::regex_match(r.line, m, form) && m[6] == std::to_string(syscall(SYS_gettid)) && (beside || !r.err.empty() || m[5] == std::to_string(r.s.counts[4])), "each read says whether it was short of memory: "+r.line);
    const std::string t = from(" | told ");
    if(!t.empty() && std::sscanf(t.c_str(), "%lf ms of its own (%lf before the question), the program's work %lf ms, %lf on that clock; forecast %lf ms for %lf bytes decoded in %lf frames, %lf of them unshuffled, %lf decoded before", &r.told, &r.before, &r.wall, &r.busy, &r.forecast, &r.decoded, &r.frames, &r.after, &r.ahead) != 9) r.err += " told what? "+t;
    std::sscanf(from("; lent ").c_str(), "%lf", &r.lent);
    // (the forecast's threads are the call's, and they share the chunks; where there are more of them than chunks, also the blocks of a zstd chunk, unless
    // it is stored in less than a twelfth of its size or of 64^3 and smaller: at the most one for every 32 KiB. The threads: no more than the call's)
    int by = 0;
    double pieces = 0, touched = 1;
    for(int d = 0; d < 3; d++) touched *= (double)((at[d]+n-1)/a.chunk-at[d]/a.chunk+1);
    if(then) touched += std::pow(std::ceil((double)n/(double)then->chunk), 3);
    char way[40] = "", kind[40] = "";
    const std::string itself = from(" | without lent memory ");
    if(!itself.empty()){
        const bool shared = gpuask::ThreadsShareAChunk && cpus > (turns ? 1 : touched) && a.cname == "zstd" && !a.few && 2*a.chunk*a.chunk*a.chunk >= (1 << 20);
        const double most = shared ? touched*std::max(1.0, std::ceil(2.0*(double)(a.chunk*a.chunk*a.chunk)/32768)) : touched;
        check(std::sscanf(itself.c_str(), "%39[^,], by %d threads, %lf pieces", kind, &by, &pieces) == 3 && (pieces > touched ? by >= 2 && by <= cpus : by == cpus) && pieces >= 1 && pieces <= most, "threads told of: "+itself.substr(0, 60)+", of "+std::to_string((long)touched)+" chunks");
        r.would = kind;
        r.pieces = pieces;
        r.otherwise = itself.substr(0, itself.find('\n')).find("; it went another way") != std::string::npos;
    }
    const std::string without = from("; without lent memory ");
    if(!without.empty() && std::sscanf(without.c_str(), "%39[^,], %ld batches", way, &r.batches) == 2) r.own = way;
    if(values){
        const uint16_t* o = (const uint16_t*)(uintptr_t)out;
        for(uint64_t k = 0; k < n && r.values; k++) for(uint64_t j = 0; j < n && r.values; j++) r.values = !std::memcmp(o+n*(j+n*k), &a.v[at[0]+a.side*(at[1]+j+a.side*(at[2]+k))], 2*n);
    }
    return r;
}
// (of several such reads the one that told the least of itself: the machine only adds)
Step least(const int times, const std::function<Step()> &one){
    Step best;
    for(int i = 0; i < times; i++){
        const Step s = one();
        check(s.err.empty(), "a read: "+s.err);
        if(best.told < 0 || (s.told >= 0 && s.told-s.busy < best.told-best.busy)) best = s;
    }
    return best;
}
double cpuMs(){ timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return 1e3*(double)t.tv_sec+1e-6*(double)t.tv_nsec; }
double msSince(const std::chrono::steady_clock::time_point t){ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count(); }
// Whether threads that only count get the CPUs that this process may use, up to 4, to themselves
bool quiet(){
    cpu_set_t may;
    CPU_ZERO(&may);
    const int n = sched_getaffinity(0, sizeof(may), &may) ? 1 : std::max(1, std::min(4, CPU_COUNT(&may)));
    std::vector<double> got((size_t)n, 0);
    std::vector<std::thread> team;
    for(int i = 0; i < n; i++) team.emplace_back([&got, i](){ const auto t = std::chrono::steady_clock::now(); const double c = cpuMs(); while(msSince(t) < 20){} got[(size_t)i] = (cpuMs()-c)/msSince(t); });
    for(std::thread &t : team) t.join();
    return *std::min_element(got.begin(), got.end()) > 0.9;
}
// Times on the wall against each other say something only where no other program takes the CPUs: beside 8 busy processes on 4 CPUs one and the same read took
// 11 to 39 ms, against 10 to 14 without them, as its threads waited for a CPU, while what it did after its wait took as much of the CPU's time as ever.
// (one gives what is wrong, or nothing, and is wrong once it was so many times with the machine quiet before and after it. On a machine that is never quiet it
// is said that nothing was compared. always: false: one makes its comparison and says what is wrong, but that fails only with CPPZARR_TEST_TIMES=1)
int notCompared = 0;
// (whether this build is optimised: in one that is not, a read of 256^3 takes 15 to 36 ms of its own, in place of 1 to 7)
#if defined(__GNUC__) && !defined(__OPTIMIZE__)
constexpr bool timed = false;
#else
constexpr bool timed = true;
#endif
// Every case, in place of those that the faults it was tried with need: CPPZARR_TEST_LONG=1
bool longForm(){ const char* const v = std::getenv("CPPZARR_TEST_LONG"); return v && std::atoi(v); }
void whenQuiet(const std::string &name, const int times, const std::function<std::string()> &one, const bool always = true){
    const char* const on = std::getenv("CPPZARR_TEST_TIMES");
    if(!always && !(on && std::atoi(on))){
        const std::string w = one();
        std::printf("%s: times %s\n", name.c_str(), w.empty() ? "as told" : ("not as told, which fails with CPPZARR_TEST_TIMES=1"+w).c_str());
        return;
    }
    std::string wrong;
    int seen = 0;
    for(int i = 0; i < 4 && seen < times; i++){
        const bool before = quiet();
        const std::string w = one();
        if(w.empty()){ check(true, name); return; }
        if(before && quiet()){ seen++; wrong = w; }
    }
    if(seen >= times) check(false, name+wrong);
    else{ notCompared++; std::printf("%s: times not compared, other programs keep the machine busy\n", name.c_str()); }
}
std::string num(const double v){ char t[40]; std::snprintf(t, sizeof(t), "%.3f", v); return t; }
long threads(){ std::ifstream f("/proc/self/status"); std::string w; while(f >> w) if(w == "Threads:"){ long n = 0; f >> n; return n; } return -1; }
// (a read on a thread of its own, of which nothing is looked at but its error)
std::string besides(const Array &a, const uint64_t n, GpuZarrScratch* const lent = nullptr, const Ptr to = 0){
    cuCtxSetCurrent((void*)(uintptr_t)0xC0);
    zarr f(a.path);
    GpuRegion g;
    g.start = {0, 0, 0};
    g.end = {n, n, n};
    f.set_chunkInfo(g.start, g.end);
    g.array = &f;
    g.out = (void*)(uintptr_t)(to ? to : out);
    std::vector<GpuRegion> v{g};
    std::string err;
    if(gpuReadZarr(v, false, nullptr, 2, err, false, lent) && err.empty()) err = "failed without a word";
    return err;
}
const Vec Zero{0, 0, 0};
// In a process of its own, whose context has seen nothing yet: prints what the caller looks at
int fresh(const std::string &how, const std::vector<Array> &all){
    const Array &z = all[0];
    if(how == "start"){
        // The first read of all: nvCOMP's decompressor has not started, which lent memory cannot serve
        standinPlace(0);
        ask("forecast");
        room(14*MiB);
        const Step s = read(z, Zero, 256);
        check(s.says.find(" | asks nobody: nvCOMP") == 0 && s.err.empty(), "the first read: "+s.says+" "+s.line+" "+s.err);
        std::printf("the first read:%s\n", s.says.c_str());
        return failed ? 1 : 0;
    }
    standinPlace(1);
    for(int i = 0; i < 2; i++) read(z, Zero, 256);
    standinPlace(0);
    const long made = standinAttributes();
    gpuReleaseBuffers();
    ask("forecast");
    if(how == "ahead"){
        // On the CPU beside 80 ms of the program's work: how much is decompressed before a wait for that, told by the plan, against what the read takes. By
        // both, what comes after that work is this share of the read's time alone
        setenv("CPPZARR_GPU_LIMIT", "2", 1);
        setenv("CPPZARR_GPU_PART_MB", "64", 1);
        struct { const char *what, *partMB, *mostMB; bool buffers, half, wide; } const cases[] = {
            {"one part, a chunk a thread at once", "64", "4", false, false, false}, {"one part, all of it at once", "64", "64", false, false, false}, {"several parts", "4", "64", false, false, false}, {"buffers that go first", "64", "64", true, false, false},
            {"half of it stored as it is, all at once", "64", "64", false, true, false}, {"half of it stored as it is, several parts", "4", "64", false, true, false},
            // (its stored and decoded bytes are more than the 64 MiB that a slot pins at the least: only some of it has room before the wait)
            {"one part, cut", "64", "4", false, false, true}, {"one part, cut, buffers that go first", "64", "64", true, false, true},
            {"several parts, buffers that go first", "16", "64", true, false, false}};
        // (the short form: each with one thread or with five)
        int turn = 0;
        for(const auto &c : cases) for(const int n : {1, 5}){
            if(!longForm() && turn++%4%3) continue;
            cpus = n;
            const auto prepared = [&](const double busy){
                setenv("CPPZARR_GPU_PART_MB", "64", 1);
                setenv("CPPZARR_GPU_PART_MAX_MB", "64", 1);
                gpuReleaseBuffers();
                if(c.buffers){
                    // (two reads at once leave the buffers of two slots, and this one has a use for one of them only)
                    room(2000*MiB);
                    beside = true;
                    // (each holds more than 20 MiB. On a busy machine the second may begin late)
                    size_t kept = 0;
                    for(const int ms : {30, 200, 1000}){
                        if(kept > 40*MiB) break;
                        standinBusy(ms);
                        std::string e;
                        std::thread other([&](){ e = besides(z, 128); });
                        const std::string mine = besides(z, 128);
                        other.join();
                        check(mine.empty() && e.empty(), "reads before: "+mine+e);
                        StandinState s;
                        standinState(&s, 0);
                        kept = s.libBytes;
                    }
                    beside = false;
                    check(kept > 40*MiB, "two slots' buffers: "+std::to_string(kept));
                }
                StandinState s;
                standinState(&s, 0);
                room(10*MiB+(c.buffers ? s.libBytes : 0));
                setenv("CPPZARR_GPU_PART_MB", c.partMB, 1);
                setenv("CPPZARR_GPU_PART_MAX_MB", c.mostMB, 1);
                return read(c.half ? all[5] : c.wide ? all[6] : z, Zero, c.wide ? 320 : 256, busy);
            };
            const auto one = [&](const double busy){ return least(3, [&](){ return prepared(busy); }); };
            const std::string name = std::string(c.what)+", "+std::to_string(n)+(n > 1 ? " threads" : " thread");
            // The bytes told of are those that the CPU decompresses before the wait: what the GPU has been asked to place by then, of all that it is asked
            // to, while the program's work holds the read up for far longer than it needs (no time is compared)
            Step with;
            const uint64_t size = c.wide ? 2*320*320*320 : 2*256*256*256;
            double share = 0, plan = 0;
            for(int left = 3; left >= 0; left--){
                std::atomic<bool> began{false};
                double at = 0;
                uint64_t from = 0, before = 0;
                atStart = [&](){ from = standinPlaced(); began = true; };
                std::thread look([&](){ while(!began) usleep(100); const auto t = std::chrono::steady_clock::now(); usleep(700000); before = standinPlaced()-from; at = msSince(t); });
                with = prepared(800);
                look.join();
                atStart = nullptr;
                const uint64_t whole = standinPlaced()-from;
                // (they go before the next part, whose files are read then)
                check(std::string(c.what).find("several") || heldAtRead < MiB, name+": "+std::to_string(heldAtRead)+" bytes of GPU buffers held as the last part's files are read");
                // (nor is any held after it, but the few bytes that the library keeps for good)
                check(with.s.libBytes < MiB, name+": "+std::to_string(with.s.libBytes)+" bytes of GPU buffers left");
                check(with.err.empty() && whole == size, name+": "+num((double)whole)+" bytes placed from the host's memory "+with.err);
                plan = with.ahead/with.decoded;
                share = whole ? (double)before/(double)whole : -1;
                std::printf("%s: %.1f of %.1f MB told as decompressed before a wait, %.3f; handed over by then %.1f of %.1f MB, %.3f\n", name.c_str(), with.ahead/1e6, with.decoded/1e6, plan, (double)before/1e6, (double)whole/1e6, share);
                // (again only where the look came late, or a busy machine may have kept the read from getting so far)
                if(at < 790 && std::fabs(share-plan) < 0.01) break;
            }
            check(with.ahead >= 0 && with.ahead <= with.decoded*(1+1e-9) && (c.half ? with.decoded < 0.6*2*256*256*256 : with.decoded == (double)size) && with.ahead > 0 && (!c.wide || with.ahead < 0.8*with.decoded), name+": "+num(with.ahead)+" of "+num(with.decoded)+" bytes before a wait, "+with.own+with.says+" "+with.line);
            // (the profile's own count, of whole chunks)
            check(c.half || with.atWait == with.ahead, name+": "+num(with.atWait)+" bytes decompressed at its first wait, told "+num(with.ahead));
            check(std::fabs(share-plan) < 0.01, name+": "+num(share)+" of the bytes handed over before a wait, told "+num(plan));
            // (and on the wall, the forecast too: a busy machine can make one read several times as long, between two looks that find it quiet)
            whenQuiet(name, 4, [&]() -> std::string {
                one(80);
                const Step alone = one(0);
                one(80);
                const Step b = one(80);
                const double after = 1-b.ahead/b.decoded, was = (b.told-b.busy)/alone.told, said = (b.forecast-b.busy)/alone.forecast;
                std::printf("%s: alone %.1f ms (told %.1f), beside %.1f ms of work %.1f (told %.1f)\n", name.c_str(), alone.told, alone.forecast, b.busy, b.told, b.forecast);
                // (the forecast has the decompressed bytes' way to the GPU after the wait, up to 0.28 of the time alone; here that takes no time)
                if(std::fabs(after-was)*alone.told < std::max(5.0, 0.25*alone.told) && std::fabs(after-said)*alone.forecast < std::max(5.0, 0.35*alone.forecast)) return "";
                return ": "+b.own+b.says+" "+b.line+": after the program's work "+num(was)+" of the time alone, told "+num(said)+", by the plan "+num(after);
            }, false);
        }
    }
    else if(how == "two"){
        // A read on the CPU that still holds GPU buffers, beside 150 ms of the program's work, and another one begun meanwhile whose smallest part has room
        // only once those have gone: it waits for the first one to end, and is served as if alone. (none: one that may not go to the CPU, and fails for want
        // of memory. big: one chunk of it needs more than what is free. It begins 20 ms after the first one has asked the driver how much is
        // free, and so has gone to the CPU: beside another read, one short of memory doesn't go there. On a busy machine that may be as late as the end of
        // the program's work: such a round is made again, twice at the most)
        const Array &big = all[4];
        const Ptr second = out+2*256*256*256;
        int madeAgain = 0;
        standinPlace(1);
        for(const bool none : {true, false}) for(int i = 0, again = 0; i < 3; i++){
            const std::string name = std::string("a second read meanwhile")+(none ? ", which needs the GPU" : "")+": ";
            unsetenv("CPPZARR_GPU_LIMIT");
            gpuReleaseBuffers();
            room(2000*MiB);
            std::string e = besides(big, 128);
            StandinState s;
            standinState(&s, 0);
            const size_t held = s.libBytes;
            GpuZarrScratch with, *const lent = none ? &with : nullptr;
            // (alone, with as much free as the first read leaves it, and with what that holds taken: no room)
            gpuReleaseBuffers();
            room(held+2*MiB);
            std::memset((void*)(uintptr_t)second, 0, 2*128*128*128);
            e += besides(big, 128, lent, second);
            const std::vector<uint8_t> want((const uint8_t*)(uintptr_t)second, (const uint8_t*)(uintptr_t)second+2*128*128*128);
            check(std::count(want.begin(), want.end(), 0) < 100000, name+"alone: nothing read");
            gpuReleaseBuffers();
            room(2*MiB);
            const std::string short_ = besides(big, 128, none ? &with : nullptr, second);
            check(e.empty() && short_.empty() == !none, name+"alone: "+e+"; without the room: "+short_);
            gpuReleaseBuffers();
            room(2000*MiB);
            e = besides(big, 128);
            room(held+2*MiB);
            setenv("CPPZARR_GPU_LIMIT", "2", 1);
            std::memset((void*)(uintptr_t)second, 0, 2*128*128*128);
            std::string e2;
            double began = 0, ended = 0;
            size_t then = 0;
            standinState(&s, 1);
            const auto t = std::chrono::steady_clock::now();
            beside = true;
            std::thread other([&](){
                StandinState o;
                for(standinState(&o, 0); !o.counts[3] && msSince(t) < 1000; standinState(&o, 0)) usleep(1000);
                usleep(20000);
                standinState(&o, 0);
                then = o.libBytes; began = msSince(t); e2 = besides(big, 128, lent, second); ended = msSince(t);
            });
            const Step a = read(z, Zero, 256, 150);
            const double first = msSince(t);
            other.join();
            beside = false;
            const bool right = !std::memcmp((const void*)(uintptr_t)second, want.data(), want.size());
            std::printf("%sbegan at %.1f ms with %.0f MiB held by the first, ended at %.1f; the first at %.1f, %s\n", name.c_str(), began, (double)then/MiB, ended, first, a.own.c_str());
            if(e.empty() && a.err.empty() && e2.empty() && right && began >= 120 && again < 2){
                std::printf("%sonce more: too late for the program's work\n", name.c_str());
                again++;
                madeAgain++;
                i--;
                continue;
            }
            check(e.empty() && a.err.empty() && e2.empty() && right && a.line.find("batches: 0, ") != std::string::npos, name+e+a.err+e2+(right ? "" : " wrong values")+" "+a.line);
            check(then > held/2 && began < first, name+"began at "+num(began)+" ms, with "+std::to_string(then)+" bytes held, the first ended at "+num(first));
        }
        std::printf("a second read meanwhile: %d rounds made again\n", madeAgain);
    }
    else if(how == "vain"){
        // A question in vain beside 500 ms of the program's work: the wait for that work counts as lost only as far as the CPU would have decompressed
        // chunks beside it, and that is less than half of it here. (The first read of the process: a later one's forecast follows the times of those before it)
        setenv("CPPZARR_GPU_LIMIT", "2", 1);
        setenv("CPPZARR_GPU_PART_MB", "64", 1);
        ask("always");
        standinPlace(1);
        GpuZarrScratch::Lender l;
        l.lend = [](void*, const GpuZarrScratch::Need*, GpuZarrScratch::Piece*) -> uint64_t { return 0; };
        l.back = [](void*, uint64_t, uint64_t){};
        GpuZarrScratch lent;
        lent.lender = &l;
        room(20*MiB);
        const Step s = read(z, Zero, 256, 500, false, &lent);
        std::ifstream in(profilePath);
        const std::string line((std::istreambuf_iterator<char>(in)), {});
        const size_t at = line.find("after a wait of ");
        double wait = -1, busy = -1, lost = -1;
        if(at != std::string::npos) std::sscanf(line.c_str()+at, "after a wait of %lf ms (%lf forecast), %lf of it lost", &wait, &busy, &lost);
        std::printf("a question in vain after %.1f ms of waiting: %.1f of them lost, %s\n", wait, lost, s.would.c_str());
        check(s.err.empty() && s.would == "on the CPU" && wait > 400 && lost > 1 && lost < wait/2, "a question in vain: waited "+num(wait)+" ms, "+num(lost)+" of them lost; "+s.would+s.says+" "+s.err);
    }
    else if(how == "held"){
        // A read on the CPU that began with GPU buffers held, and 2 MiB free
        const Array &big = all[4];
        standinPlace(1);
        size_t held = 0;
        const auto prepare = [&](const size_t area){
            standinArea(0);
            unsetenv("CPPZARR_GPU_LIMIT");
            gpuReleaseBuffers();
            room(2000*MiB);
            standinArea(area);
            const std::string e = besides(big, 128);
            StandinState s;
            standinState(&s, 0);
            held = s.libBytes;
            check(e.empty() && held > 16*MiB, "buffers held: "+std::to_string(held)+" "+e);
            standinFree(2*MiB);
            setenv("CPPZARR_GPU_LIMIT", "2", 1);
        };
        const auto onCpu = [](const Step &s){ return s.err.empty() && s.line.find("batches: 0, ") != std::string::npos; };
        // With no work of the program's to wait for they go before the chunks are decompressed; beside such work once those are placed
        for(const double busy : {0., 150.}) for(int i = 0; i < 2; i++){
            prepare(0);
            const Step s = read(z, Zero, 256, busy);
            const size_t then = standinAtLaunch();
            const std::string name = "buffers held, beside "+num(busy)+" ms of work: ";
            std::printf("%s%zu bytes of %zu held as the chunks are placed\n", name.c_str(), then, held);
            check(onCpu(s) && (busy > 0 ? then > held/2 : then < MiB) && s.s.libBytes < MiB, name+std::to_string(then)+" of "+std::to_string(held)+" bytes held as the chunks are placed, "+
                  std::to_string(s.s.libBytes)+" after it; "+s.line+" "+s.err);
        }
        // Beside such work, just before that launch, the program asks for memory, for which the driver drops the kernels': no room for that but where the buffers go
        {
            static Ptr p = 0;
            static int r = -1;
            prepare(8*MiB);
            standinBefore(1, []{ standinProgram(1); r = cuMemAlloc_v2(&p, 10*MiB); standinProgram(0); });
            const Step s = read(z, Zero, 256, 150);
            long dropped = 0, refused = 0;
            standinAreaState(&dropped, &refused);
            std::printf("the kernels' memory dropped %ld times, %ld launches without room: %s\n", dropped, refused, s.err.empty() ? "read" : s.err.c_str());
            check(!r && dropped > 0 && refused > 0, "the kernels' memory was not dropped: "+std::to_string(dropped)+" times, "+std::to_string(refused)+" launches without room");
            check(onCpu(s) && s.s.libBytes < MiB, "the kernels' memory dropped meanwhile: "+s.line+" "+s.err);
            if(!r){ standinProgram(1); cuMemFree_v2(p); standinProgram(0); }
        }
        // An error in the first part, whose chunks cannot be placed: they go all the same, another slot's too (two reads at once leave those of two)
        prepare(0);
        unsetenv("CPPZARR_GPU_LIMIT");
        room(2000*MiB);
        beside = true;
        size_t kept = 0;
        for(const int ms : {30, 200, 1000}){
            if(kept > held+held/2) break;
            standinBusy(ms);
            std::string e;
            std::thread other([&](){ e = besides(big, 128); });
            const std::string mine = besides(big, 128);
            other.join();
            check(mine.empty() && e.empty(), "reads before: "+mine+e);
            StandinState s;
            standinState(&s, 0);
            kept = s.libBytes;
        }
        beside = false;
        standinFree(2*MiB);
        setenv("CPPZARR_GPU_LIMIT", "2", 1);
        standinFail(1, 0);
        const Step s = read(z, Zero, 256, 150);
        standinFail(0, 0);
        check(kept > held+held/2 && !s.err.empty() && s.err.find("memory") == std::string::npos && s.s.libBytes < MiB, "an error in the first part: "+std::to_string(s.s.libBytes)+" bytes of GPU buffers left of "+
              std::to_string(kept)+"; "+s.err);
        std::printf("an error in the first part, %zu bytes left of %zu: %s\n", s.s.libBytes, kept, s.err.c_str());
        // The same beside another call, held just before its own launch until the read has failed: the buffers of idle slots stay then, so the read's own
        // have to go by themselves: the other call frees them as it ends. Left then: its own
        {
            static const Array* other = nullptr;
            static std::thread call;
            static std::string e;
            static std::atomic<bool> there{false}, failed{false};
            static bool freed = false;
            static size_t during = 0;
            other = &big;
            prepare(0);
            const size_t one = held;
            unsetenv("CPPZARR_GPU_LIMIT");
            // (the other call's slot, with buffers as large as the first one's)
            room(2000*MiB);
            standinBusy(1000);
            beside = true;
            std::string x;
            std::thread second([&](){ x = besides(big, 128); });
            const std::string mine = besides(big, 128);
            second.join();
            beside = false;
            check(mine.empty() && x.empty(), "reads before: "+mine+x);
            StandinState two, after;
            standinState(&two, 0);
            standinFree(2*MiB);
            setenv("CPPZARR_GPU_LIMIT", "2", 1);
            beside = true;
            standinBefore(1, []{
                unsetenv("CPPZARR_GPU_LIMIT");
                standinBefore(1, []{ there = true; for(int i = 0; i < 10000 && !failed; i++) usleep(1000); freed = failed; StandinState s; standinState(&s, 0); during = s.libBytes; });
                call = std::thread([]{ e = besides(*other, 128); });
                for(int i = 0; i < 10000 && !there; i++) usleep(1000);
                standinFail(1, 0);
            });
            const Step f = read(z, Zero, 256, 150);
            standinFail(0, 0);
            failed = true;
            if(call.joinable()) call.join();
            standinState(&after, 0);
            beside = false;
            std::printf("an error beside another call (%s): %zu bytes left of %zu, %zu before the other call's launch, one call's %zu; %s; %s\n", freed ? "held until then" : "not held", after.libBytes, two.libBytes, during, one, f.err.c_str(), e.c_str());
            check(freed && e.empty() && !f.err.empty() && two.libBytes > one+one/2 && during == two.libBytes && after.libBytes < one+one/2, "an error beside another call: "+std::to_string(during)+" bytes of GPU buffers while it runs, "+std::to_string(after.libBytes)+" bytes of GPU buffers left of "+std::to_string(two.libBytes)+", one call's "+std::to_string(one)+"; "+f.err+"; "+e);
        }
    }
    else if(how == "cpu"){
        // On the CPU, which takes longer than the program's work: that is still busy at the question, and over once the chunks are decompressed
        setenv("CPPZARR_GPU_LIMIT", "2", 1);
        room(20*MiB);
        int untimed = 0;   // (the first of them that finds the work busy)
        for(int i = 0; i < 8; i++){
            const Step s = read(z, Zero, 256, 10);
            check(s.err.empty() && s.line.find("batches: 0, ") != std::string::npos, "on the CPU: "+s.line+" "+s.err);
            untimed += s.says.find("not timed yet") != std::string::npos;
            check(untimed < 2 && !s.says.empty(), "beside 10 ms of the program's work, read "+std::to_string(i)+": "+s.says);
            check(s.told > 0 && s.busy >= 0 && s.busy < s.told, "told of itself, read "+std::to_string(i)+": "+num(s.told)+", the program's work "+num(s.busy)+", the question at "+num(s.before));
        }
    }
    else if(how.find("crew") == 0){
        // One chunk of 128^3 on the CPU, with one thread, with 8 and with 16: the forecast is shorter where threads share the chunk, and only there, and
        // 16 are told as the 8 that its work is for. turns: 8 chunks of 160^3 and 4 threads, a chunk for each, but behind their stored bytes
        // (more than 48 MB of the 64 MiB that a slot pins at the least) only one has room at once: every turn's is shared
        setenv("CPPZARR_GPU_LIMIT", "2", 1);
        turns = how.find("turns") != std::string::npos;
        const Array &a = all[turns ? 8 : how[4] == 'f' ? 7 : 4];
        cpus = std::atoi(how.c_str()+how.find_first_of("0123456789"));
        if(turns) setenv("CPPZARR_GPU_PART_MB", "64", 1);
        if(turns) setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
        room(2*MiB);
        const Step s = read(a, Zero, turns ? 320 : 128);
        check(s.err.empty() && s.forecast > 0 && s.line.find("batches: 0, ") != std::string::npos, how+", a forecast on the CPU: "+s.line+s.says+" "+s.err);
        std::printf("forecast %.3f\n", s.forecast-s.before);
        if(turns){
            const double blocks = blocksOf(a);
            check(blocks > 1 && (cpusHere() < 4 || s.pieces == 8*blocks), how+": "+num(s.pieces)+" pieces told, a chunk has "+num(blocks));
            std::printf("8 chunks of 160^3, one a turn, 4 threads: %.0f pieces told, %.0f a chunk\n", s.pieces, blocks);
        }
    }
    else{
        // One part or several, both on the CPU: the forecast is of the whole read either way
        setenv("CPPZARR_GPU_LIMIT", "2", 1);
        if(how == "parts") setenv("CPPZARR_GPU_PART_MB", "4", 1);
        if(how == "parts") setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
        room((how == "parts" ? 8 : 14)*MiB);
        const Step s = read(z, Zero, 256);
        check(s.err.empty() && s.forecast > 0 && s.line.find("batches: 0, ") != std::string::npos, "a forecast on the CPU: "+s.line+s.says+" "+s.err);
        // (less what came before the question, which was timed and not forecast: on a busy machine that is long in one process and short in the next)
        std::printf("forecast %.3f\n", s.forecast-s.before);
        std::printf("the read %s: forecast %.3f ms, %.3f of them before the question (which this run took); told %.3f\n", how.c_str(), s.forecast, s.before, s.told);
        std::printf("the read %s: lent %.3f ms, %.3f of them before the question\n", how.c_str(), s.lent, s.before);
        // (the first of its codec to ask, on an empty stream, so from the prices alone, those of a card with this driver's numbers: the same in every run, busy or not. The loan itself is
        // told no time: with the 2.898 ms of the forecast's own number for that card it would be so much more)
        if(how == "whole") check(std::fabs(s.lent-s.before-4.184) < 0.3, "the read in lent memory is told "+num(s.lent-s.before)+" ms from the question on, by the prices alone 4.184");
        // (of all its chunks, by their headers; in several parts by the first one's share of the stored bytes)
        double frames = 0;
        for(int i = 0; i < 64; i++){
            std::ifstream c(z.path+"/"+std::to_string(i%4)+"/"+std::to_string(i/4%4)+"/"+std::to_string(i/16), std::ios::binary);
            uint8_t h[16] = {};
            uint32_t bytes = 0, block = 0;
            c.read((char*)h, 16);
            std::memcpy(&bytes, h+4, 4);
            std::memcpy(&block, h+8, 4);
            check(c.good() && bytes == 2*64*64*64 && block && (h[2] & 7) == 1, "a chunk's header");
            frames += block ? std::ceil((double)bytes/block) : 0;
        }
        const double all = 2*256*256*256, off = how == "parts" ? 0.05 : 1e-9;
        check(std::fabs(s.decoded/all-1) < off && std::fabs(s.after/all-1) < off && std::fabs(s.frames/frames-1) < off, how+": "+num(s.decoded)+" bytes decoded, "+num(s.after)+" unshuffled, "+num(s.frames)+" frames; by the chunks "+num(all)+" and "+num(frames));
    }
    check(standinAttributes() == made, how+": its first question asked the driver about the device "+std::to_string(standinAttributes()-made)+" times");
    return failed ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string second = argc > 2 ? argv[2] : "";
    const bool isLong = longForm(), isFresh = !second.empty();
    if(second == "long"){ std::printf("every case: CPPZARR_TEST_LONG=1\n"); return 2; }
    const std::string dir = argv[1];
    std::vector<Array> all{{dir+"/ask_z64.zarr", "zstd", 64, 0, 256, {}}, {dir+"/ask_shard.zarr", "zstd", 64, 128, 256, {}}, {dir+"/ask_z32.zarr", "zstd", 32, 0, 256, {}}, {dir+"/ask_l64.zarr", "lz4", 64, 0, 256, {}},
                           {dir+"/ask_big.zarr", "zstd", 128, 0, 256, {}}, {dir+"/ask_half.zarr", "zstd", 64, 0, 256, {}, true}, {dir+"/ask_wide.zarr", "zstd", 64, 0, 320, {}}, {dir+"/ask_few.zarr", "zstd", 128, 0, 128, {}, false, true}, {dir+"/ask_turns.zarr", "zstd", 160, 0, 320, {}, false, false, true}};
    if(!isFresh) for(Array &a : all) write(a);
    // (the profile's line of each read, which goes to stderr, in a file)
    setenv("CPPZARR_GPU_PROFILE", "1", 1);
    profilePath = dir+"/ask_profile"+(isFresh ? "_"+second : "")+".txt";
    profileFd = open(profilePath.c_str(), O_CREAT | O_TRUNC | O_RDWR | O_APPEND, 0600);
    if(profileFd < 0) return 2;
    const int errWas = dup(2);
    dup2(profileFd, 2);
    cuCtxSetCurrent((void*)(uintptr_t)0xC0);
    standinProgram(1);
    standinFree(size_t(8) << 30);
    cuMemAlloc_v2(&out, 2*320*320*320+4096);
    standinProgram(0);
    standinLend(out, 2*320*320*320+4096);
    standinPlace(1);
    standinLag(1);
    if(isFresh){
        const int r = fresh(second, all);
        std::fflush(stdout);
        return r;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto took = [&](const char* const what){ std::printf("(%s: %.1f s)\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()); std::fflush(stdout); };
    double whole = 0, inParts = 0;
    int madeAgain = -1;   // (of the scene "two": -1, it did not say)
    for(const char* const how : {"start", "two", "held", "vain", "cpu", "ahead", "whole", "parts"}){
        FILE* const p = popen(("'"+std::string(argv[0])+"' '"+dir+"' "+how+" 2>&1").c_str(), "r");
        char l[600];
        while(p && std::fgets(l, sizeof(l), p)){
            if(std::sscanf(l, "forecast %lf", how[0] == 'w' ? &whole : &inParts) != 1) std::printf("%s", l);
            std::sscanf(l, "a second read meanwhile: %d rounds made again", &madeAgain);
        }
        check(p && !pclose(p), std::string("in a context without a past: ")+how);
    }
    std::printf("forecast %.3f ms from the question on in one part, %.3f in several\n", whole, inParts);
    check(whole > 0 && inParts > 0.6*whole && inParts < 2.5*whole, "the forecast of a read in several parts: "+num(inParts)+" ms, in one "+num(whole));
    {
        cpu_set_t may;
        CPU_ZERO(&may);
        const int there = sched_getaffinity(0, sizeof(may), &may) ? 1 : CPU_COUNT(&may);
        double told[6] = {};
        const char* const hows[6] = {"crewshared1", "crewshared8", "crewfew1", "crewfew8", "crewshared16", "crewturns4"};
        for(int i = 0; i < 6; i++){
            FILE* const p = popen(("'"+std::string(argv[0])+"' '"+dir+"' "+hows[i]+" 2>&1").c_str(), "r");
            char l[600];
            while(p && std::fgets(l, sizeof(l), p)) if(std::sscanf(l, "forecast %lf", &told[i]) != 1) std::printf("%s", l);
            check(p && !pclose(p), std::string("in a context without a past: ")+hows[i]);
        }
        std::printf("one chunk of 128^3 on %d CPUs: forecast %.3f ms with 1 thread, %.3f with 8; stored in less than a twelfth %.3f and %.3f\n", there, told[0], told[1], told[2], told[3]);
        check(told[0] > 0 && (there < 4 || told[1] < 0.7*told[0]) && told[1] < 1.02*told[0], "a chunk that threads share: "+num(told[0])+" ms with 1 thread, "+num(told[1])+" with 8");
        check(told[1] > 0 && std::fabs(told[4]/told[1]-1) < 0.02, "a chunk whose work is for 8 threads: "+num(told[1])+" ms with 8, "+num(told[4])+" with 16");
        check(told[2] > 0 && std::fabs(told[3]/told[2]-1) < 0.02, "a chunk that is one thread's: "+num(told[2])+" ms with 1 thread, "+num(told[3])+" with 8");
    }
    took("without a past");
    const Array &z = all[0], &shard = all[1], &z32 = all[2], &l64 = all[3];
    ask(nullptr);
    for(const Array &a : all){ if(&a >= &all[4]) continue; const Step s = read(a, {0, 0, 0}, 128, 0, true); check(s.err.empty() && s.values, "warm-up: "+s.err); }

    // 1. What reads say. (The GPU's work takes no time: the prices are a real card's)
    standinPlace(0);
    gpuReleaseBuffers();
    room(60*MiB);
    ask("never");
    // (by counted time: on a busy machine the 40 ms can be over before the read first looks at the stream, and then it rightly notes nothing)
    standinClock(10000);
    standinSteps(0, 0.1);
    Step s = read(z, {0, 0, 0}, 256, 40);
    standinSteps(0, 0);
    standinClock(1);
    check(s.err.empty() && s.says.empty() && s.told < 0, "never says nothing: "+s.says);
    ask("forecast");
    // (the program's stream still busy at the question: for how long the read before it noted, though it put none)
    s = read(z, {0, 0, 0}, 256, 300);
    check(s.says.find("not timed yet") == std::string::npos && !s.says.empty(), "a read with the switch at never notes the program's work: "+s.says);
    // (in rounds that take longer than the part whole; with room for most of it a round more or less is worth no question)
    gpuReleaseBuffers();
    room(14*MiB);
    std::vector<std::string> said;
    for(int i = 0; i < 4; i++){ s = read(z, {0, 0, 0}, 256); said.push_back(s.says); check(s.told > 0 && s.before > 0 && s.before < s.told && s.busy == 0, "a read tells its time: "+num(s.told)+", "+num(s.before)); }
    int rounds = 0, mib = 0;
    std::sscanf(said.back().c_str(), " | would ask: %d round", &rounds);
    std::sscanf(said.back().substr(std::min(said.back().size(), said.back().find(", ")+2)).c_str(), "%d MiB", &mib);
    check(rounds == 1 && mib > 50 && mib < 300, "rounds in 14 MiB would ask for the whole part's memory: "+said.back());
    std::printf("in 14 MiB:%s\n", said.back().c_str());
    for(const int mib : {24, 40, 60, 90}){ gpuReleaseBuffers(); room((size_t)mib*MiB); for(int i = 0; i < 3; i++) s = read(z, {0, 0, 0}, 256); std::printf("in %d MiB:%s\n", mib, s.says.c_str()); }
    gpuReleaseBuffers();
    room(60*MiB);
    s = read(z32, {0, 0, 0}, 256); check(s.says == " | asks nobody: no forecast for its chunks" && s.told < 0, "chunks of 32^3: "+s.says);
    gpuReleaseBuffers();
    room(40*MiB);
    s = read(l64, {0, 0, 0}, 256); check(s.says == " | asks nobody: no forecast for its chunks" && s.told < 0, "lz4: "+s.says);
    std::printf("lz4:%s\n", s.says.c_str());
    ask("always");
    s = read(z, {0, 0, 0}, 256); check(s.says.find(" | would ask: 1 round, ") == 0, "always: "+s.says);
    gpuReleaseBuffers();
    room(40*MiB);
    s = read(l64, {0, 0, 0}, 256); check(s.says.find(" | would ask: 1 round, ") == 0, "always, lz4: "+s.says);
    ask("forecast");
    room(2000*MiB);
    s = read(z, {0, 0, 0}, 256); s = read(z, {0, 0, 0}, 256); check(s.told < 0, "a read with room tells nothing: "+s.says);

    // (what a read says that it would do without lent memory is what it does, at every amount of free memory: the lender's answer goes by it. Chunks of
    // 0.5, 1, 4, 8 and 32 MiB, and lz4's; with CPPZARR_GPU_STRICT=1, where it never goes to the CPU, too. In the last 2 MiB below the edges the plan and the limit
    // must agree. And a read that smaller parts serve does not go to the CPU, also with small buffers of two slots there, whose pages it gets back.
    // from, to, step: half MiB; and every half MiB within 3 MiB of where either read changes its way)
    {
        Array mib1{dir+"/ask_c80.zarr", "zstd", 80, 0, 240, {}}, mib8{dir+"/ask_c160.zarr", "zstd", 160, 0, 320, {}}, mib32{dir+"/ask_c256.zarr", "zstd", 256, 0, 320, {}};
        for(Array* const a : {&mib1, &mib8, &mib32}) if(isLong || a == &mib32) write(*a);
        struct Sweep { const Array* a; Vec at; uint64_t n; int from, to, step; bool small = false; };
        const std::vector<Sweep> sweeps{{&z, {0, 0, 0}, 256, 4, 60, 4}, {&mib1, {0, 0, 0}, 240, 4, 60, 4}, {&all[4], {0, 0, 0}, 256, 20, 80, 4}, {&mib8, {0, 0, 0}, 320, 40, 112, 8},
                                        {&mib32, {0, 0, 100}, 200, 148, 292, 8}, {&l64, {0, 0, 0}, 256, 4, 40, 4}, {&z, {0, 0, 0}, 256, 4, 52, 4, true}, {&l64, {0, 0, 0}, 256, 4, 52, 4, true}};
        ask("always");
        standinPlace(1);
        size_t leftBuffers = 0;
        for(const Sweep &w : sweeps){
            // (the short form: chunks of 0.5, 4 and 32 MiB and lz4's, and small buffers there with lz4's alone)
            if(!isLong && (w.a == &mib1 || w.a == &mib8 || (w.small && w.a == &z))) continue;
            struct Kind { std::string wrong; int others = 0, left = 0, broken = 0, unshared = 0, close = 0, cautious = 0, gpu = 0, cpu = 0; std::map<int, std::string> ways; } kinds[2];   // (as shipped, strict)
            const std::string base = w.a->path.substr(dir.size()+1)+(w.small ? ", small buffers there" : "");
            // (of 256^3 only one chunk has room at once behind the stored bytes of both: each is a turn of its own, whose blocks the two threads share)
            turns = w.a == &mib32;
            const double blocks = turns ? 2*blocksOf(*w.a) : 0;
            const auto once = [&](const int half){
                gpuReleaseBuffers();
                if(w.small){
                    // (two slots' buffers of at most 1 MiB each, which count as small: parts of one chunk)
                    room(2000*MiB);
                    setenv("CPPZARR_GPU_PART_MB", "0.1", 1);
                    setenv("CPPZARR_GPU_PART_MAX_MB", "0.1", 1);
                    s = read(l64, {0, 0, 0}, 128);
                    unsetenv("CPPZARR_GPU_PART_MB");
                    unsetenv("CPPZARR_GPU_PART_MAX_MB");
                    leftBuffers = std::max(leftBuffers, (size_t)s.s.libBuffers);
                    check(s.err.empty() && s.s.libBytes && s.s.libBytes <= (size_t)s.s.libBuffers*MiB, "small buffers left: "+std::to_string(s.s.libBytes)+" bytes "+s.err);
                }
                room((size_t)half*MiB/2);
                s = read(*w.a, w.at, w.n, 0, true);
            };
            std::vector<int> onCpu;
            const auto look = [&](const int half, const bool strict){
                Kind &k = kinds[strict];
                if(k.ways.count(half)) return;
                const std::string at = " in "+num(half/2.0)+" MiB: ";
                if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
                once(half);
                if(strict) unsetenv("CPPZARR_GPU_STRICT");
                const std::string said = s.would.empty() ? "says nothing" : s.would;
                k.ways[half] = said+(said == s.did ? "" : " ("+s.did+")");
                if(s.err.empty() ? !s.values : !strict || s.err.find("Not enough GPU memory") == std::string::npos) if(k.broken++ < 3) k.wrong += at+(s.err.empty() ? "other values" : s.err);
                // (strict: said to fail, and served after all, where only the page of the small buffers has no room: the lender is asked in vain, no
                // read is lost. Not strict, chunks of less than 1 MiB: at that page the driver is asked, and where it refuses, the read goes to the CPU rather
                // than on in parts of one chunk)
                const bool same = s.would.empty() || (s.would == s.did && !s.otherwise);
                if(!same && strict && s.would == "failing" && s.err.empty()) k.cautious++;
                else if(!same && !strict && w.a->chunk == 64 && s.would == "in smaller parts" && s.did == "on the CPU") k.close++;
                else if(!same && k.others++ < 4) k.wrong += at+s.would+", but went "+s.did;
                (s.did == "failing" || s.did == "on the CPU" ? k.cpu : k.gpu)++;
                if(s.did != "on the CPU" || s.would != s.did) return;
                if(turns && s.pieces != blocks && cpusHere() >= 2 && k.unshared++ < 3) k.wrong += at+num(s.pieces)+" pieces told";
                onCpu.push_back(half);
            };
            for(int half = w.from; half <= w.to; half += w.step) for(const bool strict : {true, false}) look(half, strict);
            std::vector<int> edges;
            for(const Kind &k : kinds) for(auto i = k.ways.begin(); std::next(i) != k.ways.end(); ++i) if(i->second != std::next(i)->second) edges.push_back(i->first);
            for(const int e : edges) for(int half = std::max(w.from, e-6); half <= std::min(w.to, e+w.step+6); half++) for(const bool strict : {true, false}) look(half, strict);
            // (the reads that went to the CPU, each from the same state, as they go in smaller parts alone. After all the others: one that fails so was not known to, and the next ones of its size then say that
            // they fail, until one was served, which the last read here is)
            for(const int half : onCpu){
                setenv("CPPZARR_GPU_ROUNDS", "0", 1);
                setenv("CPPZARR_GPU_LIMIT", "0", 1);
                once(half);
                unsetenv("CPPZARR_GPU_ROUNDS");
                unsetenv("CPPZARR_GPU_LIMIT");
                Kind &k = kinds[false];
                if(s.did != "failing" && k.left++ < 3) k.wrong += " (alone in "+num(half/2.0)+" MiB: "+s.did+")";
            }
            gpuReleaseBuffers();
            room(2000*MiB);
            s = read(*w.a, w.at, w.n, 0, true);
            check(s.err.empty() && s.values, base+", with room: "+s.err);
            for(const bool strict : {true, false}){
                const Kind &k = kinds[strict];
                const std::string name = base+(strict ? ", strict" : "");
                std::string ways, was;
                for(const auto &i : k.ways){
                    if(i.second != was) ways += (ways.empty() ? "" : "; ")+num(i.first/2.0)+": "+i.second;
                    was = i.second;
                }
                std::printf("%s: %s | %zu reads%s\n", name.c_str(), ways.c_str(), k.ways.size(), k.close+k.cautious ? (", "+std::to_string(k.close+k.cautious)+" at the small buffers' page").c_str() : "");
                check(!k.broken, name+": "+std::to_string(k.broken)+" reads failed or gave other values:"+k.wrong);
                check(k.close <= (w.a == &l64 ? 5 : 4), name+": "+std::to_string(k.close)+" reads said smaller parts and went to the CPU, more than a page's worth");
                check(w.small || k.cautious <= 4, name+": "+std::to_string(k.cautious)+" reads said that they fail and were served, more than a page's worth");
                check(!k.others, name+": "+std::to_string(k.others)+" reads went another way than they had said:"+k.wrong);
                check(!k.unshared && (!turns || blocks > 2), name+": "+std::to_string(k.unshared)+" reads on the CPU were not told of the "+num(blocks)+" blocks that threads share there:"+k.wrong);
                check(!k.left, name+": "+std::to_string(k.left)+" reads went to the CPU that smaller parts would have served:"+k.wrong);
                check((w.small || k.cpu >= 2) && k.gpu >= 3, name+": reads on both sides of the edge, "+std::to_string(k.cpu)+" and "+std::to_string(k.gpu));
            }
        }
        turns = false;
        ask("forecast");
        standinPlace(0);
        std::printf("small buffers there: %zu\n", leftBuffers);
        check(leftBuffers >= 6, "the buffers of two slots: "+std::to_string(leftBuffers));
        took("the way said and gone");
    }

    // (whether it was short of memory: how much it wanted and there was, as the test made it; with kept buffers that hold it all, not asked; a read that fails too,
    // on any thread, and one that uses lent memory)
    {
        const auto line = [&](const Step &r, const std::string &how){ return r.line.find(how) != std::string::npos; };
        for(const char* const how : {"forecast", "never"}){
            ask(how);
            gpuReleaseBuffers();
            room(2000*MiB);
            s = read(z, {0, 0, 0}, 256);
            int wants = 0;
            std::sscanf(s.line.c_str(), "short: no (wants %d MiB, 2000 MiB free)", &wants);
            check(wants > 100 && wants < 400, "with room: "+s.line);
            s = read(z, {0, 0, 0}, 256); check(line(s, "short: no (not asked), borrowed: no, "), "with buffers kept: "+s.line);
            // (short of a little, too: in rounds, or whole with nvCOMP's memory by the count)
            for(const int mib : {60, wants-10}){
                gpuReleaseBuffers();
                room((size_t)mib*MiB);
                s = read(z, {0, 0, 0}, 256);
                int says = 0, counted = 0, there = 0;
                check(std::sscanf(s.line.c_str(), "short: yes (wants %d MiB, %d counted, %d MiB free)", &says, &counted, &there) == 3 && says == wants && counted > 0 && counted < wants && there <= mib && there >= mib-4, "short of memory, "+std::to_string(mib)+" MiB: "+s.line);
            }
            // (the context is there, and what its first question made: no later read asks the driver about the device)
            const long about = standinAttributes();
            int questions = 0;
            for(int i = 0; i < 100; i++){
                if(i%2) gpuReleaseBuffers();
                room((size_t)(i%4 < 2 ? 60 : 4)*MiB);
                s = read(z, {0, 0, 0}, i%3 ? 256 : 128);
                questions += line(s, "short: yes (wants ");
                check(s.err.empty(), "a read of 100: "+s.err);
            }
            check(about > 0 && questions >= 30 && standinAttributes() == about, "the driver asked about the device "+std::to_string(standinAttributes()-about)+" times more in 100 reads, "+std::to_string(questions)+" of them short, and "+std::to_string(about)+" times before");
            uint16_t here[8];
            s = read(z, {0, 0, 0}, 256, 0, false, nullptr, here); check(!s.err.empty() && line(s, "short: no (not asked), borrowed: no, batches: 0, "), "a read that fails at once: "+s.line);
            gpuReleaseBuffers();
            room(4*MiB);
            s = read(z, {0, 0, 0}, 256); check(s.err.empty() && line(s, "short: yes (wants ") && line(s, "batches: 0, "), "a read that goes to the CPU for want of memory: "+s.line+" "+s.err);
            setenv("CPPZARR_GPU_STRICT", "1", 1);
            gpuReleaseBuffers();
            room(4*MiB);
            s = read(z, {0, 0, 0}, 256); check(!s.err.empty() && line(s, "short: yes (wants "), "a read that fails for want of memory: "+s.line+" "+s.err);
            unsetenv("CPPZARR_GPU_STRICT");
            room(60*MiB);
            std::thread([&](){ cuCtxSetCurrent((void*)(uintptr_t)0xC0); s = read(z, {0, 0, 0}, 128); }).join();
            check(s.err.empty(), "on another thread: "+s.err);
        }
        room(2000*MiB);
        Ptr block = 0;
        standinProgram(1);
        cuMemAlloc_v2(&block, 600*MiB);
        standinProgram(0);
        standinLend(block, 600*MiB);
        GpuZarrScratch lent;
        lent.base = (void*)(uintptr_t)block;
        lent.bytes = 600*MiB;
        standinPlace(1); s = read(z, {0, 0, 0}, 256, 0, true, &lent); standinPlace(0); check(s.err.empty() && s.values && line(s, ", borrowed: yes, "), "in lent memory: "+s.line+" "+s.err);
        ask("forecast");
        gpuReleaseBuffers();
    }

    took("what they say");

    // (several parts, a later one with a chunk that needs more room than all of the first: no block that the first could ask for
    // holds that chunk, so nobody is asked)
    {
        ask("always");
        setenv("CPPZARR_GPU_PART_MB", "0.6", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "0.6", 1);
        const auto asks = [&](const Array* const then){
            gpuReleaseBuffers();
            room(4*MiB);
            s = read(z, {0, 0, 0}, 256, 0, false, nullptr, nullptr, then);
            int rounds = 0, mib = 0;
            std::sscanf(s.says.c_str(), " | would ask: %d round", &rounds);
            std::sscanf(s.says.substr(std::min(s.says.size(), s.says.find(", ")+2)).c_str(), "%d MiB", &mib);
            check(s.err.empty() && (then ? s.says.find(" | asks nobody: no way in lent memory") == 0 : rounds && mib), "several parts: "+s.says+" "+s.line+" "+s.err);
            return mib;
        };
        const int alone = asks(nullptr);
        asks(&all[4]);
        std::printf("parts of 0.6 MB: %d MiB\n", alone);
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
        ask("forecast");
        gpuReleaseBuffers();
    }
    // (Beside another call; and after one that waited for memory, before which this one had to wait at its entry. Nothing here goes by the time things take: the
    // first call stands at its last file, with buffers of its parts before, until the test lets it go on)
    {
        const Array &half = all[5], &big = all[4];
        const auto until = [](const std::function<bool()> &f){ for(int ms = 0; ms < 60000 && !f(); ms++) usleep(1000); return f(); };
        const auto parts = [](const char* const mb){ setenv("CPPZARR_GPU_PART_MB", mb, 1); setenv("CPPZARR_GPU_PART_MAX_MB", mb, 1); };
        struct stat of;
        check(!stat((z.path+"/3/3/3").c_str(), &of), "the last file");
        doorFile = of.st_ino;
        StandinState d;
        for(const bool waits : {false, true}){
            bool early = true;
            for(int left = 9; early && left >= 0; left--){
                gpuReleaseBuffers();
                room(400*MiB);
                beside = true;
                stand[0] = stand[1] = 0;
                closed[0] = true;
                parts("3");
                setenv("CPPZARR_GPU_LIMIT", "0", 1);
                std::string e1, e2;
                std::thread first([&](){ e1 = besides(z, 256); });
                check(until([&](){ return stand[0] > 0; }), "the first call did not come to its last file");
                early = false;
                if(!waits){
                    unsetenv("CPPZARR_GPU_LIMIT");
                    parts("64");
                    standinFree(14*MiB);
                    // (it waits for the first one to end, which it never does here, as long as this says)
                    setenv("CPPZARR_GPU_TIMEOUT", "2", 1);
                    s = read(half, {0, 0, 0}, 256);
                    unsetenv("CPPZARR_GPU_TIMEOUT");
                    closed[0] = false;
                    first.join();
                }
                else{
                    // (the second finds no memory at all, and waits until it is alone)
                    standinFree(0);
                    standinState(&d, 0);
                    const long asked = d.counts[3];
                    std::thread second([&](){ e2 = besides(half, 128); });
                    check(until([&](){ standinState(&d, 0); return d.counts[3] > asked; }), "the second call did not look for memory");
                    usleep(50000);
                    parts("64");
                    closed[1] = true;
                    const long looks = standinLooks();
                    std::thread lets([&](){
                        until([&](){ return standinLooks() > looks; });
                        usleep(50000);
                        // (it did not wait at its entry, as the second was not that far: once more)
                        early = stand[1] > 0;
                        closed[0] = false;
                        first.join();
                        second.join();
                        // (what the others said is not looked at)
                        if(ftruncate(profileFd, 0)) std::exit(9);
                        lseek(profileFd, 0, SEEK_SET);
                        standinFree(30*MiB);
                        closed[1] = false;
                    });
                    s = read(big, {0, 0, 0}, 256);
                    lets.join();
                    // (on a busy machine the others may also be gone before it comes to wait for them)
                    early = early || s.says.find("it waited for another call") == std::string::npos;
                }
                beside = false;
                unsetenv("CPPZARR_GPU_LIMIT");
                unsetenv("CPPZARR_GPU_PART_MB");
                unsetenv("CPPZARR_GPU_PART_MAX_MB");
                check(s.err.empty() && e1.empty() && e2.empty(), "reads beside each other: "+s.err+" "+e1+" "+e2);
            }
            std::printf("%s another call%s:%s %s\n", waits ? "after waiting for" : "beside", early ? " (it never waited)" : "", s.says.c_str(), s.line.c_str());
            check(!early && s.says.find(waits ? " | asks nobody: it waited for another call" : " | asks nobody: another call is under way") == 0, std::string(waits ? "after a read that waited: " : "beside another read: ")+s.says+" "+s.line);
        }
    }
    // (as many batches told as the read then makes: whole chunks, those of 4 MiB larger than half a part or half a round)
    {
        setenv("CPPZARR_GPU_LIMIT", "0", 1);
        int seen[2] = {0, 0};
        for(const Array* a : std::vector<const Array*>{&z, &all[4]}) for(const char* const partMB : {"64", "8", "3"}) for(const int mib : {10, 14, 20, 30, 46}){
            setenv("CPPZARR_GPU_PART_MB", partMB, 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", partMB, 1);
            gpuReleaseBuffers();
            room((size_t)mib*MiB);
            s = read(*a, {0, 0, 0}, 256);
            std::printf("chunks of %d^3, parts of %s MB, %d MiB: %s, %ld batches told, %ld made\n", (int)a->chunk, partMB, mib, s.own.c_str(), s.batches, s.s.counts[4]);
            if(s.own.empty()) continue;
            seen[s.own == "in rounds"]++;
            // (never more than it makes, and one fewer a later part at the most, but where later rounds are fewer than the first part's; one part: exactly)
            check(s.batches <= s.s.counts[4] && (partMB[0] != '6' || s.batches == s.s.counts[4]) && s.s.counts[4]-s.batches <= std::max(1L, 2*s.batches), "batches of chunks of "+std::to_string(a->chunk)+"^3 in parts of "+partMB+" MB, "+std::to_string(mib)+" MiB: "+s.own+", told "+std::to_string(s.batches)+", made "+std::to_string(s.s.counts[4]));
        }
        check(seen[1], "none of them in rounds");
        std::printf("%d in rounds, %d another way\n", seen[1], seen[0]);
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
        unsetenv("CPPZARR_GPU_LIMIT");
    }
    // (in lent memory: at the least as many batches told as are then made there)
    {
        ask("always");
        struct Pool { Ptr at; uint64_t most, given; } pool{0, 0, 0};
        standinFree(size_t(4) << 30);
        standinProgram(1);
        check(!cuMemAlloc_v2(&pool.at, 200*MiB), "memory to lend");
        standinProgram(0);
        int several = 0, borrowed = 0;
        for(const Array* a : std::vector<const Array*>{&z, &all[4], &all[5]}) for(const char* const partMB : {"64", "8", "3"}) for(const int most : {12, 16, 24, 40, 100}){
            setenv("CPPZARR_GPU_PART_MB", partMB, 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", partMB, 1);
            gpuReleaseBuffers();
            room(4*MiB);
            pool.most = (uint64_t)most*MiB;
            pool.given = 0;
            GpuZarrScratch::Lender l;
            l.arg = &pool;
            l.when = GpuZarrScratch::AskAlways;
            l.lend = [](void* p, const GpuZarrScratch::Need* n, GpuZarrScratch::Piece* to) -> uint64_t {
                Pool &q = *static_cast<Pool*>(p);
                for(uint64_t i = 0; i < n->count; i++) if(n->offers[i].bytes <= q.most && n->offers[i].pieces == 1){
                    q.given = i+1;
                    to[0] = {(void*)(uintptr_t)q.at, n->offers[i].bytes};
                    standinLend(q.at, n->offers[i].bytes);
                    return i+1;
                }
                return 0;
            };
            l.back = [](void* p, uint64_t, uint64_t){ standinTake(static_cast<Pool*>(p)->at); };
            GpuZarrScratch lent;
            lent.lender = &l;
            s = read(*a, {0, 0, 0}, 256, 0, false, &lent);
            // (lent nothing, a read whose caller always lends fails where its own memory has no room for a chunk)
            check(s.err.empty() || !pool.given, "a read in lent memory: "+s.err);
            // (one number for each offer)
            std::istringstream list(s.says.substr(std::min(s.says.size(), s.says.find("by offer:")+9)));
            long told = -1;
            for(uint64_t i = 0; i < pool.given && s.says.find("by offer:") != std::string::npos; i++) if(!(list >> told)) told = -1;
            std::printf("chunks of %d^3%s, parts of %s MB, up to %d MiB lent: way %d of those asked for,%s, %ld made\n", (int)a->chunk, a->half ? ", half noise" : "", partMB, most, (int)pool.given, s.says.c_str(), (long)l.batches);
            if(l.state != GpuZarrScratch::Used && pool.given) std::printf("  state %d, reason %d\n", (int)l.state, (int)l.reason);
            if(l.state != GpuZarrScratch::Used || !pool.given) continue;
            borrowed++;
            several += partMB[0] != '6' && pool.given > 1;
            check(told >= (long)l.batches && told <= 3*(long)l.batches+1, "batches in lent memory, parts of "+std::string(partMB)+" MB, "+std::to_string(most)+" MiB: told "+std::to_string(told)+", made "+std::to_string(l.batches));
        }
        std::printf("%d reads in lent memory compared, %d of several parts in rounds\n", borrowed, several);
        check(borrowed && several, "no read of several parts, in rounds in lent memory");
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
        gpuReleaseBuffers();
        ask("forecast");
    }
    // (the driver says more is free than it gives: a read that was to stay on the GPU goes to the CPU after all, and its time is told as neither. Or it refuses a
    // buffer once, which rounds may do without)
    {
        int turned = 0;
        for(const int more : {10, 20, 40, 60, 100}){
            // (in few rounds the GPU takes about as long as the read in lent memory: asked whatever the forecast says, which goes by this machine's times)
            ask(more == 40 || more == 60 ? "always" : "forecast");
            gpuReleaseBuffers();
            room(4*MiB);
            standinLie((size_t)more*MiB);
            s = read(z, {0, 0, 0}, 256);
            standinLie(0);
            const bool onCpu = s.line.find("batches: 0, ") != std::string::npos;
            std::printf("%d MiB more said than given:%s told %.3f (%s) %s\n", more, s.says.c_str(), s.told, s.own.c_str(), s.line.c_str());
            // (with 100 MiB more its smaller parts would keep more than the part whole takes by the count: it has room, by what the driver says)
            check(s.err.empty() && s.says.find(more < 100 ? "would ask" : "it has room") != std::string::npos && (s.told < 0 || s.own == (onCpu ? "on the CPU" : "in rounds")), "a read that goes another way than told: "+s.says+" "+num(s.told)+" "+s.own+" "+s.line+" "+s.err);
            turned += onCpu && s.told < 0;
        }
        ask("forecast");
        check(turned > 0, "no read went to the CPU after all");
        for(int k = 1; k < 5; k++){
            gpuReleaseBuffers();
            room(24*MiB);
            standinRefuseAt(k);
            s = read(z, {0, 0, 0}, 256);
            standinRefuseAt(0);
            std::printf("refused at %d:%s told %.3f (%s, %ld batches) %s\n", k, s.says.c_str(), s.told, s.own.c_str(), s.batches, s.line.c_str());
            check(s.err.empty(), "a buffer refused: "+s.err);
        }
        // (each half of "another way" by itself: rounds that end in smaller parts on the GPU, and smaller parts, or a part whole, that end on the CPU)
        int toParts = 0, toCpu = 0;
        for(const bool cpu : {false, true}) for(const char* const partMB : {"64", "3"}) for(const int k : {1, 2, 3, 4, 5, 6, 8}){
            setenv("CPPZARR_GPU_PART_MB", partMB, 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", partMB, 1);
            if(!cpu) setenv("CPPZARR_GPU_LIMIT", "0", 1);
            gpuReleaseBuffers();
            room((cpu ? 4 : 24)*MiB);
            if(cpu) standinLie((size_t)(4*k)*MiB);
            else standinRefuseAt(k);
            s = read(z, {0, 0, 0}, 256);
            standinLie(0);
            standinRefuseAt(0);
            unsetenv("CPPZARR_GPU_LIMIT");
            const bool onCpu = s.line.find("batches: 0, ") != std::string::npos, another = onCpu != (s.would == "on the CPU");
            std::printf("%s %d, parts of %s MB: %s, %s, %ld batches%s, told %.3f%s %s\n", cpu ? "said too much," : "refused at", k, partMB, s.would.c_str(), onCpu ? "on the CPU" : "on the GPU", s.s.counts[4], s.otherwise ? ", another way" : "", s.told, s.says.c_str(), s.line.c_str());
            // (one that seems to have room is not asked about: it has no way to tell of)
            const bool roomy = s.says.find(" | asks nobody: it has room") == 0;
            check(s.err.empty() && s.would.empty() == roomy && (!roomy || s.told < 0) && (!another || roomy || s.otherwise) && (!s.otherwise || s.told < 0), "which way it went: "+s.would+" "+s.line+" "+s.err);
            toParts += s.would == "in rounds" && !onCpu && s.otherwise;
            toCpu += s.would != "in rounds" && s.would != "on the CPU" && onCpu && s.otherwise;
        }
        std::printf("%d from rounds to smaller parts, %d from smaller parts or whole to the CPU\n", toParts, toCpu);
        check(toParts && toCpu, "a way that no read took");
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
    }
    took("several parts, other calls");

    // 2. The time told: of files in memory and of slow ones, sharded (their indexes slow too) or not; beside work of the program's of 0 and at least 20 and 150 ms. The
    // GPU's work takes no time here, so that the rest is steady
    standinPlace(0);
    // (on the CPU and in several parts too, whose later files are read between them)
    for(const bool cpu : {false, true}) for(const char* const partMB : {"64", "4"}){
        if(!cpu && partMB[0] == '6') continue;   // (below)
        if(cpu) setenv("CPPZARR_GPU_LIMIT", "2", 1);
        setenv("CPPZARR_GPU_PART_MB", partMB, 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", partMB, 1);
        const auto one = [&](const int slow){ return least(countIt ? 1 : 5, [&](){ gpuReleaseBuffers(); room(20*MiB); slowMs = slow; const Step t = read(z, {0, 0, 0}, 256); slowMs = 0; return t; }); };
        const std::string name = std::string(cpu ? "on the CPU" : "on the GPU")+", parts of "+partMB+" MB: ";
        const auto compared = [&]() -> std::string {
            const Step warm = one(0), cold = one(10);
            std::printf("%stold %.3f ms with files in memory, %.3f with slow ones%s; %s\n", name.c_str(), warm.told, cold.told, countIt ? ", by the counted time" : "", cold.own.c_str());
            return warm.told > 0 && cold.own == warm.own && (cold.line.find("batches: 0, ") != std::string::npos) == cpu && std::fabs(warm.told-cold.told) < (countIt ? 0.1 : std::max(1.0, 0.15*warm.told)) ? "" :
                   ": told "+num(warm.told)+" ms with files in memory, "+num(cold.told)+" with slow ones, "+cold.own+" "+cold.line;
        };
        // Whether any of the wait for the files is counted: by the stand-in's counted time, which only that wait and the driver's calls move
        standinClock(10000);
        standinSteps(1, 0.1);
        countIt = true;
        read(z, {0, 0, 0}, 256);
        const std::string counted = compared();
        check(counted.empty(), name+"slow files, by the counted time"+counted);
        countIt = false;
        standinSteps(0, 0);
        standinClock(1);
        // (on the wall the decompression of many small parts was seen to take 1 to 5 ms longer with slow files, though none of the wait is counted; why was not measured. So this compares only with
        // CPPZARR_TEST_TIMES=1)
        whenQuiet(name+"slow files", 3, compared, false);
        unsetenv("CPPZARR_GPU_LIMIT");
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
    }
    for(const Array* a : {&z, &shard}){
        gpuReleaseBuffers();
        room(60*MiB);
        for(int i = 0; i < 3; i++) read(*a, {0, 0, 0}, 256);
        const auto one = [&](const int slow, const double busy){ return least(countIt ? 1 : isLong ? 7 : 5, [&](){ slowMs = slow; const Step t = read(*a, {0, 0, 0}, 256, busy); slowMs = 0; return t; }); };
        const std::string name = a->shard ? "sharded: " : "chunk files: ";
        const auto compared = [&]() -> std::string {
            const Step warm = one(0, 0), cold = one(isLong ? 50 : 10, 0);
            const double most = countIt ? 0.1 : 1;
            std::printf("%stold %.3f ms with files in memory, %.3f with slow ones%s; before the question %.3f and %.3f\n", name.c_str(), warm.told, cold.told, countIt ? ", by the counted time" : "", warm.before, cold.before);
            return warm.told > 0 && std::fabs(warm.told-cold.told) < most && std::fabs(warm.before-cold.before) < most ? "" : ": told "+num(warm.told)+" ms with files in memory, "+num(cold.told)+" with slow ones; before the question "+num(warm.before)+" and "+num(cold.before);
        };
        // Whether any of the wait for the files is counted: by the stand-in's counted time, in every build, as above
        standinClock(10000);
        standinSteps(1, 0.1);
        countIt = true;
        read(*a, {0, 0, 0}, 256);
        const std::string counted = compared();
        check(counted.empty(), name+"slow files, by the counted time"+counted);
        countIt = false;
        standinSteps(0, 0);
        standinClock(1);
        // (on the wall only in a build that is optimised, and with CPPZARR_TEST_TIMES=1. In one that is not the read's own work is so long that with files in memory its thread was
        // seen to wait 2 to 5 ms for a CPU in it, beside the process's other threads, on a quiet machine too: these reads told 2 to 4 ms more than those of slow files, in which
        // that comes while they wait for the files, which is not counted. In one that is, they told more by over 1 ms in about 1 of 100 comparisons)
        if(timed) whenQuiet(name+"slow files", 3, compared, false);
        else{ notCompared++; std::printf("%sslow files: times not compared on the wall, this build is not optimised\n", name.c_str()); }
        // (work that ended while the files were read, before the question: how long it took is not known, but that it held nothing up)
        whenQuiet(name+"work that ended before the question", 2, [&]() -> std::string {
            slowMs = 10;
            const Step over = read(*a, {0, 0, 0}, 256, 5);
            slowMs = 0;
            return over.err.empty() && over.told > 0 && over.wall < 0 && over.busy >= 0 && over.busy < 1 ? "" : ": "+num(over.wall)+", "+num(over.busy)+" on the read's clock "+over.err;
        });
        for(const double most : {20.0, isLong ? 150.0 : 60.0}) whenQuiet(name+"beside "+num(most)+" ms", 2, [&]() -> std::string {
            // (longer than the read's own time, which following its frames makes 20 ms and more in a build that is not optimised: work that ends before
            // the read has to wait for it is not told of)
            const Step warm = one(0, 0);
            const double busy = std::max(most, warm.told+10);
            const Step t = one(0, busy);
            std::printf("%stold %.3f ms alone, %.3f beside %.3f ms of the program's work (%.3f on the read's clock)\n", name.c_str(), warm.told, t.told, t.wall, t.busy);
            return std::fabs(t.wall-busy) < 1 && t.busy <= t.wall && t.busy > 0 && t.told > t.busy && t.told-t.busy < warm.told+1 ? "" : ": the work "+num(t.wall)+" ms, "+num(t.busy)+" on the read's clock, told "+num(t.told)+", alone "+num(warm.told);
        });
    }
    // (buffers made anew are not in it: each read begins with none)
    {
        room(60*MiB);
        whenQuiet("buffers made", 2, [&]() -> std::string {
            const Step kept = least(7, [&](){ return read(z, {0, 0, 0}, 256); }), made = least(7, [&](){ gpuReleaseBuffers(); room(60*MiB); standinBusy(30); const Step t = read(z, {0, 0, 0}, 256); return t; });
            return kept.told > 0 && made.told > 0 && made.told-made.busy < kept.told+1 ? "" : ": told "+num(made.told)+" beside "+num(made.busy)+" ms, with kept ones "+num(kept.told);
        });
        // (each takes 20 ms to make or to free: all of a read that finds none, and those that another read left too small, freed first)
        for(const uint64_t before : {0, 128}) whenQuiet("buffers slow to make, "+std::to_string(before)+"^3 read before", 2, [&]() -> std::string {
            const Step kept = least(3, [&](){ return read(z, {0, 0, 0}, 256); }), slow = least(3, [&](){
                gpuReleaseBuffers();
                room(60*MiB);
                if(before) read(z, {0, 0, 0}, before);
                standinMaking(20);
                const Step t = read(z, {0, 0, 0}, 256);
                standinMaking(0);
                return t;
            });
            return slow.told > 0 && slow.told < kept.told+2 ? "" : ": told "+num(slow.told)+", with kept ones "+num(kept.told);
        });
    }

    took("the time told");

    // 3. The question changes nothing: 20 or 200 reads in a row, on a device whose room changes, with it and without: the same values, errors, memory, calls of the driver
    // and threads
    standinPlace(1);
    std::vector<Step> was;
    std::vector<long> wasThreads;
    const int reads = isLong ? 200 : 20;
    for(const char* const how : {"never", "forecast", "always"}){
        ask(how);
        gpuReleaseBuffers();
        uint32_t x = 12345;
        const auto dice = [&](const uint32_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x%n; };
        size_t mibs = 60;
        int asks = 0;
        for(int i = 0; i < reads; i++){
            const Array &a = all[dice(4)];
            const uint64_t n = 96+dice(161);
            const Vec at{dice((uint32_t)(256-n+1)), dice((uint32_t)(256-n+1)), dice((uint32_t)(256-n+1))};
            if(!dice(3)) mibs = 14+dice(180);
            room(mibs*MiB);
            const Step r = read(a, at, n, 0, true);
            asks += r.says.find("would ask") != std::string::npos;
            const long t = threads();
            if(was.size() < (size_t)reads){ was.push_back(r); wasThreads.push_back(t); check(r.values || !r.err.empty(), "values, read "+std::to_string(i)); continue; }
            const Step &w = was[(size_t)i];
            const std::string name = std::string(how)+", read "+std::to_string(i)+": ";
            check(r.err == w.err && (r.values || !r.err.empty()), name+"error or values: "+r.err+" / "+w.err);
            check(r.s.free == w.s.free && r.s.libBytes == w.s.libBytes && r.s.libHash == w.s.libHash && r.s.libBuffers == w.s.libBuffers && r.s.libPinned == w.s.libPinned && r.s.low == w.s.low && r.s.events == w.s.events,
                  name+"memory: "+std::to_string(r.s.free/MiB)+" MiB free, else "+std::to_string(w.s.free/MiB));
            check(!std::memcmp(r.s.counts, w.s.counts, sizeof(r.s.counts)), name+"calls of the driver");
            check(t == wasThreads[(size_t)i], name+std::to_string(t)+" threads, else "+std::to_string(wasThreads[(size_t)i]));
        }
        std::printf("%s: %d of %d reads would ask\n", how, asks, reads);
        check(std::strcmp(how, "never") ? asks > (std::strcmp(how, "always") ? 0 : reads/15) : !asks, std::string(how)+": "+std::to_string(asks)+" reads would ask");
    }
    took("the question changes nothing");
    StandinState e;
    standinState(&e, 0);
    check(!e.bad, standinBadWhat());
    dup2(errWas, 2);
    if(notCompared) std::printf("%d comparisons of times left out\n", notCompared);
    std::printf("%d checks, %d failed; %d rounds of two reads made again\n", checks, failed, madeAgain);
    if(!failed) std::printf("GPU reads that ask for memory: PASSED (%d rounds made again)\n", madeAgain);
    std::fflush(stdout);
    return failed ? 1 : 0;
}
