// GPU reads short of GPU memory, done in rounds (src/gpu/gpurounds.h), against the same reads in smaller parts (CPPZARR_GPU_ROUNDS=0):
// the right values, no read refused that smaller parts serve, never less memory left, and the buffers kept from read to read.
// On a stand-in for the driver and nvCOMP (tests/standinrule.cpp; Linux, no GPU). gpuRoundsTest <folder> [seed] [sequences] [processes]
// (the short form: of each part the cases that the faults it was tried with need; CPPZARR_TEST_LONG=1: every case)
// --limit <folder>: which of them are decompressed on the CPU for want of room on the GPU
// --large <folder>: which reads go in large parts, and that all others make the calls that they made without those
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zstd.h>
#include "gpureadzarr.h"
#include "parallelwritezarr.h"

typedef unsigned long long Ptr;
typedef std::vector<uint64_t> Vec;
extern "C" {
struct StandinState { size_t free, libBytes, libPinned, pinCost, low; uint64_t libHash; long libBuffers, streams, events, bad, counts[6]; long early; };
void standinProgram(int);
void standinFree(size_t);
void standinState(StandinState*, int);
void standinLend(Ptr, size_t);
long standinTake(Ptr);
void standinPlace(int);
void standinLastPage(int);
void standinLie(size_t);
void standinPinMost(size_t);
void standinPinSum(size_t);
void standinArea(size_t);
void standinBefore(int, void (*)());
void standinEach(void (*)(int));
void standinLag(int);
void standinTemp(double);
void standinList(char*, size_t);
uint64_t standinPlaced();
void standinNoStart(long);
void standinStall(long);
uint64_t standinCalls();
const char* standinBadWhat();
int cuMemAlloc_v2(Ptr*, size_t);
int cuMemFree_v2(Ptr);
int cuCtxSetCurrent(void*);
}
namespace {
const size_t MiB = size_t(1) << 20;
int failed = 0, checks = 0;
void check(const bool ok, const std::string &what){
    checks++;
    if(ok) return;
    if(failed++ < 12) std::printf("FAIL %s\n", what.c_str());
}
// cname: blosc's, none, or plain: a zstd frame a chunk. content: a letter a chunk, in turn: r noise (blosc stores it raw), h half noise, q a quarter, d 6 bits of it, n 9, z hardly anything, g noise of a range that grows a little from chunk to chunk, - no file
struct Array { std::string name, cname, content; uint64_t chunk, shard; Vec shape; std::vector<uint16_t> v; std::string path; };
void fill(Array &a, const std::string &dir){
    a.path = dir+"/rounds_"+a.name+".zarr";
    a.v.resize(a.shape[0]*a.shape[1]*a.shape[2]);
    const uint64_t c = a.chunk, n0 = (a.shape[0]+c-1)/c, n1 = (a.shape[1]+c-1)/c;
    uint32_t x = 7;
    for(uint64_t i = 0; i < a.v.size(); i++){
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const uint64_t p = i%a.shape[0]/c, q = i/a.shape[0]%a.shape[1]/c, r = i/(a.shape[0]*a.shape[1])/c;
        const uint64_t n2 = (a.shape[2]+c-1)/c;
        // (C: half noise in a corner, S: in stripes two of five, one of them raw; else hardly anything)
        const char e = a.content == "C" ? (2*p < n0 && 2*q < n1 && 2*r < n2 ? 'h' : 'z') : a.content == "S" ? "zhzzr"[(q+2*r)%5] : a.content[(p+n0*(q+n1*r))%a.content.size()];
        a.v[i] = (uint16_t)(e == '-' ? 0 : e == 'r' ? x : e == 'h' ? x >> 24 : e == 'q' ? x >> 28 : e == 'd' ? 100+(i/a.shape[0]%a.shape[1]+128+512*(i/(a.shape[0]*a.shape[1])))%200+(x&63) : e == 'n' ? 100+(i >> 9)%200+(x&511) :
                            // (chunks whose stored sizes differ, by the chunk)
                            e == 'u' ? 100+(i >> 9)%200+x%(240+(p*7+q*13+r*29)*37%12) : e == 'v' ? 100+(i >> 9)%200+x%(180+(p*7+q*13+r*29)*37%90) : e == 'w' ? x%(3000+(p*7+q*13+r*29)*37%90*40) :
                            e == 'g' ? x%(uint32_t)(3000+(p+n0*(q+n1*r))*6) : 1+(i >> 12));
    }
}
void write(Array &a){
    const uint64_t c = a.chunk;
    if(a.cname == "plain"){
        const Vec &n = a.shape;
        ::mkdir(a.path.c_str(), 0700);
        const std::string e = std::to_string(c);
        std::ofstream(a.path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": [" << n[0] << ", " << n[1] << ", " << n[2] << "], \"chunks\": [" << e << ", " << e << ", " << e
            << "], \"dtype\": \"<u2\", \"compressor\": {\"id\": \"zstd\", \"level\": 1}, \"fill_value\": 0, \"order\": \"F\", \"filters\": null, \"dimension_separator\": \".\"}";
        std::vector<uint16_t> v(c*c*c);
        std::vector<char> z(ZSTD_compressBound(2*v.size()));
        for(uint64_t k = 0; k < n[2]; k += c) for(uint64_t j = 0; j < n[1]; j += c) for(uint64_t i = 0; i < n[0]; i += c){
            for(uint64_t q = 0; q < c*c; q++) std::memcpy(&v[q*c], &a.v[i+n[0]*(j+q%c+n[1]*(k+q/c))], 2*c);
            // (a chunk of zeros is left out)
            if(std::all_of(v.begin(), v.end(), [](const uint16_t x){ return !x; })) continue;
            const size_t got = ZSTD_compress(z.data(), z.size(), v.data(), 2*v.size(), 1);
            std::ofstream o(a.path+"/"+std::to_string(i/c)+"."+std::to_string(j/c)+"."+std::to_string(k/c), std::ios::binary);
            if(!o.write(z.data(), (std::streamsize)got)){ std::printf("could not write %s\n", a.path.c_str()); std::exit(9); }
        }
        return;
    }
    zarr w;
    w.set_fileName(a.path);
    const bool sum = a.name == "sum";
    if(a.shard || sum) w.set_zarr_format(3);
    w.set_cname(a.cname);
    w.set_clevel(1);
    w.set_dimension_separator(".");
    if(a.shard){ w.set_order("C"); w.set_chunks({a.shard, a.shard, a.shard}); w.set_shard(true); w.set_chunk_shape({c, c, c}); }
    else w.set_chunks({c, c, c});
    w.set_dtype("<u2");
    w.set_shape(a.shape);
    w.write_zarray();
    if(sum){
        // (a checksum behind each stored chunk)
        nlohmann::json m;
        { std::ifstream i(a.path+"/zarr.json"); m = nlohmann::json::parse(i); }
        m["codecs"].push_back({{"name", "crc32c"}});
        std::ofstream(a.path+"/zarr.json") << m.dump();
        w = zarr(a.path);
        if(!w.get_chunkChecksum()){ std::printf("no checksums in %s\n", a.path.c_str()); std::exit(9); }
    }
    w.set_chunkInfo({0, 0, 0}, a.shape);
    if(parallelWriteZarr(w, a.v.data(), {0, 0, 0}, a.shape, a.shape, 16, false, false, true)){ std::printf("could not write %s: %s\n", a.path.c_str(), w.get_errString().c_str()); std::exit(9); }
}
// The long form of the tests: CPPZARR_TEST_LONG=1
bool longForm(){ const char* const v = std::getenv("CPPZARR_TEST_LONG"); return v && std::atoi(v); }
struct Box { const Array* a; Vec at; uint64_t n; };
Ptr out = 0;
// (what the reads' caller passes of its own memory: nothing, but for --limit's section 4)
GpuZarrScratch* passed = nullptr;
std::string read(const Box &b, const Ptr to = 0){
    try{
        zarr z(b.a->path);
        GpuRegion g;
        g.start = b.at;
        g.end = {b.at[0]+b.n, b.at[1]+b.n, b.at[2]+b.n};
        z.set_chunkInfo(g.start, g.end);
        g.array = &z;
        g.out = (void*)(uintptr_t)(to ? to : out);
        std::vector<GpuRegion> r{g};
        std::string err;
        const uint8_t bad = gpuReadZarr(r, false, nullptr, 2, err, false, passed);
        return bad && err.empty() ? "failed without a word" : bad ? err : "";
    }
    catch(const std::string &e){ return "thrown: "+e; }
    catch(const std::exception &e){ return std::string("thrown: ")+e.what(); }
}
bool right(const Box &b, const Ptr to = 0){
    const uint16_t* o = (const uint16_t*)(uintptr_t)(to ? to : out);
    const Vec &s = b.a->shape;
    for(uint64_t k = 0; k < b.n; k++) for(uint64_t j = 0; j < b.n; j++)
        if(std::memcmp(o+b.n*(j+b.n*k), &b.a->v[b.at[0]+s[0]*(b.at[1]+j+s[1]*(b.at[2]+k))], 2*b.n)) return false;
    return true;
}
struct Step { std::string err; bool values = true, same = true; StandinState s{}; char list[120] = ""; };
// total: the device's memory beside what the program holds; the library's buffers count against it
// (false: the library held more than that already, so the device is larger)
bool roomOf(const size_t total){
    StandinState s;
    standinState(&s, 0);
    // (its small buffers share pages)
    const size_t held = (s.libBytes+2*MiB-1)/(2*MiB)*(2*MiB);
    standinFree(total > held ? total-held : 0);
    return held <= total;
}
// (without: the memory alone, no value moved; much faster)
bool withValues = true;
Step step(const Box &b){
    Step r;
    StandinState z;
    standinState(&z, 1);
    if(withValues) std::memset((void*)(uintptr_t)out, 0x5B, 2*b.n*b.n*b.n);
    r.err = read(b);
    standinState(&r.s, 1);
    standinList(r.list, sizeof(r.list));
    if(r.err.empty() && withValues) r.values = right(b);
    return r;
}
// The first read of a process, short of memory also for nvCOMP's start: what it says of that (GpuZarrScratch's items 5 and 11)
struct First { bool ok, startShort; uint64_t needed; };
void start(const size_t side);
First firstRead(const Box &b, const size_t mib, const char* const limit){
    First* const f = static_cast<First*>(mmap(nullptr, sizeof(First), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
    if(f == MAP_FAILED) return First{};
    std::fflush(stdout);
    const pid_t p = fork();
    if(!p){
        start(320);
        if(limit) setenv("CPPZARR_GPU_LIMIT", limit, 1);
        else unsetenv("CPPZARR_GPU_LIMIT");
        roomOf(mib*MiB);
        zarr z(b.a->path);
        GpuRegion g;
        g.start = b.at;
        g.end = {b.at[0]+b.n, b.at[1]+b.n, b.at[2]+b.n};
        z.set_chunkInfo(g.start, g.end);
        g.array = &z;
        g.out = (void*)(uintptr_t)out;
        std::vector<GpuRegion> r{g};
        std::string err;
        // (as a caller that lends nothing: any other would be asked before the read goes to the CPU)
        GpuZarrScratch s;
        s.keep = s.nothingCached = true;
        f->ok = !gpuReadZarr(r, false, nullptr, 2, err, false, &s) && err.empty() && right(b);
        f->startShort = s.startShort;
        f->needed = s.needed;
        _exit(0);
    }
    int st = 0;
    const bool ended = p > 0 && waitpid(p, &st, 0) == p && !st;
    const First r = ended ? *f : First{};
    munmap(f, sizeof(First));
    return r;
}
// The first read of a process whose nvCOMP cannot start, which it learns once the part's buffers are made; from then on another program takes the GPU's free
// memory but for left MiB, and what the read frees. Decompressed on the CPU then, and placed from pinned host memory (onCpu) where the GPU has no room for its
// decompressed bytes. bad: GPU memory used that is not there
struct Gone { bool ok, onCpu; long bad; char what[200]; };
Gone goneRead(const Box &b, const size_t mib, const long left){
    Gone* const f = static_cast<Gone*>(mmap(nullptr, sizeof(Gone), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
    if(f == MAP_FAILED) return Gone{};
    std::fflush(stdout);
    const pid_t p = fork();
    if(!p){
        start(320);
        unsetenv("CPPZARR_GPU_LIMIT");
        standinNoStart(left*(long)MiB);
        roomOf(mib*MiB);
        const Step s = step(b);
        f->ok = s.err.empty() && s.values;
        f->onCpu = standinPlaced() > 0;
        f->bad = s.s.bad;
        std::snprintf(f->what, sizeof(f->what), "%s", !s.err.empty() ? s.err.c_str() : s.s.bad ? standinBadWhat() : s.values ? "" : "other values");
        _exit(0);
    }
    int st = 0;
    const bool ended = p > 0 && waitpid(p, &st, 0) == p && !st;
    const Gone r = ended ? *f : Gone{};
    munmap(f, sizeof(Gone));
    return r;
}
// A read of two arrays, a's of a codec that nvCOMP has started and b's of one that it has not, in parts of mb MB, by a caller that lends nothing and says that nothing
// is cached: runs, its decompressions; ease: with room for all of it; wrong: other values with no error, or the process died
struct Two { bool ok, wrong, startShort; uint64_t needed, least; long runs, ease; };
Two twoCodecs(const Box &a, const Box &b, const size_t mib, const char* const mb){
    Two* const f = static_cast<Two*>(mmap(nullptr, sizeof(Two), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
    if(f == MAP_FAILED) return Two{};
    std::fflush(stdout);
    const pid_t p = fork();
    if(!p){
        start(320);
        unsetenv("CPPZARR_GPU_LIMIT");
        setenv("CPPZARR_GPU_PART_MB", mb, 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", mb, 1);
        const Step s = step(a);
        gpuReleaseBuffers();
        roomOf(mib*MiB);
        StandinState z;
        standinState(&z, 1);
        const Ptr second = out+2*a.n*a.n*a.n;
        std::memset((void*)(uintptr_t)out, 0x5B, 2*a.n*a.n*a.n+2*b.n*b.n*b.n);
        zarr za(a.a->path), zb(b.a->path);
        std::vector<GpuRegion> r(2);
        for(int k = 0; k < 2; k++){
            const Box &x = k ? b : a;
            GpuRegion &g = r[k];
            g.start = x.at;
            g.end = {x.at[0]+x.n, x.at[1]+x.n, x.at[2]+x.n};
            g.array = k ? &zb : &za;
            g.array->set_chunkInfo(g.start, g.end);
            g.out = (void*)(uintptr_t)(k ? second : out);
        }
        std::string err;
        GpuZarrScratch lent;
        lent.nothingCached = true;
        const bool told = gpuReadZarr(r, false, nullptr, 2, err, false, &lent) || !err.empty();
        f->wrong = !s.err.empty() || !s.values || (!told && !(right(a) && right(b, second)));
        f->ok = !told && !f->wrong;
        standinState(&z, 1);
        f->startShort = lent.startShort;
        f->needed = lent.needed;
        f->least = lent.least;
        f->runs = z.counts[4];
        f->ease = s.s.counts[4];
        _exit(0);
    }
    int st = 0;
    const bool ended = p > 0 && waitpid(p, &st, 0) == p && !st;
    Two r = ended ? *f : Two{};
    r.wrong = r.wrong || !ended;
    munmap(f, sizeof(Two));
    return r;
}
void rounds(const bool on){ if(on) unsetenv("CPPZARR_GPU_ROUNDS"); else setenv("CPPZARR_GPU_ROUNDS", "0", 1); }
// Whether b has chunks that blosc stores raw: none of nvCOMP's
bool storedIn(const Box &b){
    const uint64_t c = b.a->chunk, n0 = (b.a->shape[0]+c-1)/c, n1 = (b.a->shape[1]+c-1)/c;
    if(b.a->content == "C" || b.a->content == "S") return false;
    for(uint64_t r = b.at[2]/c; r*c < b.at[2]+b.n; r++) for(uint64_t q = b.at[1]/c; q*c < b.at[1]+b.n; q++) for(uint64_t p = b.at[0]/c; p*c < b.at[0]+b.n; p++)
        if(b.a->content[(p+n0*(q+n1*r))%b.a->content.size()] == 'r') return true;
    return false;
}
std::string text(const Box &b, const double mib){
    char t[200];
    std::snprintf(t, sizeof(t), "%s %llu^3 at %llu %llu %llu, %.0f MiB", b.a->name.c_str(), (unsigned long long)b.n, (unsigned long long)b.at[0], (unsigned long long)b.at[1], (unsigned long long)b.at[2], mib);
    return t;
}
// (what the processes count together: for the same read again (0) and reads of the same size anywhere (1), the short reads of the steady state,
// the buffers they make in smaller parts and in rounds, and the reads that make none; and of the sequences' steps, how many left less memory,
// as much and more than the same sequence in smaller parts from its start. With --limit: reads that the GPU has no room for without the limit, those that
// it moves to the CPU, that stay on the GPU, and that have to move (singly: of the first, those for which it has room for one chunk a decompression alone; large: one chunk altogether, or one to a part, that stay); of the sequences, the reads on the
// CPU, and those that left the GPU buffers they found. taken: --limit's cases that a process has)
// Whether a read in rounds may have less free at its lowest moment than smaller parts from the same state: only if it makes new buffers of its own (own:
// gpurounds::Plan::anew), a small one among them for which smaller parts have room in what they hold, so that it has a page less at the most and leaves
// at least a page more at its end
bool mayDip(const StandinState &now, const StandinState &was, const bool own){ return own && now.low+2*MiB >= was.low && now.free >= was.free+2*MiB; }
// Each of the three alone refuses it (the sequences have no read that leaves no more at its end)
void mayDipItself(){
    const auto one = [](const size_t less, const size_t more, const bool own){
        StandinState now{}, was{};
        was.low = was.free = 100*MiB;
        now.low = was.low-less;
        now.free = was.free+more;
        return mayDip(now, was, own);
    };
    check(one(2*MiB, 2*MiB, true), "a page less, a page more at the end, by the rule: refused");
    check(!one(4*MiB, 2*MiB, true) && !one(2*MiB+1, 2*MiB, true), "more than a page less at the lowest moment: let through");
    check(!one(2*MiB, 0, true) && !one(2*MiB, 2*MiB-1, true), "less than a page more at the end: let through");
    check(!one(2*MiB, 2*MiB, false), "not by the rule: let through");
}
struct Counts { std::atomic<bool> taken[2048]; std::atomic<long> reads[2], smaller[2], rounds[2], none[2], history[3], lessMiB, own, moreMiB, sizes, untold, past, looks, served, moved, stayed, chosen, onCpu, kept, ten, loops, loopsLess, loopsOver, mores, singly, large[2]; };
Counts* counts = nullptr;
// (free memory, in MiB, for settle)
const std::vector<size_t> settleAt{14, 18, 24, 32, 46, 60, 80};
// (loops that once left less, by their numbers)
const std::vector<uint32_t> loopsAt{1, 2, 3};
void setTo(const char* const name, const char* const v){ if(v) setenv(name, v, 1); else unsetenv(name); }
// The device of one process, and the reads' output
void start(const size_t side = 320){
    cuCtxSetCurrent((void*)(uintptr_t)0xC0);
    standinProgram(1);
    standinFree(size_t(8) << 30);
    cuMemAlloc_v2(&out, 2*side*side*side+4096);
    standinProgram(0);
    standinLend(out, 2*side*side*side+4096);
    standinPlace(1);
    standinLag(2);
}
// Next to nothing a decompression, and many of them: less than half a MiB, eight times or more
bool dribbled(const long chunks, const long times, const Array &a){ return times >= 8 && 2*(double)(chunks*a.chunk*a.chunk*a.chunk)/(double)times < 512*1024; }
// Reads short of memory on the CPU, where the GPU has no room for them. all: the arrays, the damaged one last
int limit(const std::vector<Array> &all, const bool full, const int sequences, const int job){
    // 0. Before nvCOMP's start, with room for neither it nor (at the lower ones) the smallest part's buffers: said as without the limit, and no more needed; also
    // where the read would be refused without it
    int compared = 0, said = 0, refused = 0;
    if(!job) for(const Array &a : all) for(const size_t mib : {1, 4, 10, 28, 40, 100}){
        if(a.name != "z64" && a.name != "l128" && a.name != "shard" && a.name != "deep") continue;
        const Box b{&a, {0, 0, 0}, 128};
        const First with = firstRead(b, mib, nullptr), was = firstRead(b, mib, "0");
        const std::string t = "nvCOMP's start short, "+text(b, (double)mib)+": ";
        check(with.ok, t+"fails or is wrong");
        compared += was.ok;
        said += was.ok && was.startShort;
        refused += !was.ok;
        if(!was.ok) check(with.startShort, t+"not said, where the read is refused without the limit");
        if(was.ok) check(with.startShort == was.startShort && with.needed <= was.needed, t+"startShort "+std::to_string(with.startShort)+", needed "+std::to_string(with.needed)+"; without the limit "+std::to_string(was.startShort)+", "+std::to_string(was.needed));
    }
    if(!job) std::printf("nvCOMP's start short: %d first reads compared, %d said so without the limit; %d refused without it\n", compared, said, refused);
    // 0b. nvCOMP that cannot start after all, once the part's buffers are made: the buffers go, and the read with them to the CPU
    int gone = 0, goneCpu = 0;
    struct Taken { const char* name; size_t mib; long left; };
    if(!job) for(const Taken &t : {Taken{"z64", 8, 400}, Taken{"z64", 240, 0}, Taken{"z64", 240, 400}, Taken{"l128", 128, 0}, Taken{"l128", 128, 4}, Taken{"shard", 240, 0}}) for(const Array &a : all){
        if(a.name != t.name) continue;
        const Box b{&a, {0, 0, 0}, 224};
        const Gone g = goneRead(b, t.mib, t.left);
        check(g.ok && !g.bad, "nvCOMP does not start, "+text(b, (double)t.mib)+", "+std::to_string(t.left)+" left"+(g.onCpu ? ", on the CPU: " : ": ")+g.what);
        gone++;
        goneCpu += g.onCpu;
    }
    check(job || (gone == 6 && goneCpu == 5), "nvCOMP does not start: "+std::to_string(gone)+" first reads, "+std::to_string(goneCpu)+" with no buffer on the GPU");
    check(job || (compared >= 6 && said >= 3 && refused >= 2), "nvCOMP's start short: hardly any read compared");
    // 0c. A read of two codecs, the second one's start short at a later part, with the parts before it in more decompressions than at ease: it says what the CPU's way
    // needs, two parts at the most, and not the part before the turn as well
    int turned = 0, inMore = 0;
    if(!job){
        const Array *l = nullptr, *z = nullptr;
        for(const Array &a : all){ if(a.name == "l128") l = &a; if(a.name == "z64") z = &a; }
        for(const size_t mib : {15, 16, 17, 18, 19, 24, 40}){
            const Two w = twoCodecs(Box{l, {0, 0, 0}, 256}, Box{z, {0, 0, 0}, 128}, mib, "3");
            check(!w.wrong, "two codecs, "+std::to_string(mib)+" MiB: other values, or the process died");
            if(!w.ok || !w.startShort) continue;
            turned++;
            inMore += w.runs > w.ease;
            check(w.needed && w.needed <= 2*w.least, "two codecs, "+std::to_string(mib)+" MiB: needed "+std::to_string(w.needed)+", its largest part "+std::to_string(w.least));
        }
        std::printf("two codecs, the second one's start short: %d reads, %d of them in more decompressions before it\n", turned, inMore);
        check(turned >= 3 && inMore, "two codecs: hardly any read turned");
    }
    start();
    setTo("CPPZARR_GPU_LIMIT", nullptr);
    // (each case is done by the first process that comes to it; what is done once is the first one's)
    size_t turn = 0;
    auto mine = [&](){ return turn >= 2048 || !counts->taken[turn++].exchange(true); };
    // (nvCOMP's start needs memory of its own, once in a process for each codec: here, with room)
    for(const Array &a : all) if(a.name != "damaged"){ const Step w = step(Box{&a, {0, 0, 0}, 128}); check(w.err.empty() && w.values, "warm-up, "+a.name+": "+w.err); }
    struct Did { Step s; std::string way; };
    auto one = [&](const Box &b, const size_t mib, const char* const how){
        setTo("CPPZARR_GPU_LIMIT", how);
        roomOf(mib*MiB);
        const Step s = step(b);
        check(!s.s.bad, text(b, (double)mib)+": "+standinBadWhat());
        return Did{s, !s.err.empty() ? "fails" : s.s.counts[4] || b.a->cname == "none" ? "GPU" : "CPU"};
    };
    // 2. With plenty of memory every read goes as without the limit, whatever the forecast says: the same decompressions and buffers
    for(const Array &a : all){
        if(a.name == "damaged" || (!full && a.name != "z64" && a.name != "l128" && a.name != "mix" && a.name != "shard") || !mine()) continue;
        const Box b{&a, {0, 0, 0}, a.shape[2] < 224 ? a.shape[2] : 224};
        Did d[2];
        for(const int k : {0, 1}){
            gpuReleaseBuffers();
            one(b, 2000, k ? nullptr : "0");
            d[k] = one(b, 2000, k ? nullptr : "0");
            check(d[k].s.err.empty() && d[k].s.values, "plenty, "+text(b, 2000)+": "+d[k].s.err);
        }
        for(int k = 0; k < 6; k++) check(d[0].s.s.counts[k] == d[1].s.s.counts[k], "plenty, "+text(b, 2000)+": count "+std::to_string(k)+" "+std::to_string(d[1].s.s.counts[k])+", "+std::to_string(d[0].s.s.counts[k])+" without the limit");
    }
    // 3. Short of memory, down to none: never refused, the right values both ways; where the GPU has no room for a chunk it was refused before, and
    // the read leaves no buffer; no more left than without the limit where that serves
    // (own: what the library holds in a context for good)
    gpuReleaseBuffers();
    StandinState kept;
    standinState(&kept, 0);
    const size_t own = kept.libBytes;
    check(own < 4096, std::to_string(own)+" bytes held without buffers");
    for(const Array &a : all){
        if(a.name == "damaged" || a.name == "thin" || (!full && a.name == "thirds")) continue;
        for(const uint64_t n : {(uint64_t)64, (uint64_t)200}) for(const size_t mib : {0, 2, 6, 10, 24, 40, 60, 100, 140}){
            // (the short test: at 24 MiB all, four of them where hardly anything fits or most does, and one with room for one chunk a round and one for two)
            const bool four = a.name == "z64" || a.name == "l128" || a.name == "deep" || a.name == "shard";
            if(!full && !(n == 64 && mib == 100 && a.chunk == 256) && !(n == 64 && mib == 10 && (a.name == "deep" || a.name == "z64")) && (n == 64 ? mib != 2 : mib != 24 && !(four && (mib == 6 || mib == 40)))) continue;
            if(!mine()) continue;
            const Box b{&a, {1, 2, 3}, n};
            const std::string t = "short, "+text(b, (double)mib);
            gpuReleaseBuffers();
            one(b, mib, "0");
            const Did was = one(b, mib, "0");
            for(const char* const how : {(const char*)nullptr, "2"}){
                gpuReleaseBuffers();
                one(b, mib, how);
                const Did d = one(b, mib, how);
                check(d.s.err.empty(), t+": "+d.s.err);
                check(d.s.values, t+": wrong values");
                if(!how && was.way == "GPU") (d.way == "CPU" ? counts->moved : counts->stayed)++;
                // (none goes there for its speed: on the GPU stay those that smaller parts serve, also large chunks one to a part, and those of which
                // two chunks have room for a decompression)
                if(!how && was.way == "GPU"){
                    // (what smaller parts alone do; and nvCOMP's chunks, counted by a read in parts of one)
                    gpuReleaseBuffers();
                    setTo("CPPZARR_GPU_ROUNDS", "0");
                    one(b, mib, "0");
                    const bool parts = one(b, mib, "0").way == "GPU";
                    setTo("CPPZARR_GPU_PART_MB", "0.001");
                    setTo("CPPZARR_GPU_PART_MAX_MB", "0.001");
                    const long chunks = one(b, 2000, "0").s.s.counts[4];
                    setTo("CPPZARR_GPU_PART_MB", nullptr);
                    setTo("CPPZARR_GPU_PART_MAX_MB", nullptr);
                    setTo("CPPZARR_GPU_ROUNDS", nullptr);
                    // (with stored chunks beside them: hardly more than one a decompression)
                    const long batches = was.s.s.counts[4];
                    const bool singly = storedIn(b) ? 2*chunks <= 3*batches : batches >= chunks;
                    counts->chosen++;
                    if(d.way == "GPU" && singly && parts && chunks) counts->large[chunks > 1]++;
                    // (nor those of next to nothing a decompression: below)
                    const bool little = dribbled(chunks, batches, a);
                    if(d.way == "CPU" && ((singly && !parts && chunks > 1) || little)) counts->singly++;
                    check(d.way == ((singly && !parts && chunks > 1) || little ? "CPU" : "GPU"), t+": "+d.way+", "+std::to_string(d.s.s.counts[4])+" batches, GPU without the limit, "+std::to_string(chunks)+" chunks in "+std::to_string(was.s.s.counts[4])+" batches"+(parts ? ", served by smaller parts" : ""));
                }
                if(was.way == "fails"){
                    counts->served++;
                    check(!d.s.s.counts[4] && d.s.s.libBytes == own, t+": "+d.way+", "+std::to_string(d.s.s.libBytes)+" bytes of the GPU's kept");
                }
                else if(d.way == "CPU") check(d.s.s.free >= was.s.s.free, t+": "+std::to_string(d.s.s.free/MiB)+" MiB left, "+std::to_string(was.s.s.free/MiB)+" without the limit");
            }
        }
    }
    // Stored chunks beside compressed ones, with room for few: no part of one compressed chunk after the other, which is slower than the CPU
    for(const Array &a : all){
        if((a.name != "thirds" && a.name != "mix") || !mine()) continue;
        // (at 12 MiB some rounds have two)
        for(const size_t mib : {8, 12}){
            if(mib == 12 && a.name == "mix") continue;
            const Box b{&a, a.name == "mix" ? Vec{1, 2, 3} : Vec{3, 3, 3}, a.name == "mix" ? (uint64_t)200 : (uint64_t)256};
            gpuReleaseBuffers();
            const long was = one(b, mib, "0").s.s.counts[4];
            gpuReleaseBuffers();
            const Did d = one(b, mib, nullptr);
            check(d.s.err.empty() && d.s.values && d.way == "CPU" && was > 20, "stored and compressed, "+text(b, (double)mib)+": "+d.way+", "+std::to_string(d.s.s.counts[4])+" decompressions, "+std::to_string(was)+" without the limit "+d.s.err);
        }
    }
    // Small chunks with room for a few at a time: on the CPU where the read would decompress next to nothing at a time, many times over; not with more
    // room, nor a read of a few such times, nor one that never goes to the CPU (CPPZARR_GPU_LIMIT=0, CPPZARR_GPU_STRICT, memory of the caller's)
    for(const Array &a : all){
        if(a.name != "z32" || !mine()) continue;
        int cpu = 0, gpu = 0, few = 0;
        GpuZarrScratch cached;
        cached.keep = true;
        // (a call that is to run in lent memory, got none and has nothing cached: refused where the CPU takes the other, for its caller to make it again with nothing passed)
        GpuZarrScratch nowhere;
        nowhere.keep = false;
        nowhere.nothingCached = true;
        for(const uint64_t n : {(uint64_t)224, (uint64_t)64}) for(size_t mib = 2; mib <= 40; mib += mib < 12 ? 1 : 4){
            const Box b{&a, {0, 0, 0}, n};
            const long chunks = (long)((n/32)*(n/32)*(n/32));
            const std::string t = "a few small chunks at a time, "+text(b, (double)mib)+": ";
            auto as = [&](const char* const how, const char* const strict, GpuZarrScratch* const scratch){
                gpuReleaseBuffers();
                setTo("CPPZARR_GPU_STRICT", strict);
                passed = scratch;
                one(b, mib, how);
                const Did d = one(b, mib, how);
                passed = nullptr;
                setTo("CPPZARR_GPU_STRICT", nullptr);
                return d;
            };
            const Did was = as("0", nullptr, nullptr), d = as(nullptr, nullptr, nullptr), strict = as(nullptr, "1", nullptr), lends = as(nullptr, nullptr, &cached);
            const Did none = as(nullptr, nullptr, &nowhere), noneStrict = as(nullptr, "1", &nowhere);
            if(was.way != "GPU") continue;
            const long times = was.s.s.counts[4];
            const bool little = dribbled(chunks, times, a);
            const std::string how = std::to_string(times)+" decompressions without the limit, "+d.way+" with it, "+std::to_string(d.s.s.counts[4]);
            std::printf("  %s%s\n", t.c_str(), how.c_str());
            check(d.s.err.empty() && d.s.values && d.way == (little ? "CPU" : "GPU") && (little || d.s.s.counts[4] == times), t+how+" "+d.s.err);
            check(strict.way == "GPU" && strict.s.values && strict.s.s.counts[4] == times, t+"strict: "+strict.way+", "+std::to_string(strict.s.s.counts[4])+", "+how);
            check(lends.way == "GPU" && lends.s.values && lends.s.s.counts[4] == times, t+"the caller's memory: "+lends.way+", "+std::to_string(lends.s.s.counts[4])+", "+how);
            // (refused also at 64^3 with 6 and 7 MiB, whatever this limit says: a part that has no room is halved only for a call with nothing passed, here into two)
            const bool halved = n == 64 && (mib == 6 || mib == 7);
            check(!halved || times == 2, t+how);
            check(little || halved ? none.s.err.find("Not enough GPU memory") != std::string::npos : none.way == "GPU" && none.s.values && none.s.s.counts[4] == times,
                  t+"lent nothing: "+none.way+", "+std::to_string(none.s.s.counts[4])+" "+none.s.err+", "+how);
            check(noneStrict.way == "GPU" && noneStrict.s.values && noneStrict.s.s.counts[4] == times, t+"lent nothing, strict: "+noneStrict.way+", "+std::to_string(noneStrict.s.s.counts[4])+" "+noneStrict.s.err+", "+how);
            if(little) check(d.s.s.libBytes <= was.s.s.libBytes, t+std::to_string(d.s.s.libBytes)+" bytes kept, "+std::to_string(was.s.s.libBytes)+" without the limit");
            (little ? cpu : gpu)++;
            few += times > 1 && times < 8;
        }
        std::printf("a few small chunks at a time: %d reads on the CPU, %d on the GPU, %d of those a few times only\n", cpu, gpu, few);
        check(cpu > 1 && gpu > 3 && few > 0, "a few small chunks at a time: each way taken");
    }
    // Reads with nothing to decompress (none: uncompressed chunks; raw: blosc stored them as they are), and of small chunks a third of which is compressed
    // (thin: few values a decompression, but not with the stored chunks'), stay on the GPU with the same room; also with CPPZARR_GPU_STRICT=1. What tells the
    // way is how much the GPU placed from the host's memory. (From 4 MiB: with less, the limit moves the first two for want of room)
    for(const Array &a : all){
        if((a.name != "none" && a.name != "raw" && a.name != "thin") || !mine()) continue;
        int stayed = 0, small = 0;
        for(const char* const strict : {(const char*)nullptr, "1"}) for(size_t mib = 4; mib <= 40; mib += mib < 12 ? 1 : 4){
            const Box b{&a, {0, 0, 0}, 256};
            uint64_t placed[2] = {}, buffers[2] = {};
            long times[2] = {};
            bool served = false;
            const std::string t = "few values or none to decompress, "+text(b, (double)mib)+(strict ? ", strict: " : ": ");
            for(const int with : {0, 1}){
                gpuReleaseBuffers();
                setTo("CPPZARR_GPU_STRICT", strict);
                one(b, mib, with ? nullptr : "0");
                const uint64_t before = standinPlaced();
                const Did d = one(b, mib, with ? nullptr : "0");
                placed[with] = standinPlaced()-before;
                buffers[with] = d.s.s.libBytes;
                times[with] = d.s.s.counts[4];
                setTo("CPPZARR_GPU_STRICT", nullptr);
                if(!with) served = d.s.err.empty();
                check(d.s.values && (!with || !served || d.s.err.empty()), t+d.s.err);
            }
            if(!served) continue;
            const std::string how = std::to_string(placed[1])+" bytes placed from the host's memory in "+std::to_string(times[1])+" decompressions, "+std::to_string(placed[0])+" in "+std::to_string(times[0])+" without the limit; "+std::to_string(buffers[1])+" and "+std::to_string(buffers[0])+" kept";
            std::printf("  %s%s\n", t.c_str(), how.c_str());
            check(placed[0] == placed[1] && !times[0] == !times[1] && buffers[0] == buffers[1], t+how);
            stayed++;
            small += mib < 8;
        }
        check(stayed > 10 && small > 2, "few values or none to decompress, "+a.name+": "+std::to_string(stayed)+" reads that the GPU serves, "+std::to_string(small)+" of them with next to no room");
    }
    // 4. CPPZARR_GPU_STRICT: fails as without the limit, and says so; uncompressed chunks are placed all the same
    setTo("CPPZARR_GPU_STRICT", "1");
    for(const Array &a : all){
        if(a.name != "z64" && a.name != "l128" && a.name != "none") continue;
        gpuReleaseBuffers();
        const Did d = one(Box{&a, {1, 2, 3}, 200}, 0, nullptr);
        if(a.cname == "none") check(d.s.err.empty() && d.s.values, "strict, uncompressed: "+d.s.err);
        else check(d.s.err.find("Not enough GPU memory") != std::string::npos && d.s.err.find("CPPZARR_GPU_STRICT") != std::string::npos, "strict, "+a.name+": \""+d.s.err+"\"");
    }
    setTo("CPPZARR_GPU_STRICT", nullptr);
    // What the caller passes: a read goes the same way with nothing, with a lender that has nothing or with memory said to be kept nowhere; one that says its allocator may hold some, or
    // that is to run in lent memory, is never moved to the CPU: it gets the error first, for its caller to lend some
    for(const Array &a : all){
        if((a.name != "z64" && a.name != "l128") || !mine()) continue;
        // (a lender to ask, which has nothing)
        GpuZarrScratch::Lender none;
        none.lend = [](void*, const GpuZarrScratch::Need*, GpuZarrScratch::Piece*) -> uint64_t { return 0; };
        none.back = [](void*, uint64_t, uint64_t){};
        GpuZarrScratch toAsk;
        toAsk.lender = &none;
        GpuZarrScratch nowhere, cached, lent, lentNowhere;
        nowhere.keep = nowhere.nothingCached = cached.keep = lentNowhere.nothingCached = true;
        lent.keep = lentNowhere.keep = false;
        struct Row { const char* name; GpuZarrScratch* scratch; bool error; };
        for(const size_t mib : {0, 140}){
            std::string plain;
            for(const Row &r : {Row{"nothing", nullptr, false}, Row{"nothing cached", &nowhere, false}, Row{"only a lender to ask", &toAsk, false}, Row{"memory cached", &cached, true}, Row{"to run in lent memory", &lent, true}, Row{"to run in lent memory, nothing cached", &lentNowhere, true}}){
                gpuReleaseBuffers();
                passed = r.scratch;
                const Did d = one(Box{&a, {1, 2, 3}, 200}, mib, nullptr);
                passed = nullptr;
                if(!r.scratch) plain = d.way;
                const std::string t = std::string("the caller passes ")+r.name+", "+text(Box{&a, {1, 2, 3}, 200}, (double)mib)+": "+d.way+" "+d.s.err;
                check(!r.scratch || r.error || d.way == plain, t+", "+plain+" with nothing passed");
                check(mib || d.way == (r.error ? "fails" : "CPU"), t);
                check(!mib || (r.error ? d.way != "CPU" : d.way == "GPU"), t);
                check(d.way == "fails" || d.s.values, t+": wrong values");
            }
        }
    }
    // 4b. A read that is to run in lent memory, was lent none, and says that nothing is cached: short of memory it is done as one with nothing passed, in as many
    // decompressions, read after read, and holds nothing between them; it says what it needs at ease, so that the next one can be lent that, and then runs in it as at ease.
    // Where the other is refused with the limit off, so is it, and where the CPU takes the other instead of a part of one chunk it is refused (its caller goes on with
    // nothing passed). One that doesn't say that nothing is cached goes on as ever, without rounds
    for(const Array &a : all){
        if((a.name != "z64" && a.name != "l128" && a.name != "shard" && a.name != "deep") || !mine()) continue;
        int inRounds = 0, onlyNowhere = 0, refused = 0;
        const uint64_t n = std::min({a.shape[0], a.shape[1], a.shape[2], (uint64_t)320});
        const Box b{&a, {0, 0, 0}, n};
        for(const char* const strict : {(const char*)nullptr, "1"}){
            setTo("CPPZARR_GPU_STRICT", strict);
            GpuZarrScratch nowhere, maybe;
            nowhere.keep = maybe.keep = false;
            nowhere.nothingCached = true;
            gpuReleaseBuffers();
            passed = &nowhere;
            const Did ease = one(b, 2000, nullptr);
            const uint64_t needs = nowhere.needed;
            check(ease.s.err.empty() && ease.s.values && needs && !nowhere.tight, "lent nothing, "+text(b, 2000)+": "+ease.s.err);
            for(const size_t mib : {4, 12, 20, 30, 40, 60, 80, 100, 140, 200}){
                const std::string t = std::string("lent nothing, ")+(strict ? "strict, " : "")+text(b, (double)mib)+": ";
                gpuReleaseBuffers();
                passed = nullptr;
                const Did plain = one(b, mib, "0");
                gpuReleaseBuffers();
                const bool onCpu = one(b, mib, nullptr).way == "CPU";
                gpuReleaseBuffers();
                passed = &nowhere;
                for(int i = 0; i < 3; i++){
                    const Did d = one(b, mib, nullptr);
                    const std::string u = t+"read "+std::to_string(i)+": ";
                    check(d.s.err.empty() == plain.s.err.empty() || (onCpu && !d.s.err.empty()), u+"\""+d.s.err+"\", with nothing passed \""+plain.s.err+"\"");
                    check(d.s.err.empty() ? d.s.values : d.s.err.find("Not enough GPU memory") != std::string::npos, u+"wrong values, or "+d.s.err);
                    check(!onCpu || !d.s.err.empty(), u+"on the GPU, "+std::to_string(d.s.s.counts[4])+" decompressions, where the CPU takes it with nothing passed");
                    check(!d.s.err.empty() || d.s.s.counts[4] == plain.s.s.counts[4], u+std::to_string(d.s.s.counts[4])+" decompressions, "+std::to_string(plain.s.s.counts[4])+" with nothing passed");
                    check(d.s.s.libBytes <= own, u+std::to_string(d.s.s.libBytes)+" bytes held after it");
                    check(!d.s.err.empty() || d.s.s.counts[4] <= ease.s.s.counts[4] || (nowhere.tight && nowhere.needed >= needs), u+"needed "+std::to_string(nowhere.needed)+", "+std::to_string(needs)+" at ease; tight "+std::to_string(nowhere.tight));
                }
                refused += !plain.s.err.empty();
                if(!plain.s.err.empty() || onCpu || plain.s.s.counts[4] <= ease.s.s.counts[4]) continue;
                inRounds++;
                passed = &maybe;
                gpuReleaseBuffers();
                const Did other = one(b, mib, nullptr);
                check(other.s.err.empty() ? other.s.values : other.s.err.find("Not enough GPU memory") != std::string::npos, t+"nothing said of a cache: "+other.s.err);
                onlyNowhere += !other.s.err.empty();
                // (the program finds idle memory: a block of what the last read said it needs)
                GpuZarrScratch block;
                block.keep = false;
                Ptr at = 0;
                standinProgram(1);
                standinFree(size_t(8) << 30);
                const int bad = cuMemAlloc_v2(&at, nowhere.needed);
                standinProgram(0);
                check(!bad, t+"no block");
                standinLend(at, nowhere.needed);
                block.base = (void*)(uintptr_t)at;
                block.bytes = nowhere.needed;
                passed = &block;
                const Did d = one(b, mib, nullptr);
                check(d.s.err.empty() && d.s.values && block.used && !block.tight && d.s.s.counts[4] == ease.s.s.counts[4], t+"then lent "+std::to_string(nowhere.needed)+" bytes: "+d.s.err+", used "+std::to_string(block.used)+", tight "+
                      std::to_string(block.tight)+", "+std::to_string(d.s.s.counts[4])+" decompressions, "+std::to_string(ease.s.s.counts[4])+" at ease");
                standinTake(at);
                standinProgram(1);
                cuMemFree_v2(at);
                standinProgram(0);
            }
        }
        setTo("CPPZARR_GPU_STRICT", nullptr);
        passed = nullptr;
        std::printf("lent nothing, %s: %d levels where a read needs more decompressions than at ease, at %d of them refused where nothing is said of a cache; %d refused whatever is passed\n", a.name.c_str(), inRounds, onlyNowhere, refused);
        check(inRounds >= 2 && onlyNowhere && refused, "lent nothing, "+a.name+": hardly any level tells the ways apart");
    }
    // 5. A damaged chunk on this way: the read fails and names it; and the next read is right
    gpuReleaseBuffers();
    const Did bad = one(Box{&all.back(), {0, 0, 0}, 224}, 6, "2"), after = one(Box{&all[4], {0, 0, 0}, 224}, 6, "2");
    check(bad.s.err.find("0.1.0") != std::string::npos, "a damaged chunk: \""+bad.s.err+"\"");
    check(after.s.err.empty() && after.s.values, "after it: "+after.s.err);
    // 6. In turn, short and with room, in one process: right every time, and with room on the GPU again
    for(int i = 0; i < 12 && !job; i++){
        const Array &a = all[(size_t)i%9];
        const bool room = i%3 == 2;
        const Did d = one(Box{&a, {5, 3, 1}, 224}, room ? 2000 : i%3 ? 40 : 4, nullptr);
        check(d.s.err.empty() && d.s.values && (!room || d.way == "GPU" || a.content == "r"), "in turn, "+std::to_string(i)+", "+a.name+": "+d.way+" "+d.s.err);
    }
    // 7. A driver that has less than it says: the choice for the GPU was wrong, and the read is done all the same
    for(const Array &a : all){
        if(a.name == "damaged") continue;
        for(const size_t mib : {4, 30, 70}) for(const size_t lie : {8, 60, 1000}){
            if((!full && (mib != 30 || lie != 60)) || !mine()) continue;
            gpuReleaseBuffers();
            standinLie(lie*MiB);
            for(int i = 0; i < 2; i++){
                const Did d = one(Box{&a, {1, 2, 3}, 200}, mib, nullptr);
                check(d.s.err.empty() && d.s.values, std::to_string(lie)+" MiB fewer than said, "+text(Box{&a, {1, 2, 3}, 200}, (double)mib)+": "+d.s.err);
            }
            standinLie(0);
        }
    }
    // and one that refuses the smallest part, which it said it has room for: of 4 chunks it is halved, and stays on the GPU two chunks a decompression where
    // those have room; of 2 it goes to the CPU, also where one alone would have room. What has room: as the same
    // driver gives it to a read that never goes to the CPU
    for(const Array &a : all){
        if((a.name != "z64" && a.name != "deep") || !mine()) continue;
        const uint64_t c = a.chunk, at = c-32;
        const Box four{&a, {at, at, 0}, 64}, two{&a, {at, 0, 0}, 64};
        // (the chunks of the first two by two, along either axis)
        const std::vector<Box> pairs{two, {&a, {at, c, 0}, 64}, {&a, {0, at, 0}, 64}, {&a, {c, at, 0}, 64}};
        long halved = 0, toCpu = 0, singly = 0;
        auto refused = [&](const Box &b, const size_t mib, const char* const how){
            gpuReleaseBuffers();
            standinLie(1000*MiB);
            const Did d = one(b, mib, how);
            standinLie(0);
            return d;
        };
        // (decompressions of the read that stays on the GPU; 0: it is refused)
        auto alone = [&](const Box &b, const size_t mib){ const Did d = refused(b, mib, "0"); return d.s.err.empty() ? d.s.s.counts[4] : 0; };
        for(size_t mib = 2; mib <= (full ? 100 : 80); mib += 2){
            const bool fits4 = alone(four, mib) == 1;
            const long of2 = alone(two, mib);
            bool fitPairs = true;
            for(const Box &b : pairs) fitPairs = fitPairs && alone(b, mib) == 1;
            const std::string t = "the smallest part refused, "+a.name+", "+std::to_string(mib)+" MiB, ";
            const Did d4 = refused(four, mib, nullptr), d2 = refused(two, mib, nullptr);
            check(d4.s.err.empty() && d4.s.values && d2.s.err.empty() && d2.s.values, t+"4 and 2 chunks: "+d4.s.err+" "+d2.s.err);
            const long n = d4.s.s.counts[4];
            const bool gpu = d4.way == "GPU", cpu = d4.way == "CPU";
            check(fits4 ? gpu && n == 1 : fitPairs ? gpu && n == 2 : (gpu && n <= 2) || cpu, t+"4 chunks"+(fits4 ? ", room for all: " : fitPairs ? ", room for 2: " : ": ")+d4.way+", "+std::to_string(n)+" decompressions");
            halved += !fits4 && gpu && n == 2;
            check(of2 == 1 ? d2.way == "GPU" && d2.s.s.counts[4] == 1 : d2.way == "CPU", t+"2 chunks"+(of2 == 1 ? ", room for both: " : ": ")+d2.way+", "+std::to_string(d2.s.s.counts[4])+" decompressions");
            toCpu += of2 != 1;
            singly += of2 == 2;
            if(fits4) break;
        }
        std::printf("the smallest part refused, %s: 4 chunks halved at %ld sizes; 2 to the CPU at %ld, at %ld of them with room for one\n", a.name.c_str(), halved, toCpu, singly);
        check(halved > 0 && toCpu > 0 && singly > 0, "the smallest part refused, "+a.name+": each way taken");
    }
    // 8. The whole call on the CPU, with all the room there is: nothing decompressed or kept on the GPU
    for(const Array &a : all){
        if(a.name == "damaged" || !mine()) continue;
        gpuReleaseBuffers();
        const Did d = one(Box{&a, {1, 2, 3}, 224}, 2000, "3");
        check(d.s.err.empty() && d.s.values && !d.s.s.counts[4] && !d.s.s.counts[0] && d.s.s.libBytes == own, "all on the CPU, "+a.name+": "+d.way+" "+d.s.err);
    }
    // Chunks that are parts of their own, as large ones are: smaller parts serve those one by one where one alone has room, and they stay on the GPU
    setTo("CPPZARR_GPU_LIMIT", nullptr);
    setTo("CPPZARR_GPU_PART_MB", "0.4");
    for(const Array &a : all){
        if((a.name != "z64" && a.name != "l128") || !mine()) continue;
        const long chunks = a.chunk == 64 ? 64 : 8;
        int alone = 0;
        for(size_t mib = 1; mib <= 24; mib++){
            // (the short test: sizes at which one alone has room; and 5 and 7 MiB, which only the room in front of and behind the decoded blocks leaves too small)
            const bool noRoom = a.chunk == 64 && (mib == 5 || mib == 7);
            if(!full && (a.chunk == 64 ? !noRoom && mib != 9 && mib != 11 : mib != 10 && mib != 12 && mib != 14)) continue;
            const Box b{&a, {1, 2, 3}, 200};
            gpuReleaseBuffers();
            setTo("CPPZARR_GPU_ROUNDS", "0");
            one(b, mib, "0");
            const Did parts = one(b, mib, "0");
            setTo("CPPZARR_GPU_ROUNDS", nullptr);
            gpuReleaseBuffers();
            one(b, mib, nullptr);
            const Did d = one(b, mib, nullptr);
            check(d.s.err.empty() && d.s.values, "one to a part, "+text(b, (double)mib)+": "+d.s.err);
            if(noRoom) check(parts.way != "GPU" && d.way == "CPU" && !d.s.s.counts[4], "one to a part, "+text(b, (double)mib)+": no room for one alone, but "+d.way+", "+parts.way+" in smaller parts");
            if(parts.way != "GPU") continue;
            alone += parts.s.s.counts[4] >= chunks;
            check(d.way == "GPU", "one to a part, "+text(b, (double)mib)+": "+d.way+", in smaller parts on the GPU in "+std::to_string(parts.s.s.counts[4])+" batches");
        }
        std::printf("one to a part, %s: at %d sizes\n", a.name.c_str(), alone);
        check(alone > 0, "one to a part, "+a.name+": never one alone");
    }
    setTo("CPPZARR_GPU_PART_MB", nullptr);
    // 9. Pinned memory: after 100 reads short of GPU memory (6, in the short test) as after the first, and no more than a part's 64 MB with its tables and a quarter to spare, or a chunk
    for(const Array &a : all){
        if(a.name != "z64" && a.name != "raw" && a.name != "big" && a.name != "none") continue;
        if(!mine()) continue;
        gpuReleaseBuffers();
        // (of z64 and raw 64 MB and more, stored and decoded together)
        const Box b{&a, {0, 0, 0}, a.shape[0]};
        size_t first = 0;
        const int last = a.name == "z64" ? (full ? 99 : 5) : full ? 9 : 3;
        for(int i = 0; i <= last; i++){
            withValues = !i || i == last;
            const Did d = one(b, 6, "2");
            check(d.s.err.empty() && d.s.values && (d.way == "CPU" || a.cname == "none"), "pinned memory, "+a.name+", read "+std::to_string(i)+": "+d.way+" "+d.s.err);
            if(!i) first = d.s.s.libPinned;
            check(d.s.s.libPinned == first && (!i || !d.s.s.counts[5]), "pinned memory, "+a.name+", read "+std::to_string(i)+": "+std::to_string(d.s.s.libPinned/MiB)+" MiB, "+std::to_string(first/MiB)+" after the first");
        }
        withValues = true;
        std::printf("pinned memory of reads on the CPU, %s: %zu MiB\n", a.name.c_str(), first/MiB);
        check(first <= 90*MiB, "pinned memory, "+a.name+": "+std::to_string(first/MiB)+" MiB");
    }
    // The bytes of a part that goes to the CPU after they were read stay, also where the pinned buffer they lie in has to grow for the decoded ones
    for(const Array &a : all){
        if(a.name != "z64" && (!full || (a.name != "mix" && a.name != "sum"))) continue;
        if(!mine()) continue;
        setTo("CPPZARR_GPU_PART_MAX_MB", "200");
        gpuReleaseBuffers();
        const Did d = one(Box{&a, {0, 0, 0}, 320}, 6, "2");
        setTo("CPPZARR_GPU_PART_MAX_MB", nullptr);
        check(d.s.err.empty() && d.s.values && d.way == "CPU" && d.s.s.libPinned > 80*MiB, "a pinned buffer that grows, "+a.name+": "+d.way+", "+std::to_string(d.s.s.libPinned/MiB)+" MiB, "+d.s.err);
    }
    // 10. Any reads in any order, on a device whose room changes: right, never refused, and each leaves no less memory than the same read in smaller parts from the
    // same state would, nor any where that fails
    {
        uint32_t x = 77;
        auto dice = [&](const uint64_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (uint64_t)(x%n); };
        for(int q = 0; q < sequences; q++){
            struct Do { Box b; size_t room; };
            std::vector<Do> todo;
            size_t room = dice(120);
            const bool chosen = full || q == 1 || q == 5;
            for(int i = 0; i < 6; i++){
                const Array &a = all[dice(all.size()-1)];
                if(!dice(3)) room = dice(120);
                const uint64_t n = 64+dice(130);
                todo.push_back({Box{&a, {dice(a.shape[0]-n+1), dice(a.shape[1]-n+1), dice(a.shape[2]-n+1)}, n}, room});
            }
            if(!chosen || !mine()) continue;
            std::vector<Did> now;
            for(size_t upTo = 0; upTo <= todo.size(); upTo++){
                // (first all as they are; then up to each read, that one in smaller parts)
                gpuReleaseBuffers();
                withValues = !upTo;
                for(size_t i = 0; i < (upTo ? upTo : todo.size()); i++){
                    const bool last = upTo && i+1 == upTo;
                    if(last) setTo("CPPZARR_GPU_ROUNDS", "0");
                    const Did d = one(todo[i].b, todo[i].room, last ? "0" : nullptr);
                    setTo("CPPZARR_GPU_ROUNDS", nullptr);
                    const std::string t = "sequence "+std::to_string(q)+", read "+std::to_string(i)+": "+text(todo[i].b, (double)todo[i].room)+": ";
                    if(!upTo){
                        check(d.s.err.empty() && d.s.values, t+(d.s.err.empty() ? "wrong values" : d.s.err));
                        counts->onCpu += d.way == "CPU";
                        counts->kept += d.way == "CPU" && d.s.s.libBytes > own;
                        now.push_back(d);
                    }
                    else if(last && !d.s.err.empty()){
                        // (where smaller parts fail: no more than the same read holds without the limit, and nothing where that fails too)
                        gpuReleaseBuffers();
                        Did r = d;
                        for(size_t k = 0; k < upTo; k++) r = one(todo[k].b, todo[k].room, k+1 == upTo ? "0" : nullptr);
                        check((r.s.err.empty() || now[i].way == "CPU") && now[i].s.s.libBytes <= std::max(r.s.err.empty() ? r.s.s.libBytes : 0, own),
                              t+now[i].way+", "+now[i].s.list+" held, "+r.s.list+" without the limit "+r.s.err);
                    }
                    else if(last) check(now[i].s.s.libBytes <= std::max(d.s.s.libBytes, own), t+now[i].way+", "+now[i].s.list+" held, "+d.s.list+" by smaller parts");
                }
            }
        }
        withValues = true;
    }
    // 12. Two threads that read at once, short of memory: right, and none refused
    for(const size_t mib : {4, 30, 90}){
        if(!mine()) continue;
        gpuReleaseBuffers();
        setTo("CPPZARR_GPU_LIMIT", nullptr);
        roomOf(mib*MiB);
        std::atomic<long> wrong{0};
        std::string said[2];
        const Ptr was = out;
        std::vector<std::thread> t;
        for(int k = 0; k < 2; k++) t.emplace_back([&, k](){
            cuCtxSetCurrent((void*)(uintptr_t)0xC0);
            for(int i = 0; i < 8; i++){
                const Box b{&all[(size_t)(i+4*k)%9], {(uint64_t)(3*i), 5, 7}, 160};
                const Ptr to = was+(Ptr)k*2*160*160*160;
                std::string e;
                if(!(e = read(b, to)).empty()) said[k] = text(b, (double)mib)+": "+e;
                else if(!right(b, to)) wrong++;
            }
        });
        for(auto &h : t) h.join();
        check(said[0].empty() && said[1].empty() && !wrong, "two threads, "+std::to_string(mib)+" MiB: "+std::to_string(wrong)+" wrong; "+said[0]+" "+said[1]);
        check(!standinBadWhat()[0], std::string("two threads: ")+standinBadWhat());
    }
    return failed;
}
// One read again and again, chunks that hold little beside chunks that hold much (in a corner, in stripes): loop k is a few other reads on one device,
// then the read twelve times on another. At the end no more than 8 MiB less memory is left than smaller parts leave from there, or from an empty library if that is less;
// or smaller parts, too, leave no more once they start from that end
bool loop(const std::vector<Array> &all, const uint32_t k){
    uint32_t x = (k+1)*2654435761u;
    if(!x) x = 1;
    auto dice = [&](const uint64_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (uint64_t)(x >> 3)%n; };
    for(int i = 0; i < 8; i++) dice(2);
    auto boxOf = [&](const Array &a){
        Box b{&a, {0, 0, 0}, (2+dice(256/a.chunk-1))*a.chunk};
        for(int d = 0; d < 3; d++) b.at[d] = dice((a.shape[d]-b.n)/(a.chunk/2)+1)*(a.chunk/2);
        return b;
    };
    std::vector<Box> before;
    for(uint64_t n = dice(4); n; n--) before.push_back(boxOf(all[dice(all.size())]));
    const Box b = boxOf(all[dice(all.size())]);
    const size_t first = 10*MiB+dice(110*1024)*1024, then = 24*MiB+dice(260*1024)*1024;
    double left[4] = {0, 0, 0, 0};
    std::string lists[4], there;
    bool served = true;
    // (0: smaller parts; 1: in rounds; 2: smaller parts, from an empty library; 3: smaller parts after 1)
    auto over = [&](){ return left[1]+8.01 < std::min(left[0], left[2]); };
    for(const int way : {0, 1, 2, 3}){
        if(way == 3 && (!served || !over())) break;
        gpuReleaseBuffers();
        rounds(true);
        standinFree(first);
        for(const Box &o : before) step(o);
        char t[120] = "";
        standinList(t, sizeof(t));
        there = t;
        roomOf(then);
        // (the same device, its library's buffers let go)
        if(way == 2) gpuReleaseBuffers();
        if(way == 3){ rounds(true); for(int i = 0; i < 12; i++) step(b); }
        rounds(way == 1);
        for(int i = 0; i < 12; i++){
            const Step s = step(b);
            if(way == 1) check(s.err.empty() || !served, "loop "+std::to_string(k)+": refused in rounds alone: "+s.err);
            else if(!way) served = served && s.err.empty();
            left[way] = (double)s.s.free/MiB;
            lists[way] = s.list;
        }
    }
    rounds(true);
    if(!served) return true;
    counts->loops++;
    if(left[1] < left[0]) counts->loopsLess++;
    if(over()) counts->loopsOver++;
    const bool ok = !over() || left[1]+8.01 >= left[3];
    char t[160];
    std::snprintf(t, sizeof(t), ": %.1f MiB left in the end, by smaller parts %.1f, from an empty library %.1f, from this end %.1f; ", left[1], left[0], left[2], left[3]);
    check(ok, "loop "+std::to_string(k)+", "+text(b, (double)then/MiB)+t+lists[1]+" and "+lists[0]+", there "+there);
    return ok;
}
// A read served with some free memory is served with more, by steps of 0.25 MiB over 16 MiB: each from an empty library, then each after the one before it;
// where the driver serves its last page and where it does not
void more(const std::vector<Array> &all, const int job, const int jobs){
    rounds(true);
    int kind = 0;
    for(const Array &a : all) for(const uint64_t n : {(uint64_t)256, (uint64_t)320}) for(const int page : {1, 0}){
        if(a.shape[2] < n || (n > 256 && !longForm()) || kind++%jobs != job) continue;
        standinLastPage(page);
        const Box b{&a, {0, 0, 0}, n};
        size_t least = 0;
        for(size_t f = 3*MiB; !least && f < 400*MiB; f += MiB/4){ gpuReleaseBuffers(); standinFree(f); if(step(b).err.empty()) least = f; }
        const std::string t = "more memory, "+a.name+" "+std::to_string(n)+"^3"+(page ? "" : ", not the last page")+": served with "+std::to_string(least/1024)+" KiB, ";
        check(least > 0, t);
        for(const int kept : {0, 1}){
            gpuReleaseBuffers();
            standinFree(least);
            for(int i = 0; i < 64; i++){
                if(!kept){ gpuReleaseBuffers(); standinFree(least+i*(MiB/4)); }
                Step s = step(b);
                counts->mores++;
                const std::string why = s.err;
                // (refused by the device without the library's buffers too: too small for the read)
                if(!why.empty() && kept){ gpuReleaseBuffers(); s = step(b); }
                check(why.empty() || (kept && !s.err.empty()), t+"refused "+std::to_string(i)+" steps above"+(kept ? ", after a read with a little less: " : ": ")+why);
                standinFree(s.s.free+MiB/4);
            }
        }
    }
    standinLastPage(1);
}
// One chunk of 128^3 after 256^3 of small ones, again and again, on a device that never gives its last page: the buffers of the small ones would do for it but
// for one, and that one is refused where it needs that page. Then the read makes them all anew, and stays on the GPU
const Array* smallChunks = nullptr;
void inTurn(const std::vector<Array> &all){
    const Array* one = nullptr;
    for(const Array &a : all) if(a.name == "sb") one = &a;
    const char* const was = std::getenv("CPPZARR_GPU_PART_MB");
    const std::string mb = was ? was : "";
    unsetenv("CPPZARR_GPU_PART_MB");
    rounds(true);
    standinLastPage(0);
    withValues = true;
    standinPlace(1);
    long refused = 0;
    for(size_t mib = 24; mib < 30; mib++){
        gpuReleaseBuffers();
        roomOf(mib*MiB);
        for(int i = 0; i < 5; i++) for(const Array* const a : {smallChunks, one}){
            const Step r = step(Box{a, {0, 0, 0}, a == one ? 128u : 256u});
            check(r.err.empty() && r.values && !r.s.bad && r.s.counts[1] <= 1, "two arrays in turn, not the last page, "+std::to_string(mib)+" MiB, "+a->name+", time "+std::to_string(i+1)+": "+std::to_string(r.s.counts[1])+" buffers refused, "+
                  (r.values ? "" : "wrong values, ")+(r.s.bad ? standinBadWhat() : "")+r.err);
            refused += i > 1 && r.s.counts[1];
        }
    }
    check(refused > 0, "two arrays in turn, not the last page: no buffer refused");
    std::printf("two arrays in turn, not the last page: %ld reads refused a buffer and served\n", refused);
    withValues = false;
    standinPlace(0);
    standinLastPage(1);
    setTo("CPPZARR_GPU_PART_MB", was ? mb.c_str() : nullptr);
}
// Ten reads of one place in a row with the same room, in parts a quarter of the usual size at the most (CPPZARR_GPU_PART_MB): from the third on rounds make no
// buffer more than smaller parts do, but for at least as many decompressions fewer, and what they do and leave comes to rest where it does in smaller
// parts; and no less memory is free at any moment than smaller parts from the same state leave at theirs
int settle(const std::vector<Array> &all, const std::vector<Array> &regions, const std::vector<Array> &swept, const uint32_t seed, const int sequences, const int job, const int jobs){
    setenv("CPPZARR_GPU_PART_MB", "8", 1);
    start();
    // (as in run: neither on the CPU)
    setTo("CPPZARR_GPU_LIMIT", "0");
    for(const Array &a : all){ standinFree(4000*MiB); const Step w = step(Box{&a, {0, 0, 0}, 128}); check(w.err.empty(), "warm-up, "+a.name+": "+w.err); }
    for(const std::vector<Array>* const more : {&regions, &swept}) for(const Array &a : *more){ standinFree(4000*MiB); const Step w = step(Box{&a, {0, 0, 0}, 128}); check(w.err.empty() && w.values, "warm-up, "+a.name+": "+w.err); }
    withValues = false;
    standinPlace(0);
    int kind = 0;
    for(const Array &a : all) for(const uint64_t n : {(uint64_t)160, (uint64_t)224, (uint64_t)256}) for(const size_t mib : settleAt){
        if((n > 160 && !longForm()) || kind++%jobs != job) continue;
        uint32_t x = (uint32_t)(mib*2654435761u+n)|1;
        Box b{&a, {0, 0, 0}, n};
        for(int d = 0; d < 3; d++){
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            b.at[d] = x%((a.shape[d]-n)/a.chunk+1)*a.chunk;
        }
        const std::string t = "ten times, "+text(b, (double)mib);
        std::vector<Step> r[2];
        for(const int way : {0, 1}){
            gpuReleaseBuffers();
            rounds(way != 0);
            for(int i = 0; i < 10; i++){ roomOf(mib*MiB); r[way].push_back(step(b)); }
        }
        long made[2] = {0, 0}, calls[2] = {0, 0}, changes[2] = {0, 0};
        bool fails = false;
        std::string said[2];
        for(const int w : {0, 1}) for(int i = 0; i < 10; i++){
            const Step &s = r[w][i];
            said[w] += std::to_string(s.s.counts[0])+"/"+std::to_string(s.s.counts[4])+(s.err.empty() ? " " : "! ");
            fails = fails || (!w && !s.err.empty());
            if(i < 2) continue;
            made[w] += s.s.counts[0];
            calls[w] += s.s.counts[4];
            if(i > 2 && (s.s.counts[4] != r[w][i-1].s.counts[4] || std::strcmp(s.list, r[w][i-1].list))) changes[w]++;
        }
        if(fails) continue;
        counts->ten++;
        const std::string both = "buffers made/decompressions "+said[1]+"in rounds, "+said[0]+"in smaller parts";
        check(made[1]-made[0] <= std::max<long>(0, calls[0]-calls[1]), t+": "+both);
        check(!changes[1] || changes[0], t+": no rest: "+both);
        for(const int last : {1, 4}){
            gpuReleaseBuffers();
            Step w;
            for(int i = 0; i <= last; i++){ rounds(i < last); roomOf(mib*MiB); w = step(b); }
            check(!w.err.empty() || r[1][last].s.low >= w.s.low, t+", read "+std::to_string(last+1)+": "+std::to_string(r[1][last].s.low/MiB)+" MiB free at the least, "+std::to_string(w.s.low/MiB)+" by smaller parts from the same state");
        }
    }
    more(swept, job, jobs);
    if(!job) inTurn(all);
    for(size_t i = (size_t)job; i < loopsAt.size(); i += jobs) loop(regions, loopsAt[i]);
    for(uint32_t i = (uint32_t)job; i < (uint32_t)sequences*4; i += (uint32_t)jobs) loop(regions, seed*100000+i);
    return failed;
}
// The checks of one process: of every jobs-th kind of read and sequence from the job-th on
int run(std::vector<Array> &all, const uint32_t seed, const int sequences, const int job, const int jobs){
    if(!job) mayDipItself();
    uint32_t x = seed;
    auto dice = [&](const uint64_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return (uint64_t)(x%n); };
    auto from = [&](const uint64_t k){ x = (seed+1)*2654435761u^(uint32_t)(k*40503u+977); if(!x) x = 1; for(int i = 0; i < 8; i++) dice(2); };
    start();
    // (rounds against smaller parts: neither on the CPU)
    setTo("CPPZARR_GPU_LIMIT", "0");
    auto boxOf = [&](const Array &a, const uint64_t n){ return Box{&a, {dice(a.shape[0]-n+1), dice(a.shape[1]-n+1), dice(a.shape[2]-n+1)}, n}; };
    // (nvCOMP's parts started, with room)
    from(0);
    for(const Array &a : all) if(a.name != "damaged"){ const Step w = step(boxOf(a, 128)); check(w.err.empty() && w.values, "warm-up, "+a.name+": "+w.err); }
    // (and the streams of a context, which the driver takes memory for once and keeps: also the one of the second part in flight)
    setTo("CPPZARR_GPU_PART_MB", "1");
    setTo("CPPZARR_GPU_PART_MAX_MB", "4");
    for(const Array &a : all) if(a.name == "l128"){ const Step w = step(Box{&a, {0, 0, 0}, 224}); check(w.err.empty() && w.values, "warm-up in parts, "+a.name+": "+w.err); }
    setTo("CPPZARR_GPU_PART_MB", nullptr);
    setTo("CPPZARR_GPU_PART_MAX_MB", nullptr);
    StandinState warm;
    standinState(&warm, 0);
    // The same reads both ways; after each: no less memory left than by smaller parts, right values, none refused that those serve
    struct Do { Box b; size_t room; };
    std::vector<Step> was, now, smaller;
    enum How { InRounds, Smaller, LastSmaller, LastTelling, LookingTwice, LastOwn };
    auto go = [&](const std::vector<Do> &todo, const How how, const size_t n){
        std::vector<Step> r;
        gpuReleaseBuffers();
        // (values in the first run alone: the others are for the memory that smaller parts leave)
        withValues = how == InRounds;
        standinPlace(withValues);
        for(size_t i = 0; i < n; i++){
            rounds(how != Smaller && (how != LastSmaller || i+1 < n));
            if(how == LastTelling && i+1 == n) setenv("CPPZARR_GPU_ROUNDS", "2", 1);
            if(how == LastOwn && i+1 == n) setenv("CPPZARR_GPU_ROUNDS", "4", 1);
            if(how == LookingTwice) setenv("CPPZARR_GPU_ROUNDS", "3", 1);
            const bool same = roomOf(todo[i].room);
            r.push_back(step(todo[i].b));
            r.back().same = same;
        }
        withValues = true;
        standinPlace(1);
        return r;
    };
    // (reads that mayDip allows if the rule applied to them. That is asked after everything else in this process: a read that is made to fail for it changes
    // what the library keeps. Memory and values are those of passes without it)
    struct Dip { std::vector<Do> todo; size_t i; std::string text; double temp; };
    std::vector<Dip> dips;
    double temp = 3.21; // (as standinTemp has it)
    auto byTheRule = [&](){
        for(const Dip &d : dips){
            standinTemp(d.temp);
            const bool own = go(d.todo, LastOwn, d.i+1).back().err.find("makes new buffers of its own") != std::string::npos;
            check(own, d.text);
            counts->own += own;
        }
        standinTemp(3.21);
    };
    // alone: each read against one in smaller parts that starts from what the reads before it left in rounds (else: from what they left in smaller parts)
    auto both = [&](const std::vector<Do> &todo, const std::string &what, const bool alone){
        now = go(todo, InRounds, todo.size());
        check(now.back().s.streams == warm.streams, what+": "+std::to_string(now.back().s.streams)+" streams, "+std::to_string(warm.streams)+" before");
        was = go(todo, Smaller, todo.size());
        bool served = true;
        for(size_t i = 0; alone && i < todo.size(); i++){
            // (on devices of the same size, as long as smaller parts serve every read)
            served = served && was[i].err.empty();
            if(served && now[i].same && was[i].same){
                counts->history[now[i].s.free < was[i].s.free ? 0 : now[i].s.free == was[i].s.free ? 1 : 2]++;
                (now[i].s.free < was[i].s.free ? counts->lessMiB : counts->moreMiB) += (long)((now[i].s.free < was[i].s.free ? was[i].s.free-now[i].s.free : now[i].s.free-was[i].s.free)/MiB);
            }
            if(i) was[i] = go(todo, LastSmaller, i+1).back();
        }
        smaller = was;
        // (reads of one size anywhere: from what the reads before left too, but counted against the ones in smaller parts throughout)
        if(what == "same size") for(size_t i = 1; i < todo.size(); i++) was[i] = go(todo, LastSmaller, i+1).back();
        bool before = true;
        for(size_t i = 0; i < todo.size(); i++){
            const std::string t = what+", read "+std::to_string(i)+": "+text(todo[i].b, (double)(todo[i].room/MiB));
            check(!was[i].err.empty() || now[i].err.empty(), t+": refused in rounds alone: "+now[i].err);
            check(now[i].values, t+": wrong values");
            // (reads of one size: nor than the ones in smaller parts throughout, as long as those have served every read before: one that they refuse
            // leaves them nothing, and the rounds that serve it the buffers they keep. From the same state, the bound itself: every read, below)
            if(what == "same size" && i && before) check(!smaller[i].err.empty() || now[i].s.free >= smaller[i].s.free, t+": "+std::to_string(now[i].s.free/MiB)+" MiB left, "+std::to_string(smaller[i].s.free/MiB)+
                                               " by smaller parts throughout; "+now[i].list+" and "+smaller[i].list+", before "+now[i-1].list+" and "+smaller[i-1].list);
            before = before && smaller[i].err.empty();
            check(!was[i].err.empty() || now[i].s.free >= was[i].s.free, t+": "+std::to_string(now[i].s.free/MiB)+" MiB left, "+std::to_string(was[i].s.free/MiB)+
                  " by smaller parts; "+now[i].list+" and "+was[i].list+", before "+(i ? now[i-1].list : "")+" and "+(i ? was[i-1].list : ""));
            // (nor less at any moment of the read than smaller parts from the same state leave at their least)
            if((alone || !i || what == "same size") && was[i].err.empty() && now[i].s.low < was[i].s.low){
                const std::string low = t+": "+std::to_string(now[i].s.low/MiB)+" MiB free at the least, "+std::to_string(was[i].s.low/MiB)+" by smaller parts";
                if(mayDip(now[i].s, was[i].s, true)) dips.push_back({todo, i, low, temp});
                else check(false, low);
            }
            check(!now[i].s.bad && !was[i].s.bad, t+": "+standinBadWhat());
        }
    };

    // How a part is done, looked at twice before it is done so: the read itself fails if a look changes anything, and does the same to the driver as with
    // one look, but for the second one's question for the free memory
    auto twice = [&](const std::vector<Do> &todo, const std::string &what){
        const std::vector<Step> o = go(todo, LookingTwice, todo.size());
        for(size_t i = 0; i < todo.size(); i++){
            const std::string t = what+", looking twice, read "+std::to_string(i)+": "+text(todo[i].b, (double)(todo[i].room/MiB));
            check(o[i].err == now[i].err, t+": \""+o[i].err+"\", \""+now[i].err+"\" with one look");
            check(!std::strcmp(o[i].list, now[i].list) && o[i].s.free == now[i].s.free && o[i].s.low == now[i].s.low, t+": "+o[i].list+", "+now[i].list+" with one look");
            for(int k = 0; k < 6; k++) check(k == 3 ? o[i].s.counts[k] >= now[i].s.counts[k] : o[i].s.counts[k] == now[i].s.counts[k], t+": count "+std::to_string(k)+" "+std::to_string(o[i].s.counts[k])+", "+std::to_string(now[i].s.counts[k])+" with one look");
            counts->looks += o[i].s.counts[3] > now[i].s.counts[3];
        }
    };

    // 1. The same read again and again on a short device, and reads of the same size anywhere: where smaller parts make buffers at each read,
    // rounds make none from the third on, and ask for the free memory once
    int kind = 0;
    for(const Array &a : all) for(const uint64_t n : {(uint64_t)160, (uint64_t)224}) for(const size_t mib : std::vector<size_t>{16, 24, 46, 80, 130, 190}) for(const int moves : {0, 1}){
        if(a.name == "damaged") continue;
        // (numbered as in the long form, so that both read the same places)
        const int k = kind++;
        if((!longForm() && (n > 160 || mib > 80)) || k/2%jobs != job) continue;
        from((uint64_t)k+1);
        std::vector<Do> todo;
        for(int i = 0; i < (moves ? 6 : 4); i++) todo.push_back({i && !moves ? todo[0].b : boxOf(a, n), mib*MiB});
        both(todo, moves ? "same size" : "same read", false);
        for(size_t i = 2; i < todo.size(); i++){
            if(!smaller[i].err.empty() || !now[i].err.empty() || !smaller[i].s.counts[0]) continue;
            // (long streams take no round more for the buffers that are there, so reads that move make more of them: not in this sum)
            if(moves && a.name == "deep") continue;
            counts->reads[moves]++;
            counts->smaller[moves] += smaller[i].s.counts[0];
            counts->rounds[moves] += now[i].s.counts[0];
            if(now[i].s.counts[0]) continue;
            counts->none[moves]++;
            check(now[i].s.counts[3] <= 1, text(todo[i].b, (double)mib)+": "+std::to_string(now[i].s.counts[3])+" questions for the free memory");
        }
    }

    // 2. Any reads in any order on a device whose room changes
    for(int q = job; q < sequences; q += jobs){
        from(100000+(uint64_t)q);
        std::vector<Do> todo;
        size_t room = (16+dice(200))*MiB;
        for(int i = 0; i < 6; i++){
            if(!dice(4)) room = (16+dice(300))*MiB;
            todo.push_back({boxOf(all[dice(all.size()-1)], 64+dice(161)), room});
        }
        // (every third one with a size call of nvCOMP's that says less than the frames of its zstd chunks need)
        standinTemp(temp = q/jobs%3 == 1 ? 0.2 : 3.21);
        both(todo, "sequence "+std::to_string(q), true);
        twice(todo, "sequence "+std::to_string(q));
        standinTemp(temp = 3.21);
    }
    // (and reads of two parts or more, moving, on a device with room for about one)
    for(int q = job; q < (longForm() ? sequences/12 : 1); q += jobs){
        from(200000+(uint64_t)q);
        std::vector<Do> todo;
        const Array &a = all[dice(3)];
        const uint64_t n = 236+dice(21);
        const size_t room = (90+dice(130))*MiB;
        for(int i = 0; i < 14; i++) todo.push_back({boxOf(a, n), room});
        both(todo, "loop "+std::to_string(q), true);
    }
    // (and with long streams, whose rounds are dear: no more decompressions in all than the same reads in smaller parts)
    for(size_t k = (size_t)job; k < (longForm() ? 6 : 1); k += jobs){
        const size_t mib = std::vector<size_t>{70, 90, 118, 150, 178, 230}[k];
        const Array* deep = nullptr;
        for(const Array &a : all) if(a.name == "deep") deep = &a;
        from(300000+k);
        std::vector<Do> todo;
        for(int i = 0; i < 10; i++) todo.push_back({boxOf(*deep, 256), mib*MiB});
        both(todo, "long streams", false);
        long calls[2] = {0, 0};
        for(size_t i = 0; i < todo.size(); i++){ calls[0] += was[i].s.counts[4]; calls[1] += now[i].s.counts[4]; }
        check(calls[0] > 0 && calls[1] <= calls[0], "long streams, "+std::to_string(mib)+" MiB: "+std::to_string(calls[1])+" decompressions, "+std::to_string(calls[0])+" in smaller parts");
        // (nor in any one read after a smaller one, whose buffers are there, from the same state)
        for(size_t i = 0; i < todo.size(); i++) todo[i].b = boxOf(*deep, i%2 ? 256 : 100+dice(120));
        now = go(todo, InRounds, todo.size());
        for(size_t i = 1; i < todo.size(); i++){
            const Step w = go(todo, LastSmaller, i+1).back();
            check(!w.err.empty() || now[i].s.counts[4] <= w.s.counts[4], "long streams, "+text(todo[i].b, (double)mib)+", read "+std::to_string(i)+": "+std::to_string(now[i].s.counts[4])+" decompressions, "+
                  std::to_string(w.s.counts[4])+" in smaller parts from the same state");
        }
    }
    // (nor, after a smaller one, a round more than from nothing so as to keep its buffers, which other streams may take)
    if(!job){
        const Array* deep = nullptr;
        for(const Array &a : all) if(a.name == "deep") deep = &a;
        for(const size_t mib : {56, 64}) for(const uint64_t n : {144, 176}){
            const Do small{Box{deep, {0, 0, 0}, n}, mib*MiB}, large{Box{deep, {0, 0, 0}, 224}, mib*MiB};
            const Step from = go({large}, InRounds, 1).back(), then = go({small, large}, InRounds, 2).back();
            check(from.err.empty() && then.err.empty() && from.s.counts[4] > 0 && then.s.counts[4] <= from.s.counts[4], "long streams, "+std::to_string(mib)+" MiB, 224^3 after "+std::to_string(n)+"^3: "+
                  std::to_string(then.s.counts[4])+" decompressions, "+std::to_string(from.s.counts[4])+" from nothing; "+then.list+"; "+from.err+then.err);
        }
    }
    // 3. The free memory within a few MiB of what the whole part takes, where the driver may refuse what seems to fit (its last page, or not):
    // whole or in rounds, and no buffer made from the second read on
    // (but where what smaller parts would hold cannot be told, which the read says when asked: then the very same as in smaller
    // parts, after one question more for the free memory)
    for(int c = 0; c < (longForm() ? 3 : 2); c++){
        if(c%jobs != job) continue;
        const Box b{&all[c < 2 ? 0 : 4], {0, 0, 0}, c < 2 ? 240u : 224u};
        const std::string t0 = "just below"+std::string(c ? ", not the last page" : "");
        standinLastPage(1);
        gpuReleaseBuffers();
        rounds(true);
        roomOf(900*MiB);
        const Step w = step(b);
        const size_t takes = 900*MiB-w.s.free;
        check(w.err.empty() && takes > 40*MiB && takes < 900*MiB, t0+": the whole part takes "+std::to_string(takes/MiB)+" MiB");
        standinLastPage(!c);
        for(const int half : longForm() ? std::vector<int>{-10, -6, -5, -4, -3, -2, -1, 0, 1, 2} : std::vector<int>{-10, -4, 1}){
            const std::vector<Do> todo(4, Do{b, (size_t)((long)takes+half*(long)(MiB/2))});
            both(todo, t0+", "+std::to_string(half), true);
            twice(todo, t0+", "+std::to_string(half));
            bool untold = false;
            // (a refusal of what seemed to fit is expected: the driver refuses once, and the rounds follow)
            check(now[0].s.counts[1] <= 1, t0+", "+std::to_string(half)+", the first read: "+std::to_string(now[0].s.counts[1])+" buffers refused");
            for(size_t i = 1; i < todo.size(); i++){
                const std::string t = t0+", "+std::to_string(half)+", "+text(b, (double)todo[i].room/(double)MiB)+", read "+std::to_string(i)+": ";
                check(now[i].err.empty(), t+now[i].err);
                if(!now[i].s.counts[0]) continue;
                const std::string said = go(todo, LastTelling, i+1).back().err;
                check(said.find("cannot be told") != std::string::npos, t+std::to_string(now[i].s.counts[0])+" buffers made; "+said);
                untold = true;
                for(int k = 0; k < 6; k++) check(now[i].s.counts[k] == was[i].s.counts[k]+(k == 3), t+"count "+std::to_string(k)+" "+std::to_string(now[i].s.counts[k])+", "+std::to_string(was[i].s.counts[k])+" in smaller parts");
                check(!std::strcmp(now[i].list, was[i].list), t+now[i].list+", "+was[i].list+" in smaller parts");
            }
            counts->sizes++;
            if(untold) counts->untold++;
        }
        standinLastPage(1);
    }
    // 7. Reads whose smallest part has no room in smaller parts: served, a chunk a round at the least. The first two leave the memory that the
    // refused read leaves, all of it for the program; from the third on the buffers stay, no more than the read itself used; gpuReleaseBuffers starts anew
    int k7 = 0;
    for(const char* const name : {"z64", "z32", "shard", "mix", "gaps", "deep"}) for(const size_t mib : {14, 28, 40, 56}){
        if((mib > 14 && !longForm()) || k7++%jobs != job) continue;
        const Array* a = nullptr;
        for(const Array &v : all) if(v.name == name) a = &v;
        const Box b{a, {64, 0, 64}, 192};
        const std::string t = "past the smallest part, "+text(b, (double)mib)+": ";
        gpuReleaseBuffers();
        rounds(false);
        roomOf(mib*MiB);
        const Step refused = step(b);
        rounds(true);
        if(refused.err.empty()) continue;
        for(const int time : {0, 1}){
            gpuReleaseBuffers();
            size_t low = 0;
            for(int i = 0; i < 6; i++){
                roomOf(mib*MiB);
                const Step w = step(b);
                const std::string u = t+(time ? "after gpuReleaseBuffers, " : "")+"read "+std::to_string(i+1)+": ";
                check(w.err.empty(), u+w.err);
                check(w.values, u+"wrong values");
                check(!w.s.bad, u+standinBadWhat());
                if(!w.err.empty()) break;
                counts->past++;
                if(i < 2){
                    check(w.s.free == refused.s.free, u+std::to_string(w.s.free/MiB)+" MiB left, "+std::to_string(refused.s.free/MiB)+" by the refused read");
                    standinProgram(1);
                    Ptr mine = 0;
                    check(!cuMemAlloc_v2(&mine, refused.s.free/(2*MiB)*(2*MiB)), u+"the program's own request is refused");
                    if(mine) cuMemFree_v2(mine);
                    standinProgram(0);
                }
                if(i == 2) low = w.s.low;
                if(i >= 2) check(w.s.free >= low, u+std::to_string(w.s.free/MiB)+" MiB left, "+std::to_string(low/MiB)+" at the least while it ran");
                if(i >= 3) check(!w.s.counts[0], u+std::to_string(w.s.counts[0])+" buffers made");
            }
        }
    }
    if(job){ byTheRule(); return failed; }

    // 4. Room again: the buffers of rounds stay for one read more, then the whole part's are made; one read with room between short ones changes nothing
    rounds(true);
    {
        const Box b{&all[2], {3, 5, 7}, 224};
        gpuReleaseBuffers();
        for(int i = 0; i < 3; i++){ roomOf(46*MiB); step(b); }
        // (what the last read did, and the one before it, is told with a check that fails)
        std::string last = "none";
        auto next = [&](const size_t mib, const bool makes, const std::string &what){
            roomOf(mib*MiB);
            const Step s = step(b);
            const std::string did = std::to_string(mib)+" MiB: "+std::to_string(s.s.counts[0])+" buffers made, "+std::to_string(s.s.free/MiB)+" MiB left, "+s.list;
            check(s.err.empty() && s.values, "room again: "+s.err);
            check((s.s.counts[0] > 0) == makes, what+"; "+did+"; before: "+last);
            last = did;
        };
        next(46, false, "short: the buffers stay");
        next(900, false, "room once: the buffers stay");
        next(46, false, "short after room once: the buffers stay");
        next(900, false, "room once again: the buffers stay");
        next(900, true, "room twice: the whole part's buffers");
        next(900, false, "and they stay");
    }
    // 5. A chunk that only its decompression finds damaged, in the first of several rounds: the read fails and names it
    const Array &bad = all.back(), &whole = all[4];
    int inRounds = 0;
    for(const size_t mib : longForm() ? std::vector<size_t>{20, 26, 32, 40, 50, 60, 70, 80, 90, 100, 110} : std::vector<size_t>{26, 40, 60}){
        gpuReleaseBuffers();
        const std::string t = "a damaged chunk, "+std::to_string(mib)+" MiB: ";
        auto next = [&](const Array &a){ roomOf(mib*MiB); return step(Box{&a, {0, 0, 0}, 224}); };
        // (the undamaged array's read, in rounds where it decompresses more often than with all the room there is)
        roomOf(900*MiB);
        const long calls = step(Box{&whole, {0, 0, 0}, 224}).s.counts[4];
        gpuReleaseBuffers();
        next(whole);
        const Step before = next(whole);
        check(before.err.empty(), t+"before it: "+before.err);
        const Step s = next(bad);
        if(s.s.counts[4] > calls) inRounds++;
        check(s.err.find("0.1.0") != std::string::npos && s.err.find("damaged") != std::string::npos, t+"\""+s.err+"\"");
        const Step after = next(whole);
        check(after.err.empty() && after.values, t+"after it: "+after.err);
    }
    check(inRounds >= 2, "a damaged chunk: "+std::to_string(inRounds)+" of the reads of it were in rounds");
    // 6. Buffers of less than a page in two slots, which give back more together than one by one: no more held than by smaller parts.
    // (the device's memory set once, before the first read: what the small ones give back is the device's own count)
    {
        // (found by programs that also ask for memory of their own, 1 in 500)
        auto named = [&](const char* const name) -> const Array* { for(const Array &a : all) if(a.name == name) return &a; return &all[0]; };
        const Box first{named("raw"), {18, 59, 31}, 241}, second{named("even"), {48, 51, 13}, 246};
        for(size_t mib = 84; mib < 104; mib++){
            if(!longForm() && mib != 90 && mib != 92) continue;
            size_t left[2];
            bool refused[2];
            for(const int last : {0, 1}){
                gpuReleaseBuffers();
                standinFree(mib*MiB);
                rounds(true);
                const Step s = step(first);
                rounds(last != 0);
                const Step t = step(second);
                check(s.err.empty() && s.values && t.values, "small buffers, "+std::to_string(mib)+" MiB: "+s.err);
                refused[last] = !t.err.empty();
                left[last] = t.s.free;
            }
            if(refused[0]) continue;
            check(!refused[1], "small buffers, "+std::to_string(mib)+" MiB: refused in rounds alone");
            check(left[1] >= left[0], "small buffers, "+std::to_string(mib)+" MiB: "+std::to_string(left[1]/MiB)+" MiB left, "+std::to_string(left[0]/MiB)+" by smaller parts from the same state");
        }
        rounds(true);
    }
    byTheRule();
    return failed;
}
// Short sequences of reads after which one wrong choice of the rounds is seen: that a page more is left held than smaller parts leave, at the most, or, where they
// have no room for the read, than they leave then. Each read in the room given (roomOf). They depend on what each part needs: some show their choice with one or
// two rooms alone. If a check fails after a change of the parts, look for the room at which it shows again; don't move the number
struct Row { const char* name; uint64_t n; Vec at; size_t mib; };
struct Case { const char *what, *part; int page; std::vector<Row> rows; };
const std::vector<Case> cases{
    // (rooms of 41 to 45 show it)
    {"what smaller parts would hold in a second slot", "4", 1, {{"z64", 256, {0, 0, 0}, 44}, {"l128", 160, {0, 0, 0}, 44}}},
    // (12 alone)
    {"smaller parts after rounds in one read", "4", 0, {{"even", 256, {0, 0, 0}, 12}, {"even", 256, {0, 0, 0}, 12}, {"even", 256, {0, 0, 0}, 12}}},
    // (40 and 41)
    {"what a refusal beside kept buffers leaves", "8", 0, {{"z32", 128, {53, 7, 50}, 40}, {"z64", 192, {0, 8, 124}, 40}, {"z32", 96, {48, 139, 0}, 40}}},
    // (98 to 104)
    {"a slot that held the other's parts too", "8", 1, {{"l128", 160, {0, 0, 0}, 101}, {"even", 192, {75, 0, 0}, 101}, {"deep", 256, {0, 0, 0}, 101}, {"l128", 160, {0, 0, 0}, 101}, {"l128", 160, {0, 0, 0}, 101}}},
    // (these, or each one more)
    {"the pages of the small buffers", nullptr, 1, {{"deep", 160, {0, 0, 0}, 79}, {"z32", 256, {0, 0, 0}, 76}, {"z32", 256, {0, 0, 0}, 69}, {"z32", 256, {0, 0, 0}, 67}}},
    // (18 alone)
    {"one buffer too small", nullptr, 1, {{"l128", 96, {0, 0, 231}, 18}, {"mix", 128, {0, 0, 0}, 18}}},
    // (82 to 85)
    {"a part that fits whole, in turn with another", "8", 1, {{"z32", 256, {0, 0, 0}, 82}, {"deep", 160, {0, 0, 0}, 82}, {"z32", 256, {0, 0, 0}, 82}, {"deep", 160, {0, 0, 0}, 82}}},
    // (8 and 9)
    {"what the whole read may leave", "4", 1, {{"shard", 256, {0, 0, 0}, 9}, {"shard", 256, {0, 0, 0}, 9}, {"shard", 256, {0, 0, 0}, 9}, {"shard", 256, {0, 0, 0}, 9}}},
    // (32 and 33)
    {"a tiny last part", "4", 1, {{"shard", 160, {0, 0, 0}, 32}, {"shard", 160, {0, 0, 0}, 32}, {"shard", 160, {0, 0, 0}, 32}}},
};
const Array &named(const std::vector<Array> &all, const std::string &name){
    for(const Array &a : all) if(a.name == name) return a;
    std::printf("no array %s\n", name.c_str());
    std::fflush(stdout);
    _exit(9);
}
// (nvCOMP started for each kind of array)
void begin(const std::vector<Array> &all){
    start(384);
    setTo("CPPZARR_GPU_LIMIT", "0");
    rounds(true);
    for(const Array &a : all) if(a.name != "damaged"){ const Step w = step(Box{&a, {0, 0, 0}, 128}); check(w.err.empty() && w.values, "warm-up, "+a.name+": "+w.err); }
}
// The wait for the kernel that sets up nvCOMP's memory, before buffers are given back for the read's own: with a GPU that runs nothing any more it ends by the
// read's time limit. A free beside that kernel would wait without one, which the driver's stand-in notes as bad
int waits(const std::vector<Array> &all){
    setTo("CPPZARR_GPU_TIMEOUT", "1");
    begin(all);
    gpuReleaseBuffers();
    standinLastPage(1);
    const Box b{&named(all, "l128"), {0, 0, 0}, 256};
    roomOf(45*MiB);
    const Step first = step(b);
    check(first.err.empty() && first.values && !first.s.bad, "before the GPU stops: "+first.err+"; "+standinBadWhat());
    roomOf(30*MiB);
    standinStall(0);
    const std::string err = read(b);
    StandinState s;
    standinState(&s, 0);
    check(!err.empty() && !s.bad, "the GPU stopped, buffers to give back: \""+err+"\"; "+standinBadWhat());
    std::printf("the GPU stopped: \"%s\"\n", err.c_str());
    return failed;
}
int choices(const std::vector<Array> &all){
    const std::clock_t began = std::clock();
    begin(all);
    for(const Case &c : cases){
        setTo("CPPZARR_GPU_PART_MB", c.part);
        setTo("CPPZARR_GPU_PART_MAX_MB", c.part);
        standinLastPage(c.page);
        std::vector<Step> now, was;
        for(const bool on : {false, true}){
            gpuReleaseBuffers();
            rounds(on);
            withValues = on;
            for(const Row &r : c.rows){ roomOf(r.mib*MiB); (on ? now : was).push_back(step(Box{&named(all, r.name), r.at, r.n})); }
        }
        const std::string t = std::string(c.what)+": ";
        std::string told;
        for(size_t i = 0; i < now.size(); i++){
            check(now[i].err.empty() && now[i].values && !now[i].s.bad, t+"read "+std::to_string(i+1)+": "+now[i].err+"; "+standinBadWhat());
            const auto say = [](const Step &s){ return std::to_string(s.s.libBytes/MiB)+" MiB, "+std::to_string(s.s.counts[4])+" decompressions, "+std::to_string(s.s.counts[0])+" buffers made"+(s.err.empty() ? "" : ", refused"); };
            told += "\n  "+say(now[i])+"; in smaller parts "+say(was[i]);
        }
        std::printf("%s(%.1f s)%s\n", t.c_str(), (double)(std::clock()-began)/CLOCKS_PER_SEC, told.c_str());
        check(now.back().s.libBytes <= was.back().s.libBytes+2*MiB, t+"held at the end"+told);
        // (a second sign of three of them: at most one decompression more than in smaller parts, buffers that are kept in the end, and none let go in between)
        const std::string w = c.what;
        const size_t second = now.size() > 1 ? now[1].s.libBytes : 0;
        if(w == "a part that fits whole, in turn with another") check(now[2].s.counts[4] <= was[2].s.counts[4]+1, t+"decompressions of the third read"+told);
        if(w == "what the whole read may leave") check(now.back().s.counts[0]*2 <= now[0].s.counts[0], t+"buffers made by the last read"+told);
        if(w == "a tiny last part") check(second+2*MiB >= now.back().s.libBytes && second+2*MiB >= was[1].s.libBytes, t+"held after the second read"+told);
    }
    std::printf("single choices: %zu sequences, %.1f s of CPU time\n", cases.size(), (double)(std::clock()-began)/CLOCKS_PER_SEC);
    return failed;
}
// Large parts (roomForLarge in gpureadzarr.cpp): reads of many bytes, which go in parts of up to 256 MB where the GPU has plenty of memory and in parts of 64 as ever
// where it has not. Both are made 64 times smaller here (CPPZARR_GPU_PART_SCALE). As ever: with CPPZARR_GPU_PART_MAX_MB set to what the 64 is then
struct Loop { int parts[48]; long made[48], asked[48]; uint64_t calls[48]; size_t held[48], pinned[48]; long pins[48]; long placed; int lends, wrong; char what[240]; };
struct Lends { GpuZarrScratch s; GpuZarrScratch::Lender l; int lends = 0; };
// Reads side by side that meet for certain, however busy the machine is, reads of them: each waits in its first part until all are under way, and (both) in its second one until
// all have come that far, so that none is over before each has two parts in flight. For 30000 looks in a process at most, 1 ms apart: the test fails then
struct Meeting { std::atomic<int> reads{0}, under{0}, second{0}, looks{0}; std::atomic<bool> both{false}; };
Meeting met;
const int mostLooks = 30000;
thread_local int partsHere = 0;
void meet(const int reads, const bool both){
    met.reads = reads;
    met.both = both;
    met.under = met.second = partsHere = 0;
    standinEach([](const int kernel){
        const auto until = [](const std::atomic<int> &n){ while(n < met.reads && met.looks < mostLooks){ met.looks++; std::this_thread::sleep_for(std::chrono::milliseconds(1)); } };
        if(!kernel) met.under++;
        // (the kernel that checks runs once a part)
        if(kernel != 4) return;
        partsHere++;
        if(partsHere == 1) until(met.under);
        if(partsHere == 2 && met.both){ met.second++; until(met.second); }
    });
}
// A sequence of reads in a process of its own. most: CPPZARR_GPU_PART_MAX_MB, null: not set; before: called before read i, says which box it reads and sets the memory beside it
// (begun: nvCOMP has started before the first of them, whose memory is asked for once)
const Box* begun = nullptr;
Loop inProcess(const char* const most, const int reads, const bool lender, const std::function<Box(int)> &before){
    Loop* const f = static_cast<Loop*>(mmap(nullptr, sizeof(Loop), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
    if(f == MAP_FAILED) return Loop{};
    std::fflush(stdout);
    const pid_t p = fork();
    if(!p){
        start(320);
        setTo("CPPZARR_GPU_PART_MB", "0.5");
        setTo("CPPZARR_GPU_PART_SCALE", "0.015625");
        setTo("CPPZARR_GPU_PART_MAX_MB", most);
        Lends lent;
        lent.s.lender = &lent.l;
        lent.l.arg = &lent;
        lent.l.lend = [](void* const me, const GpuZarrScratch::Need*, GpuZarrScratch::Piece*) -> uint64_t { static_cast<Lends*>(me)->lends++; return 0; };
        lent.l.back = [](void*, uint64_t, uint64_t){};
        if(begun){
            standinFree(size_t(8) << 30);
            if(!step(*begun).values) f->wrong++;
            gpuReleaseBuffers();
        }
        if(lender) passed = &lent.s;
        for(int i = 0; i < reads; i++){
            const Box b = before(i);
            const uint64_t was = standinPlaced();
            const Step s = step(b);
            f->parts[i] = (int)s.s.counts[4];
            f->made[i] = s.s.counts[0];
            f->asked[i] = s.s.counts[3];
            f->calls[i] = standinCalls();
            f->held[i] = s.s.libBytes;
            f->pinned[i] = s.s.libPinned;
            f->pins[i] = s.s.counts[5];
            f->placed += standinPlaced() > was;
            if((!s.err.empty() || !s.values || s.s.bad) && !f->wrong++) std::snprintf(f->what, sizeof(f->what), "read %d: %s", i, !s.err.empty() ? s.err.c_str() : s.s.bad ? standinBadWhat() : "other values");
        }
        f->lends = lent.lends;
        _exit(0);
    }
    int st = 0;
    const bool ended = p > 0 && waitpid(p, &st, 0) == p && !st;
    Loop r = *f;
    munmap(f, sizeof(Loop));
    if(!ended){ r.wrong++; std::snprintf(r.what, sizeof(r.what), "the process ended by itself"); }
    return r;
}
int large(const std::string &dir){
    std::vector<Array> all{{"z64", "zstd", "q", 64, 0, {256, 256, 256}, {}, ""}, {"deep", "plain", "n", 64, 0, {256, 256, 256}, {}, ""}, {"gz", "gzip", "h", 64, 0, {256, 256, 256}, {}, ""},
                           {"lz", "lz4", "h", 64, 0, {256, 256, 256}, {}, ""}, {"zl", "zlib", "h", 64, 0, {256, 256, 256}, {}, ""}, {"none", "none", "h", 64, 0, {256, 256, 256}, {}, ""},
                           {"mix", "zstd", "rrzqzhr", 64, 0, {256, 256, 256}, {}, ""}, {"gaps", "plain", "nnnn-nn", 64, 0, {256, 256, 256}, {}, ""},
                           {"climb", "plain", "g", 64, 0, {256, 256, 256}, {}, ""}};
    // (written by a process of its own: this one never calls the library)
    for(Array &a : all) fill(a, dir);
    std::fflush(stdout);
    const pid_t w = fork();
    if(!w){ for(Array &a : all) write(a); _exit(0); }
    int st = 0;
    if(w < 0 || waitpid(w, &st, 0) != w || st){ std::printf("could not write the arrays\n"); return 1; }
    const char* const asEver = "1";
    const auto well = [](const Loop &l, const std::string &what){ check(!l.wrong, what+": "+std::to_string(l.wrong)+" reads wrong, "+l.what); };
    const auto told = [](const Loop &l, const int n){
        std::string s;
        for(int i = 0; i < n; i++) s += " "+std::to_string(l.parts[i])+"/"+std::to_string(l.made[i])+"/"+std::to_string(l.asked[i]);
        return s;
    };
    const auto sum = [](const long* const v, const int from, const int to){ long n = 0; for(int i = from; i < to; i++) n += v[i]; return n; };
    const size_t plenty = size_t(8) << 30;
    const bool full = longForm();
    // (each array in a process of its own)
    const auto one = [&](const size_t k){
        size_t limitOf = 0;
        const Box b{&all[k], {0, 0, 0}, 256};
        const std::string name = "large parts, "+all[k].name;
        std::fflush(stdout);
        const auto with = [&](const size_t beside){ return [=](int){ standinFree(beside); return b; }; };
        // (for comparisons call by call: a read that found nvCOMP's start short spares those of the next second the question)
        const auto apart = [&](const size_t beside){ return [=](const int i){ if(i && beside < 120*MiB) std::this_thread::sleep_for(std::chrono::milliseconds(1100)); standinFree(beside); return b; }; };
        // 0. Chunks missing: the fills take a slot before the read looks at the idle ones
        if(all[k].name == "gaps"){
            const int n = full ? 40 : 20;
            const Loop l = inProcess(nullptr, n, false, with(plenty)), e = inProcess(asEver, 3, false, with(plenty));
            well(l, name); well(e, name+", as ever");
            std::printf("%s:%s; as ever:%s\n", name.c_str(), told(l, 6).c_str(), told(e, 3).c_str());
            int others = 0;
            for(int i = 2; i < n; i++) others += l.parts[i] != l.parts[2];
            check(2*l.parts[2] < e.parts[2] && !others && !sum(l.made, 2, n) && !sum(l.asked, 2, n), name+": not large from the third read on, from the same buffers");
            return;
        }
        // 1. With room: large from the second part of the first read on, and from the first one of the later ones, whose kept buffers answer for it: no question, nothing made
        const Loop now = inProcess(nullptr, 6, false, with(plenty)), ever = inProcess(asEver, 6, false, with(plenty)), all4 = inProcess("4", 6, false, with(plenty));
        well(now, name); well(ever, name+", as ever"); well(all4, name+", 4 MB set");
        std::printf("%s: parts, buffers made, questions:%s; as ever:%s; all large:%s; %zu, %zu and %zu MiB held\n", name.c_str(), told(now, 6).c_str(), told(ever, 6).c_str(), told(all4, 6).c_str(), now.held[5]/MiB, ever.held[5]/MiB, all4.held[5]/MiB);
        // (parts of nothing compressed run no decompression: told by what is held)
        // (little pinned memory in all, and no nvCOMP: a part's chunks are decompressed behind its stored bytes, which stay where some of them are placed as they are stored)
        if(all[k].name == "mix"){
            const auto without = [&](const size_t room){ return [=](int){ setTo("CPPZARR_NVCOMP", "0"); standinFree(plenty); standinPinSum(room); return b; }; };
            const Loop free = inProcess(nullptr, 2, false, without(0));
            well(free, name+", without nvCOMP");
            std::string served;
            for(int i = 1; i <= 24; i++){
                const Loop l = inProcess(nullptr, 2, false, without(free.pinned[1]*i/20));
                served += l.wrong ? l.wrong > 1 ? 'x' : '-' : '+';
                check(std::string(l.what) != "other values", name+", without nvCOMP, "+std::to_string(5*i)+" % of its pinned memory: other values");
                if(l.wrong && std::string(l.what).find("cuMemHostAlloc") == std::string::npos) check(false, name+", without nvCOMP, "+std::to_string(5*i)+" % of its pinned memory: "+l.what);
            }
            std::printf("%s, without nvCOMP, pinned memory from 5 to 120 %% of the %zu KiB: %s\n", name.c_str(), free.pinned[1] >> 10, served.c_str());
            // (with nine tenths of it, less than its two slots pin at ease: what is let go is enough)
            check(served.find_first_not_of('+', 17) == std::string::npos, name+", without nvCOMP, little pinned memory in all: "+served);
        }
        // (each part a little larger than the one before: the buffers of the first large ones hold the others)
        if(all[k].name == "climb"){
            check(now.parts[1] == all4.parts[1] && now.made[0] <= 12 && !sum(now.made, 1, 6), name+": buffers made anew for parts a little larger:"+told(now, 6));
            return;
        }
        // (chunks of anything but zstd and the gzip codec: as ever, call by call, also with less and less memory)
        if(k > 2){
            const std::vector<size_t> sizes = full ? std::vector<size_t>{plenty, 4*all4.held[5], all4.held[5], ever.held[5], ever.held[5]/2} : std::vector<size_t>{plenty, all4.held[5], ever.held[5]/2};
            size_t same = 0;
            for(const size_t m : sizes){
                const Loop l = inProcess(nullptr, 3, false, apart(m)), e = inProcess(asEver, 3, false, apart(m));
                const bool equal = !l.wrong && !e.wrong && l.calls[0] == e.calls[0] && l.calls[2] == e.calls[2];
                if(!equal) std::printf("%s, %zu MiB beside each read:%s; as ever:%s\n", name.c_str(), m/MiB, told(l, 3).c_str(), told(e, 3).c_str());
                same += equal;
            }
            check(same == sizes.size() && now.calls[5] == ever.calls[5], name+": the same calls as ever at "+std::to_string(same)+" sizes of "+std::to_string(sizes.size()));
            // (after large parts of zstd chunks: its first part in their buffers, the others as ever)
            const Loop l = inProcess(nullptr, 6, false, [&](const int i){ standinFree(plenty); return i < 2 ? Box{&all[0], {0, 0, 0}, 256} : b; });
            well(l, name+", after zstd chunks");
            if(all[k].name == "mix") check(3*l.parts[5] > 2*ever.parts[5], name+", after zstd chunks: in "+std::to_string(l.parts[5])+" parts, as ever in "+std::to_string(ever.parts[5]));
            return;
        }
        check(now.parts[0] < ever.parts[0] && now.parts[0] >= all4.parts[0] && now.parts[1] == all4.parts[1] && now.parts[5] == all4.parts[1] && ever.parts[5] == ever.parts[0], name+": not large where there is room");
        check(now.asked[0] <= ever.asked[0]+1, name+": the first read asks more");
        check(now.made[0] <= ever.made[0]+4, name+": the first read makes more than one more set of buffers");
        check(!sum(now.made, 1, 6) && !sum(now.asked, 1, 6), name+": later reads make buffers or ask");
        // 2. The variable set: as set, whatever there is
        check(all4.parts[0] == all4.parts[5] && ever.parts[0] == ever.parts[5], name+": not as the variable says");
        // 3. With less and less memory: as ever from some size on, call by call, and that is where the buffers of two large parts and a quarter more are not there
        size_t least = 0, below = 0;
        int same = 0, others = 0;
        const size_t two = all4.held[5];
        for(size_t m = 4*two/MiB+128; m >= two/MiB/8; m = full ? m*17/20 : k ? m/2 : m*7/10){
            const Loop l = inProcess(nullptr, 3, false, apart(m*MiB)), e = inProcess(asEver, 3, false, apart(m*MiB));
            const std::string t = name+", "+std::to_string(m)+" MiB beside each read";
            well(l, t); well(e, t+", as ever");
            if(l.parts[0] < e.parts[0]){
                check(!below, t+": large again below a size that was not");
                least = m*MiB;
                others++;
            }
            else{
                if(!below) below = m*MiB;
                const bool equal = l.calls[0] == e.calls[0] && l.calls[1] == e.calls[1] && l.calls[2] == e.calls[2];
                check(equal, t+": as ever, but with other calls:"+told(l, 3)+"; as ever:"+told(e, 3));
                same += equal;
            }
        }
        std::printf("%s: large with %zu MiB, as ever with %zu; two parts hold %zu MiB; %d sizes with the same calls\n", name.c_str(), least/MiB, below/MiB, two/MiB, same);
        check(least && below >= two && same > 2 && others > 0, name+": another limit");
        limitOf = least;
        if(!least) return;
        const bool every = full || !k;
        const int turned = full ? 40 : 20;
        const auto turns = [&](const char* const what, const int from, const bool isLarge, const std::function<Box(int)> &f){
            const Loop l = inProcess(nullptr, turned, false, f);
            const std::string t = name+", "+std::to_string(turned)+" reads, "+what;
            well(l, t);
            std::printf("%s:%s\n", t.c_str(), told(l, 6).c_str());
            // (those in small parts: the 16th asks)
            check(!sum(l.made, from, turned) && sum(l.asked, from, turned) <= (isLarge ? 0 : 3), t+": "+std::to_string(sum(l.made, from, turned))+" buffers made and "+std::to_string(sum(l.asked, from, turned))+" questions after the first two");
            for(int i = from; i < turned; i++) if((l.parts[i] == all4.parts[1]) != isLarge){ check(false, t+": read "+std::to_string(i)+" in "+std::to_string(l.parts[i])+" parts"); break; }
        };
        // (from here on with nvCOMP started. Its limit, to a 50th: more than the buffers of two large parts hold, and at most twice that)
        const Box one{&all[k ? 0 : 1], {0, 0, 0}, 128};
        const Box own{b.a, {0, 0, 0}, 128};
        begun = &own;
        least = 2*two;
        below = two;
        while(least-below > least/50){
            const size_t m = below+(least-below)/2;
            const Loop l = inProcess(nullptr, 1, false, with(m));
            (l.parts[0] < ever.parts[0] ? least : below) = m;
        }
        const int sides[2] = {inProcess(nullptr, 1, false, with(two)).parts[0], inProcess(nullptr, 1, false, with(2*two)).parts[0]};
        std::printf("%s: with nvCOMP started, large with %zu MiB, as ever with %zu\n", name.c_str(), least/MiB, below/MiB);
        check(sides[0] == ever.parts[0] && sides[1] < ever.parts[0], name+": another limit with nvCOMP started");
        // 4. The memory of a device of one size: a little above the limit, a little below; and what the program holds changing between the reads by a tenth
        // (total: with what the library holds)
        const size_t total = below+(least-below)/2;
        if(every) turns("a little above the limit", 2, true, [&](int){ roomOf(total*21/20); return b; });
        if(full) turns("a little below the limit", 2, false, [&](int){ roomOf(total*19/20); return b; });
        if(every) turns("a tenth above and below in turn", 2, true, [&](const int i){ roomOf(total*(i%2 ? 9 : 11)/10); return b; });
        turns("a tenth below and above in turn", 2, false, [&](const int i){ roomOf(total*(i%2 ? 11 : 9)/10); return b; });
        // 5. Kept buffers with nothing free beside them
        if(every) turns("nothing free beside its buffers", 2, true, [&](const int i){ standinFree(i > 1 ? 0 : plenty); return b; });
        // 6. The room gone between the question and the buffers: as ever from there on, on the GPU and nobody asked
        int gone = 0;
        for(size_t m = ever.held[5]/MiB+8; m < two/MiB; m += std::max<size_t>(8, two/MiB/6)) for(const bool lender : {false, true}){
            const Loop l = inProcess(nullptr, 6, lender, [&](const int i){ roomOf(m*MiB); standinLie(i ? 0 : 4*two); return b; });
            const std::string t = name+", "+std::to_string(m)+" MiB where more is said"+(lender ? ", with a lender" : "");
            well(l, t);
            std::printf("%s:%s\n", t.c_str(), told(l, 6).c_str());
            check(!l.placed && !l.lends, t+": "+std::to_string(l.placed)+" reads on the CPU, "+std::to_string(l.lends)+" questions to the lender");
            check(l.parts[1] == ever.parts[1] && l.parts[5] == ever.parts[1] && !sum(l.made, 3, 6), t+": not as ever afterwards");
            gone += l.parts[0] > all4.parts[1];
        }
        check(gone > 1, name+": the room gone "+std::to_string(gone)+" times");
        // (and with the memory of the kernels still to come, which the driver gives up for a buffer that has no room else: taken by the program while the first
        // part runs, or there from the start. No read fails that is served in parts as ever)
        static size_t leaves = 0;
        for(const bool midway : {true, false}) if(midway || full){
            int kept = 0, dips = 0;
            for(size_t m = 0; m < 3*two; m += full ? MiB : 3*two/(k ? 9 : 18)){
                leaves = m;
                const auto taken = [&](int){ standinFree(midway ? plenty : m); standinArea(6*MiB); standinBefore(4, midway ? +[]{ standinFree(leaves); } : nullptr); return b; };
                const Loop l = inProcess(nullptr, 2, false, taken), e = inProcess(asEver, 2, false, taken);
                check(!l.wrong || e.wrong, name+", "+std::to_string(m/MiB)+" MiB left "+(midway ? "while the first part runs: " : "from the start: ")+l.what);
                kept += !l.wrong && !e.wrong;
                dips += !l.wrong && l.parts[0] > all4.parts[1]+1;
            }
            std::printf("%s, the kernels' memory, %s: %d sizes served, %d of them not in large parts\n", name.c_str(), midway ? "midway" : "from the start", kept, dips);
            check(kept > 4 && dips, name+", the kernels' memory: "+std::to_string(kept)+" sizes served, "+std::to_string(dips)+" not in large parts");
        }
        // (pinned memory refused to a large part: as ever from there on)
        int refused = 0;
        // (2.5 MiB: what a part as ever needs, but not a quarter more)
        std::vector<size_t> most{5*MiB, 3*MiB, 2560 << 10, 2304 << 10};
        if(full) for(size_t m = 8*MiB; m >= MiB/2; m = m*19/20) most.push_back(m);
        for(const size_t m : most){
            const auto pins = [&](int){ standinFree(plenty); standinPinMost(m); return b; };
            const Loop l = inProcess(nullptr, 4, false, pins), e = inProcess(asEver, 4, false, pins);
            const std::string t = name+", at most "+std::to_string(m >> 10)+" KiB pinned at once";
            check(!l.wrong || (e.wrong && m < 2560 << 10), t+": "+l.what);
            if(e.wrong || l.parts[3] == all4.parts[1]) continue;
            refused++;
            std::printf("%s:%s; %zu KiB pinned, as ever %zu\n", t.c_str(), told(l, 4).c_str(), l.pinned[3] >> 10, e.pinned[3] >> 10);
            check(l.parts[1] == e.parts[1] && l.parts[3] == e.parts[3] && !l.placed, t+": not as ever afterwards");
        }
        check(refused > 0, name+": pinned memory refused "+std::to_string(refused)+" times");
        // (what the slots have pinned already serves the smaller parts, nothing new: a read before leaves enough for one of those and too little for a large one)
        if(k == 2){
            const Loop l = inProcess(nullptr, 2, false, [&](const int i){ standinFree(plenty); standinPinMost(i ? 1792 << 10 : 0); return i ? b : Box{&all[1], {0, 0, 0}, 153}; });
            well(l, name+", pinned memory refused from the second read on");
            std::printf("%s, pinned memory refused from the second read on:%s; %ld and %ld pieces pinned\n", name.c_str(), told(l, 2).c_str(), l.pins[0], l.pins[1]);
            check(!l.pins[1] && l.parts[1] == ever.parts[1], name+", pinned memory refused from the second read on: "+std::to_string(l.pins[1])+" pieces pinned, "+std::to_string(l.parts[1])+" parts");
        }
        // (no room for what the parts need beside what a smaller read has left pinned: that goes)
        {
            // (64 KiB beside, for a slot's few results)
            const size_t room = ever.pinned[5]*9/10+(64 << 10);
            const Loop l = inProcess(nullptr, 3, false, [&](const int i){ standinFree(plenty); standinPinSum(room); return i ? b : Box{b.a, {0, 0, 0}, 64}; });
            well(l, name+", little pinned memory in all");
            std::printf("%s, %zu KiB pinned at most in all:%s; %zu, %zu and %zu KiB pinned\n", name.c_str(), room >> 10, told(l, 3).c_str(), l.pinned[0] >> 10, l.pinned[1] >> 10, l.pinned[2] >> 10);
        }
        // 7. The buffers let go by a short read: as ever, until the 16th of such reads finds half as much again as the limit, or the buffers are released
        if(full || k == 1){
            const Loop back = inProcess(nullptr, 48, false, [&](const int i){
                if(i == 46) gpuReleaseBuffers();
                // (short: in one part, for which there is no room beside the buffers kept)
                const bool shorter = i%2 && i < 46;
                setTo("CPPZARR_GPU_PART_MB", shorter ? "64" : "0.5");
                setTo("CPPZARR_GPU_PART_MAX_MB", shorter ? "64" : nullptr);
                roomOf(shorter ? two : 3*total);
                return b;
            });
            well(back, name+", short reads between");
            std::printf("%s, short reads between:%s\n", name.c_str(), told(back, 48).c_str());
            int sets = 0;
            for(int i = 0; i < 46; i += 2) sets += back.parts[i] < ever.parts[1];
            // (z64's go in rounds in the short read's buffers, as ever)
            check(back.parts[0] < ever.parts[0] && back.parts[2] == ever.parts[1] && back.parts[30] == ever.parts[1] && sets == (k ? 2 : 1), name+": large "+std::to_string(sets)+" times between 23 short reads");
            check(back.parts[47] == all4.parts[1], name+": not large again once the buffers were released");
        }
        // (refused at the first read, then with memory free: the 17th at the latest. And again after 16 where there is not half as much again)
        for(const bool enough : {true, false}) if(full || (enough ? k == 2 : !k)){
            const int n = full ? 40 : 18;
            const Loop l = inProcess(nullptr, n, false, [&](const int i){ roomOf(!i ? total*8/10 : enough ? 2*total : total*27/20); return b; });
            const std::string t = name+", refused at the first read, then "+(enough ? "twice" : "1.35 times")+" the limit";
            well(l, t);
            std::printf("%s:%s\n", t.c_str(), told(l, n).c_str());
            check(l.parts[15] == ever.parts[1] && (l.parts[17] == all4.parts[1]) == enough && (l.parts[n-1] == all4.parts[1]) == enough && sum(l.asked, 1, n) <= (enough ? 4 : 3) && (enough || !sum(l.made, 1, n)),
                  t+": "+std::to_string(sum(l.asked, 1, n))+" questions and "+std::to_string(sum(l.made, 1, n))+" buffers");
        }
        // 8. Large reads in turn with small and with short ones: no more buffers and questions than as ever but for a set at the first and one at the 17th
        for(const bool isShort : {false, true}) if(full || (isShort ? k == 1 : !k)){
            const int n = full ? 40 : 20;
            const auto f = [&](const int i){ roomOf(isShort && i%2 ? 24*MiB : plenty); return i%2 ? one : b; };
            const Loop l = inProcess(nullptr, n, false, f), e = inProcess(asEver, n, false, f);
            const std::string t = name+", in turn with "+(isShort ? "short" : "small")+" reads";
            well(l, t); well(e, t+", as ever");
            std::printf("%s: %ld buffers made, %ld questions; as ever %ld and %ld\n", t.c_str(), sum(l.made, 0, n), sum(l.asked, 0, n), sum(e.made, 0, n), sum(e.asked, 0, n));
            check(sum(l.made, 0, n) <= sum(e.made, 0, n)+16 && sum(l.asked, 0, n) <= sum(e.asked, 0, n)+8, t+": more buffers or questions");
        }
        if(!every) return;
        // 9. Smaller reads first: their buffers hold the first part, so the device is asked, once
        const Loop later = inProcess(nullptr, 12, false, [&](const int i){ standinFree(plenty); return i < 3 ? Box{b.a, {0, 0, 0}, 192} : b; });
        well(later, name+", after smaller reads");
        check(later.parts[4] == all4.parts[1] && !sum(later.asked, 5, 12) && !sum(later.made, 6, 12), name+", after smaller reads:"+told(later, 12));
        // (and those of another array's large parts, which do not hold this one's first part: with too little free as ever, the CPU not asked)
        const Box other{&all[1], {0, 0, 0}, 256};
        if(!k) for(const size_t m : {plenty, ever.held[5]+8*MiB}){
            const Loop l = inProcess(nullptr, 10, true, [&](const int i){ standinFree(i < 3 ? plenty : m); return i < 3 ? other : b; });
            const std::string t = name+", after another array's large parts, "+std::to_string(m/MiB)+" MiB free";
            well(l, t);
            std::printf("%s:%s; %zu MiB held\n", t.c_str(), told(l, 10).c_str(), l.held[9]/MiB);
            check(!l.placed && !l.lends, t+": on the CPU, or the lender asked");
            check(l.parts[4] == (m == plenty ? all4 : ever).parts[1] && !sum(l.made, 6, 10) && !sum(l.asked, 6, 10), t+": not in the parts it has room for, or not from the same buffers");
        }
        // 10. In memory of the program's: as ever
        const auto inLent = [&](const char* const most){
            return inProcess(most, 2, false, [&](int){
                static GpuZarrScratch s;
                static Ptr p = 0;
                if(!p){ standinProgram(1); cuMemAlloc_v2(&p, 4*two); standinProgram(0); standinLend(p, 4*two); }
                s.base = (void*)(uintptr_t)p;
                s.bytes = 4*two;
                s.keep = false;
                passed = &s;
                standinFree(plenty);
                return b;
            });
        };
        const Loop lent = inLent(nullptr), was = inLent(asEver);
        well(lent, name+", in lent memory");
        check(lent.parts[0] == was.parts[0] && lent.calls[1] == was.calls[1], name+", in lent memory: not as ever");
        // 11. Two at once
        std::fflush(stdout);
        const pid_t p = fork();
        if(!p){
            start(320);
            setTo("CPPZARR_GPU_PART_MB", "0.5");
            setTo("CPPZARR_GPU_PART_SCALE", "0.015625");
            const size_t bytes = 2*b.n*b.n*b.n;
            Ptr second = 0;
            standinProgram(1);
            cuMemAlloc_v2(&second, bytes);
            standinProgram(0);
            standinLend(second, bytes);
            int bad = 0;
            for(const size_t m : {plenty, 3*two, 2*two, two}){
                roomOf(m);
                std::atomic<int> wrong{0};
                std::vector<std::thread> at;
                for(const Ptr to : {out, second}) at.emplace_back([&, to]{
                    cuCtxSetCurrent((void*)(uintptr_t)0xC0);
                    for(int i = 0; i < 4; i++){
                        const std::string e = read(b, to);
                        if(!e.empty() || !right(b, to)){ if(!wrong++) std::printf("two at once: %s\n", e.empty() ? "other values" : e.c_str()); }
                    }
                });
                for(std::thread &t : at) t.join();
                StandinState s;
                standinState(&s, 1);
                std::printf("%s, two at once, %zu MiB: %ld parts, %ld buffers made, %ld questions, %zu MiB held\n", name.c_str(), m/MiB, s.counts[4], s.counts[0], s.counts[3], s.libBytes/MiB);
                bad += wrong+(s.bad != 0);
            }
            std::fflush(stdout);
            _exit(bad != 0);
        }
        int end = 0;
        check(p > 0 && waitpid(p, &end, 0) == p && !end, name+": two at once");
        // 12. Reads side by side, turn after turn, after one alone in large parts: from the second turn on as with today's parts. Then alone again: large by the 17th
        struct Turns { long parts[40], made[40], asked[40]; int wrong; size_t held; char what[200]; };
        // (equal: reads of the whole array at once, small: a thread of small reads beside one of them; then alone reads of the whole one after the other)
        const auto sideBySide = [&](const char* const most, const int equal, const bool small, const size_t total, const int n, const int alone){
            Turns* const f = static_cast<Turns*>(mmap(nullptr, sizeof(Turns), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
            if(f == MAP_FAILED){ Turns none{}; none.wrong = 1; return none; }
            std::fflush(stdout);
            const pid_t p = fork();
            if(!p){
                start(320);
                setTo("CPPZARR_GPU_PART_MB", "0.5");
                setTo("CPPZARR_GPU_PART_SCALE", "0.015625");
                setTo("CPPZARR_GPU_PART_MAX_MB", most);
                std::vector<Ptr> to{out};
                standinProgram(1);
                while((int)to.size() < equal+small){
                    Ptr q = 0;
                    cuMemAlloc_v2(&q, 2*b.n*b.n*b.n);
                    standinLend(q, 2*b.n*b.n*b.n);
                    to.push_back(q);
                }
                standinProgram(0);
                std::mutex says;
                const auto one = [&](const Box &x, const Ptr at){
                    const std::string e = read(x, at);
                    if(e.empty() && right(x, at)) return;
                    std::lock_guard<std::mutex> g(says);
                    if(!f->wrong++) std::snprintf(f->what, sizeof(f->what), "%s", e.empty() ? "other values" : e.c_str());
                };
                // (nvCOMP started before, as in the rows above)
                standinFree(plenty);
                one(b, out);
                gpuReleaseBuffers();
                standinFree(total);
                one(b, out);
                StandinState s;
                standinState(&s, 1);
                for(int turn = 0; turn < n+alone; turn++){
                    const int now = turn < n ? equal : 1;
                    // (in the first turn the memory may be short, and one may wait for the others' end)
                    meet(now, turn || total == plenty);
                    std::atomic<int> ready{0};
                    std::atomic<bool> over{false};
                    std::vector<std::thread> at;
                    for(int t = 0; t < now; t++) at.emplace_back([&, t]{
                        cuCtxSetCurrent((void*)(uintptr_t)0xC0);
                        ready++;
                        while(ready < now) std::this_thread::yield();
                        one(b, to[(size_t)t]);
                    });
                    std::thread beside;
                    if(small && turn < n) beside = std::thread([&]{
                        cuCtxSetCurrent((void*)(uintptr_t)0xC0);
                        while(!over) one(Box{b.a, {0, 0, 0}, 64}, to.back());
                    });
                    for(std::thread &t : at) t.join();
                    over = true;
                    if(beside.joinable()) beside.join();
                    standinState(&s, 1);
                    f->wrong += s.bad != 0;
                    if(met.looks >= mostLooks && !f->wrong++) std::snprintf(f->what, sizeof(f->what), "the reads of turn %d did not meet", turn);
                    f->parts[turn] = s.counts[4];
                    f->made[turn] = s.counts[0];
                    f->asked[turn] = s.counts[3];
                    f->held = s.libBytes;
                }
                _exit(0);
            }
            int end = 0;
            const bool ended = p > 0 && waitpid(p, &end, 0) == p && !end;
            Turns got = *f;
            munmap(f, sizeof(Turns));
            if(!ended && !got.wrong++) std::snprintf(got.what, sizeof(got.what), "the process ended by itself");
            return got;
        };
        const auto row = [](const Turns &t, const int n){
            std::string s;
            for(int i = 0; i < n; i++) s += " "+std::to_string(t.parts[i])+"/"+std::to_string(t.made[i])+"/"+std::to_string(t.asked[i]);
            return s+"; "+std::to_string(t.held/MiB)+" MiB held";
        };
        struct Way { const char* what; int equal; bool small; size_t total; };
        for(const Way &w : {Way{"three at once, 1.3 times the limit", 3, false, least*13/10}, Way{"two at once, hardly room", 2, false, least+8*MiB}, Way{"two at once, room for all", 2, false, plenty}, Way{"beside a thread of small reads", 1, true, plenty}}){
            const Turns l = sideBySide(nullptr, w.equal, w.small, w.total, 12, 0), e = sideBySide(asEver, w.equal, w.small, w.total, 12, 0);
            const std::string t = name+", "+w.what;
            std::printf("%s:%s; as ever:%s\n", t.c_str(), row(l, 12).c_str(), row(e, 12).c_str());
            check(!l.wrong && !e.wrong, t+": "+(l.wrong ? l.what : e.what));
            if(w.small) continue;
            // (the first turn is not compared: where the others join a large read in it, its buffers cannot be freed beside their GPU work, and memory may run short once)
            bool same = true;
            for(int i = 1; i < 12; i++) same = same && l.parts[i] == e.parts[i];
            check(same, t+": not in the parts as ever from the second turn on");
            // (which slot a part comes to is up to the threads, as ever: each slot's buffer of stored bytes may grow once more)
            for(const Turns* const x : {&l, &e}) check(sum(x->asked, 2, 12) <= 2*w.equal && sum(x->made, 2, 12) <= 2*w.equal, t+": questions or buffers from the third turn on"+(x == &e ? ", as ever" : ""));
        }
        {
            const Turns l = sideBySide(nullptr, 2, false, plenty, 4, 18);
            std::printf("%s, two at once, then alone:%s\n", name.c_str(), row(l, 22).c_str());
            check(!l.wrong && l.parts[4] == ever.parts[1] && l.parts[4+16] == all4.parts[1] && !l.made[21] && !l.asked[21], name+", two at once, then alone: not large by the 17th read "+l.what);
        }
        // 13. A large read that others join. After its first part (go), by two like it: the memory is short for all three in that turn, and from the next one on they go as with
        // today's parts, with no more held. By a small one that ends before it: the next read goes as ever, and the 16th after looks again
        static std::atomic<int> go, back;
        const auto joined = [&](const char* const most, const bool small, const size_t total, const int n){
            Turns* const f = static_cast<Turns*>(mmap(nullptr, sizeof(Turns), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
            if(f == MAP_FAILED){ Turns none{}; none.wrong = 1; return none; }
            std::fflush(stdout);
            const pid_t p = fork();
            if(!p){
                start(320);
                setTo("CPPZARR_GPU_PART_MB", "0.5");
                setTo("CPPZARR_GPU_PART_SCALE", "0.015625");
                setTo("CPPZARR_GPU_PART_MAX_MB", most);
                std::vector<Ptr> to{out, 0, 0};
                standinProgram(1);
                for(size_t t = 1; t < 3; t++){ cuMemAlloc_v2(&to[t], 2*b.n*b.n*b.n); standinLend(to[t], 2*b.n*b.n*b.n); }
                standinProgram(0);
                std::mutex says;
                const auto one = [&](const Box &x, const Ptr at){
                    const std::string e = read(x, at);
                    if(e.empty() && right(x, at)) return;
                    std::lock_guard<std::mutex> g(says);
                    if(!f->wrong++) std::snprintf(f->what, sizeof(f->what), "%s", e.empty() ? "other values" : e.c_str());
                };
                standinFree(plenty);
                one(b, out);
                gpuReleaseBuffers();
                standinFree(total);
                one(b, out);
                StandinState s;
                standinState(&s, 1);
                for(int turn = 0; turn < n; turn++){
                    go = back = 0;
                    std::vector<std::thread> at;
                    // (the small one only in the first turn, the others in each)
                    const int others = small ? !turn : 2;
                    for(int t = 0; t < others; t++) at.emplace_back([&, t]{
                        cuCtxSetCurrent((void*)(uintptr_t)0xC0);
                        while(!go) std::this_thread::yield();
                        one(small ? Box{b.a, {0, 0, 0}, 64} : b, to[(size_t)t+1]);
                        back++;
                    });
                    if(small && !turn) standinBefore(4, []{ go = 1; for(int i = 0; i < 5000 && !back; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1)); });
                    else{
                        standinBefore(4, []{ go = 1; });
                        meet(others+1, turn || total == plenty);
                    }
                    one(b, out);
                    f->wrong += small && !turn && !back;
                    go = 1;
                    for(std::thread &t : at) t.join();
                    standinBefore(0, nullptr);
                    standinState(&s, 1);
                    f->wrong += s.bad != 0;
                    if(met.looks >= mostLooks && !f->wrong++) std::snprintf(f->what, sizeof(f->what), "the reads of turn %d did not meet", turn);
                    f->parts[turn] = s.counts[4];
                    f->made[turn] = s.counts[0];
                    f->asked[turn] = s.counts[3];
                    f->held = s.libBytes;
                }
                _exit(0);
            }
            int end = 0;
            const bool ended = p > 0 && waitpid(p, &end, 0) == p && !end;
            Turns got = *f;
            munmap(f, sizeof(Turns));
            if(!ended && !got.wrong++) std::snprintf(got.what, sizeof(got.what), "the process ended by itself");
            return got;
        };
        {
            const Turns l = joined(nullptr, false, least*13/10, 6), e = joined(asEver, false, least*13/10, 6), one1 = joined(nullptr, false, least*13/10, 1), room = joined(nullptr, false, plenty, 1);
            const std::string t = name+", joined by two after its first part";
            std::printf("%s:%s; as ever:%s; one turn alone:%s; with room for all:%s\n", t.c_str(), row(l, 6).c_str(), row(e, 6).c_str(), row(one1, 1).c_str(), row(room, 1).c_str());
            check(!l.wrong && !e.wrong && !one1.wrong && !room.wrong, t+": "+(l.wrong ? l.what : e.wrong ? e.what : one1.wrong ? one1.what : room.what));
            // (the first part large, as nobody had come before it, and none after it; the others as ever)
            check(room.parts[0] > 2*ever.parts[1]+all4.parts[1]+2, t+": it went on in large parts");
            check(one1.held <= e.held && l.held <= e.held && room.held <= e.held, t+": more held than as ever afterwards");
            bool same = true;
            for(int i = 1; i < 6; i++) same = same && l.parts[i] == e.parts[i];
            check(same && sum(l.asked, 2, 6) <= 6 && sum(l.made, 2, 6) <= 6, t+": not as ever from the next turn on");
        }
        {
            const Turns l = joined(nullptr, true, plenty, 20);
            const std::string t = name+", joined by a small one that ends before it";
            std::printf("%s:%s\n", t.c_str(), row(l, 20).c_str());
            check(!l.wrong, t+": "+l.what);
            check(l.parts[1] == ever.parts[1] && l.parts[15] == ever.parts[1] && l.parts[17] == all4.parts[1], t+": the next reads not as ever, or not large by the 17th");
        }
        // 14. In the second part of a large read a smaller one joins that finds no room and waits for its turn: the large one goes on as ever, and its large buffers are freed while the other
        // still waits (looked at with each kernel that the large one launches from then on)
        {
            struct Seen { std::atomic<int> parts, looks; std::atomic<size_t> low, before; int wrong; long atWait; char what[200]; };
            static Seen* f;
            f = static_cast<Seen*>(mmap(nullptr, sizeof(Seen), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANONYMOUS, -1, 0));
            const std::string t = name+", joined by one that waits for memory";
            std::fflush(stdout);
            const pid_t p = f == MAP_FAILED ? -1 : fork();
            if(!p){
                start(320);
                setTo("CPPZARR_GPU_PART_MB", "0.5");
                setTo("CPPZARR_GPU_PART_SCALE", "0.015625");
                Ptr second = 0;
                standinProgram(1);
                cuMemAlloc_v2(&second, 2*b.n*b.n*b.n);
                standinLend(second, 2*b.n*b.n*b.n);
                standinProgram(0);
                std::mutex says;
                const auto one = [&](const Box &x, const Ptr at){
                    const std::string e = read(x, at);
                    if(e.empty() && right(x, at)) return;
                    std::lock_guard<std::mutex> g(says);
                    if(!f->wrong++) std::snprintf(f->what, sizeof(f->what), "%s", e.empty() ? "other values" : e.c_str());
                };
                standinFree(plenty);
                one(b, out);
                one(b, out);
                StandinState s;
                standinState(&s, 1);
                const uint64_t placed = standinPlaced();
                go = back = 0;
                std::thread other([&]{
                    cuCtxSetCurrent((void*)(uintptr_t)0xC0);
                    while(!go) std::this_thread::yield();
                    one(Box{b.a, {0, 0, 0}, 128}, second);
                    back = 1;
                });
                static void (*look)();
                static std::thread::id reader;
                reader = std::this_thread::get_id();
                look = []{
                    // (the other's first kernel: its wait is over, and the large read has ended)
                    if(std::this_thread::get_id() != reader) return;
                    StandinState n;
                    standinState(&n, 0);
                    f->parts = (int)n.counts[4];
                    f->looks++;
                    if(n.libBytes < f->low) f->low = n.libBytes;
                    standinBefore(0, look);
                };
                // (the kernel that checks runs once a part)
                standinBefore(4, []{ standinBefore(4, []{
                    StandinState n;
                    standinState(&n, 0);
                    f->low = f->before = n.libBytes;
                    const long asked = n.counts[3];
                    standinFree(MiB/4);
                    go = 1;
                    // (until it has asked for room, and calls the driver no more: it waits, for as long as this read is under way)
                    uint64_t was = 0;
                    for(int quiet = 0, i = 0; quiet < 50 && i < 5000; i++){
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        standinState(&n, 0);
                        const uint64_t now = standinCalls();
                        quiet = n.counts[3] > asked && now == was ? quiet+1 : 0;
                        was = now;
                    }
                    f->atWait = n.counts[3]-asked;
                    standinBefore(0, look);
                }); });
                one(b, out);
                go = 1;
                other.join();
                standinBefore(0, nullptr);
                standinState(&s, 1);
                if((s.bad || standinPlaced() != placed) && !f->wrong++) std::snprintf(f->what, sizeof(f->what), "%s", s.bad ? standinBadWhat() : "on the CPU");
                _exit(0);
            }
            int end = 0;
            const bool ended = p > 0 && waitpid(p, &end, 0) == p && !end;
            check(ended && !f->wrong, t+": "+(ended ? f->what : "the process ended by itself"));
            if(ended){
                std::printf("%s: %d parts, %zu MiB held in the second, %zu at the least while the other waited, %d looks, %ld questions of the other\n", t.c_str(), f->parts.load(), f->before.load()/MiB, f->low.load()/MiB, f->looks.load(), f->atWait);
                check(f->atWait > 0 && f->looks > 0, t+": it did not wait");
                check(f->parts > all4.parts[1]+1, t+": the large one went on in large parts");
                check(f->before >= all4.held[1] && f->low <= ever.held[5], t+": the large buffers were not freed while the other waited");
            }
            if(f != MAP_FAILED) munmap(f, sizeof(Seen));
        }
        check(limitOf > 0, name+": no limit found");
    };
    std::vector<pid_t> pids;
    for(size_t k = 0; k < all.size(); k++){
        std::fflush(stdout);
        const pid_t p = fork();
        if(!p){
            one(k);
            std::printf("large parts, %s: %d checks, %d failed\n", all[k].name.c_str(), checks, failed);
            std::fflush(stdout);
            _exit(failed != 0);
        }
        pids.push_back(p);
    }
    for(const pid_t p : pids) if(p < 0 || waitpid(p, &st, 0) != p || st) failed++;
    std::printf("%s\n", failed ? "GPU LARGE PART TESTS FAILED" : "GPU large part tests passed");
    return failed ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv){
    if(argc < 2) return 2;
    if(argc > 2 && std::string(argv[1]) == "--large") return large(argv[2]);
    // (--limit: which reads go to the CPU, a choice of the cases, or in the long form every case)
    const bool full = longForm(), limits = argc > 2 && std::string(argv[1]) == "--limit";
    if(limits){ argc--; argv++; }
    const std::string dir = argv[1];
    const uint32_t seed = argc > 2 ? (uint32_t)std::atol(argv[2]) : 11;
    const int sequences = argc > 3 ? std::atoi(argv[3]) : limits ? 10 : longForm() ? 24 : 8, jobs = argc > 4 ? std::max(1, std::atoi(argv[4])) : 4;
    std::vector<Array> all{
        {"z64", "zstd", "q", 64, 0, {320, 320, 320}, {}, ""}, {"z32", "zstd", "h", 32, 0, {256, 256, 256}, {}, ""}, {"l128", "lz4", "h", 128, 0, {384, 256, 384}, {}, ""},
        {"raw", "zstd", "r", 64, 0, {320, 320, 320}, {}, ""}, {"mix", "zstd", "rrzqzhr", 64, 0, {320, 320, 320}, {}, ""}, {"gaps", "zstd", "q--hr", 64, 0, {320, 320, 256}, {}, ""},
        {"shard", "zstd", "hqr", 64, 128, {256, 256, 256}, {}, ""}, {"none", "none", "h", 64, 0, {256, 256, 256}, {}, ""}, {"even", "zstd", "d", 64, 0, {320, 320, 320}, {}, ""}, {"deep", "plain", "n", 64, 0, {320, 320, 320}, {}, ""}, {"loose", "plain", "n", 64, 0, {320, 320, 320}, {}, ""}, {"damaged", "zstd", "rrzqrzr", 64, 0, {320, 320, 320}, {}, ""}};
    std::vector<Array> small{{"su", "plain", "u", 128, 0, {384, 384, 256}, {}, ""}, {"sv", "plain", "v", 128, 0, {384, 384, 256}, {}, ""}, {"sl", "lz4", "w", 128, 0, {384, 384, 256}, {}, ""}, {"sb", "zstd", "w", 128, 0, {384, 384, 256}, {}, ""}};
    std::vector<Array> regions{{"rc", "plain", "C", 64, 0, {320, 320, 320}, {}, ""}, {"rs", "zstd", "S", 64, 0, {320, 320, 320}, {}, ""}, {"rl", "lz4", "C", 128, 0, {384, 384, 256}, {}, ""}, {"rm", "lz4", "S", 64, 0, {320, 320, 320}, {}, ""}, {"rp", "plain", "S", 128, 0, {384, 384, 256}, {}, ""}};
    std::vector<Array> swept{{"mz", "zstd", "n", 64, 0, {320, 320, 320}, {}, ""}, {"mp", "plain", "S", 64, 0, {320, 320, 320}, {}, ""}, {"ml", "lz4", "h", 64, 0, {320, 320, 320}, {}, ""}};
    if(limits) for(const uint64_t k : {0, 1}) all.insert(all.begin()+9, {k ? "big" : "bigl", k ? "zstd" : "lz4", "d", 256, 0, {256, 256, 256}, {}, ""});
    if(limits) all.insert(all.end()-1, {"thirds", "zstd", "rrz", 64, 0, {320, 320, 320}, {}, ""});
    if(limits) all.insert(all.end()-1, {"thin", "zstd", "rrz", 32, 0, {256, 256, 256}, {}, ""});
    if(limits) all.insert(all.end()-1, {"sum", "zstd", "q", 64, 0, {320, 320, 320}, {}, ""});
    if(limits) ::mkdir((dir+"/limit").c_str(), 0700);
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> fills;
        for(int t = 0; t < 4; t++) fills.emplace_back([&](){ for(size_t i; (i = next++) < all.size(); ) fill(all[i], limits ? dir+"/limit" : dir); });
        for(std::thread &t : fills) t.join();
    }
    if(limits){ small.clear(); swept.clear(); regions.clear(); }
    for(Array &a : small) fill(a, dir);
    for(Array &a : swept) fill(a, dir);
    for(Array &a : regions) fill(a, dir);
    void* const shared = mmap(nullptr, sizeof(Counts), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if(shared == MAP_FAILED) return 2;
    counts = static_cast<Counts*>(shared);
    for(const Array &a : all) if(a.name == "z32") smallChunks = &a;
    // (each part in a process of its own, the arrays' writing too: this one never calls the library)
    std::fflush(stdout);
    std::vector<pid_t> pids;
    std::vector<Array*> each;
    for(std::vector<Array>* const v : {&all, &small, &swept, &regions}) for(Array &a : *v) each.push_back(&a);
    for(int j = -jobs; j < (limits ? jobs : 2*jobs+2); j++){
        // (the arrays first, by as many processes)
        if(!j){
            bool written = true;
            for(const pid_t p : pids){ int st = 0; if(waitpid(p, &st, 0) != p || st) written = false; }
            pids.clear();
            if(!written){ std::printf("could not write the arrays\n"); return 1; }
        }
        const pid_t p = fork();
        if(!p){
            if(j >= 0){ const int f = limits ? limit(all, full, sequences, j) : j < jobs ? run(all, seed, sequences, j, jobs) : j == 2*jobs ? choices(all) : j > 2*jobs ? waits(all) : settle(small, regions, swept, seed, sequences, j-jobs, jobs); std::printf("process %d: %d checks, %d failed\n", j, checks, f); std::fflush(stdout); _exit(f ? 1 : 0); }
            for(size_t i = (size_t)(-1-j); i < each.size(); i += (size_t)jobs) write(*each[i]);
            if((all.size()-1)%(size_t)jobs != (size_t)(-1-j)) _exit(0);
            // (one sequence more than a zstd block may have,
            // so the library decodes such a chunk on the host)
            const std::string f = all.back().path+"/0.1.0";
            std::vector<char> c;
            { std::ifstream in(f, std::ios::binary); c.assign(std::istreambuf_iterator<char>(in), {}); }
            size_t at = 0;
            for(; at+200 < c.size(); at++){
                if(std::memcmp(&c[at], "\x28\xB5\x2F\xFD", 4)) continue;
                const uint8_t* const h = (const uint8_t*)&c[at+4];
                const int single = h[0] >> 5&1, sized = h[0] >> 6;
                const uint8_t* const b = h+1+!single+(h[0]&3 ? 1 << ((h[0]&3)-1) : 0)+(sized ? 1 << sized : single);
                // (a compressed block with stored literals)
                if((b[0] >> 1&3) != 2 || (b[3]&3) != 0) continue;
                const int form = b[3] >> 2&3;
                const size_t literals = form == 1 ? (b[3] >> 4)+(size_t)16*b[4] : form == 3 ? (b[3] >> 4)+(size_t)16*b[4]+(size_t)4096*b[5] : b[3] >> 3;
                const size_t to = (size_t)((const char*)b-c.data())+3+(size_t)(form == 1 ? 2 : form == 3 ? 3 : 1)+literals;
                if(to >= c.size() || c[to] < 1 || c[to] > 100) continue;
                c[to]++;
                break;
            }
            if(at+200 >= c.size()){ std::printf("no frame to damage in %s\n", f.c_str()); std::fflush(stdout); _exit(1); }
            ::unlink(f.c_str());
            { std::ofstream o(f, std::ios::binary); o.write(c.data(), (std::streamsize)c.size()); }
            _exit(0);
        }
        pids.push_back(p);
    }
    int bad = 0;
    for(const pid_t p : pids){
        int st = 0;
        if(waitpid(p, &st, 0) != p || st) bad++;
        if(WIFSIGNALED(st)) std::printf("FAIL a process ended by signal %d\n", WTERMSIG(st));
    }
    if(limits){
        const Counts &c = *counts;
        std::printf("short reads that the GPU serves without the limit: %ld go to the CPU, %ld stay; %ld that it has no room for\n", c.moved.load(), c.stayed.load(), c.served.load());
        std::printf("one chunk a decompression: %ld reads on the CPU for want of room; on the GPU %ld of one chunk and %ld of large chunks\n", c.singly.load(), c.large[0].load(), c.large[1].load());
        check(c.served > (full ? 40 : 8) && c.moved == c.singly && c.singly > 0 && c.large[0] > 0 && c.stayed > (full ? 40 : 3) && c.chosen >= (full ? 10 : 3), "short reads: each way taken");
        std::printf("sequences: %ld reads on the CPU, %ld of them left the GPU buffers they found\n", c.onCpu.load(), c.kept.load());
        check(c.onCpu > 0, "sequences: no read on the CPU");
        bad += failed;
    }
    if(limits){ std::printf("%s\n", bad ? "GPU LIMIT TESTS FAILED" : "GPU limit tests passed"); return bad ? 1 : 0; }
    const Counts &c = *counts;
    for(const int m : {0, 1}) std::printf("%s: %ld short reads in the steady state; buffers made: %ld by smaller parts, %ld in rounds; %ld reads made none\n", m ? "same size" : "same read",
                                          c.reads[m].load(), c.smaller[m].load(), c.rounds[m].load(), c.none[m].load());
    std::printf("sequences: %ld steps left less memory than the same sequence in smaller parts from its start (%ld MiB in all), %ld as much, %ld more (%ld MiB)\n", c.history[0].load(), c.lessMiB.load(), c.history[1].load(), c.history[2].load(), c.moreMiB.load());
    check(c.history[0]*10 <= c.history[2] && c.lessMiB*10 <= c.moreMiB, "sequences: rounds leave less memory than smaller parts from the start ten times as rarely as more");
    std::printf("sequences: %ld reads with a page less free at their lowest moment than smaller parts from the same state, in new buffers of their own, and more at their end\n", c.own.load());
    // (one in the sequences as they are)
    check(argc > 2 || c.own == 1, "sequences: "+std::to_string(c.own)+" such reads");
    std::printf("just below the whole need: %ld sizes, at %ld of them what smaller parts would hold could not be told\n", c.sizes.load(), c.untold.load());
    std::printf("past the smallest part: %ld reads\n", c.past.load());
    check(c.past >= (longForm() ? 100 : 20), "past the smallest part: "+std::to_string(c.past)+" reads");
    std::printf("looking twice: %ld reads\n", c.looks.load());
    check(c.looks >= sequences && c.looks >= 24, "looking twice: hardly any read was looked at");
    std::printf("ten times: %ld kinds of read\n", c.ten.load());
    check(c.ten >= (longForm() ? 40 : 14), "ten times: "+std::to_string(c.ten)+" kinds of read");
    std::printf("loops: %ld, with less left than smaller parts from the same state %ld, over 8 MiB less than from both starts %ld\n", c.loops.load(), c.loopsLess.load(), c.loopsOver.load());
    std::printf("more memory: %ld reads\n", c.mores.load());
    check(c.loops*2 >= sequences*4, "loops: "+std::to_string(c.loops));
    check(c.reads[0] >= (longForm() ? 24 : 8) && c.none[0]*10 >= c.reads[0]*6, "the same read again: the buffers stay in 6 of 10 at the least");
    check(c.reads[1] >= (longForm() ? 48 : 12) && c.rounds[1]*2 <= c.smaller[1], "reads of the same size: at most half the buffers made");
    bad += failed;
    std::printf("%s\n", bad ? "GPU ROUNDS TESTS FAILED" : "GPU rounds tests passed");
    return bad ? 1 : 0;
}
