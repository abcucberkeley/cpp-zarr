// GPU reads short of GPU memory, done in rounds (src/gpu/gpurounds.h), against the same reads in smaller parts (CPPZARR_GPU_ROUNDS=0):
// the right values, no read refused that smaller parts serve, never less memory left, and the buffers kept from read to read.
// On a stand-in for the driver and nvCOMP (tests/standinrule.cpp; Linux, no GPU). gpuRoundsTest <folder> [seed] [sequences] [processes]
// (the short form: of each part the cases that the faults it was tried with need; CPPZARR_TEST_LONG=1: every case)
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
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
void standinPlace(int);
void standinLastPage(int);
void standinLag(int);
void standinTemp(double);
void standinList(char*, size_t);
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
// cname: blosc's, none, or plain: a zstd frame a chunk. content: a letter a chunk, in turn: r noise (blosc stores it raw), h half noise, q a quarter, d 6 bits of it, n 9, z hardly anything, - no file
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
                            e == 'u' ? 100+(i >> 9)%200+x%(240+(p*7+q*13+r*29)*37%12) : e == 'v' ? 100+(i >> 9)%200+x%(180+(p*7+q*13+r*29)*37%90) : e == 'w' ? x%(3000+(p*7+q*13+r*29)*37%90*40) : 1+(i >> 12));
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
        const uint8_t bad = gpuReadZarr(r, false, nullptr, 2, err);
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
void rounds(const bool on){ if(on) unsetenv("CPPZARR_GPU_ROUNDS"); else setenv("CPPZARR_GPU_ROUNDS", "0", 1); }
std::string text(const Box &b, const double mib){
    char t[200];
    std::snprintf(t, sizeof(t), "%s %llu^3 at %llu %llu %llu, %.0f MiB", b.a->name.c_str(), (unsigned long long)b.n, (unsigned long long)b.at[0], (unsigned long long)b.at[1], (unsigned long long)b.at[2], mib);
    return t;
}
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
// (what the processes count together: for the same read again (0) and reads of the same size anywhere (1), the short reads of the steady state,
// the buffers they make in smaller parts and in rounds, and the reads that make none; and of the sequences' steps, how many left less memory,
// as much and more than the same sequence in smaller parts from its start)
struct Counts { std::atomic<long> reads[2], smaller[2], rounds[2], none[2], history[3], lessMiB, own, moreMiB, sizes, untold, past, looks, ten, loops, loopsLess, loopsOver, mores; };
Counts* counts = nullptr;
// (free memory, in MiB, for settle)
const std::vector<size_t> settleAt{14, 18, 24, 32, 46, 60, 80};
// (loops that once left less, by their numbers)
const std::vector<uint32_t> loopsAt{1, 2, 3};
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
// Ten reads of one place in a row with the same room, in parts a quarter of the usual size at the most (CPPZARR_GPU_PART_MB): from the third on rounds make no
// buffer more than smaller parts do, but for at least as many decompressions fewer, and what they do and leave comes to rest where it does in smaller
// parts; and no less memory is free at any moment than smaller parts from the same state leave at theirs
int settle(const std::vector<Array> &all, const std::vector<Array> &regions, const std::vector<Array> &swept, const uint32_t seed, const int sequences, const int job, const int jobs){
    setenv("CPPZARR_GPU_PART_MB", "8", 1);
    start();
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
    auto boxOf = [&](const Array &a, const uint64_t n){ return Box{&a, {dice(a.shape[0]-n+1), dice(a.shape[1]-n+1), dice(a.shape[2]-n+1)}, n}; };
    // (nvCOMP's parts started, with room)
    from(0);
    for(const Array &a : all) if(a.name != "damaged"){ const Step w = step(boxOf(a, 128)); check(w.err.empty() && w.values, "warm-up, "+a.name+": "+w.err); }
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
}  // namespace

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string dir = argv[1];
    const uint32_t seed = argc > 2 ? (uint32_t)std::atol(argv[2]) : 11;
    const int sequences = argc > 3 ? std::atoi(argv[3]) : longForm() ? 24 : 8, jobs = argc > 4 ? std::max(1, std::atoi(argv[4])) : 4;
    std::vector<Array> all{
        {"z64", "zstd", "q", 64, 0, {320, 320, 320}, {}, ""}, {"z32", "zstd", "h", 32, 0, {256, 256, 256}, {}, ""}, {"l128", "lz4", "h", 128, 0, {384, 256, 384}, {}, ""},
        {"raw", "zstd", "r", 64, 0, {320, 320, 320}, {}, ""}, {"mix", "zstd", "rrzqzhr", 64, 0, {320, 320, 320}, {}, ""}, {"gaps", "zstd", "q--hr", 64, 0, {320, 320, 256}, {}, ""},
        {"shard", "zstd", "hqr", 64, 128, {256, 256, 256}, {}, ""}, {"none", "none", "h", 64, 0, {256, 256, 256}, {}, ""}, {"even", "zstd", "d", 64, 0, {320, 320, 320}, {}, ""}, {"deep", "plain", "n", 64, 0, {320, 320, 320}, {}, ""}, {"loose", "plain", "n", 64, 0, {320, 320, 320}, {}, ""}, {"damaged", "zstd", "rrzqrzr", 64, 0, {320, 320, 320}, {}, ""}};
    std::vector<Array> small{{"su", "plain", "u", 128, 0, {384, 384, 256}, {}, ""}, {"sv", "plain", "v", 128, 0, {384, 384, 256}, {}, ""}, {"sl", "lz4", "w", 128, 0, {384, 384, 256}, {}, ""}, {"sb", "zstd", "w", 128, 0, {384, 384, 256}, {}, ""}};
    std::vector<Array> regions{{"rc", "plain", "C", 64, 0, {320, 320, 320}, {}, ""}, {"rs", "zstd", "S", 64, 0, {320, 320, 320}, {}, ""}, {"rl", "lz4", "C", 128, 0, {384, 384, 256}, {}, ""}, {"rm", "lz4", "S", 64, 0, {320, 320, 320}, {}, ""}, {"rp", "plain", "S", 128, 0, {384, 384, 256}, {}, ""}};
    std::vector<Array> swept{{"mz", "zstd", "n", 64, 0, {320, 320, 320}, {}, ""}, {"mp", "plain", "S", 64, 0, {320, 320, 320}, {}, ""}, {"ml", "lz4", "h", 64, 0, {320, 320, 320}, {}, ""}};
    {
        std::atomic<size_t> next{0};
        std::vector<std::thread> fills;
        for(int t = 0; t < 4; t++) fills.emplace_back([&](){ for(size_t i; (i = next++) < all.size(); ) fill(all[i], dir); });
        for(std::thread &t : fills) t.join();
    }
    for(Array &a : small) fill(a, dir);
    for(Array &a : swept) fill(a, dir);
    for(Array &a : regions) fill(a, dir);
    void* const shared = mmap(nullptr, sizeof(Counts), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if(shared == MAP_FAILED) return 2;
    counts = static_cast<Counts*>(shared);
    // (each part in a process of its own, the arrays' writing too: this one never calls the library)
    std::fflush(stdout);
    std::vector<pid_t> pids;
    std::vector<Array*> each;
    for(std::vector<Array>* const v : {&all, &small, &swept, &regions}) for(Array &a : *v) each.push_back(&a);
    for(int j = -jobs; j < 2*jobs; j++){
        // (the arrays first, by as many processes)
        if(!j){
            bool written = true;
            for(const pid_t p : pids){ int st = 0; if(waitpid(p, &st, 0) != p || st) written = false; }
            pids.clear();
            if(!written){ std::printf("could not write the arrays\n"); return 1; }
        }
        const pid_t p = fork();
        if(!p){
            if(j >= 0){ const int f = j < jobs ? run(all, seed, sequences, j, jobs) : settle(small, regions, swept, seed, sequences, j-jobs, jobs); std::printf("process %d: %d checks, %d failed\n", j, checks, f); std::fflush(stdout); _exit(f ? 1 : 0); }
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
