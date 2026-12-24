// GPU writes that lack the GPU memory for their smallest part, on a stand-in for the driver and nvCOMP (tests/standincuda.cpp:
// gpuShortTest <the stand-in> <a folder of its own>; Linux, no GPU). Such a write goes through host memory, and is compressed
// on the CPU: with nothing free where the data has no gaps, else with room for one plane of it. The data is 8 MiB of 16-bit
// elements; on the stand-in a zstd write of it needs about 36 MiB, and nvCOMP's start 16 beyond them
//   S1 for each format, codec and state of the library (its first zstd or lz4 write; one after a write with plenty of memory;
//      after one whose buffers were released), and free memory from nothing to 80 MiB: the write works and the array holds the
//      data; through host memory its files are parallelWriteZarr's, byte for byte, and no other is there, and for want of
//      memory it leaves as much free as it found; after a write with plenty of memory the buffers that one left serve it
//   S2 the same for a region that cuts chunks of an array that is there, the other elements kept; for C order and for data with
//      gaps, which with nothing free fails and leaves the array as it was
//   S3 two writes at once
//   S4 the second part refused, the first one's files written (no event to be had, as with no memory at all): all of the write
//      through host memory, a shard begun done again, no temporary file left
//   S5 with CPPZARR_GPU_STRICT=1, and for a write given a GpuZarrScratch, the error as before, and nothing written
//   S6 as S4, and the copy to host memory fails too: every file of the array before is still there
//   S7 more data than the host has room for: the sized error, and nothing written; just enough room for the data and the
//      threads' buffers: it works
//   S8 how much host memory is left, from folders made here in place of /proc and the cgroup's: each number that can be the
//      least, and those that cannot be read left out
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"

namespace fs = std::filesystem;
typedef std::vector<uint64_t> Shape;
namespace {
int failures = 0, total = 0;
void check(const bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if(!ok) failures++;
}
struct {
    void (*room)(size_t); void (*reset)(); void (*real)(int); void (*taken)(int); void (*noEvents)(int); void (*noPageable)(int);
    void (*hook)(long, void (*)()); long (*pageable)(); size_t (*nowFree)();
    int (*alloc)(unsigned long long*, size_t); int (*free)(unsigned long long); int (*push)(void*); int (*pop)(void**); int (*retain)(void**, int);
} sd;
const size_t MB = 1 << 20;
const Shape shape{128, 128, 256}, zero{0, 0, 0};
const uint64_t elems = 128*128*256;
struct Format { const char* name; int zarr; const char* codec; bool shards; bool whole = false; };     // (whole: one chunk of the array's size)
std::string dir;

// An array of format f at path (its folder made anew), ready for the region [lo, hi)
zarr make(const Format &f, const std::string &path){
    fs::remove_all(path);
    if(!std::strcmp(f.codec, "zstd codec")){
        // (arrays that other writers make)
        fs::create_directories(path);
        std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": [128, 128, 256], \"chunks\": [32, 32, 32], \"dtype\": \"<u2\", "
                                          "\"compressor\": {\"id\": \"zstd\", \"level\": 1}, \"fill_value\": 0, \"order\": \"C\", \"filters\": null}";
        return zarr(path);
    }
    zarr z;
    if(f.zarr == 3) z.set_zarr_format(3);
    z.set_fileName(path);
    z.set_shape(shape);
    if(f.shards){
        z.set_shard(true);
        z.set_chunks({64, 64, 128});
        z.set_chunk_shape({32, 32, 32});
    }
    else z.set_chunks(f.whole ? shape : Shape{32, 32, 32});
    z.set_cname(f.codec);
    z.set_clevel(1);
    z.write_zarray();
    return z;
}
Shape sub(const Shape &a, const Shape &b){ Shape r(a); for(size_t d = 0; d < r.size(); d++) r[d] -= b[d]; return r; }
std::vector<uint16_t> values(uint64_t x){
    std::vector<uint16_t> v(elems);
    for(auto &e : v){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; e = (uint16_t)((x >> 24)&255); }
    return v;
}
// A region of the array's F-order values v laid out with strides st
std::vector<uint16_t> region(const std::vector<uint16_t> &v, const Shape &lo, const Shape &n, const Shape &st){
    std::vector<uint16_t> r(st[0]*(n[0]-1)+st[1]*(n[1]-1)+st[2]*(n[2]-1)+1);
    for(uint64_t k = 0; k < n[2]; k++) for(uint64_t j = 0; j < n[1]; j++) for(uint64_t i = 0; i < n[0]; i++)
        r[i*st[0]+j*st[1]+k*st[2]] = v[(lo[0]+i)+128*((lo[1]+j)+128*(lo[2]+k))];
    return r;
}
// The files under a folder, by name
std::map<std::string, std::string> files(const std::string &path){
    std::map<std::string, std::string> r;
    for(const auto &e : fs::recursive_directory_iterator(path)) if(e.is_regular_file()){
        std::ifstream f(e.path(), std::ios::binary);
        r[fs::relative(e.path(), path).string()] = std::string(std::istreambuf_iterator<char>(f), {});
    }
    return r;
}
std::string holds(const std::string &path, const std::vector<uint16_t> &want){
    zarr z(path);
    z.set_chunkInfo(zero, shape);
    std::vector<uint16_t> got(elems, 0xAAAA);
    if(parallelReadZarr(z, got.data(), zero, shape, shape, 16)) return "cannot be read: "+z.get_errString();
    return got == want ? "" : "holds other values";
}
unsigned long long toGpu(const std::vector<uint16_t> &v){
    unsigned long long p = 0;
    sd.alloc(&p, v.size()*2);
    std::memcpy((void*)(uintptr_t)p, v.data(), v.size()*2);
    return p;
}
std::string gpuWrite(zarr &z, const unsigned long long p, const Shape &lo, const Shape &hi, const Shape &st, const bool uuid, const bool crop,
                     GpuZarrScratch* s = nullptr){
    z.set_chunkInfo(lo, hi);
    return gpuWriteZarr(z, (const void*)(uintptr_t)p, lo, hi, sub(hi, lo), st, 16, uuid, crop, true, nullptr, s) ? "error: "+z.get_errString() : "";
}
enum State { First, After, Released, Taken };
const char* const stateName[] = {"the first write", "after a write with plenty of memory", "after one whose buffers were released"};
void plenty(){ sd.room((size_t)4096*MB); }
// The library in state s for writes of f (its kernels there: an uncompressed array written)
void bring(const State s, const Format &f, const std::vector<uint16_t> &data){
    sd.reset();
    plenty();
    const unsigned long long p = toGpu(data);
    zarr n = make({"", 2, "none", false}, dir+"/before.zarr"), z = make(f, dir+"/before2.zarr");
    if(!gpuWrite(n, p, zero, shape, {1, 128, 128*128}, false, false).empty()) failures++;
    if(s == First) gpuReleaseBuffers();
    else if(!gpuWrite(z, p, zero, shape, {1, 128, 128*128}, false, false).empty()) failures++;
    if(s == Released) gpuReleaseBuffers();
    sd.free(p);
}
// (S4: other code takes what is free, and what is freed; and no event can be made)
void gone(){ sd.room(0); sd.taken(1); sd.noEvents(1); }
// (and with what the write frees left free, enough for planes of the data, and events to be had again after eventsGone)
int eventsGone = 0;
void nearlyGone(){ sd.room(0); sd.noEvents(-eventsGone); }
void back(){ sd.hook(0, nullptr); sd.taken(0); sd.noEvents(0); sd.noPageable(0); }
}  // namespace

int main(int argc, char** argv){
    std::setvbuf(stdout, nullptr, _IOLBF, 1 << 16);
    if(argc != 3){ std::printf("usage: gpuShortTest <stand-in driver> <folder>\n"); return 2; }
    setenv("CPPZARR_NVCOMP_LIBRARY", argv[1], 1);
    for(const char* v : {"CPPZARR_NVCOMP", "CPPZARR_GPU_STRICT", "CPPZARR_GPU_WRITE_HOST", "CPPZARR_GPU_LEND", "CPPZARR_GDS", "CPPZARR_GPU_TIMEOUT",
                         "CPPZARR_GPU_WRITE_PART_MB", "CPPZARR_HOST_LEFT_MB"}) unsetenv(v);
    void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    bool got = lib != nullptr;
    auto get = [&](auto &f, const char* name){ f = reinterpret_cast<std::decay_t<decltype(f)>>(lib ? dlsym(lib, name) : nullptr); got = got && f; };
    get(sd.room, "standinFree"); get(sd.reset, "standinReset"); get(sd.real, "standinReal"); get(sd.taken, "standinTaken"); get(sd.noEvents, "standinNoEvents");
    get(sd.noPageable, "standinNoPageable");
    get(sd.hook, "standinHook"); get(sd.pageable, "standinPageable"); get(sd.nowFree, "standinNowFree"); get(sd.alloc, "cuMemAlloc_v2");
    get(sd.free, "cuMemFree_v2"); get(sd.push, "cuCtxPushCurrent_v2"); get(sd.pop, "cuCtxPopCurrent_v2"); get(sd.retain, "cuDevicePrimaryCtxRetain");
    if(!got){ std::printf("FAIL  the stand-in driver was not loaded: %s\n", lib ? "a function is missing" : dlerror()); return 1; }
    sd.real(1);
    dir = argv[2];
    fs::create_directories(dir);
    const std::vector<uint16_t> data = values(88172645463325252ull), old = values(1234567ull);
    const Shape F{1, 128, 128*128};
    const std::string at = dir+"/gpu.zarr", ref = dir+"/cpu.zarr";
    const std::vector<Format> formats = {
        {"v2 blosc zstd", 2, "zstd", false}, {"v2 blosc lz4", 2, "lz4", false}, {"v2 uncompressed", 2, "none", false}, {"v2 zstd", 2, "zstd codec", false},
        {"v2 gzip", 2, "gzip", false}, {"v2 blosclz", 2, "blosclz", false}, {"v3 blosc zstd", 3, "zstd", false}, {"v3 blosc zstd, shards", 3, "zstd", true},
        {"v3 blosc lz4, shards", 3, "lz4", true}, {"v3 uncompressed, shards", 3, "none", true}};
    size_t most = 0;     // (the most memory a write through host memory kept)
    // One write with f MiB free, checked: "" or what is wrong; host counts those that went through host memory
    auto one = [&](const Format &f, const int mb, const Shape &lo, const Shape &hi, const Shape &st, const bool uuid, const bool crop, long &host,
                   const State s = Released) -> std::string {
        plenty();
        std::vector<uint16_t> want(data);
        zarr z = make(f, at), c = make(f, ref);
        if(crop){
            want = old;
            for(uint64_t k = lo[2]; k < hi[2]; k++) for(uint64_t j = lo[1]; j < hi[1]; j++) for(uint64_t i = lo[0]; i < hi[0]; i++)
                want[i+128*(j+128*k)] = data[i+128*(j+128*k)];
            for(zarr* q : {&z, &c}){
                q->set_chunkInfo(zero, shape);
                if(parallelWriteZarr(*q, const_cast<uint16_t*>(old.data()), zero, shape, shape, 16, false, false)) return "the array before: "+q->get_errString();
            }
        }
        std::vector<uint16_t> r = region(data, lo, sub(hi, lo), st);
        const unsigned long long p = toGpu(r);
        sd.room((size_t)mb*MB);
        const long h0 = sd.pageable();
        const std::string e = gpuWrite(z, p, lo, hi, st, uuid, crop);
        const bool through = sd.pageable() > h0;
        const size_t left = sd.nowFree();
        host += through;
        plenty();
        sd.free(p);
        if(!e.empty()) return e;
        const std::string h = holds(at, want);
        if(!h.empty()) return h;
        if(through){
            if(left < (size_t)mb*MB) most = std::max(most, (size_t)mb*MB-left);
            // (a codec the GPU does not compress, and a first write for want of nvCOMP's start alone, which lz4's compressor asks for
            // after its buffers, keep their slabs' buffers, as before: the data's 8 MiB and the tables; S4's memory is taken by other code once free)
            const bool gpus = std::strcmp(f.codec, "gzip") && std::strcmp(f.codec, "blosclz");
            const bool slabs = !gpus || (s == First && (mb < 16 ? std::strcmp(f.codec, "none") != 0 : !std::strcmp(f.codec, "lz4")));
            if(s != Taken && left+(slabs ? 10*MB : 0) < (size_t)mb*MB) return "left "+std::to_string(left/MB)+" MiB free";
            c.set_chunkInfo(lo, hi);
            if(parallelWriteZarr(c, r.data(), lo, hi, sub(hi, lo), st, 16, uuid, crop)) return "the CPU's: "+c.get_errString();
            if(files(at) != files(ref)) return "has other files than the CPU's";
        }
        else if(files(at).size() != (f.shards ? 9u : 129u)) return "has "+std::to_string(files(at).size())+" files";
        return "";
    };
    // ---- S1
    for(const Format &f : formats) for(const State s : {First, After, Released}){
        if(s == After && &f != &formats[0] && &f != &formats[2] && &f != &formats[7]) continue;
        long host = 0, n = 0;
        std::string bad;
        most = 0;
        for(const int mb : {0, 2, 16, 28, 40, 80}){
            bring(s, f, data);
            const std::string e = one(f, mb, zero, shape, F, n%2 == 0, false, host, s);
            if(!e.empty()) bad += " | "+std::to_string(mb)+" MiB: "+e.substr(0, 160);
            n++;
        }
        const bool gpus = std::strcmp(f.codec, "gzip") && std::strcmp(f.codec, "blosclz");
        check(bad.empty() && (gpus ? s == After ? host == 0 : host > 0 && host < n : host == n), std::string("S1 ")+f.name+", "+stateName[s]+", 0 to 80 MiB free: "+std::to_string(host)+" of "+std::to_string(n)+
              " writes through host memory, at most "+std::to_string(most/MB)+" MiB kept"+bad);
    }
    // ---- S2
    const Shape lo{5, 0, 17}, hi{101, 120, 250};
    for(const Format &f : formats) for(const int layout : {0, 1, 2}){
        const Shape n = sub(hi, lo), st = layout == 0 ? Shape{1, n[0], n[0]*n[1]} : layout == 1 ? Shape{n[1]*n[2], n[2], 1} : Shape{1, n[0]+3, (n[0]+3)*n[1]};
        long host = 0;
        std::string bad;
        for(const int mb : {0, 2, 28, 80}){
            bring(Released, f, data);
            // (the sized error, or the setup's or the gate's words: never a write that failed otherwise)
            const std::string e = one(f, mb, lo, hi, st, mb%8 == 0, true, host);
            const bool room = layout < 2 || mb;
            if(room ? !e.empty() : e.find("Not enough GPU memory for this write") == std::string::npos || !holds(at, old).empty())
                bad += " | "+std::to_string(mb)+" MiB: "+(e.empty() ? "it worked" : e.substr(0, 160));
        }
        check(bad.empty() && host > 0, std::string("S2 ")+f.name+", a region that cuts chunks, "+(layout == 0 ? "F order" : layout == 1 ? "C order" : "with gaps")+
              ": "+std::to_string(host)+" of 4 writes through host memory"+bad);
    }
    // ---- S3
    for(const Format &f : {formats[0], formats[1], formats[7]}) for(const State s : {First, Released}) for(const int mb : {2, 30, 60}){
        bring(s, f, data);
        const unsigned long long p = toGpu(data);
        std::string e[2];
        zarr z[2] = {make(f, at), make(f, dir+"/gpu2.zarr")};
        sd.room((size_t)mb*MB);
        const long h0 = sd.pageable();
        std::vector<std::thread> t;
        for(int i = 0; i < 2; i++) t.emplace_back([&, i](){ e[i] = gpuWrite(z[i], p, zero, shape, F, true, false); });
        for(auto &x : t) x.join();
        const long host = sd.pageable()-h0;
        plenty();
        sd.free(p);
        const std::string h = e[0]+e[1]+holds(at, data)+holds(dir+"/gpu2.zarr", data);
        check(h.empty(), std::string("S3 two at once, ")+f.name+", "+stateName[s]+", "+std::to_string(mb)+" MiB free: "+std::to_string(host)+" through host memory"+
              (h.empty() ? "" : ": "+h.substr(0, 300)));
    }
    // ---- S4
    setenv("CPPZARR_GPU_WRITE_PART_MB", "3", 1);
    for(const Format &f : {formats[0], formats[2], formats[7], formats[9]}) for(const bool uuid : {false, true}) for(const bool crop : {false, true}){
        bring(First, f, data);
        long host = 0;
        // (once the first part has its buffers, 5 of them or 7)
        const Shape l = crop ? lo : zero, h = crop ? hi : shape, n = sub(h, l);
        sd.hook(std::strcmp(f.codec, "none") ? 7 : 5, gone);
        const std::string e = one(f, 4096, l, h, {1, n[0], n[0]*n[1]}, uuid, crop, host, Taken);
        back();
        check(e.empty() && host == 1, std::string("S4 ")+f.name+(crop ? ", a region that cuts chunks" : "")+(uuid ? ", by temporary files" : ", in place")+
              ", the second part refused: "+(e.empty() ? host ? "through host memory" : "not refused" : e.substr(0, 300)));
    }
    // (data with gaps, whose slabs need a plane of GPU memory and events: of 1 to 8 events refused, few let the part's next try
    // work, many leave none for the slabs' work, which is an error; between them the write goes through host
    // memory)
    for(const Format &f : {formats[0], formats[7]}) for(const bool both : {false, true}){
        const Shape l = both ? lo : zero, h = both ? hi : shape, n = sub(h, l);
        long through = 0, works = 0, lost = 0;
        std::string bad;
        for(eventsGone = 1; eventsGone <= 8; eventsGone++){
            bring(First, f, data);
            long host = 0;
            sd.hook(7, nearlyGone);
            const std::string e = one(f, 4096, l, h, {2, 2*n[0], 2*n[0]*n[1]}, both, both, host, Taken);
            back();
            if(e.empty()) (host ? through : works)++;
            else if(e.find("could not confirm that the GPU finished this write") != std::string::npos ||
                    e.rfind("error: GPU: cuEventCreate: out of memory", 0) == 0) lost++;
            else bad += " | "+std::to_string(eventsGone)+": "+e.substr(0, 200);
        }
        check(bad.empty() && through > 0, std::string("S4 ")+f.name+", with gaps"+(both ? ", a region that cuts chunks, by temporary files" : ", in place")+
              ", the second part refused 1 to 8 events: "+std::to_string(works)+" on the GPU, "+std::to_string(through)+" through host memory, "+
              std::to_string(lost)+" without an event for the slabs"+bad);
    }
    unsetenv("CPPZARR_GPU_WRITE_PART_MB");
    // ---- S5
    for(const Format &f : {formats[0], formats[1], formats[2], formats[4], formats[7]}) for(const int how : {0, 1, 2, 3}){
        bring(Released, f, data);
        const unsigned long long p = toGpu(data);
        zarr z = make(f, at);
        const size_t n = files(at).size();
        // (gzip: its slabs are cut to one plane, for which there must be no room)
        const size_t few = std::strcmp(f.codec, "gzip") ? 4*MB : 0;
        sd.room(few);
        GpuZarrScratch s;
        s.keep = how == 2;
        s.nothingCached = how == 3;
        if(!how) setenv("CPPZARR_GPU_STRICT", "1", 1);
        const std::string e = gpuWrite(z, p, zero, shape, F, true, false, how ? &s : nullptr);
        unsetenv("CPPZARR_GPU_STRICT");
        const size_t left = sd.nowFree();
        plenty();
        sd.free(p);
        check(e.rfind("error: GPU: Not enough GPU memory for this write (", 0) == 0 && files(at).size() == n && left >= few,
              std::string("S5 ")+f.name+(!how ? ", CPPZARR_GPU_STRICT=1" : how == 1 ? ", a scratch" : how == 2 ? ", a scratch with keep" : ", a scratch, nothing cached")+
              ": the error, and nothing written: "+(e.empty() ? "it worked" : e.substr(7, 90)));
    }
    // ---- S6
    setenv("CPPZARR_GPU_WRITE_PART_MB", "3", 1);
    for(const Format &f : {formats[7], formats[9]}) for(const bool uuid : {false, true}){
        bring(First, f, data);
        const unsigned long long p = toGpu(data);
        zarr z = make(f, at);
        z.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(z, const_cast<uint16_t*>(old.data()), zero, shape, shape, 16, false, false)) failures++;
        const auto was = files(at);
        sd.noPageable(1);
        sd.hook(std::strcmp(f.codec, "none") ? 7 : 5, gone);
        const std::string e = gpuWrite(z, p, zero, shape, F, uuid, false);
        back();
        plenty();
        const auto is = files(at);
        bool same = was.size() == is.size();
        for(const auto &q : was) same = same && is.count(q.first);
        zarr r(at);
        r.set_chunkInfo(zero, shape);
        std::vector<uint16_t> got(elems, 0xAAAA);
        const bool loud = parallelReadZarr(r, got.data(), zero, shape, shape, 16) != 0;
        bool either = true;
        for(size_t i = 0; i < elems; i++) either = either && (got[i] == old[i] || got[i] == data[i]);
        check(!e.empty() && same && (either || (loud && !uuid)), std::string("S6 ")+f.name+(uuid ? ", by temporary files" : ", in place")+
              ", the second part refused and the copy to host memory failed: "+(e.empty() ? "it worked" : !same ? "other files than before" :
              loud ? "a read fails" : either ? "each value the old or the new one" : "a read gives other values"));
        gpuReleaseBuffers();
        sd.free(p);
    }
    unsetenv("CPPZARR_GPU_WRITE_PART_MB");
    // ---- S7 (16 TiB of data in chunks of 1 GiB; its address is not read)
    {
        bring(First, formats[2], data);
        fs::remove_all(at);
        zarr z;
        const Shape huge{uint64_t(1) << 20, uint64_t(1) << 20, 8};
        z.set_fileName(at);
        z.set_shape(huge);
        z.set_chunks({1 << 14, 1 << 14, 2});
        z.set_cname("none");
        z.write_zarray();
        const unsigned long long p = toGpu({1, 2, 3, 4});
        sd.room(4*MB);
        const std::string e = gpuWrite(z, p, zero, huge, {1, huge[0], huge[0]*huge[1]}, true, false);
        plenty();
        sd.free(p);
        check(e.rfind("error: GPU: Not enough GPU memory for this write (", 0) == 0, "S7 more data than the process may hold: the error: "+(e.empty() ? "it worked" : e.substr(7, 90)));
    }
    // (with gzip, whose slabs find no room, too; 128 chunks of 64 KiB, and one of 8 MiB, whose two buffers take more than the data)
    for(const Format &f : {formats[0], formats[2], formats[4], formats[7], Format{"v2 blosc zstd, one chunk", 2, "zstd", false, true}}){
        const uint64_t need = elems*2+2*(f.whole ? elems*2 : 65536*(uint64_t)std::min(128, std::max(1, cppzarrCallThreads())));
        std::string e[2];
        bool nothing = false;
        for(const int more : {0, 1}){
            bring(Released, f, data);
            const unsigned long long p = toGpu(data);
            zarr z = make(f, at);
            const size_t n = files(at).size();
            sd.room(0);
            char mb[32];
            std::snprintf(mb, sizeof mb, "%.6f", (double)(more ? need+4096 : need-4096)/(double)MB);
            setenv("CPPZARR_HOST_LEFT_MB", mb, 1);
            e[more] = gpuWrite(z, p, zero, shape, F, true, false);
            unsetenv("CPPZARR_HOST_LEFT_MB");
            plenty();
            sd.free(p);
            if(more) e[1] += holds(at, data);
            else nothing = files(at).size() == n;
        }
        check(e[0].rfind("error: GPU: Not enough GPU memory for this write (", 0) == 0 && nothing && e[1].empty(),
              std::string("S7 ")+f.name+", host memory 4 KiB short: "+(e[0].empty() ? "it worked" : e[0].substr(7, 90))+(nothing ? "" : ", AND FILES")+
              "; 4 KiB more than needed: "+(e[1].empty() ? "it works" : e[1].substr(0, 200)));
    }
    // (one plane of 2 MiB through 16 chunks of 32 MiB)
    {
        bring(Released, formats[0], data);
        const Shape big{1024, 1024, 256}, from{0, 0, 100}, to{1024, 1024, 101}, n = sub(to, from), st{1, n[0], n[0]*n[1]};
        const std::vector<uint16_t> plane(data.begin(), data.begin()+(1 << 20));
        const uint64_t need = 2*MB+64*MB*(uint64_t)std::min(16, std::max(1, cppzarrCallThreads()));
        std::string e[2];
        for(const int more : {0, 1}){
            fs::remove_all(at);
            zarr z;
            z.set_fileName(at);
            z.set_shape(big);
            z.set_chunks({256, 256, 256});
            z.set_cname("zstd");
            z.set_clevel(1);
            z.write_zarray();
            const unsigned long long p = toGpu(plane);
            sd.room(0);
            char mb[32];
            std::snprintf(mb, sizeof mb, "%.6f", (double)(more ? need+4096 : need-4096)/(double)MB);
            setenv("CPPZARR_HOST_LEFT_MB", mb, 1);
            e[more] = gpuWrite(z, p, from, to, st, true, true);
            unsetenv("CPPZARR_HOST_LEFT_MB");
            plenty();
            sd.free(p);
        }
        if(e[1].empty()){
            zarr r(at);
            r.set_chunkInfo(from, to);
            std::vector<uint16_t> got(plane.size(), 0xAAAA);
            e[1] = parallelReadZarr(r, got.data(), from, to, n, 16) ? "cannot be read: "+r.get_errString() : got == plane ? "" : "holds other values";
        }
        check(e[0].rfind("error: GPU: Not enough GPU memory for this write (", 0) == 0 && e[1].empty(),
              "S7 a plane through 16 chunks of 32 MiB, host memory 4 KiB short: "+(e[0].empty() ? "it worked" : e[0].substr(7, 90))+
              "; 4 KiB more than needed: "+(e[1].empty() ? "it works" : e[1].substr(0, 200)));
    }
    // ---- S8 (each case beside the ones before it)
    {
        const fs::path t = dir+"/left";
        const uint64_t budget = processMemoryBudget(), page = (uint64_t)sysconf(_SC_PAGE_SIZE);
        struct Case { const char* what; std::function<void()> set; uint64_t want; };
        auto put = [&](const std::string &name, const std::string &text){ fs::create_directories((t/name).parent_path()); std::ofstream(t/name) << text; };
        // (a folder of version 2 with this limit and use, and page cache of files on disk and of /dev/shm)
        auto group = [&](const std::string &name, const std::string &limit, const uint64_t used, const uint64_t disk, const uint64_t shm){
            put(name+"/memory.max", limit+"\n");
            put(name+"/memory.current", std::to_string(used)+"\n");
            put(name+"/memory.stat", "anon 5\nfile "+std::to_string(disk+shm)+"\nshmem "+std::to_string(shm)+"\ninactive_anon "+std::to_string(shm)+
                "\nactive_anon 5\ninactive_file "+std::to_string(disk/4)+"\nactive_file "+std::to_string(disk-disk/4)+"\n"); };
        const Case cases[] = {
            {"nothing to read", [&](){ fs::remove_all(t); }, budget},
            {"the process's own memory", [&](){ put("p/self/statm", "9 "+std::to_string((budget-64*MB)/page)+" 1 1 0 1 0\n"); }, budget-(budget-64*MB)/page*page},
            {"the machine's", [&](){ put("p/meminfo", "MemTotal: 1 kB\nMemFree: 1 kB\nMemAvailable:   51200 kB\n"); }, 50*MB},
            {"the cgroup's, near its limit by page cache alone", [&](){ group("in", "1000000000", 999000000, 989000000, 0); }, 50*MB},
            {"near it by /dev/shm", [&](){ group("in", "1000000000", 999000000, 40000000, 900000000); }, 41000000},
            {"its parent's, nearer", [&](){ group("up", "2000000000", 1990000000, 3000000, 0); }, 13000000},
            {"no limit there", [&](){ group("up", "max", 1990000000, 3000000, 0); }, 41000000},
            {"a limit with no memory.stat", [&](){ group("up", "2000000000", 1999000000, 0, 0); fs::remove(t/"up/memory.stat"); }, 41000000},
            {"version 1's", [&](){ put("old/memory.limit_in_bytes", "3000000000\n"); put("old/memory.usage_in_bytes", "2999000000\n");
                                   put("old/memory.stat", "cache 9000000\ninactive_file 9000000\nactive_file 9000000\ntotal_cache 9000000\ntotal_inactive_file 1000000\ntotal_active_file 3000000\n"); }, 5000000},
            {"more used than allowed", [&](){ put("old/memory.usage_in_bytes", "3100000000\n"); }, 0}};
        const std::vector<std::string> groups{(t/"in").string(), (t/"up").string(), (t/"old").string(), (t/"none").string()};
        for(const Case &c : cases){
            c.set();
            const uint64_t left = hostMemoryLeft((t/"p").string(), &groups);
            check(left == c.want, std::string("S8 the host memory left, ")+c.what+": "+std::to_string(left)+(left == c.want ? "" : ", NOT "+std::to_string(c.want)));
        }
        const uint64_t now = hostMemoryLeft();
        check(now > 0 && now < budget, "S8 this process's now: "+std::to_string(now >> 20)+" MiB of "+std::to_string(budget >> 20));
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::printf("%d of %d checks of writes short of GPU memory passed\n", total-failures, total);
    return failures ? 1 : 0;
}
