// GPU reads whose zstd streams nvCOMP fails on, without a GPU (Linux; tests/standincuda.cpp is the driver and nvCOMP, with
// real kernels and real zstd): such a read is made again on the CPU before it is given up.
//   A1 every value right, whichever stream fails (the first, one inside, all) and in each way the stand-in has (how 1 to 5: the ways
//      the test makes a stream fail), for blosc's zstd at clevel 9 (Zarr v2, and v3 with shards) and plain zstd of levels 19 and
//      22 with and without a checksum, whole arrays and a region that cuts chunks, in one part and in several, after a good
//      read that left its statuses in the buffers
//   A2 it is said once on stderr in a process
//   A3 a damaged chunk is still an error, the CPU's own, and a damaged array's is found in the first part
//   A6 what the error advises (to start a new process) is there where nvCOMP failed and the CPU cannot decompress a chunk either, also
//      another chunk than nvCOMP's, and not where the reader's own check kept a chunk from nvCOMP, nor where the read is right, nor where nvCOMP
//      was given nothing
//   A7 a check of nvCOMP's output (the guards) fails: the read is made again on the CPU, or, for the last guard of its part, ends with an error
//   A8 the same where the device has no room for a part's buffers beside the part before it, which nvCOMP fails on, or for a later
//      part's, or where nvCOMP fails on the part that had no room, for one array and two in a call, with and without lent memory:
//      the read is right, or ends with the error for want of memory
//   A4 with CPPZARR_GPU_STRICT=1 (a process of its own) such a read fails, as a GPU error; a damaged chunk's error is the CPU's
//   A9 chunks of another size than the array's are the CPU's errors
//   A10 zstd frames that do not tell their size are read right, by nvCOMP where they get room for what their blocks can hold
//   A11 such a chunk is read right however little GPU memory is free, down to what a read decoded on the CPU needs
//   A14 beside such chunks that have no room, the CPU decompresses those alone, in one part and in several, where the GPU has room for the others
//   A5 a write whose compressor says nothing about its streams fails
//   A13 each fill of GPU memory (cuMemsetD8Async) of a read and of a write in turn finds no memory, as where the kernels' memory
//      is lost: once, right; always, the error "for the GPU kernels' own memory", and no GPU buffer kept
//   A14 zstd frames near the end of a part whose headers allow more than their place holds are followed first, and decoded on the CPU
//      where they do not come out at their size: right, or an error that names the chunk (tests/offsetframes.h)
//   A16 frames whose headers or few sequences name offsets larger than the frame are decoded on the CPU, which reports them: made-up frames,
//      sound and with one byte changed at random, beside a plain reader of the format (tests/offsetframes.h)
//   A17 the tables for following frames are made where frames are followed, one set for each thread at the most, and in no other read
//   A18 a read that follows frames does with the thread's stack that one without them needs (each try a process of its own), and the library takes hardly
//      any of each thread's stack for itself
// Usage: gpuAgainTest <the stand-in driver> <scratch folder>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <link.h>
#include <pthread.h>
#include <string>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <zstd.h>
#include "gpu/cudaapi.h"
#include "gpu/gpurounds.h"
#define ZSTDCHECK_NAMESPACE gpuagain_zstdcheck
#include "gpu/zstdcheck.h"
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"
#include "framesizes.h"
#include "looseframes.h"
#include "offsetframes.h"

namespace fs = std::filesystem;
using namespace czcuda;

// (how many of the library's requests for memory were for the tables of frames that are followed, by their size)
static std::atomic<long> followTables{0};
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
extern "C" void* __libc_malloc(size_t);
extern "C" void* malloc(size_t n) noexcept {
    if(n >= sizeof(gpuagain_zstdcheck::FollowTables) && n <= sizeof(gpuagain_zstdcheck::FollowTables)+64) followTables++;
    return __libc_malloc(n);
}
const bool countsTables = true;
#else
const bool countsTables = false;
#endif

static int total = 0, failures = 0;
static void check(const bool ok, const std::string &what){
    total++;
    failures += !ok;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
}

static const std::vector<uint64_t> shape{70, 64, 90}, zero{0, 0, 0};
static const uint64_t side = 32, chunkBytes = side*side*side*2;
static std::vector<uint16_t> data, noise;                 // (noise: what zstd stores as it is, in frames without a sequence)
static const Api* A = nullptr;
static long (*fail)(int, long) = nullptr;
static void (*room)(size_t) = nullptr;
static void (*work)(long*, long*, long*) = nullptr;
static size_t leave = 0;
static long (*asked)() = nullptr;
static long shortFrom = -1;                      // (the decompressions asked for when the room became short; -1: it did not)
static void squeeze(){ room(leave); shortFrom = asked(); }

// data's region [start, end), in F order
static std::vector<uint16_t> part(const std::vector<uint64_t> &start, const std::vector<uint64_t> &end){
    std::vector<uint16_t> v;
    for(uint64_t z = start[2]; z < end[2]; z++) for(uint64_t y = start[1]; y < end[1]; y++) for(uint64_t x = start[0]; x < end[0]; x++)
        v.push_back(data[x+shape[0]*(y+shape[1]*z)]);
    return v;
}

// the region read on the stand-in GPU: "" and its values, or the error
static std::string read(const std::string &path, const std::vector<uint64_t> &start, const std::vector<uint64_t> &end, std::vector<uint16_t> &out, const int threads = 2){
    zarr z(path);
    uint64_t n = 1;
    for(int d = 0; d < 3; d++) n *= end[d]-start[d];
    CUdeviceptr p = 0;
    if(A->cuMemAlloc(&p, 2*n)) return "no memory for the output";
    std::memset((void*)(uintptr_t)p, 0xcd, 2*n);
    std::vector<GpuRegion> g{{&z, start, end, (void*)(uintptr_t)p}};
    std::string err;
    const bool bad = gpuReadZarr(g, false, nullptr, threads, err) != 0;
    out.resize(n);
    std::memcpy(out.data(), (void*)(uintptr_t)p, 2*n);
    A->cuMemFree(p);
    return bad ? err.empty() ? "?" : err : "";
}

// the driver's fill, refused for want of memory at the refuseAt-th of a call, and after it too when refuseOn
static CUresult (*realFill)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
static int fills = 0, refuseAt = 0, refused = 0;
static bool refuseOn = false;
static CUresult fillOrNot(CUdeviceptr p, unsigned char v, size_t n, CUstream s){
    fills++;
    if(refuseAt && (fills == refuseAt || (refuseOn && fills > refuseAt))){ refused++; return (CUresult)2; }
    return realFill(p, v, n, s);
}
// A13 for one call: what is wrong, or "". call: the error or "" where its result is right; what: its name in the error
static std::string refusals(const char* what, const std::function<std::string()> &call, int &n){
    std::string wrong;
    Api* w = const_cast<Api*>(A);
    realFill = w->cuMemsetD8Async;
    w->cuMemsetD8Async = &fillOrNot;
    fills = refuseAt = 0;
    const std::string good = call();
    n = fills;
    if(!good.empty()) wrong += " with none refused: "+good+";";
    for(int at = 1; at <= n; at++) for(const bool on : {false, true}){
        fills = refused = 0;
        refuseAt = at;
        refuseOn = on;
        const std::string e = call(), how = std::string(on ? " always from fill " : " once at fill ")+std::to_string(at)+": ";
        refuseAt = 0;
        size_t before = 0, after = 0, all = 0;
        A->cuMemGetInfo(&before, &all);
        if(on) gpuReleaseBuffers();
        A->cuMemGetInfo(&after, &all);
        if(!on && (!e.empty() || refused != 1)) wrong += how+(e.empty() ? std::to_string(refused)+" refused" : e)+";";
        if(on && (e.rfind(CPPZARR_GPU_ERROR_PREFIX "Not enough GPU memory for this "+std::string(what)+" (", 0) || e.find("for the GPU kernels' own memory") == std::string::npos)) wrong += how+(e.empty() ? "NO ERROR" : e)+";";
        if(before != after) wrong += how+std::to_string(after-before)+" bytes kept;";
        if(wrong.size() > 1500) break;
    }
    w->cuMemsetD8Async = realFill;
    return wrong;
}

// two arrays read whole in one call, in memory lent to it when lent: "" and their values one after the other, or the error
static std::string readTwo(const std::string &p0, const std::string &p1, const bool lent, std::vector<uint16_t> &out){
    zarr z0(p0), z1(p1);
    const uint64_t n = shape[0]*shape[1]*shape[2], room = 64 << 20;
    CUdeviceptr p = 0, block = 0;
    if(A->cuMemAlloc(&p, 4*n) || (lent && A->cuMemAlloc(&block, room))) return "no memory for the output";
    std::vector<GpuRegion> g{{&z0, zero, shape, (void*)(uintptr_t)p}, {&z1, zero, shape, (void*)(uintptr_t)(p+2*n)}};
    GpuZarrScratch s;
    s.base = (void*)(uintptr_t)block;
    s.bytes = lent ? room : 0;
    std::string err;
    const bool bad = gpuReadZarr(g, false, nullptr, 2, err, false, lent ? &s : nullptr) != 0;
    out.resize(2*n);
    std::memcpy(out.data(), (void*)(uintptr_t)p, 4*n);
    A->cuMemFree(p);
    if(block) A->cuMemFree(block);
    return bad ? err.empty() ? "?" : err : lent && !s.used ? "the lent memory was not used" : "";
}

static uint32_t crc32c(const std::vector<uint8_t> &b){
    uint32_t c = ~0u;
    for(const uint8_t v : b){ c ^= v; for(int k = 0; k < 8; k++) c = (c >> 1) ^ (0x82F63B78u & (0u-(c & 1))); }
    return ~c;
}

// a v3 array of plain zstd chunks (C order: the shape as given is the reverse of data's, whose F order is then the file's C order)
static void plain(const std::string &path, const int level, const bool checksum, const std::vector<uint64_t> &cs = {side, side, side}){
    const uint64_t chunkBytes = 2*cs[0]*cs[1]*cs[2];
    fs::remove_all(path);
    fs::create_directories(path);
    std::ofstream(path+"/zarr.json") << R"({"zarr_format": 3, "node_type": "array", "shape": [70, 64, 90], "data_type": "uint16", "fill_value": 0, )"
        R"("chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [)" << cs[0] << ", " << cs[1] << ", " << cs[2] << R"(]}}, "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, )"
        R"("codecs": [{"name": "transpose", "configuration": {"order": [2, 1, 0]}}, {"name": "bytes", "configuration": {"endian": "little"}}, )"
        R"({"name": "zstd", "configuration": {"level": )" << level << R"(, "checksum": false}})" << (checksum ? R"(, {"name": "crc32c"})" : "") << R"(], "attributes": {}})";
    for(uint64_t i = 0; i*cs[0] < shape[0]; i++) for(uint64_t j = 0; j*cs[1] < shape[1]; j++) for(uint64_t k = 0; k*cs[2] < shape[2]; k++){
        std::vector<uint16_t> c(chunkBytes/2, 0);
        for(uint64_t z = 0; z < cs[2] && k*cs[2]+z < shape[2]; z++) for(uint64_t y = 0; y < cs[1] && j*cs[1]+y < shape[1]; y++) for(uint64_t x = 0; x < cs[0] && i*cs[0]+x < shape[0]; x++)
            c[x+cs[0]*(y+cs[1]*z)] = data[i*cs[0]+x+shape[0]*(j*cs[1]+y+shape[1]*(k*cs[2]+z))];
        std::vector<uint8_t> b(ZSTD_compressBound(chunkBytes));
        b.resize(ZSTD_compress(b.data(), b.size(), c.data(), chunkBytes, level));
        if(checksum){ const uint32_t s = crc32c(b); b.insert(b.end(), (const uint8_t*)&s, (const uint8_t*)&s+4); }
        const std::string dir = path+"/c/"+std::to_string(i)+"/"+std::to_string(j);
        fs::create_directories(dir);
        std::ofstream(dir+"/"+std::to_string(k), std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size());
    }
}

// what f prints on stderr
static std::string said(const std::string &file, const std::function<void()> &f){
    std::fflush(stderr);
    const int was = dup(2);
    if(!std::freopen(file.c_str(), "w", stderr)) return "?";
    f();
    std::fflush(stderr);
    dup2(was, 2);
    close(was);
    std::ifstream in(file);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
static int count(const std::string &s, const std::string &what){
    int n = 0;
    for(size_t at = s.find(what); at != std::string::npos; at = s.find(what, at+1)) n++;
    return n;
}

// A7: a check of the output fails (standinFail's 6 to 9), in reads of two arrays of `chunks` chunks each. strict: with CPPZARR_GPU_STRICT=1
static void guards(const std::string &p0, const std::string &p1, const bool strict, const int chunks = 18){
    std::string wrong;
    int n = 0;
    std::vector<uint16_t> out, twice(data);
    twice.insert(twice.end(), data.begin(), data.end());
    for(const char* mb : {"32", "0.05"}) for(const bool lent : {false, true}) for(const int how : {0, 6, 7, 8, 9}){
        const bool several = mb[0] == '0';
        // (8 asks for the first array's last stream and the second array in one part, 9 for several parts in lent memory)
        if((how == 8 && several) || (how == 9 && !(several && lent))) continue;
        setenv("CPPZARR_GPU_PART_MB", mb, 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", several ? mb : "64", 1);
        fail(how, how == 8 ? chunks-1 : 2);
        const std::string e = readTwo(p0, p1, lent, out);
        fail(0, 0);
        n++;
        const bool last = e.rfind(CPPZARR_GPU_ERROR_PREFIX "a check of nvCOMP ", 0) == 0 && e.find("'s output failed. ") != std::string::npos && e.find("start a new process") != std::string::npos;
        const bool said = e.rfind(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and a check of nvCOMP ", 0) == 0 && e.find("'s output failed in a read of "+std::to_string(2*chunks)+" chunks") != std::string::npos;
        if(how == 7 ? !last : how && strict ? !said : !e.empty() || out != twice)
            wrong += std::string(" ")+(several ? "several parts" : "one part")+(lent ? " in lent memory" : "")+", "+std::to_string(how)+": "+(e.empty() ? out == twice ? "NOT SEEN" : "OTHER VALUES" : e)+";";
    }
    check(wrong.empty(), "A7 "+std::to_string(n)+" reads of two arrays of "+std::to_string(chunks)+" chunks, sound or with a check of the output that fails: "+(strict ? "each said" : "right, or an error for the last guard")+(wrong.empty() ? "" : ": NO,"+wrong));
    setenv("CPPZARR_GPU_PART_MB", "32", 1);
    setenv("CPPZARR_GPU_PART_MAX_MB", "64", 1);
}

int main(int argc, char** argv){
    if(argc < 3){ std::printf("usage: gpuAgainTest <the stand-in driver> <scratch folder>\n"); return 2; }
    const bool strict = argc > 3;                     // (A4, or with an array and a stack's KiB A18: started by this test)
    // (a folder of its own in the scratch folder: a second copy of the test there would remove this one's arrays)
    const std::string driver = argv[1], dir = strict ? std::string(argv[2]) : std::string(argv[2])+"/again_"+std::to_string(getpid());
    fs::create_directories(dir);
    setenv("CPPZARR_NVCOMP_LIBRARY", driver.c_str(), 1);
    for(const char* v : {"CPPZARR_NVCOMP", "CPPZARR_GPU_STRICT", "CPPZARR_GPU_LEND", "CPPZARR_GDS", "CPPZARR_GPU_TIMEOUT", "CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB"}) unsetenv(v);
    if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
    void* lib = dlopen(driver.c_str(), RTLD_NOW | RTLD_LOCAL);
    void (*real)(int) = nullptr;
    if(lib){ real = reinterpret_cast<void (*)(int)>(dlsym(lib, "standinReal")); fail = reinterpret_cast<long (*)(int, long)>(dlsym(lib, "standinFail")); }
    auto hook = lib ? reinterpret_cast<void (*)(long, void (*)())>(dlsym(lib, "standinHook")) : nullptr;
    asked = lib ? reinterpret_cast<long (*)()>(dlsym(lib, "standinAsked")) : nullptr;
    if(lib) room = reinterpret_cast<void (*)(size_t)>(dlsym(lib, "standinFree"));
    if(lib) work = reinterpret_cast<void (*)(long*, long*, long*)>(dlsym(lib, "standinWork"));
    std::string why;
    if(!real || !fail || !hook || !asked || !room || !work || !(A = api(&why)) || (void*)A->cuInit != dlsym(lib, "cuInit")){ std::printf("FAIL  the stand-in driver was not loaded: %s\n", why.c_str()); return 1; }
    real(1);
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    A->cuDeviceGet(&dev, 0);
    A->cuDevicePrimaryCtxRetain(&ctx, dev);
    A->cuCtxSetCurrent(ctx);
    uint64_t x = 88172645463325252ull;
    data.resize(shape[0]*shape[1]*shape[2]);
    for(uint64_t i = 0; i < data.size(); i++){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; data[i] = (uint16_t)((i/7)%3000+((x >> 24)&7)); }
    noise.resize(data.size());
    for(uint16_t &v : noise){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = (uint16_t)(x >> 20); }

    if(argc > 5){
        // (one whose stack is too small ends: no core file)
        prctl(PR_SET_DUMPABLE, 0);
        // (all of the read on a thread with so much stack)
        struct Todo { const char* path; CUcontext ctx; bool right; } todo = {argv[4], ctx, false};
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_t t;
        const int no = pthread_attr_setstacksize(&attr, (size_t)std::atoi(argv[5]) << 10) || pthread_create(&t, &attr, [](void* const p) -> void* {
            Todo &d = *static_cast<Todo*>(p);
            A->cuCtxSetCurrent(d.ctx);
            std::vector<uint16_t> out;
            d.right = read(d.path, zero, shape, out, 1).empty() && (out == data || out == noise);
            return nullptr;
        }, &todo);
        if(!no) pthread_join(t, nullptr);
        _exit(no || !todo.right);
    }

    struct Array { std::string name, path; };
    std::vector<Array> arrays;
    for(const int format : {2, 3}){
        const std::string path = dir+"/again_blosc_v"+std::to_string(format)+".zarr";
        arrays.push_back({"blosc zstd, clevel 9, Zarr v"+std::to_string(format)+(format == 3 ? ", shards" : ""), path});
        if(strict) continue;
        fs::remove_all(path);
        zarr z(path, format == 3 ? std::vector<uint64_t>{64, 64, 64} : std::vector<uint64_t>{side, side, side}, 0, 9, "zstd", "blosc", 1, format == 3 ? "/" : ".", "<u2", "0", {}, "F",
               shape, format, zero, format == 3, format == 3 ? std::vector<uint64_t>{side, side, side} : std::vector<uint64_t>{1, 1, 1});
        z.write_zarray();
        z.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(z, data.data(), zero, shape, shape, 16, false, false, false)){ std::printf("FAIL  %s was not written: %s\n", path.c_str(), z.get_errString().c_str()); return 1; }
    }
    // (chunks whose bytes are no multiple of 16: see guards)
    if(!strict) plain(dir+"/again_odd.zarr", 3, false, {33, 31, 29});
    for(const int level : {19, 22, -22}){
        const std::string path = dir+"/again_zstd"+std::to_string(std::abs(level))+(level < 0 ? "c" : "")+".zarr";
        arrays.push_back({"plain zstd "+std::to_string(std::abs(level))+(level < 0 ? " and crc32c" : ""), path});
        if(!strict) plain(path, std::abs(level), level < 0);
    }
    // (what is damaged below: of a level whose frames are not followed first)
    const std::string easy = dir+"/again_zstd9.zarr";
    if(!strict) plain(easy, 9, false);
    // (and one whose frames have no sequences to follow: whole chunks of noise)
    const std::string still = dir+"/again_still.zarr";
    if(!strict){ data.swap(noise); plain(still, 3, false, {35, 32, 30}); data.swap(noise); }
    const std::vector<uint64_t> from{5, 3, 11}, to{61, 50, 80};
    // (and one with a chunk that is not stored: the fill value there)
    const std::string holed = dir+"/again_holed.zarr";
    if(!strict){
        fs::remove_all(holed);
        fs::copy(arrays[2].path, holed, fs::copy_options::recursive);
        fs::remove(holed+"/c/1/0/1");
    }
    const std::string hurt = dir+"/again_damaged.zarr", all = dir+"/again_all_damaged.zarr", err = dir+"/again_stderr.txt";
    std::vector<uint16_t> out;
    // (what must be: the CPU's own words for a damaged chunk, not a GPU error)
    auto damaged = [&](const char* label){
        fail(0, 0);
        const std::string e = read(hurt, zero, shape, out);
        check(e.find("could not be decompressed (zstd)") != std::string::npos && e.find("/c/1/1/1") != std::string::npos && e.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) != 0,
              std::string(label)+" a damaged chunk is an error, the CPU's: \""+e.substr(e.find_last_of('/') == std::string::npos ? 0 : e.find_last_of('/')+1, 100)+"\"");
    };

    if(strict){
        for(const Array &a : arrays){
            fail(0, 0);
            const std::string good = read(a.path, zero, shape, out);
            const bool same = good.empty() && out == data;
            fail(1, 5);
            const std::string e = read(a.path, zero, shape, out);
            check(same && e.rfind(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and nvCOMP", 0) == 0 && e.find("could not decompress 1 of ") != std::string::npos,
                  "A4 "+a.name+", CPPZARR_GPU_STRICT=1: a good read is right, and one that nvCOMP fails on is a GPU error"+(same ? "" : " (the good one: "+good+")")+(e.empty() ? ": NO ERROR" : ""));
        }
        damaged("A4 CPPZARR_GPU_STRICT=1:");
        guards(arrays[2].path, arrays[2].path, true);
        guards(dir+"/again_odd.zarr", dir+"/again_odd.zarr", true, 36);
        return failures ? 1 : 0;
    }

    // A2's first: one line for the whole process
    std::string lines;
    long failed = 0, reads = 0;
    lines = said(err, [&](){
        for(const char* mb : {"32", "0.05"}){
            setenv("CPPZARR_GPU_PART_MB", mb, 1);
            setenv("CPPZARR_GPU_PART_MAX_MB", mb[0] == '3' ? "64" : mb, 1);
            for(const Array &a : arrays){
                std::string bad;
                long n = 0;
                for(const bool cut : {false, true}) for(const int how : {0, 1, 2, 3, 4, 5}) for(const long at : {0L, 5L, cut ? 11L : 17L, -1L}){
                    if(!how && at) continue;
                    const std::vector<uint64_t> &s = cut ? from : zero, &e = cut ? to : shape;
                    fail(how, at);
                    const std::string why2 = read(a.path, s, e, out);
                    const long given = fail(0, 0);
                    n++;
                    failed += how != 0;
                    const std::string label = std::string(cut ? "a region" : "whole")+", failure "+std::to_string(how)+" at stream "+std::to_string(at);
                    if(bad.empty() && !why2.empty()) bad = label+": "+why2;
                    else if(bad.empty() && out != part(s, e)) bad = label+": OTHER VALUES";
                    // (every chunk was given to nvCOMP, so that the failures asked for came: the array has 3 x 2 x 3, the region is in 2 x 2 x 3)
                    // (with several parts, a read that nvCOMP fails in stops giving it more)
                    if(bad.empty() && given < (how && mb[0] != '3' ? at+1 : cut ? 12 : 18)) bad = label+": only "+std::to_string(given)+" streams for nvCOMP";
                }
                reads += n;
                check(bad.empty(), "A1 "+a.name+", parts of "+mb+" MB: "+std::to_string(n)+" reads right"+(bad.empty() ? "" : ": NO, "+bad));
            }
        }
    });
    {
        std::vector<uint16_t> want = data;
        for(uint64_t z = 32; z < 64; z++) for(uint64_t y = 0; y < 32; y++) for(uint64_t x2 = 32; x2 < 64; x2++) want[x2+shape[0]*(y+shape[1]*z)] = 0;
        std::string bad;
        for(const int how : {0, 1, 4, 5}) for(const long at : {0L, 5L}){
            fail(how, at);
            const std::string why2 = read(holed, zero, shape, out);
            if(bad.empty() && (!why2.empty() || out != want)) bad = "failure "+std::to_string(how)+" at stream "+std::to_string(at)+": "+(why2.empty() ? "OTHER VALUES" : why2);
        }
        fail(0, 0);
        fs::remove_all(holed);
        check(bad.empty(), "A1 an array with a chunk that is not stored: 8 reads right"+(bad.empty() ? "" : ": NO, "+bad));
    }
    check(count(lines, "cpp-zarr: nvCOMP") == 1 && count(lines, "\n") == 1, "A2 said once on stderr for "+std::to_string(failed)+" such reads of "+std::to_string(reads)+": "+lines.substr(0, 60)+"...");
    setenv("CPPZARR_GPU_PART_MB", "32", 1);
    setenv("CPPZARR_GPU_PART_MAX_MB", "64", 1);
    {
        int n = 0, wrong = 0;
        size_t unsized = 0;
        const std::string bad = framesizes::check(A, dir+"/again_sizes.zarr", {0, 2, -2, 65536, -32768}, n, wrong, unsized);
        check(bad.empty() && n == 36 && unsized == 10, "A9 "+std::to_string(n)+" reads of chunks of the array's size or another as on the CPU, "+std::to_string(unsized)+" of them by nvCOMP's word"+(bad.empty() ? "" : ": NO,"+bad));
    }
    {
        int n = 0, wrong = 0;
        // (with CPPZARR_GPU_STRICT=1: none of them is made again on the CPU. And where nvCOMP fails on one of the 4, that one is named)
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        size_t onGpu = 0;
        long calls0 = 0, more0 = 0, less0 = 0, calls = 0, more = 0, less = 0;
        work(&calls0, &more0, &less0);
        const std::string bad = looseframes::check(A, dir+"/again_loose.zarr", n, wrong, [&](const zarr &z){
            zarr y(z);
            CUdeviceptr p = 0;
            if(A->cuMemAlloc(&p, 2*64*64*256)) return std::string("no memory");
            std::vector<GpuRegion> g{{&y, {0, 0, 0}, {64, 64, 256}, (void*)(uintptr_t)p}};
            std::string e;
            fail(1, 2);
            const bool failed = gpuReadZarr(g, false, nullptr, 2, e) != 0;
            fail(0, 0);
            A->cuMemFree(p);
            return failed && e.find("could not decompress 1 of 4 zstd streams") != std::string::npos && e.find("/0.0.2") != std::string::npos ? std::string() : "one that fails: "+e;
        }, &onGpu);
        unsetenv("CPPZARR_GPU_STRICT");
        work(&calls, &more, &less);
        check(bad.empty() && n == 6 && onGpu == 19, "A10 "+std::to_string(n-wrong)+" of "+std::to_string(n)+" reads right of zstd frames that do not tell their size, "+std::to_string(onGpu)+" of their "+std::to_string(4*n)+" chunks by nvCOMP"+(bad.empty() ? "" : ": NO,"+bad));
        // (nvCOMP's size call is asked by what the frames decode to; the count from their headers stays the least)
        check(calls-calls0 >= 5 && less == less0, "A10 "+std::to_string(calls-calls0)+" decompressions of them, "+std::to_string(less-less0)+" with less work memory than the frames' headers say");
    }
    {
        // One chunk of 4 MiB whose frame gets room for 4 times as much, with 8 to 80 MiB of GPU memory free: always read right, by nvCOMP from
        // some size on (40 MiB at the most), on the CPU below it
        const std::string path = dir+"/again_large.zarr";
        const std::vector<uint64_t> large{128, 128, 128};
        std::vector<uint16_t> v(128*128*128);
        uint32_t x = 7;
        for(size_t i = 0; i < v.size(); i++){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; v[i] = (uint16_t)(100+(i >> 9)%200+(x & 7)); }
        const size_t bytes = 2*v.size(), plenty = (size_t)4096 << 20;
        fs::remove_all(path);
        fs::create_directories(path);
        std::ofstream(path+"/.zarray") << R"({"zarr_format": 2, "shape": [128, 128, 128], "chunks": [128, 128, 128], "dtype": "<u2", "order": "F", "fill_value": 0, "filters": null, "dimension_separator": ".", "compressor": {"id": "zstd", "level": 1}})";
        const std::vector<char> z = looseframes::frame(v.data(), bytes, 32768);
        std::ofstream(path+"/0.0.0", std::ios::binary).write(z.data(), (std::streamsize)z.size());
        room(plenty);
        CUdeviceptr p = 0;
        A->cuMemAlloc(&p, bytes);
        for(const char* strict : {"0", "1"}){
            setenv("CPPZARR_GPU_STRICT", strict, 1);
            std::string bad;
            size_t from = 0;                     // (the least MiB with which nvCOMP decoded it)
            int n = 0;
            for(size_t mib = 8; p && mib <= 80; mib++, n++){
                gpuReleaseBuffers();
                room(mib << 20);
                std::memset((void*)(uintptr_t)p, 0xcd, bytes);
                zarr y(path);
                std::vector<GpuRegion> g{{&y, zero, large, (void*)(uintptr_t)p}};
                std::string e;
                fail(0, 0);
                const bool read = !gpuReadZarr(g, false, nullptr, 2, e), right = read && !std::memcmp((void*)(uintptr_t)p, v.data(), bytes);
                const long given = fail(0, 0);
                if(given && !from) from = mib;
                if(bad.empty() && (!right || given != (from != 0))) bad = std::to_string(mib)+" MiB free: "+(!read ? e : right ? std::to_string(given)+" streams for nvCOMP" : "OTHER VALUES");
            }
            check(bad.empty() && n == 73 && from > 8 && from <= 40, "A11 CPPZARR_GPU_STRICT="+std::string(strict)+", a chunk of 4 MiB with 4 times the room, 8 to 80 MiB of GPU memory free: "+
                  std::to_string(n)+" reads right, by nvCOMP from "+std::to_string(from)+" MiB on"+(bad.empty() ? "" : ": NO, "+bad));
        }
        unsetenv("CPPZARR_GPU_STRICT");
        gpuReleaseBuffers();
        room(plenty);
        A->cuMemFree(p);
        fs::remove_all(path);
    }
    {
        offsetframes::Seen n;
        room((size_t)4096 << 20);
        const std::string bad = offsetframes::check(A, dir+"/again_offsets.zarr", 20, n);
        check(bad.empty() && n.sound == 132 && n.right == 132, "A16 "+std::to_string(n.right)+" of "+std::to_string(n.sound)+" sound frames decompressed by nvCOMP and right"+(bad.empty() ? "" : ": NO,"+bad));
        check(bad.empty() && n.changed == 2560 && n.answers[2] > 9 && n.answers[3] > 99 && n.answers[4] > 9, "A16 "+std::to_string(n.changed)+" with a byte changed, right or an error: "+
              std::to_string(n.answers[2])+" where a header names an offset larger than the frame, "+std::to_string(n.answers[3])+" where a sequence does, "+std::to_string(n.answers[4])+" whose sequences are not right: none of these to nvCOMP");
    }

    {
        offsetframes::Near n;
        const std::string bad = offsetframes::followed(A, dir+"/again_followed.zarr", 10, n);
        check(bad.empty() && n.errors == 10 && n.within == 10, "A14 of 3 chunks one that does not come out at its size when followed: "+std::to_string(n.values)+
              " that the CPU has values for, right, and "+std::to_string(n.errors)+" that it reports, and "+std::to_string(n.within)+" with an offset back before their own start"+(bad.empty() ? "" : ": NO,"+bad));
    }

    if(countsTables){
        // (2 threads, one part)
        const long a = followTables;
        const std::string e = read(still, zero, shape, out);
        const long b = followTables;
        const std::string f = read(arrays[2].path, zero, shape, out);
        const long c = followTables;
        check(e.empty() && f.empty() && b == a && c <= b+2, "A17 tables for following frames: "+std::to_string(b-a)+" sets in a read that follows none, "+std::to_string(c-b)+" in one of level 19 "+e+f);
        // (a sound frame of 1850 bytes, its size not told, as a chunk of 1024: the last of its few sequences names an offset of 1550 bytes)
        const std::string path = dir+"/again_larger.zarr";
        fs::create_directories(path);
        std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": [8, 8, 8], \"chunks\": [8, 8, 8], \"dtype\": \"<u2\", \"compressor\": {\"id\": \"zstd\", \"level\": 1}, "
            "\"fill_value\": 0, \"order\": \"F\", \"filters\": null, \"dimension_separator\": \".\"}";
        std::vector<uint8_t> v(1850), z(ZSTD_compressBound(1850));
        uint32_t x = 2463534242u;
        for(size_t i = 0; i < v.size(); i++){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; v[i] = i < 600 || (i > 1499 && i < 1550) ? (uint8_t)(x >> 9) : v[i < 1500 ? i-300 : i-1550]; }
        ZSTD_CCtx* const c1 = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(c1, ZSTD_c_contentSizeFlag, 0);
        z.resize(ZSTD_compress2(c1, z.data(), z.size(), v.data(), v.size()));
        ZSTD_freeCCtx(c1);
        std::ofstream(path+"/0.0.0", std::ios::binary).write((const char*)z.data(), (std::streamsize)z.size());
        const int asked = offsetframes::far(z, 1024);
        const long d = followTables;
        const std::string g = read(path, zero, {8, 8, 8}, out);
        const long made = followTables-d;
        check(asked == 2 && !made && g.find("0.0.0") != std::string::npos, "A17 "+std::to_string(made)+" sets in a read whose one frame names an offset larger than its chunk: decoded on the CPU, which reports it, and not followed first "+g.substr(0, 160));
        fs::remove_all(path);
    }

    if(countsTables){
        std::fflush(stdout);
        auto does = [&](const std::string &path, const int kib){
            const pid_t c = fork();
            if(!c){ execl(argv[0], argv[0], argv[1], dir.c_str(), "stack", path.c_str(), std::to_string(kib).c_str(), (char*)nullptr); _exit(9); }
            int st = 0;
            return waitpid(c, &st, 0) == c && WIFEXITED(st) && !WEXITSTATUS(st);
        };
        // (to 4 KiB)
        auto least = [&](const std::string &path){
            int no = 16, yes = 1024;
            if(!does(path, yes)) return -1;
            while(yes-no > 4) (does(path, (yes+no)/8*4) ? yes : no) = (yes+no)/8*4;
            return yes;
        };
        size_t own = 0;
        dl_iterate_phdr([](dl_phdr_info* const i, size_t, void* const n){
            if(std::strstr(i->dlpi_name, "cppZarr")) for(int k = 0; k < i->dlpi_phnum; k++) if(i->dlpi_phdr[k].p_type == PT_TLS) *static_cast<size_t*>(n) += i->dlpi_phdr[k].p_memsz;
            return 0;
        }, &own);
        const int without = least(still), with = least(arrays[2].path);
        check(without > 0 && with > 0 && with <= without+16 && own < 4096, "A18 a stack of "+std::to_string(with)+" KiB does for a read that follows frames, "+std::to_string(without)+
              " KiB for one that follows none, "+std::to_string(own)+" bytes of each thread's for the library itself");
    }

    // 8 chunks of side^3 uint16, the first ones with 3 times the room, read with from..to MiB of GPU memory free; small: 8 chunks of 32^3 of another array too
    struct Free { const char* mb; uint64_t side; int loose; size_t from, to, each; bool crc, small; };
    // (MiB that the library leaves around a part's decoded zstd blocks: where the chunks begin to have room goes by them)
    const size_t around = (size_t)((gpurounds::ZstdFront+gpurounds::ZstdSpare+(512 << 10)) >> 20);
    const auto beside = [&](const Free &f){
        setenv("CPPZARR_GPU_PART_MB", f.mb, 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", f.mb[0] == '4' ? "4" : "64", 1);
        const std::string path = dir+"/again_room.zarr";
        const std::vector<uint16_t> v = looseframes::cube(path, f.side, f.loose, looseframes::Room, f.crc ? crc32c : nullptr);
        const std::vector<uint64_t> whole{2*f.side, 2*f.side, 2*f.side}, cube32{64, 64, 64};
        const std::vector<uint16_t> v2 = f.small ? looseframes::cube(path+"2", 32, 0, looseframes::Room) : std::vector<uint16_t>();
        room((size_t)4096 << 20);
        CUdeviceptr p = 0;
        A->cuMemAlloc(&p, 2*(v.size()+v2.size()));
        std::string bad, seen;
        int n = 0;
        for(size_t mib = f.from; p && mib <= f.to; mib += f.each, n++){
            gpuReleaseBuffers();
            room(mib << 20);
            std::memset((void*)(uintptr_t)p, 0xcd, 2*(v.size()+v2.size()));
            zarr y(path), y2(f.small ? path+"2" : path);
            std::vector<GpuRegion> g{{&y, zero, whole, (void*)(uintptr_t)p}};
            if(f.small) g.push_back({&y2, zero, cube32, (void*)(uintptr_t)(p+2*v.size())});
            std::string e;
            long calls0 = 0, calls = 0, more = 0, less = 0;
            fail(0, 0);
            work(&calls0, &more, &less);
            const bool read = !gpuReadZarr(g, f.crc, nullptr, 2, e), right = read && !std::memcmp((void*)(uintptr_t)p, v.data(), 2*v.size()) && !std::memcmp((void*)(uintptr_t)(p+2*v.size()), v2.data(), 2*v2.size());
            work(&calls, &more, &less);
            const long given = fail(0, 0);
            seen += " "+std::to_string(given)+"/"+std::to_string(calls-calls0);
            // (small: those are nvCOMP's, though none of the large ones has room. 128^3: the driver has room for one of them. Parts of 32 MB: with less than 10 MiB
            // no round has two. 7 of 8: where the read finds beforehand that one of nvCOMP's would be left, all on the CPU; below 8 MiB it is the driver's refusal
            // that sends those chunks there, and the one that is left stays nvCOMP's. Else never one at a time. tight: the first two steps of those that go by
            // around, where the first chunks have no room yet. three: there the last part's three chunks may be refused, and go to the CPU whole)
            const bool tight = n < 2 && f.loose < 7 && (f.side > 64 || f.mb[0] == '4'), three = n == 1 && f.loose == 2 && f.side == 64 && f.mb[0] == '4';
            const bool well = f.small ? given == 8 : f.side > 64 ? given > 0 && (!tight || given <= 8-f.loose) : f.mb[0] == '3' && mib < 10 ? true : f.loose == 7 ? mib < 8 || mib > 9 || !given :
                              (three && given == 3) || ((tight ? given == 8-f.loose : given >= 8-f.loose) && calls-calls0 < given);
            if(bad.empty() && (!right || !well)) bad = std::to_string(mib)+" MiB free: "+(!read ? e : !right ? "OTHER VALUES" : std::to_string(given)+" streams for nvCOMP in "+std::to_string(calls-calls0));
        }
        gpuReleaseBuffers();
        room((size_t)4096 << 20);
        A->cuMemFree(p);
        fs::remove_all(path);
        fs::remove_all(path+"2");
        check(bad.empty() && n == (int)((f.to-f.from)/f.each+1), "A14 "+std::to_string(f.loose)+" of 8 chunks of "+std::to_string(f.side)+"^3"+(f.crc ? " and crc32c" : "")+(f.small ? " beside 8 of 32^3" : "")+" with 3 times the room, parts of "+f.mb+" MB, "+
              std::to_string(f.from)+" to "+std::to_string(f.to)+" MiB of GPU memory free: "+std::to_string(n)+" reads right, streams for nvCOMP and its calls:"+seen+(bad.empty() ? "" : ": NO, "+bad));
    };
    for(const int loose : {1, 2, 7}) beside({"32", 64, loose, 6, 14, 1, false, false});
    for(const int loose : {1, 2}) beside({"4", 64, loose, 6+around, 14+around, 1, false, false});
    // (where all six that are left must be nvCOMP's)
    beside({"4", 64, 2, 6+around, 6+around, 1, false, false});
    beside({"4", 64, 7, 6, 14, 1, false, false});
    beside({"4", 64, 1, 6+around, 14+around, 1, true, false});
    for(const int loose : {1, 2}) beside({"32", 128, loose, 28+around, 34+around, 2, false, false});
    beside({"32", 128, 8, 20, 24, 2, false, true});
    setenv("CPPZARR_GPU_PART_MB", "32", 1);
    setenv("CPPZARR_GPU_PART_MAX_MB", "64", 1);

    // A3: bytes inside the compressed data changed (found by decoding alone: the frame's layout stays as it was)
    for(const std::string &p : {hurt, all}){ fs::remove_all(p); fs::copy(easy, p, fs::copy_options::recursive); }
    int spoiled = 0;
    auto spoil = [&](const fs::path &file){
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()), d(chunkBytes);
        // (a place where one changed byte makes zstd fail)
        for(size_t at = b.size()/2; at+8 < b.size(); at++){
            b[at] ^= 0x55;
            if(ZSTD_isError(ZSTD_decompress(d.data(), d.size(), b.data(), b.size()))) break;
            b[at] ^= 0x55;
        }
        spoiled += ZSTD_isError(ZSTD_decompress(d.data(), d.size(), b.data(), b.size())) != 0;
        f.clear();
        f.seekp(0);
        f.write(b.data(), (std::streamsize)b.size());
    };
    spoil(hurt+"/c/1/1/1");
    int files = 1;
    for(const auto &e : fs::recursive_directory_iterator(all+"/c")) if(e.is_regular_file()){ spoil(e.path()); files++; }
    check(spoiled == files, "A3 "+std::to_string(spoiled)+" of "+std::to_string(files)+" chunks damaged so that zstd fails");
    damaged("A3");
    {
        const std::string followed = dir+"/again_damaged19.zarr";
        fs::remove_all(followed);
        fs::copy(arrays[2].path, followed, fs::copy_options::recursive);
        spoil(followed+"/c/1/1/1");
        fail(0, 0);
        const std::string e = read(followed, zero, shape, out);
        const long given = fail(0, 0);
        const bool named = e.find("/c/1/1/1 could not be decompressed (zstd)") != std::string::npos;
        check(spoiled == files+1 && named && given > 0, "A3 a damaged chunk of level 19 is an error that names it: "+std::to_string(given)+" streams for nvCOMP"+(named ? "" : ", "+e));
    }
    guards(arrays[2].path, arrays[2].path, false);
    guards(dir+"/again_odd.zarr", dir+"/again_odd.zarr", false, 36);
    {
        const std::string advice = "Don't rely on what this process holds on the GPU any more: start a new process";
        auto ends = [&](const std::string &s){ return s.size() >= advice.size() && s.compare(s.size()-advice.size(), advice.size(), advice) == 0; };
        fail(0, 0);
        const std::string both = read(hurt, zero, shape, out);
        // (a sound chunk that nvCOMP fails on first, and the damaged one found as the read is made again: nvCOMP is given what fails in 18 chunks)
        setenv("CPPZARR_GPU_PART_MB", "0.05", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "0.05", 1);
        fail(1, 0);
        const std::string later = read(hurt, zero, shape, out);
        fail(0, 0);
        setenv("CPPZARR_GPU_PART_MB", "32", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "64", 1);
        const std::string head = dir+"/again_head.zarr";
        fs::remove_all(head);
        fs::copy(easy, head, fs::copy_options::recursive);
        { std::fstream f(head+"/c/1/1/1", std::ios::in | std::ios::out | std::ios::binary); f.put('\0'); }
        const std::string own = read(head, zero, shape, out);
        fs::remove_all(head);
        // (a sound chunk 2 bytes short, before the damaged one or behind it: an error, with the advice where nvCOMP was given the part's streams. Near the
        // end of the part it is followed first and does not come out at its size: nvCOMP is given nothing, and there is no advice)
        bool mixed = true;
        std::string found;
        for(const char* const c : {"/c/0/0/0", "/c/2/1/2"}){
            fs::copy(hurt, head, fs::copy_options::recursive);
            std::ifstream f(head+c, std::ios::binary);
            const std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            std::vector<char> d(chunkBytes), z(ZSTD_compressBound(chunkBytes));
            ZSTD_CCtx* const cc = ZSTD_createCCtx();
            ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 0);
            const size_t was = ZSTD_decompress(d.data(), d.size(), b.data(), b.size()), n = ZSTD_compress2(cc, z.data(), z.size(), d.data(), d.size()-2);
            ZSTD_freeCCtx(cc);
            std::ofstream(head+c, std::ios::binary | std::ios::trunc).write(z.data(), (std::streamsize)n);
            fail(0, 0);
            const std::string e2 = read(head, zero, shape, out);
            const long given = fail(0, 0);
            const bool first = c[3] == '0';
            mixed = mixed && was == chunkBytes && !e2.empty() && given == (first ? 18 : 0) && (e2.find("start a new process") != std::string::npos) == first && ends(e2) == first;
            found += " "+std::to_string(given)+(ends(e2) ? " with it" : " without it");
            fs::remove_all(head);
        }
        check(mixed, "A6 one chunk damaged and another one, before or behind it, a sound frame of another size: the advice is there where nvCOMP was given streams, and only there:"+found);
        // (such a chunk alone: none; beside a check of the output that fails, or streams of another codec that do: the advice.
        // In this stand-in every lz4 stream fails: nothing is said about its size)
        const std::string less = dir+"/again_short.zarr", lz4 = dir+"/again_lz4.zarr";
        for(const std::string &p : {less, lz4}) fs::remove_all(p);
        fs::copy(easy, less, fs::copy_options::recursive);
        {
            std::vector<uint8_t> z(ZSTD_compressBound(chunkBytes));
            ZSTD_CCtx* const cc = ZSTD_createCCtx();
            ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 0);
            const size_t n = ZSTD_compress2(cc, z.data(), z.size(), data.data(), chunkBytes-2);
            ZSTD_freeCCtx(cc);
            std::ofstream(less+"/c/0/0/0", std::ios::binary | std::ios::trunc).write((const char*)z.data(), (std::streamsize)n);
        }
        zarr w(lz4, {side, side, side}, 0, 5, "lz4", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, zero, false, {1, 1, 1});
        w.write_zarray();
        w.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(w, data.data(), zero, shape, shape, 16, false, false, false)){ std::printf("FAIL  %s was not written: %s\n", lz4.c_str(), w.get_errString().c_str()); return 1; }
        fail(0, 0);
        const std::string alone = read(less, zero, shape, out);
        fail(6, 0);
        const std::string checked = read(less, zero, shape, out);
        fail(0, 0);
        const std::string beside = readTwo(less, lz4, false, out);
        const long given2 = fail(0, 0);
        const bool names = alone.find("again_short.zarr/c/0/0/0") != std::string::npos && checked.find("again_short.zarr/c/0/0/0") != std::string::npos && beside.find("again_short.zarr/c/0/0/0") != std::string::npos;
        check(names && !ends(alone) && ends(checked) && ends(beside) && given2 == 18, "A6 a sound frame of another size: the advice is "+std::string(ends(alone) ? "THERE" : "not there")+" where it is all that fails, "+
              (ends(checked) ? "" : "NOT ")+"there beside a failed check of the output, "+(ends(beside) ? "" : "NOT ")+"there beside another codec's failed streams"+(names ? "" : ": "+alone+" | "+checked+" | "+beside));
        fail(1, 5);
        std::string sound;
        const std::string line = said(err, [&](){ sound = read(arrays[2].path, zero, shape, out); });
        fail(0, 0);
        check(ends(both) && ends(later) && later.find("/c/1/1/1") != std::string::npos && !own.empty() && own.find("start a new process") == std::string::npos &&
              sound.empty() && out == data && line.find("start a new process") == std::string::npos && lines.find("start a new process") == std::string::npos,
              "A6 the advice to start a new process: "+std::string(ends(both) ? "" : "NOT ")+"there where nvCOMP and the CPU fail, "+(ends(later) ? "" : "NOT ")+"in the read made again, "+
              (own.find("start a new process") == std::string::npos ? "not" : "BUT ALSO")+" where nvCOMP was not given the chunk (\""+own.substr(own.find_last_of('/')+1, 60)+"\"), nor where the read is right");
    }
    setenv("CPPZARR_GPU_PART_MB", "0.05", 1);
    setenv("CPPZARR_GPU_PART_MAX_MB", "0.05", 1);
    fail(0, 0);
    const std::string e = read(all, zero, shape, out);
    const long given = fail(0, 0);
    check(e.find("could not be decompressed (zstd)") != std::string::npos && e.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) != 0 && given <= (files-1)/2,
          "A3 a wholly damaged array of "+std::to_string(files-1)+" chunks fails once "+std::to_string(given)+" of them were given to nvCOMP");

    // A8: 22 chunks that compress badly and 54 that compress well: the third part holds over twice the decoded bytes of the first two (over 1 MiB, the
    // smallest buffer), and needs a new buffer
    {
        const std::vector<uint64_t> tall{32, 32, 32*76};
        const std::string path = dir+"/again_tall.zarr";
        std::vector<uint16_t> want(32*32*32*76);
        for(size_t i = 0; i < want.size(); i++){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; want[i] = (uint16_t)((i/900)%3000+((x >> 24) & (i < 22*32768 ? 4095 : 7))); }
        fs::remove_all(path);
        zarr w(path, {side, side, side}, 0, 5, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", tall, 2, zero, false, {1, 1, 1});
        w.write_zarray();
        w.set_chunkInfo(zero, tall);
        if(parallelWriteZarr(w, want.data(), zero, tall, tall, 16, false, false, false)){ std::printf("FAIL  %s was not written: %s\n", path.c_str(), w.get_errString().c_str()); return 1; }
        setenv("CPPZARR_GPU_PART_MB", "0.5", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "0.5", 1);
        const size_t bytes = 2*want.size(), plenty = (size_t)4096 << 20;
        room(plenty);
        CUdeviceptr to2 = 0, block = 0;
        A->cuMemAlloc(&to2, 2*bytes);
        for(const int arrays2 : {1, 2}) for(const int lend : {0, 1, 2}){
            GpuZarrScratch s;
            std::string bad;
            long n = 0, right = 0, both = 0, later = 0;
            auto once = [&](const int how, const long at, const long nth, const size_t left){
                gpuReleaseBuffers();
                room(plenty);
                std::memset((void*)(uintptr_t)to2, 0xcd, 2*bytes);
                zarr z1(path), z2(path);
                std::vector<GpuRegion> g{{&z1, zero, tall, (void*)(uintptr_t)to2}};
                if(arrays2 == 2) g.push_back({&z2, zero, tall, (void*)(uintptr_t)(to2+bytes)});
                const long before = asked();
                shortFrom = -1;
                fail(how, at);
                leave = left;
                if(nth) hook(nth, squeeze);
                if(!nth && how){ room(left); shortFrom = before; }
                std::string e;
                const bool failed2 = gpuReadZarr(g, false, nullptr, 2, e, false, &s) != 0;
                hook(0, nullptr);
                const long given = fail(0, 0);
                room(plenty);
                bool same = !failed2;
                for(int k = 0; k < arrays2 && same; k++) same = !std::memcmp((void*)(uintptr_t)(to2+k*bytes), want.data(), bytes);
                n++;
                right += same;
                if(same && shortFrom >= 0 && given > at){ both++; later += shortFrom-before >= 2; }
                if(!same && bad.empty() && !(failed2 && how && e.find("Not enough GPU memory") != std::string::npos))
                    bad = "failure "+std::to_string(how)+" at stream "+std::to_string(at)+", "+std::to_string(left)+" bytes left after buffer "+std::to_string(nth)+": "+(failed2 ? e : "OTHER VALUES");
            };
            once(0, 0, 0, 0);
            const uint64_t need = s.needed;
            if(lend){
                A->cuMemAlloc(&block, need);
                s = GpuZarrScratch();
                s.base = (void*)(uintptr_t)block;
                s.bytes = lend == 1 ? need : need/2;
            }
            for(const int how : {1, 5}) for(const long at : {0L, 30L, 60L, 70L}) for(const size_t left : {(size_t)2000, (size_t)3000000}) for(long nth = 0; nth < 13; nth += nth < 6 ? 1 : 2) once(how, at, nth, left);
            if(lend) A->cuMemFree(block);
            check(bad.empty() && (lend == 1 || (both > 20 && later > 10)), "A8 "+std::to_string(arrays2)+(arrays2 == 1 ? " array, " : " arrays, ")+(!lend ? "no lent memory" : lend == 1 ? "lent memory" : "too little lent memory")+": "+std::to_string(n)+" reads, "+
                  std::to_string(right)+" right, "+std::to_string(both)+" of them with little room left and a stream that fails, "+std::to_string(later)+" from the third part on, the others an error for want of memory"+(bad.empty() ? "" : ": NO, "+bad));
        }
        A->cuMemFree(to2);
        fs::remove_all(path);
    }

    // A5 (compressions are not real here: 64 bytes a stream)
    {
        real(0);
        CUdeviceptr in = 0;
        A->cuMemAlloc(&in, 2*data.size());
        std::memcpy((void*)(uintptr_t)in, data.data(), 2*data.size());
        std::string got[2];
        for(const int how : {0, 2}){
            const std::string path = dir+"/again_written.zarr";
            fs::remove_all(path);
            zarr z(path, {side, side, side}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, zero, false, {1, 1, 1});
            z.write_zarray();
            z.set_chunkInfo(zero, shape);
            fail(how, -1);
            got[how/2] = gpuWriteZarr(z, (const void*)(uintptr_t)in, zero, shape, shape, {1, shape[0], shape[0]*shape[1]}, 16, false, false, true, nullptr) ? z.get_errString() : "";
            fail(0, 0);
            fs::remove_all(path);
        }
        check(got[0].empty() && !got[1].empty(), "A5 a write whose compressor says nothing about its streams fails: \""+got[1].substr(0, 90)+"\""+(got[0].empty() ? "" : "; AND ONE THAT WORKS FAILS: "+got[0]));
        A->cuMemFree(in);
        // Pinned memory refused with what is asked beyond the need, given without: the same files as where nothing is refused, of a whole write and of one that cuts chunks
        auto twice = reinterpret_cast<long (*)(int)>(dlsym(lib, "standinPinTwice"));
        const uint64_t n = 160;
        const std::vector<uint64_t> whole{n, n, n}, from{5, 6, 7}, to{n-4, n-3, n-2};
        A->cuMemAlloc(&in, 2*n*n*n);
        for(uint64_t i = 0; i < n*n*n; i++) ((uint16_t*)(uintptr_t)in)[i] = data[i%data.size()];
        for(const char* const cname : {"none", "zstd"}){
            std::string files[2], said;
            long refused = 0;
            for(const int on : {0, 1}){
                const std::string path = dir+"/again_pinned.zarr";
                fs::remove_all(path);
                gpuReleaseBuffers();
                zarr z(path, {side, side, side}, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", whole, 2, zero, false, {1, 1, 1});
                z.write_zarray();
                twice(on);
                for(const bool cut : {false, true}){
                    const std::vector<uint64_t> &s = cut ? from : zero, &e = cut ? to : whole, size{e[0]-s[0], e[1]-s[1], e[2]-s[2]};
                    z.set_chunkInfo(s, e);
                    if(gpuWriteZarr(z, (const void*)(uintptr_t)in, s, e, size, {1, size[0], size[0]*size[1]}, 16, false, false, true, nullptr)) said += " "+z.get_errString();
                }
                const long times = twice(0);
                if(on) refused = times;
                std::vector<std::string> names;
                for(const auto &f : fs::directory_iterator(path)) names.push_back(f.path().string());
                std::sort(names.begin(), names.end());
                for(const std::string &f : names){
                    std::ifstream file(f, std::ios::binary);
                    files[on] += f+std::string(std::istreambuf_iterator<char>(file), {});
                }
                fs::remove_all(path);
            }
            check(said.empty() && refused > 1 && !files[0].empty() && files[0] == files[1], std::string("A19 writes (")+cname+") whose pinned memory is refused "+std::to_string(refused)+" times with more than they need, and given without: "+(said.empty() ? "the same files" : "FAIL,"+said));
        }
        gpuReleaseBuffers();
        A->cuMemFree(in);
        real(1);
    }
    {
        // (a chunk that is not stored: the read fills its place too)
        const std::string path = dir+"/again_refused.zarr";
        plain(path, 3, false);
        fs::remove(path+"/c/1/1/1");
        std::vector<uint16_t> want(data), out;
        for(uint64_t z = side; z < 2*side; z++) for(uint64_t y = side; y < 2*side; y++) for(uint64_t x = side; x < 2*side; x++) want[x+shape[0]*(y+shape[1]*z)] = 0;
        int n = 0, m = 0;
        std::string bad = refusals("read", [&](){ const std::string e = read(path, zero, shape, out); return e.empty() && out != want ? std::string("OTHER VALUES") : e; }, n);
        check(bad.empty() && n >= 4, "A13 a read whose "+std::to_string(n)+" fills of GPU memory in turn find no memory: right after one, the error for the kernels' memory and nothing kept after more"+(bad.empty() ? "" : ": NO,"+bad));
        CUdeviceptr in = 0;
        A->cuMemAlloc(&in, 2*data.size());
        std::memcpy((void*)(uintptr_t)in, data.data(), 2*data.size());
        real(0);
        bad = refusals("write", [&](){
            fs::remove_all(path);
            zarr z(path, {side, side, side}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, zero, false, {1, 1, 1});
            z.write_zarray();
            z.set_chunkInfo(zero, shape);
            return gpuWriteZarr(z, (const void*)(uintptr_t)in, zero, shape, shape, {1, shape[0], shape[0]*shape[1]}, 16, false, false, true, nullptr) ? z.get_errString() : std::string();
        }, m);
        real(1);
        check(bad.empty() && m >= 2, "A13 a write whose "+std::to_string(m)+" fills in turn find no memory: likewise"+(bad.empty() ? "" : ": NO,"+bad));
        A->cuMemFree(in);
        fs::remove_all(path);
    }
    std::fflush(stdout);
    const pid_t child = fork();
    if(child == 0){ execl(argv[0], argv[0], argv[1], dir.c_str(), "strict", (char*)nullptr); _exit(9); }
    int st = 0;
    waitpid(child, &st, 0);
    check(WIFEXITED(st) && WEXITSTATUS(st) == 0, "A4 CPPZARR_GPU_STRICT=1, in a process of its own");
    for(const Array &a : arrays) fs::remove_all(a.path);
    for(const std::string &p : {hurt, all, err}) fs::remove_all(p);
    std::printf("%d of %d checks of streams nvCOMP fails on passed\n", total-failures, total);
    std::error_code gone;
    fs::remove_all(dir, gone);
    return failures ? 1 : 0;
}
