// Work set aside after a timeout holds up its own CUDA context only (Linux, an NVIDIA GPU; skipped without one):
// gpuLostTest <dir>. P is GPU 0's primary context, X a second context of GPU 0 (cuCtxCreate), Q GPU 1's primary context
// when a second GPU is visible. A kernel on a stream of P holds every multiprocessor of GPU 0 (2 blocks of 1,024 threads
// each) for 30 s, so that P's reads cannot run; it ends by itself. Every call runs on a thread of its own with 120 s to
// return: one that does not is a failure (a hang is what this could cause on another driver), and the test exits.
//   G1 P: a read with CPPZARR_GPU_TIMEOUT=1 fails in 0.5 to 4 s, saying that its work may still write into out
//   G2 P: a read right after fails within 0.1 s with the lost-work text
//   G3 X: its first read (the context set up now, and nvCOMP's first use there) reads right, the kernel still running
//   G4 X: a write, read back on the CPU, is right
//   G5 X: a read of twice the data: X keeps no buffer for later (its outgrown buffers were freed as the call ended)
//   G6 gpuReleaseBuffers meanwhile: under 2 s; X's slots hold no GPU buffer, P's set-aside slot holds its buffers, and the
//      device's free memory rose by X's buffers (within 8 MiB)
//   G7 P: a read and a write after X's calls fail within 0.1 s each with the lost-work text
//   G8 Q (two GPUs): its first read, a write, a bigger read and gpuReleaseBuffers work as G3 to G6 say; 5 warm reads
//      beside the kernel take 0.7 to 1.3 times what they take after it
//   G9 P once the kernel has ended: a read is right; no slot is set aside; gpuReleaseBuffers frees P's buffers; the reads
//      refused before wrote nothing into their outputs
// X is not destroyed while the kernel runs (a teardown waits for it); the test ends with _exit.
// Then nvCOMP's start (see Ctx's nvDec in src/gpu/gpucommon.h), each case a process of its own (gpuLostTest --start
// <case> <strict> <dir>: nvCOMP's state and the stderr note are the process's), in a context made with cuCtxCreate where
// nothing has run, the GPU filled with raw allocations so that the start alone meets the full device: the calls are lent
// a block made before the fill that holds their parts (GpuZarrScratch, keep false). need: nvStartNeed of the GPU (16 MiB
// and 0.5 MiB a multiprocessor for zstd's decompressor). Each case not strict and with CPPZARR_GPU_STRICT=1.
//   N1 a context's first zstd read with need/2 free (lent a block; and with none, a small array): right data decoded on
//      the host, the decompressor not started, the reason "too short for nvCOMP's start" (gpuZarrNvcompVersion); the fill
//      freed, 1.1 s later: right, and started. Strict: the strict text, out untouched, no slot set aside; then right
//   N2 the same with no block, the context's slots keeping an uncompressed read's buffers of more than need: those are
//      freed for the start, and the read is nvCOMP's (started), strict or not
//   N3 first lz4, zlib and gzip reads with 6 MiB free: as N1, each codec
//   N4 first zstd and lz4 writes with 6 MiB free: written through host memory, right; the fill freed, 1.1 s later:
//      compressed by nvCOMP (started), right. Strict: the strict text ("would be compressed on the CPU")
//   N5 a start that fails all the same (the driver table's cuMemGetInfo made to report 1 GiB more, and X marked as one
//      where the library's module before the start cannot be loaded): the read is right, its chunks decoded on the host,
//      the decompressor kept as one that cannot start (strict: the read fails with "nvCOMP's zstd decompressor could not
//      start on this GPU (status 1000 ..."); the table put back and the fill freed: the next read is right, decoded on
//      the host (strict: it fails, "nvCOMP is not available (its zstd decompressor could not start ..."); reads in
//      another context are nvCOMP's
//   N6 an lz4 read (nvCOMP's), a zstd decompressor start that fails (as N5), then the lz4 read again and a first zlib
//      read: both right and nvCOMP's (a 1000 nvCOMP may hand on from the failed start is tried once more). (A zstd
//      compressor start, which the sibling library saw hand its error on to the next decompression, could not be made to
//      fail here: on an A100 it started with 4 MiB counted free, the least the driver left)
//   N7 a first lz4 write lent nothing, of one chunk (a part that cannot be cut), with free memory its buffers and 8 MiB
//      (measured by the same write in a third context): lz4's start, its first compression, comes after the part's
//      buffers, which fit while they and the start's 16 MiB do not: the write goes through host memory and is right, the
//      compressor not started, said once (strict: the strict text); the fill freed, 1.1 s later: compressed by nvCOMP
// What takes the GPU memory a start or a launch needs between the library's question for it and its use (K cases):
//   K1 a first zstd read with 512 MiB free; as its resolve kernel is launched, its buffers made, other code takes all but
//      1 MiB: right, and nvCOMP's (the library's module took the start's share before)
//   K2 that module's load refused for want of memory, once (the device filled just before, that fill freed after), again
//      with 512 MiB free: right, nvCOMP's, two loads. Then K12: with the whole device free, in a process of its own: right,
//      nvCOMP's, no load of the library's
//   K3 the kernels' memory lost to a refused load of the test's own module, and other code takes that room: a warm lz4
//      read gets the sized error "for the GPU kernels' own memory", out untouched, its slots hold no GPU buffer; the
//      room given back: right
//      K3w the same with a warm lz4 write, which is right, read back, once the room is given back
//   K4 the scatter kernel's launch answers out of memory once: right; always: that sized error, its slots empty; then right
//   K5 8 threads' first zstd reads together, the start's reserve and 40 MiB free, each free-memory answer held 50 ms
//      before it is given: every read right
//   K6 the growth lock held by the test, CPPZARR_GPU_TIMEOUT=1: a first zstd read is right within 4 s, on the host, the
//      decompressor not marked (strict: the strict text); a read that only grows is right within 4 s; the lock let go:
//      nvCOMP's
//   K8 CUDA_MODULE_LOADING=EAGER, 1 MiB more free than the start takes by a lazy loading's rule: a first zstd read is
//      right on the host, the decompressor not marked (strict: the strict text); with 34 MiB more: right, nvCOMP's
//   K9 as K5 with reads whose buffers fit the free memory and not the start beside them: every read right, on the CPU (where
//      others' buffers took the room between the two questions that tell one want from the other, a read failed)
//   K10 all of the device's free memory taken, the slots' buffers there (of calls with zstd): a first lz4 write, then a first
//      lz4 read, each right (strict: or the strict text), nvCOMP's part not marked as one that cannot start; the memory given
//      back: nvCOMP's.
//      K11 the same with zstd, after calls with lz4
// A call given a GpuZarrScratch (keep or not) is first asked, once for each part of nvCOMP and context, to have its
// caller's allocator give its cache back (case b, GpuZarrScratch's item 9: the sized error with the give-back words): in
// N1, N3 and N4, whose calls are lent a block, the first call gets the words (out untouched), and the call made again is
// the case as written above (strict too: the words first, then the strict text); N1's third call gets no words. And:
//   N1b a first zstd read lent a block, need/2 free: the sized error and the words, out untouched, nothing set aside, the
//      decompressor not started, the short second not started; the fill freed: right, and nvCOMP's
//   N1k the same with keep true and no block (a small call of the Python wrapper), on the small array: the words, then the
//      call again on the host (strict: the strict text); the fill freed, 1.1 s later: nvCOMP's
//   N1w a read with no scratch first (the host route, which starts the short second), then within that second a read
//      lent a block: the words, not the host route
//   N1x while a read's work is set aside in the primary context (a kernel holds GPU 0; CPPZARR_GPU_TIMEOUT=1): a first
//      zstd read in X lent a block, short of its start: no words (the host route at once; strict: the strict text); once
//      the kernel and that work have ended, a first lz4 read in X short of its start: the words, "lz4 decompressor"
//   N7b N7's write given a scratch with keep true and no block: the words ("lz4 compressor"), then N7's second call
// And a caller that says its allocators cache nothing (GpuZarrScratch's nothingCached, item 10; the sibling library
// cpp-tiff's C24 design), the device filled so that a zstd read's smallest part fits and nvCOMP's start beside it does
// not (x2Level: its buffers and half the start, measured; X2d at about 40 MiB, X2c at 11):
//   X2a a first zstd read with nothingCached, no block, keep false: one call, right on the host, no words, needed under
//      64 MiB, startShort set (strict: the strict text, no words); then a call without it (keep true): the words (the
//      asked-once state not used up)
//   X2b the same with keep true
//   X2c a first zstd write with nothingCached, 11 MiB free (more than the host route's smallest part needs, which 6 was
//      not on an A100, and less than the 16 the compressor's start needs): through host memory in one call, right,
//      startShort set; then the words for a write without it
//   X2d within the short second a read with nothingCached asks the free memory as often as one with no scratch (the
//      small array)
//   X2e a read without it (keep true, no block): the words, then the call again: right on the host, needed under 64
//      MiB (the CPU route's need from the turn on, not the GPU route's plan), startShort set
// And a context marked "cannot tell" (markCannotTell, as when an exception escaped a call there), which frees nothing:
//   M1 8 zstd reads and 8 zstd writes in X, marked, each given a scratch with keep false and no memory (lent no room):
//      all right, and the device's free memory after the third read (write) stays within 16 MiB of it at every later
//      one, the calls using and growing the slots' own buffers as with keep true (through the L6 fixup each such call
//      made buffers of its own, which went to the context's list and stayed there: the free memory fell by about a
//      call's need each time), and the slots' bytes the same from the third call on
//   M2 X marked: a zstd read warms a slot, the device is filled to 4 MiB free, a read of one 320^3 chunk (which cannot
//      be cut) fails with the sized error (without CPPZARR_GPU_STRICT it runs twice: with CPPZARR_GPU_LIMIT=0 so, else right,
//      decompressed on the CPU), whose words say that X keeps its buffers (not other calls, not
//      gpu_release_buffers()) and that what PyTorch or CuPy cache cannot be given back until that work ends, with no
//      free advised (no empty_cache(), free_all_blocks() or clearing gpuArrays), and the warm read is right again, the
//      slots' bytes and the free memory as they were; the same for writes (before marked contexts kept them, the failed
//      call let the slots' buffers go into X's list for good, and the next call found no room for new ones). Without
//      nvCOMP the one-chunk call may work (its chunk decoded on the host); one that fails has those words too
//   M3 X marked: 6 reads of rising size (12 to 32 MiB decoded): the buffers the slots outgrew, kept in X's list, come to
//      no more than the slots' bytes at the end (the grows doubling, see growDeviceLater)
// M1 to M3 also run without nvCOMP (not strict). The mark lasts until X is destroyed: each case's process ends instead
// Then the refusal cases (tests/gpurefuse.h, each a process of its own: gpuLostTest --refuse <case> <dir>): cuMemAlloc
// refused on the calling thread while cuMemGetInfo reports room, and every read, write and slab ladder bounded
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"

namespace fs = std::filesystem;
using namespace czcuda;

namespace {
const Api* A = nullptr;
int failures = 0, total = 0;
void ckd(const CUresult r, const char* what){
    if(r){ std::printf("ERROR %s: %s\n", what, errorText(A, r).c_str()); std::fflush(stdout); _exit(2); }
}
void check(const bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if(!ok) failures++;
}
double since(const std::chrono::steady_clock::time_point t0){
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
}
std::string secs(const double s){
    char b[32];
    std::snprintf(b, sizeof b, "%.3f s", s);
    return b;
}
const std::string lostWords = "the GPU is still running the work of an earlier call that timed out";
bool mayRun(const std::string &e){ return e.find("its work may still write into out") != std::string::npos; }
// f on a thread of its own with 120 s to return; a call that does not return is a hang: the test ends
void deadline(const std::string &what, const std::function<void()> &f){
    std::atomic<bool> done{false};
    std::thread t([&](){ f(); done = true; });
    const auto t0 = std::chrono::steady_clock::now();
    while(!done.load() && since(t0) < 120) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if(!done.load()){
        std::printf("FAIL  %s did not return within 120 s (a hang)\n", what.c_str());
        std::fflush(stdout);
        _exit(1);
    }
    t.join();
}
// A blosc zstd array of uint16, F order, 64^3 chunks, of shape s, written on the CPU; its values in v
bool makeArray(const std::string &path, const std::vector<uint64_t> &s, std::vector<uint16_t> &v){
    const uint64_t n = s[0]*s[1]*s[2];
    v.resize(n);
    for(uint64_t i = 0; i < n; i++) v[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", s, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        const std::vector<uint64_t> zero{0, 0, 0};
        Zw.set_chunkInfo(zero, s);
        return !parallelWriteZarr(Zw, v.data(), zero, s, s, 16, false, false, false);
    }
    catch(const std::string &e){ std::printf("could not write %s: %s\n", path.c_str(), e.c_str()); return false; }
}
// The GPU read of a whole array into out (memory of any context: the call makes its context current itself)
uint8_t readInto(const std::string &path, const std::vector<uint64_t> &s, const CUdeviceptr out, const CUstream st, std::string &err){
    zarr Z(path);
    const std::vector<uint64_t> zero{0, 0, 0};
    Z.set_chunkInfo(zero, s);
    std::vector<GpuRegion> regions{{&Z, zero, s, (void*)(uintptr_t)out}};
    return gpuReadZarr(regions, false, st, 4, err);
}
// The GPU write of GPU data (s, F order) to a new zstd array at path
uint8_t writeFrom(const std::string &path, const std::vector<uint64_t> &s, const CUdeviceptr data, const CUstream st, std::string &err){
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", s, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, s);
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, s, s, {1, s[0], s[0]*s[1]}, 16, false, false, true, st);
        err = Z.get_errString();
        return r;
    }
    catch(const std::string &e){ err = e; return 1; }
}
// Whether the array at path reads on the CPU as v
bool cpuReadsAs(const std::string &path, const std::vector<uint64_t> &s, const std::vector<uint16_t> &v){
    try{
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, s);
        std::vector<uint16_t> back(v.size());
        if(parallelReadZarr(Z, back.data(), zero, s, s, 16)) return false;
        return back == v;
    }
    catch(const std::string &){ return false; }
}
// Device memory of context c (made current on this thread, and P after); copies on a non-blocking stream of c's own
// (made before the kernel: not the legacy default stream, whose copies can wait behind other streams' kernels)
CUcontext P = nullptr;
std::vector<std::pair<CUcontext, CUstream>> copyStreams;
CUstream copyStream(const CUcontext c){
    for(auto &cs : copyStreams) if(cs.first == c) return cs.second;
    CUstream st = nullptr;
    ckd(A->cuStreamCreate(&st, 1), "cuStreamCreate");
    copyStreams.push_back({c, st});
    return st;
}
void toDevice(const CUcontext c, const CUdeviceptr d, const void* h, const uint64_t n){
    ckd(A->cuCtxSetCurrent(c), "cuCtxSetCurrent");
    const CUstream st = copyStream(c);
    ckd(A->cuMemcpyHtoDAsync(d, h, n, st), "cuMemcpyHtoDAsync");
    ckd(A->cuStreamSynchronize(st), "cuStreamSynchronize");
    ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
}
CUdeviceptr allocIn(const CUcontext c, const uint64_t n){
    ckd(A->cuCtxSetCurrent(c), "cuCtxSetCurrent");
    CUdeviceptr p = 0;
    ckd(A->cuMemAlloc(&p, n), "cuMemAlloc");
    ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
    return p;
}
// out (of context c) holds v; or, with fill, every byte is fill
bool holds(const CUcontext c, const CUdeviceptr out, const std::vector<uint16_t> &v, const int fill = -1){
    ckd(A->cuCtxSetCurrent(c), "cuCtxSetCurrent");
    std::vector<uint16_t> h(v.size());
    const CUstream st = copyStream(c);
    const bool got = !A->cuMemcpyDtoHAsync(h.data(), out, h.size()*2, st) && !A->cuStreamSynchronize(st);
    ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
    if(!got) return false;
    if(fill < 0) return h == v;
    const uint16_t f = (uint16_t)(fill | (fill << 8));
    return std::all_of(h.begin(), h.end(), [&](uint16_t x){ return x == f; });
}
// The GPU memory a context's slots hold
// (what the start cases touch of a context's inside)
std::mutex& growLock(Ctx &cx){ return cx.growM; }
void noStartModule(Ctx &cx){ cx.startMod = StartModNone; }
uint64_t slotBytes(Ctx &cx){
    std::lock_guard<std::mutex> g(cx.m);
    uint64_t n = 0;
    for(auto &s : cx.slots) n += s->compBytes+s->decBytes+s->workBytes+s->tempBytes;
    for(auto &s : cx.writeSlots) n += s->dinBytes+s->uncBytes+s->compBytes+s->workBytes+s->tempBytes+s->dopsBytes+s->packedBytes;
    return n;
}
uint64_t freeNow(){
    size_t f = 0, t = 0;
    A->cuMemGetInfo(&f, &t);
    return f;
}
}  // namespace

// ---------------------------------------------------------------- nvCOMP's start
namespace {
const std::vector<uint64_t> sBig{256, 256, 256}, sSmall{64, 64, 64}, sNone{512, 512, 512}, sOne{320, 320, 320}, sRise{128, 128, 1280};
// The start cases' arrays (written by the parent): uint16, F order
std::string startPath(const std::string &dir, const char* kind){ return dir+"/st_"+kind+".zarr"; }
bool makeStartArrays(const std::string &dir){
    struct K { const char* kind; const char* cname; std::vector<uint64_t> shape, chunks; };
    const K ks[] = {{"zstd", "zstd", sBig, {128, 128, 128}}, {"small", "zstd", sSmall, {32, 32, 32}}, {"lz4", "lz4", sBig, {128, 128, 128}},
                    {"zlib", "zlib", sBig, {128, 128, 128}}, {"gzip", "gzip", sBig, {128, 128, 128}}, {"none", "none", sNone, {128, 128, 128}},
                    {"one", "zstd", sOne, sOne}, {"rise", "zstd", sRise, {128, 128, 128}}};
    for(const K &k : ks){
        const uint64_t n = k.shape[0]*k.shape[1]*k.shape[2];
        std::vector<uint16_t> v(n);
        for(uint64_t i = 0; i < n; i++) v[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
        const std::string path = startPath(dir, k.kind);
        std::error_code ec;
        fs::remove_all(path, ec);
        try{
            zarr Zw(path, k.chunks, 0, 1, k.cname, "blosc", 1, ".", "<u2", "0", {}, "F", k.shape, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            const std::vector<uint64_t> zero{0, 0, 0};
            Zw.set_chunkInfo(zero, k.shape);
            if(parallelWriteZarr(Zw, v.data(), zero, k.shape, k.shape, 16, false, false, false)) return false;
        }
        catch(const std::string &e){ std::printf("could not write %s: %s\n", path.c_str(), e.c_str()); return false; }
    }
    return true;
}
std::vector<uint16_t> valuesOf(const std::vector<uint64_t> &sh){
    const uint64_t n = sh[0]*sh[1]*sh[2];
    std::vector<uint16_t> v(n);
    for(uint64_t i = 0; i < n; i++) v[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
    return v;
}
// (the start case's state: its context X, current on the main thread; the fill; the lent block)
CUcontext SX = nullptr;
std::vector<CUdeviceptr> fillBlocks;
// The device filled with raw allocations in X until about target bytes are free; the free memory then
uint64_t fillTo(const uint64_t target){
    uint64_t step = (uint64_t)1 << 30;
    const uint64_t least = target ? (uint64_t)64 << 10 : 4096;
    for(int guard = 0; guard < 100000; guard++){
        const uint64_t f = freeNow();
        if(f <= target) break;
        const uint64_t want = f-target;
        while(step > want && step > least) step /= 2;
        if(step > want) break;
        CUdeviceptr p = 0;
        if(A->cuMemAlloc(&p, step)){
            if(step <= least) break;
            step /= 2;
            continue;
        }
        fillBlocks.push_back(p);
    }
    return freeNow();
}
// The driver may count as free what no allocation gets (8 to 10 MiB on one A100, up to 3 on a TITAN V), and refuse the fill's
// last blocks above its target. A case that needs less free than a start takes (limit) then takes that part off the driver
// table's cuMemGetInfo until the fill is freed: the library is told what can be had
CUresult (*realInfoF)(size_t*, size_t*) = nullptr;
uint64_t notHad = 0;
CUresult hadInfo(size_t* f, size_t* t){
    const CUresult r = realInfoF(f, t);
    if(!r) *f -= std::min<size_t>(*f, (size_t)notHad);
    return r;
}
// The free memory, and what is taken off it, for a test's line
std::string freeSaid(const uint64_t f){
    return std::to_string(f >> 20)+" MiB free"+(notHad ? " ("+std::to_string(notHad >> 20)+" MiB more that the driver counts and no allocation gets are not told)" : std::string());
}
void freeFill(){
    for(const CUdeviceptr p : fillBlocks) A->cuMemFree(p);
    fillBlocks.clear();
    if(realInfoF){ const_cast<Api*>(A)->cuMemGetInfo = realInfoF; realInfoF = nullptr; notHad = 0; }
}
// A read of a whole array into out, lent block (bytes; 0: none), in the calling thread (X's memory: the call makes X current)
uint8_t startRead(const std::string &path, const std::vector<uint64_t> &sh, const CUdeviceptr out, const CUdeviceptr block,
                  const uint64_t bytes, std::string &err){
    zarr Z(path);
    const std::vector<uint64_t> zero{0, 0, 0};
    Z.set_chunkInfo(zero, sh);
    std::vector<GpuRegion> regions{{&Z, zero, sh, (void*)(uintptr_t)out}};
    GpuZarrScratch sc;
    sc.base = (void*)(uintptr_t)block;
    sc.bytes = bytes;
    sc.keep = false;
    const uint8_t r = gpuReadZarr(regions, false, nullptr, 4, err, false, block ? &sc : nullptr);
    A->cuCtxSetCurrent(SX);
    return r;
}
// The same with a scratch always passed (keep: its keep; block 0: none lent)
uint8_t startReadK(const std::string &path, const std::vector<uint64_t> &sh, const CUdeviceptr out, const CUdeviceptr block,
                   const uint64_t bytes, const bool keep, std::string &err){
    zarr Z(path);
    const std::vector<uint64_t> zero{0, 0, 0};
    Z.set_chunkInfo(zero, sh);
    std::vector<GpuRegion> regions{{&Z, zero, sh, (void*)(uintptr_t)out}};
    GpuZarrScratch sc;
    sc.base = (void*)(uintptr_t)block;
    sc.bytes = bytes;
    sc.keep = keep;
    const uint8_t r = gpuReadZarr(regions, false, nullptr, 4, err, false, &sc);
    A->cuCtxSetCurrent(SX);
    return r;
}
uint8_t startWrite(const std::string &path, const char* cname, const std::vector<uint64_t> &sh, const CUdeviceptr data, const CUdeviceptr block,
                   const uint64_t bytes, std::string &err){
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, {128, 128, 128}, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, sh);
        GpuZarrScratch sc;
        sc.base = (void*)(uintptr_t)block;
        sc.bytes = bytes;
        sc.keep = false;
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, sh, sh, {1, sh[0], sh[0]*sh[1]}, 16, false, false, true, nullptr,
                                       block ? &sc : nullptr);
        err = Z.get_errString();
        A->cuCtxSetCurrent(SX);
        return r;
    }
    catch(const std::string &e){ err = e; A->cuCtxSetCurrent(SX); return 1; }
}
// The same with a scratch with keep false and no memory always passed (lent no room)
uint8_t startWriteK(const std::string &path, const char* cname, const std::vector<uint64_t> &sh, const CUdeviceptr data, std::string &err){
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, {128, 128, 128}, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, sh);
        GpuZarrScratch sc;
        sc.keep = false;
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, sh, sh, {1, sh[0], sh[0]*sh[1]}, 16, false, false, true, nullptr, &sc);
        err = Z.get_errString();
        A->cuCtxSetCurrent(SX);
        return r;
    }
    catch(const std::string &e){ err = e; A->cuCtxSetCurrent(SX); return 1; }
}
// X's states: its decompressor's or compressor's for codec k, and its slots set aside
int decState(const int k){ A->cuCtxSetCurrent(SX); return context(A, SX).nvDec[k].load(); }
int compState(const int k){ A->cuCtxSetCurrent(SX); return context(A, SX).nvComp[k].load(); }
std::string reason(){
    std::string v, w;
    gpuZarrNvcompVersion(v, w, false);
    return w;
}
bool holdsX(const CUdeviceptr out, const std::vector<uint16_t> &v, const int fill = -1){ return holds(SX, out, v, fill); }
// bytes of out (X's memory) set to 0xab
void clearX(const CUdeviceptr out, const uint64_t bytes){
    const CUstream st = copyStream(SX);
    ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
    ckd(A->cuMemsetD8Async(out, 0xab, bytes, st), "cuMemsetD8Async");
    ckd(A->cuStreamSynchronize(st), "cuStreamSynchronize");
}
// A read of [0, end) of the array at path into out (X's memory), no scratch
uint8_t readPart(const std::string &path, const std::vector<uint64_t> &end, const CUdeviceptr out, std::string &err){
    zarr Z(path);
    const std::vector<uint64_t> zero{0, 0, 0};
    Z.set_chunkInfo(zero, end);
    std::vector<GpuRegion> regions{{&Z, zero, end, (void*)(uintptr_t)out}};
    const uint8_t r = gpuReadZarr(regions, false, nullptr, 4, err);
    A->cuCtxSetCurrent(SX);
    return r;
}
// A zstd write of GPU data (sh, F order) to a new array at path of chunks ch, no scratch
uint8_t writeChunks(const std::string &path, const std::vector<uint64_t> &sh, const std::vector<uint64_t> &ch, const CUdeviceptr data,
                    std::string &err){
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, ch, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, sh);
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, sh, sh, {1, sh[0], sh[0]*sh[1]}, 16, false, false, true, nullptr);
        err = Z.get_errString();
        A->cuCtxSetCurrent(SX);
        return r;
    }
    catch(const std::string &e){ err = e; A->cuCtxSetCurrent(SX); return 1; }
}
bool haveNvcomp(){
    std::string v, w;
    return gpuZarrNvcompVersion(v, w, false);
}
// The filled device's free memory in 2 MiB blocks that an allocation gets, at most most bytes; what is over keep of it
// stays allocated, as part of the fill
uint64_t canHave(const uint64_t most, const uint64_t keep){
    const uint64_t b = (uint64_t)2 << 20;
    std::vector<CUdeviceptr> got;
    CUdeviceptr p = 0;
    while((got.size()+1)*b <= most && !A->cuMemAlloc(&p, b)) got.push_back(p);
    while(!got.empty() && got.size()*b > keep){ fillBlocks.push_back(got.back()); got.pop_back(); }
    for(const CUdeviceptr q : got) A->cuMemFree(q);
    return got.size()*b;
}
// After a fill to target: where limit or more is still counted free, the part that no allocation gets is measured and
// taken off (above). The free memory the library is told; limit or more when that cannot be had
uint64_t tellHad(const uint64_t target, const uint64_t limit){
    uint64_t f = freeNow();
    if(f < limit) return f;
    const uint64_t had = canHave(f, target);
    f = freeNow();
    if(f < limit || f <= had) return f;
    notHad = f-had;
    Api* w = const_cast<Api*>(A);
    realInfoF = w->cuMemGetInfo;
    w->cuMemGetInfo = &hadInfo;
    std::printf("note  the fill left %s counted free, of which %s can be allocated: the library is told those\n", std::to_string(f >> 20).c_str(),
                std::to_string(had >> 20).c_str());
    return freeNow();
}
// fillTo for a case that needs target bytes that can be allocated (all but 2 MiB of them) and less than limit counted free:
// where the driver keeps some of target back, filled again to that much more
uint64_t fillBelow(const uint64_t target, const uint64_t limit){
    uint64_t to = target;
    for(int n = 0; n < 5; n++){
        const uint64_t f = fillTo(to), had = canHave(std::min(f, target), target);
        if(had+((uint64_t)2 << 20) >= target) break;
        freeFill();
        to += target-had;
    }
    return tellHad(target, limit);
}
// The driver table's cuMemGetInfo, made to report 1 GiB more than is free (so that the library tries a start that fails)
CUresult (*realInfo)(size_t*, size_t*) = nullptr;
CUresult moreInfo(size_t* f, size_t* t){
    const CUresult r = realInfo(f, t);
    if(!r) *f += (size_t)1 << 30;
    return r;
}
void lieAboutFree(const bool on){
    Api* w = const_cast<Api*>(A);
    if(on){ realInfo = w->cuMemGetInfo; w->cuMemGetInfo = &moreInfo; }
    else if(realInfo) w->cuMemGetInfo = realInfo;
}
std::string mib(const uint64_t b){ return std::to_string(b >> 20)+" MiB"; }
// fillTo, and the free memory left made sure of: fillTo stops above target when the driver refuses it 64 KiB more, and
// what is then counted free may come only in pieces under 2 MiB (3 of 9 MiB on a TITAN V, up to 7 of 11 on an A100, the
// same at every fill of a process). So blocks of the sizes given are allocated before the fill and freed after it (they
// are part of target), then allocated together and freed again; when one is refused, or they leave less free than before,
// the fill is freed and made again, 5 times at most. why: "" or the reason it could not be done, the fill freed
uint64_t fillSure(const uint64_t target, const std::vector<uint64_t> &sizes, std::string &why){
    uint64_t f = 0, to = target;
    for(int n = 1; n <= 5; n++){
        std::vector<CUdeviceptr> got;
        uint64_t held = 0;
        for(const uint64_t b : sizes){
            CUdeviceptr p = 0;
            if(!A->cuMemAlloc(&p, b)){ got.push_back(p); held += b; }
        }
        fillTo(to-std::min(to, held));
        for(const CUdeviceptr p : got) A->cuMemFree(p);
        got.clear();
        f = freeNow();
        int e = 0;
        for(const uint64_t b : sizes){
            CUdeviceptr p = 0;
            e = (int)A->cuMemAlloc(&p, b);
            if(e) break;
            got.push_back(p);
        }
        for(const CUdeviceptr p : got) A->cuMemFree(p);
        const uint64_t after = freeNow();
        if(!e && after >= f){ why.clear(); return f; }
        // (where the driver keeps part of it back, that much more is left)
        uint64_t all = 0;
        for(const uint64_t b : sizes) all += b;
        const uint64_t had = canHave(all, all);
        why = "fill "+std::to_string(n)+" left "+mib(f)+" free by the driver's count, of which "+std::to_string(got.size())+" of "+
              std::to_string(sizes.size())+" blocks could be allocated (CUDA error "+std::to_string(e)+"), "+mib(after)+" free after them";
        std::printf("note  %s: filled again\n", why.c_str());
        freeFill();
        to += all-had;
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return f;
}
// The give-back words of case b for a part of nvCOMP (the sibling library cpp-tiff's, byte for byte), and whether err
// is the sized error with them
std::string giveWords(const std::string &kind){
    return "; nvCOMP's "+kind+" has not started on this GPU, and its start takes memory from the GPU itself: a caller whose allocator caches "
           "GPU memory gives that back to the device and calls once more (asked once for this GPU)";
}
bool asksBack(const std::string &err, const std::string &kind, const char* what = "read"){
    return err.rfind(std::string("GPU: Not enough GPU memory for this ")+what+" (", 0) == 0 && err.find(giveWords(kind)) != std::string::npos;
}
bool anyWords(const std::string &err){ return err.find("gives that back to the device and calls once more") != std::string::npos; }
bool shortNowX(){ A->cuCtxSetCurrent(SX); return nvShortNow(context(A, SX)); }
// A read of a whole array with a scratch of no block, keep and nothingCached as given (GpuZarrScratch's item 10); its
// needed and startShort in *needed, *cpu
uint8_t startReadNC(const std::string &path, const std::vector<uint64_t> &sh, const CUdeviceptr out, const bool keep, const bool nothing,
                    std::string &err, uint64_t* needed = nullptr, bool* cpu = nullptr){
    zarr Z(path);
    const std::vector<uint64_t> zero{0, 0, 0};
    Z.set_chunkInfo(zero, sh);
    std::vector<GpuRegion> regions{{&Z, zero, sh, (void*)(uintptr_t)out}};
    GpuZarrScratch sc;
    sc.keep = keep;
    sc.nothingCached = nothing;
    const uint8_t r = gpuReadZarr(regions, false, nullptr, 4, err, false, &sc);
    if(needed) *needed = sc.needed;
    if(cpu) *cpu = sc.startShort;
    A->cuCtxSetCurrent(SX);
    return r;
}
// A write (chunks 128^3) with a scratch of no block, keep false and nothingCached as given
uint8_t startWriteNC(const std::string &path, const char* cname, const std::vector<uint64_t> &sh, const CUdeviceptr data, const bool nothing,
                     std::string &err, uint64_t* needed = nullptr, bool* cpu = nullptr){
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, {128, 128, 128}, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, sh);
        GpuZarrScratch sc;
        sc.keep = false;
        sc.nothingCached = nothing;
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, sh, sh, {1, sh[0], sh[0]*sh[1]}, 16, false, false, true, nullptr, &sc);
        err = Z.get_errString();
        if(needed) *needed = sc.needed;
        if(cpu) *cpu = sc.startShort;
        A->cuCtxSetCurrent(SX);
        return r;
    }
    catch(const std::string &e){ err = e; A->cuCtxSetCurrent(SX); return 1; }
}
// The free memory for X2's reads of the array at path: its smallest part's buffers fit, nvCOMP's start beside them does
// not (the buffers and half the start). A probe with nothingCached (which leaves the asked-once state as it is) with
// about 40 MiB free gets the sized error "N MiB more needed (S MiB of it for nvCOMP's start ...": the level is N-S+S/2
// MiB (on a TITAN V the zstd read's smallest part needs about 140 MiB beside the start's 56); the fill freed after
std::string probeWhy;
uint64_t x2Level(const std::string &path, const std::vector<uint64_t> &sh, const CUdeviceptr out){
    const uint64_t mbB = (uint64_t)1 << 20;
    fillTo(40*mbB);
    std::string err;
    const uint8_t r = startReadNC(path, sh, out, false, true, err);
    freeFill();
    unsigned long long n = 0, x = 0;
    const size_t at = err.find(" MiB more needed (");
    if(r && at != std::string::npos){
        size_t b = at;
        while(b > 0 && std::isdigit((unsigned char)err[b-1])) b--;
        n = std::strtoull(err.c_str()+b, nullptr, 10);
        x = std::strtoull(err.c_str()+at+18, nullptr, 10);
    }
    probeWhy = r ? err.substr(0, 110) : std::string("the probe read worked");
    if(!n || !x || x > n) return 40*mbB;
    return (n-x+x/2)*mbB;
}
// The driver table's cuMemGetInfo counted (the library's free-memory queries, freeGpuMemory)
std::atomic<uint64_t> infoCalls{0};
CUresult (*realInfoC)(size_t*, size_t*) = nullptr;
CUresult countedInfo(size_t* f, size_t* t){ infoCalls++; return realInfoC(f, t); }
void countInfo(const bool on){
    Api* w = const_cast<Api*>(A);
    if(on){ realInfoC = w->cuMemGetInfo; w->cuMemGetInfo = &countedInfo; }
    else if(realInfoC) w->cuMemGetInfo = realInfoC;
}

// The driver table's launches, module loads and free-memory answers, hooked (K cases)
decltype(Api::cuLaunchKernel) realLaunch = nullptr;
decltype(Api::cuModuleLoadDataEx) realLoad = nullptr;
std::function<CUresult(CUfunction, void**)> onLaunch;     // (another answer than 0: given in the driver's place)
CUresult hookedLaunch(CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz, unsigned int sh,
                      CUstream s, void** args, void** extra){
    const CUresult r = onLaunch ? onLaunch(f, args) : 0;
    return r ? r : realLaunch(f, gx, gy, gz, bx, by, bz, sh, s, args, extra);
}
std::atomic<int> startLoads{0};
bool refuseFirstLoad = false;
CUresult hookedLoad(CUmodule* m, const void* ptx, unsigned int n, int* o, void** v){
    if(!std::strstr(static_cast<const char*>(ptx), "vprintf")) return realLoad(m, ptx, n, o, v);
    if(startLoads++ || !refuseFirstLoad) return realLoad(m, ptx, n, o, v);
    const size_t had = fillBlocks.size();
    fillTo((uint64_t)1 << 20);
    const CUresult r = realLoad(m, ptx, n, o, v);
    // (only what was filled here: the case's own fill stays)
    for(; fillBlocks.size() > had; fillBlocks.pop_back()) A->cuMemFree(fillBlocks.back());
    return r;
}
CUresult slowInfo(size_t* f, size_t* t){
    const CUresult r = realInfoC(f, t);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    return r;
}
void hookLaunch(const std::function<CUresult(CUfunction, void**)> &f){
    Api* w = const_cast<Api*>(A);
    if(!realLaunch) realLaunch = w->cuLaunchKernel;
    onLaunch = f;
    w->cuLaunchKernel = f ? &hookedLaunch : realLaunch;
}
// Whether reads short of GPU memory may go on without it, decompressed on the CPU (CPPZARR_GPU_LIMIT=0: they fail, as before that way was there)
bool limitOn(){
    const char* e = std::getenv("CPPZARR_GPU_LIMIT");
    return !e || !*e || std::atoi(e);
}
// Where the parts of a read are placed from, told by the driver at each launch of the kernels that do it: a buffer in GPU memory, or pinned host
// memory, which only a read (or the rest of one) decompressed on the CPU for want of GPU memory places from
struct Places {
    int gpu = 0, host = 0;
    bool back = false;   // (a part from GPU memory after one from the host's)
    void see(const Ctx &cx, const CUfunction g, void** args){
        if(g != cx.scatter32 && g != cx.scatter64) return;
        unsigned type = 0;
        ckd(A->cuPointerGetAttribute(&type, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, *static_cast<const CUdeviceptr*>(args[12])), "cuPointerGetAttribute");
        if(type == 1 /* CU_MEMORYTYPE_HOST */) host++;
        else{ back = back || host; gpu++; }
    }
    bool cpuOnly() const { return host > 0 && !gpu; }
    std::string text() const { return std::to_string(gpu)+" launches from GPU memory, "+std::to_string(host)+" from the host's"; }
};
// f on a thread of its own, limit seconds to return: false (the thread left behind) if it did not
bool backWithin(const double limit, const std::function<void()> &f, double &secs){
    auto done = std::make_shared<std::atomic<bool>>(false);
    const auto t0 = std::chrono::steady_clock::now();
    std::thread t([f, done](){ f(); *done = true; });
    while(!*done && since(t0) < limit) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    secs = since(t0);
    if(*done) t.join();
    else t.detach();
    return *done;
}

int startCase(const std::string &name, const bool strict, const std::string &dir){
    if(strict) setenv("CPPZARR_GPU_STRICT", "1", 1);
    else unsetenv("CPPZARR_GPU_STRICT");
    unsetenv("CPPZARR_GPU_TIMEOUT");
    const std::string tag = name+(strict ? " strict" : "")+(limitOn() ? "" : " (limit off)");
    // (run alone, a case writes the arrays itself)
    if(!fs::exists(startPath(dir, "none")+"/.zarray") && !makeStartArrays(dir)){ std::printf("FAIL  %s: the arrays could not be written\n", tag.c_str()); return 1; }
    CUdevice dev = 0;
    ckd(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ckd(A->cuDevicePrimaryCtxRetain(&P, dev), "cuDevicePrimaryCtxRetain");
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
    if(!create){ std::printf("FAIL  %s: no cuCtxCreate_v2\n", tag.c_str()); return 1; }
    // (K8 in the primary context: with eager loading nvCOMP's first use in another context loads its kernels in the primary
    // one too, which the reserve does not cover)
    if(name == "K8"){
        SX = P;
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
    }
    else ckd(create(&SX, 0, dev), "cuCtxCreate");
    int sms = 1;
    A->cuDeviceGetAttribute(&sms, 16, dev);
    const uint64_t mbB = (uint64_t)1 << 20, needZ = 16*mbB+(mbB/2)*(uint64_t)sms, need16 = 16*mbB;
    const std::vector<uint16_t> vBig = valuesOf(sBig), vSmall = valuesOf(sSmall), vNone = valuesOf(sNone);
    const uint64_t bBig = vBig.size()*2, bSmall = vSmall.size()*2, bNone = vNone.size()*2;
    // (made before the fill: the outputs, the data of writes and the lent block)
    CUdeviceptr out = 0, outS = 0, outN = 0, src = 0, block = 0;
    const uint64_t blockBytes = (uint64_t)1536 << 20;
    ckd(A->cuMemAlloc(&out, bBig), "cuMemAlloc");
    ckd(A->cuMemAlloc(&outS, bSmall), "cuMemAlloc");
    ckd(A->cuMemAlloc(&outN, bNone), "cuMemAlloc");
    ckd(A->cuMemAlloc(&src, bBig), "cuMemAlloc");
    ckd(A->cuMemAlloc(&block, blockBytes), "cuMemAlloc");
    toDevice(SX, src, vBig.data(), bBig);
    {
        const std::vector<uint8_t> ab(bBig, 0xab);
        toDevice(SX, out, ab.data(), bBig);
    }
    ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
    std::string err;
    uint8_t r = 0;
    const std::string strictWords = "CPPZARR_GPU_STRICT is set", shortWords = "too short for nvCOMP's start";
    auto again = [&](const std::string &path, const std::vector<uint64_t> &sh, const CUdeviceptr o, const CUdeviceptr b){
        freeFill();
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        return startRead(path, sh, o, b, b ? blockBytes : 0, err);
    };
    if(name == "N1" || name == "N1small"){
        const bool small = name == "N1small";
        const std::string path = startPath(dir, small ? "small" : "zstd");
        const std::vector<uint64_t> &sh = small ? sSmall : sBig;
        const std::vector<uint16_t> &v = small ? vSmall : vBig;
        const CUdeviceptr o = small ? outS : out, b = small ? 0 : block;
        const uint64_t f = fillTo(needZ/2);
        if(b){
            // (case b: lent a block, the first call is asked to give its caller's cache back)
            r = startRead(path, sh, o, b, blockBytes, err);
            check(r && asksBack(err, "zstd decompressor") && holdsX(o, v, 0xab) && decState(Zstd) == NvNotUsed,
                  tag+": the first zstd read lent a block with "+mib(f)+" free gets the give-back words, out untouched: "+err.substr(0, 100)+
                  " ..."+err.substr(err.size() > 90 ? err.size()-90 : 0));
        }
        r = startRead(path, sh, o, b, b ? blockBytes : 0, err);
        if(!strict){
            const bool ok = !r && holdsX(o, v) && decState(Zstd) == NvNotUsed && reason().find(shortWords) != std::string::npos;
            check(ok, tag+": the first zstd read with "+mib(f)+" free (need "+mib(needZ)+") is right, decoded on the host, the decompressor not "
                  "started, the reason: "+(r ? err.substr(0, 120) : reason().substr(0, 120)));
        }
        else{
            const bool ok = r && err.find(strictWords) != std::string::npos && err.find(shortWords) != std::string::npos &&
                            (small || holdsX(o, v, 0xab)) && context(A, SX).lostCount.load() == 0;
            check(ok, tag+": the first zstd read with "+mib(f)+" free fails with the strict text, out untouched: "+err.substr(0, 160));
        }
        if(b){
            // (a third call: no words, the case's route again; err cleared: a call that works leaves it as it was)
            err.clear();
            r = startRead(path, sh, o, b, blockBytes, err);
            check(!anyWords(err) && (strict ? r && err.find(strictWords) != std::string::npos : !r && holdsX(o, v)),
                  tag+": a third call gets no words: "+(r ? err.substr(0, 120) : std::string("right, on the host")));
        }
        r = again(path, sh, o, b);
        check(!r && holdsX(o, v) && decState(Zstd) == NvStarted, tag+": the fill freed, 1.1 s later: right, decoded by nvCOMP"+
              (r ? ": "+err.substr(0, 120) : std::string()));
    }
    else if(name == "N2"){
        // (the slots keep an uncompressed read's buffers, nvCOMP not used; then the small zstd array, whose one part needs
        // a few MiB of buffers: what the slots kept holds the start and those. With the 32 MiB array a part of one 128^3
        // chunk needs about 130 MiB of buffers on an A100, nvCOMP's work memory most of it, and the read then decodes on
        // the host as it should, buffers and start not fitting together)
        r = startRead(startPath(dir, "none"), sNone, outN, 0, 0, err);
        const bool first = !r && holdsX(outN, vNone);
        const uint64_t kept = slotBytes(context(A, SX));
        const uint64_t f = fillTo(needZ/2);
        r = startRead(startPath(dir, "small"), sSmall, outS, 0, 0, err);
        check(first && kept > needZ && !r && holdsX(outS, vSmall) && decState(Zstd) == NvStarted,
              tag+": with "+mib(f)+" free and the slots keeping "+mib(kept)+", the first zstd read frees them for the start and is nvCOMP's"+
              (r ? ": "+err.substr(0, 120) : std::string()));
        freeFill();
    }
    else if(name == "N3"){
        const struct { const char* kind; int codec; } ks[] = {{"lz4", LZ4}, {"zlib", Deflate}, {"gzip", Gzip}};
        for(const auto &k : ks){
            const uint64_t f = fillBelow(6*mbB, need16);
            r = startRead(startPath(dir, k.kind), sBig, out, block, blockBytes, err);
            check(r && asksBack(err, nvPartName(k.codec, true)) && decState(k.codec) == NvNotUsed,
                  tag+": the first "+k.kind+" read lent a block gets the give-back words: ..."+err.substr(err.size() > 160 ? err.size()-160 : 0));
            r = startRead(startPath(dir, k.kind), sBig, out, block, blockBytes, err);
            // (gzip's chunks can also be zlib streams: the gzip codec's are gzip streams here)
            if(!strict) check(!r && holdsX(out, vBig) && decState(k.codec) == NvNotUsed && reason().find(shortWords) != std::string::npos,
                              tag+": the first "+k.kind+" read with "+freeSaid(f)+" is right, decoded on the host"+(r ? ": "+err.substr(0, 120) : std::string()));
            else check(r && err.find(strictWords) != std::string::npos && err.find(shortWords) != std::string::npos,
                       tag+": the first "+k.kind+" read with "+freeSaid(f)+" fails with the strict text: "+err.substr(0, 120));
            r = again(startPath(dir, k.kind), sBig, out, block);
            check(!r && holdsX(out, vBig) && decState(k.codec) == NvStarted, tag+": "+k.kind+", the fill freed: right, decoded by nvCOMP"+
                  (r ? ": "+err.substr(0, 120) : std::string()));
        }
    }
    else if(name == "N4"){
        const struct { const char* cname; int codec; } ks[] = {{"zstd", Zstd}, {"lz4", LZ4}};
        for(const auto &k : ks){
            const std::string wp = dir+"/st_w_"+k.cname+(strict ? "_s" : "")+".zarr";
            const uint64_t f = fillBelow(6*mbB, need16);
            r = startWrite(wp, k.cname, sBig, src, block, blockBytes, err);
            check(r && asksBack(err, nvPartName(k.codec, false), "write") && compState(k.codec) == NvNotUsed,
                  tag+": the first "+k.cname+" write lent a block gets the give-back words: ..."+err.substr(err.size() > 160 ? err.size()-160 : 0));
            r = startWrite(wp, k.cname, sBig, src, block, blockBytes, err);
            if(!strict) check(!r && cpuReadsAs(wp, sBig, vBig) && compState(k.codec) == NvNotUsed && reason().find(shortWords) != std::string::npos,
                              tag+": the first "+k.cname+" write with "+freeSaid(f)+" is written through host memory, right"+(r ? ": "+err.substr(0, 120) : std::string()));
            else check(r && err.find(strictWords) != std::string::npos && err.find("would be compressed on the CPU") != std::string::npos,
                       tag+": the first "+k.cname+" write with "+freeSaid(f)+" fails with the strict text: "+err.substr(0, 120));
            freeFill();
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            r = startWrite(wp, k.cname, sBig, src, block, blockBytes, err);
            check(!r && cpuReadsAs(wp, sBig, vBig) && compState(k.codec) == NvStarted, tag+": "+k.cname+", the fill freed: compressed by nvCOMP, right"+
                  (r ? ": "+err.substr(0, 120) : std::string()));
            std::error_code ec;
            fs::remove_all(wp, ec);
        }
    }
    else if(name == "N5"){
        noStartModule(context(A, SX));
        const uint64_t f = fillTo(needZ/2);
        lieAboutFree(true);
        r = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
        freeFill();
        lieAboutFree(false);
        if(!strict) check(!r && holdsX(out, vBig) && decState(Zstd) == NvCannotStart && reason().find("its zstd decompressor could not start on this GPU") != std::string::npos,
                          tag+": a start with "+mib(f)+" free, the free memory misreported, fails and is kept, and the read is right, decoded on the host"+
                          (r ? ": "+err.substr(0, 150) : ": "+reason().substr(0, 100)));
        else check(r && err.find("nvCOMP's zstd decompressor could not start on this GPU (status 1000 at its first use there") != std::string::npos &&
                   decState(Zstd) == NvCannotStart, tag+": a start with "+mib(f)+" free, the free memory misreported, fails and is kept, the read with its error: "+
                   err.substr(0, 150));
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        r = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
        if(!strict) check(!r && holdsX(out, vBig) && reason().find("could not start on this GPU") != std::string::npos,
                          tag+": the next read is right, decoded on the host"+(r ? ": "+err.substr(0, 120) : ": "+reason().substr(0, 100)));
        else check(r && err.find(strictWords) != std::string::npos && err.find("its zstd decompressor could not start on this GPU") != std::string::npos,
                   tag+": the next read fails with the strict text: "+err.substr(0, 160));
        // (the primary context's reads are nvCOMP's)
        CUdeviceptr po = 0;
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        ckd(A->cuMemAlloc(&po, bBig), "cuMemAlloc");
        std::string e2;
        const uint8_t r2 = startRead(startPath(dir, "zstd"), sBig, po, 0, 0, e2);
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        const int pst = context(A, P).nvDec[Zstd].load();
        check(!r2 && holds(P, po, vBig) && pst == NvStarted, tag+": a read in the primary context is right and nvCOMP's"+(r2 ? ": "+e2.substr(0, 120) : std::string()));
    }
    else if(name == "N6"){
        r = startRead(startPath(dir, "lz4"), sBig, out, block, blockBytes, err);
        const bool lz4First = !r && holdsX(out, vBig) && decState(LZ4) == NvStarted;
        noStartModule(context(A, SX));
        const uint64_t f = fillTo(needZ/2);
        lieAboutFree(true);
        std::string we;
        clearX(out, bBig);
        const uint8_t w = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, we);
        freeFill();
        lieAboutFree(false);
        // (not strict: that read is right, on the host)
        const bool compFailed = (strict ? w && we.find("zstd decompressor could not start on this GPU") != std::string::npos : !w && holdsX(out, vBig)) &&
                                decState(Zstd) == NvCannotStart;
        r = startRead(startPath(dir, "lz4"), sBig, out, block, blockBytes, err);
        const bool lz4Again = !r && holdsX(out, vBig);
        const std::string e1 = err;
        r = startRead(startPath(dir, "zlib"), sBig, out, block, blockBytes, err);
        const bool zlibFirst = !r && holdsX(out, vBig) && decState(Deflate) == NvStarted;
        check(lz4First && compFailed, tag+": an lz4 read, then a zstd decompressor start with "+mib(f)+" free that fails"+
              (strict ? "" : ", its read right on the host")+": "+we.substr(0, 120));
        check(lz4Again && zlibFirst, tag+": then the lz4 read again and a first zlib read are right and nvCOMP's"+
              (lz4Again ? std::string() : ": "+e1.substr(0, 120))+(zlibFirst ? std::string() : ": "+err.substr(0, 120)));
    }
    else if(name == "K1"){
        const CUfunction resolve = context(A, SX).resolve;
        bool filled = false;
        uint64_t f = 0;
        hookLaunch([&](CUfunction g, void** args){
            if(g == resolve && !filled && *static_cast<uint64_t*>(args[6])){ filled = true; f = fillTo(mbB); }
            return (CUresult)0;
        });
        fillTo(512*mbB);
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        hookLaunch(nullptr);
        const int st = decState(Zstd);
        const bool right = !r && holdsX(out, vBig);
        freeFill();
        check(filled && right && st == NvStarted, tag+": a first zstd read, all but "+mib(f)+" taken by other code as its resolve kernel is launched, is "
              "right and nvCOMP's (state "+std::to_string(st)+")"+(filled ? "" : " (THE HOOK DID NOT RUN)")+(r ? ": "+err.substr(0, 200) : right ? "" : ": WRONG"));
    }
    else if(name == "K12"){
        Api* w = const_cast<Api*>(A);
        realLoad = w->cuModuleLoadDataEx;
        Ctx &cx = context(A, SX);
        w->cuModuleLoadDataEx = &hookedLoad;
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        w->cuModuleLoadDataEx = realLoad;
        const bool right = !r && holdsX(out, vBig);
        check(right && decState(Zstd) == NvStarted && !startLoads.load() && cx.startMod == StartModNotYet, tag+": the whole device free: the first read is "
              "right and nvCOMP's (state "+std::to_string(decState(Zstd))+"), "+std::to_string(startLoads.load())+" loads of the library's module"+
              (r ? ": "+err.substr(0, 200) : right ? "" : ": WRONG"));
    }
    else if(name == "K2"){
        Api* w = const_cast<Api*>(A);
        realLoad = w->cuModuleLoadDataEx;
        context(A, SX);
        refuseFirstLoad = true;
        fillTo(512*mbB);
        w->cuModuleLoadDataEx = &hookedLoad;
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        w->cuModuleLoadDataEx = realLoad;
        const bool right = !r && holdsX(out, vBig);
        freeFill();
        check(right && decState(Zstd) == NvStarted && startLoads.load() == 2, tag+": the module's load before the start refused once: the read is right and "
              "nvCOMP's (state "+std::to_string(decState(Zstd))+"), "+std::to_string(startLoads.load())+" loads"+(r ? ": "+err.substr(0, 200) : right ? "" : ": WRONG"));
    }
    else if(name == "K3" || name == "K3w"){
        const bool write = name == "K3w";
        const std::string wp = dir+"/st_K3w.zarr";
        auto call = [&](){ return write ? startWrite(wp, "lz4", sBig, src, 0, 0, err) : startRead(startPath(dir, "lz4"), sBig, out, 0, 0, err); };
        r = call();
        if(write && !r) r = startRead(wp, sBig, out, 0, 0, err);
        bool warm = !r && holdsX(out, vBig) && decState(LZ4) == NvStarted;
        // (the write's own buffers there again, as they were at the loss)
        if(write) warm = warm && !call();
        clearX(out, bBig);
        // (a module whose kernel calls vprintf enlarges the kernels' memory, as nvCOMP's zstd start does)
        static const char* bigPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);\n"
            ".global .align 1 .b8 cz_test_format[4] = {37, 100, 10, 0};\n"
            ".visible .entry cz_test_print(){\n .reg .b64 %a, %b;\n mov.u64 %a, cz_test_format;\n cvta.global.u64 %b, %a;\n"
            " { .param .b64 p0; st.param.b64 [p0+0], %b; .param .b64 p1; st.param.b64 [p1+0], 0; .param .b32 r0;\n"
            "   call.uni (r0), vprintf, (p0, p1); }\n ret;\n}\n";
        const uint64_t f1 = fillTo(4*mbB);
        CUmodule mod = nullptr;
        const CUresult lr = A->cuModuleLoadDataEx(&mod, bigPtx, 0, nullptr, nullptr);
        const uint64_t given = freeNow(), f2 = fillTo(4*mbB);
        err.clear();
        r = call();
        const uint64_t kept = slotBytes(context(A, SX));
        const bool untouched = r && holdsX(out, vBig, 0xab);
        check(warm && lr == 2 && given > f1+mbB*(uint64_t)sms && r && err.rfind(std::string("GPU: Not enough GPU memory for this ")+(write ? "write" : "read")+" (", 0) == 0 &&
              err.find(" free, for the GPU kernels' own memory)") != std::string::npos && untouched && !kept && !mayRun(err),
              tag+": the kernels' memory lost ("+mib(f1)+" free, "+mib(given)+" after the refused load, "+mib(f2)+" once taken): a warm lz4 "+(write ? "write" : "read")+" gets the sized "
              "error, out "+(untouched ? "untouched" : "TOUCHED")+", its slots hold "+mib(kept)+": "+err.substr(0, 200));
        freeFill();
        r = call();
        if(write && !r) r = startRead(wp, sBig, out, 0, 0, err);
        check(!r && holdsX(out, vBig), tag+": the room given back: right"+(r ? ": "+err.substr(0, 200) : std::string()));
    }
    else if(name == "K4"){
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        const bool warm = !r && holdsX(out, vBig);
        Ctx &cx = context(A, SX);
        for(const bool always : {false, true}){
            clearX(out, bBig);
            int refused = 0;
            hookLaunch([&](CUfunction g, void**){
                if((g != cx.scatter32 && g != cx.scatter64) || (refused && !always)) return (CUresult)0;
                refused++;
                return (CUresult)2;
            });
            err.clear();
            r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
            hookLaunch(nullptr);
            const uint64_t kept = slotBytes(context(A, SX));
            if(!always) check(warm && !r && refused == 1 && holdsX(out, vBig), tag+": the scatter kernel's launch out of memory once: right"+
                              (r ? ": "+err.substr(0, 200) : std::string()));
            else check(r && refused == 2 && err.rfind("GPU: Not enough GPU memory for this read (", 0) == 0 && err.find("for the GPU kernels' own memory") != std::string::npos &&
                       !kept && !mayRun(err) && context(A, SX).lostCount.load() == 0, tag+": always ("+std::to_string(refused)+" launches): the sized error, the slots hold "+
                       mib(kept)+": "+err.substr(0, 200));
        }
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        check(!r && holdsX(out, vBig), tag+": then right again"+(r ? ": "+err.substr(0, 200) : std::string()));
    }
    else if(name == "K5" || name == "K9"){
        const bool fits = name == "K5";
        const int n = 8;
        // (a read whose buffers fit the 40 MiB alone, but not those of all 8. Measured: with the library before the growth
        // lock 64^3 never failed, 96^3 each time, 128^3 and 160^3 one time in three; 192^3 does not fit with the start)
        const uint64_t edge = fits ? 96 : 192;
        const std::vector<uint64_t> sh{edge, edge, edge}, zero{0, 0, 0};
        std::vector<uint16_t> v = valuesOf(sh);
        const uint64_t bytes = v.size()*2;
        const std::string p5 = dir+"/st_"+name+".zarr";
        std::error_code ec5;
        fs::remove_all(p5, ec5);
        zarr Z5(p5, {32, 32, 32}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Z5.write_zarray();
        Z5.set_chunkInfo(zero, sh);
        if(parallelWriteZarr(Z5, v.data(), zero, sh, sh, 16, false, false, false)){ check(false, tag+": the array could not be written"); return 1; }
        std::vector<CUdeviceptr> o(n, 0);
        for(CUdeviceptr &p : o) ckd(A->cuMemAlloc(&p, bytes), "cuMemAlloc");
        for(const CUdeviceptr p : o) clearX(p, bytes);
        const uint64_t f = fillTo(needZ+40*mbB);
        Api* w = const_cast<Api*>(A);
        realInfoC = w->cuMemGetInfo;
        w->cuMemGetInfo = &slowInfo;
        std::vector<uint8_t> rr(n, 1);
        std::vector<std::string> ee(n);
        std::atomic<int> ready{0};
        std::vector<std::thread> ts;
        for(int i = 0; i < n; i++) ts.emplace_back([&, i](){
            ready++;
            while(ready.load() < n) std::this_thread::yield();
            rr[i] = startRead(p5, sh, o[i], 0, 0, ee[i]);
        });
        for(auto &t : ts) t.join();
        w->cuMemGetInfo = realInfoC;
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        const int st = decState(Zstd);
        freeFill();
        int failed = 0, wrong = 0;
        std::string first;
        for(int i = 0; i < n; i++){
            if(rr[i]){ if(!failed++) first = ee[i].substr(0, 200); }
            else if(!holdsX(o[i], v)) wrong++;
        }
        fs::remove_all(p5, ec5);
        check(!failed && !wrong && (!fits || st == NvStarted), tag+": 8 threads' first zstd reads with "+mib(f)+" free, the free-memory answers held 50 ms: "+std::to_string(failed)+
              " failed, "+std::to_string(wrong)+" wrong, the decompressor's state "+std::to_string(st)+(failed ? ": "+first : std::string()));
    }
    else if(name == "K6"){
        Ctx &cx = context(A, SX);
        setenv("CPPZARR_GPU_TIMEOUT", "1", 1);
        growLock(cx).lock();
        double s1 = 0, s2 = 0;
        const bool back = backWithin(20, [&](){ r = startRead(startPath(dir, "small"), sSmall, outS, 0, 0, err); }, s1);
        if(!back){
            check(false, tag+": the lock held by another: a first zstd read is not back within 20 s");
            std::fflush(stdout);
            _exit(1);
        }
        const bool busyWords = (r ? err : reason()).find("another GPU call's first use of nvCOMP on this GPU was still under way after ") != std::string::npos;
        check((strict ? r && err.find(strictWords) != std::string::npos : !r && holdsX(outS, vSmall)) && busyWords && s1 < 4 && decState(Zstd) == NvNotUsed && !shortNowX(),
              tag+": the lock held by another: a first zstd read is back in "+secs(s1)+(strict ? " with the strict text" : ", right, on the host")+", the decompressor "
              "not marked: "+(r ? err.substr(0, 260) : reason().substr(0, 160)));
        // (more bytes than the slots hold: a read that grows, with nothing of nvCOMP to start)
        const bool back2 = backWithin(20, [&](){ r = startRead(startPath(dir, "none"), sNone, outN, 0, 0, err); }, s2);
        check(back2 && !r && holdsX(outN, vNone) && s2 < 4, tag+": a read that only grows is right in "+secs(s2)+(back2 && r ? ": "+err.substr(0, 160) : std::string()));
        if(!back2){ std::fflush(stdout); _exit(1); }
        growLock(cx).unlock();
        unsetenv("CPPZARR_GPU_TIMEOUT");
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        check(!r && holdsX(out, vBig) && decState(Zstd) == NvStarted, tag+": the lock let go: right, nvCOMP's"+(r ? ": "+err.substr(0, 160) : std::string()));
    }
    else if(name == "K8"){
        // (the context's own setup, its slots' streams and buffers made first: a small uncompressed read)
        r = readPart(startPath(dir, "none"), {128, 128, 128}, outN, err);
        const bool first = !r;
        auto lent = [&](){
            uint8_t q = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
            // (short of its start, a call lent a block is asked for its caller's cache first)
            if(q && anyWords(err)){ err.clear(); q = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err); }
            return q;
        };
        uint64_t f = fillTo(needZ+mbB);
        r = lent();
        const int st = decState(Zstd);
        const bool host = !r && holdsX(out, vBig) && reason().find(shortWords) != std::string::npos;
        check(first && st == NvNotUsed && (strict ? r && err.find(strictWords) != std::string::npos && err.find(shortWords) != std::string::npos : host),
              tag+": eager module loading, "+mib(f)+" free: a first zstd read "+(strict ? "fails with the strict text" : "is right, on the host")+", the decompressor "
              "not marked (state "+std::to_string(st)+")"+(r ? ": "+err.substr(0, 200) : std::string()));
        freeFill();
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        clearX(out, bBig);
        f = fillTo(needZ+34*mbB);
        r = lent();
        check(!r && holdsX(out, vBig) && decState(Zstd) == NvStarted, tag+": with "+mib(f)+" free: right, nvCOMP's"+(r ? ": "+err.substr(0, 200) : std::string()));
        freeFill();
    }
    else if(name == "K10" || name == "K11"){
        const char* const cname = name == "K10" ? "lz4" : "zstd";
        const char* const other = name == "K10" ? "zstd" : "lz4";
        const int codec = name == "K10" ? LZ4 : Zstd;
        const std::vector<uint64_t> sh{128, 128, 128};
        const std::vector<uint16_t> want(vBig.begin(), vBig.begin()+128*128*128);
        const std::string wo = dir+"/st_k_o.zarr", wp = dir+"/st_k_p.zarr";
        for(const bool write : {true, false}){
            // (the slots' buffers there, of a larger write and read with the other codec. Before zstd's write, whose one
            // chunk takes 287 MiB of buffers on a TITAN V and 650 on an A100, a write of the 512^3 array: the 256^3 one
            // keeps 177, and the call would rightly fail for want of its buffers)
            const bool wide = write && codec == Zstd;
            const bool warm = (!wide || (!startRead(startPath(dir, "none"), sNone, outN, 0, 0, err) && !startWrite(wo, other, sNone, outN, 0, 0, err))) &&
                              !startWrite(wo, other, sBig, src, 0, 0, err) && !startRead(wo, sBig, out, 0, 0, err);
            auto call = [&](){
                if(write) return startWrite(wp, cname, sh, src, 0, 0, err);
                return startRead(wp, sh, out, 0, 0, err);
            };
            auto right = [&](){ return write ? cpuReadsAs(wp, sh, want) : holdsX(out, want); };
            auto state = [&](){ return write ? compState(codec) : decState(codec); };
            const std::vector<uint16_t> none(want.size(), 0);
            if(!write) toDevice(SX, out, none.data(), none.size()*2);
            const uint64_t kept = slotBytes(context(A, SX));
            // (a real driver still counts some, 1.6 MiB on a TITAN V, that no allocation gets: not told, so that the library
            // hears 0)
            const uint64_t counted = fillTo(0), f = tellHad(0, 1);
            r = call();
            const int st = state();
            // (the call lets the slots' buffers go for the start: nvCOMP then has its room, or the CPU does the work)
            const bool first = r ? strict && err.find(strictWords) != std::string::npos : right();
            const std::string what = std::string("a first ")+cname+(write ? " write" : " read");
            check(warm && first && st != NvCannotStart, tag+": "+what+" with all the free memory taken ("+std::to_string(f)+" bytes free told, "+std::to_string(counted)+" counted by the driver; the slots keep "+mib(kept)+") "+
                  (r ? "fails" : "is right")+", nvCOMP's part not marked as one that cannot start (state "+std::to_string(st)+")"+
                  (warm ? "" : " (NOT WARM)")+(r ? ": "+err.substr(0, 200) : first ? "" : ": WRONG"));
            freeFill();
            std::this_thread::sleep_for(std::chrono::milliseconds(1100));
            if(!write) toDevice(SX, out, none.data(), none.size()*2);
            r = call();
            const bool again = !r && right();
            check(again && state() == NvStarted, tag+": "+what+", the fill freed: "+(again ? "right" : "NOT right")+", nvCOMP's (state "+
                  std::to_string(state())+")"+(r ? ": "+err.substr(0, 200) : std::string()));
        }
        std::error_code ec;
        fs::remove_all(wo, ec);
        fs::remove_all(wp, ec);
    }
    else if(name == "N1b"){
        const uint64_t f = fillTo(needZ/2);
        r = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
        A->cuCtxSetCurrent(SX);
        const int lost = context(A, SX).lostCount.load();
        check(r && asksBack(err, "zstd decompressor") && holdsX(out, vBig, 0xab) && lost == 0 && decState(Zstd) == NvNotUsed && !shortNowX(),
              tag+": a first zstd read lent a block with "+mib(f)+" free (need "+mib(needZ)+"): the sized error and the words, out untouched, "
              "nothing set aside, not started, no short second: "+err.substr(0, 110)+" ..."+err.substr(err.size() > 60 ? err.size()-60 : 0));
        freeFill();
        r = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
        check(!r && holdsX(out, vBig) && decState(Zstd) == NvStarted, tag+": the fill freed, the call made again: right, decoded by nvCOMP"+
              (r ? ": "+err.substr(0, 120) : std::string()));
    }
    else if(name == "N1k"){
        const uint64_t f = fillTo(needZ/2);
        r = startReadK(startPath(dir, "small"), sSmall, outS, 0, 0, true, err);
        check(r && asksBack(err, "zstd decompressor") && decState(Zstd) == NvNotUsed,
              tag+": a first zstd read with keep true and no block, "+mib(f)+" free: the words: ..."+err.substr(err.size() > 120 ? err.size()-120 : 0));
        r = startReadK(startPath(dir, "small"), sSmall, outS, 0, 0, true, err);
        if(!strict) check(!r && holdsX(outS, vSmall) && decState(Zstd) == NvNotUsed && reason().find(shortWords) != std::string::npos,
                          tag+": the call again: right, decoded on the host"+(r ? ": "+err.substr(0, 120) : std::string()));
        else check(r && err.find(strictWords) != std::string::npos && !anyWords(err), tag+": the call again: the strict text: "+err.substr(0, 120));
        freeFill();
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        r = startReadK(startPath(dir, "small"), sSmall, outS, 0, 0, true, err);
        check(!r && holdsX(outS, vSmall) && decState(Zstd) == NvStarted, tag+": the fill freed, 1.1 s later: right, decoded by nvCOMP"+
              (r ? ": "+err.substr(0, 120) : std::string()));
    }
    else if(name == "N1w"){
        const uint64_t f = fillTo(needZ/2);
        r = startRead(startPath(dir, "small"), sSmall, outS, 0, 0, err);
        const bool first = strict ? r && err.find(strictWords) != std::string::npos : !r && holdsX(outS, vSmall);
        const bool second = shortNowX();
        r = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
        check(first && second && r && asksBack(err, "zstd decompressor"), tag+": a read with no scratch with "+mib(f)+" free goes to the host and "
              "starts the short second ("+std::to_string(first)+std::to_string(second)+"); a read lent a block within it gets the words: ..."+
              err.substr(err.size() > 120 ? err.size()-120 : 0));
        freeFill();
    }
    else if(name == "N1x"){
        // (the kernel in P, and a read there that times out: its slot set aside)
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry cz_test_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        CUstream hog = nullptr;
        ckd(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ckd(A->cuModuleGetFunction(&spin, mod, "cz_test_spin"), "cuModuleGetFunction");
        ckd(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
        CUdeviceptr outP = 0;
        ckd(A->cuMemAlloc(&outP, bBig), "cuMemAlloc");
        std::string e0;
        if(startRead(startPath(dir, "zstd"), sBig, outP, 0, 0, e0)){ check(false, tag+": P's first read failed: "+e0.substr(0, 120)); return 1; }
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        {
            unsigned long long ns = 8000000000ull;
            void* args[] = {&ns};
            ckd(A->cuLaunchKernel(spin, 2*(unsigned)sms, 1, 1, 1024, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel (hog)");
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
        setenv("CPPZARR_GPU_TIMEOUT", "1", 1);
        r = startRead(startPath(dir, "zstd"), sBig, outP, 0, 0, e0);
        unsetenv("CPPZARR_GPU_TIMEOUT");
        const bool aside = r && e0.find("its work may still write into out") != std::string::npos;
        const uint64_t f = fillTo(needZ/2);
        r = startRead(startPath(dir, "zstd"), sBig, out, block, blockBytes, err);
        const bool hostNow = strict ? r && err.find(strictWords) != std::string::npos : !r && holdsX(out, vBig) && decState(Zstd) == NvNotUsed;
        check(aside && !anyWords(err) && hostNow, tag+": beside P's set-aside work ("+std::to_string(aside)+"), a first zstd read in X lent a block with "+
              mib(f)+" free gets no words and goes to the host at once"+(r ? ": "+err.substr(0, 120) : std::string()));
        freeFill();
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        ckd(A->cuStreamSynchronize(hog), "cuStreamSynchronize (hog)");
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        const uint64_t f2 = fillBelow(6*mbB, need16);
        r = startRead(startPath(dir, "lz4"), sBig, out, block, blockBytes, err);
        check(r && asksBack(err, "lz4 decompressor"), tag+": once that work has ended, a first lz4 read in X lent a block with "+freeSaid(f2)+" gets "
              "the words: ..."+err.substr(err.size() > 120 ? err.size()-120 : 0));
        freeFill();
    }
    else if(name == "M1"){
        markCannotTell(A, context(A, SX));
        const std::string wp = dir+"/st_m1"+(strict ? "_s" : "")+".zarr";
        std::vector<uint64_t> fr, fw, sr, sw;
        bool rightR = true, rightW = true;
        std::string firstErr;
        for(int i = 0; i < 8; i++){
            r = startReadK(startPath(dir, "zstd"), sBig, out, 0, 0, false, err);
            rightR = rightR && !r && holdsX(out, vBig);
            if(r && firstErr.empty()) firstErr = err;
            fr.push_back(freeNow());
            sr.push_back(slotBytes(context(A, SX)));
        }
        for(int i = 0; i < 8; i++){
            r = startWriteK(wp, "zstd", sBig, src, err);
            rightW = rightW && !r && cpuReadsAs(wp, sBig, vBig);
            if(r && firstErr.empty()) firstErr = err;
            fw.push_back(freeNow());
            sw.push_back(slotBytes(context(A, SX)));
        }
        auto steady = [&](const std::vector<uint64_t> &v){
            for(size_t k = 3; k < v.size(); k++) if(v[k]+16*mbB < v[2]) return false;
            return true;
        };
        // (the slots' bytes from the third call on: the same at every later one, the calls using the slots' buffers)
        auto same = [&](const std::vector<uint64_t> &v){
            for(size_t k = 3; k < v.size(); k++) if(v[k] != v[2]) return false;
            return v[2] > 0;
        };
        auto list = [&](const std::vector<uint64_t> &v){ std::string t; for(const uint64_t f : v) t += (t.empty() ? "" : " ")+std::to_string(f >> 20); return t; };
        check(context(A, SX).cannotTell.load() && rightR && steady(fr) && same(sr), tag+": X marked \"cannot tell\", 8 reads lent no room: right "+
              std::to_string(rightR)+", free MiB after each: "+list(fr)+", slots' MiB: "+list(sr)+(firstErr.empty() ? std::string() : "; "+firstErr.substr(0, 120)));
        check(context(A, SX).cannotTell.load() && rightW && steady(fw) && same(sw), tag+": X marked, 8 writes lent no room: right "+std::to_string(rightW)+
              ", free MiB after each: "+list(fw)+", slots' MiB: "+list(sw));
        std::error_code ec;
        fs::remove_all(wp, ec);
    }
    else if(name == "M2"){
        // (an array of one 320^3 chunk: a read or a write of it cannot be cut; its out and data made before the fill)
        const std::vector<uint16_t> vOne = valuesOf(sOne);
        const uint64_t bOne = vOne.size()*2;
        CUdeviceptr outOne = 0, srcOne = 0;
        ckd(A->cuMemAlloc(&outOne, bOne), "cuMemAlloc");
        ckd(A->cuMemAlloc(&srcOne, bOne), "cuMemAlloc");
        toDevice(SX, srcOne, vOne.data(), bOne);
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        markCannotTell(A, context(A, SX));
        // (whether nvCOMP is in use, asked after the warm calls have loaded it: asked before them, with nothing loaded
        // yet, it said no and the words were not checked)
        auto sized = [&](const uint8_t rr, const std::string &e, const char* what){
            return rr && e.rfind(std::string("GPU: Not enough GPU memory for this ")+what+" (", 0) == 0;
        };
        // (the words of a marked context: neither other calls nor gpu_release_buffers(), which frees nothing there; as
        // keptWordsMarked in src/gpu/gpucommon.h says them)
        const std::string keptWords = "cpp-zarr keeps its own GPU buffers in this CUDA context, where work it cannot ask about may still "
                                      "run (a free there would wait for it), until the context is reset or destroyed";
        // (and no free advised there, a free on X's GPU may wait for that work: the words for work set aside in the
        // call's own context, none of the frees noMemoryText advises elsewhere)
        const std::string ownWords = "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free "
                                     "there waits for it)";
        auto marked = [&](const std::string &e){
            return e.find(keptWords) != std::string::npos && e.find("gpu_release_buffers") == std::string::npos &&
                   e.find("other GPU reads or writes were under way") == std::string::npos && e.find(ownWords) != std::string::npos &&
                   e.find("empty_cache") == std::string::npos && e.find("free_all_blocks") == std::string::npos &&
                   e.find("clear gpuArrays") == std::string::npos && e.find("ask that allocator again") == std::string::npos;
        };
        // A read: one of the zstd array (8 chunks of 128^3) warms the slot; the device filled; the one-chunk read fails
        // with the sized error (with nvCOMP; without, its chunk decoded on the host may fit); the first read again is
        // right, the slots' buffers as they were and no more GPU memory taken
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        const bool warmR = !r && holdsX(out, vBig);
        const uint64_t s0 = slotBytes(context(A, SX));
        const uint64_t f0 = fillTo(4*mbB);
        std::string eb;
        // (with the limit on it is decompressed on the CPU, and right; not with CPPZARR_GPU_STRICT)
        const bool cpuR = limitOn() && !strict;
        Places from;
        if(cpuR){
            clearX(outOne, bOne);
            hookLaunch([&](CUfunction g, void** args){ from.see(context(A, SX), g, args); return (CUresult)0; });
        }
        const uint8_t rb = startRead(startPath(dir, "one"), sOne, outOne, 0, 0, eb);
        hookLaunch(nullptr);
        const uint64_t s1 = slotBytes(context(A, SX)), f1 = freeNow();
        const bool cpuRight = cpuR && !rb && from.cpuOnly() && holdsX(outOne, vOne);
        clearX(out, bBig);
        r = startRead(startPath(dir, "zstd"), sBig, out, 0, 0, err);
        const bool againR = !r && holdsX(out, vBig);
        const uint64_t s2 = slotBytes(context(A, SX)), f2 = freeNow();
        const bool nvR = haveNvcomp();
        const bool bigR = cpuR ? cpuRight : (nvR ? rb != 0 : true) && (!rb || (sized(rb, eb, "read") && marked(eb)));
        check(warmR && bigR && againR && s1 == s0 && s2 == s0 && f2+2*mbB >= f0,
              tag+": X marked"+(nvR ? "" : " (no nvCOMP)")+", filled to "+mib(f0)+" free: a one-chunk read "+(rb ? "failed" : "worked")+
              (cpuR ? std::string(bigR ? ", right, on the CPU" : " (NOT right on the CPU)")+" ("+from.text()+")" : std::string(bigR ? "" : " (not the marked sized error)"))+
              ", then the warm read "+(againR ? "right" : "FAILED: "+err.substr(0, 160))+"; slots' MiB "+mib(s0)+" / "+mib(s1)+" / "+mib(s2)+
              ", free "+mib(f0)+" / "+mib(f1)+" / "+mib(f2)+(rb ? "; "+eb.substr(0, 700) : std::string()));
        freeFill();
        // A write: the same, a zstd write of the 256^3 data (128^3 chunks) warming the write slots, then a write of the
        // one-chunk data
        const std::string wp = dir+"/st_m2w"+(strict ? "_s" : "")+".zarr", wq = dir+"/st_m2q"+(strict ? "_s" : "")+".zarr";
        r = writeChunks(wp, sBig, {128, 128, 128}, src, err);
        const bool warmW = !r && cpuReadsAs(wp, sBig, vBig);
        const uint64_t t0 = slotBytes(context(A, SX));
        const uint64_t g0 = fillTo(4*mbB);
        std::string ew;
        const uint8_t rw = writeChunks(wq, sOne, sOne, srcOne, ew);
        const uint64_t t1 = slotBytes(context(A, SX)), g1 = freeNow();
        r = writeChunks(wp, sBig, {128, 128, 128}, src, err);
        const uint64_t t2 = slotBytes(context(A, SX)), g2 = freeNow();
        freeFill();
        const bool againW = !r && cpuReadsAs(wp, sBig, vBig);
        const bool nvW = haveNvcomp();
        // (not strict it goes through host memory)
        const bool bigW = nvW && strict ? sized(rw, ew, "write") && marked(ew) : !rw && cpuReadsAs(wq, sOne, vOne);
        check(warmW && bigW && againW && t1 == t0 && t2 == t0 && g2+2*mbB >= g0,
              tag+": X marked"+(nvW ? "" : " (no nvCOMP)")+", filled to "+mib(g0)+" free: a one-chunk write "+(rw ? "failed" : "worked")+(bigW ? "" : nvW && strict ? " (not the marked sized error)" : " (NOT right)")+
              ", then the warm write "+(againW ? "right" : "FAILED: "+err.substr(0, 160))+"; slots' MiB "+mib(t0)+" / "+mib(t1)+" / "+mib(t2)+
              ", free "+mib(g0)+" / "+mib(g1)+" / "+mib(g2)+(rw ? "; "+ew.substr(0, 700) : std::string()));
        std::error_code ec;
        fs::remove_all(wp, ec);
        fs::remove_all(wq, ec);
    }
    else if(name == "M3"){
        // Reads of rising size in X, marked: [0, 128k) of a 128x128x1280 zstd array of 128^3 chunks along its last axis,
        // k = 3 to 8 (12 to 32 MiB decoded). The buffers the slots outgrow stay in X's list: after the first read, the
        // GPU memory taken beyond the slots' own growth must stay within the slots' bytes at the end (each buffer
        // outgrown at most half the one that replaced it, see growDeviceLater; before, each grew to the
        // bare need, and what was outgrown came to the sum of the earlier sizes)
        const std::vector<uint16_t> vRise = valuesOf(sRise);
        CUdeviceptr outR = 0;
        ckd(A->cuMemAlloc(&outR, vRise.size()*2), "cuMemAlloc");
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        markCannotTell(A, context(A, SX));
        bool right = true;
        std::vector<uint64_t> fs_, ss;
        for(uint64_t k = 3; k <= 8; k++){
            const std::vector<uint64_t> end{128, 128, 128*k};
            const std::vector<uint16_t> want(vRise.begin(), vRise.begin()+(ptrdiff_t)(128*128*128*k));
            r = readPart(startPath(dir, "rise"), end, outR, err);
            right = right && !r && holds(SX, outR, want);
            if(r) std::printf("note  %s: read %llu: %s\n", tag.c_str(), (unsigned long long)k, err.substr(0, 160).c_str());
            fs_.push_back(freeNow());
            ss.push_back(slotBytes(context(A, SX)));
        }
        const int64_t taken = (int64_t)fs_[0]-(int64_t)fs_.back(), grown = (int64_t)ss.back()-(int64_t)ss[0];
        const int64_t outgrown = taken-grown;
        auto list = [&](const std::vector<uint64_t> &v){ std::string t; for(const uint64_t f : v) t += (t.empty() ? "" : " ")+std::to_string(f >> 20); return t; };
        check(right && outgrown <= (int64_t)ss.back()+(int64_t)mbB, tag+": X marked, 6 reads of rising size: right "+std::to_string(right)+
              ", the buffers outgrown "+std::to_string(outgrown >> 20)+" MiB, the slots' "+mib(ss.back())+" (free MiB "+list(fs_)+
              "; slots' MiB "+list(ss)+")");
    }
    else if(name == "N7" || name == "N7b"){
        const bool scratched = name == "N7b";
        // (a 128^3 uint16 array of one chunk: its write's buffers, measured in a context of their own)
        const std::vector<uint64_t> s1{128, 128, 128};
        const std::vector<uint16_t> v1 = valuesOf(s1);
        const uint64_t b1 = v1.size()*2;
        CUcontext Y = nullptr;
        ckd(create(&Y, 0, dev), "cuCtxCreate");
        CUdeviceptr srcY = 0;
        ckd(A->cuMemAlloc(&srcY, b1), "cuMemAlloc");
        toDevice(Y, srcY, v1.data(), b1);
        auto write1 = [&](const std::string &wp, const CUdeviceptr data, std::string &e){
            std::error_code ec;
            fs::remove_all(wp, ec);
            try{
                zarr Zw(wp, s1, 0, 1, "lz4", "blosc", 1, ".", "<u2", "0", {}, "F", s1, 2, {0, 0, 0}, false, {1, 1, 1});
                Zw.write_zarray();
                zarr Z(wp);
                const std::vector<uint64_t> zero{0, 0, 0};
                Z.set_chunkInfo(zero, s1);
                // (N7b: a scratch with keep true and no block, as a small call of the Python wrapper; the measuring write none)
                GpuZarrScratch sc;
                sc.keep = true;
                const uint8_t w = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, s1, s1, {1, s1[0], s1[0]*s1[1]}, 16, false, false, true, nullptr,
                                               scratched && data != srcY ? &sc : nullptr);
                e = Z.get_errString();
                return w;
            }
            catch(const std::string &x){ e = x; return (uint8_t)1; }
        };
        const std::string wy = dir+"/st_w7y"+(strict ? "_s" : "")+".zarr", wx = dir+"/st_w7x"+(strict ? "_s" : "")+".zarr";
        std::string ey;
        const uint8_t ry = write1(wy, srcY, ey);
        ckd(A->cuCtxSetCurrent(Y), "cuCtxSetCurrent");
        uint64_t bufs = 0;
        {
            Ctx &cy = context(A, Y);
            std::lock_guard<std::mutex> g(cy.m);
            for(auto &w : cy.writeSlots) bufs += w->dinBytes+w->uncBytes+w->compBytes+w->workBytes+w->tempBytes+w->dopsBytes+w->packedBytes;
        }
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        CUdeviceptr srcX = 0;
        ckd(A->cuMemAlloc(&srcX, b1), "cuMemAlloc");
        toDevice(SX, srcX, v1.data(), b1);
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        if(ry || !bufs){ check(false, tag+": the measuring write failed: "+ey.substr(0, 120)); return 1; }
        // (5 MiB more, though under bufs and the start's 16 together, are room enough for both: seen on a stand-in driver)
        const uint64_t f = fillBelow(bufs+8*mbB, bufs+10*mbB);
        if(scratched){
            r = write1(wx, srcX, err);
            check(r && asksBack(err, "lz4 compressor", "write") && compState(LZ4) == NvNotUsed, tag+": with a scratch kept, "+freeSaid(f)+": the "
                  "give-back words: ..."+err.substr(err.size() > 120 ? err.size()-120 : 0));
        }
        r = write1(wx, srcX, err);
        if(!strict) check(!r && cpuReadsAs(wx, s1, v1) && compState(LZ4) == NvNotUsed && reason().find(shortWords) != std::string::npos,
                          tag+": a first lz4 write lent nothing, of one chunk, with "+freeSaid(f)+" (its buffers "+mib(bufs)+") goes through host "
                          "memory, right"+(r ? ": "+err.substr(0, 160) : ": "+reason().substr(0, 100)));
        else check(r && err.find(strictWords) != std::string::npos && err.find("would be compressed on the CPU") != std::string::npos,
                   tag+": the same write with "+freeSaid(f)+" fails with the strict text: "+err.substr(0, 160));
        freeFill();
        std::this_thread::sleep_for(std::chrono::milliseconds(1100));
        r = write1(wx, srcX, err);
        check(!r && cpuReadsAs(wx, s1, v1) && compState(LZ4) == NvStarted, tag+": the fill freed: compressed by nvCOMP, right"+
              (r ? ": "+err.substr(0, 120) : std::string()));
        std::error_code ec;
        fs::remove_all(wy, ec);
        fs::remove_all(wx, ec);
    }
    else if(name == "X2a" || name == "X2b"){
        // (GpuZarrScratch's item 10: a call whose caller says its allocators cache nothing, no block, keep false (X2a) or
        // true (X2b), with about 40 MiB free (under the start's reserve): one call, the CPU route, no words, the host
        // route's need reported; a call after it without nothingCached is still asked (the asked-once state untouched))
        const bool keep = name == "X2b";
        const uint64_t lv = x2Level(startPath(dir, "zstd"), sBig, out);
        std::printf("note  %s: the level %s (probe: %s)\n", tag.c_str(), mib(lv).c_str(), probeWhy.c_str());
        const uint64_t f = fillTo(lv);
        uint64_t needed = 0;
        bool cpu = false;
        r = startReadNC(startPath(dir, "zstd"), sBig, out, keep, true, err, &needed, &cpu);
        if(!strict) check(!r && holdsX(out, vBig) && decState(Zstd) == NvNotUsed && !anyWords(err) && needed < 64*mbB && cpu,
                          tag+": a first zstd read with nothingCached, no block, keep "+(keep ? "true" : "false")+", "+mib(f)+" free (need "+
                          mib(needZ)+"): one call, right, on the host, needed "+mib(needed)+", startShort "+std::to_string(cpu)+
                          (r ? ": "+err.substr(0, 160) : std::string()));
        else check(r && err.find(strictWords) != std::string::npos && !anyWords(err), tag+": the same read fails with the strict text, no words: "+
                   err.substr(0, 160));
        // (keep true: a call with keep false where the device has the start's room gets the sized error without the words,
        // "lend the call more", GpuZarrScratch's item 9)
        r = startReadNC(startPath(dir, "zstd"), sBig, out, true, false, err);
        check(r && asksBack(err, "zstd decompressor"), tag+": a call after it without nothingCached (keep true) gets the words: ..."+
              err.substr(err.size() > 120 ? err.size()-120 : 0));
        freeFill();
    }
    else if(name == "X2c"){
        // (a write with nothingCached, no block: through host memory in one call. 11 MiB free: the compressor's start needs
        // 16 MiB, the host route's smallest part more than the 6 of N4 on an A100, and with 40 free a part's buffers alone
        // would not fit)
        const std::string wp = dir+"/st_wx2c"+(strict ? "_s" : "")+".zarr";
        // (the host route's smallest part, one chunk of 4 MiB and its other buffers, needs about 7 MiB: 8 can be had, or
        // the case fails with why not)
        std::string why;
        uint64_t f = fillSure(11*mbB, {4*mbB, 2*mbB, 2*mbB}, why);
        if(why.empty()) f = tellHad(11*mbB, need16);
        check(why.empty() && f < 16*mbB, tag+": the device filled to "+freeSaid(f)+", of which 8 MiB can be allocated"+(why.empty() ? "" : ": "+why));
        if(why.empty()){
            uint64_t needed = 0;
            bool cpu = false;
            r = startWriteNC(wp, "zstd", sBig, src, true, err, &needed, &cpu);
            if(!strict) check(!r && cpuReadsAs(wp, sBig, vBig) && compState(Zstd) == NvNotUsed && !anyWords(err) && cpu,
                              tag+": a first zstd write with nothingCached, no block, "+freeSaid(f)+": one call, through host memory, right, needed "+
                              mib(needed)+", startShort "+std::to_string(cpu)+(r ? ": "+err.substr(0, 160) : std::string()));
            else check(r && err.find(strictWords) != std::string::npos && !anyWords(err), tag+": the same write fails with the strict text, no words: "+
                       err.substr(0, 160));
            r = startWriteNC(wp, "zstd", sBig, src, false, err);
            check(r && asksBack(err, "zstd compressor", "write"), tag+": a write after it without nothingCached gets the words: ..."+
                  err.substr(err.size() > 120 ? err.size()-120 : 0));
            freeFill();
        }
        std::error_code ec;
        fs::remove_all(wp, ec);
    }
    else if(name == "X2d"){
        // (within the short second a call with nothingCached asks the free memory as often as a call with no scratch)
        // (the small array: three calls well within the second)
        const uint64_t f = fillTo(40*mbB);
        r = startReadNC(startPath(dir, "small"), sSmall, outS, true, true, err);
        const bool first = strict ? r != 0 : !r;
        const bool inSecond = shortNowX();
        countInfo(true);
        infoCalls = 0;
        const uint8_t r1 = startReadNC(startPath(dir, "small"), sSmall, outS, true, true, err);
        const uint64_t withBit = infoCalls.load();
        infoCalls = 0;
        const uint8_t r2 = startRead(startPath(dir, "small"), sSmall, outS, 0, 0, err);
        const uint64_t noScratch = infoCalls.load();
        countInfo(false);
        const bool still = shortNowX();
        check(first && inSecond && still && (strict ? r1 && r2 : !r1 && !r2) && withBit == noScratch,
              tag+": "+mib(f)+" free, within the short second ("+std::to_string(inSecond)+std::to_string(still)+"): a read with nothingCached "
              "asked the free memory "+std::to_string(withBit)+" times, one with no scratch "+std::to_string(noScratch));
        freeFill();
    }
    else if(name == "X2e"){
        // (the CPU route's need alone: a call without nothingCached, keep true, no block, after its words, made again. Keep
        // true: with keep false and the start's room on the device, the call gets the sized error without the words)
        const uint64_t lv = x2Level(startPath(dir, "zstd"), sBig, out);
        std::printf("note  %s: the level %s (probe: %s)\n", tag.c_str(), mib(lv).c_str(), probeWhy.c_str());
        const uint64_t f = fillTo(lv);
        uint64_t n1 = 0, n2 = 0;
        bool cpu = false;
        r = startReadNC(startPath(dir, "zstd"), sBig, out, true, false, err, &n1);
        const bool words = r && asksBack(err, "zstd decompressor");
        r = startReadNC(startPath(dir, "zstd"), sBig, out, true, false, err, &n2, &cpu);
        if(!strict) check(words && !r && holdsX(out, vBig) && n2 < 64*mbB && cpu, tag+": "+mib(f)+" free: the words (needed "+mib(n1)+"), the call "
                          "again: right on the host, needed "+mib(n2)+" (under 64 MiB), startShort "+std::to_string(cpu)+(r ? ": "+err.substr(0, 160) : std::string()));
        else check(words && r && err.find(strictWords) != std::string::npos, tag+": the words, then the strict text: "+err.substr(0, 160));
        freeFill();
    }
    else{ std::printf("FAIL  no start case %s\n", name.c_str()); return 1; }
    return failures ? 1 : 0;
}
// Each start case in a process of its own, 300 s at most: their lines, counted
void startCases(const std::string &dir){
    // (they are about nvCOMP's start: without nvCOMP, as with CPPZARR_NVCOMP=0, only the marked context's M1 to M3, not
    // strict: the strict mode fails what goes to the CPU)
    bool nv = true;
    {
        std::string v, w;
        if(!gpuZarrNvcompVersion(v, w)){ std::printf("note  the start cases but M1 to M3 skipped: no nvCOMP (%s)\n", w.c_str()); nv = false; }
    }
    if(!makeStartArrays(dir)){ check(false, "the start cases' arrays could not be written"); return; }
    char self[4096] = {0};
    const ssize_t n = readlink("/proc/self/exe", self, sizeof self-1);
    if(n <= 0){ check(false, "the start cases: no /proc/self/exe"); return; }
    for(const char* name : {"N1", "N1small", "N2", "N3", "N4", "N5", "N6", "N7", "N1b", "N1k", "N1w", "N1x", "N7b", "M1", "M2", "M3",
                            "X2a", "X2b", "X2c", "X2d", "X2e", "K1", "K2", "K3", "K3w", "K4", "K5", "K6", "K8", "K9", "K10", "K11", "K12"}){
        if(!nv && name[0] != 'M') continue;
        for(const bool strict : {false, true}){
            if(!nv && strict) continue;
            if(strict && !std::strcmp(name, "K9")) continue;   // (its reads go to the CPU, which strict refuses)
            // (M2 with reads kept off the CPU as well: the error)
            for(const bool off : {false, true}){
            if(off && (std::strcmp(name, "M2") || strict || !limitOn())) continue;
            const std::string cmd = std::string(off ? "CPPZARR_GPU_LIMIT=0 " : "")+"timeout 300 '"+std::string(self)+"' --start "+name+" "+(strict ? "1" : "0")+" '"+dir+"' 2>/dev/null";
            FILE* p = popen(cmd.c_str(), "r");
            if(!p){ check(false, std::string("could not start case ")+name); continue; }
            char line[4096];
            int seen = 0;
            while(std::fgets(line, sizeof line, p)){
                std::fputs(line, stdout);
                if(!std::strncmp(line, "ok  ", 4)){ total++; seen++; }
                else if(!std::strncmp(line, "FAIL", 4)){ total++; failures++; seen++; }
            }
            const int rc = pclose(p);
            std::fflush(stdout);
            if(!seen || (rc && WEXITSTATUS(rc) != 1)) check(false, std::string("start case ")+name+(strict ? " strict" : "")+" ended with "+std::to_string(WEXITSTATUS(rc)));
            }
        }
    }
    std::error_code ec;
    for(const char* k : {"zstd", "small", "lz4", "zlib", "gzip", "none", "one", "rise"}) fs::remove_all(startPath(dir, k), ec);
}
}  // namespace

#include "gpurefuse.h"

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[argc-1] : ".";
    std::string why;
    // (K8's module loading: before CUDA starts)
    if(argc >= 5 && !std::strcmp(argv[1], "--start") && !std::strcmp(argv[2], "K8")) setenv("CUDA_MODULE_LOADING", "EAGER", 1);
    if(!gpuReadAvailable(why)){ std::printf("GPU lost-work tests skipped: %s\n", why.c_str()); return 0; }
    if(argc >= 5 && !std::strcmp(argv[1], "--start")){
        A = api(&why);
        const int rc = startCase(argv[2], !std::strcmp(argv[3], "1"), argv[4]);
        std::fflush(stdout);
        _exit(rc);
    }
    // (gpuLostTest --refuse <case> <dir>: one refusal case, see tests/gpurefuse.h; --refuses [<case> ...] <dir>: those
    // cases, or every one but D1, each in a process of its own)
    if(argc >= 4 && !std::strcmp(argv[1], "--refuse")){
        A = api(&why);
        const int rc = refuseCase(argv[2], argv[3]);
        std::fflush(stdout);
        _exit(rc);
    }
    if(argc >= 3 && !std::strcmp(argv[1], "--refuses")){
        A = api(&why);
        fs::create_directories(dir);
        std::vector<std::string> names(argv+2, argv+argc-1);
        if(names.empty()) names = refuseNames();
        refuseCases(dir, names);
        std::printf("%d of %d lost-work checks passed\n", total-failures, total);
        std::fflush(stdout);
        _exit(failures ? 1 : 0);
    }
    // (gpuLostTest --starts <dir>: the start cases alone)
    const bool onlyStart = argc >= 3 && !std::strcmp(argv[1], "--starts");
    A = api(&why);
    unsetenv("CPPZARR_GPU_TIMEOUT");
    fs::create_directories(dir);
    if(onlyStart){
        startCases(dir);
        std::printf("%d of %d lost-work checks passed\n", total-failures, total);
        std::fflush(stdout);
        _exit(failures ? 1 : 0);
    }
    CUdevice dev0 = 0, dev1 = 0;
    ckd(A->cuDeviceGet(&dev0, 0), "cuDeviceGet");
    ckd(A->cuDevicePrimaryCtxRetain(&P, dev0), "cuDevicePrimaryCtxRetain");
    ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
    CUcontext Q = nullptr;
    if(!A->cuDeviceGet(&dev1, 1)) ckd(A->cuDevicePrimaryCtxRetain(&Q, dev1), "cuDevicePrimaryCtxRetain (GPU 1)");
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
    if(!create){ std::printf("FAIL  no cuCtxCreate_v2\n"); return 1; }
    int sms = 1;
    A->cuDeviceGetAttribute(&sms, 16, dev0);
    static const char* spinPtx =
        ".version 7.0\n.target sm_70\n.address_size 64\n"
        ".visible .entry cz_test_spin(.param .u64 ns){\n"
        " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
        " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
        "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
    CUmodule mod = nullptr;
    CUfunction spin = nullptr;
    CUstream hog = nullptr, sp = nullptr;
    ckd(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
    ckd(A->cuModuleGetFunction(&spin, mod, "cz_test_spin"), "cuModuleGetFunction");
    ckd(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
    ckd(A->cuStreamCreate(&sp, 1), "cuStreamCreate");
    // (arrays of 64 MiB and of twice that)
    const std::vector<uint64_t> s64{256, 256, 512}, s128{256, 256, 1024};
    std::vector<uint16_t> v64, v128;
    const std::string p64 = dir+"/gl_64.zarr", p128 = dir+"/gl_128.zarr";
    if(!makeArray(p64, s64, v64) || !makeArray(p128, s128, v128)){ std::printf("FAIL  could not write the arrays\n"); return 1; }
    const uint64_t b64 = v64.size()*2, b128 = v128.size()*2;
    // (X, made now; P current again)
    CUcontext X = nullptr;
    ckd(create(&X, 0, dev0), "cuCtxCreate");
    ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
    // (every output made before the kernel, an allocation in P could wait behind it; refused calls' outputs filled)
    const CUdeviceptr oP1 = allocIn(P, b64), oP2 = allocIn(P, b64), oP3 = allocIn(P, b64), oP4 = allocIn(P, b64), srcP = allocIn(P, b64);
    const CUdeviceptr oX1 = allocIn(X, b64), oX2 = allocIn(X, b128), srcX = allocIn(X, b64);
    CUdeviceptr oQ1 = 0, oQ2 = 0, srcQ = 0;
    if(Q){ oQ1 = allocIn(Q, b64); oQ2 = allocIn(Q, b128); srcQ = allocIn(Q, b64); }
    {
        const std::vector<uint8_t> ab(b64, 0xab);
        for(const CUdeviceptr o : {oP2, oP3, oP4}) toDevice(P, o, ab.data(), b64);
    }
    toDevice(P, srcP, v64.data(), b64);
    toDevice(X, srcX, v64.data(), b64);
    if(Q) toDevice(Q, srcQ, v64.data(), b64);
    // (P's first read, at ease: its slots made and nvCOMP started there)
    {
        std::string err;
        uint8_t r = 1;
        deadline("P's first read", [&](){ r = readInto(p64, s64, oP1, sp, err); });
        ckd(A->cuStreamSynchronize(sp), "cuStreamSynchronize");
        if(r || !holds(P, oP1, v64)){ std::printf("FAIL  P's first read: %s\n", r ? err.c_str() : "different data"); return 1; }
    }
    Ctx* cp = &context(A, P);
    // the kernel
    {
        unsigned long long ns = 30000000000ull;
        void* args[] = {&ns};
        ckd(A->cuLaunchKernel(spin, 2*(unsigned)sms, 1, 1, 1024, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel (hog)");
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    const auto k0 = std::chrono::steady_clock::now();
    auto running = [&](){ ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent"); return A->cuStreamQuery(hog) == 600; };
    // G1, G2
    {
        setenv("CPPZARR_GPU_TIMEOUT", "1", 1);
        std::string err;
        uint8_t r = 0;
        auto t0 = std::chrono::steady_clock::now();
        deadline("G1", [&](){ r = readInto(p64, s64, oP1, sp, err); });
        double s = since(t0);
        unsetenv("CPPZARR_GPU_TIMEOUT");
        check(r && mayRun(err) && s >= 0.5 && s <= 4, "G1 P: a read behind the kernel with CPPZARR_GPU_TIMEOUT=1 times out ("+secs(s)+"): "+err.substr(0, 100));
        t0 = std::chrono::steady_clock::now();
        deadline("G2", [&](){ r = readInto(p64, s64, oP2, sp, err); });
        s = since(t0);
        check(r && err.find(lostWords) != std::string::npos && s < 0.1, "G2 P: a read right after fails at once ("+secs(s)+"): "+err.substr(0, 90));
    }
    // G3 to G6: X
    {
        std::string err;
        uint8_t r = 1;
        auto t0 = std::chrono::steady_clock::now();
        deadline("G3", [&](){ r = readInto(p64, s64, oX1, nullptr, err); });
        double s = since(t0);
        const bool ok3 = !r && holds(X, oX1, v64);
        check(ok3 && running(), "G3 X: its first read, beside P's set-aside work, reads right ("+secs(s)+", the kernel still running after)"+
              (r ? ": "+err.substr(0, 120) : std::string()));
        const std::string wp = dir+"/gl_w.zarr";
        t0 = std::chrono::steady_clock::now();
        deadline("G4", [&](){ r = writeFrom(wp, s64, srcX, nullptr, err); });
        s = since(t0);
        check(!r && cpuReadsAs(wp, s64, v64), "G4 X: a write reads back right ("+secs(s)+")"+(r ? ": "+err.substr(0, 120) : std::string()));
        t0 = std::chrono::steady_clock::now();
        deadline("G5", [&](){ r = readInto(p128, s128, oX2, nullptr, err); });
        s = since(t0);
        ckd(A->cuCtxSetCurrent(X), "cuCtxSetCurrent");
        Ctx* cx = nullptr;
        try{ cx = &context(A, X); } catch(const std::exception &e){ err = e.what(); }
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        bool none = false;
        if(cx){
            std::lock_guard<std::mutex> g(cx->m);
            none = cx->laterDev.empty() && cx->laterHost.empty();
        }
        check(!r && holds(X, oX2, v128) && cx && none, "G5 X: a read of twice the data is right and keeps no outgrown buffer for later ("+secs(s)+")"+
              (r || !cx ? ": "+err.substr(0, 120) : std::string()));
        // G6
        const uint64_t xBytes = cx ? slotBytes(*cx) : 0, pBytes = slotBytes(*cp);
        // (what the driver holds for them: a buffer above 1 MiB has pages of 2 MiB of its own, smaller ones share theirs)
        const uint64_t page = 2 << 20;
        uint64_t xHeld = 0, small = 0;
        if(cx){
            std::lock_guard<std::mutex> g(cx->m);
            auto held = [&](const std::vector<uint64_t> &buffers){
                for(const uint64_t b : buffers){
                    if(b > page/2) xHeld += (b+page-1)/page*page;
                    else small += b;
                }
            };
            for(auto &sl : cx->slots) held({sl->compBytes, sl->decBytes, sl->workBytes, sl->tempBytes});
            for(auto &sl : cx->writeSlots) held({sl->dinBytes, sl->uncBytes, sl->compBytes, sl->workBytes, sl->tempBytes, sl->dopsBytes, sl->packedBytes});
        }
        xHeld += (small+page-1)/page*page;
        const uint64_t f0 = freeNow();
        t0 = std::chrono::steady_clock::now();
        deadline("G6", [&](){ gpuReleaseBuffers(); });
        s = since(t0);
        const uint64_t f1 = freeNow();
        bool pKept = false;
        {
            std::lock_guard<std::mutex> g(cp->m);
            for(auto &sl : cp->slots) pKept = pKept || (sl->lost && (sl->decBytes || sl->compBytes || sl->workBytes));
        }
        const int64_t rose = (int64_t)f1-(int64_t)f0;
        check(s < 2 && cx && slotBytes(*cx) == 0 && pKept && slotBytes(*cp) == pBytes && xBytes > 0 &&
              std::llabs(rose-(int64_t)xHeld) <= (8 << 20),
              "G6 gpuReleaseBuffers meanwhile ("+secs(s)+"): X's "+std::to_string(xBytes >> 20)+" MiB freed (in pages of "+std::to_string(xHeld >> 20)+" MiB; free memory rose "+
              std::to_string(rose/(1 << 20))+" MiB), P's set-aside slot keeps its buffers ("+std::to_string(pBytes >> 20)+" MiB in P's slots)");
    }
    // G7
    {
        std::string err, werr;
        uint8_t r = 0, w = 0;
        auto t0 = std::chrono::steady_clock::now();
        deadline("G7 read", [&](){ r = readInto(p64, s64, oP3, sp, err); });
        const double sr = since(t0);
        double sw = 0;
        deadline("G7 write", [&](){
            const std::string wp = dir+"/gl_wp.zarr";
            std::error_code ec;
            fs::remove_all(wp, ec);
            zarr Zw(wp, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", s64, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            zarr Z(wp);
            const std::vector<uint64_t> zero{0, 0, 0};
            Z.set_chunkInfo(zero, s64);
            const auto u0 = std::chrono::steady_clock::now();
            w = gpuWriteZarr(Z, (const void*)(uintptr_t)srcP, zero, s64, s64, {1, 256, 65536}, 16, false, false, true, sp);
            sw = since(u0);
            werr = Z.get_errString();
        });
        check(r && err.find(lostWords) != std::string::npos && sr < 0.1 && w && werr.find(lostWords) != std::string::npos && sw < 0.1,
              "G7 P: a read and a write after X's calls fail at once ("+secs(sr)+", "+secs(sw)+"): "+err.substr(0, 60)+" | "+werr.substr(0, 60));
    }
    // G8: Q
    std::vector<double> besideQ;
    if(Q){
        std::string err;
        uint8_t r = 1;
        deadline("G8 first read", [&](){ r = readInto(p64, s64, oQ1, nullptr, err); });
        const bool ok1 = !r && holds(Q, oQ1, v64);
        const std::string e1 = err;
        const std::string wq = dir+"/gl_wq.zarr";
        deadline("G8 write", [&](){ r = writeFrom(wq, s64, srcQ, nullptr, err); });
        const bool ok2 = !r && cpuReadsAs(wq, s64, v64);
        const std::string e2 = err;
        deadline("G8 bigger read", [&](){ r = readInto(p128, s128, oQ2, nullptr, err); });
        const bool ok3 = !r && holds(Q, oQ2, v128);
        for(int i = 0; i < 6; i++){
            const auto t0 = std::chrono::steady_clock::now();
            deadline("G8 warm read", [&](){ r = readInto(p64, s64, oQ1, nullptr, err); });
            if(i) besideQ.push_back(since(t0));
        }
        ckd(A->cuCtxSetCurrent(Q), "cuCtxSetCurrent");
        Ctx* cq = nullptr;
        try{ cq = &context(A, Q); } catch(const std::exception &e){ err = e.what(); }
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        const uint64_t qBytes = cq ? slotBytes(*cq) : 0;
        const auto t0 = std::chrono::steady_clock::now();
        deadline("G8 release", [&](){ gpuReleaseBuffers(); });
        const double s = since(t0);
        check(ok1 && ok2 && ok3 && cq && qBytes > 0 && slotBytes(*cq) == 0 && s < 2 && running(),
              "G8 Q (GPU 1): its first read, a write and a bigger read are right, gpuReleaseBuffers frees its "+std::to_string(qBytes >> 20)+
              " MiB ("+secs(s)+"), the kernel on GPU 0 still running"+(ok1 ? "" : ": "+e1.substr(0, 100))+(ok2 ? "" : ": "+e2.substr(0, 100)));
    }
    else std::printf("note  G8 skipped: one GPU visible\n");
    const double kernelLeft = 30.3-since(k0);
    std::printf("note  the checks beside the kernel took %.1f s of its 30\n", since(k0));
    // G9: once the kernel has ended
    {
        ckd(A->cuCtxSetCurrent(P), "cuCtxSetCurrent");
        if(kernelLeft > 0) std::this_thread::sleep_for(std::chrono::milliseconds((int)(kernelLeft*1000)));
        deadline("the kernel's end", [&](){ A->cuCtxSetCurrent(P); A->cuStreamSynchronize(hog); });
        std::string err;
        uint8_t r = 1;
        const auto t0 = std::chrono::steady_clock::now();
        do{
            deadline("G9 read", [&](){ r = readInto(p64, s64, oP1, sp, err); });
            if(r && err.find(lostWords) != std::string::npos) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            else break;
        } while(since(t0) < 60);
        ckd(A->cuStreamSynchronize(sp), "cuStreamSynchronize");
        const bool right = !r && holds(P, oP1, v64);
        const int lostNow = cp->lostCount.load();
        deadline("G9 release", [&](){ gpuReleaseBuffers(); });
        const bool untouched = holds(P, oP2, v64, 0xab) && holds(P, oP3, v64, 0xab);
        check(right && lostNow == 0 && slotBytes(*cp) == 0 && untouched,
              "G9 P after the kernel: a read is right, no slot set aside, gpuReleaseBuffers frees P's buffers, the refused reads wrote nothing"+
              (r ? ": "+err.substr(0, 100) : std::string()));
        if(Q && !besideQ.empty()){
            std::vector<double> after;
            for(int i = 0; i < 6; i++){
                const auto u0 = std::chrono::steady_clock::now();
                deadline("G8 warm read after", [&](){ r = readInto(p64, s64, oQ1, nullptr, err); });
                if(i) after.push_back(since(u0));
            }
            std::sort(besideQ.begin(), besideQ.end());
            std::sort(after.begin(), after.end());
            const double m0 = besideQ[besideQ.size()/2], m1 = after[after.size()/2], ratio = m0/m1;
            check(ratio >= 0.7 && ratio <= 1.3, "G8 Q: warm reads beside the kernel take "+std::to_string(ratio).substr(0, 5)+" times their time after it ("+
                  secs(m0)+", "+secs(m1)+")");
        }
    }
    std::error_code ec;
    for(const char* n : {"/gl_64.zarr", "/gl_128.zarr", "/gl_w.zarr", "/gl_wp.zarr", "/gl_wq.zarr"}) fs::remove_all(dir+n, ec);
    (void)oP4;
    refuseCases(dir, refuseNames());
    startCases(dir);
    std::printf("%d of %d lost-work checks passed\n", total-failures, total);
    std::fflush(stdout);
    _exit(failures ? 1 : 0);
}
