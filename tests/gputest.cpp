// GPU reads (gpureadzarr.h) against the CPU reader, byte for byte: every data type, codec
// (blosc's, with and without shuffle, bitshuffle and memcpyed chunks; gzip; none), order,
// format, sharding, regions that cut chunks, missing chunks and fill values, batches of regions
// from several arrays in one call, and the arrays other Zarr writers made (tests/test_arrays);
// float16 and bfloat16 also read as float32s; reads after the buffers kept between calls are freed
// and after the context is reset; data that nvCOMP needs more work memory for than it says; and a damaged chunk, which must be reported. Exits 0 with a message when this machine has no
// NVIDIA GPU or driver (after checking that gpuZarrNvcompVersion then gives the same reason). nvCOMP is loaded by
// the first read that needs it; without it (CPPZARR_NVCOMP=0, or none installed) every read here goes through
// the host's decoders and must still match. At its end the test says which nvCOMP the reads used, and fails if
// that is not what CPPZARR_TEST_NVCOMP_VERSION expects ("none", or the start of a version such as 6.1), so
// that a run meant to test nvCOMP cannot pass without it. Usage: gpuTest <scratch folder>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"
#include <zstd.h>
#define ZSTDWORK_NAMESPACE gputest_zstdwork
#include "gpu/zstdwork.h"
#include "bloscblocks.h"
#include "checkedframes.h"
#include "looseframes.h"
#include "framesizes.h"
#ifdef __linux__
    #include <dlfcn.h>
#endif

namespace fs = std::filesystem;
using namespace czcuda;

static const Api* A = nullptr;
static int total = 0, failures = 0;

// (an environment variable set, or removed with an empty value)
static void setEnv(const char* name, const char* value){
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if(*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

static void ck(CUresult r, const char* what){
    if(r){ fprintf(stderr, "%s: %s\n", what, errorText(A, r).c_str()); exit(2); }
}

// The region read on the CPU (the reference) and on the GPU, compared; prints a FAIL line
static bool compare(zarr &Z, const std::vector<uint64_t> &start, const std::vector<uint64_t> &end, const bool cOrder,
                    const std::string &label){
    total++;
    const DtypeInfo t = dtypeInfo(Z.get_dtype());
    uint64_t n = 1;
    std::vector<uint64_t> shape;
    for(size_t d = 0; d < start.size(); d++){ shape.push_back(end[d]-start[d]); n *= end[d]-start[d]; }
    const uint64_t bytes = n*t.bytes;
    std::vector<uint8_t> cpu(bytes), gpu(bytes, 0);
    uint8_t fill[16];
    fillValueElement(Z.get_fill_value(), Z.get_dtype(), fill);
    Z.set_chunkInfo(start, end);
    if(parallelReadZarr(Z, cpu.data(), start, end, shape, t.bytes*8, true, false, cOrder, fill)){
        printf("FAIL  %s: the CPU read failed: %s\n", label.c_str(), Z.get_errString().c_str());
        failures++;
        return false;
    }
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, std::max<uint64_t>(bytes, 1)), "cuMemAlloc");
    ck(A->cuMemsetD8Async(d, 0xab, bytes, nullptr), "cuMemsetD8Async");   // (not the fill value: missing chunks must be filled)
    std::vector<GpuRegion> regions{{&Z, start, end, (void*)(uintptr_t)d}};
    std::string err;
    const uint8_t r = gpuReadZarr(regions, cOrder, nullptr, 4, err);
    if(!r){
        ck(A->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    }
    A->cuMemFree(d);
    if(r){
        printf("FAIL  %s: %s\n", label.c_str(), err.c_str());
        failures++;
        return false;
    }
    if(memcmp(cpu.data(), gpu.data(), bytes)){
        uint64_t i = 0;
        while(cpu[i] == gpu[i]) i++;
        printf("FAIL  %s: differs from the CPU read (first at byte %llu: %u vs %u)\n", label.c_str(), (unsigned long long)i, cpu[i], gpu[i]);
        failures++;
        return false;
    }
    return true;
}

// After the device's primary context is reset (as MATLAB's reset(gpuDevice) and cudaDeviceReset
// reset it): the context retained and made current again, and GPU memory filled with 0x5a (n
// allocations of each bytes, 1 GB), which takes the addresses the freed buffers had. unchanged:
// whether every byte of it is still 0x5a (and frees it).
static std::vector<CUdeviceptr> resetAndFill(CUdevice dev, CUcontext &ctx, uint64_t each, int n){
    ck(A->cuDevicePrimaryCtxReset(dev), "cuDevicePrimaryCtxReset");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    std::vector<CUdeviceptr> bufs;
    for(int i = 0; i < n; i++){
        CUdeviceptr p = 0;
        if(A->cuMemAlloc(&p, each)) break;
        ck(A->cuMemsetD8Async(p, 0x5a, each, nullptr), "cuMemsetD8Async");
        bufs.push_back(p);
    }
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    return bufs;
}
static bool unchanged(std::vector<CUdeviceptr> &bufs, uint64_t each){
    bool same = true;
    std::vector<uint8_t> h(each);
    for(CUdeviceptr p : bufs){
        ck(A->cuMemcpyDtoHAsync(h.data(), p, each, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        for(uint8_t b : h) if(b != 0x5a){ same = false; break; }
        A->cuMemFree(p);
    }
    bufs.clear();
    return same;
}

// A float16 or bfloat16 region read as float32s (float16AsFloat32), against the CPU read's values
// widened on the host
static bool compareWidened(zarr &Z, const std::vector<uint64_t> &start, const std::vector<uint64_t> &end, const bool cOrder,
                           const std::string &label){
    total++;
    const DtypeInfo t = dtypeInfo(Z.get_dtype());
    uint64_t n = 1;
    std::vector<uint64_t> shape;
    for(size_t d = 0; d < start.size(); d++){ shape.push_back(end[d]-start[d]); n *= end[d]-start[d]; }
    std::vector<uint16_t> cpu(n);
    uint8_t fill[16];
    fillValueElement(Z.get_fill_value(), Z.get_dtype(), fill);
    Z.set_chunkInfo(start, end);
    if(parallelReadZarr(Z, cpu.data(), start, end, shape, 16, true, false, cOrder, fill)){
        printf("FAIL  %s: the CPU read failed: %s\n", label.c_str(), Z.get_errString().c_str());
        failures++;
        return false;
    }
    std::vector<float> want(n), got(n);
    for(uint64_t i = 0; i < n; i++) want[i] = t.bfloat16 ? bfloat16ToFloat(cpu[i]) : halfToFloat(cpu[i]);
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, std::max<uint64_t>(4*n, 1)), "cuMemAlloc");
    ck(A->cuMemsetD8Async(d, 0xab, 4*n, nullptr), "cuMemsetD8Async");
    std::vector<GpuRegion> regions{{&Z, start, end, (void*)(uintptr_t)d}};
    std::string err;
    const uint8_t r = gpuReadZarr(regions, cOrder, nullptr, 4, err, true);
    if(!r){
        ck(A->cuMemcpyDtoHAsync(got.data(), d, 4*n, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    }
    A->cuMemFree(d);
    if(r){
        printf("FAIL  %s (as float32): %s\n", label.c_str(), err.c_str());
        failures++;
        return false;
    }
    if(memcmp(want.data(), got.data(), 4*n)){
        uint64_t i = 0;
        while(!memcmp(&want[i], &got[i], 4)) i++;
        printf("FAIL  %s (as float32): differs from the CPU read (first at element %llu)\n", label.c_str(), (unsigned long long)i);
        failures++;
        return false;
    }
    return true;
}

// Regions of an array: all of it, one inside a chunk, ones that cut chunks, a random one
static std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>> regionsOf(zarr &Z, std::mt19937 &rng){
    const uint64_t n = Z.get_ndims();
    std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>> out;
    std::vector<uint64_t> zero(n, 0), shape(n), a(n), b(n), c(n), e(n);
    for(uint64_t d = 0; d < n; d++) shape[d] = Z.get_shape(d);
    out.push_back({zero, shape});
    if(n == 0) return out;
    for(uint64_t d = 0; d < n; d++){
        a[d] = std::min<uint64_t>(1, shape[d]-1);
        b[d] = std::max<uint64_t>(a[d]+1, std::min<uint64_t>(shape[d], a[d]+2));
        c[d] = shape[d]/3;
        e[d] = std::max<uint64_t>(c[d]+1, shape[d]-shape[d]/4);
    }
    out.push_back({a, b});
    out.push_back({c, e});
    std::vector<uint64_t> s(n), t(n);
    for(uint64_t d = 0; d < n; d++){
        s[d] = std::uniform_int_distribution<uint64_t>(0, shape[d]-1)(rng);
        t[d] = std::uniform_int_distribution<uint64_t>(s[d]+1, shape[d])(rng);
    }
    out.push_back({s, t});
    return out;
}

static void testArray(const std::string &path, const std::string &label, std::mt19937 &rng){
    zarr Z;
    try{ Z = zarr(path); }
    catch(const std::string &){ return; }   // (arrays cpp-zarr does not read)
    const auto regions = regionsOf(Z, rng);
    const DtypeInfo t = dtypeInfo(Z.get_dtype());
    const bool half = t.kind == 'f' && t.bytes == 2;
    for(size_t i = 0; i < regions.size(); i++)
        for(const bool cOrder : {false, true}){
            const std::string l = label+(cOrder ? " C" : " F")+" region "+std::to_string(i);
            compare(Z, regions[i].first, regions[i].second, cOrder, l);
            if(half) compareWidened(Z, regions[i].first, regions[i].second, cOrder, l);
        }
}

// GPU reads and writes beside a CUDA graph capture (cudaapi.h's CaptureRelaxed, gpucommon.h's checkCallerStream).
// While a stream is captured in global mode, CUDA's default and PyTorch's, the driver refuses other threads
// in the default mode the calls it holds potentially unsafe (cuMemAlloc, cuMemFree, cuEventQuery,
// cuStreamQuery, ...) and invalidates the capture at each refusal; a thread whose own capture is open is
// refused them too. The library's calls run in relaxed mode, so that (1) beside a global capture in another
// thread a read, a write, gpuReleaseBuffers and the read that makes the buffers anew all work, the capture stays
// valid and its graph replays, and the calling thread's own mode is the default again after; (2) beside a capture of a
// blocking stream, a call given the legacy default stream, which CUDA lets nobody use then, fails before it
// queues anything, says so without "its work may still", and leaves the capture valid, while a call given a
// non-blocking stream works; (3) in the capturing thread itself (a thread-local capture, then a global one), a read given the capturing
// stream fails in
// the same way, with out untouched, and a read given another stream works. Each capture holds two memsets,
// one before and one after the calls; its graph is launched afterwards and must set both halves of a buffer.
// They run in a process of their own (gpuTest --capture <dir>, the CTest entry gpucapture), not with the other
// checks: the streams a program has used before the timeout checks change which hardware channel the driver gives
// a slot's stream there (see the note at those checks' setup), and with these checks before them some of the checks
// of the copy on the legacy default stream failed. Their array is the timeout checks' (64 MiB of uint16, zstd).
static void captureChecks(const std::string &dir){
    const std::vector<uint64_t> shape = {256, 256, 512}, zero = {0, 0, 0};
    const uint64_t elems = 256*256*512, bytes = elems*2;
    std::vector<uint16_t> data(elems);
    for(uint64_t i = 0; i < elems; i++) data[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
    const std::string path = dir+"/gpu_capture.zarr";
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        Zw.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(Zw, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
    }
    catch(const std::string &e){ printf("FAIL  the capture checks' array: %s\n", e.c_str()); total++; failures++; return; }
    auto readInto = [&](CUdeviceptr d, CUstream onStream, std::string &err){
        zarr Z(path);
        Z.set_chunkInfo(zero, shape);
        std::vector<GpuRegion> regions{{&Z, zero, shape, (void*)(uintptr_t)d}};
        return gpuReadZarr(regions, false, onStream, 4, err);
    };
    auto right = [&](CUdeviceptr d, CUstream onStream){
        std::vector<uint16_t> back(elems);
        ck(A->cuMemcpyDtoHAsync(back.data(), d, bytes, onStream), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(onStream), "cuStreamSynchronize");
        return back == data;
    };
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
    if(A->cuThreadExchangeStreamCaptureMode && A->cuStreamIsCapturing && A->cuStreamBeginCapture && A->cuStreamEndCapture &&
       A->cuGraphInstantiate && A->cuGraphLaunch && A->cuGraphExecDestroy && A->cuGraphDestroy){
        const size_t half = 4096;
        CUstream capNb = nullptr, capBl = nullptr, user = nullptr;
        ck(A->cuStreamCreate(&capNb, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        ck(A->cuStreamCreate(&capBl, 0), "cuStreamCreate");
        ck(A->cuStreamCreate(&user, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        CUdeviceptr gbuf = 0, src = 0, back = 0, d2 = 0;
        ck(A->cuMemAlloc(&gbuf, 2*half), "cuMemAlloc");
        ck(A->cuMemAlloc(&src, bytes), "cuMemAlloc");
        ck(A->cuMemAlloc(&back, bytes), "cuMemAlloc");
        ck(A->cuMemAlloc(&d2, bytes), "cuMemAlloc");
        ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, user), "cuMemcpyHtoDAsync");
        ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
        // (out set to a pattern, and whether it still holds it)
        auto pattern = [&](CUdeviceptr p){
            ck(A->cuMemsetD8Async(p, 0xab, bytes, user), "cuMemsetD8Async");
            ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
        };
        auto untouched = [&](CUdeviceptr p){
            std::vector<uint8_t> b(bytes);
            ck(A->cuMemcpyDtoHAsync(b.data(), p, bytes, user), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(user), "cuStreamSynchronize");
            for(uint8_t v : b) if(v != 0xab) return false;
            return true;
        };
        // A capture of s in a mode (0 global, 1 thread-local) around body, which runs with the capture open: ""
        // when the capture ended valid and its graph, launched on another stream, set both halves; else why not
        auto capture = [&](CUstream s, int mode, const std::function<void()> &body) -> std::string {
            CUresult r = A->cuStreamBeginCapture(s, mode);
            if(r) return "cuStreamBeginCapture: "+errorText(A, r);
            r = A->cuMemsetD8Async(gbuf, 0x11, half, s);
            body();
            const CUresult r2 = A->cuMemsetD8Async(gbuf+half, 0x22, half, s);
            void* graph = nullptr;
            const CUresult re = A->cuStreamEndCapture(s, &graph);
            if(r || r2 || re){
                if(graph) A->cuGraphDestroy(graph);
                return "the capture did not stay valid (memsets: "+errorText(A, r)+", "+errorText(A, r2)+"; cuStreamEndCapture: "+errorText(A, re)+")";
            }
            void* exec = nullptr;
            std::vector<uint8_t> b(2*half, 9);
            CUresult q = A->cuGraphInstantiate(&exec, graph, 0);
            if(!q) q = A->cuMemsetD8Async(gbuf, 0, 2*half, user);
            if(!q) q = A->cuGraphLaunch(exec, user);
            if(!q) q = A->cuMemcpyDtoHAsync(b.data(), gbuf, 2*half, user);
            if(!q) q = A->cuStreamSynchronize(user);
            if(exec) A->cuGraphExecDestroy(exec);
            A->cuGraphDestroy(graph);
            if(q) return "the graph could not be launched: "+errorText(A, q);
            for(size_t i = 0; i < 2*half; i++) if(b[i] != (i < half ? 0x11 : 0x22)) return "the launched graph did not set its buffer";
            return "";
        };
        auto writeFrom = [&](CUstream onStream, std::string &err) -> uint8_t {
            const std::string wp = dir+"/gpu_capture_w.zarr";
            fs::remove_all(wp, ec);
            uint8_t w = 1;
            try{
                zarr Zw(wp, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
                Zw.write_zarray();
                zarr Z(wp);
                Z.set_chunkInfo(zero, shape);
                w = gpuWriteZarr(Z, (const void*)(uintptr_t)src, zero, shape, shape, {1, 256, 65536}, 16, false, false, true, onStream);
                err = Z.get_errString();
            }
            catch(const std::string &e){ err = e; }
            return w;
        };
        auto wrote = [&](){
            std::string err;
            try{
                zarr Zr(dir+"/gpu_capture_w.zarr");
                Zr.set_chunkInfo(zero, shape);
                std::vector<GpuRegion> regions{{&Zr, zero, shape, (void*)(uintptr_t)back}};
                if(gpuReadZarr(regions, false, user, 4, err)) return false;
            }
            catch(const std::string &){ return false; }
            return right(back, user);
        };
        // (1) a global capture of a non-blocking stream here; in another thread, in the default mode (which the
        // capture binds): a read, a write, gpuReleaseBuffers and a read with the buffers made anew; the thread's
        // mode is the default one (0, global) again after them
        {
            total++;
            pattern(d);
            pattern(d2);
            uint8_t r1 = 1, w1 = 1, r2 = 1;
            std::string e1, ew, e2;
            int modeAfter = -1;
            CUresult modeGot = 0;
            const std::string cap = capture(capNb, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */, [&](){
                std::thread t([&](){
                    r1 = readInto(d, user, e1);
                    w1 = writeFrom(user, ew);
                    gpuReleaseBuffers();
                    r2 = readInto(d2, nullptr, e2);
                    // (asked for by setting it to global, which it should be already)
                    modeAfter = 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */;
                    modeGot = A->cuThreadExchangeStreamCaptureMode(&modeAfter);
                });
                t.join();
            });
            const bool ok = cap.empty() && !r1 && !w1 && !r2 && !modeGot && modeAfter == 0 && right(d, user) && right(d2, user) && wrote();
            if(!ok){ printf("FAIL  beside a global capture in another thread: %s; read: %s; write: %s; read after gpuReleaseBuffers: %s; the thread's mode after: %d (0 expected)\n",
                            cap.empty() ? "the capture is valid" : cap.c_str(), r1 ? e1.c_str() : "ok", w1 ? ew.c_str() : "ok", r2 ? e2.c_str() : "ok", modeAfter); failures++; }
            else printf("ok    beside a global capture in another thread: a read, a write, gpuReleaseBuffers and the next read work; the capture is valid and its graph replays\n");
        }
        // (2) a global capture of a blocking stream here; in another thread, a read given a non-blocking stream
        // works, and a read and a write given the legacy default stream fail before they queue anything
        {
            total++;
            pattern(d);
            pattern(d2);
            uint8_t r1 = 0, w1 = 0, r2 = 1;
            std::string e1, ew, e2;
            const std::string cap = capture(capBl, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */, [&](){
                std::thread t([&](){
                    r1 = readInto(d, nullptr, e1);
                    w1 = writeFrom(nullptr, ew);
                    r2 = readInto(d2, user, e2);
                });
                t.join();
            });
            auto refused = [&](uint8_t r, const std::string &e){
                return r && isGpuText(e) && !saysWorkMayRun(e) && e.find("was given the legacy default stream") != std::string::npos;
            };
            const bool ok = cap.empty() && refused(r1, e1) && refused(w1, ew) && !r2 && untouched(d) && right(d2, user);
            if(!ok){ printf("FAIL  beside a capture of a blocking stream: %s; read on the legacy default stream: %s; write on it: %s; read on a non-blocking stream: %s\n",
                            cap.empty() ? "the capture is valid" : cap.c_str(), r1 ? e1.c_str() : "it worked", w1 ? ew.c_str() : "it worked", r2 ? e2.c_str() : "ok"); failures++; }
            else printf("ok    beside a capture of a blocking stream: calls given the legacy default stream fail before queueing (%s...), one given a non-blocking stream works; the capture is valid\n",
                        e1.substr(0, 60).c_str());
        }
        // (3) a capture here, thread-local and then global (CUDA's default, torch.cuda.graph's), and the calls in this
        // thread: a read and a write given the capturing stream fail before they queue anything, a read given another
        // stream works
        for(const int mode : {1 /* CU_STREAM_CAPTURE_MODE_THREAD_LOCAL */, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */}){
            total++;
            const char* modeName = mode ? "thread-local" : "global";
            pattern(d);
            pattern(d2);
            uint8_t r1 = 0, w1 = 0, r2 = 1;
            std::string e1, ew, e2;
            const std::string cap = capture(capNb, mode, [&](){
                r1 = readInto(d, capNb, e1);
                w1 = writeFrom(capNb, ew);
                r2 = readInto(d2, user, e2);
            });
            auto refused = [&](uint8_t r, const std::string &e){
                return r && isGpuText(e) && !saysWorkMayRun(e) && e.find("is being captured into a CUDA graph") != std::string::npos;
            };
            std::string e3;
            const bool ok = cap.empty() && refused(r1, e1) && refused(w1, ew) && !r2 && untouched(d) && right(d2, user) && !readInto(d, capNb, e3) && right(d, capNb);
            if(!ok){ printf("FAIL  in the capturing thread (%s capture): %s; read on the capturing stream: %s; write on it: %s; read on another stream: %s; read on it after the capture: %s\n",
                            modeName, cap.empty() ? "the capture is valid" : cap.c_str(), r1 ? e1.c_str() : "it worked", w1 ? ew.c_str() : "it worked", r2 ? e2.c_str() : "ok", e3.c_str()); failures++; }
            else printf("ok    in the capturing thread (%s capture): calls given the capturing stream fail before queueing (%s...), a read given another stream works; the capture is valid\n",
                        modeName, e1.substr(0, 60).c_str());
        }
        for(CUdeviceptr p : {gbuf, src, back, d2}) A->cuMemFree(p);
    }
    else printf("(the driver lacks the stream capture functions: the capture checks are left out)\n");
    A->cuMemFree(d);
    fs::remove_all(path, ec);
    fs::remove_all(dir+"/gpu_capture_w.zarr", ec);
}

// Chunks whose blosc header the library's own writer does not make (blosc2's 32-byte header, delta, a shuffle by
// another number of bytes than the item size, other versions, a stored chunk with a wrong size): the GPU gives the
// CPU's values, and an error where the CPU gives one. The blocks' bytes are stored as they are after the filters.
static void headerChecks(const std::string &dir){
    typedef std::vector<uint8_t> Bytes;
    const std::vector<uint64_t> shape = {64, 64, 64};
    const uint32_t size = 64*64*64*2, blocksize = 32768;
    Bytes data(size);
    for(uint32_t i = 0; i < size/2; i++){ const uint16_t v = (uint16_t)(700+(i*7)%1023+((i/512)*(i/512))%5); memcpy(&data[2*i], &v, 2); }
    // (header 32: the shuffle's bytes go in the header, 0: the item size; header 16: always the item size)
    auto chunk = [&](const int header, const int version, const int ts, const bool delta, const bool shuffle, const int by){
        Bytes c(header, 0);
        auto put = [&](const size_t at, const uint32_t v){ memcpy(&c[at], &v, 4); };
        c[0] = (uint8_t)version; c[1] = 1; c[3] = (uint8_t)ts;
        c[2] = (uint8_t)(0x10 | (1 << 5) | (header == 32 ? 0x5 : (delta ? 0x8 : 0) | (shuffle ? 0x1 : 0)));   // (lz4, blocks not split)
        put(4, size); put(8, blocksize);
        if(header == 32){
            if(delta) c[16+4] = 3;
            if(shuffle){ c[16+5] = 1; c[24+5] = (uint8_t)by; }
        }
        const uint32_t n = size/blocksize, g = by ? by : ts;
        c.resize(header+4*n);
        for(uint32_t b = 0; b < n; b++){
            put(header+4*b, (uint32_t)c.size());
            const uint8_t* d = data.data()+(size_t)b*blocksize;
            Bytes x(d, d+blocksize);
            if(delta) for(uint32_t i = b ? 0 : ts; i < blocksize; i++) x[i] ^= b ? data[i] : data[i-ts];
            Bytes y = x;
            if(shuffle) for(uint32_t i = 0; i < blocksize/g; i++) for(uint32_t k = 0; k < g; k++) y[k*(blocksize/g)+i] = x[i*g+k];
            const size_t at = c.size();
            c.resize(at+4);
            put(at, blocksize);
            c.insert(c.end(), y.begin(), y.end());
        }
        put(12, (uint32_t)c.size());
        return c;
    };
    // (whether the CPU must read it, 1, or refuse it, 0; -1: either, the GPU as the CPU)
    struct Header { std::string name; Bytes bytes; int reads; };
    std::vector<Header> headers;
    for(const int by : {0, 1, 2, 4, 8}) headers.push_back({"32-byte header, shuffle by "+std::to_string(by), chunk(32, 5, 2, false, true, by), 1});
    headers.push_back({"32-byte header, item size 1, shuffle by 2", chunk(32, 5, 1, false, true, 2), 1});
    for(const int header : {16, 32})
        for(const bool shuffle : {false, true})
            headers.push_back({std::to_string(header)+"-byte header, delta"+(shuffle ? " and a shuffle" : ""), chunk(header, 5, 2, true, shuffle, 0), 1});
    for(const int header : {16, 32})
        for(const int version : {1, 2, 3, 4, 5, 6, 200})
            headers.push_back({std::to_string(header)+"-byte header, version "+std::to_string(version), chunk(header, version, 2, false, true, 0), version > 5 ? 0 : -1});
    for(const int off : {0, -5000, 1000}){
        Bytes c(16, 0);
        const uint32_t cbytes = 16+size+off;
        c[0] = 5; c[1] = 1; c[2] = 0x33; c[3] = 2;
        memcpy(&c[4], &size, 4); memcpy(&c[8], &blocksize, 4); memcpy(&c[12], &cbytes, 4);
        c.insert(c.end(), data.begin(), data.end());
        c.resize(c.size()+std::max(off, 0));
        headers.push_back({"stored as it is, its size off by "+std::to_string(off), c, off ? 0 : 1});
    }
    const std::string path = dir+"/gpu_headers.zarr";
    std::error_code ec;
    fs::remove_all(path, ec);
    zarr Zw(path, shape, 0, 5, "lz4", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
    Zw.write_zarray();
    Zw.set_chunkInfo({0, 0, 0}, shape);
    if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, shape, shape, 16, false, false, false)){
        printf("FAIL  %s: %s\n", path.c_str(), Zw.get_errString().c_str());
        total++; failures++;
        return;
    }
    fs::path file;
    for(const auto &e : fs::directory_iterator(path)) if(e.path().filename().string()[0] != '.') file = e.path();
    const int before = total, failedBefore = failures;
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, size), "cuMemAlloc");
    for(const Header &h : headers){
        total++;
        std::ofstream(file, std::ios::binary | std::ios::trunc).write((const char*)h.bytes.data(), (std::streamsize)h.bytes.size());
        zarr Z(path);
        Z.set_chunkInfo({0, 0, 0}, shape);
        Bytes cpu(size, 0xab), gpu(size, 0xcd);
        const bool cpuReads = !parallelReadZarr(Z, cpu.data(), {0, 0, 0}, shape, shape, 16, true, false, false);
        ck(A->cuMemsetD8Async(d, 0xcd, size, nullptr), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        std::vector<GpuRegion> regions{{&Z, {0, 0, 0}, shape, (void*)(uintptr_t)d}};
        std::string err;
        const bool gpuReads = !gpuReadZarr(regions, false, nullptr, 4, err);
        ck(A->cuMemcpyDtoHAsync(gpu.data(), d, size, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        const bool cpuOk = h.reads < 0 || (cpuReads == (h.reads == 1) && (!cpuReads || cpu == data));
        if(cpuOk && gpuReads == cpuReads && (!cpuReads || gpu == cpu)) continue;
        printf("FAIL  %s: the CPU %s, the GPU %s\n", h.name.c_str(), !cpuReads ? "gives an error" : cpu == data ? "reads it right" : "reads other values",
               !gpuReads ? ("gives an error: "+err).c_str() : gpu == data ? "reads it right" : "reads other values");
        failures++;
    }
    A->cuMemFree(d);
    fs::remove_all(path, ec);
    printf("%d of %d chunks with other blosc headers read on the GPU as on the CPU\n", (total-before)-(failures-failedBefore), total-before);
}

// Blosc chunks whose blocks lie in the file in another order than in the chunk (blosc with several threads writes them so), and
// chunks that are no multiple of their blocks: read right, each compressed stream by nvCOMP, none by the CPU (zlib's by the CPU,
// which compares the checksum its streams end with, but in order and with no shorter block of a split chunk). With damaged
// starts of the blocks: the CPU's values or error, and nothing to nvCOMP
static void blockChecks(const std::string &dir){
    using bloscblocks::Bytes;
    const int before = total, failedBefore = failures;
    const std::string path = dir+"/gpu_blocks.zarr";
    std::error_code ec;
    bloscblocks::Counter counter(A);
    size_t all = 0;
    int bad = 0;
    struct Case { const char* cname; int codec; };
    for(const Case &k : {Case{"zstd", Zstd}, Case{"lz4", LZ4}, Case{"lz4hc", LZ4}, Case{"zlib", Deflate}})
    for(const int shuffle : {0, 1})
    for(const int format : {2, 3})
    for(const std::vector<uint64_t> &shape : {std::vector<uint64_t>{128, 128, 64}, std::vector<uint64_t>{100, 90, 170}}){
        const std::string name = std::string("blosc ")+k.cname+(shuffle ? ", shuffled" : "")+", v"+std::to_string(format)+", "+std::to_string(shape[0])+" x "+std::to_string(shape[1])+" x "+std::to_string(shape[2]);
        const size_t size = shape[0]*shape[1]*shape[2]*2;
        Bytes data(size);
        for(uint32_t i = 0; i < size/2; i++){ const uint16_t v = (uint16_t)(700+(i*7)%1023*(i/20000%2)+((i/512)*(i/512))%5); memcpy(&data[2*i], &v, 2); }
        fs::remove_all(path, ec);
        zarr Zw(path, shape, 0, 1, k.cname, "blosc", (uint64_t)shuffle, format == 3 ? "/" : ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
        if(format == 3) Zw.set_zarr_format(3);
        Zw.write_zarray();
        Zw.set_chunkInfo({0, 0, 0}, shape);
        if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, shape, shape, 16, false, false, false)){
            printf("FAIL  %s: %s\n", name.c_str(), Zw.get_errString().c_str());
            total++; failures++;
            continue;
        }
        fs::path file;
        for(const auto &e : fs::recursive_directory_iterator(path)) if(e.is_regular_file() && e.path().filename().string()[0] != '.' && e.path().filename() != "zarr.json") file = e.path();
        Bytes c;
        { std::ifstream f(file, std::ios::binary); c.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); }
        const size_t n = bloscblocks::count(c), streams = bloscblocks::streams(c);
        total++;
        // (the second shape must leave a shorter last block)
        const bool over = size % bloscblocks::rd(c, 8) != 0;
        if(n < 4 || !streams || (c[2] & 2) || over != (shape[0] == 100)){ printf("FAIL  %s: a chunk of %zu blocks and %zu compressed streams%s is no test\n", name.c_str(), n, streams, over ? ", the last one shorter," : ""); failures++; continue; }
        CUdeviceptr d = 0;
        ck(A->cuMemAlloc(&d, size), "cuMemAlloc");
        // (whole: the data is sound; toGpu: nvCOMP is given every stream)
        const bool zlib = k.codec == Deflate, split = !(c[2] & 0x10) && c[3] > 1;
        auto check = [&](const std::string &what, const Bytes &bytes, const bool whole, const bool toGpu){
            total++;
            std::ofstream(file, std::ios::binary | std::ios::trunc).write((const char*)bytes.data(), (std::streamsize)bytes.size());
            zarr Z(path);
            Z.set_chunkInfo({0, 0, 0}, shape);
            Bytes cpu(size, 0xab), gpu(size, 0xcd);
            const bool cpuReads = !parallelReadZarr(Z, cpu.data(), {0, 0, 0}, shape, shape, 16, true, false, false);
            const size_t n0 = counter.n(), want = toGpu && counter.there(k.codec) ? streams : 0;
            std::vector<GpuRegion> regions{{&Z, {0, 0, 0}, shape, (void*)(uintptr_t)d}};
            std::string err;
            const bool gpuReads = !gpuReadZarr(regions, false, nullptr, 4, err);
            const size_t given = counter.n()-n0;
            ck(A->cuMemcpyDtoHAsync(gpu.data(), d, size, nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            all += given;
            if(given == want && gpuReads == cpuReads && (!cpuReads || gpu == cpu) && (!whole || (cpuReads && cpu == data))) return;
            failures++;
            if(++bad <= 20) printf("FAIL  %s, %s: %zu of %zu streams to nvCOMP; the CPU %s, the GPU %s\n", name.c_str(), what.c_str(), given, want,
                                   !cpuReads ? "gives an error" : cpu == data ? "reads it right" : "reads other values",
                                   !gpuReads ? ("gives an error: "+err).c_str() : gpu == data ? "reads it right" : "reads other values");
        };
        check("as written", c, true, !(zlib && over && split));
        for(const auto &o : bloscblocks::orders(n)) check(o.first, bloscblocks::moved(c, o.second), true, !zlib);
        check("backwards, with gaps", bloscblocks::moved(c, bloscblocks::orders(n)[0].second, 7), true, !zlib);
        for(const auto &v : bloscblocks::damaged(c)) check(v.first, v.second, false, false);
        A->cuMemFree(d);
    }
    fs::remove_all(path, ec);
    printf("%d of %d chunks with their blocks in other places, or damaged, read as on the CPU (%zu streams by nvCOMP)\n", (total-before)-(failures-failedBefore), total-before, all);
}

// Zstd frames that end with a checksum of their content, in Zarr v2, v3 and a v3 shard: decoded on the CPU, which compares it; the same
// without one by nvCOMP. One that does not match is the CPU's error
typedef int (*Compress)(const void* const*, const size_t*, size_t, size_t, void*, size_t, void* const*, size_t*, NvcompOpts, int*, void*);
static Compress compress = nullptr;
static size_t compressed = 0;
static int countCompressed(const void* const* in, const size_t* bytes, size_t largest, size_t n, void* temp, size_t tempBytes, void* const* out, size_t* got,
                           NvcompOpts o, int* status, void* s){
    compressed += n;
    return compress(in, bytes, largest, n, temp, tempBytes, out, got, o, status, s);
}

static void checksumChecks(const std::string &dir){
    const int before = total, failedBefore = failures;
    const std::string path = dir+"/gpu_checked.zarr";
    const std::vector<uint64_t> shape = checkedframes::shape();
    const std::vector<uint16_t> want = checkedframes::values();
    const size_t bytes = 2*want.size();
    bloscblocks::Counter counter(A);
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
    for(const int kind : {0, 1, 2}) for(const int how : {0, 1, 2}){
        // (how 0: no checksum; 1: a checksum; 2: another one)
        total++;
        checkedframes::write(path, kind, how > 0, how == 2);
        zarr Z(path);
        Z.set_chunkInfo({0, 0, 0}, shape);
        std::vector<uint16_t> cpu(want.size()), gpu(want.size());
        const bool cpuReads = !parallelReadZarr(Z, cpu.data(), {0, 0, 0}, shape, shape, 16, true, false, false);
        const size_t n0 = counter.n(), toGpu = !how && counter.there(Zstd) ? 2 : 0;
        std::vector<GpuRegion> regions{{&Z, {0, 0, 0}, shape, (void*)(uintptr_t)d}};
        std::string err;
        const bool gpuReads = !gpuReadZarr(regions, false, nullptr, 2, err);
        const size_t given = counter.n()-n0;
        ck(A->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        const bool good = how < 2;
        if(given == toGpu && cpuReads == good && gpuReads == good && (good ? cpu == want && gpu == want : err.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) != 0)) continue;
        failures++;
        printf("FAIL  plain zstd, %s%s: %zu of %zu streams to nvCOMP; the CPU %s, the GPU %s\n", kind == 0 ? "v2" : kind == 1 ? "v3" : "a v3 shard", how == 2 ? ", another checksum" : how ? ", a checksum" : "", given, toGpu,
               !cpuReads ? "gives an error" : cpu == want ? "reads it right" : "reads other values", !gpuReads ? ("gives an error: "+err).c_str() : gpu == want ? "reads it right" : "reads other values");
    }
    // (and the frames that nvCOMP itself writes go to it when they are read: they carry none)
    NvcompApi &nv = const_cast<Api*>(A)->nv;
    if(nv.compressAsync[Zstd] && nv.decompressAsync[Zstd]) for(const bool blosc : {false, true}){
        total++;
        std::error_code ec;
        fs::remove_all(path, ec);
        zarr Z(path, {32, 32, 32}, 0, 1, "zstd", blosc ? "blosc" : "zstd", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
        Z.write_zarray();
        Z.set_chunkInfo({0, 0, 0}, shape);
        ck(A->cuMemcpyHtoDAsync(d, want.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        compress = nv.compressAsync[Zstd];
        nv.compressAsync[Zstd] = countCompressed;
        compressed = 0;
        const bool wrote = !gpuWriteZarr(Z, (const void*)(uintptr_t)d, {0, 0, 0}, shape, shape, {1, shape[0], shape[0]*shape[1]}, 16, false, false, true, nullptr);
        nv.compressAsync[Zstd] = compress;
        ck(A->cuMemsetD8Async(d, 0, bytes, nullptr), "cuMemsetD8Async");
        const size_t n0 = counter.n();
        std::vector<uint16_t> gpu(want.size());
        std::vector<GpuRegion> regions{{&Z, {0, 0, 0}, shape, (void*)(uintptr_t)d}};
        std::string err;
        const bool gpuReads = wrote && !gpuReadZarr(regions, false, nullptr, 2, err);
        const size_t given = counter.n()-n0;
        ck(A->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        printf("%s written on the GPU: %zu streams by nvCOMP, %zu of them read by it\n", blosc ? "blosc's zstd" : "plain zstd", compressed, given);
        if(gpuReads && gpu == want && compressed && given == compressed) continue;
        failures++;
        printf("FAIL  %s written on the GPU: %s\n", blosc ? "blosc's zstd" : "plain zstd", !wrote ? Z.get_errString().c_str() : !gpuReads ? err.c_str() : gpu != want ? "other values" : "not every stream was read by nvCOMP");
    }
    A->cuMemFree(d);
    std::error_code ec;
    fs::remove_all(path, ec);
    printf("%d of %d reads of zstd frames with and without a checksum of their content as on the CPU\n", (total-before)-(failures-failedBefore), total-before);
}

// Chunks of an odd number of bytes, for each of nvCOMP's codecs, two arrays in a call: every stream goes to nvCOMP, and the values are right
static void oddChecks(const std::string &dir){
    const int before = total, failedBefore = failures;
    const std::vector<uint64_t> zero{0, 0, 0}, shape{66, 62, 58}, chunks{33, 31, 29};
    std::vector<uint8_t> v(shape[0]*shape[1]*shape[2]), gpu(2*v.size());
    std::mt19937 rng(9);
    for(size_t i = 0; i < v.size(); i++) v[i] = (uint8_t)((i/50)%90+(rng()%40 ? 0 : rng()%9));
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, gpu.size()), "cuMemAlloc");
    bloscblocks::Counter counter(A);
    struct Odd { const char *cname, *id; int codec; };
    for(const Odd &k : {Odd{"zstd", "blosc", Zstd}, Odd{"lz4", "blosc", LZ4}, Odd{"zlib", "blosc", Deflate}, Odd{"gzip", "gzip", Gzip}}){
        const std::string path = dir+"/gpu_odd_"+k.cname+".zarr";
        zarr w(path, chunks, 0, 5, k.cname, k.id, 0, ".", "<u1", "0", {}, "F", shape, 2, zero, false, {1, 1, 1});
        w.write_zarray();
        w.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(w, v.data(), zero, shape, shape, 8, false, false, false)){ total++; failures++; printf("FAIL  %s was not written: %s\n", path.c_str(), w.get_errString().c_str()); continue; }
        for(const int arrays : {1, 2}){
            total++;
            zarr z0(path), z1(path);
            std::vector<GpuRegion> g{{&z0, zero, shape, (void*)(uintptr_t)d}};
            if(arrays == 2) g.push_back({&z1, zero, shape, (void*)(uintptr_t)(d+v.size())});
            const size_t n0 = counter.n(), want = counter.there(k.codec) ? (size_t)8*arrays : 0;
            std::string err;
            const bool failed = gpuReadZarr(g, false, nullptr, 2, err) != 0;
            const size_t given = counter.n()-n0;
            ck(A->cuMemcpyDtoHAsync(gpu.data(), d, arrays*v.size(), nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            bool same = !failed;
            for(int a = 0; a < arrays && same; a++) same = !memcmp(&gpu[a*v.size()], v.data(), v.size());
            if(same && given == want) continue;
            failures++;
            printf("FAIL  %s, chunks of an odd number of bytes, %d arrays: %zu of %zu streams to nvCOMP, %s\n", k.cname, arrays, given, want, failed ? err.c_str() : same ? "read right" : "OTHER VALUES");
        }
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    A->cuMemFree(d);
    printf("%d of %d reads of chunks of an odd number of bytes right\n", (total-before)-(failures-failedBefore), total-before);
}

// The memory nvCOMP's zstd decompressor works in. It asks for about 3.2 times the decoded bytes whatever the data, and for data
// of high levels it can need more (many short matches: about 4 times; many small blocks: 6.4 times, the most seen in a writer's ordinary output): given less its kernel stops
// with an error that ends the process's CUDA context (719), so without src/gpu/zstdwork.h's size these reads fail and all after
// them. Read: 8-bit RGB values of 1,024 colors, and two ramps with noise, as plain zstd of levels 19 and 22 and as this
// library's own writer makes them with clevel 9; and steps with noise as plain zstd of level 1 whose writer was told to make small blocks
// (3.3 times: it is not the level that counts); each into new buffers of the library's, buffers of the call's own, a lent block of exactly the bytes needed, and kept
// buffers of a read of about 4/5 of it. Then chunks of 100 bytes, whose one block needs more than their decoded bytes tell. And
// chunks that zstd allows and the reader leaves to the host: two frames, a skippable frame in front or behind, a dictionary of number 0;
// right as well with CPPZARR_GPU_STRICT=1, which refuses only what goes to the host for want of nvCOMP
static void workMemoryChecks(const std::string &dir){
    typedef std::vector<uint8_t> Bytes;
    const int before = total, failedBefore = failures;
    const uint64_t cb = 524544, n = 21;                   // (a chunk's bytes: whole pixels, and whole int16)
    std::mt19937 rng(3);
    Bytes colors(3*1024), rgb(cb*n), ramp(cb*n), slow(cb*n), steps(cb*n);
    for(auto &v : colors) v = (uint8_t)rng();
    for(uint64_t i = 0; i < rgb.size(); i += 3) memcpy(&rgb[i], &colors[3*(rng()%1024)], 3);
    for(uint64_t i = 0; i < ramp.size()/2; i++){ const int16_t v = (int16_t)((i/7)%3000+rng()%8); memcpy(&ramp[2*i], &v, 2); }
    for(uint64_t i = 0; i < slow.size()/2; i++){ const uint16_t v = (uint16_t)((i/16)%30000+rng()%16); memcpy(&slow[2*i], &v, 2); }
    for(uint64_t i = 0; i < steps.size()/2; i++){ const uint16_t v = (uint16_t)((i/3)%30000+rng()%4); memcpy(&steps[2*i], &v, 2); }
    auto plain = [&](const std::string &path, const std::string &dtype, const std::vector<uint64_t> &shape, const std::vector<uint64_t> &chunks, const int level,
                     const std::function<Bytes(uint64_t)> &chunk, const uint64_t count){
        fs::create_directories(path);
        auto list = [](const std::vector<uint64_t> &v){ std::string s; for(auto x : v) s += (s.empty() ? "" : ", ")+std::to_string(x); return "["+s+"]"; };
        std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": "+list(shape)+", \"chunks\": "+list(chunks)+", \"dtype\": \""+dtype+
            "\", \"compressor\": {\"id\": \"zstd\", \"level\": "+std::to_string(level)+"}, \"fill_value\": 0, \"order\": \"F\", \"filters\": null, \"dimension_separator\": \".\"}";
        for(uint64_t c = 0; c < count; c++){
            const Bytes b = chunk(c);
            std::ofstream(path+"/0."+std::to_string(c), std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size());
        }
    };
    CUdeviceptr out = 0, block = 0;
    uint64_t chunkBytes = cb;
    ck(A->cuMemAlloc(&out, cb*n), "cuMemAlloc");
    // the array's first k chunks read, and compared with what was written
    auto read = [&](const std::string &path, const Bytes &data, const uint64_t rows, const uint64_t cols, const uint64_t k, const std::string &label, GpuZarrScratch* s){
        total++;
        zarr Z(path);
        std::vector<GpuRegion> regions{{&Z, {0, 0}, {rows, cols*k}, (void*)(uintptr_t)out}};
        ck(A->cuMemsetD8Async(out, 0xcd, cb*n, nullptr), "cuMemsetD8Async");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        std::string err;
        Bytes got(chunkBytes*k);
        bool ok = !gpuReadZarr(regions, false, nullptr, 4, err, false, s);
        if(ok){
            ck(A->cuMemcpyDtoHAsync(got.data(), out, got.size(), nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            if(memcmp(got.data(), data.data(), got.size())){ ok = false; err = "other values"; }
        }
        if(ok) return true;
        failures++;
        printf("FAIL  %s: %s\n", label.c_str(), err.c_str());
        // (after such an error the GPU does nothing more for this process)
        if(A->cuStreamSynchronize(nullptr)){ printf("The CUDA context has ended: the GPU tests stop\n%d/%d GPU reads matched\n", total-failures, total); fflush(stdout); std::_Exit(1); }
        return false;
    };
    struct Case { const char* name; const Bytes* data; const char* dtype; int level; bool blosc; int target; };
    for(const Case &c : {Case{"steps with noise, zstd 1 in blocks of 1,340 bytes", &steps, "<u2", 1, false, 1340},
                         Case{"RGB of 1,024 colors, zstd 19", &rgb, "|u1", 19, false, 0}, Case{"RGB of 1,024 colors, zstd 22", &rgb, "|u1", 22, false, 0},
                         Case{"RGB of 1,024 colors, written with clevel 9", &rgb, "|u1", 9, true, 0}, Case{"a ramp with noise, zstd 19", &ramp, "<i2", 19, false, 0},
                         Case{"a slow ramp with noise, zstd 19", &slow, "<i2", 19, false, 0},
                         Case{"a ramp with noise, written with clevel 9", &ramp, "<i2", 9, true, 0}}){
        const std::string path = dir+"/gpu_work.zarr";
        std::error_code ec;
        fs::remove_all(path, ec);
        const uint64_t size = c.data == &rgb ? 1 : 2, rows = 48, cols = cb/size/rows;
        const std::vector<uint64_t> shape{rows, cols*n}, chunks{rows, cols};
        if(c.blosc){
            zarr Zw(path, chunks, 0, 9, "zstd", "blosc", 1, ".", c.dtype, "0", {}, "F", shape, 2, {0, 0}, false, {1, 1});
            Zw.write_zarray();
            Zw.set_chunkInfo({0, 0}, shape);
            if(parallelWriteZarr(Zw, (void*)c.data->data(), {0, 0}, shape, shape, 8*size, false, false, false)){
                printf("FAIL  %s: %s\n", c.name, Zw.get_errString().c_str());
                total++; failures++;
                continue;
            }
        }
        else{
            std::vector<Bytes> made(n);
            std::vector<std::thread> team;
            std::atomic<uint64_t> next{0};
            for(int t = 0; t < 4; t++) team.emplace_back([&](){
                for(uint64_t i; (i = next++) < n;){
                    Bytes b(2*ZSTD_compressBound(cb));
                    ZSTD_CCtx* z = ZSTD_createCCtx();
                    ZSTD_CCtx_setParameter(z, ZSTD_c_compressionLevel, c.level);
                    if(c.target) ZSTD_CCtx_setParameter(z, ZSTD_c_targetCBlockSize, c.target);
                    const size_t len = ZSTD_compress2(z, b.data(), b.size(), c.data->data()+i*cb, cb);
                    ZSTD_freeCCtx(z);
                    b.resize(ZSTD_isError(len) ? 0 : len);
                    made[i] = b;
                }
            });
            for(auto &t : team) t.join();
            plain(path, c.dtype, shape, chunks, c.level, [&](const uint64_t i){ return made[i]; }, n);
        }
        const std::string name = c.name;
        gpuReleaseBuffers();
        read(path, *c.data, rows, cols, n, name+", new buffers", nullptr);
        gpuReleaseBuffers();
        read(path, *c.data, rows, cols, 17, name+", 17 of 21 chunks", nullptr);
        read(path, *c.data, rows, cols, n, name+", all after 17 of them", nullptr);
        gpuReleaseBuffers();
        GpuZarrScratch own;
        read(path, *c.data, rows, cols, n, name+", the call's own buffers", &own);
        if(A->cuMemAlloc(&block, own.needed)){ total++; failures++; printf("FAIL  %s: no block of %llu bytes\n", c.name, (unsigned long long)own.needed); continue; }
        GpuZarrScratch lent;
        lent.base = (void*)(uintptr_t)block;
        lent.bytes = own.needed;
        read(path, *c.data, rows, cols, n, name+", a lent block", &lent);
        // (needed is the part's buffers, each rounded up to 4 KiB, and 4 KiB at each end of the block, room to align it in; the read is
        // one part, whose buffers are all in the block at once: used is needed less those 2 x 4 KiB, exactly)
        if(lent.used+2*4096 != own.needed){ total++; failures++; printf("FAIL  %s: used %llu of a block of the %llu bytes needed\n", c.name, (unsigned long long)lent.used, (unsigned long long)own.needed); }
        A->cuMemFree(block);
        fs::remove_all(path, ec);
    }
    // two arrays in one call, one of plain zstd and one of blosc's: their streams go to nvCOMP together, and its memory must hold both
    {
        const uint64_t rows = 48, cols = cb/rows, m = 3;
        const std::vector<uint64_t> shape{rows, cols*m}, chunks{rows, cols};
        const std::string two[] = {dir+"/gpu_work_plain.zarr", dir+"/gpu_work_blosc.zarr"};
        std::error_code ec;
        for(const auto &p : two) fs::remove_all(p, ec);
        plain(two[0], "|u1", shape, chunks, 19, [&](const uint64_t i){
            Bytes b(ZSTD_compressBound(cb));
            b.resize(ZSTD_compress(b.data(), b.size(), rgb.data()+i*cb, cb, 19));
            return b;
        }, m);
        zarr Zw(two[1], chunks, 0, 9, "zstd", "blosc", 1, ".", "|u1", "0", {}, "F", shape, 2, {0, 0}, false, {1, 1});
        Zw.write_zarray();
        Zw.set_chunkInfo({0, 0}, shape);
        std::string err = parallelWriteZarr(Zw, rgb.data(), {0, 0}, shape, shape, 8, false, false, false) ? Zw.get_errString() : "";
        gpuReleaseBuffers();
        std::vector<zarr> Zs(two, two+2);
        std::vector<GpuRegion> regions;
        for(int i = 0; i < 2; i++) regions.push_back({&Zs[i], {0, 0}, shape, (void*)(uintptr_t)(out+i*cb*m)});
        total++;
        Bytes got(2*cb*m);
        if(err.empty() && !gpuReadZarr(regions, false, nullptr, 4, err)){
            ck(A->cuMemcpyDtoHAsync(got.data(), out, got.size(), nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            for(int i = 0; i < 2; i++) if(memcmp(&got[i*cb*m], rgb.data(), cb*m)) err = "other values";
        }
        if(!err.empty()){
            failures++;
            printf("FAIL  two arrays in one call, plain zstd and blosc's: %s\n", err.c_str());
            if(A->cuStreamSynchronize(nullptr)){ printf("The CUDA context has ended: the GPU tests stop\n%d/%d GPU reads matched\n", total-failures, total); fflush(stdout); std::_Exit(1); }
        }
        for(const auto &p : two) fs::remove_all(p, ec);
    }
    {
        const std::string path = dir+"/gpu_work.zarr";
        chunkBytes = 100;
        Bytes text;
        for(int i = 0; i < 400; i++) text.push_back((uint8_t)("the quick brown fox jumps over"[(i*i/7+i%5)%30]));
        plain(path, "|u1", {10, 40}, {10, 10}, 19, [&](const uint64_t i){
            Bytes b(200);
            b.resize(ZSTD_compress(b.data(), b.size(), text.data()+100*i, 100, 19));
            return b;
        }, 4);
        read(path, text, 10, 10, 4, "chunks of 100 bytes", nullptr);
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    const char* const was = getenv("CPPZARR_GPU_STRICT");
    const std::string strictWas = was ? was : "";
    for(const char* kind : {"two frames", "a skippable frame in front", "a skippable frame behind", "a dictionary of number 0"}){
        const std::string path = dir+"/gpu_work.zarr", name = kind;
        chunkBytes = 131072;
        const Bytes skip{0x50, 0x2A, 0x4D, 0x18, 4, 0, 0, 0, 1, 2, 3, 4};
        auto frame = [&](const uint8_t* p, const uint64_t bytes){
            Bytes b(ZSTD_compressBound(bytes));
            b.resize(ZSTD_compress(b.data(), b.size(), p, bytes, 3));
            return b;
        };
        plain(path, "<u2", {64, 1024*4}, {64, 1024}, 3, [&](const uint64_t i){
            const uint8_t* const p = ramp.data()+i*chunkBytes;
            Bytes b = frame(p, name == "two frames" ? chunkBytes/2 : chunkBytes);
            if(name == "two frames"){ const Bytes c = frame(p+chunkBytes/2, chunkBytes/2); b.insert(b.end(), c.begin(), c.end()); }
            else if(name == "a skippable frame in front") b.insert(b.begin(), skip.begin(), skip.end());
            else if(name == "a skippable frame behind") b.insert(b.end(), skip.begin(), skip.end());
            else{
                // (its number, one byte, comes after the window's byte, if there is one)
                const bool single = b[4] & 0x20;
                b[4] |= 1;
                b.insert(b.begin()+(single ? 5 : 6), 0);
            }
            return b;
        }, 4);
        for(const char* strict : {"0", "1"}){
            setEnv("CPPZARR_GPU_STRICT", strict);
            read(path, ramp, 64, 1024, 4, name+", CPPZARR_GPU_STRICT="+strict, nullptr);
        }
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    setEnv("CPPZARR_GPU_STRICT", strictWas.c_str());
    A->cuMemFree(out);
    printf("%d of %d reads right of zstd data that needs much work memory\n", (total-before)-(failures-failedBefore), total-before);
}

// The size src/gpu/zstdwork.h gives for that memory against nvCOMP's own answer for the compressed bytes (its ...GetTempSizeSync,
// which no read calls: it waits for the GPU): the same for the builds in its table, never less for others, for which it says too
// which line of the table fits, if any, and the build to add there. Frames of every
// kind of block, sizes from 100 bytes to 1.5 MB, levels 1 to 22, and of data of 4 to 8 letters, each alone and all in one call
static void workSizeChecks(){
#ifdef __linux__
    std::string version, why;
    if(!gpuZarrNvcompVersion(version, why)) return;
    void* lib = dlopen(A->nvcompPath.c_str(), RTLD_NOW | RTLD_LOCAL);
    typedef int (*Sync)(const void* const*, const size_t*, size_t, size_t, size_t*, size_t, NvcompOpts, int*, void*);
    const Sync sync = lib ? reinterpret_cast<Sync>(dlsym(lib, "nvcompBatchedZstdDecompressGetTempSizeSync")) : nullptr;
    if(!sync){ total++; failures++; printf("FAIL  no nvcompBatchedZstdDecompressGetTempSizeSync in %s\n", A->nvcompPath.c_str()); return; }
    typedef std::vector<uint8_t> Bytes;
    std::mt19937 rng(5);
    std::vector<Bytes> frames;
    std::vector<uint64_t> sizes;
    for(const uint64_t n : {100, 4096, 70000, 131072, 400000, 1500000}) for(int kind = 0; kind < 7; kind++){
        Bytes d(n);
        for(uint64_t i = 0; i < n; i++){
            const int k = kind < 6 ? kind : (int)(i/50000)%6;
            d[i] = k == 0 ? (uint8_t)rng() : k == 1 ? 7 : k == 2 ? (uint8_t)(rng()%12) : k == 3 ? (uint8_t)(i/3) : k == 4 ? (uint8_t)((i & 1) ? (i/700)%4 : rng()%8) :
                   (uint8_t)((i%3 ? d[i-1] : (uint8_t)(rng()%64))*(i%3 ? 37 : 1)+i%3);
        }
        for(const int level : {1, 3, 9, 16, 19, 22}){
            Bytes b(ZSTD_compressBound(n));
            b.resize(ZSTD_compress(b.data(), b.size(), d.data(), n, level));
            frames.push_back(b);
            sizes.push_back(n);
        }
    }
    // (and data of few letters, 512 KiB)
    for(const int letters : {4, 5, 6, 8}) for(int kind = 0; kind < 3; kind++){
        Bytes d(524288);
        for(uint64_t i = 0; i < d.size(); i++) d[i] = (uint8_t)(65+(kind == 0 ? rng()%letters : kind == 1 ? std::min(rng()%letters, rng()%letters) : i < 5000 || rng()%50 == 0 ? rng()%letters : d[i-1-rng()%4]-65));
        for(const int level : {9, 12, 19, 22}){
            Bytes b(ZSTD_compressBound(d.size()));
            b.resize(ZSTD_compress(b.data(), b.size(), d.data(), d.size(), level));
            frames.push_back(b);
            sizes.push_back(d.size());
        }
    }
    const size_t n = frames.size();
    size_t bytes = 0;
    std::vector<uint64_t> at(n), len(n);
    for(size_t i = 0; i < n; i++){ at[i] = bytes; len[i] = frames[i].size(); bytes += (frames[i].size()+15)/16*16; }
    Bytes h(bytes+16*n);
    CUdeviceptr d = 0, st = 0;
    ck(A->cuMemAlloc(&d, h.size()), "cuMemAlloc");
    ck(A->cuMemAlloc(&st, 4*n), "cuMemAlloc");
    for(size_t i = 0; i < n; i++){
        memcpy(&h[at[i]], frames[i].data(), len[i]);
        const uint64_t p = d+at[i];
        memcpy(&h[bytes+8*i], &p, 8); memcpy(&h[bytes+8*(n+i)], &len[i], 8);
    }
    CUstream s = nullptr;
    ck(A->cuStreamCreate(&s, 1), "cuStreamCreate");
    ck(A->cuMemcpyHtoDAsync(d, h.data(), h.size(), s), "cuMemcpyHtoDAsync");
    ck(A->cuStreamSynchronize(s), "cuStreamSynchronize");
    using namespace gputest_zstdwork;
    size_t lines = 0;
    const WorkBytesOf* const table = workBytesTable(lines);
    const uint32_t known = versionTried(A->nv.versionNumber, A->nv.build);
    std::vector<bool> fits(lines, true);
    int wrong = 0;
    Work all;
    for(size_t i = 0; i <= n; i++){
        const bool one = i < n;
        Work w;
        if(one){ addFrame(w, frames[i].data(), frames[i].size(), sizes[i]); addFrame(all, frames[i].data(), frames[i].size(), sizes[i]); }
        const size_t first = one ? i : 0, count = one ? 1 : n;
        size_t asked = 0, total1 = 0, most = 0;
        for(size_t k = first; k < first+count; k++){ total1 += sizes[k]; most = std::max<size_t>(most, sizes[k]); }
        const int r = sync((const void* const*)(uintptr_t)(d+bytes+8*first), (const size_t*)(uintptr_t)(d+bytes+8*(n+first)), count, most, &asked, total1, NvcompOpts{}, (int*)(uintptr_t)st, s);
        const uint64_t mine = workBytes(one ? w : all, known, 0);
        for(size_t k = 0; k < lines; k++) fits[k] = fits[k] && r == 0 && workBytes(one ? w : all, table[k].version, 0) == asked;
        if(r == 0 && (known ? mine == asked : mine >= asked)) continue;
        if(!wrong++) printf("  the first: frame %zu of %zu (%llu bytes): nvCOMP says %zu (status %d), the headers %llu\n", i, n,
                            (unsigned long long)(one ? sizes[i] : 0), asked, r, (unsigned long long)mine);
    }
    total++;
    if(wrong || all.blocks <= n || !all.copied || !all.filled || !all.literalBlocks || !all.sequences){
        failures++;
        printf("FAIL  nvCOMP's work memory by the frames' headers differs from nvCOMP's own answer in %d of %zu cases\n", wrong, n+1);
    }
    else printf("nvCOMP's work memory by the frames' headers %s in %zu cases (nvCOMP %s)\n", known ? "is what nvCOMP says" : "is not less than nvCOMP says", n+1, version.c_str());
    if(!known){
        std::string like;
        for(size_t k = 0; k < lines; k++) if(fits[k]) like += " "+std::to_string(table[k].version);
        printf("NOTE  this build of nvCOMP %s, 0x%016llx, is not in the table of src/gpu/zstdwork.h: its sizes are those of %s\n", version.c_str(),
               (unsigned long long)A->nv.build, like.empty() ? "none of its lines" : ("the lines"+like+" (add it there)").c_str());
    }
    A->cuMemFree(d);
    A->cuMemFree(st);
#endif
}

int main(int argc, char** argv){
    // (gpuTest --capture <dir>: the capture checks only, in a process of their own; see captureChecks)
    const bool captureOnly = argc > 1 && std::string(argv[1]) == "--capture";
    const std::string dir = argc > 1+captureOnly ? argv[1+captureOnly] : ".";
    std::string why;
    if(!gpuReadAvailable(why)){
        // (without a GPU, gpuZarrNvcompVersion gives the same reason)
        std::string version, nvWhy;
        if(gpuZarrNvcompVersion(version, nvWhy) || !version.empty() || nvWhy != why){
            printf("FAIL  gpuZarrNvcompVersion without a GPU: \"%s\" (\"%s\"), where gpuReadAvailable said: %s\n", version.c_str(), nvWhy.c_str(), why.c_str());
            return 1;
        }
        // (and a read fails as a GPU error: CPPZARR_GPU_ERROR_PREFIX)
        {
            zarr Z;
            std::vector<GpuRegion> regions{{&Z, {0}, {1}, (void*)(uintptr_t)0x1000}};
            std::string err;
            if(!gpuReadZarr(regions, true, nullptr, 1, err) || err.rfind(CPPZARR_GPU_ERROR_PREFIX "GPU reads are not available: "+why, 0) != 0){
                printf("FAIL  a GPU read without a GPU: \"%s\", where gpuReadAvailable said: %s\n", err.c_str(), why.c_str());
                return 1;
            }
        }
        printf("GPU tests skipped: %s\n", why.c_str());
        return 0;
    }
    A = api(&why);
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    if(captureOnly){
        captureChecks(dir);
        printf("\n%d/%d GPU capture checks passed\n", total-failures, total);
        return failures ? 1 : 0;
    }
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> byte(0, 255);

    struct Case { const char* name; const char* dtype; uint64_t bits; };
    const Case cases[] = {
        {"uint8", "<u1", 8}, {"int8", "<i1", 8}, {"uint16", "<u2", 16}, {"int16", "<i2", 16},
        {"uint32", "<u4", 32}, {"int32", "<i4", 32}, {"uint64", "<u8", 64}, {"int64", "<i8", 64},
        {"float", "<f4", 32}, {"double", "<f8", 64}, {"bool", "|b1", 8}, {"half", "<f2", 16},
        {"bf16", "bfloat16", 16}, {"cplx64", "<c8", 64}, {"cplx128", "<c16", 128},
    };
    // (shuffle 1: byte shuffle, the default; 0: none; 2: bitshuffle, decoded on the host)
    struct Codec { const char* cname; int shuffle; int clevel; };
    const Codec codecs[] = {{"zstd", 1, 1}, {"zstd", 0, 5}, {"lz4", 1, 5}, {"lz4hc", 1, 5}, {"blosclz", 1, 5},
                            {"zlib", 1, 5}, {"zstd", 2, 1}, {"zstd", 1, 0}, {"gzip", 0, 5}, {"none", 0, 0}};
    const std::vector<uint64_t> shape = {40, 24, 18}, chunks = {16, 16, 16};
    std::vector<std::string> written;
    for(const Case &c : cases){
        std::vector<uint8_t> data(shape[0]*shape[1]*shape[2]*(c.bits/8));
        // (smooth data that compresses, with noise in the low bytes)
        for(size_t i = 0; i < data.size(); i++) data[i] = (i % (c.bits/8)) ? (uint8_t)((i/97) & 0xff) : (uint8_t)byte(rng);
        for(const Codec &k : codecs){
            for(const char* order : {"F", "C"}){
                for(const int fmt : {2, 3}){
                    for(const bool sharded : {false, true}){
                        if(sharded && fmt == 2) continue;
                        const std::string path = dir+"/gpu_"+c.name+"_"+k.cname+std::to_string(k.shuffle)+"_"+std::to_string(k.clevel)+"_"+order+
                                                 (fmt == 3 ? "_v3" : "")+(sharded ? "_sh" : "")+".zarr";
                        std::error_code ec;
                        fs::remove_all(path, ec);
                        try{
                            // (the full constructor: it takes blosc's shuffle)
                            zarr Zw(path, sharded ? std::vector<uint64_t>{32, 16, 18} : chunks, 0, (uint64_t)k.clevel, k.cname, "blosc",
                                    (uint64_t)k.shuffle, ".", c.dtype, "0", {}, order, shape, 2, {0, 0, 0}, sharded,
                                    sharded ? std::vector<uint64_t>{16, 8, 9} : std::vector<uint64_t>{1, 1, 1});
                            if(fmt == 3) Zw.set_zarr_format(3);
                            Zw.set_order(order);
                            Zw.set_dimension_separator(fmt == 3 ? "/" : ".");
                            if(std::string(c.dtype) == "<u2") Zw.set_fill_value(7);
                            Zw.write_zarray();
                            Zw.set_chunkInfo({0, 0, 0}, shape);
                            if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, shape, shape, c.bits, false, false, false))
                                throw std::string("write: ")+Zw.get_errString();
                        }
                        catch(const std::string &e){
                            printf("FAIL  %s: %s\n", path.c_str(), e.c_str());
                            failures++;
                            continue;
                        }
                        written.push_back(path);
                    }
                }
            }
        }
    }
    printf("%zu arrays written\n", written.size());
    for(const auto &p : written){
        const std::string label = fs::path(p).filename().string();
        testArray(p, label, rng);
    }
    printf("%d of %d written-array regions read the same on the GPU\n", total-failures, total);
    // shards whose chunks of noise blosc stored as they were, between chunks it compressed: the
    // stored chunks (and the compressed streams) start at any byte of the shard
    int before = total, failedBefore = failures;
    for(const Case &c : cases){
        if(c.bits < 16) continue;
        const uint64_t ts = c.bits/8;
        std::vector<uint8_t> data(shape[0]*shape[1]*shape[2]*ts);
        for(uint64_t z = 0; z < shape[2]; z++)
            for(uint64_t y = 0; y < shape[1]; y++)
                for(uint64_t x = 0; x < shape[0]; x++){
                    const uint64_t i = (x+shape[0]*(y+shape[1]*z))*ts;
                    const bool noise = (x/16+y/8+z/9) % 2 == 0;
                    for(uint64_t j = 0; j < ts; j++) data[i+j] = (noise || !j) ? (uint8_t)byte(rng) : (uint8_t)((i/97) & 0xff);
                }
        for(const Codec &k : {Codec{"lz4", 1, 5}, Codec{"lz4", 0, 5}, Codec{"zstd", 0, 5}, Codec{"zlib", 1, 5}}){
            for(const char* order : {"F", "C"}){
                const std::string path = dir+"/gpu_mixed_"+c.name+"_"+k.cname+std::to_string(k.shuffle)+"_"+order+".zarr";
                std::error_code ec;
                fs::remove_all(path, ec);
                try{
                    zarr Zw(path, {32, 16, 18}, 0, (uint64_t)k.clevel, k.cname, "blosc", (uint64_t)k.shuffle, "/", c.dtype, "0", {},
                            order, shape, 3, {0, 0, 0}, true, {16, 8, 9});
                    Zw.write_zarray();
                    Zw.set_chunkInfo({0, 0, 0}, shape);
                    if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, shape, shape, c.bits, false, false, false))
                        throw std::string("write: ")+Zw.get_errString();
                }
                catch(const std::string &e){
                    printf("FAIL  %s: %s\n", path.c_str(), e.c_str());
                    failures++;
                    continue;
                }
                testArray(path, fs::path(path).filename().string(), rng);
            }
        }
    }
    printf("%d of %d regions of shards with stored chunks at any byte read the same on the GPU\n",
           (total-before)-(failures-failedBefore), total-before);
    // missing chunks (some chunk files removed), with fill values 7 (uint16) and 0
    before = total;
    failedBefore = failures;
    for(const auto &p : written){
        if(p.find("_uint16_zstd1_1") == std::string::npos && p.find("_float_lz41_5") == std::string::npos) continue;
        std::vector<fs::path> files;
        for(const auto &e : fs::recursive_directory_iterator(p)){
            const std::string f = e.path().filename().string();
            if(e.is_regular_file() && f != ".zarray" && f != "zarr.json" && f != ".zattrs") files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        for(size_t i = 0; i < files.size(); i += 3) fs::remove(files[i]);
        testArray(p, fs::path(p).filename().string()+" (missing chunks)", rng);
    }
    printf("%d of %d regions with missing chunks read the same on the GPU\n", (total-before)-(failures-failedBefore), total-before);
    headerChecks(dir);
    blockChecks(dir);
    checksumChecks(dir);
    {
        int reads = 0, wrong = 0;
        size_t onGpu = 0;
        const std::string bad = looseframes::check(A, dir+"/gpu_loose.zarr", reads, wrong, {}, &onGpu);
        total += reads;
        failures += wrong;
        printf("%s%d of %d reads right of zstd frames that do not tell their size, %zu of their %d chunks by nvCOMP%s\n", wrong || !reads ? "FAIL  " : "", reads-wrong, reads, onGpu, 4*reads, bad.c_str());
    }
    oddChecks(dir);
    {
        int reads = 0, wrong = 0;
        size_t unsized = 0;
        const std::string bad = framesizes::check(A, dir+"/gpu_sizes.zarr", {0, -2, -32768}, reads, wrong, unsized);
        total += reads;
        failures += wrong;
        printf("%s%d of %d reads of chunks of the array's size or another as on the CPU (%zu of them by nvCOMP's word)%s\n", wrong || !reads ? "FAIL  " : "", reads-wrong, reads, unsized, bad.c_str());
    }
    // chunks of 630,000 elements that the GPU gets as one block that is not shuffled (uncompressed, stored in blosc as they are,
    // whole gzip chunks, decoded on the host: blosclz) or as a few such blocks (blosc's zstd at level 9 without a shuffle: blocks of
    // 1 MiB; in Zarr v3, as v2 arrays are always written with byte shuffle): placed in pieces of 65,536 elements, the last one
    // shorter. Then arrays of every type and codec in one call: several groups of such chunks
    std::vector<std::string> batched;
    int made = 0;
    before = total;
    failedBefore = failures;
    const std::vector<Case> pieceCases = {{"uint8", "<u1", 8}, {"uint16", "<u2", 16}, {"beuint16", ">u2", 16}, {"half", "<f2", 16},
                                          {"float", "<f4", 32}, {"double", "<f8", 64}, {"cplx128", "<c16", 128}};
    for(const Case &c : pieceCases){
        const std::vector<uint64_t> big = {130, 100, 80}, ch = {100, 90, 70};
        std::vector<uint8_t> data(big[0]*big[1]*big[2]*(c.bits/8));
        for(size_t i = 0; i < data.size(); i++) data[i] = (i % 3) ? (uint8_t)((i/97) & 0xff) : (uint8_t)byte(rng);
        for(const Codec &k : {Codec{"none", 0, 0}, Codec{"zstd", 0, 0}, Codec{"zstd", 0, 9}, Codec{"gzip", 0, 1}, Codec{"blosclz", 1, 5}}){
            const char* order = k.cname[0] == 'g' ? "C" : "F";
            const std::string path = dir+"/gpu_pieces_"+c.name+"_"+k.cname+std::to_string(k.clevel)+".zarr";
            std::error_code ec;
            fs::remove_all(path, ec);
            // (the other byte order, which is not written: the same bytes, said to be so afterwards)
            const bool other = c.dtype[0] == '>';
            try{
                zarr Zw(path, ch, 0, (uint64_t)k.clevel, k.cname, "blosc", (uint64_t)k.shuffle, ".", other ? "<"+std::string(c.dtype).substr(1) : std::string(c.dtype), "0", {}, order, big, 2,
                        {0, 0, 0}, false, {1, 1, 1});
                if(k.clevel == 9 && !other){
                    Zw.set_zarr_format(3);
                    Zw.set_order(order);
                    Zw.set_dimension_separator("/");
                }
                Zw.write_zarray();
                Zw.set_chunkInfo({0, 0, 0}, big);
                if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, big, big, c.bits, false, false, false))
                    throw std::string("write: ")+Zw.get_errString();
                if(other){
                    std::ifstream in(path+"/.zarray", std::ios::binary);
                    std::string t((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                    in.close();
                    const size_t at = t.find("\"<u2\"");
                    if(at == std::string::npos) throw std::string("no data type in .zarray");
                    t[at+1] = '>';
                    std::ofstream(path+"/.zarray", std::ios::binary) << t;
                }
            }
            catch(const std::string &e){
                printf("FAIL  %s: %s\n", path.c_str(), e.c_str());
                failures++;
                continue;
            }
            testArray(path, fs::path(path).filename().string(), rng);
            if((++made) % 6 == 0) batched.push_back(path);   // (another codec for each type)
            else fs::remove_all(path, ec);
        }
    }
    {
        std::vector<zarr> Zs(batched.begin(), batched.end());
        const std::vector<uint64_t> s = {7, 11, 3}, e = {128, 97, 79}, n = {121, 86, 76};
        std::vector<GpuRegion> regions;
        std::vector<std::vector<uint8_t>> refs;
        for(auto &Z : Zs){
            const DtypeInfo t = dtypeInfo(Z.get_dtype());
            refs.emplace_back(n[0]*n[1]*n[2]*t.bytes);
            Z.set_chunkInfo(s, e);
            if(parallelReadZarr(Z, refs.back().data(), s, e, n, t.bytes*8, true, false, false)) refs.back().clear();
            CUdeviceptr d = 0;
            ck(A->cuMemAlloc(&d, n[0]*n[1]*n[2]*t.bytes), "cuMemAlloc");
            regions.push_back({&Z, s, e, (void*)(uintptr_t)d});
        }
        std::string err;
        total++;
        const bool same = !gpuReadZarr(regions, false, nullptr, 4, err);
        for(size_t i = 0; i < regions.size(); i++){
            const CUdeviceptr d = (CUdeviceptr)(uintptr_t)regions[i].out;
            std::vector<uint8_t> got(refs[i].size());
            if(same){
                ck(A->cuMemcpyDtoHAsync(got.data(), d, got.size(), nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                if(got.empty() || got != refs[i]) err += " "+fs::path(batched[i]).filename().string()+" differs";
            }
            A->cuMemFree(d);
        }
        if(!same || !err.empty()){ printf("FAIL  a batch of %zu arrays of chunks placed in pieces: %s\n", regions.size(), err.c_str()); failures++; }
        std::error_code ec;
        for(const auto &p : batched) fs::remove_all(p, ec);
    }
    printf("%d of %d regions of chunks placed in pieces read the same on the GPU\n", (total-before)-(failures-failedBefore), total-before);
    // a batch: regions of several arrays (different data types and codecs) in one call
    {
        before = total;
        std::vector<zarr> Zs;
        std::vector<std::string> picks;
        for(const auto &p : written) if(p.find("_C_v3") != std::string::npos && p.find("zstd1_1") != std::string::npos) picks.push_back(p);
        Zs.reserve(picks.size());
        for(const auto &p : picks) Zs.emplace_back(p);
        std::vector<GpuRegion> regions;
        std::vector<CUdeviceptr> outs;
        std::vector<std::vector<uint8_t>> refs;
        for(auto &Z : Zs){
            const std::vector<uint64_t> s = {3, 2, 1}, e = {37, 23, 17};
            const DtypeInfo t = dtypeInfo(Z.get_dtype());
            const uint64_t bytes = 34*21*16*t.bytes;
            refs.emplace_back(bytes);
            uint8_t fill[16];
            fillValueElement(Z.get_fill_value(), Z.get_dtype(), fill);
            Z.set_chunkInfo(s, e);
            parallelReadZarr(Z, refs.back().data(), s, e, {34, 21, 16}, t.bytes*8, true, false, true, fill);
            CUdeviceptr d;
            ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
            outs.push_back(d);
            regions.push_back({&Z, s, e, (void*)(uintptr_t)d});
        }
        std::string err;
        total++;
        if(gpuReadZarr(regions, true, nullptr, 8, err)){
            printf("FAIL  batch of %zu arrays: %s\n", regions.size(), err.c_str());
            failures++;
        }
        else{
            for(size_t i = 0; i < outs.size(); i++){
                std::vector<uint8_t> got(refs[i].size());
                ck(A->cuMemcpyDtoHAsync(got.data(), outs[i], got.size(), nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                if(got != refs[i]){ printf("FAIL  batch: %s differs\n", picks[i].c_str()); failures++; break; }
            }
        }
        for(auto d : outs) A->cuMemFree(d);
        printf("batch of %zu regions from %zu arrays in one call\n", regions.size(), picks.size());
    }
    // The buffers kept between reads freed (gpuReleaseBuffers), and the context reset (as MATLAB's
    // reset(gpuDevice) resets it): the reads after make new kernels and buffers, and write nothing
    // into memory allocated after the reset
    {
        before = total;
        failedBefore = failures;
        const std::string big = dir+"/gpu_reset_big.zarr";
        const std::vector<uint64_t> bs = {256, 256, 128};
        std::error_code ec;
        fs::remove_all(big, ec);
        try{
            zarr Zw(big, {128, 128, 64}, 0, 1, "zstd", "blosc", 1, "/", "<u2", "0", {}, "C", bs, 3, {0, 0, 0}, true, {32, 32, 32});
            Zw.write_zarray();
            std::vector<uint16_t> data(bs[0]*bs[1]*bs[2]);
            for(size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)((i/7) % 3000+(uint16_t)byte(rng) % 4);
            Zw.set_chunkInfo({0, 0, 0}, bs);
            if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, bs, bs, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
        }
        catch(const std::string &e){ printf("FAIL  %s: %s\n", big.c_str(), e.c_str()); failures++; }
        auto reads = [&](const std::string &label){
            for(const std::string name : {"gpu_uint16_zstd1_1_C_v3_sh.zarr", "gpu_double_lz41_5_F.zarr", "gpu_int32_gzip0_5_C_v3.zarr"}){
                zarr Z(dir+"/"+name);
                compare(Z, {0, 0, 0}, {40, 24, 18}, true, label+" "+name);
                compare(Z, {3, 2, 1}, {37, 23, 17}, false, label+" "+name+" region");
            }
            zarr Zb(big);
            compare(Zb, {0, 0, 0}, bs, true, label+" big");
            compare(Zb, {10, 20, 5}, {250, 200, 120}, false, label+" big region");
        };
        reads("before freeing the buffers:");
        gpuReleaseBuffers();
        gpuReleaseBuffers();
        reads("after freeing the buffers:");
        if(A->cuDevicePrimaryCtxReset){
            const uint64_t each = (uint64_t)64 << 20;
            std::vector<CUdeviceptr> fill = resetAndFill(dev, ctx, each, 16);
            if(fill.size() < 16) printf("(only %zu of 16 allocations of 64 MiB after the reset)\n", fill.size());
            reads("after a reset:");
            total++;
            if(!unchanged(fill, each)){ printf("FAIL  after a reset: a read wrote into memory allocated after it\n"); failures++; }
            gpuReleaseBuffers();
            reads("after a reset and freeing the buffers:");
            // and a second reset, the first one's new kernels and buffers found stale in turn
            fill = resetAndFill(dev, ctx, each, 16);
            reads("after a second reset:");
            total++;
            if(!unchanged(fill, each)){ printf("FAIL  after a second reset: a read wrote into memory allocated after it\n"); failures++; }
        }
        else printf("(no cuDevicePrimaryCtxReset: the reset case is left out)\n");
        fs::remove_all(big, ec);
        printf("%d of %d reads around freeing the buffers and resets matched\n", (total-before)-(failures-failedBefore), total-before);
    }
    // Too little free GPU memory (the device filled with allocations that leave so much of it free; a 64 MiB array
    // read in parts of 16 MB, which a read short of memory cuts down to 1 MB): with 0.6 and 0.3 of what a read takes at
    // ease, and with 1.5 times the least free memory a read was found to work with (by halving: a fixed share of what
    // it takes at ease left too little margin over its smallest part's need, which differs between GPUs and nvCOMP
    // versions), it works, one part at a time and in smaller parts, and gives the data; with next to none it works
    // where a chunk has room (64 KiB); where none has (4 MiB) it is decompressed on the CPU, or, with that switched off, fails
    // as a GPU error that says what it needs and what is free, with no GPU work left running, and keeps no GPU buffer;
    // the next read is right; a read with a write's buffers kept and next to nothing free frees them and works; a
    // write with 0.6 of what it takes at ease works and reads back, and with next to none fails as the read does.
    // (Without nvCOMP a call's smallest part can fit in next to nothing: it may then work, and must give the data.)
    {
        before = total;
        failedBefore = failures;
        // (path2: the same in chunks of 4 MiB, one of which has no room in the 2 MiB and less left free; path's of 64 KiB have)
        const std::string path = dir+"/gpu_memory.zarr", path2 = dir+"/gpu_memory_big.zarr", wpath = dir+"/gpu_memory_w.zarr";
        const std::vector<uint64_t> shape = {512, 256, 256}, zero = {0, 0, 0};
        const uint64_t elems = 512*256*256, bytes = elems*2;
        std::vector<uint16_t> data(elems), back(elems);
        for(uint64_t i = 0; i < elems; i++) data[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
        std::error_code ec;
        fs::remove_all(path, ec);
        try{
            zarr Zw(path, {128, 128, 64}, 0, 1, "zstd", "blosc", 1, "/", "<u2", "0", {}, "C", shape, 3, {0, 0, 0}, true, {32, 32, 32});
            Zw.write_zarray();
            Zw.set_chunkInfo(zero, shape);
            if(parallelWriteZarr(Zw, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
            fs::remove_all(path2, ec);
            zarr Zb(path2, {128, 128, 128}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "C", shape, 2, {0, 0, 0}, false, {1, 1, 1});
            Zb.write_zarray();
            Zb.set_chunkInfo(zero, shape);
            if(parallelWriteZarr(Zb, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zb.get_errString();
        }
        catch(const std::string &e){ printf("FAIL  %s: %s\n", path.c_str(), e.c_str()); failures++; }
        const char* oldPart = std::getenv("CPPZARR_GPU_PART_MB");
        const char* oldMax = std::getenv("CPPZARR_GPU_PART_MAX_MB");
        const char* oldWrite = std::getenv("CPPZARR_GPU_WRITE_PART_MB");
        const std::string savedPart = oldPart ? oldPart : "", savedMax = oldMax ? oldMax : "", savedWrite = oldWrite ? oldWrite : "";
        setEnv("CPPZARR_GPU_PART_MB", "4");
        setEnv("CPPZARR_GPU_PART_MAX_MB", "16");
        setEnv("CPPZARR_GPU_WRITE_PART_MB", "16");
        CUdeviceptr d = 0, src = 0;
        ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
        ck(A->cuMemAlloc(&src, bytes), "cuMemAlloc");
        ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        auto freeNow = [&](){
            size_t f = 0, t = 0;
            ck(A->cuMemGetInfo(&f, &t), "cuMemGetInfo");
            return (uint64_t)f;
        };
        // (one block more: false when the card has no more to give, code 2; any other error ends the test)
        auto takes = [&](std::vector<CUdeviceptr> &blocks, const uint64_t step){
            CUdeviceptr p = 0;
            const CUresult e = A->cuMemAlloc(&p, step);
            if(e && e != 2) ck(e, "cuMemAlloc");
            if(!e) blocks.push_back(p);
            return !e;
        };
        // (allocations that leave about target bytes of the device free: blocks from 1 GiB down to 1 MiB)
        auto fillTo = [&](const uint64_t target){
            std::vector<CUdeviceptr> blocks;
            for(uint64_t step = uint64_t(1) << 30; step >= (uint64_t(1) << 20); ){
                if(freeNow() < target+step || !takes(blocks, step)) step /= 2;
            }
            return blocks;
        };
        // (and then to less than most, by pages of 2 MiB and at last by small blocks: how much stays free after a fill is not the same on every card. A row that
        // finds more is not judged, and counted and named at the end)
        auto below = [&](std::vector<CUdeviceptr> &blocks, const uint64_t most){
            for(const uint64_t step : {uint64_t(2) << 20, uint64_t(64) << 10}){
                while(freeNow() >= most && takes(blocks, step)){}
            }
            return freeNow();
        };
        // (exactly this many pages of 2 MiB: taken first, then all else until the driver gives nothing more, then given back. The free memory that the driver tells is
        // no measure for so little: some of it may be memory that it does not give)
        auto onlyPages = [&](const int pages){
            std::vector<CUdeviceptr> own, blocks;
            while((int)own.size() < pages && takes(own, uint64_t(2) << 20)){}
            for(uint64_t step = uint64_t(1) << 30; step >= (uint64_t(64) << 10); ) if(!takes(blocks, step)) step /= 2;
            for(CUdeviceptr p : own) ck(A->cuMemFree(p), "cuMemFree");
            return blocks;
        };
        std::vector<std::string> notJudged;
        auto leaveOut = [&](const std::string &row, const uint64_t stays){
            total--;
            notJudged.push_back(row+": "+std::to_string(stays >> 20)+" MiB stay free on this card");
            printf("note  not judged: %s\n", notJudged.back().c_str());
        };
        auto unfill = [&](std::vector<CUdeviceptr> &blocks){
            for(CUdeviceptr p : blocks) A->cuMemFree(p);
            blocks.clear();
        };
        auto read = [&](std::string &err, const bool big = false){
            ck(A->cuMemsetD8Async(d, 0xab, bytes, nullptr), "cuMemsetD8Async");
            zarr Z(big ? path2 : path);
            Z.set_chunkInfo(zero, shape);
            std::vector<GpuRegion> regions{{&Z, zero, shape, (void*)(uintptr_t)d}};
            return gpuReadZarr(regions, false, nullptr, 4, err);
        };
        auto right = [&](){
            ck(A->cuMemcpyDtoHAsync(back.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            return back == data;
        };
        auto write = [&](std::string &err){
            fs::remove_all(wpath, ec);
            try{
                zarr Zw(wpath, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "C", shape, 2, {0, 0, 0}, false, {1, 1, 1});
                Zw.write_zarray();
                zarr Z(wpath);
                Z.set_chunkInfo(zero, shape);
                const uint8_t w = gpuWriteZarr(Z, (const void*)(uintptr_t)src, zero, shape, shape, {1, 512, 512*256}, 16, false, false, true, nullptr);
                err = Z.get_errString();
                return w;
            }
            catch(const std::string &e){ err = e; return (uint8_t)1; }
        };
        auto wroteRight = [&](){
            zarr Z(wpath);
            Z.set_chunkInfo(zero, shape);
            std::vector<uint16_t> got(elems);
            return !parallelReadZarr(Z, got.data(), zero, shape, shape, 16, true, false, false) && got == data;
        };
        // (the GPU buffers the context's slots hold, and those waiting to be freed)
        auto held = [&](){
            Ctx &cx = context(A, ctx);
            std::lock_guard<std::mutex> g(cx.m);
            size_t n = cx.laterDev.size();
            for(auto &sl : cx.slots) n += sl->compBytes+sl->decBytes+sl->workBytes+sl->tempBytes;
            for(auto &sl : cx.writeSlots) n += sl->dinBytes+sl->uncBytes+sl->compBytes+sl->workBytes+sl->tempBytes+sl->dopsBytes+sl->packedBytes;
            return n;
        };
        // (what the error of a call that lacks GPU memory says)
        auto sized = [&](const std::string &err, const char* what){
            return err.rfind(std::string(CPPZARR_GPU_ERROR_PREFIX "Not enough GPU memory for this ")+what+" (", 0) == 0 &&
                   err.find(" MiB more needed, ") != std::string::npos && err.find(" MiB free") != std::string::npos &&
                   err.find("cpp-zarr freed its own kept GPU buffers first") != std::string::npos &&
                   err.find("torch.cuda.empty_cache()") != std::string::npos && err.find("fewer regions") == std::string::npos &&
                   !saysWorkMayRun(err);
        };
        std::string err;
        gpuReleaseBuffers();
        uint64_t f = freeNow();
        total++;
        uint8_t r = read(err);
        const uint64_t needRead = f-freeNow();
        if(r || !right() || !needRead){ printf("FAIL  the memory checks' read at ease: %s\n", r ? err.c_str() : "different data, or no buffers kept"); failures++; }
        gpuReleaseBuffers();
        f = freeNow();
        total++;
        uint8_t w = write(err);
        const uint64_t needWrite = f-freeNow();
        if(w || !wroteRight() || !needWrite){ printf("FAIL  the memory checks' write at ease: %s\n", w ? err.c_str() : "different data, or no buffers kept"); failures++; }
        gpuReleaseBuffers();
        // (whether the calls used nvCOMP: its own memory is what a part cannot do without)
        std::string nvVersion, nvNote;
        const bool withNvcomp = gpuZarrNvcompVersion(nvVersion, nvNote, false);
        // (reads short of GPU memory go on without it, decompressed on the CPU: all of it with them kept off that way too, CPPZARR_GPU_LIMIT=0)
        // (read as the library reads it: empty is on. What it was is set again after the loop)
        const char* const limitSet = std::getenv("CPPZARR_GPU_LIMIT");
        const bool hadLimit = limitSet != nullptr;
        const std::string limitWas = hadLimit ? limitSet : "";
        const bool limitOn = limitWas.empty() || std::atoi(limitWas.c_str());
        // (the streams that the reader gives nvCOMP: those of a whole read at ease, of the small chunks and of the big)
        bloscblocks::Counter counter(A);
        size_t atEase[2] = {0, 0};
        for(const bool big : {false, true}){
            const size_t n0 = counter.n();
            total++;
            r = read(err, big);
            atEase[big] = counter.n()-n0;
            if(r || !right() || (withNvcomp && !atEase[big])){ printf("FAIL  the memory checks' read at ease, %zu streams by nvCOMP: %s\n", atEase[big], r ? err.c_str() : "different data, or none"); failures++; }
            gpuReleaseBuffers();
        }
        for(const bool off : {true, false}){
            if(!off && !limitOn) break;
            setEnv("CPPZARR_GPU_LIMIT", off ? "0" : hadLimit ? "1" : "");
            const char* const where = off ? " (limit off)" : "";
            // (the least free memory a read works with: lo too little, hi enough, halved down to 2 MiB apart)
            uint64_t lo = 0, hi = (uint64_t)((double)needRead*0.3);
            while(hi-lo > (uint64_t(2) << 20)){
                const uint64_t mid = lo+(hi-lo)/2;
                std::vector<CUdeviceptr> blocks = fillTo(mid);
                const bool worked = !read(err);
                const bool fits = worked && right();
                unfill(blocks);
                gpuReleaseBuffers();
                // (a read that worked but gave other data is a failure, not too little memory)
                if(worked && !fits){
                    total++;
                    printf("FAIL  a read with %llu MiB free (it takes %llu MiB at ease) gave different data\n", (unsigned long long)(mid >> 20), (unsigned long long)(needRead >> 20));
                    failures++;
                }
                (fits ? hi : lo) = mid;
            }
            for(const double frac : {0.6, 0.3, 0.0}){
                total++;
                // (0: 1.5 times the least it was found to work with)
                const uint64_t level = frac > 0 ? (uint64_t)((double)needRead*frac) : hi+hi/2;
                std::vector<CUdeviceptr> blocks = fillTo(level);
                const uint64_t fb = freeNow();
                const size_t n0 = counter.n();
                r = read(err);
                // (0.6 and 0.3 of it are room for the read on the GPU: every stream by nvCOMP, whether the CPU's way is on or off)
                const size_t given = counter.n()-n0;
                const bool same = !r && right(), ok = same && (given == atEase[0] || (frac <= 0 && !off));
                unfill(blocks);
                const double share = (double)level/(double)needRead;
                if(!ok){ printf("FAIL  a read with %.2f of the %llu MiB it takes at ease free (%llu MiB; it worked with %llu)%s, %zu of %zu streams by nvCOMP: %s\n", share, (unsigned long long)(needRead >> 20), (unsigned long long)(fb >> 20), (unsigned long long)(hi >> 20), where, given, atEase[0], r ? err.c_str() : same ? "right, but not by nvCOMP alone" : "different data"); failures++; }
                else printf("ok    a read with %.2f of the %llu MiB it takes at ease free (%llu MiB; it worked with %llu)%s gives the data, %zu of %zu streams by nvCOMP\n", share, (unsigned long long)(needRead >> 20), (unsigned long long)(fb >> 20), (unsigned long long)(hi >> 20), where, given, atEase[0]);
                gpuReleaseBuffers();
            }
            for(const bool big : {false, true}){
                total++;
                const char* const what = big ? "a read of 4 MiB chunks" : "a read of 64 KiB chunks";
                // (with no buffers kept, so that the read must make its own)
                std::vector<CUdeviceptr> blocks = fillTo(0);
                ck(A->cuMemFree(blocks.back()), "cuMemFree");
                blocks.pop_back();
                const uint64_t fb = below(blocks, (uint64_t)4 << 20);
                // (what a read without nvCOMP may keep there: its parts are cut to 9 tenths of what is free, down to CPPZARR_GPU_PART_MB/4 = 1 MB;
                // and 4 KiB for the small buffers beside. How much is free after the fill is not the same on every card. 4 MiB or more only where the
                // driver gives none of it, not even 64 KiB: no more allowed for that)
                const uint64_t room = std::min<uint64_t>(fb, uint64_t(4) << 20);
                const size_t mayKeep = (size_t)std::max<uint64_t>(uint64_t(1) << 20, room-room/10)+4096;
                const size_t n0 = counter.n();
                r = read(err, big);
                const size_t h = held(), given = counter.n()-n0;
                const uint64_t fa = freeNow();
                const bool kept = h || fa+(1 << 20) < fb;
                // (what it kept is given back whole, with the rest of the memory still taken)
                bool gaveBack = true;
                if(kept){
                    gpuReleaseBuffers();
                    gaveBack = !held() && freeNow()+(1 << 20) >= fb;
                }
                unfill(blocks);
                const bool fits = fb >= ((uint64_t)4 << 20);
                const bool strict = envOn("CPPZARR_GPU_STRICT");
                // (whatever is free: no other data, and no error where the read may go to the CPU)
                if(fits && (r ? !off && !strict : !right())){ printf("FAIL  %s with %llu MiB free%s: %s\n", what, (unsigned long long)(fb >> 20), where, r ? err.c_str() : "other data"); failures++; }
                else if((big || withNvcomp) && fits) leaveOut(std::string(what)+" with next to nothing free"+where, fb);
                else if((!off && !strict) || (!withNvcomp && (!big || !r))){
                    // (no chunk has room, with the 2 MiB beside the decoded blocks that zstd's have: on the CPU, no stream given to nvCOMP. Without
                    // nvCOMP parts as small as fit take the GPU's own way, and such a read keeps its buffers as any other does: no more of them
                    // than mayKeep, and gpuReleaseBuffers gives them back)
                    const bool ok = !r && right() && (!kept || (!withNvcomp && h && h <= mayKeep && gaveBack)) && !given;
                    printf("%s  %s with %llu MiB free%s: %s, %zu of %zu streams by nvCOMP; %zu bytes of GPU buffers held%s, %llu bytes free before, %llu after\n", ok ? "ok  " : "FAIL", what, (unsigned long long)(fb >> 20), where,
                           r ? err.c_str() : right() ? "the data" : "other data", given, atEase[big], h, !kept ? "" : gaveBack ? " and given back" : " and NOT given back", (unsigned long long)fb, (unsigned long long)fa);
                    failures += !ok;
                }
                else{
                    // (the error says what is missing: for small chunks little more than those 2 MiB)
                    const size_t at = err.find('(');
                    const long more = at == std::string::npos ? 0 : std::atol(err.c_str()+at+1);
                    const bool ok = r && sized(err, "read") && isGpuText(err) && !kept && (big ? more > 4 : more > 2 && more <= 4);
                    printf("%s  %s with %llu MiB free%s: %s; %zu bytes of GPU buffers held, %llu MiB free after\n", ok ? "ok  " : "FAIL", what, (unsigned long long)(fb >> 20), where,
                           r ? ok ? err.substr(0, 110).c_str() : err.c_str() : "it worked", h, (unsigned long long)(fa >> 20));
                    failures += !ok;
                }
                total++;
                r = read(err, big);
                if(r || !right()){ printf("FAIL  the read after it: %s\n", r ? err.c_str() : "different data"); failures++; }
                gpuReleaseBuffers();
                if(big || !withNvcomp) continue;
                // (the other side: two pages for the decoded blocks, one for the small buffers. All on the GPU, where nothing may go to the CPU)
                total++;
                const char* const sw = getenv("CPPZARR_GPU_STRICT");
                const std::string strictWas = sw ? sw : "";
                setEnv("CPPZARR_GPU_STRICT", "1");
                blocks = onlyPages(3);
                const uint64_t there = freeNow();
                const size_t n1 = counter.n();
                r = read(err);
                const size_t took = counter.n()-n1;
                const bool ok = !r && right() && took == atEase[0];
                unfill(blocks);
                setEnv("CPPZARR_GPU_STRICT", strictWas.c_str());
                printf("%s  %s with 3 pages of 2 MiB free%s, strict: %s, %zu of %zu streams by nvCOMP (%.1f MiB free, says the driver)\n", ok ? "ok  " : "FAIL", what, where,
                       r ? err.c_str() : right() ? "the data" : "other data", took, atEase[0], (double)there/(1 << 20));
                failures += !ok;
                gpuReleaseBuffers();
            }
        }
        setEnv("CPPZARR_GPU_LIMIT", limitWas.c_str());
        {
            // (a write's buffers kept, and next to nothing else free: the read frees them, and so has room on the GPU: every stream by nvCOMP)
            total++;
            w = write(err);
            const size_t kept = held();
            std::vector<CUdeviceptr> blocks = fillTo(0);
            ck(A->cuMemFree(blocks.back()), "cuMemFree");
            blocks.pop_back();
            const uint64_t fb = freeNow();
            const size_t n0 = counter.n();
            r = read(err);
            const size_t given = counter.n()-n0;
            const bool ok = !w && !r && right() && given == atEase[0];
            unfill(blocks);
            if(kept < needRead) printf("(the write kept %zu MiB, less than the read takes: its check is left out)\n", kept >> 20);
            else if(!ok){ printf("FAIL  a read with %llu MiB free and %zu MiB of a write's buffers kept, %zu of %zu streams by nvCOMP: %s\n", (unsigned long long)(fb >> 20), kept >> 20, given, atEase[0], r ? err.c_str() : right() ? "the data" : "different data"); failures++; }
            else printf("ok    a read with %llu MiB free and %zu MiB of a write's buffers kept frees them and gives the data, %zu of %zu streams by nvCOMP\n", (unsigned long long)(fb >> 20), kept >> 20, given, atEase[0]);
            gpuReleaseBuffers();
        }
        {
            total++;
            // (strict, where nvCOMP is there: a write that went through host memory for want of GPU memory would not show)
            const char* const sw = getenv("CPPZARR_GPU_STRICT");
            const std::string strictWas = sw ? sw : "";
            if(withNvcomp) setEnv("CPPZARR_GPU_STRICT", "1");
            std::vector<CUdeviceptr> blocks = fillTo((uint64_t)((double)needWrite*0.6));
            uint64_t fb = freeNow();
            w = write(err);
            bool ok = !w && wroteRight();
            unfill(blocks);
            if(!ok){ printf("FAIL  a write with 0.60 of the %llu MiB it takes at ease free (%llu MiB): %s\n", (unsigned long long)(needWrite >> 20), (unsigned long long)(fb >> 20), w ? err.c_str() : "different data"); failures++; }
            else printf("ok    a write with 0.60 of the %llu MiB it takes at ease free (%llu MiB) writes the data\n", (unsigned long long)(needWrite >> 20), (unsigned long long)(fb >> 20));
            gpuReleaseBuffers();
            total++;
            blocks = fillTo(0);
            ck(A->cuMemFree(blocks.back()), "cuMemFree");
            blocks.pop_back();
            fb = freeNow();
            w = write(err);
            const size_t h = held();
            std::string err2;
            setEnv("CPPZARR_GPU_STRICT", "");
            const uint8_t w2 = write(err2);
            const size_t h2 = held();
            const bool right2 = !w2 && wroteRight();
            setEnv("CPPZARR_GPU_STRICT", strictWas.c_str());
            unfill(blocks);
            total++;
            if(!right2 || (withNvcomp && h2)){ printf("FAIL  the same write without CPPZARR_GPU_STRICT: %s; %zu bytes of GPU buffers held\n", w2 ? err2.c_str() : right2 ? "right" : "different data", h2); failures++; }
            else printf("ok    the same write without CPPZARR_GPU_STRICT goes through host memory and writes the data\n");
            if(!w && !withNvcomp && wroteRight()) printf("ok    a write with %llu MiB free writes the data (without nvCOMP)\n", (unsigned long long)(fb >> 20));
            else if(!w || !sized(err, "write") || h){ printf("FAIL  a write with %llu MiB free: %s; %zu bytes of GPU buffers held\n", (unsigned long long)(fb >> 20), w ? err.c_str() : "it worked", h); failures++; }
            else printf("ok    a write with %llu MiB free fails with its sizes and keeps no GPU buffer\n", (unsigned long long)(fb >> 20));
            total++;
            w = write(err);
            if(w || !wroteRight()){ printf("FAIL  the write after it: %s\n", w ? err.c_str() : "different data"); failures++; }
            gpuReleaseBuffers();
        }
        setEnv("CPPZARR_GPU_PART_MB", savedPart.c_str());
        setEnv("CPPZARR_GPU_PART_MAX_MB", savedMax.c_str());
        setEnv("CPPZARR_GPU_WRITE_PART_MB", savedWrite.c_str());
        A->cuMemFree(d);
        A->cuMemFree(src);
        fs::remove_all(path, ec);
        fs::remove_all(path2, ec);
        fs::remove_all(wpath, ec);
        printf("%d of %d checks with too little GPU memory passed\n", (total-before)-(failures-failedBefore), total-before);
        if(!notJudged.empty()) printf("%zu not judged, since the card could not be filled so far:\n", notJudged.size());
        for(const std::string &row : notJudged) printf("  %s\n", row.c_str());
    }
    // damaged chunks: the GPU read fails where the CPU read does (a compressed stream that
    // cannot be decoded), and reads what the CPU does where neither can tell (a chunk blosc
    // stored as it was, with no checksum to check)
    {
        int errors = 0;
        for(const char* pick : {"gpu_uint16_zstd1_1_C_v3.zarr", "gpu_float_lz41_5_F.zarr", "gpu_uint16_zstd0_5_C_v3.zarr", "gpu_int32_zlib1_5_C_v3_sh.zarr"}){
            total++;
            std::string p;
            for(const auto &w : written) if(fs::path(w).filename() == pick) p = w;
            if(p.empty()){ printf("FAIL  no array %s to damage\n", pick); failures++; continue; }
            std::vector<fs::path> files;
            for(const auto &e : fs::recursive_directory_iterator(p))
                if(e.is_regular_file() && e.path().filename() != "zarr.json" && e.path().filename() != ".zarray") files.push_back(e.path());
            std::sort(files.begin(), files.end());
            {
                // (the bytes after the blosc header and block starts overwritten)
                const uint64_t size = fs::file_size(files[0]);
                std::fstream f(files[0], std::ios::in | std::ios::out | std::ios::binary);
                f.seekp(48);
                const std::vector<char> junk(size > 64 ? size-64 : 0, (char)0xff);
                f.write(junk.data(), (std::streamsize)junk.size());
            }
            zarr Z(p);
            const DtypeInfo dt = dtypeInfo(Z.get_dtype());
            std::vector<uint64_t> s = {0, 0, 0}, e = {40, 24, 18};
            const uint64_t bytes = 40*24*18*dt.bytes;
            std::vector<uint8_t> cpu(bytes), gpu(bytes);
            Z.set_chunkInfo(s, e);
            const bool cpuFailed = parallelReadZarr(Z, cpu.data(), s, e, e, dt.bytes*8, true, false, true) != 0;
            CUdeviceptr d;
            ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
            std::vector<GpuRegion> regions{{&Z, s, e, (void*)(uintptr_t)d}};
            std::string err;
            const bool gpuFailed = gpuReadZarr(regions, true, nullptr, 4, err) != 0;
            if(!gpuFailed){
                ck(A->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            }
            A->cuMemFree(d);
            if(cpuFailed != gpuFailed || (!cpuFailed && cpu != gpu)){
                printf("FAIL  damaged %s: the CPU read %s, the GPU read %s\n", pick, cpuFailed ? "failed" : "worked",
                       gpuFailed ? ("failed: "+err).c_str() : (cpu == gpu ? "worked, the same" : "worked, differently"));
                failures++;
            }
            if(gpuFailed){ errors++; printf("damaged %s: %s\n", pick, err.c_str()); }
            // (damaged data is no failure of the GPU path: its error does not start with CPPZARR_GPU_ERROR_PREFIX)
            if(gpuFailed && isGpuText(err)){ printf("FAIL  damaged %s: reported as a GPU error: %s\n", pick, err.c_str()); failures++; }
        }
        total++;
        if(!errors){ printf("FAIL  no damaged chunk gave an error\n"); failures++; }
    }
    // arrays other Zarr writers made
#ifdef CPPZARR_TEST_ARRAYS
    before = total;
    failedBefore = failures;
    if(fs::exists(CPPZARR_TEST_ARRAYS)){
        for(const auto &e : fs::directory_iterator(CPPZARR_TEST_ARRAYS))
            if(e.is_directory() && e.path().extension() == ".zarr") testArray(e.path().string(), e.path().filename().string(), rng);
    }
    printf("%d of %d regions of test arrays from other writers read the same on the GPU\n", (total-before)-(failures-failedBefore), total-before);
#endif
    // CPPZARR_GPU_TIMEOUT times the read's own GPU work only: a read on a stream where a kernel spins for 4 s
    // first, with a limit of 1 s, reads the array; a read with a limit of 1 us fails saying that its work may still
    // write into out (its buffers set aside), and the next read is right
    {
        const int before = total, failedBefore = failures;
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry cz_test_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        CUstream st = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx (spin)");
        ck(A->cuModuleGetFunction(&spin, mod, "cz_test_spin"), "cuModuleGetFunction (spin)");
        ck(A->cuStreamCreate(&st, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        // (a zstd array of 64 MiB: uint16 256 x 256 x 512, 64^3 chunks, smooth with noise in the low bits)
        const std::vector<uint64_t> shape = {256, 256, 512}, zero = {0, 0, 0};
        const uint64_t elems = 256*256*512, bytes = elems*2;
        std::vector<uint16_t> data(elems);
        for(uint64_t i = 0; i < elems; i++) data[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
        const std::string path = dir+"/gpu_timeout.zarr";
        std::error_code ec;
        fs::remove_all(path, ec);
        try{
            zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            Zw.set_chunkInfo(zero, shape);
            if(parallelWriteZarr(Zw, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
        }
        catch(const std::string &e){ printf("FAIL  the timeout test's array: %s\n", e.c_str()); failures++; }
        auto readInto = [&](CUdeviceptr d, CUstream onStream, std::string &err){
            zarr Z(path);
            Z.set_chunkInfo(zero, shape);
            std::vector<GpuRegion> regions{{&Z, zero, shape, (void*)(uintptr_t)d}};
            return gpuReadZarr(regions, false, onStream, 4, err);
        };
        auto right = [&](CUdeviceptr d, CUstream onStream){
            std::vector<uint16_t> back(elems);
            ck(A->cuMemcpyDtoHAsync(back.data(), d, bytes, onStream), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(onStream), "cuStreamSynchronize");
            return back == data;
        };
        const char* old = std::getenv("CPPZARR_GPU_TIMEOUT");
        const std::string saved = old ? old : "";
        CUdeviceptr d = 0, kept = 0;
        ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
        // (after a kernel that spins 4 s on the stream: the clock starts once it is done)
        setEnv("CPPZARR_GPU_TIMEOUT", "1");
        {
            total++;
            ck(A->cuMemsetD8Async(d, 0xab, bytes, st), "cuMemsetD8Async");
            unsigned long long ns = 4000000000ull;
            void* args[] = {&ns};
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, st, args, nullptr), "cuLaunchKernel (spin)");
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const uint8_t r = readInto(d, st, err);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            const bool ok = !r && right(d, st);
            if(!ok){ printf("FAIL  read after a 4 s kernel on its stream, timeout 1 s: %s\n", r ? err.c_str() : "different data"); failures++; }
            else printf("ok    read after a 4 s kernel on its stream, timeout 1 s: %.2f s, the data\n", sec);
        }
        // (a limit of 1 us: the read's own work takes longer)
        setEnv("CPPZARR_GPU_TIMEOUT", "0.000001");
        {
            total++;
            ck(A->cuMemAlloc(&kept, bytes), "cuMemAlloc");
            std::string err;
            const uint8_t r = readInto(kept, st, err);
            const bool said = r && saysWorkMayRun(err) && err.find("GPU: the GPU did not finish this read within CPPZARR_GPU_TIMEOUT (1e-06 s); "
                                                                   "its work may still write into out") == 0;
            if(!said){ printf("FAIL  read with a timeout of 1 us: %s\n", r ? err.c_str() : "it did not fail"); failures++; }
            else printf("ok    read with a timeout of 1 us: %s\n", err.substr(0, 120).c_str());
        }
        // (the next read, with the default limit, is right: it fails at once while the set-aside work runs, retried
        // for at most 10 s; then the output of the read that timed out is freed, its work done)
        setEnv("CPPZARR_GPU_TIMEOUT", saved.c_str());
        {
            total++;
            std::string err;
            uint8_t r = 1;
            const auto t0 = std::chrono::steady_clock::now();
            do{
                ck(A->cuMemsetD8Async(d, 0xab, bytes, st), "cuMemsetD8Async");
                r = readInto(d, st, err);
                if(!r || err.find("the GPU is still running the work of an earlier call") == std::string::npos) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            } while(std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() < 10);
            if(r || !right(d, st)){ printf("FAIL  the read after the timeout: %s\n", r ? err.c_str() : "different data"); failures++; }
            A->cuMemFree(kept);
        }
        // The read's and the write's GPU work goes on their slots' streams, after the work the caller queued before
        // the call on its stream: a kernel that spins 0.5 s and then sets out (or the data) on the caller's stream is
        // done before the read writes into out (before the write reads the data), on a non-blocking stream, on the
        // legacy default stream, and with the work on a blocking stream and the call on the legacy default stream
        // (which waits for the blocking streams' work: an event recorded on it, which the slots' streams wait for,
        // does too)
        {
            CUstream nb = nullptr, bl = nullptr;
            ck(A->cuStreamCreate(&nb, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
            ck(A->cuStreamCreate(&bl, 0), "cuStreamCreate");
            CUdeviceptr src = 0, junk = 0, back = 0;
            ck(A->cuMemAlloc(&src, bytes), "cuMemAlloc");
            ck(A->cuMemAlloc(&junk, bytes), "cuMemAlloc");
            ck(A->cuMemAlloc(&back, bytes), "cuMemAlloc");
            ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
            ck(A->cuMemsetD8Async(junk, 0x5a, bytes, nullptr), "cuMemsetD8Async");
            auto syncAll = [&](){ for(CUstream x : {nb, bl, (CUstream)nullptr}) ck(A->cuStreamSynchronize(x), "cuStreamSynchronize"); };
            syncAll();
            const std::pair<CUstream, CUstream> cases[] = {{nb, nb}, {nullptr, nullptr}, {bl, nullptr}};
            const char* names[] = {"a non-blocking stream", "the legacy default stream", "a blocking stream, the call on the legacy default stream"};
            for(int c = 0; c < 3; c++){
                const CUstream work = cases[c].first, call = cases[c].second;
                unsigned long long ns = 500000000ull;
                void* args[] = {&ns};
                // (a read: out set to 0xab after the kernel; the read must overwrite it)
                total++;
                syncAll();
                ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, work, args, nullptr), "cuLaunchKernel (spin)");
                ck(A->cuMemsetD8Async(d, 0xab, bytes, work), "cuMemsetD8Async");
                std::string err;
                uint8_t r = readInto(d, call, err);
                syncAll();
                if(r || !right(d, nullptr)){ printf("FAIL  stream order, a read, work on %s: %s\n", names[c], r ? err.c_str() : "out holds the caller's later bytes"); failures++; }
                else printf("ok    stream order: a read after the caller's work on %s\n", names[c]);
                // (a write: the data copied into its buffer after the kernel; the write must write it, not the junk)
                total++;
                ck(A->cuMemcpyDtoDAsync(d, junk, bytes, nullptr), "cuMemcpyDtoDAsync");
                syncAll();
                ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, work, args, nullptr), "cuLaunchKernel (spin)");
                ck(A->cuMemcpyDtoDAsync(d, src, bytes, work), "cuMemcpyDtoDAsync");
                const std::string wp = dir+"/gpu_order_w.zarr";
                fs::remove_all(wp, ec);
                std::string werr;
                uint8_t w = 1;
                try{
                    zarr Zw(wp, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
                    Zw.write_zarray();
                    zarr Z(wp);
                    Z.set_chunkInfo(zero, shape);
                    w = gpuWriteZarr(Z, (const void*)(uintptr_t)d, zero, shape, shape, {1, 256, 65536}, 16, false, false, true, call);
                    werr = Z.get_errString();
                    syncAll();
                    if(!w){
                        zarr Zr(wp);
                        Zr.set_chunkInfo(zero, shape);
                        std::vector<GpuRegion> regions{{&Zr, zero, shape, (void*)(uintptr_t)back}};
                        if(gpuReadZarr(regions, false, nullptr, 4, werr)) w = 2;
                    }
                }
                catch(const std::string &e){ werr = e; }
                if(w || !right(back, nullptr)){ printf("FAIL  stream order, a write, work on %s: %s\n", names[c], w ? werr.c_str() : "it wrote the caller's earlier bytes"); failures++; }
                else printf("ok    stream order: a write after the caller's work on %s\n", names[c]);
                fs::remove_all(wp, ec);
            }
            for(CUdeviceptr p : {src, junk, back}) A->cuMemFree(p);
        }
        // A set-aside slot whose stream cannot be queried (a sticky CUDA error of its context, or a stream captured
        // into a graph: here a stand-in driver table whose cuStreamQuery fails with CUDA_ERROR_ILLEGAL_ADDRESS) is no
        // longer counted as set aside, so that it holds up no free in its context, and is never used again; a slot set
        // aside in a context found reset is not counted either
        {
            total++;
            Api fake;
            fake.cuStreamQuery = +[](CUstream) -> CUresult { return 700; };
            Ctx c;
            c.slots.emplace_back(new Slot());
            Slot &sl = *c.slots.back();
            sl.stream = (CUstream)(uintptr_t)0x1000;
            sl.busy = true;
            setAside(&fake, c, sl);
            const int counted = c.lostCount.load();
            const bool pending = lostWorkPendingLocked(&fake, c);
            const bool taken = &takeSlot(c) == &sl;
            Ctx stale;
            stale.stale = true;
            stale.writeSlots.emplace_back(new WriteSlot());
            stale.writeSlots.back()->busy = true;
            setAside(&fake, stale, *stale.writeSlots.back());
            const bool ok = counted == 1 && !pending && sl.dead && !sl.lost && c.lostCount.load() == 0 && !taken &&
                            stale.writeSlots.back()->dead && !stale.writeSlots.back()->lost && stale.lostCount.load() == 0;
            if(!ok){ printf("FAIL  a set-aside slot whose stream query fails: counted %d, pending %d, dead %d, lost %d, now %d, taken again %d\n",
                            counted, (int)pending, (int)sl.dead, (int)sl.lost, c.lostCount.load(), (int)taken); failures++; }
            else printf("ok    a set-aside slot whose stream query fails is dead, not counted, and not taken again; one of a reset context is not counted\n");
        }
        // After an error, a call waits for its slots' streams; when that wait fails (here a stand-in driver table whose
        // cuEventQuery fails as beside a capture, in a thread whose mode could not be relaxed), the reason says that
        // work may still run only if the call had queued work of its own: one that had queued none (only its streams'
        // waits for the caller's event) says that nothing of it writes into out, and its error, the reason before the
        // error that ended it, is still a GPU error
        {
            total++;
            Api fake{};
            fake.cuEventCreate = +[](CUevent* e, unsigned) -> CUresult { *e = (CUevent)(uintptr_t)0x2000; return 0; };
            fake.cuEventRecord = +[](CUevent, CUstream) -> CUresult { return 0; };
            fake.cuStreamWaitEvent = +[](CUstream, CUevent, unsigned) -> CUresult { return 0; };
            fake.cuEventDestroy = +[](CUevent) -> CUresult { return 0; };
            fake.cuEventQuery = +[](CUevent) -> CUresult { return 900; };
            fake.cuGetErrorString = +[](CUresult, const char** t) -> CUresult { *t = "operation not permitted when stream is capturing"; return 0; };
            const CUstream one[1] = {(CUstream)(uintptr_t)0x1000};
            const std::string none = waitForStreams(&fake, one, 1, 1.0, "read", nullptr, false), some = waitForStreams(&fake, one, 1, 1.0, "read", nullptr, true);
            const std::string wnone = waitForStreams(&fake, one, 1, 1.0, "write", nullptr, false);
            const std::string e0 = gpuCallError("The file x could not be read", none), e1 = gpuCallError("The file x could not be read", some);
            const bool ok = !saysWorkMayRun(none) && none.find("could not confirm that the streams of this read are idle (operation not permitted when stream is capturing); "
                                                              "it had queued no GPU work, so nothing of it writes into out") == 0 &&
                            !saysWorkMayRun(wnone) && wnone.find("it had queued no GPU work, so nothing of it reads the data") != std::string::npos &&
                            isGpuText(e0) && !saysWorkMayRun(e0) && e0.find(": The file x could not be read") != std::string::npos &&
                            saysWorkMayRun(some) && saysWorkMayRun(e1) && isGpuText(e1) &&
                            !saysWorkMayRun(timeoutText("read", 2, false)) && saysWorkMayRun(timeoutText("read", 2));
            if(!ok){ printf("FAIL  the reason of a wait that failed after an error: without work of the call's own: %s | with: %s\n", e0.c_str(), e1.c_str()); failures++; }
            else printf("ok    a wait that fails after an error says that work may still run only when the call had queued work of its own\n");
        }
        // A context's lock held by another call's frees at its end (freeOrKeep holds it through cuMemFree and
        // cuMemFreeHost, which wait for the GPU's work; here a thread that holds it, standing in for them) holds up no
        // call's start in it: the check of set-aside work passes over a context with none (the frees' context has none,
        // as setting one aside needs its lock), where through 78127cc it waited for each one's lock holding the
        // contexts' lock (every call's context() then waited for those frees);
        // and an end-of-call free in that context only tries its lock: with nothing of its own to free it returns at
        // once, and with a buffer of its own it lets the contexts' lock go before waiting for that context's lock, so
        // that a call's start meanwhile does not wait. (Through 78127cc each of these waited until the lock was let go.)
        {
            CUcontext cur = nullptr;
            ck(A->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
            Ctx &cx = context(A, cur);
            // (each check with the lock held anew by a thread of its own, let go when the check is done, or after 4 s)
            std::atomic<int> state{0};   // (1: the lock held; 2: let it go)
            std::thread holder;
            auto hold = [&](){
                state = 0;
                holder = std::thread([&](){
                    std::lock_guard<std::mutex> g(cx.m);
                    state = 1;
                    const auto h0 = std::chrono::steady_clock::now();
                    while(state.load() != 2 && std::chrono::steady_clock::now()-h0 < std::chrono::seconds(4))
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                });
                while(state.load() != 1) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            };
            auto letGo = [&](){ state = 2; holder.join(); };
            auto since = [](std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
            // (a call's start in that context)
            total++;
            hold();
            auto t0 = std::chrono::steady_clock::now();
            std::string err;
            try{ context(A, cur); }
            catch(const std::exception &e){ err = e.what(); }
            double sec = since(t0);
            letGo();
            if(sec > 0.1 || !err.empty()){ printf("FAIL  a call's start in a context whose frees hold its lock: %.3f s %s\n", sec, err.c_str()); failures++; }
            else printf("ok    a call's start in a context whose frees hold its lock does not wait for them (%.4f s)\n", sec);
            // (an end-of-call free with nothing of its own)
            total++;
            hold();
            std::vector<uint64_t> dev, host;
            t0 = std::chrono::steady_clock::now();
            freeOrKeep(A, cx, dev, host);
            sec = since(t0);
            letGo();
            if(sec > 0.1){ printf("FAIL  an end-of-call free with nothing to free, while the context's frees hold its lock: %.3f s\n", sec); failures++; }
            else printf("ok    an end-of-call free with nothing to free returns at once while the context's frees hold its lock (%.4f s)\n", sec);
            // (an end-of-call free with a buffer of its own: it waits for the context's lock, the contexts' lock let go,
            // and keeps the buffer in the context for a later free; a call's start meanwhile does not wait)
            total++;
            hold();
            CUdeviceptr own = 0;
            ck(A->cuMemAlloc(&own, 1 << 20), "cuMemAlloc");
            std::vector<uint64_t> dev2{(uint64_t)own}, host2;
            std::atomic<bool> freed{false};
            std::thread ender([&](){ freeOrKeep(A, cx, dev2, host2); freed = true; });
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            t0 = std::chrono::steady_clock::now();
            err.clear();
            try{ context(A, cur); }
            catch(const std::exception &e){ err = e.what(); }
            sec = since(t0);
            const bool waiting = !freed.load();
            letGo();
            ender.join();
            bool keptIt = false;
            {
                std::lock_guard<std::mutex> g(cx.m);
                for(const uint64_t p : cx.laterDev) keptIt = keptIt || p == (uint64_t)own;
            }
            if(sec > 0.1 || !err.empty() || !waiting || !keptIt || !dev2.empty()){
                printf("FAIL  a call's start while an end-of-call free waits for the context's lock: %.3f s %s; it waited %d, kept the buffer %d\n",
                       sec, err.c_str(), (int)waiting, (int)keptIt); failures++;
            }
            else printf("ok    a call's start while an end-of-call free waits for the context's lock does not wait (%.4f s); the buffer is kept for later\n", sec);
        }
        // Work set aside after a timeout that may still run: while it does, every GPU read and write fails at once,
        // touching no GPU memory (a free waits for the GPU's work, and the work may never end), on any stream, and
        // gpuReleaseBuffers frees nothing; the caller's own work on its stream is not held up (the read's work was on
        // its slots' streams); once it has ended, calls work again. A kernel that holds every SM for 10 s (2 blocks
        // of 1024 threads a multiprocessor) keeps the reads' kernels from starting: a read on stream A (then the
        // legacy default stream) with a limit of 1 s times out; then a read on A, a read on another non-blocking
        // stream B, a read of twice the data (whose buffers would grow) and a write fail at once; once the kernel has
        // ended, a read and a write on A work, and the context has no slot set aside.
        {
            int sms = 1;
            CUdevice dv = 0;
            ck(A->cuCtxGetDevice(&dv), "cuCtxGetDevice");
            A->cuDeviceGetAttribute(&sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dv);
            CUstream hog = nullptr, sa = nullptr, sb = nullptr;
            ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&sa, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&sb, 1), "cuStreamCreate");
            auto hogFor = [&](double seconds){
                unsigned long long ns = (unsigned long long)(seconds*1e9);
                void* args[] = {&ns};
                ck(A->cuLaunchKernel(spin, 2*(unsigned)sms, 1, 1, 1024, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel (hog)");
            };
            auto since = [](std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
            const std::string lostText = "GPU: the GPU is still running the work of an earlier call that timed out, so GPU reads and writes cannot run until it ends";
            auto failsAtOnce = [&](const uint8_t r, const std::string &err, const double sec){
                return r && err.find(lostText) == 0 && !saysWorkMayRun(err) && sec < 0.1;
            };
            // (sec, when given, gets the time of the gpuWriteZarr call alone: not the file system's work before it,
            // which on network storage can take longer than the 0.1 s of failsAtOnce)
            auto writeFrom = [&](CUdeviceptr from, CUstream on, std::string &werr, double *sec = nullptr){
                const std::string wp = dir+"/gpu_timeout_w.zarr";
                fs::remove_all(wp, ec);
                uint8_t w = 1;
                try{
                    zarr Zw(wp, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
                    Zw.write_zarray();
                    zarr Z(wp);
                    Z.set_chunkInfo(zero, shape);
                    const auto t0 = std::chrono::steady_clock::now();
                    w = gpuWriteZarr(Z, (const void*)(uintptr_t)from, zero, shape, shape, {1, 256, 65536}, 16, false, false, true, on);
                    if(sec) *sec = since(t0);
                    werr = Z.get_errString();
                }
                catch(const std::string &e){ werr = e; }
                return w;
            };
            std::vector<CUdeviceptr> keptOuts;
            auto newOut = [&](uint64_t n){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, n), "cuMemAlloc"); keptOuts.push_back(p); return p; };
            std::vector<uint8_t> hostBytes(4096, 7);
            // (the two read slots that the two reads below take, one each with nvCOMP as the array is then read in one
            // part, whose streams both do their first work on an idle GPU, one after the other: on an A100 the driver
            // ran a slot's stream that was first used while another slot's stream was in use on the hardware channel
            // of the legacy default stream, and the caller's copy on that stream then waited behind that slot's
            // kernels for the kernel that fills the GPU; see README. Two reads at once made the second slot only when
            // they overlapped, so one read is made after the other, the second with the first's slot marked busy.
            // Which channel the driver gives a slot's stream also changed with the streams the program had used
            // before: if a stream's first use is added or removed before this point and the copy on the legacy default
            // stream below starts to wait for as long as the kernel has left to run, that is this effect)
            {
                CUcontext cur = nullptr;
                ck(A->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
                Ctx &cx = context(A, cur);
                for(CUstream st2 : {hog, sa, sb, (CUstream)nullptr}) ck(A->cuStreamSynchronize(st2), "cuStreamSynchronize");
                std::vector<Slot*> held;
                std::string werr;
                for(int k = 0; k < 2 && werr.empty(); k++){
                    if(readInto(d, k ? sb : sa, werr)) break;
                    ck(A->cuStreamSynchronize(k ? sb : sa), "cuStreamSynchronize");
                    // (the read took the first free slot)
                    std::lock_guard<std::mutex> g(cx.m);
                    for(auto &sl : cx.slots) if(!sl->busy && !sl->lost && !sl->dead){ sl->busy = true; held.push_back(sl.get()); break; }
                }
                size_t usable = 0;
                {
                    std::lock_guard<std::mutex> g(cx.m);
                    for(Slot* sl : held) sl->busy = false;
                    for(auto &sl : cx.slots) if(!sl->busy && !sl->lost && !sl->dead && sl->stream) usable++;
                }
                if(!werr.empty() || held.size() != 2 || usable < 2){
                    printf("FAIL  the timeout checks' setup: %zu read slots before the kernel, not 2 %s\n", usable, werr.c_str());
                    total++;
                    failures++;
                }
            }
            for(const bool legacy : {false, true}){
                const CUstream first = legacy ? nullptr : sa;
                const std::string on = legacy ? "the legacy default stream" : "stream A";
                // (the outputs made before the kernel: an allocation could wait behind it)
                const CUdeviceptr o1 = newOut(bytes), o2 = newOut(bytes), o3 = newOut(2*bytes), src = newOut(bytes);
                ck(A->cuMemcpyHtoDAsync(src, data.data(), bytes, nullptr), "cuMemcpyHtoDAsync");
                for(CUstream st2 : {hog, sa, sb, (CUstream)nullptr}) ck(A->cuStreamSynchronize(st2), "cuStreamSynchronize");
                hogFor(10);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
                setEnv("CPPZARR_GPU_TIMEOUT", "1");
                std::string err;
                total += 2;
                // (a second read on the same stream from another thread, started 0.3 s after the first, before it
                // times out: under way then, it ends on its own clock, never waiting for the first's work)
                auto t0 = std::chrono::steady_clock::now();
                uint8_t r2 = 0;
                std::string err2;
                double sec2 = 0;
                std::thread second([&](){
                    std::this_thread::sleep_for(std::chrono::milliseconds(300));
                    const auto u0 = std::chrono::steady_clock::now();
                    r2 = readInto(o3, first, err2);
                    sec2 = since(u0);
                });
                uint8_t r = readInto(o1, first, err);
                double sec = since(t0);
                second.join();
                if(!r || !saysWorkMayRun(err) || sec > 3){ printf("FAIL  read on %s behind a full GPU, timeout 1 s: %.2f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++; }
                else printf("ok    read on %s behind a full GPU, timeout 1 s: timed out after %.2f s\n", on.c_str(), sec);
                if(!r2 || sec2 > 3 || (!saysWorkMayRun(err2) && err2.find(lostText) != 0)){
                    printf("FAIL  a read on %s from another thread, under way as the first timed out: %.2f s, %s\n", on.c_str(), sec2, r2 ? err2.c_str() : "it worked"); failures++;
                }
                else printf("ok    a read on %s from another thread, under way as the first timed out, ends on its own clock: %.2f s, %s\n", on.c_str(), sec2, err2.substr(0, 70).c_str());
                setEnv("CPPZARR_GPU_TIMEOUT", saved.c_str());
                // (the caller's own work on its stream runs: a copy to the GPU, which needs no SM)
                total++;
                t0 = std::chrono::steady_clock::now();
                ck(A->cuMemcpyHtoDAsync(o2, hostBytes.data(), hostBytes.size(), first), "cuMemcpyHtoDAsync");
                ck(A->cuStreamSynchronize(first), "cuStreamSynchronize");
                sec = since(t0);
                if(sec > 0.5){ printf("FAIL  the caller's copy on %s after the timeout waited %.2f s\n", on.c_str(), sec); failures++; }
                else printf("ok    the caller's copy on %s after the timeout is done in %.3f s\n", on.c_str(), sec);
                total++;
                t0 = std::chrono::steady_clock::now();
                r = readInto(o2, first, err);
                sec = since(t0);
                if(!failsAtOnce(r, err, sec)){ printf("FAIL  the next read on %s: %.3f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++; }
                else printf("ok    the next read on %s fails at once (%.4f s): %s\n", on.c_str(), sec, err.substr(0, 110).c_str());
                total++;
                t0 = std::chrono::steady_clock::now();
                r = readInto(o2, sb, err);
                sec = since(t0);
                if(!failsAtOnce(r, err, sec)){ printf("FAIL  a read on stream B: %.3f s, %s\n", sec, r ? err.c_str() : "it worked"); failures++; }
                else printf("ok    a read on stream B fails at once too (%.4f s)\n", sec);
                total++;
                {
                    zarr Z1(path), Z2(path);
                    Z1.set_chunkInfo(zero, shape);
                    Z2.set_chunkInfo(zero, shape);
                    std::vector<GpuRegion> regions{{&Z1, zero, shape, (void*)(uintptr_t)o3}, {&Z2, zero, shape, (void*)(uintptr_t)(o3+bytes)}};
                    t0 = std::chrono::steady_clock::now();
                    r = gpuReadZarr(regions, false, first, 4, err);
                    sec = since(t0);
                }
                if(!failsAtOnce(r, err, sec)){ printf("FAIL  a read of twice the data on %s: %.3f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++; }
                else printf("ok    a read of twice the data on %s fails at once (%.4f s)\n", on.c_str(), sec);
                total++;
                std::string werr;
                sec = 1e9;
                const uint8_t w = writeFrom(d, first, werr, &sec);
                if(!failsAtOnce(w, werr, sec)){ printf("FAIL  a write on %s: %.3f s, %s\n", on.c_str(), sec, w ? werr.c_str() : "it worked"); failures++; }
                else printf("ok    a write on %s fails at once too (%.4f s)\n", on.c_str(), sec);
                total++;
                t0 = std::chrono::steady_clock::now();
                gpuReleaseBuffers();
                sec = since(t0);
                if(sec > 0.1){ printf("FAIL  gpuReleaseBuffers while the work runs: %.3f s\n", sec); failures++; }
                else printf("ok    gpuReleaseBuffers while the work runs returns at once (%.4f s)\n", sec);
                ck(A->cuStreamSynchronize(hog), "cuStreamSynchronize");
                // (once the kernel has ended, the set-aside work ends soon: retried while it runs, for at most 60 s)
                total++;
                t0 = std::chrono::steady_clock::now();
                do{
                    ck(A->cuMemsetD8Async(d, 0xab, bytes, sa), "cuMemsetD8Async");
                    r = readInto(d, sa, err);
                    if(r && err.find(lostText) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    else break;
                } while(since(t0) < 60);
                if(r || !right(d, sa)){ printf("FAIL  the read after the kernel ended: %s\n", r ? err.c_str() : "different data"); failures++; }
                else printf("ok    the read after the kernel ended works (%.2f s after it)\n", since(t0));
                total++;
                werr.clear();
                uint8_t w2 = writeFrom(src, sa, werr);
                if(!w2){
                    zarr Zr(dir+"/gpu_timeout_w.zarr");
                    Zr.set_chunkInfo(zero, shape);
                    std::vector<GpuRegion> regions{{&Zr, zero, shape, (void*)(uintptr_t)d}};
                    if(gpuReadZarr(regions, false, sa, 4, werr)) w2 = 2;
                }
                if(w2 || !right(d, sa)){ printf("FAIL  the write after the kernel ended: %s\n", w2 ? werr.c_str() : "different data"); failures++; }
                else printf("ok    the write after the kernel ended works\n");
                for(CUstream st2 : {hog, sa, sb, (CUstream)nullptr}) ck(A->cuStreamSynchronize(st2), "cuStreamSynchronize");
            }
            // (no slot is set aside, and gpuReleaseBuffers frees again)
            {
                total++;
                CUcontext cur = nullptr;
                ck(A->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
                int lost = 0, counted = 0;
                {
                    Ctx &cx = context(A, cur);
                    std::lock_guard<std::mutex> g(cx.m);
                    for(auto &sl : cx.slots) lost += sl->lost;
                    for(auto &sl : cx.writeSlots) lost += sl->lost;
                    counted = cx.lostCount.load();
                }
                gpuReleaseBuffers();
                size_t kept = 0;
                {
                    Ctx &cx = context(A, cur);
                    std::lock_guard<std::mutex> g(cx.m);
                    for(auto &sl : cx.slots) kept += sl->hostBytes+sl->compBytes+sl->decBytes;
                    for(auto &sl : cx.writeSlots) kept += sl->dinBytes+sl->uncBytes;
                    kept += cx.laterDev.size()+cx.laterHost.size();
                }
                if(lost || kept || counted){ printf("FAIL  after the kernel: %d slots aside, %zu bytes kept after gpuReleaseBuffers\n", lost, kept); failures++; }
                else printf("ok    after the kernel no slot is set aside, and gpuReleaseBuffers frees every buffer\n");
            }
            for(CUdeviceptr p : keptOuts) A->cuMemFree(p);
        }
        A->cuMemFree(d);
        fs::remove_all(path, ec);
        printf("%d of %d timeout checks passed\n", (total-before)-(failures-failedBefore), total-before);
    }

    // Warm reads and writes (their buffers kept and big enough) ask the driver for no free memory: cuMemGetInfo
    // waits behind other processes' driver calls on any GPU of the machine, for seconds while one of them frees and
    // allocates tens of GiB. Counted through the library's table of driver functions, whose cuMemGetInfo is swapped
    // for a counting one while no GPU call runs; a read after gpuReleaseBuffers, whose buffers grow, still asks.
    {
        const int before = total, failedBefore = failures;
        static std::atomic<int> infoCalls{0};
        static CUresult (*realInfo)(size_t*, size_t*) = nullptr;
        Api* table = const_cast<Api*>(A);
        realInfo = table->cuMemGetInfo;
        const std::vector<uint64_t> shape = {128, 128, 128}, zero = {0, 0, 0};
        const uint64_t elems = 128*128*128, bytes = elems*2;
        std::vector<uint16_t> data(elems);
        for(uint64_t i = 0; i < elems; i++) data[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
        const std::string path = dir+"/gpu_warm.zarr", wpath = dir+"/gpu_warm_w.zarr";
        std::error_code ec;
        fs::remove_all(path, ec);
        try{
            zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            Zw.set_chunkInfo(zero, shape);
            if(parallelWriteZarr(Zw, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
            zarr Zo(wpath, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
            Zo.write_zarray();
        }
        catch(const std::string &e){ printf("FAIL  the warm-call test's arrays: %s\n", e.c_str()); failures++; }
        CUdeviceptr d = 0;
        ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
        auto readOnce = [&](std::string &err){
            zarr Z(path);
            Z.set_chunkInfo(zero, shape);
            std::vector<GpuRegion> regions{{&Z, zero, shape, (void*)(uintptr_t)d}};
            uint8_t r = gpuReadZarr(regions, false, nullptr, 4, err);
            if(!r){
                std::vector<uint16_t> back(elems);
                ck(A->cuMemcpyDtoHAsync(back.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                if(back != data){ err = "different data"; r = 1; }
            }
            return r;
        };
        auto writeOnce = [&](std::string &err){
            zarr Z(wpath);
            Z.set_chunkInfo(zero, shape);
            const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)d, zero, shape, shape, {1, 128, 16384}, 16, false, false, true, nullptr);
            if(r) err = Z.get_errString();
            return r;
        };
        std::string err;
        // (the first read and write make the buffers)
        total++;
        if(readOnce(err) || writeOnce(err)){ printf("FAIL  warm-up of the warm-call test: %s\n", err.c_str()); failures++; }
        else{
            table->cuMemGetInfo = [](size_t* f, size_t* t){ infoCalls++; return realInfo(f, t); };
            total++;
            int bad = 0;
            for(int i = 0; i < 5 && !bad; i++) bad = readOnce(err) || writeOnce(err);
            const int warm = infoCalls.exchange(0);
            if(bad){ printf("FAIL  warm reads and writes: %s\n", err.c_str()); failures++; }
            else if(warm){ printf("FAIL  5 warm reads and 5 warm writes asked the driver for its free memory %d times (expected none)\n", warm); failures++; }
            else printf("ok    5 warm reads and 5 warm writes asked the driver for no free memory\n");
            // (and the count sees the library's calls: a read whose buffers were freed asks)
            total++;
            gpuReleaseBuffers();
            bad = readOnce(err);
            const int cold = infoCalls.exchange(0);
            if(bad){ printf("FAIL  the read after gpuReleaseBuffers: %s\n", err.c_str()); failures++; }
            else if(!cold){ printf("FAIL  the read after gpuReleaseBuffers asked for no free memory: the count does not see the library's calls\n"); failures++; }
            else printf("ok    the read after gpuReleaseBuffers asked for the free memory (%d times)\n", cold);
            table->cuMemGetInfo = realInfo;
        }
        A->cuMemFree(d);
        fs::remove_all(path, ec);
        fs::remove_all(wpath, ec);
        printf("%d of %d warm-call checks passed\n", (total-before)-(failures-failedBefore), total-before);
    }

    // Reads of files in memory come down to few of the pool's threads, for the files' sizes and shards' indexes and for the
    // chunks (Pool in gpucommon.h, tests/gpuslots.cpp's P1 to P4): 512 chunk files in /dev/shm
#ifdef __linux__
    {
        char shm[] = "/dev/shm/gpuTestXXXXXX";
        // (with nvidia-fs loaded the library reads the chunks through cuFile by itself, not with the pool's few threads)
        if(std::getenv("CPPZARR_GPU_READS") || std::getenv("CPPZARR_GDS") || nvidiaFsLoaded()) printf("the threads for files in memory: not checked (CPPZARR_GPU_READS or CPPZARR_GDS is set, or nvidia-fs is loaded)\n");
        else if(!mkdtemp(shm)) printf("the threads for files in memory: not checked (no folder in /dev/shm)\n");
        else{
            total++;
            const std::vector<uint64_t> cube{64, 64, 64};
            std::vector<uint8_t> data(64*64*64);
            for(auto &v : data) v = (uint8_t)byte(rng);
            bool good = true, few = false;
            int reads = 0;
            try{
                zarr Zw(std::string(shm)+"/a.zarr", {8, 8, 8}, 0, 1, "zstd", "blosc", 1, ".", "<u1", "0", {}, "F", cube, 2, {0, 0, 0}, false, {1, 1, 1});
                Zw.write_zarray();
                Zw.set_chunkInfo({0, 0, 0}, cube);
                if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, cube, cube, 8, false, false, false)) throw std::string("write: ")+Zw.get_errString();
                zarr Z(std::string(shm)+"/a.zarr");
                for(; reads < 300 && good && !few; reads++){
                    good = compare(Z, {0, 0, 0}, cube, false, "files in memory");
                    few = pool().narrow(Pool::Index) && pool().narrow(Pool::Data);
                }
            }
            catch(const std::string &e){ printf("FAIL  files in memory: %s\n", e.c_str()); good = false; }
            if(!good || !few) failures++;
            if(good) printf("%s  files in memory: few of the pool's threads for %s after %d reads\n", few ? "ok  " : "FAIL", few ? "both kinds" :
                            pool().narrow(Pool::Index) ? "the sizes only" : pool().narrow(Pool::Data) ? "the chunks only" : "neither kind", reads);
            std::error_code ec;
            fs::remove_all(shm, ec);
        }
    }
#endif

    workMemoryChecks(dir);
    workSizeChecks();

    // The nvCOMP the reads above used (loaded by the first of them that needed it), and what the run expected
    {
        total++;
        std::string version, nvWhy, v2, w2;
        const bool nv = gpuZarrNvcompVersion(version, nvWhy);
        const char* expect = std::getenv("CPPZARR_TEST_NVCOMP_VERSION");
        bool good = nv ? (!version.empty() && nvWhy.empty() && version == A->nv.version) : (version.empty() && !nvWhy.empty());
        good = good && gpuZarrNvcompVersion(v2, w2) == nv && v2 == version && w2 == nvWhy;
        if(expect && *expect) good = good && (std::string(expect) == "none" ? !nv : nv && version.rfind(expect, 0) == 0);
        if(!good){
            printf("FAIL  gpuZarrNvcompVersion: \"%s\" (\"%s\")%s%s\n", version.c_str(), nvWhy.c_str(), expect ? ", expected " : "", expect ? expect : "");
            failures++;
        }
        printf("GPU reads %s\n", nv ? ("with nvCOMP "+version+" ("+A->nvcompPath+")").c_str() : ("without nvCOMP: "+nvWhy).c_str());
    }
    printf("\n%d/%d GPU reads matched\n", total-failures, total);
    return failures ? 1 : 0;
}
