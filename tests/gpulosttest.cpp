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
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <vector>
#include <dlfcn.h>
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

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[argc-1] : ".";
    std::string why;
    if(!gpuReadAvailable(why)){ std::printf("GPU lost-work tests skipped: %s\n", why.c_str()); return 0; }
    A = api(&why);
    unsetenv("CPPZARR_GPU_TIMEOUT");
    fs::create_directories(dir);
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
              std::llabs(rose-(int64_t)xBytes) <= (8 << 20),
              "G6 gpuReleaseBuffers meanwhile ("+secs(s)+"): X's "+std::to_string(xBytes >> 20)+" MiB freed (free memory rose "+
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
    std::printf("%d of %d lost-work checks passed\n", total-failures, total);
    std::fflush(stdout);
    _exit(failures ? 1 : 0);
}
