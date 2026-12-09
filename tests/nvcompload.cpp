// How GPU reads and writes find nvCOMP, and what they do without it, each case in a process of its own
// (Linux): nvcompLoadTest <case> <fake nvCOMP library> <scratch folder>
//   refused, refused7, nofunctions: the only candidate given is a library that calls itself nvCOMP 4.2.0, 7.0.0
//       or 6.1.0 and has none of nvCOMP's functions (tests/fakenvcomp.cpp): gpuZarrNvcompVersion refuses it, says
//       why (the version and "5 or 6", or the functions), gives the same answer the second time, and the
//       library is closed. (Where the system has an nvCOMP of its own on the library path, that one is found
//       after the refusal, which the case reports and accepts.)
//   fallback: the fake library first (gpuSetNvcompLibrary), then CPPZARR_NVCOMP_LIBRARY's: the first is refused
//       and closed, and the second used.
//   off: CPPZARR_NVCOMP=0: no nvCOMP is loaded, and gpuZarrNvcompVersion says that it is turned off.
//   lazy: nvCOMP is not loaded by gpuReadAvailable, by reads of uncompressed and blosclz chunks, by a write of
//       a gzip array or by a write through host memory (CPPZARR_GPU_WRITE_HOST), and is loaded by the first
//       read of zstd chunks; nothing is said on stderr. gpuZarrNvcompVersion without loading (load false) knows
//       nothing before that read, and the version after it.
//   note: without nvCOMP (CPPZARR_NVCOMP=0), reads of uncompressed and blosclz chunks and writes of a gzip
//       array and through host memory say nothing; the first read of zstd chunks says once that nvCOMP is not
//       available (gpuZarrNvcompVersion without loading then gives that reason, and nothing before), and reads
//       the CPU reader's values; later reads and writes of zstd and lz4 chunks say nothing
//       more, and a write of a zstd array holds the CPU writer's bytes.
//   strict: without nvCOMP and with CPPZARR_GPU_STRICT=1, the reads and writes that need no nvCOMP work, a
//       read of zstd chunks and a write of a zstd array fail with an error that names CPPZARR_GPU_STRICT,
//       nvCOMP and why it is not there, the failed write stores no chunk, and nothing is said on stderr; with
//       the variable removed the read works, and says the note.
//   strictwith: with nvCOMP and CPPZARR_GPU_STRICT=1, a read of zstd chunks and a write of a zstd array work.
//   race, racewith: the first reads of zstd chunks of the process, from 8 threads at once, without nvCOMP
//       (race: every one reads the CPU reader's values, and the note is said once) and with it (racewith: every
//       one reads them, nvCOMP is loaded, and nothing is said).
//   device: with the nvCOMP given (CPPZARR_NVCOMP_LIBRARY), on this GPU: where it does not run (a build for
//       CUDA 13 on a GPU older than compute capability 7.5), gpuZarrNvcompVersion says so, a read of zstd chunks
//       fails in strict mode with that reason, and without it reads the CPU reader's values with one note,
//       and a write holds the CPU writer's bytes; elsewhere nvCOMP is used, with no note.
//   forkchild: in a child made by fork() after the parent started CUDA, gpuReadAvailable and gpuZarrNvcompVersion
//       say that CUDA cannot be used there, and gpuReleaseBuffers does nothing.
//   forkfailed: with CUDA hidden (CUDA_VISIBLE_DEVICES empty), a child made by fork() gives the parent's
//       reason, not that the parent used CUDA. Runs without a GPU too.
// The cases that need a GPU exit 0 with a message without one; fallback, lazy, strictwith and racewith also
// when CPPZARR_NVCOMP_LIBRARY is not set.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#include "gpu/cudaapi.h"
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"

namespace fs = std::filesystem;
using namespace czcuda;

static const Api* A = nullptr;
static CUcontext ctx = nullptr;      // (the device's primary context, current on every thread that reads or writes)
static int failures = 0;
static const std::vector<uint64_t> shape = {40, 24, 18}, zero = {0, 0, 0};
static const uint64_t elems = 40*24*18;

static void check(const bool ok, const std::string &what){
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if(!ok) failures++;
}

// The files mapped into this process, by their paths
static std::vector<std::string> mappedFiles(){
    std::ifstream f("/proc/self/maps");
    std::string line;
    std::vector<std::string> out;
    while(std::getline(f, line)){
        const size_t at = line.find('/');
        if(at != std::string::npos) out.push_back(line.substr(at));
    }
    return out;
}

// Whether the file at path is mapped into this process
static bool mapped(const std::string &path){
    std::error_code ec;
    const std::string want = fs::canonical(path, ec).string();
    if(ec) return false;
    for(const auto &m : mappedFiles()) if(m == want) return true;
    return false;
}

// Whether an nvCOMP is mapped into this process: a file named libnvcomp... (not by a folder's name, nor this
// program's, which hold the word too; the fake library has another name)
static bool nvcompMapped(){
    for(const auto &m : mappedFiles()) if(fs::path(m).filename().string().rfind("libnvcomp", 0) == 0) return true;
    return false;
}

// The metadata of a uint16 array of 16^3 chunks (id "blosc" with cname zstd, lz4 or blosclz; "zstd" and
// "gzip": those codecs, Zarr v3; cname "none": no compressor)
static bool makeArray(const std::string &path, const std::string &cname, const std::string &id){
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        const bool v3 = id != "blosc";
        // (blosc's byte shuffle for its codecs; none for the others, which have none)
        zarr Z(path, {16, 16, 16}, 0, cname == "none" ? 0 : 3, cname, id, v3 || cname == "none" ? 0 : 1, v3 ? "/" : ".", "<u2", "0", {}, "F", shape,
               2, {0, 0, 0}, false, {1, 1, 1});
        if(v3) Z.set_zarr_format(3);
        Z.set_order("F");
        Z.set_dimension_separator(v3 ? "/" : ".");
        Z.write_zarray();
    }
    catch(const std::string &e){
        printf("FAIL  metadata of %s: %s\n", path.c_str(), e.c_str());
        failures++;
        return false;
    }
    return true;
}

static std::vector<uint16_t> someData(const int seed){
    std::vector<uint16_t> d(elems);
    // (smooth, with noise in the low bits)
    for(uint64_t i = 0; i < elems; i++) d[i] = (uint16_t)((i/7+(uint64_t)seed*131) % 3000+(((i*2654435761u) >> 28) & 15));
    return d;
}

static bool cpuWrite(const std::string &path, std::vector<uint16_t> &d){
    zarr Z(path);
    Z.set_chunkInfo(zero, shape);
    return parallelWriteZarr(Z, d.data(), zero, shape, shape, {1, 40, 960}, 16, true, false) == 0;
}

// (0, or 1 with the error in err)
static int gpuWrite(const std::string &path, const std::vector<uint16_t> &d, std::string &err){
    CUdeviceptr p = 0;
    if(A->cuMemAlloc(&p, elems*2) || A->cuMemcpyHtoDAsync(p, d.data(), elems*2, nullptr) || A->cuStreamSynchronize(nullptr)){
        err = "the data could not be put on the GPU";
        return 1;
    }
    zarr Z(path);
    Z.set_chunkInfo(zero, shape);
    const int r = gpuWriteZarr(Z, (const void*)(uintptr_t)p, zero, shape, shape, {1, 40, 960}, 16, true, false, true, nullptr);
    A->cuMemFree(p);
    err = r ? Z.get_errString() : "";
    return r;
}

// A GPU read of the whole array: 0 when it worked and gave the CPU reader's values, 1 with the error when
// it failed, 2 when the values differ
static int gpuRead(const std::string &path, std::string &err){
    zarr Z(path);
    std::vector<uint16_t> cpu(elems), gpu(elems, 0xabab);
    Z.set_chunkInfo(zero, shape);
    if(parallelReadZarr(Z, cpu.data(), zero, shape, shape, 16, true, false, true)){ err = "the CPU read failed: "+Z.get_errString(); return 2; }
    CUdeviceptr p = 0;
    if(A->cuMemAlloc(&p, elems*2)){ err = "no GPU memory"; return 2; }
    std::vector<GpuRegion> regions{{&Z, zero, shape, (void*)(uintptr_t)p}};
    const int r = gpuReadZarr(regions, true, nullptr, 4, err);
    if(!r && (A->cuMemcpyDtoHAsync(gpu.data(), p, elems*2, nullptr) || A->cuStreamSynchronize(nullptr))){ err = "the output could not be copied back"; A->cuMemFree(p); return 2; }
    A->cuMemFree(p);
    if(r) return 1;
    if(cpu != gpu){ err = "differs from the CPU read"; return 2; }
    return 0;
}

// The files of an array but its metadata, with their bytes
static std::vector<std::pair<std::string, std::string>> chunkFiles(const std::string &path){
    std::vector<std::pair<std::string, std::string>> files;
    for(const auto &e : fs::recursive_directory_iterator(path)){
        const std::string f = e.path().filename().string();
        if(!e.is_regular_file() || f == ".zarray" || f == "zarr.json" || f == ".zattrs" || f == ".zgroup") continue;
        std::ifstream in(e.path(), std::ios::binary);
        files.emplace_back(fs::relative(e.path(), path).generic_string(), std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>()));
    }
    std::sort(files.begin(), files.end());
    return files;
}

// stderr into a file, and the notes in it so far
struct Stderr {
    std::string log;
    int saved = -1;
    FILE* f = nullptr;
    explicit Stderr(const std::string &path) : log(path){
        fflush(stderr);
        saved = dup(2);
        f = fopen(log.c_str(), "w+");
        if(f) dup2(fileno(f), 2);
    }
    std::string text(){
        fflush(stderr);
        std::ifstream in(log, std::ios::binary);
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    int notes(){
        const std::string all = text();
        int c = 0;
        // (the note's own start: CPPZARR_GPU_PROFILE's lines about writes through host memory hold the rest of it)
        for(size_t at = 0; (at = all.find("cpp-zarr: nvCOMP is not available", at)) != std::string::npos; at++) c++;
        return c;
    }
    ~Stderr(){
        fflush(stderr);
        if(saved >= 0){ dup2(saved, 2); close(saved); }
        if(f) fclose(f);
    }
};

// What a child made by fork() answers: "<0 or 1><why of gpuReadAvailable>\n<0 or 1><why of gpuZarrNvcompVersion>"
static std::string askChild(){
    int fd[2];
    if(pipe(fd)) return "";
    fflush(stdout);
    const pid_t c = fork();
    if(c == 0){
        close(fd[0]);
        alarm(120);
        std::string w1, v, w2;
        const bool a = gpuReadAvailable(w1);
        const bool n = gpuZarrNvcompVersion(v, w2);
        gpuReleaseBuffers();
        const std::string line = std::string(a ? "1" : "0")+w1+"\n"+(n ? "1" : "0")+w2;
        if(write(fd[1], line.data(), line.size()) < 0) _exit(3);
        _exit(0);
    }
    close(fd[1]);
    std::string got;
    char buf[4096];
    ssize_t n;
    while((n = read(fd[0], buf, sizeof buf)) > 0) got.append(buf, (size_t)n);
    close(fd[0]);
    int st = 0;
    waitpid(c, &st, 0);
    return WIFEXITED(st) && !WEXITSTATUS(st) ? got : "";
}

int main(int argc, char** argv){
    if(argc < 4){ fprintf(stderr, "usage: nvcompLoadTest <case> <fake nvCOMP library> <scratch folder>\n"); return 2; }
    const std::string mode = argv[1], fake = argv[2], dir = argv[3];
    const char* realEnv = std::getenv("CPPZARR_NVCOMP_LIBRARY");
    const std::string real = realEnv ? realEnv : "";
    std::string why, version;

    if(mode == "forkfailed"){
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        if(gpuReadAvailable(why)){ printf("nvCOMP load test forkfailed skipped: the driver started with CUDA hidden\n"); return 0; }
        const std::string got = askChild();
        check(!got.empty() && got[0] == '0' && got.substr(1, got.find('\n')-1) == why && got.find("fork()") == std::string::npos,
              "a child of a parent whose driver did not start gives the parent's reason: "+why);
        return failures ? 1 : 0;
    }
    if(mode == "off") setenv("CPPZARR_NVCOMP", "0", 1);
    if(mode == "note" || mode == "strict" || mode == "race") setenv("CPPZARR_NVCOMP", "0", 1);
    else if(mode != "off") unsetenv("CPPZARR_NVCOMP");
    unsetenv("CPPZARR_GPU_STRICT");
    unsetenv("CPPZARR_GPU_WRITE_HOST");
    if(!gpuReadAvailable(why)){ printf("nvCOMP load test %s skipped: %s\n", mode.c_str(), why.c_str()); return 0; }
    if((mode == "fallback" || mode == "lazy" || mode == "strictwith" || mode == "racewith" || mode == "device") && real.empty()){
        printf("nvCOMP load test %s skipped: CPPZARR_NVCOMP_LIBRARY is not set\n", mode.c_str());
        return 0;
    }
    A = api(&why);
    if(!A){ printf("FAIL  api: %s\n", why.c_str()); return 1; }

    if(mode == "forkchild"){
        const std::string got = askChild();
        const size_t nl = got.find('\n');
        check(nl != std::string::npos && got[0] == '0' && got.find("fork()") < nl, "gpuReadAvailable in a child of a parent that started CUDA: "+got.substr(0, nl));
        check(nl != std::string::npos && got[nl+1] == '0' && got.find("fork()", nl) != std::string::npos, "gpuZarrNvcompVersion in that child");
        check(gpuReadAvailable(why), "the parent can still use the GPU");
        return failures ? 1 : 0;
    }
    if(mode == "refused" || mode == "refused7" || mode == "nofunctions"){
        unsetenv("CPPZARR_NVCOMP_LIBRARY");
        setenv("CPPZARR_TEST_FAKE_NVCOMP", mode == "refused" ? "4200" : mode == "refused7" ? "7000" : "6100", 1);
        gpuSetNvcompLibrary(fake);
        const bool ok = gpuZarrNvcompVersion(version, why);
        if(ok){
            // (a system nvCOMP on the library path, found after the fake one was refused)
            check((version[0] == '5' || version[0] == '6') && version[1] == '.', "the system's nvCOMP "+version+" was used after the fake one");
        }
        else{
            const std::string want = mode == "refused" ? "4.2.0" : mode == "refused7" ? "7.0.0" : "6.1.0";
            const bool said = why.find(want) != std::string::npos && why.find(fake) != std::string::npos &&
                              why.find(mode == "nofunctions" ? "lacks the functions" : "5 or 6") != std::string::npos;
            check(said && version.empty(), mode+": "+why);
        }
        std::string v2, w2;
        check(gpuZarrNvcompVersion(v2, w2) == ok && v2 == version && w2 == why, "the same answer the second time");
        check(!mapped(fake), "the refused library is closed");
        return failures ? 1 : 0;
    }
    if(mode == "fallback"){
        gpuSetNvcompLibrary(fake);
        const bool ok = gpuZarrNvcompVersion(version, why);
        check(ok && (version[0] == '5' || version[0] == '6') && version[1] == '.' && why.empty(), "fallback: "+(ok ? version : why));
        check(!mapped(fake) && nvcompMapped(), "the refused library is closed, the other one loaded");
        return failures ? 1 : 0;
    }
    if(mode == "off"){
        const bool ok = gpuZarrNvcompVersion(version, why);
        check(!ok && version.empty() && why.find("CPPZARR_NVCOMP=0") != std::string::npos, "off: "+why);
        std::string v2, w2;
        check(!gpuZarrNvcompVersion(v2, w2) && w2 == why, "the same answer the second time");
        check(!nvcompMapped(), "no nvCOMP is loaded");
        return failures ? 1 : 0;
    }

    // ---- the arrays of the cases that read and write, and the context they do it in
    {
        CUdevice dev = 0;
        if(A->cuDeviceGet(&dev, 0) || A->cuDevicePrimaryCtxRetain(&ctx, dev) || A->cuCtxSetCurrent(ctx)){ printf("FAIL  no context\n"); return 1; }
    }
    struct Kind { const char* name; const char* cname; const char* id; };
    const Kind kinds[] = {{"none", "none", "blosc"}, {"blosclz", "blosclz", "blosc"}, {"zstd", "zstd", "blosc"}, {"lz4", "lz4", "blosc"},
                          {"zstdcodec", "zstd", "zstd"}, {"gzip", "gzip", "gzip"}};
    auto path = [&](const std::string &k, const char* tag){ return dir+"/nvl_"+mode+"_"+k+"_"+tag+".zarr"; };
    std::vector<uint16_t> data = someData(1);
    for(const Kind &k : kinds){
        if(!makeArray(path(k.name, "r"), k.cname, k.id) || !cpuWrite(path(k.name, "r"), data)){ printf("FAIL  could not write %s\n", k.name); return 1; }
        if(!makeArray(path(k.name, "c"), k.cname, k.id) || !makeArray(path(k.name, "g"), k.cname, k.id)) return 1;
    }
    std::string err;
    // A GPU write of the kind's array and a CPU write of the same data: both work and the arrays hold the same
    // files; with sameBytes, each file the same bytes
    auto writes = [&](const std::string &k, const bool sameBytes, const std::string &label){
        std::vector<uint16_t> d = someData(2);
        std::string e;
        const bool wrote = cpuWrite(path(k, "c"), d) && !gpuWrite(path(k, "g"), d, e);
        const auto fc = chunkFiles(path(k, "c")), fg = chunkFiles(path(k, "g"));
        bool same = wrote && fc.size() == fg.size() && !fc.empty();
        for(size_t i = 0; same && i < fc.size(); i++) same = fc[i].first == fg[i].first && (!sameBytes || fc[i].second == fg[i].second);
        // (read back on the CPU: a GPU read of it could load nvCOMP, or say the note)
        bool back = same;
        if(back){
            zarr Z(path(k, "g"));
            std::vector<uint16_t> got(elems, 0);
            Z.set_chunkInfo(zero, shape);
            back = !parallelReadZarr(Z, got.data(), zero, shape, shape, 16, true, false, false) && got == d;
        }
        check(back, label+(wrote ? (same ? "" : ": other files than the CPU writer's") : ": "+e));
    };
    Stderr captured(dir+"/nvl_"+mode+"_stderr.txt");

    if(mode == "lazy"){
        check(!nvcompMapped(), "nvCOMP is not loaded by gpuReadAvailable");
        check(!gpuRead(path("none", "r"), err) && !gpuRead(path("blosclz", "r"), err), "reads of uncompressed and blosclz chunks "+err);
        writes("gzip", true, "a write of a gzip array");
        setenv("CPPZARR_GPU_WRITE_HOST", "1", 1);
        writes("zstd", true, "a write of a zstd array through host memory");
        unsetenv("CPPZARR_GPU_WRITE_HOST");
        check(!nvcompMapped(), "nvCOMP is not loaded by them");
        {
            std::string v, w;
            check(!gpuZarrNvcompVersion(v, w, false) && v.empty() && w.empty() && !nvcompMapped(),
                  "gpuZarrNvcompVersion without loading: nothing known yet, nothing loaded");
        }
        check(!gpuRead(path("zstd", "r"), err), "a read of zstd chunks "+err);
        check(nvcompMapped(), "nvCOMP is loaded by it");
        {
            std::string v, w;
            check(gpuZarrNvcompVersion(v, w, false) && !v.empty() && w.empty(), "gpuZarrNvcompVersion without loading: "+v+w);
        }
        check(gpuZarrNvcompVersion(version, why) && !version.empty(), "gpuZarrNvcompVersion: "+version+why);
        check(captured.notes() == 0, "nothing said about nvCOMP on stderr");
    }
    else if(mode == "note"){
        check(!gpuRead(path("none", "r"), err) && !gpuRead(path("blosclz", "r"), err), "reads of uncompressed and blosclz chunks "+err);
        writes("gzip", true, "a write of a gzip array");
        writes("none", false, "a write of an uncompressed array");
        setenv("CPPZARR_GPU_WRITE_HOST", "1", 1);
        writes("zstd", true, "a write of a zstd array through host memory");
        unsetenv("CPPZARR_GPU_WRITE_HOST");
        check(captured.notes() == 0, "they say nothing about nvCOMP");
        {
            std::string v, w;
            check(!gpuZarrNvcompVersion(v, w, false) && v.empty() && w.empty(), "gpuZarrNvcompVersion without loading, before: "+w);
        }
        check(!gpuRead(path("zstd", "r"), err), "a read of zstd chunks without nvCOMP "+err);
        {
            std::string v, w;
            check(!gpuZarrNvcompVersion(v, w, false) && v.empty() && w.find("CPPZARR_NVCOMP=0") != std::string::npos,
                  "gpuZarrNvcompVersion without loading, after: "+w);
        }
        const std::string said = captured.text();
        check(captured.notes() == 1 && said.find("cpp-zarr: nvCOMP is not available (") != std::string::npos &&
              said.find("CPPZARR_NVCOMP=0") != std::string::npos && said.find("on the CPU") != std::string::npos, "it says so once: "+said);
        check(!gpuRead(path("zstd", "r"), err) && !gpuRead(path("lz4", "r"), err) && !gpuRead(path("zstdcodec", "r"), err) &&
              !gpuRead(path("gzip", "r"), err), "more reads of zstd, lz4, zstd codec and gzip chunks "+err);
        writes("zstd", true, "a write of a zstd array holds the CPU writer's bytes");
        writes("lz4", true, "a write of an lz4 array holds the CPU writer's bytes");
        writes("zstdcodec", true, "a write of a zstd codec array holds the CPU writer's bytes");
        check(captured.notes() == 1, "and nothing more is said");
        check(!gpuZarrNvcompVersion(version, why) && !nvcompMapped(), "no nvCOMP was loaded");
    }
    else if(mode == "strict"){
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        check(!gpuRead(path("none", "r"), err) && !gpuRead(path("blosclz", "r"), err), "strict: reads of uncompressed and blosclz chunks "+err);
        writes("gzip", true, "strict: a write of a gzip array");
        writes("none", false, "strict: a write of an uncompressed array");
        auto named = [](const std::string &e){
            return e.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0 && e.find("CPPZARR_GPU_STRICT") != std::string::npos && e.find("nvCOMP is not available") != std::string::npos &&
                   e.find("CPPZARR_NVCOMP=0") != std::string::npos;
        };
        for(const char* k : {"zstd", "lz4", "zstdcodec", "gzip"}){
            err.clear();
            check(gpuRead(path(k, "r"), err) == 1 && named(err), std::string("strict: a read of ")+k+" chunks fails: "+err);
        }
        for(const char* k : {"zstd", "lz4", "zstdcodec"}){
            err.clear();
            std::vector<uint16_t> d = someData(3);
            check(gpuWrite(path(k, "g"), d, err) == 1 && named(err) && chunkFiles(path(k, "g")).empty(),
                  std::string("strict: a write of a ")+k+" array fails and stores nothing: "+err);
        }
        check(captured.notes() == 0, "strict: nothing said on stderr");
        unsetenv("CPPZARR_GPU_STRICT");
        check(!gpuRead(path("zstd", "r"), err) && captured.notes() == 1, "without the variable the read works, and says the note "+err);
    }
    else if(mode == "strictwith"){
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        check(!gpuRead(path("zstd", "r"), err) && !gpuRead(path("lz4", "r"), err) && !gpuRead(path("gzip", "r"), err), "strict, with nvCOMP: reads "+err);
        writes("zstd", false, "strict, with nvCOMP: a write of a zstd array");
        check(gpuZarrNvcompVersion(version, why) && nvcompMapped(), "nvCOMP "+version+why+" is in use");
        check(captured.notes() == 0, "nothing said on stderr");
    }
    else if(mode == "device"){
        const bool nv = gpuZarrNvcompVersion(version, why);
        CUdevice dev = 0;
        int major = 0, minor = 0;
        A->cuDeviceGet(&dev, 0);
        A->cuDeviceGetAttribute(&major, 75, dev);
        A->cuDeviceGetAttribute(&minor, 76, dev);
        const bool runs = A->nv.cudaVersion < 13000 || major*10+minor >= 75;
        printf("nvCOMP %s, built with CUDA %u, on a GPU of compute capability %d.%d: %s\n", A->nv.version, A->nv.cudaVersion, major, minor,
               runs ? "runs" : "does not run");
        check(nv == runs && (runs ? why.empty() : why.find("does not run on this GPU") != std::string::npos &&
                                                  why.find("CUDA 13") != std::string::npos), "gpuZarrNvcompVersion: "+version+why);
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        err.clear();
        const int r = gpuRead(path("zstd", "r"), err);
        if(runs) check(r == 0, "strict: a read of zstd chunks works "+err);
        else check(r == 1 && err.find("CPPZARR_GPU_STRICT") != std::string::npos && err.find("does not run on this GPU") != std::string::npos,
                   "strict: a read of zstd chunks fails, naming why: "+err);
        unsetenv("CPPZARR_GPU_STRICT");
        check(captured.notes() == 0, "nothing said on stderr so far");
        err.clear();
        check(!gpuRead(path("zstd", "r"), err) && !gpuRead(path("lz4", "r"), err), "reads of zstd and lz4 chunks "+err);
        writes("zstd", !runs, runs ? "a write of a zstd array" : "a write of a zstd array holds the CPU writer's bytes");
        const std::string said = captured.text();
        check(runs ? captured.notes() == 0 : captured.notes() == 1 && said.find("does not run on this GPU") != std::string::npos,
              runs ? "no note" : "the note once, naming why: "+said);
    }
    else if(mode == "race" || mode == "racewith"){
        const int n = 8;
        std::vector<int> r(n, -1);
        std::vector<std::string> e(n);
        std::vector<std::thread> threads;
        for(int i = 0; i < n; i++) threads.emplace_back([&, i]{
            if(A->cuCtxSetCurrent(ctx)){ e[i] = "no context"; return; }
            r[i] = gpuRead(path(i % 2 ? "zstd" : "lz4", "r"), e[i]);
        });
        for(auto &t : threads) t.join();
        bool all = true;
        std::string errs;
        for(int i = 0; i < n; i++){ all = all && r[i] == 0; errs += e[i]; }
        check(all, std::to_string(n)+" first reads of zstd and lz4 chunks at once "+errs);
        if(mode == "race") check(captured.notes() == 1 && !nvcompMapped(), "the note is said once, and no nvCOMP is loaded");
        else check(captured.notes() == 0 && nvcompMapped(), "nvCOMP is loaded, and nothing is said");
    }
    else{
        fprintf(stderr, "unknown case %s\n", mode.c_str());
        return 2;
    }
    for(const Kind &k : kinds) for(const char* tag : {"r", "c", "g"}){ std::error_code ec; fs::remove_all(path(k.name, tag), ec); }
    return failures ? 1 : 0;
}
