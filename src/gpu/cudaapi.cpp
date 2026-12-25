#include "cudaapi.h"
#include "../atend.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#ifdef _WIN32
// (without windows.h's min and max macros, which the std::min and std::max calls would expand)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "../pathutil.h"
#else
#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#endif
#include <pthread.h>
#include <unistd.h>
#endif

namespace czcuda {
namespace {

void* openLibrary(const std::string &name){
#ifdef _WIN32
    // (a path in UTF-8, as the library takes every path, so that one with names in any script loads: a
    // bare file name is searched for as before)
    return (void*)LoadLibraryW(widePath(name).c_str());
#else
    return dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

// Why the last openLibrary failed (the loader's text)
std::string openError(){
#ifdef _WIN32
    return "error "+std::to_string((unsigned long long)GetLastError());
#else
    const char* e = dlerror();
    return e ? e : "unknown error";
#endif
}

void closeLibrary(void* lib){
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

void* symbol(void* lib, const char* name){
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

// The first 8 bytes of the GNU build id of the library that function is in, as one big-endian number, from the notes of its
// loaded file; 0: it has none, or this is not Linux
uint64_t buildOf(const void* function){
#ifdef __linux__
    struct Look { uint64_t function, id; } look = {(uint64_t)(uintptr_t)function, 0};
    dl_iterate_phdr([](dl_phdr_info* o, size_t, void* arg) -> int {
        Look &l = *static_cast<Look*>(arg);
        // (whether a loaded segment of the file holds the n bytes at address at, as the file counts addresses)
        auto loaded = [&](const uint64_t at, const uint64_t n){
            for(int i = 0; i < o->dlpi_phnum; i++){
                const ElfW(Phdr) &p = o->dlpi_phdr[i];
                if(p.p_type == PT_LOAD && at >= p.p_vaddr && n <= p.p_filesz && at-p.p_vaddr <= p.p_filesz-n) return true;
            }
            return false;
        };
        if(l.function < o->dlpi_addr || !loaded(l.function-o->dlpi_addr, 1)) return 0;
        for(int i = 0; i < o->dlpi_phnum; i++){
            const ElfW(Phdr) &p = o->dlpi_phdr[i];
            if(p.p_type != PT_NOTE || !loaded(p.p_vaddr, p.p_filesz)) continue;
            const char* const notes = reinterpret_cast<const char*>((uintptr_t)(o->dlpi_addr+p.p_vaddr));
            const uint64_t align = p.p_align == 8 ? 8 : 4;
            for(uint64_t at = 0; at+sizeof(ElfW(Nhdr)) <= p.p_filesz; ){
                ElfW(Nhdr) h;
                std::memcpy(&h, notes+at, sizeof(h));
                const uint64_t name = at+sizeof(h), desc = (name+h.n_namesz+align-1)/align*align;
                if(desc+h.n_descsz > p.p_filesz) break;
                if(h.n_type == NT_GNU_BUILD_ID && h.n_namesz == 4 && !std::memcmp(notes+name, "GNU", 4) && h.n_descsz >= 8){
                    for(int k = 0; k < 8; k++) l.id = l.id << 8 | (uint8_t)notes[desc+k];
                    return 1;
                }
                at = (desc+h.n_descsz+align-1)/align*align;
            }
        }
        return 1;
    }, &look);
    return look.id;
#else
    (void)function;
    return 0;
#endif
}

// (the driver's table and the texts, which calls read without a lock, are never destroyed: see atend.h. No AtEnd: they hold a
// few hundred bytes at most, once a process, and the driver, nvCOMP and cuFile, once loaded, stay loaded too)
struct Lasting {
    Api loaded;
    std::string nvcompPathSet, failure, nvFailure, nvNotedWhy, cufilePathSet, cufileFailure;
    Cufile cufileLoaded;
};
Room<Lasting> lastingRoom;
Lasting &lasting = *new (lastingRoom.bytes) Lasting();
std::mutex loadMutex;
std::string &nvcompPathSet = lasting.nvcompPathSet;
std::atomic<bool> tried{false};
std::atomic<bool> loading{false};    // (api() is loading the driver, under loadMutex)
Api &loaded = lasting.loaded;
// (set once, under loadMutex, after loadedBy: read without it, since a load of nvCOMP holds it for as long as the file takes)
std::atomic<const Api*> result{nullptr};
std::string &failure = lasting.failure;
// nvCOMP: 0 not tried yet, 1 loaded into `loaded`, 2 not found or not usable (nvFailure says why,
// and is not changed once the state is 2)
std::atomic<int> nvState{0};
std::string &nvFailure = lasting.nvFailure;
#ifndef _WIN32
// The process that loaded the driver: in a child made by fork() after that, CUDA cannot be used
pid_t loadedBy = 0;
#endif

// Whether this process is a child made by fork(), and whether the parent was loading the driver
// then: set by a handler registered as the library loads, which also makes loadMutex anew in the
// child (another thread of the parent may have held it; it is not held across fork() as the pools'
// locks are, see ForkSafety, since the driver forks from inside cuInit where the device files are
// missing, to run nvidia-modprobe, while api() holds it). A load that had failed in the parent
// stays failed, with its reason.
std::atomic<bool> forkChild{false};
bool loadCutShort = false;
#ifndef _WIN32
struct ForkChildFlag {
    ForkChildFlag(){
        pthread_atfork(nullptr, nullptr, [](){
            forkChild.store(true, std::memory_order_relaxed);
            // (loading, or between api()'s marking it tried and starting: a load that failed has its reason)
            if(loading.load() || (tried.load() && !result.load() && failure.empty())) loadCutShort = true;
            new (&loadMutex) std::mutex();
        });
    }
} forkChildFlag;
#endif

const char* const forkMessage = "CUDA cannot be used in a child made by fork() after the parent used CUDA (start such processes "
                                "with the spawn or forkserver method, or fork them before the parent's first use of the GPU)";

// (in a child made by fork() after this process loaded the driver: false)
bool sameProcess(){
#ifdef _WIN32
    return true;
#else
    return getpid() == loadedBy;
#endif
}

template <typename F>
bool get(void* lib, F &f, const char* name){
    f = reinterpret_cast<F>(symbol(lib, name));
    return f != nullptr;
}

const char* const codecNames[NCodecs] = {"Zstd", "LZ4", "Deflate", "Gzip", "Snappy"};

bool loadDriver(Api &a, std::string &why){
#ifdef _WIN32
    void* lib = openLibrary("nvcuda.dll");
#else
    void* lib = openLibrary("libcuda.so.1");
#endif
    if(!lib){
        why = "no NVIDIA driver (libcuda) was found";
        return false;
    }
    bool ok = get(lib, a.cuInit, "cuInit") && get(lib, a.cuDriverGetVersion, "cuDriverGetVersion") &&
              get(lib, a.cuGetErrorString, "cuGetErrorString") && get(lib, a.cuPointerGetAttribute, "cuPointerGetAttribute") &&
              get(lib, a.cuCtxGetCurrent, "cuCtxGetCurrent") && get(lib, a.cuCtxSetCurrent, "cuCtxSetCurrent") &&
              get(lib, a.cuDeviceGet, "cuDeviceGet") && get(lib, a.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
              get(lib, a.cuCtxPushCurrent, "cuCtxPushCurrent_v2") &&
              get(lib, a.cuCtxPopCurrent, "cuCtxPopCurrent_v2") && get(lib, a.cuCtxGetDevice, "cuCtxGetDevice") &&
              get(lib, a.cuDeviceGetAttribute, "cuDeviceGetAttribute") && get(lib, a.cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
              get(lib, a.cuModuleGetFunction, "cuModuleGetFunction") && get(lib, a.cuLaunchKernel, "cuLaunchKernel") &&
              get(lib, a.cuMemAlloc, "cuMemAlloc_v2") && get(lib, a.cuMemFree, "cuMemFree_v2") &&
              get(lib, a.cuMemGetInfo, "cuMemGetInfo_v2") && get(lib, a.cuMemHostAlloc, "cuMemHostAlloc") &&
              get(lib, a.cuMemFreeHost, "cuMemFreeHost") && get(lib, a.cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2") &&
              get(lib, a.cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2") && get(lib, a.cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2") &&
              get(lib, a.cuMemsetD8Async, "cuMemsetD8Async") && get(lib, a.cuStreamSynchronize, "cuStreamSynchronize") &&
              get(lib, a.cuStreamCreate, "cuStreamCreate") &&
              get(lib, a.cuStreamWaitEvent, "cuStreamWaitEvent") && get(lib, a.cuStreamQuery, "cuStreamQuery") && get(lib, a.cuEventCreate, "cuEventCreate") &&
              get(lib, a.cuEventRecord, "cuEventRecord") && get(lib, a.cuEventSynchronize, "cuEventSynchronize") &&
              get(lib, a.cuEventQuery, "cuEventQuery") && get(lib, a.cuEventDestroy, "cuEventDestroy_v2") &&
              get(lib, a.cuEventElapsedTime, "cuEventElapsedTime");
    if(ok && !get(lib, a.cuDevicePrimaryCtxReset, "cuDevicePrimaryCtxReset_v2")) a.cuDevicePrimaryCtxReset = nullptr;
    // (stream capture: optional, see cudaapi.h; a driver without them has nothing to guard against)
    if(ok){
        if(!get(lib, a.cuThreadExchangeStreamCaptureMode, "cuThreadExchangeStreamCaptureMode")) a.cuThreadExchangeStreamCaptureMode = nullptr;
        if(!get(lib, a.cuStreamIsCapturing, "cuStreamIsCapturing")) a.cuStreamIsCapturing = nullptr;
        if(!get(lib, a.cuModuleGetLoadingMode, "cuModuleGetLoadingMode")) a.cuModuleGetLoadingMode = nullptr;
        if(!get(lib, a.cuStreamBeginCapture, "cuStreamBeginCapture_v2")) a.cuStreamBeginCapture = nullptr;
        if(!get(lib, a.cuStreamEndCapture, "cuStreamEndCapture")) a.cuStreamEndCapture = nullptr;
        if(!get(lib, a.cuGraphInstantiate, "cuGraphInstantiateWithFlags")) a.cuGraphInstantiate = nullptr;
        if(!get(lib, a.cuGraphLaunch, "cuGraphLaunch")) a.cuGraphLaunch = nullptr;
        if(!get(lib, a.cuGraphExecDestroy, "cuGraphExecDestroy")) a.cuGraphExecDestroy = nullptr;
        if(!get(lib, a.cuGraphDestroy, "cuGraphDestroy")) a.cuGraphDestroy = nullptr;
        static const char* const roomNames[8] = {"cuMemAddressReserve", "cuMemAddressFree", "cuMemCreate", "cuMemRelease", "cuMemMap", "cuMemUnmap", "cuMemSetAccess",
                                                 "cuMemGetAllocationGranularity"};
        for(int k = 0; k < 8; k++) get(lib, a.roomCalls[k], roomNames[k]);
    }
    if(!ok){
        why = "the NVIDIA driver (libcuda) lacks functions cpp-zarr needs: it may be too old";
        return false;
    }
    const CUresult r = a.cuInit(0);
    if(!r && a.cuDriverGetVersion(&a.driverVersion)) a.driverVersion = 0;
    if(r){
        // (CUDA_ERROR_NOT_INITIALIZED and CUDA_ERROR_DEINITIALIZED in a child made by fork(): the parent had
        // started CUDA, with this library or another)
        if((r == 3 || r == 4) && forkChild.load(std::memory_order_relaxed)){
            why = forkMessage;
            return false;
        }
        const char* s = nullptr;
        a.cuGetErrorString(r, &s);
        why = std::string("the NVIDIA driver could not start (") + (s ? s : "error "+std::to_string(r)) + ")";
        // (CUDA_ERROR_NOT_INITIALIZED where this library was loaded after the fork, so that its handler did not
        // see it: most likely the same cause)
        if(r == 3) why += ": if this process is a child made by fork() after its parent used CUDA, CUDA cannot be used "
                          "in it (start such processes with the spawn or forkserver method)";
        return false;
    }
    return true;
}

// nvCOMP's properties (nvcompProperties_t: its version as major * 1000 + minor * 100 + patch, then the
// CUDA runtime's version it was built with, 8 bytes in all: nvCOMP 5.1.0, 5.3.0, 6.0.0 and 6.1.0 write
// 5100, 5300, 6000 and 6100, and 12090; the room after them is for a version that writes more)
struct NvcompProperties { uint32_t version; uint32_t cudartVersion; uint8_t more[248]; };

// nvCOMP's functions from lib (opened from path) into t, with its version, if it is one cpp-zarr takes
bool useNvcomp(NvcompApi &t, void* lib, const std::string &path, int &major, std::string &why){
    // Versions 5 and 6 only, the ones whose calls cpp-zarr makes (by the version it reports: the
    // functions' names alone do not tell nvCOMP 4's and 6's compression calls apart, nor a later
    // version's)
    int (*getProperties)(NvcompProperties*) = nullptr;
    NvcompProperties props{};
    if(!get(lib, getProperties, "nvcompGetProperties") || getProperties(&props) || !props.version){
        why = "the nvCOMP found ("+path+") does not report its version: cpp-zarr needs nvCOMP 5 or 6";
        return false;
    }
    major = (int)(props.version/1000);
    const std::string version = std::to_string(major)+"."+std::to_string((int)(props.version/100 % 10))+"."+std::to_string((int)(props.version % 100));
    std::strncpy(t.version, version.c_str(), sizeof(t.version)-1);
    t.versionNumber = props.version;
    t.build = buildOf(reinterpret_cast<const void*>(getProperties));
    t.cudaVersion = props.cudartVersion;
    if(major != 5 && major != 6){
        why = "the nvCOMP found ("+path+") is version "+version+", and cpp-zarr needs nvCOMP 5 or 6";
        return false;
    }
    // Decompression: each codec's temporary memory size as the version asks for it (nvCOMP 6:
    // ...GetTempSize, which takes a stream; nvCOMP 5: ...GetTempSizeAsync), and its alignments
    for(int c = 0; c < NCodecs; c++){
        const std::string n = std::string("nvcompBatched")+codecNames[c]+"Decompress";
        const bool ok = get(lib, t.alignments[c], (n+"GetRequiredAlignments").c_str()) && get(lib, t.decompressAsync[c], (n+"Async").c_str()) &&
                        (major >= 6 ? get(lib, t.tempSize6[c], (n+"GetTempSize").c_str()) : get(lib, t.tempSize5[c], (n+"GetTempSizeAsync").c_str()));
        t.decAlign[c] = {1, 1, 1};
        if(!ok){
            t.alignments[c] = nullptr;
            t.decompressAsync[c] = nullptr;
            t.tempSize6[c] = nullptr;
            t.tempSize5[c] = nullptr;
            continue;
        }
        NvcompOpts o{};
        if(t.alignments[c](o, &t.decAlign[c])) t.decAlign[c] = {1, 1, 1};
    }
    if(!t.decompressAsync[Zstd]){
        why = "the nvCOMP found ("+path+", version "+version+") lacks the functions cpp-zarr calls";
        return false;
    }
    // (compression, for GPU writes: each codec's temporary memory size as this nvCOMP version asks
    // for it)
    for(int c = 0; c < NCodecs; c++){
        const std::string n = std::string("nvcompBatched")+codecNames[c]+"Compress";
        bool ok = get(lib, t.compressAsync[c], (n+"Async").c_str()) && get(lib, t.compMaxOutput[c], (n+"GetMaxOutputChunkSize").c_str()) &&
                  get(lib, t.compAlignments[c], (n+"GetRequiredAlignments").c_str());
        if(major >= 6) ok = ok && get(lib, t.compTempSize6[c], (n+"GetTempSize").c_str());
        else ok = ok && get(lib, t.compTempSize5[c], (n+"GetTempSizeAsync").c_str());
        if(!ok){
            t.compressAsync[c] = nullptr;
            t.compTempSize6[c] = nullptr;
            t.compTempSize5[c] = nullptr;
        }
    }
    return true;
}

// The first candidate that opens and is taken: nvCOMP's functions (and its version) into t, with where it was
// loaded from and its major version; why: why none was
bool loadNvcomp(NvcompApi &t, std::string &path, int &major, std::string &why){
    // (CPPZARR_NVCOMP=0: no nvCOMP is loaded, as where none is installed)
    const char* off = std::getenv("CPPZARR_NVCOMP");
    if(off && !std::strcmp(off, "0")){
        why = "nvCOMP is turned off (CPPZARR_NVCOMP=0)";
        return false;
    }
    std::vector<std::string> names;
    if(!nvcompPathSet.empty()) names.push_back(nvcompPathSet);
    const char* env = std::getenv("CPPZARR_NVCOMP_LIBRARY");
    if(env && *env) names.push_back(env);
#ifdef _WIN32
    for(const char* n : {"nvcomp64_6.dll", "nvcomp_6.dll", "nvcomp64_5.dll", "nvcomp_5.dll", "nvcomp.dll"}) names.push_back(n);
#else
    for(const char* n : {"libnvcomp.so.6", "libnvcomp.so.5", "libnvcomp.so"}) names.push_back(n);
#endif
    // (each candidate that opens tried in turn: one that is refused is closed, and the next tried; a name given
    // twice, tried once)
    std::string refused;
    for(size_t k = 0; k < names.size(); k++){
        const std::string &n = names[k];
        if(std::find(names.begin(), names.begin()+k, n) != names.begin()+k) continue;
        void* lib = openLibrary(n);
        if(!lib){
            // (a file named by a path that is there but does not load: the loader's reason)
            const std::string err = openError();
            const bool path = n.find('/') != std::string::npos || n.find('\\') != std::string::npos;
            FILE* f = path ? std::fopen(n.c_str(), "rb") : nullptr;
            if(f){
                std::fclose(f);
                refused += (refused.empty() ? "" : "; ")+std::string("the nvCOMP at ")+n+" could not be loaded ("+err+")";
            }
            continue;
        }
        NvcompApi c{};
        std::string w;
        if(useNvcomp(c, lib, n, major, w)){
            t = c;
            path = n;
            return true;
        }
        closeLibrary(lib);
        refused += (refused.empty() ? "" : "; ")+w;
    }
    major = 0;
    // (how to get one, whether none was found or those found were refused)
    const char* const hint = "pip install \"cpp-zarr[gpu]\", or without pip set CPPZARR_NVCOMP_LIBRARY to the libnvcomp file of nvCOMP 5 or 6";
    why = !refused.empty() ? refused+" ("+hint+")" : std::string("nvCOMP was not found (")+hint+")";
    return false;
}

// Api::nvcomp
bool nvcompOnce(std::string* why){
    int st = nvState.load(std::memory_order_acquire);
    if(!st){
        std::lock_guard<std::mutex> g(loadMutex);
        st = nvState.load(std::memory_order_relaxed);
        if(!st){
            // (into `loaded`, whose driver functions other threads are reading, only once a candidate is
            // taken, and before the state says so)
            NvcompApi t{};
            std::string path;
            int major = 0;
            if(loadNvcomp(t, path, major, nvFailure)){
                loaded.nv = t;
                loaded.nvcompMajor = major;
                loaded.nvcompPath = path;
                st = 1;
            }
            else st = 2;
            nvState.store(st, std::memory_order_release);
        }
    }
    if(st != 1 && why) *why = nvFailure;
    return st == 1;
}

// Whether a GPU read or write of the process has gone to the CPU for want of nvCOMP, and its reason (written
// once, before the flag)
std::atomic<bool> nvNoted{false};
std::string &nvNotedWhy = lasting.nvNotedWhy;

// Api::noteNoNvcomp
void noteOnce(const std::string &why){
    static std::once_flag once;
    std::call_once(once, [&](){
        nvNotedWhy = why;
        nvNoted.store(true, std::memory_order_release);
        std::fprintf(stderr, "cpp-zarr: nvCOMP is not available (%s), so GPU reads and writes decompress and compress chunks "
                 "(blosc's zstd, lz4, zlib and snappy streams, and the zstd and gzip codecs) on the CPU, which can be much "
                 "slower; CPPZARR_GPU_STRICT=1 makes them fail instead\n", why.c_str());
    });
}

// Api::nvcompStatus
int nvcompStatus(std::string* why){
    if(nvNoted.load(std::memory_order_acquire)){
        if(why) *why = nvNotedWhy;
        return 2;
    }
    return nvState.load(std::memory_order_acquire) == 1 ? 1 : 0;
}

}  // namespace

void setNvcompLibrary(const std::string &path){
    std::lock_guard<std::mutex> g(loadMutex);
    if(!nvState.load()) nvcompPathSet = path;
}

const Api* api(std::string* why){
    // (loaded: no lock, so that no call waits here while another thread loads nvCOMP or cuFile under it. The Python binding
    // asks with the GIL held around every lent call)
    if(const Api* r = result.load(std::memory_order_acquire)){
        if(sameProcess()) return r;
        if(why) *why = forkMessage;
        return nullptr;
    }
    std::lock_guard<std::mutex> g(loadMutex);
    if(!tried){
        tried = true;
        // (straight into `loaded`, which nothing reads unless the load worked)
        loading = true;
        const bool ok = loadDriver(loaded, failure);
        loading = false;
        if(ok){
            for(int c = 0; c < NCodecs; c++) loaded.nv.decAlign[c] = {1, 1, 1};
            loaded.nvcomp = &nvcompOnce;
            loaded.noteNoNvcomp = &noteOnce;
            loaded.nvcompStatus = &nvcompStatus;
#ifndef _WIN32
            loadedBy = getpid();
#endif
            result.store(&loaded, std::memory_order_release);
        }
    }
    // (another thread may have loaded it while this one waited)
    const Api* r = result.load(std::memory_order_relaxed);
    if(r && !sameProcess()){
        if(why) *why = forkMessage;
        return nullptr;
    }
    if(!r && why) *why = loadCutShort ? std::string(forkMessage) : failure;
    return r;
}

const Api* apiIfLoaded(){
    const Api* r = result.load(std::memory_order_acquire);
    return r && sameProcess() ? r : nullptr;
}

CaptureRelaxed::CaptureRelaxed(const Api* api) : a(api) {
    if(!a || !a->cuThreadExchangeStreamCaptureMode) return;
    was = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
    set = a->cuThreadExchangeStreamCaptureMode(&was) == 0;
}

CaptureRelaxed::~CaptureRelaxed(){
    if(set) a->cuThreadExchangeStreamCaptureMode(&was);
}

namespace {
std::string &cufilePathSet = lasting.cufilePathSet;
bool cufileTried = false;
Cufile &cufileLoaded = lasting.cufileLoaded;
const Cufile* cufileResult = nullptr;
std::string &cufileFailure = lasting.cufileFailure;
}  // namespace

bool nvidiaFsLoaded(){
#ifdef _WIN32
    return false;
#else
    return access("/proc/driver/nvidia-fs/version", R_OK) == 0;
#endif
}

void setCufileLibrary(const std::string &path){
    std::lock_guard<std::mutex> g(loadMutex);
    if(!cufileTried) cufilePathSet = path;
}

const Cufile* cufile(std::string* why){
    std::lock_guard<std::mutex> g(loadMutex);
    if(!cufileTried){
        cufileTried = true;
    #ifdef _WIN32
        cufileFailure = "GPUDirect Storage is not available on Windows";
    #else
        std::vector<std::string> names;
        if(!cufilePathSet.empty()) names.push_back(cufilePathSet);
        const char* env = std::getenv("CPPZARR_CUFILE_LIBRARY");
        if(env && *env) names.push_back(env);
        for(const char* n : {"libcufile.so.0", "libcufile.so"}) names.push_back(n);
        // (cuFile calls shm_open without linking librt, where it is on glibc before 2.34, such as
        // RHEL 8's: loaded into the global scope first, or cuFile does not load from Python or MATLAB)
        dlopen("librt.so.1", RTLD_NOW | RTLD_GLOBAL);
        void* lib = nullptr;
        Cufile c;
        for(const auto &n : names){
            lib = openLibrary(n);
            if(lib){
                c.path = n;
                break;
            }
        }
        if(!lib) cufileFailure = "cuFile was not found (pip install nvidia-cufile-cu12, or set CPPZARR_CUFILE_LIBRARY to its libcufile)";
        else if(!(get(lib, c.driverOpen, "cuFileDriverOpen") && get(lib, c.handleRegister, "cuFileHandleRegister") &&
                  get(lib, c.handleDeregister, "cuFileHandleDeregister") && get(lib, c.bufRegister, "cuFileBufRegister") &&
                  get(lib, c.bufDeregister, "cuFileBufDeregister") && get(lib, c.read, "cuFileRead"))){
            cufileFailure = "the cuFile found ("+c.path+") lacks functions cpp-zarr needs";
        }
        else{
            // (on a thread of its own: opening cuFile's driver leaves a context of its own current,
            // which the caller's later calls would then have used, its stream created in it)
            CUfileError_t e{};
            // (and with that thread's capture mode relaxed, see CaptureRelaxed: opening it allocates)
            std::thread t([&](){ const CaptureRelaxed relaxed(result); e = c.driverOpen(); });
            t.join();
            if(e.err) cufileFailure = "cuFile's driver could not be opened (cuFile error "+std::to_string(e.err)+")";
            else{
                c.nvfs = nvidiaFsLoaded();
                cufileLoaded = c;
                cufileResult = &cufileLoaded;
            }
        }
    #endif
    }
    if(!cufileResult && why) *why = cufileFailure;
    return cufileResult;
}

std::string errorText(const Api* a, CUresult r){
    const char* s = nullptr;
    if(a && a->cuGetErrorString) a->cuGetErrorString(r, &s);
    return s ? std::string(s) : "CUDA error "+std::to_string(r);
}

}  // namespace czcuda
