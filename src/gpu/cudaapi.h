// The CUDA driver API and nvCOMP, loaded when a GPU read or write first needs them (internal to
// the library, not installed). cpp-zarr builds and runs without either: only GPU reads and writes
// need the driver, and nvCOMP is loaded when one of them first has streams for it (without nvCOMP
// those are decoded and encoded on the host).
// (The driver API works in whatever context the caller's GPU memory belongs to, the one CUDA
// runtime users such as PyTorch, CuPy and MATLAB share, whatever CUDA version they use.)
#ifndef CPPZARR_CUDAAPI_H
#define CPPZARR_CUDAAPI_H
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <mutex>
#include <string>

namespace czcuda {

typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef void* CUstream;
typedef void* CUevent;
typedef unsigned long long CUdeviceptr;

// nvCOMP's decompression and compression options for each of its codecs: 64 bytes, all zeros the
// defaults (but gzip compression's first field, its algorithm, which is 1 by default)
struct NvcompOpts { int backend; int a; int b; char reserved[52]; };
static_assert(sizeof(NvcompOpts) == 64, "nvCOMP's options are 64 bytes");
struct NvcompAlignments { size_t input, output, temp; };

// The codecs nvCOMP decompresses for cpp-zarr
enum Codec { Zstd = 0, LZ4 = 1, Deflate = 2, Gzip = 3, Snappy = 4, NCodecs = 5 };

// nvCOMP's functions, per codec (null for one the loaded nvCOMP does not have): plain data, taken as a
// whole from the candidate library that is used
struct NvcompApi {
    int (*decompressAsync[NCodecs])(const void* const*, const size_t*, const size_t*, size_t*, size_t, void*, size_t,
                                    void* const*, NvcompOpts, int*, void*);
    // (nvCOMP 6: ...GetTempSize, which takes a stream; nvCOMP 5: ...GetTempSizeAsync, which does not)
    int (*tempSize6[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t, void*);
    int (*tempSize5[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t);
    int (*alignments[NCodecs])(NvcompOpts, NvcompAlignments*);
    // nvCOMP's compression (GPU writes), per codec (null for one the loaded nvCOMP does not compress)
    int (*compressAsync[NCodecs])(const void* const*, const size_t*, size_t, size_t, void*, size_t, void* const*, size_t*,
                                  NvcompOpts, int*, void*);
    // (nvCOMP 6: ...CompressGetTempSize, which takes a stream; nvCOMP 5: ...CompressGetTempSizeAsync)
    int (*compTempSize6[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t, void*);
    int (*compTempSize5[NCodecs])(size_t, size_t, NvcompOpts, size_t*, size_t);
    int (*compMaxOutput[NCodecs])(size_t, NvcompOpts, size_t*);
    int (*compAlignments[NCodecs])(NvcompOpts, NvcompAlignments*);
    // (each decompressor's alignments, which nvCOMP gives without a context: {1, 1, 1} for a codec it lacks)
    NvcompAlignments decAlign[NCodecs];
    // (its version as nvcompGetProperties gives it, "major.minor.patch", and the version of the CUDA it was
    // built with, as major * 1000 + minor * 10: 12090 for CUDA 12.9)
    char version[16];
    uint32_t versionNumber;          // (the same as nvcompGetProperties' number: 6100 for 6.1.0)
    // (the first 8 bytes of its file's GNU build id as one big-endian number, 0: none, or not Linux: two builds of one version
    // may need different work memory, see workVersion in gpureadzarr.cpp)
    uint64_t build;
    uint32_t cudaVersion;
};

struct Api {
    // driver
    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDriverGetVersion)(int*);
    CUresult (*cuGetErrorString)(CUresult, const char**);
    CUresult (*cuPointerGetAttribute)(void*, int, CUdeviceptr);
    CUresult (*cuCtxGetCurrent)(CUcontext*);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuDeviceGet)(CUdevice*, int);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult (*cuCtxPushCurrent)(CUcontext);
    CUresult (*cuCtxPopCurrent)(CUcontext*);
    CUresult (*cuCtxGetDevice)(CUdevice*);
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, int*, void**);
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, CUstream, void**, void**);
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemGetInfo)(size_t*, size_t*);
    CUresult (*cuMemHostAlloc)(void**, size_t, unsigned int);
    CUresult (*cuMemFreeHost)(void*);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamCreate)(CUstream*, unsigned int);
    CUresult (*cuStreamQuery)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuEventCreate)(CUevent*, unsigned int);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventQuery)(CUevent);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent);
    CUresult (*cuDevicePrimaryCtxReset)(CUdevice);   // (for tests; null when the driver lacks it)
    // Stream capture (CUDA graphs; null when the driver lacks them, as before CUDA 10.1): the calling thread's capture
    // mode exchanged (see CaptureRelaxed), and whether a stream is being captured (see checkCallerStream in
    // gpucommon.h)
    CUresult (*cuThreadExchangeStreamCaptureMode)(int*) = nullptr;
    CUresult (*cuStreamIsCapturing)(CUstream, int*) = nullptr;
    // Whether the driver loads a module's kernels at their first use (2, lazy) or all at once (1, eager,
    // as with CUDA_MODULE_LOADING=EAGER); null when the driver lacks it (see Ctx's eager)
    CUresult (*cuModuleGetLoadingMode)(int*) = nullptr;
    // (for tests; null when the driver lacks them: a capture begun in a mode and ended, its graph instantiated,
    // launched and destroyed)
    CUresult (*cuStreamBeginCapture)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, void**) = nullptr;
    CUresult (*cuGraphInstantiate)(void**, void*, unsigned long long) = nullptr;
    CUresult (*cuGraphLaunch)(void*, CUstream) = nullptr;
    CUresult (*cuGraphExecDestroy)(void*) = nullptr;
    CUresult (*cuGraphDestroy)(void*) = nullptr;
    // The virtual memory calls, for room behind the decoded blocks (roomCalls in gpucommon.h): each null when the driver lacks it
    void* roomCalls[8] = {};
    // nvCOMP: all null until nvcomp (below) has returned true, and for good when it returns false. No code
    // reads them before.
    NvcompApi nv;
    int nvcompMajor = 0;
    // (whether the warning about a CPPZARR_GPU_TIMEOUT that is not a number was given: once a process)
    mutable std::atomic<bool> timeoutWarned{false};
    // (a start of nvCOMP failed with its CUDA error in the process: nvCOMP returns such an error once more at its next
    // call, of any codec and in any context, which is then made again; see nvStartRetry in gpucommon.h)
    mutable std::atomic<bool> nvStale{false};
    // (the GPU reads and writes under way in the process: gpuReleaseBuffers frees nothing while there is one. Each
    // context counts its own for the frees a call makes, see Ctx's inFlight)
    mutable std::atomic<int> callsInFlight{0};
    // (the lock of the contexts' list, taken by every GPU read and write in context(), and by the frees of buffers:
    // see freeOrKeep and releaseGpuBuffers)
    mutable std::mutex ctxMutex;
    // (the slots set aside in the process, every context's: changed exactly where a context's lostCount changes; and the
    // contexts marked "cannot tell", whose call's work may still run with no slot set aside: see setAsideOnDevice in
    // gpucommon.h, which answers 0 at once while both are 0)
    mutable std::atomic<int> setAsideSlots{0}, cannotTellCtxs{0};
    // (the driver's CUDA version, cuDriverGetVersion's: 12080 for CUDA 12.8; 0 if it did not say)
    int driverVersion = 0;
    std::string nvcompPath;
    // Whether nvCOMP (version 5 or 6) is loaded into this table, loading it the first time it is asked
    // for: when a GPU read has streams nvCOMP would decompress, or a GPU write chunks it would compress
    // (and by gpuZarrNvcompVersion); why: the reason when not (not found, a version other than 5 or 6,
    // functions missing, turned off). (A function of cudaapi.cpp's own, reached through the table: the
    // library exports no name for it.)
    bool (*nvcomp)(std::string* why);
    // Prints, once in a process, that nvCOMP is not available (why) and that GPU reads and writes
    // decompress and compress on the CPU instead: called by a read or a write that does so for that
    // reason only. (Reached through the table too.)
    void (*noteNoNvcomp)(const std::string &why);
    // What is known of nvCOMP without loading it: 2 once a GPU read or write of the process has
    // decompressed or compressed on the CPU for want of nvCOMP (noteNoNvcomp was called; why: its reason),
    // 1 when nvCOMP is loaded and that has not happened, 0 otherwise. (Reached through the table too.)
    int (*nvcompStatus)(std::string* why);
    // (the process has one, never copied: a copy's constructor would be one more name the library exports)
    Api() = default;
    Api(const Api&) = delete;
    Api& operator=(const Api&) = delete;
};

// The calling thread's stream capture mode set to relaxed (CU_STREAM_CAPTURE_MODE_RELAXED) for the life of the object,
// and set back after it: every thread of the library has one around its CUDA calls (the GPU reads and writes, the
// frees of gpuReleaseBuffers, loading nvCOMP and cuFile, cuFile's calls on the readers' threads). While another thread
// captures a stream into a CUDA graph in global mode, which is CUDA's default and PyTorch's (torch.cuda.graph), a
// thread in the default mode is refused the calls the driver holds potentially unsafe beside a capture
// (CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED from cuMemAlloc, cuMemFree, cuEventQuery, cuStreamQuery and others), and
// each refusal invalidates that capture; a thread whose own capture is open is refused them too (global and
// thread-local modes). In relaxed mode they run: the library's work is on streams of its own, which nobody captures,
// and none of it belongs in the caller's graph. What CUDA forbids in every mode is checked for before anything is
// queued (checkCallerStream). (a null, or a driver without the function: nothing is changed. Defined out of line, in
// cudaapi.cpp: inlined into the readers' and writers' big functions, helpers change what else the compiler inlines
// there, see CPPZARR_NOINLINE in gpucommon.h.)
struct CaptureRelaxed {
    explicit CaptureRelaxed(const Api* api);
    ~CaptureRelaxed();
    CaptureRelaxed(const CaptureRelaxed&) = delete;
    CaptureRelaxed& operator=(const CaptureRelaxed&) = delete;
private:
    const Api* a;
    int was = 0;
    bool set = false;
};

// The loaded driver API, or nullptr with the reason in why (no NVIDIA driver, no GPU it can start
// on, or a child made by fork() after the parent had loaded it, where CUDA cannot be used). Loads
// once. nvCOMP is not loaded here: see Api::nvcomp.
const Api* api(std::string* why);

// The API if a GPU read or write has loaded it, without loading it (nullptr in a child made by
// fork() after the parent loaded it)
const Api* apiIfLoaded();

// Where to load nvCOMP from (a libnvcomp file), before it is first loaded (see Api::nvcomp): bindings
// that know where a pip-installed nvCOMP is (the nvidia-libnvcomp-cu12 package) set it. Otherwise
// CPPZARR_NVCOMP_LIBRARY, then the system's library path. A candidate of a version other than 5 or 6
// is closed and the next one tried. CPPZARR_NVCOMP=0: none is loaded.
void setNvcompLibrary(const std::string &path);

// A driver error's text
std::string errorText(const Api* a, CUresult r);

// GPUDirect Storage (cuFile, Linux), loaded when a GPU read first uses it: stored bytes read
// straight into GPU memory where the system has GDS (the nvidia-fs driver and a file system it
// supports, such as NFS over RDMA), without passing through host memory. Without nvidia-fs,
// cuFile's compatibility mode reads through host memory.
typedef void* CUfileHandle_t;
struct CUfileError_t { int err; CUresult cu_err; };
struct CUfileDescr_t { int type; union { int fd; void* handle; } handle; const void* fs_ops; };
struct Cufile {
    CUfileError_t (*driverOpen)();
    CUfileError_t (*handleRegister)(CUfileHandle_t*, CUfileDescr_t*);
    void (*handleDeregister)(CUfileHandle_t);
    CUfileError_t (*bufRegister)(const void*, size_t, int);
    CUfileError_t (*bufDeregister)(const void*);
    long long (*read)(CUfileHandle_t, void*, size_t, long long, long long);   // (ssize_t, off_t, off_t)
    bool nvfs = false;           // nvidia-fs is loaded: reads can go straight to GPU memory
    std::string path;
};

// Whether nvidia-fs, GDS's kernel driver, is loaded (Linux)
bool nvidiaFsLoaded();

// The loaded cuFile (its driver opened), or nullptr with the reason in why. Loads once.
const Cufile* cufile(std::string* why);

// Where to load cuFile from (a libcufile file), before the first GPU read: bindings that know where
// a pip-installed cuFile is (the nvidia-cufile-cu12 package) set it. Otherwise CPPZARR_CUFILE_LIBRARY,
// then the system's library path.
void setCufileLibrary(const std::string &path);

}  // namespace czcuda
#endif
