#ifndef GPUREADZARR_H
#define GPUREADZARR_H
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>
#include "zarr.h"

// The start of the error (errString) of a GPU read or write (gpuwritezarr.h) that failed because the GPU path could
// not run: no NVIDIA driver or GPU, a GPU older than compute capability 7.0, a child made by fork() after the parent
// used CUDA, a CUDA error, too little GPU or pinned host memory, nvCOMP failing to run or to start on that GPU, its GPU work not finished
// within CPPZARR_GPU_TIMEOUT or a wait for it that ended in a CUDA error, the work of an earlier call that timed out
// still running in the call's CUDA context, CPPZARR_GPU_STRICT with nvCOMP not usable, a stream that cannot be followed beside a CUDA graph capture
// (see gpuReadZarr), or a region beyond the GPU path's own size limits: the same data may well read or write on the
// CPU. The rest of the message is as without it. Errors about the data (a damaged chunk, a file that cannot be read)
// and the call's arguments do not start with it, but damaged data that makes nvCOMP fail with a CUDA error or hang
// comes back as such a failure. (The Python module raises cppzarr.GpuError for these, the MATLAB functions the
// identifier zarr:gpuError.)
#define CPPZARR_GPU_ERROR_PREFIX "GPU: "

// Reading regions of Zarr arrays straight into GPU memory (NVIDIA GPUs, CUDA). The chunks'
// stored bytes are read on the host, copied to the GPU as they are, decompressed there with
// nvCOMP (blosc's zstd, lz4, zlib and snappy streams with byte shuffle or none, and the zstd and
// gzip codecs; others are decompressed on the host) and put in place by the GPU: what the CPU reader
// gives, in GPU memory, for when the data is needed on the GPU anyway.
//
// Needs, at run time only, an NVIDIA GPU and its driver, which cpp-zarr loads on the first GPU
// read (it builds and runs without them), and for the codecs above nvCOMP 5 or 6 (pip install
// "nvidia-libnvcomp-cu12>=5,<7", or set CPPZARR_NVCOMP_LIBRARY to its libnvcomp file), which is
// loaded when a read first has streams for it. Without nvCOMP (not found, or a version other than
// 5 or 6) those streams are decompressed on the host too, into the same copy: the read gives the
// same values, often much more slowly, and the first read or write of a process that does so says
// it once on stderr ("cpp-zarr: nvCOMP is not available (why), ..."); gpuZarrNvcompVersion tells which
// nvCOMP is in use. nvCOMP's start in a CUDA context, at its first decompression or compression there, takes GPU memory
// that the driver never gives back (2 MiB, and for zstd decompression about 0.45 MiB a multiprocessor more): it is
// made only with 16 MiB free beyond the call's buffers (16 MiB and 0.5 MiB a multiprocessor for zstd decompression, 70
// MiB on an A100, 90 on a B200; more where the driver loads modules eagerly; in a context that is not the GPU's primary
// one the start can take more than that, and fail: see README.md), one call at a time in a context growing its
// GPU buffers or starting nvCOMP (the others wait, within the call's limit for its waits; a call whose wait ends with
// nvCOMP still to start does that codec's work on the host), zstd's decompressor, with less than 1 GiB free beyond all that,
// after a small module of the library's own took its share of that memory (a load that can be tried again, as nvCOMP's start cannot); a call whose buffers fit, once it has
// freed the library's idle buffers, and the start beside them does not (a call given lent memory is asked first to have
// its caller's allocator give its cache back: GpuZarrScratch's item 9), does those chunks' work on the CPU (said once on
// stderr, as without nvCOMP; a write: all of it, through host memory), and nvCOMP starts at a later call that finds the
// room (for a second after such a call where the start alone had no room, calls ask the free memory but make no room
// for it); a call whose buffers alone
// do not fit is short of GPU memory as below; a start that fails all the same is tried once more, then
// that codec's work in that context goes to the CPU, that call's too, for the life of the process (with
// CPPZARR_GPU_STRICT=1 the calls fail) (see README.md, "nvCOMP's start"). Supported on Linux for now: Windows builds include it, untested on a Windows
// GPU, and macOS has no NVIDIA GPUs (gpuReadAvailable says why a machine cannot read).
//
// Environment variables: CPPZARR_NVCOMP_LIBRARY (nvCOMP's library file); CPPZARR_NVCOMP (0: nvCOMP
// is not loaded, and its codecs are decompressed and compressed on the host); CPPZARR_GPU_STRICT (1:
// a read or write that would decompress or compress on the host for want of nvCOMP, or decompress there
// what nvCOMP reports an error for, or where a check of its output fails, fails instead,
// with the reason, also while GPU memory is too short for its start on a GPU or once it could not start there; a call
// given lent memory gets item 9's request first); CPPZARR_GPU_TIMEOUT
// (seconds a read waits for its own GPU work before it fails, timed from when the work queued on its
// stream before the call is done; 0 for no limit; by default 30 plus 1 per 50 MB of the read's outputs:
// nvCOMP can hang on damaged data); CPPZARR_GPU_PROFILE (each read prints where its
// time went, and its GPU buffers' sizes, to stderr); CPPZARR_GPU_PART_MB (a read goes to the GPU in up to 4 parts of at least
// this many MB of stored bytes, 32 by default, so that reading the next part overlaps the GPU's
// work on the one before; a read short of GPU memory cuts its parts down to a quarter of it); CPPZARR_GPU_READS (the files are read with at least this many threads
// at once, 128 by default: reading mostly waits on the storage; unset, on Linux, 7 beside the
// calling ones for files in memory, except on NFS; see Pool in gpu/gpucommon.h); CPPZARR_GPU_PART_MAX_MB (bigger
// reads go in parts of about this many MB (up to a chunk more), so that a read's own GPU buffers stay small next to its
// outputs). Not set: 64, but a read of more than 256 MB of zstd, blosc zstd or gzip chunks goes in parts of about a quarter
// of it, at most 256 MB, where the GPU has room for the buffers of two such parts and about a quarter more, and no other GPU
// read or write of the program is under way in its context (one that comes later: from its next part on in 64 MB). Where such a read met another call or found the room
// gone, also for its pinned host memory, or a read short of GPU memory let those buffers go, the next 15 such reads in that
// context go in parts of 64 MB, and the one after them looks again (or the first one after gpuReleaseBuffers). Reads in borrowed or lent
// memory and with GPUDirect Storage always go in parts of 64 MB.
//
// GPU memory: a read keeps the GPU buffers of its two parts in flight for the next call (the stored bytes, the
// decoded blocks and nvCOMP's own work memory, which is most of it: 1.1 GiB after a read of 1 GiB of uint16 in
// blosc zstd chunks on an A100, 2.3 GiB in large parts; gpuReleaseBuffers frees them; with room behind the decoded blocks, gpu/gpuroom.h, 16 MiB more, or 4 MiB where little is free, or 64 MiB beside 192 MiB of them and more, 84 with every kind), unless the caller lends it GPU memory for them
// (GpuZarrScratch, below: with CPPZARR_GPU_LEND=1 the Python wrapper lends PyTorch's and CuPy's memory). A read whose next part the GPU lacks the memory for
// lets its GPU work so far end, and goes on with one part in flight, the
// library's own idle buffers freed (when no other GPU read or write is under way in its CUDA context) and parts cut
// down to what the
// free memory holds, to a quarter of CPPZARR_GPU_PART_MB or one chunk at the least: the same values, more
// slowly. If its smallest part still has no room while other GPU reads or writes are under way in its context, it waits for
// them to end (all its waits together up to the time limit) and tries once more at each part that falls short, the rest
// in parts of their planned size again (GPU reads and
// writes that start meanwhile on its GPU (its CUDA context) wait at their start until it has made the buffers of a part
// after its turn: a read up to CPPZARR_GPU_TIMEOUT if set, else 30 s, a write up to its own time limit, 30 s and 1 s per
// 50 MB of its data by default, and those also where CPPZARR_GPU_TIMEOUT is 0: the gate always has a limit; then they go
// on, after the caller's stream is checked again for a capture begun meanwhile); then it goes on without GPU buffers: its
// chunks are decompressed on the CPU into its slot's pinned host memory, at most CPPZARR_GPU_PART_MAX_MB of stored and decoded
// bytes a part (or a chunk), and the kernels place the values straight from there. So does a read alone in its context that
// smaller parts cannot serve and that rounds could give to nvCOMP one chunk at a time only, or that would take the GPU eight
// decompressions or more, for less than 512 KiB of values each. With CPPZARR_GPU_STRICT=1 (unless
// its chunks are uncompressed), or a GpuZarrScratch (its caller can lend it memory), it fails with "GPU: Not enough GPU
// memory for this read (N MiB more needed, M MiB free, for its smallest part): ..." and what gives memory back, its GPU
// work finished and none of its GPU buffers kept (freed later while other calls are under way). (The frees a read short
// of memory makes wait for its CUDA context's other GPU work, as the frees at a call's end do: see gpuReadZarr.)
//
// GPUDirect Storage (Linux): where its nvidia-fs driver is loaded, the stored bytes are read with
// cuFile straight into GPU memory (pip install nvidia-cufile-cu12, or set CPPZARR_CUFILE_LIBRARY to
// its libcufile file; cuFile's own settings are in its cufile.json). CPPZARR_GDS=0 reads through
// host memory anyway, CPPZARR_GDS=1 reads with cuFile even without nvidia-fs (its compatibility
// mode, which reads through host memory itself: for testing).

// Whether GPU reads can run here: an NVIDIA GPU of compute capability 7.0 (Volta) or newer, the
// oldest its kernels are built for, and a driver that works, which this starts (a child made by fork()
// after it cannot use CUDA); if not, why. True when any of the devices CUDA shows this process (under
// CUDA_VISIBLE_DEVICES) is new enough: a read or write whose memory is on an older one fails with the
// same reason. nvCOMP is not needed for this (see above).
bool gpuReadAvailable(std::string &why);

// The nvCOMP that GPU reads and writes use: true with its version ("major.minor.patch", from
// nvcompGetProperties) in version, after loading it as a read with streams for it would (and the
// driver: see gpuReadAvailable), or false with why (no usable driver, nvCOMP not found, a version
// other than 5 or 6, functions missing, turned off with CPPZARR_NVCOMP=0, a child made by fork()
// after the parent used CUDA, or a build for CUDA 13 that does not run on device 0 or under this
// driver: "nvCOMP 6.1.0 (a CUDA 13 build) does not run on this GPU (compute capability 7.0; it needs
// 7.5 or newer): ..."). Device 0 is CUDA's device 0 under CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER,
// not necessarily the current device of CuPy, PyTorch or MATLAB: reads and writes check the device
// their memory is on. The load is tried once: the answer stays the same for the process.
// With load false, nothing is loaded and no device is checked, and the answer is what the process's
// GPU reads and writes have found so far: false with why once one of them has decompressed or
// compressed on the CPU for want of nvCOMP (the reason the stderr line gave, which can be its start: GPU memory too
// short for it, or a start that failed), true with the version
// when nvCOMP is loaded and that has not happened, false with why empty otherwise (for callers such as
// the MATLAB GPU functions, which warn after a call that went to the CPU).
bool gpuZarrNvcompVersion(std::string &version, std::string &why, bool load = true);

// Where to load nvCOMP from (a libnvcomp file), before it is first loaded (by a GPU read or write
// that needs it, or by gpuZarrNvcompVersion)
void gpuSetNvcompLibrary(const std::string &path);

// Where to load cuFile from (a libcufile file), before the first GPU read
void gpuSetCufileLibrary(const std::string &path);

// Frees the GPU memory and pinned host memory that GPU reads and writes (gpuwritezarr.h) keep for
// the next call: the buffers of the parts a read or write has in flight (their stored and their
// decompressed or uncompressed chunks: GB of GPU memory after big ones). Calls lent GPU memory for their buffers
// (GpuZarrScratch, keep false) keep none: the lent memory is the caller's, and buffers they make are freed at their end. The next call makes new
// ones. When a GPU read or write is under way in another thread as it is called, it frees nothing
// (a free waits for the GPU's work, theirs too) and returns at once; a call that starts while it
// frees waits for it. After a context is
// reset (MATLAB's reset(gpuDevice), cudaDeviceReset) or destroyed, the next call sees that its
// kernels and buffers went with it and makes new ones: nothing is to be freed then (but buffers with room behind the decoded
// blocks, whose memory outlives the context: that call lets them go, or this function). Python's gpu_release_buffers() and MATLAB's clear of the GPU mex files (or clear mex) call
// it; releaseBuffers (parallelwritezarr.h) frees the host buffers of CPU reads and writes. While the
// work of a call that timed out may still run in a CUDA context, that context's buffers are left as they are (a free
// there would wait for that work); the other contexts' are freed. A context marked "cannot tell" (a call there ended
// saying its work may still run with none of it set aside, or an exception escaped it) keeps its buffers too, until it
// is reset or destroyed.
void gpuReleaseBuffers();

// For bindings whose own calls of the GPU's library belong to a read or a write (the Python wrapper makes gpu=True's
// CuPy arrays, and copies data the writer cannot take as it is): gpuZarrRelaxCaptureMode sets the calling thread's CUDA
// stream capture mode to relaxed, as GPU reads and writes do around their own CUDA calls (see "CUDA graphs" below),
// and returns the mode the thread had, which gpuZarrRestoreCaptureMode sets back; -1, which gpuZarrRestoreCaptureMode
// ignores, when nothing was changed (no driver that works, which this loads as gpuReadAvailable does, or one without
// capture modes; a child made by fork() after the parent used CUDA).
int gpuZarrRelaxCaptureMode();
void gpuZarrRestoreCaptureMode(int mode);

// One region to read: an opened array, the region [start, end) (whole array when both are
// empty) and the GPU memory it goes to (the region's shape, in the call's order), all regions'
// on the GPU of one CUDA context (the device's primary context for memory that CUDA runtime
// users such as PyTorch, CuPy and MATLAB allocate)
struct GpuRegion {
    zarr* array;
    std::vector<uint64_t> start, end;
    void* out;
};

// Reads the regions into their GPU memory, C order or F order (cOrder), with the GPU work after the
// work on stream (a CUstream / cudaStream_t; nullptr for the legacy default stream), on the
// library's own streams (never on stream itself), and returns once it is
// done: 0, or 1 with the reason in errString. threads: the host threads that prepare the
// chunks for the GPU (0: the call's threads, as for parallelReadZarr); the files are read with at
// least CPPZARR_GPU_READS (128) at once, more for slow storage helping more than it costs, since
// a read waits more than it computes (fewer for files in memory: see CPPZARR_GPU_READS above). The regions are read together: one decompression and one
// placement for all of their chunks, which a GPU does best in big batches.
// float16AsFloat32: float16 and bfloat16 arrays are read as float32 (their regions' memory
// holds float32s), for callers with no 16-bit floats (MATLAB), as its CPU reads do.
// An error that says "its work may still write into out" (its GPU work did not finish within
// CPPZARR_GPU_TIMEOUT, "the GPU did not finish this read within ...", or the wait for it ended in a
// CUDA error, "could not confirm that the GPU finished this read ...", or, after one that ends the CUDA
// context for the whole process, "this read ended with a CUDA error ...") returns while that work may
// still write into the regions' memory: keep that memory alive and do not reuse it (the read's GPU
// buffers are set aside until that work has ended). Until it has, every GPU read and write in that
// CUDA context (for PyTorch's, CuPy's and MATLAB's memory: on that GPU) begun after that call returned
// fails at once, touching no GPU memory, with an error that says "the GPU is still running the work of
// an earlier call that timed out, so GPU reads and writes cannot run until it ends", and
// gpuReleaseBuffers frees nothing there; calls in other contexts, on that GPU or another, go on (on two
// A100s with NVIDIA's driver 580.95 none of their CUDA calls waited for a kernel that did not end in
// another context). If it never ends (a hung kernel), only a new process frees that GPU's path: a reset
// of the context (MATLAB's reset(gpuDevice)) waits for that work too. The read queues nothing on
// stream but an event, so the caller's other work there is not held up by it; but on an A100 the driver
// at times ran one of the library's streams on the hardware channel it runs the legacy default
// stream's work on, and while that stream had two or more kernels or memsets queued that could not
// start, behind a kernel that filled the GPU, the caller's copies on the legacy default stream waited
// for that kernel's end (see README.md). After any
// other error the read's GPU work has finished. Each wait for the read's GPU work has a limit of
// its own (its host work between them is not timed), and after an error the read waits for its GPU
// work once more, up to the limit.
// CUDA graphs: reads and writes run beside stream captures (cuStreamBeginCapture, torch.cuda.graph, CuPy's
// begin_capture) and leave them valid. While a stream is captured in global mode, CUDA's default and PyTorch's, the
// driver refuses the process's other threads the calls it holds potentially unsafe beside a capture (cuMemAlloc,
// cuMemFree, cuMemHostAlloc, cuMemFreeHost, cuEventQuery, cuEventSynchronize, cuStreamQuery, cuStreamSynchronize: each
// fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, and the capture is invalidated), and a thread whose own capture is
// open in global or thread-local mode is refused them too. The library makes its CUDA calls with the calling thread's
// capture mode set to relaxed (cuThreadExchangeStreamCaptureMode), which lifts that, and sets the thread's mode back
// before it returns; so do gpuReleaseBuffers, gpuReadAvailable and gpuZarrNvcompVersion. Its work is on its own
// streams, and none of it becomes part of a graph: a call made while its own thread captures runs at once as well.
// Two things CUDA forbids in every mode make a read or write fail before it queues or allocates anything, with the
// capture left as it was and an error that does not say that work may still run: stream is being captured ("the
// stream given to this read is being captured into a CUDA graph ..."; its event there would join the library's
// streams to the capture), or stream is the legacy default stream while a stream that synchronizes with it (one not
// made with CU_STREAM_NON_BLOCKING, the per-thread default stream among them) is being captured in the context ("this
// read was given the legacy default stream (or none), which CUDA lets nobody use while ..."): give the call a
// non-blocking stream that is not being captured, or make it once the capture has ended. (Measured on an A100 with
// driver 580.95: tests/gputest.cpp has the cases.) An error that says "could not confirm that the streams of this read
// are idle (...); it had queued no GPU work, so nothing of it writes into out" is a wait that failed before the read
// had queued work of its own: its buffers are set aside as after a timeout, and the memory is not written to.
// (These are the library's own checks. The Python wrapper also refuses a write whose data's library's current stream
// is being captured, before it copies or converts the data on that stream, and a read given no stream whose out's
// library's current stream, its default, is being captured, before it asks or queues anything there: see README.md.)
// Waits with no limit that remain: the caller's own work queued on the stream before the call, which
// the time limit does not count; a context's first use of nvCOMP, which waits for the GPU work under way in that
// context (5.7 s behind a kernel of 6 s on an A100); CUDA's setup on the process's first GPU call (first allocations, and
// loading the kernels, which waits for any kernel then running in the context: on an A100 the CUDA
// calls of other threads, copies on any stream, did not return until it had); with GPUDirect Storage, a read's copies on the library's stream; and freeing,
// at the call's end, the buffers it outgrew, which waits for the device's other GPU work, the
// caller's own on other streams included; it waits for the work of the read's CUDA context alone (measured on a V100
// and a TITAN V), never while another call is under way in that context or set-aside work may run in it: they are
// then kept for later; calls in that context that start meanwhile wait for it, those in others do not.
uint8_t gpuReadZarr(std::vector<GpuRegion> &regions, const bool cOrder, void* stream,
                    const int threads, std::string &errString, const bool float16AsFloat32 = false);

// GPU memory lent to one GPU read or write (gpuWriteZarr, gpuwritezarr.h) for its GPU buffers, and what the call
// needed. A caller whose allocator keeps freed GPU memory for its own later use (with CPPZARR_GPU_LEND=1 the Python wrapper lends from
// PyTorch's caching allocator and CuPy's memory pool) lends a block for the length of the call, so that the library
// keeps no large GPU buffer between calls: the memory stays in the caller's cache, where its own allocations reuse it.
//  base, bytes (in): device memory in the CUDA context of the call's outputs (a write: its data); nullptr or 0: none.
//  keep (in): whether GPU buffers the call makes itself stay in the library's slots for the next call (as a call
//    with no scratch keeps them), or are freed at its end.
//  needed (out): the most GPU buffer memory the call wanted at one time, laid out as in a block, padding included:
//    a block of this size would have held all of it (with GPUDirect Storage, less the stored bytes' buffer, below).
//  used (out): the most of the block the call had in use at one time (0: none of it).
//  least (out): the smallest block worth lending a call like this one: what one of its parts needed at its planned
//    size, laid out, padding included (0: it planned none; with GPUDirect Storage, as needed, less the stored bytes'
//    buffer, made beside the block). A block of this size runs the call one part at a time, as it runs with no block
//    when the GPU has no room for two; a smaller one holds none of its parts as planned: the call then cuts its parts
//    to fit it, or makes its own buffers beside it, from GPU memory the block has taken. So a caller lends needed, or
//    a block of least or more, or nothing (the Python wrapper, with CPPZARR_GPU_LEND=1, lends needed, least or nothing), never one below least.
// The contract:
// 1. No scratch (nullptr): as through 1.9; the library's own buffers, kept in its slots.
// 2. With a scratch, a part's GPU buffers, its tables among them, are laid out in the block when they fit it,
//    whatever the library's slots hold; two parts in flight, one from the block's start and one from its end. A part
//    the block cannot hold: with keep false, uses the slot's own buffers when they already hold it, and otherwise
//    buffers the call makes and frees at its end (later, while another call is under way or work is set aside), the
//    slots' own buffers as they were (but that a call short of GPU memory frees the library's idle buffers, as
//    without a scratch, before it works in smaller parts, the block counted as room it has); with keep true, uses the
//    slot's own buffers, grown and kept as with no scratch. The library never frees or registers any part of the
//    block, and no pointer into it, nor any buffer made for one call, enters a slot. One exception: with GPUDirect
//    Storage a read's stored bytes go to the slot's own buffer, registered with cuFile, grown and kept in every mode.
//    And in a context marked "cannot tell" (see gpuReleaseBuffers), which frees nothing, a part the block cannot hold
//    uses the slot's own buffers whatever keep says, and no call there lets a slot's buffers go, short of memory or not.
// 3. The block is one range of device memory in the outputs' context, of any alignment (the library aligns inside
//    it; needed counts that). Its contents are ignored and left undefined. Nothing else reads or writes it during the
//    call. It may still be in use by work queued on stream before the call, which the library's work starts after;
//    work on any other stream must have ended.
// 4. The library touches the block only between the call's start and its return, on its own streams. After a return
//    of 0, or of 1 with an error that does not say that work may still run, nothing of the library uses it. After an
//    error that says "its work may still write into out" (a write: "read the data"), that work may still use the
//    block too: keep it alive and do not reuse it, as out.
// 5. needed, used, least, startShort and tight are set on every return, errors included. {nullptr, 0, keep = true} is a
//    call that behaves as with no scratch and reports needed.
// 6. A block that is not device memory of the outputs' context fails the call before anything is queued (its context
//    found as the outputs' is: memory of PyTorch's expandable segments or CuPy's async pool counts as the device's
//    primary context).
// 7. One block serves one call at a time. The layout inside it is the library's own and can change.
// 8. Pinned host memory, streams and events stay the library's.
// 9. A call given a GpuZarrScratch (keep or not) whose nvCOMP start in its context finds too little GPU memory beside
//    its buffers, while no context of the process has a call's set-aside work (nor is any context marked "cannot tell",
//    its own or another, see gpuReleaseBuffers), fails once for each part of nvCOMP and context with the sized error and
//    these words after it: "; nvCOMP's zstd decompressor has not started on this GPU,
//    and its start takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the
//    device and calls once more (asked once for this GPU)" (the other decompressors and the zstd and lz4 compressors by
//    their names, joined by " and "). The caller is expected to give the GPU memory its allocator caches back to the
//    device and call again; a call made again without that decodes those chunks on the CPU (a write goes through host
//    memory), as every other call does. Where the device has the start's room but not the call's buffers beside it, a
//    call with keep false gets the sized error without those words: lending the call more is the answer. A call given
//    a GpuZarrScratch whose setup (its streams and events, made at a slot's first use) finds no GPU memory, while no
//    context has set-aside work (nor is any context marked), gets the setup's error with "; its setup takes memory from
//    the GPU itself: a caller whose allocator caches GPU memory gives that back to the device and calls once more (asked
//    at most once a second for this GPU)" after it, at most once a second for each context.
// 10. nothingCached (in, keep or not): no allocator the caller borrows from caches free GPU memory on this GPU now, so
//    that a give-back would free nothing (the sibling library cpp-tiff's field and meaning). The call is then asked for
//    nothing: where nvCOMP's start or a slot's setup finds too little GPU memory it goes on as a call with no scratch
//    does: within the short second after a start was found short, the CPU route at once (a read is not planned for
//    nvCOMP to reach the question of item 9); a start found short once room is made, the CPU route for the codecs not
//    started (a write: through host memory) and the short second, with no sized error for a caller with keep false and
//    the asked-once state of item 9 untouched (a later call without it is still asked); a setup's error without the
//    give-back words. Nothing else changes for a write, or for a read with keep or a block. And whatever the caller
//    says, a call that turns to the CPU for want of nvCOMP's start reports as needed what that route needed from the
//    turn on, not the GPU route's plan: no block gives the start its memory (item 8).
//    A read with keep false, no block and this set, short of GPU memory, does its parts as a call with no scratch does, in several
//    decompressions one after another where that needs less memory, in the library's own buffers, which it lets go at its end; needed and
//    tight still tell what it takes at ease, so that the next call can be lent that. With no room for its smallest part, or where the CPU
//    would take the part instead of single chunks or of next to nothing decompressed at a time (see above), it gets the sized error with
//    this set too, also a read that the GPU could serve: called once more with no scratch it takes the way it would have taken from the
//    start, in parts of the same size, and goes on decompressed on the CPU only where that one does.
// 11. startShort (out, keep or not): the call did a codec's work on the CPU because nvCOMP's start found too little GPU
//    memory (a read's chunks decoded on the host, a write compressed through host memory), within the short second
//    too (the sibling library cpp-tiff's field and meaning). A caller that said nothingCached can then look at its
//    allocators again: one whose cache has filled since should be asked for the give-back by its next call.
// 12. tight (out, keep or not): the call ran its parts one at a time, smaller where needed, or without GPU buffers, for want of GPU memory (what
//    the profile line calls "short of GPU memory"), also when it then failed; false when it had the room (the sibling
//    library cpp-tiff's field and meaning). A caller that lent it nothing can lend the next such call what it needs.
// 13. lender (in, null: none): who can lend a read idle GPU memory during the call, once the read knows what it needs. What is asked
//    and answered, and the rules for both sides, are with the struct's Need and Lender below. A read that is short of GPU
//    memory asks at most once, where the lender's when and what it would gain say so; state and reason tell what came of it. A write ignores it. With when AskAlways, or with a block lent (base, bytes),
//    keep decides as without a lender; else a read with no block counts as one with no scratch and keeps its own buffers.
// 14. reserved: room for later fields, so that a caller built against this header and one built against a later one pass
//    a struct of the same size (the sibling library cpp-tiff's struct ends the same way). Leave it zero; the library
//    ignores it for now. A later field takes its place there, never the padding after the bools (which may hold
//    anything), and its zero means what the library does without it.
struct GpuZarrScratch {
    void* base = nullptr;
    uint64_t bytes = 0;
    bool keep = false;
    uint64_t needed = 0;
    uint64_t used = 0;
    uint64_t least = 0;
    // (in: the caller's word that no allocator it borrows from caches free GPU memory on this GPU now: item 10)
    bool nothingCached = false;
    // (out: the call did a codec's work on the CPU because nvCOMP's start found too little GPU memory: item 11)
    bool startShort = false;
    // (out: the call ran one part at a time, in smaller parts where needed, for want of GPU memory: item 12)
    bool tight = false;
    // A piece of idle GPU memory lent; one way to run in lent memory (so many pieces, each of so many bytes, sure to serve; ms: how
    // long the pieces would be out, as the library expects); and what a read asks for. Need is the library's, valid until lend returns.
    // A piece begins at a multiple of 256 and has the offer's bytes at least. It may be bigger: nothing behind the offer's bytes is used.
    // The pieces of an answer do not overlap
    struct Piece { void* base; uint64_t bytes; };
    struct Offer { uint64_t bytes, pieces; double ms; };
    struct Need {
        uint64_t size;               // sizeof(Need) as the library was built: read no field behind it
        void* stream;                // the caller's stream: the pieces must be idle for work queued there
        void* context;               // the CUDA context they must be in; current on the thread that asks
        void* callerContext;         // the one current on the thread that called the library, noted before anything else; null: none
        const Offer* offers;         // the order in which the lender tries them, fewest parts first: it takes the first that idle memory serves
        uint64_t count;              // how many, 1 to 16
        uint64_t part;               // 0: asked at the read's first part
        uint64_t restReads;          // the parts still to be read from storage after this question. 0 also says that the caller's stream was
                                     // empty when the question was put, and that until back the library waits for nothing but its own work
                                     // in the pieces: a lender that must hold up the program's other threads meanwhile gives only then, and
                                     // else, if a piece would serve, says Unread
        uint64_t onlyLook;           // 1: answer as if you took, but take nothing, change nothing and promise nothing: nothing is out after
                                     // it, back is not called, no thread of the program is held up, and the question itself is asked anew
        double zeroMs;               // what the read takes with borrowing off, as the library expects, from its beginning to its end; where each
                                     // part is asked for by itself, the part's share of it. 0: it may be asked for in any case: it would fail, it is not known, or when is
                                     // AskAlways. For a lender that holds up the program's other threads while an offer's ms pass: they lose by it once the share of
                                     // a CPU they use is above 1 - ms/zeroMs
    };
    // What became of the call's last question. MayRun: the read's work may still use the pieces: keep them alive and unused for good. Off:
    // the library's switch says never. Unread, which lend sets as it returns 0: a piece would serve, but only a read that has nothing left
    // to read from storage. This library asks once it has read the first part, so that this is a read of several parts: it goes on without, and is
    // not asked about again. Busy: other work came onto the caller's stream
    // during a question that said it was empty: the pieces go back unused. TakenBack: the lender took them back by itself, see claim.
    // Threw: lend or back did not return, see Lender. OthersRun, which lend sets as it returns 0, before it has looked for any memory:
    // asking is not worth it now, since the program's other threads need the time in which they would stand still, or it is not known yet
    // whether they do, or the read would gain less than a question costs.
    // The pauses between questions are the library's alone, however the lender wants to be asked: a lender needs none of its own. After a
    // question in vain it puts off the next one for 50 times what asking cost the read, then for twice as long each time, 5 s at the most.
    // That holds for reads of about that size, but not for one that could do with a much smaller block (below 3/4 of the smallest that
    // would have served the refused read), and until a read of that size or a larger one has borrowed a block no smaller than that one.
    // From the second OthersRun in a row on it puts off the next question of a read of any size for 50 times that cost, always the same,
    // until one has borrowed. Neither holds for a read that would fail. In vain are Nothing and Unused, Busy and TakenBack among them, and a question that
    // only looked and found nothing; not Unread. NotAsked with NoRoom or OthersRun: short of memory, but put off by the one pause or the
    // other
    enum State : uint64_t { NotAsked = 0, Nothing = 1, Unused = 2, Used = 3, Again = 4, MayRun = 5 };
    enum Reason : uint64_t { NoReason = 0, OtherContext = 1, NotGpuMemory = 2, TooSmall = 3, NoRoom = 4, Capture = 5, SetAside = 6, NoThread = 7, Threw = 8, Off = 9, Unread = 10, Busy = 11, TakenBack = 12, OthersRun = 13, Ending = 14 };
    enum Claim : uint64_t { Untouched = 0, InUse = 1, TakenByLender = 2 };
    // When to ask: where borrowing is faster, and, for data that has no forecast, where the GPU has no room for the read; wherever there is an
    // offer (CPPZARR_GPU_LEND=1); only where the read would fail without: most that the GPU has no room for go to the CPU, so that these are few
    // AskAlways is for a caller that calls again: if nobody lends and the read's smallest part has no room, it fails with "Not enough GPU
    // memory", needed says how much it wanted, and the same read called again with no GpuZarrScratch goes on where it can, decompressed on
    // the CPU if need be, as with CPPZARR_GPU_LEND=0
    enum When : uint64_t { ByForecast = 0, AskAlways = 1, ElseFails = 2 };
    // The caller's: alive and in one place until the call returns, and free to serve many calls, one after another (two at once would
    // share claim and what is marked out), each of which sets what is marked out anew. size: LenderLeast at least; later fields come at the
    // end, and one is read or written only where size covers it. A smaller lender, one without lend or back, or one with a kind above 3
    // counts as none: nothing of it is called or written, and a read with no block goes as one with no scratch. For lend and back:
    // - A call may ask several questions, one at a time, each with no piece out: one that only looks, one more after Unread, one for
    //   each part. back comes once for each that gave pieces, for all of them, before the next. An answer that names no offer counts as
    //   pieces given (unless the question only looked): back comes, with Threw. The library resets claim before each question.
    // - lend does not wait for GPU work: it gives what is idle already, or nothing.
    // - A lender that cannot give the pieces back keeps them for good, returns, and answers 0 from then on.
    // - They run on a thread of the library's, one for the whole call, and the thread that called the library waits meanwhile: it must
    //   hold no lock that they need (in Python: the GIL is released).
    // - No exception leaves them. One of the library's own C++ runtime is caught as a last resort: nothing was given then, or the pieces
    //   count as not given back, and the reason is Threw; one of another runtime (a program with a libgcc or a C++ library of its own)
    //   ends the process. What lend had taken by then, or before its thread ended, is the lender's to give back, before it leaves: back
    //   is not called for it.
    // - They return only once nothing of the lender's will touch claim again, whatever they answer: only while pieces are out may a
    //   thread of the lender's do so. One that came later would take the next question's pieces, or write into a Lender that is gone.
    // - A GPU read or write that they make themselves waits for no other call of this library: it goes with the memory there is, or on the
    //   CPU, or fails for want of memory. They must not wait for one that another thread makes, which may wait for the read that waits for
    //   them. lend and back must call nothing of the sibling library that takes a lock or waits (cpp-zarr's for cpp-tiff's, and the other
    //   way round): it does not know their thread, and may let it wait for a call that waits, through a lender of its own, for this one.
    enum : uint64_t { LenderLeast = 104 };
    struct Lender {
        uint64_t size = sizeof(Lender);
        void* arg = nullptr;
        uint64_t (*lend)(void* arg, const Need* need, Piece* pieces) = nullptr;   // 0: nothing; k: offers[k-1], its pieces in pieces[0 .. 8), cleared before
        void (*back)(void* arg, uint64_t state, uint64_t reason) = nullptr;       // once if lend gave any piece, for all of them, else never
        uint64_t kind = 0;                         // 0 to 3, which allocator is asked: looks in vain pause apart
        uint64_t when = ByForecast;
        uint64_t state = NotAsked, reason = NoReason;  // out, on every return
        uint64_t ownBatches = 0, batches = 0;      // out: the parts of the read's own plan, and those whose GPU work was begun, which may be more
        double askMs = 0, backMs = 0;              // out: what lend and back took
        // Whose the pieces are while they are out; each side changes it from Untouched, by compare-exchange, so that one of them wins. The
        // library makes it InUse before it does anything with them: only then does it look at their context, kind, size and alignment, and
        // pieces that will not do go back at once (Unused; OtherContext, NotGpuMemory or TooSmall). A lender that holds up the program's
        // other threads, and has done so for longer than it will, may make it TakenByLender: it then takes the pieces back at once, and
        // lets the threads go on only after that. The library, which finds that out before it has touched them, still calls back (Unused,
        // TakenBack), and goes on by its plan for a read that was lent nothing, not with the pieces' layout in memory of its own.
        // So Unused comes with claim at any of the three. back tries the same exchange first, which stops a thread of its own, and then
        // returns the pieces, unless claim was TakenByLender already: only that means that nothing is left to return
        std::atomic<uint64_t> claim{Untouched};
        // true once lend and back may never return, as their thread may sleep for good: in Python, once it ends, for a thread that asks for
        // the GIL (from 3.13.8 on; before, the thread is ended there, which the library sees by itself where that unwinds its stack, as on
        // Linux with glibc: null then). Null: the library waits for them without a limit. The thread that called the library asks it, every
        // 20 ms while lend or back runs: without the GIL, so it takes no lock, waits for nothing and calls nothing that does. After a yes
        // the call goes on without them (reason Ending), and they may still be running when it has returned, or come back later: so whoever
        // has said yes keeps this struct, and all that arg leads to, for good. They write into this struct only while ending cannot begin
        // to say yes (in Python: with the GIL held). In size 112
        bool (*ending)(void* arg) = nullptr;
    };
    // (null: none; item 13)
    Lender* lender = nullptr;
    // (zero, ignored for now: item 14)
    uint64_t reserved[7] = {};
};
// gpuReadZarr with GPU memory lent for its GPU buffers (scratch; nullptr: none, as the call above)
uint8_t gpuReadZarr(std::vector<GpuRegion> &regions, const bool cOrder, void* stream, const int threads,
                    std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch);

#endif
