// What GPU reads (gpureadzarr.cpp) and GPU writes (gpuwritezarr.cpp) share: host threads, each
// CUDA context's kernels and reusable buffers, and finding the context GPU memory belongs to.
// Internal to the library (not installed).
#ifndef CPPZARR_GPUCOMMON_H
#define CPPZARR_GPUCOMMON_H
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "cudaapi.h"
#include "hostthreads.h"
#include "../gpureadzarr.h"
#include "lender_form.h"
// (hidden, as in gpureadzarr.cpp)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif
#define GPUROOM_NAMESPACE cppzarr_gpuroom
#include "gpuroom.h"
#ifndef _WIN32
#pragma GCC visibility pop
#endif

namespace czcuda {

// ---------------------------------------------------------------- host threads
// A pool of threads that persist between calls (so that small reads do not start threads), on
// which a call runs fn(i) for i in [0, n) with up to `width` threads, the calling one among
// them. Several calls can use it at once.
// A run that reads files (Files) has many more threads than there are CPUs, as they mostly wait on the storage. Files in
// memory are copied instead: a few threads read them as fast, and the many kept every CPU busy, so that a training step
// beside them waited for its CPU. So the runs that find no file to wait for have few of the pool's threads, all of them
// together, beside the calling ones; a run has all it asked for from its first item that waited on the storage (storageWait),
// and from its start while such items are recent (waits), as when the process begins.
class Pool {
public:
    // (what a run's items read: no files, shards' indexes and files' sizes, or the stored chunks. The chunks go by their own
    // recent waits. The indexes and sizes go by both: they can be in memory while the chunks are not, and with few threads
    // they took a read from the storage longer than with all)
    enum Files { NoFiles = -1, Index = 0, Data = 1 };
private:
    struct Job {
        const std::function<void(int64_t)>* fn = nullptr;
        int64_t n = 0;
        std::atomic<int64_t> next{0}, done{0};
        int want = 0, joined = 0;
        Files files = NoFiles;
        int64_t turn = 0;            // (its number among the runs of its kind)
        std::atomic<bool> wide{true};
        int counted = 0;             // (the pool's threads in it that count as the few: none once it is wide)
        std::mutex dm;
        std::condition_variable dcv;
        std::string error;
    };
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> jobs;
    std::vector<std::thread> threads;
    const int few;
    int fewIn = 0;                   // (the pool's threads in runs that are not wide, under m)
    // (by Files: how many items more that waited for nothing until runs begin with few threads: up to 512, a 256 MiB read
    // of 64^3 chunks; one that waited adds 32, so that a single one among files in memory is soon forgotten. In runs with all
    // their threads one item in 16 is looked at and counts for 16, either way)
    std::atomic<int> waits[2] = {{512}, {512}};
    int64_t turns[2] = {0, 0};       // (by Files: the runs so far, under m)

    std::deque<std::shared_ptr<Job>>::iterator joinable();
    void widen(Job &j);
    void work(Job &j);
    void worker();
public:
    // (few: 0 for no limit)
    explicit Pool(const int few = 0) : few(few) {}
    ~Pool(){ for(auto &t : threads) t.detach(); }
    // Runs fn for every i; returns the first error an fn threw, or ""
    std::string run(const int64_t n, int width, const std::function<void(int64_t)> &fn, Files files = NoFiles);
    // Whether a run with all its threads looks at item i: one in 16, another one in each 16 and in each run, every item once in
    // 16 runs. With the same places each time those were, on some grids of chunks, just the few files in memory where a box
    // overlaps the one read before it, and the many from the storage were read with few threads
    static bool looks(const int64_t i, const int64_t turn){ return (i+i/16*5+turn)%16 == 0; }
    // (for the tests: whether a run that reads files begins with few threads now)
    bool narrow(Files files) const { return few > 0 && waits[Data].load() <= 0 && (files == Data || waits[Index].load() <= 0); }
};
Pool& pool();

// A stored chunk that the CPU decompresses for the GPU, and where to (dstLen bytes)
struct HostChunk {
    const std::string* compressor;
    const std::string* path;
    const uint8_t* src;
    uint64_t srcLen;
    uint8_t* dst;
    uint64_t dstLen;
    const char* more;                // the end of the error where it cannot be decoded, or null
};
// Some of a chunk's blosc blocks, [from, to); to 0: all of the chunk, by decodeChunk
struct HostPiece {
    uint32_t chunk;
    uint64_t from, to;
};
// How `threads` threads share the chunks (hostThreads says whether, and how many): each entry is one thread's work. A chunk
// that is decoded whole (chunkBlockBytes) is one thread's; the blosc blocks of the others, one chunk's after another's, are cut
// into runs of about the same work, so that a thread can end one chunk and begin the next. Empty: every chunk is one thread's
std::vector<std::vector<HostPiece>> shareChunks(const std::vector<HostChunk> &chunks, int threads, uint64_t least = HostRunLeast);
// Who decodes the chunks of one decodeOnHost with `threads` threads when no other call decodes, for a forecast (gpucrew.h's threadsFor):
// the threads it takes, fewer than `threads` where its work or the CPUs (0: processCpus) are for fewer, and the pieces they share: the
// blosc blocks of the chunks that several decode, and each other chunk. No pieces: every chunk is one thread's, of all `threads`.
// Reads the chunks' headers only
struct HostCrew { int threads; uint64_t pieces; };
HostCrew hostPieces(const std::vector<HostChunk> &chunks, int threads, int cpus = 0, uint64_t least = HostRunLeast);
// The threads that a decodeOnHost takes, counted for all of the process's calls while it holds them, so that several reads at
// once don't each take every CPU: up to `most`, no more than the others left of `cpus`, nor than an even part of them for each
// call that shares chunks (most > least; else the first call takes them all, and the next waits longer than with a thread a
// chunk each), but at least `least` (a thread a chunk, as before threads shared any)
class HostThreads {
public:
    HostThreads(int least, int most, int cpus);
    ~HostThreads();
    HostThreads(const HostThreads&) = delete;
    HostThreads& operator=(const HostThreads&) = delete;
    int count() const { return n; }
    void keep(int fewer);   // (gives the others back)
    static int inUse();
private:
    uint64_t sharer;
    int n;
};
// Decompresses the chunks on the pool, with up to `threads` threads; with more of them than chunks, no more than other calls
// leave of `cpus` (0: processCpus), or one a chunk. Returns the first error, as decodeChunk says it, or "".
std::string decodeOnHost(const std::vector<HostChunk> &chunks, int threads, int cpus = 0, uint64_t least = HostRunLeast);

// ---------------------------------------------------------------- GPU state
// How large a part of a read is: its chunks and their stored bytes. kind: their codec and a chunk's decoded bytes, in one number; 0: of several kinds, or no part
struct PartSize {
    uint64_t kind = 0, chunks = 0, stored = 0;
};
// What a slot's four GPU buffers have served of reads of several parts: the most of each number, for parts of one kind, and how large the buffers were (in: once one is smaller, none
// of it counts)
struct PartsServed {
    PartSize most;
    uint64_t in[4] = {0, 0, 0, 0};
    // Whether buffers of so many bytes, the slot's, serve p too
    bool serves(const PartSize &p, const uint64_t (&bytes)[4]) const {
        for(int k = 0; k < 4; k++) if(bytes[k] < in[k]) return false;
        return p.kind && p.kind == most.kind && p.chunks <= most.chunks && p.stored <= most.stored;
    }
    // They serve p now
    void add(const PartSize &p, const uint64_t (&bytes)[4]){
        bool there = p.kind == most.kind;
        for(int k = 0; k < 4; k++){
            there = there && bytes[k] >= in[k];
            in[k] = bytes[k];
        }
        if(!there) most = p;
        most.chunks = std::max(most.chunks, p.chunks);
        most.stored = std::max(most.stored, p.stored);
    }
};
// A GPU read's part's reusable buffers
struct Slot {
    bool busy = false;
    bool lost = false;               // (set aside: its GPU work may still run; reused once lostWorkPendingLocked sees it ended)
    bool dead = false;               // (its stream could not be queried, or its context was reset: never used again)
    CUstream stream = nullptr;       // (its own non-blocking stream, which all of its parts' GPU work goes on; kept with it)
    uint8_t* pinned = nullptr;       // pinned staging: stored bytes, chunks decoded on the host, tables. A part's bytes are at its Pending::host, which is not
                                     // always this: of two parts at once in lent memory both have theirs in the first slot's
    size_t hostBytes = 0;
    uint8_t* small = nullptr;        // pinned: the decompression checks' results
    CUdeviceptr comp = 0, dec = 0, work = 0, temp = 0;
    size_t compBytes = 0, decBytes = 0, workBytes = 0, tempBytes = 0;
    bool compRegistered = false;     // (comp registered with cuFile, which then reads into it directly)
    // 1: its buffers were chosen for rounds, see gpurounds.h; 2: since then the whole part had room once. Lives as long as those buffers:
    // set where a read's part is planned (the pass after a borrowed one too), 0 again where they are let go or freed
    int waits = 0;
    uint64_t asIf[4] = {0, 0, 0, 0};   // (gpurounds::Holds, too)
    bool single = false;               // (there when a read ended whose parts, some in rounds, all went through one slot)
    PartsServed served;                // (see laterNeeds)
    bool large = false;                // (its buffers were made for one of a read's large parts: see Ctx's largeParts)
};
// A GPU write's part's reusable buffers: pinned host memory for what goes to the GPU (tables and
// the current contents of chunks the write cuts) and what comes back (the compressed sizes, then
// the stored chunks); GPU memory for the chunks put together, compressed and stored
struct WriteSlot {
    bool busy = false;
    bool lost = false;               // (set aside: its GPU work may still run; reused once lostWorkPendingLocked sees it ended)
    bool dead = false;               // (as Slot's)
    CUstream stream = nullptr;       // (its own non-blocking stream, as Slot's; each of a write's parts uses its slot's
                                     // buffers alone, so that no slot is set aside for another's work)
    uint8_t* hin = nullptr;
    uint8_t* hres = nullptr;
    uint8_t* hops = nullptr;
    uint8_t* hout = nullptr;
    size_t hinBytes = 0, hresBytes = 0, hopsBytes = 0, houtBytes = 0;
    CUdeviceptr din = 0, unc = 0, comp = 0, work = 0, temp = 0, dops = 0, packed = 0;
    size_t dinBytes = 0, uncBytes = 0, compBytes = 0, workBytes = 0, tempBytes = 0, dopsBytes = 0, packedBytes = 0;
};
// The kernels and reusable buffers of one CUDA context
struct Ctx {
    CUcontext ctx = nullptr;
    // A small allocation and its buffer ID: once the context is reset (MATLAB's reset(gpuDevice),
    // cudaDeviceReset) or destroyed, the allocation is gone or another's (the handle comes back
    // the same), and the kernels and buffers here went with it (see context)
    CUdeviceptr sentinel = 0;
    unsigned long long sentinelId = 0;
    bool stale = false;
    CUmodule mod = nullptr;
    CUfunction scatter32 = nullptr, scatter64 = nullptr, resolve = nullptr, fill = nullptr, check = nullptr;
    CUfunction gather32 = nullptr, gather64 = nullptr, pack = nullptr;
    int sms = 1;
    // (the clock the device names, in GHz; 0: unknown)
    double ghz = 0;
    int cc = 0;                      // (its device's compute capability, major * 10 + minor)
    CUdevice device = -1;            // (its device, as cuCtxGetDevice gives it)
    // ("cannot tell": a call here ended saying its work may still run with no slot of it set aside, or an exception
    // escaped a call once its context was known (see markCannotTell): work may run here that no slot of the library can
    // be asked about. setAsideOnDevice answers -1 for this device, and the context's buffers are kept, never freed
    // (freesNow, releaseGpuBuffers: a free waits for its context's GPU work), until the context is found reset or
    // destroyed. Atomic, read and changed without any lock (counted in Api's cannotTellCtxs): no question or free
    // decision waits for this context's lock for it. While it is marked, a call lent no room for a part (a GpuZarrScratch
    // with keep false) uses and grows the slot's own buffers, as with keep true, so that buffers made for one call are
    // not kept for the context's life call after call; no call lets a slot's buffers go there, short of GPU memory or
    // not (keepsBuffers), and a buffer a slot outgrows there is let go only once the bigger one is made, at least twice
    // its size (growDeviceLater))
    std::atomic<bool> cannotTell{false};
    // (the reads that only what smaller parts do before they fail could serve, or rounds, since gpuReleaseBuffers)
    std::atomic<unsigned> pastSmallest{0};
    // (its last read of several parts had one in flight at a time, for want of GPU memory: see oneOnly in gpureadzarr.cpp)
    std::atomic<bool> oneByOne{false};
    // (whether its large GPU reads go in large parts, see roomForLarge in gpureadzarr.cpp: undecided; Large: a read did, whose buffers two slots
    // keep (Slot's large); Refused: there was no room for them, they were let go since, or such a read met another call: what the
    // slots keep of them then goes with the last call to end (dropLarge). largeSince: the reads since then that
    // might have gone so. Under m)
    enum : int { Undecided = 0, Large = 1, Refused = 2 };
    int largeParts = Undecided;
    int largeSince = 0;
    // (of its reads short of GPU memory: how long the program's work went on after the last three began, and what they
    // learnt for the question whether to borrow, a gpuaskwhen::Memory (gpuaskwhen.h), made with the first that puts it)
    std::atomic<uint64_t> busyTimes{0};
    // (what following zstd frames that room behind the decoded blocks would have spared took here since such room was made, or asked for in vain,
    // last, in ns that passed meanwhile: from Reach::followNs, as followedIn reckons it for the threads that followed; and from how much on it is made: see RoomWorthNs)
    std::atomic<int64_t> followedNs{0}, roomAtNs{6000000 /* RoomWorthNs */};
    // (made since it was last let go for want of memory: see roomShort)
    std::atomic<bool> roomMade{false};
    // (a call makes a buffer with room here, or checks it: another one goes on without meanwhile, which counts for nothing)
    std::atomic<bool> roomUnderWay{false};
    // (found reset or destroyed for certain, not just unable to say)
    bool gone = false;
    // (found so while marked "cannot tell": its buffers with room are never let go)
    bool roomsStay = false;
    std::shared_ptr<void> learnt;
    CUstream copyStream = nullptr;   // (GDS reads: the stored bytes' copies to the host, on their own)
    std::mutex m;
    // (its slots set aside, the only count of them: changed under m alone, and read without it by its own calls' check
    // (context) and by freesNow, which so never wait for the lock of a context with none: such as one whose frees, which
    // hold m, wait for its GPU work, see freeOrKeep; a context inside its frees has none, as setting a slot aside needs
    // m. What holds this context's calls and frees back while that work may still run, and no other context's)
    std::atomic<int> lostCount{0};
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<std::unique_ptr<WriteSlot>> writeSlots;
    // (buffers calls outgrew while a slot of this context was set aside or another call was under way in it, GPU and
    // pinned host memory: freed once neither is; see freeOrKeep)
    std::vector<uint64_t> laterDev, laterHost;
    // (those with room around them that could not be let go when the others were freed: tried again with each later free, see freeAll)
    std::vector<uint64_t> laterRooms;
    // (one whose check, on copyStream, was not seen to end, 0: none. It is the rooms' own then (Rooms::fit), and goes in freeAll once that work has ended; where the context goes first, it stays until the process ends. Under m)
    uint64_t unseen = 0;
    // (the GPU reads and writes under way in the context (counted once they have passed its entry gate: CtxCall); those
    // of them that wait for the others to end, for want of GPU memory, with none of their own GPU work queued and their
    // slots' GPU buffers handed to the context's list (frees do not wait for them); the lock of the one that then goes on,
    // held to its end; and the calls that hold the entry gate up: see freesNow, RoomTurn, roomGate. Per context: a free
    // waits for the GPU work of its own context alone, not of its device: measured on a V100 and a TITAN V, cuMemFree of
    // 64 MiB took 0.40 ms beside a kernel on another GPU, 0.37 ms beside one in another context of the same GPU, and 905
    // and 1,620 ms beside one in its own; cuMemFreeHost alike; each made with its own context current. Work set aside in
    // a context holds up that context alone for the same reason (see context in gpucommon.cpp): on two A100s with driver
    // 580.95 no call of a read or write waited in another context, of that GPU or another, for a kernel that did not end)
    std::atomic<int> inFlight{0}, waiting{0}, roomWanted{0};
    // (all that ever entered: whether another one came since a call did, see CtxCall)
    std::atomic<uint64_t> entered{0};
    std::mutex roomTurn;
    // (how many waits for a turn calls made here: RoomTurn::wait. For the tests and CPPZARR_GPU_PROFILE's line)
    std::atomic<int64_t> turnWaits{0};
    // (the CUDA context current where the last call here that was given a lender entered the library: CallerFacts. For the tests)
    std::atomic<void*> callerContext{nullptr};
    // nvCOMP's start in this context, per codec: its decompressor's (nvDec) and its compressor's (nvComp) (NvNotUsed: not
    // used here yet; NvStarted; NvCannotStart). At a context's first decompression or compression the driver enlarges
    // the context's kernel memory (measured with nvCOMP 5.1, 5.3 and 6.1 on an A100, 6.1 on a B200, and by the sibling
    // library cpp-tiff with 6.0 and 6.1 on a TITAN V: 2 MiB for any first use, and for zstd's decompressor 0.445 to 0.459
    // MiB a multiprocessor more, 36 MiB on a TITAN V, 48 on an A100 and 68 on a B200; nothing where other kernels of the context, such as PyTorch's, had
    // enlarged it already, which the driver does not tell). A first use that finds no room fails with nvCOMP's CUDA error
    // (status 1000) and keeps failing so in that context for the life of the process, memory free or not; the driver has
    // then dropped the context's kernel memory (3.1 MiB a multiprocessor), and the caller's own kernels fail to launch
    // if other code takes that memory first. So a first use is made only with nvStartNeed free beyond the call's
    // buffers (nvStartExtra; a call that still finds less after making room does that codec's work on the CPU, see
    // nvShortUntil), with no other call growing GPU memory in the context meanwhile (growM), zstd's
    // decompressor's after a module of the library's own took its share of that memory (startMod), and one that fails all
    // the same is tried once more and then kept (nvStartRetry): this call and the later ones in this context then do without that part of nvCOMP,
    // as where it is not installed. A first use also waits, inside nvCOMP and outside CPPZARR_GPU_TIMEOUT, for the GPU
    // work under way in its context, and so does that module's load.
    std::atomic<int> nvDec[NCodecs]{}, nvComp[NCodecs]{};
    // (until when calls here do not ask again whether nvCOMP's start has room: 1 s after one found it short;
    // steady_clock nanoseconds since its epoch)
    std::atomic<int64_t> nvShortUntil{0};
    // A module of the library's own (start_ptx.h) loaded before zstd's decompressor starts here (before any part of nvCOMP
    // does where eager): it enlarges the kernels' memory by what that start would, so that the start then takes nothing,
    // and one refused for want of memory can be tried again, as nvCOMP's own start cannot (growForStart). Loaded only with
    // less than 1 GiB free beyond all that the call and the start need (startSlack, at growModule). Kept for the
    // context's life: unloaded, that memory shrinks again. startMod: StartModNotYet, or how the load went. Changed under
    // growM.
    CUmodule startModule = nullptr;
    std::atomic<int> startMod{0};
    // (the driver loads all of a module's kernels at once, not each at its first use: the first use of any part of nvCOMP
    // then takes what zstd's decompressor's does, and more; see nvStartNeed. Set by context())
    bool eager = false;
    // (held by a call while it grows GPU buffers here and while it starts a part of nvCOMP: see NvStartGuard)
    std::mutex growM;
    // (a caller that passed lent memory was asked to give its allocator's cache back for the start here of this part of
    // nvCOMP: its decompressors, then its compressors; once each, see giveBackKinds)
    std::atomic<bool> nvGiveBackAsked[2*NCodecs]{};
    // (when such a caller was last asked the same for a setup here, steady_clock nanoseconds as nvShortUntil (0: never):
    // at most once a second, see setupGiveBack)
    mutable std::atomic<int64_t> setupAskedAt{0};
};

struct Fail : std::runtime_error { using std::runtime_error::runtime_error; };

// Throws Fail (what: the driver's error) unless r is 0
void ck(const Api* a, CUresult r, const char* what);

// The context's kernels and buffers (loading its kernels the first time, and again after the
// context was reset or destroyed); c must be current. First, under the contexts' lock, it fails (Fail with
// lostWorkText) while the work of a slot set aside in c may still run (lostWorkPendingLocked): every GPU read and write
// calls it before any allocation, free or queued work, since a free (cuMemFree, cuMemFreeHost) waits for the GPU work of
// the context its memory was made in, whichever context is current, and that work may never end. Work set aside in
// another context, on the same GPU or another, is not asked about and holds up nothing here: beside a kernel that did
// not end in one context, the setup of another context, its kernels' load, its streams, events, allocations, copies,
// kernels and frees took their usual time, in the primary context of another GPU and in a second context of the same
// GPU, whose GPU work shared the GPU with the kernel and took about twice as long (two A100s, NVIDIA's driver 580.95).
// What does wait for that kernel is a free of its own context's memory and the tearing down of a context: the library
// frees a context's buffers only in that context's own calls and in releaseGpuBuffers, which leaves such a context
// alone, and it never destroys or resets a context.
Ctx& context(const Api* a, CUcontext c);

// The library's module that enlarges c's kernel memory for nvCOMP's start loaded (Ctx's startMod, not yet asked; under c's
// growth lock, c current, s a stream of the call's). A load that failed: the kernels' memory, which the driver drops where
// memory was short, and may after another error, taken back at once (kernelArea). Short of memory: nothing marked, and
// false: the caller throws NoGpuMemory (growModule; not thrown here: it is a type of each file's own, see its unnamed
// namespace), and the next try loads it again. Another error: StartModNone, and the start goes on as without the module,
// but false there too where the kernels' memory was not had back; the next try then loads nothing, and starts once it is.
// Loaded: StartModLoaded when the device's free memory fell by at least 0.25 MiB a multiprocessor, else StartModNoGrowth
// (a driver whose load does not enlarge that memory, or other kernels had enlarged it already): nvStartNeed then asks for
// as much as before.
bool growForStart(const Api* a, Ctx &c, CUstream s);

// Whether any context of CUDA device ordinal (as the process numbers its devices) still has GPU work of a GPU read or
// write that may still run. Under the contexts' lock (ctxMutex), for each context of that device: one marked "cannot
// tell" (Ctx's cannotTell, read without its lock) makes the answer -1; one with a slot set aside (setAsideIn) is asked
// as setAsideWhere asks: found valid, made current, under its lock (taken only for such a context: one whose frees,
// which hold its lock, wait for its GPU work has none set aside, as setting a slot aside needs that lock),
// lostWorkPendingLocked, which waits for nothing and puts slots whose work has ended back to use: 1 when such work may
// still run. Contexts found reset or destroyed are passed over (one with a slot set aside marked stale; a mark cleared
// without its lock). The question itself failing: -1. Else 0. While no slot is set aside in the process and no context is
// marked, 0 at once: three atomic loads (the table and the two counts), no lock and no driver call; ordinal -1 asks only
// that (0, or 1 when either count is not 0), and never takes a lock (the wrapper's _gpu_lost_work). Past that, the
// thread's capture mode is relaxed before any driver call (see CaptureRelaxed). Before any GPU read or write, and in a child made by fork() (its parent's
// contexts and counts are not its own), 0. For the Python wrapper, which ends its pause after lost work on that device, and
// gives back what it kept there, on 0. a: the driver table (null: the loaded one, as the binding asks; tests pass a
// stand-in). (The library's one exported name for it.)
int setAsideOnDevice(const Api* a, int ordinal);

// Marks c "cannot tell" (see Ctx's cannotTell), without any lock: a call's error path, which may run while another call
// in c frees under c's lock. (A mark made on a context found stale meanwhile is cleared by the next setAsideOnDevice.)
static inline void markCannotTell(const Api* a, Ctx &c){
    // (counted before the mark, and the count lowered again if c was marked already: a clear between the two then never
    // takes the count below the marks, where setAsideOnDevice's fast path would answer 0 beside a marked context)
    a->cannotTellCtxs++;
    bool was = false;
    if(!c.cannotTell.compare_exchange_strong(was, true)) a->cannotTellCtxs--;
}

// Whether this thread is inside a read's question: set on the thread that asks (LenderThread) while the caller's lend runs. A GPU read
// or write begun there would wait for the read that waits for it: it waits neither for its turn nor at the entry gate (RoomTurn::wait,
// roomGate). One flag for the library, a read's lend can write
bool &insideQuestion();

// What a GPU read or write leaves for its end (see gpuReadZarr): its context once known, and how many slots it set aside
struct CallEnd {
    Ctx* cx = nullptr;
    int setAside = 0;
    // (of a read, for its profile: whether it looked at the free GPU memory for a part, and the first look that found it short of it, else the first
    // of all: what the part takes whole, by nvCOMP's own figure and (0: not planned so) with its memory by the count, the driver's figure, and what the
    // library's own idle buffers held, which it may use too. borrowed: whether it used lent memory; batches: of decompression on the GPU)
    bool looked = false, isShort = false, borrowed = false;
    uint64_t wants = 0, counted = 0, freeB = 0, own = 0, batches = 0;
    void look(const bool shortOf, const uint64_t wantsB, const uint64_t freeNow, const uint64_t countedB = 0, const uint64_t ownB = 0){
        if(looked && (isShort || !shortOf)) return;
        looked = true; isShort = shortOf; wants = wantsB; counted = countedB; freeB = freeNow; own = ownB;
    }
};

// Frees the buffers of every context's slots that no read or write is using, and those calls outgrew
// (gpuReleaseBuffers); frees nothing, and returns at once, while another GPU read or write is under way in the process
// (before taking any lock). A context in which the work of a slot set aside may still run is left as it is, nothing of
// it freed (a free there would wait for that work), and the other contexts are freed all the same; once that work has
// ended, a later call frees that context too.
void releaseGpuBuffers(const Api* a);

// A read's or a write's slot of the context, free until it is given back (busy = false, under c.m)
Slot& takeSlot(Ctx &c);
WriteSlot& takeWriteSlot(Ctx &c);

// GPU memory of at least need bytes in p (have of them), its contents not kept
void growDevice(const Api* a, CUdeviceptr &p, size_t &have, const size_t need);

// Pinned host memory of at least need bytes in p (have of them), keeping its first keep bytes
void growPinned(const Api* a, uint8_t* &p, size_t &have, const size_t need, const size_t keep);

// The CUDA context GPU memory belongs to: the one it was allocated in, or for memory that belongs to
// none (allocated through CUDA's virtual memory API or a stream-ordered memory pool, as PyTorch's
// expandable segments and CuPy's async pool are) its device's primary context, the one the CUDA
// runtime uses
CUcontext memoryContext(const Api* a, const void* p);

// Whether p is GPU memory (device or managed)
bool isGpuMemory(const Api* a, const void* p);

// A thread with ctx current for a cuFile call, and its own context current again after it (cuFile's
// compatibility mode can leave another one, or none, current: the copies after the reads then
// failed with an invalid context)
struct CtxFor {
    const Api* a;
    CUcontext was = nullptr;
    CtxFor(const Api* api, CUcontext c) : a(api){ a->cuCtxGetCurrent(&was); a->cuCtxSetCurrent(c); }
    ~CtxFor(){ a->cuCtxSetCurrent(was); }
    CtxFor(const CtxFor&) = delete;
    CtxFor& operator=(const CtxFor&) = delete;
};

// 16-byte aligned
inline uint64_t al16(uint64_t n){ return (n+15) & ~uint64_t(15); }

// Placing a read's blocks: the kernel gives each row of its table one thread group (kernels.cu, cz_scatter). A block of
// nelem elements that is not byte-shuffled goes in pieces of PlacePiece elements, a row each, so that a chunk that is one
// block (uncompressed, compressed by a codec of its own, or decoded on the CPU) is not left to one group's 256 threads. A
// shuffled one stays whole: the kernel finds an element's bytes by the block's length. How many rows a block takes:
const uint64_t PlacePiece = uint64_t(1) << 16;
static inline uint64_t placePieces(const uint64_t nelem, const bool shuffled){
    return shuffled ? 1 : std::max<uint64_t>(1, (nelem+PlacePiece-1)/PlacePiece);
}

// Why a GPU of compute capability cc (major * 10 + minor) cannot run cpp-zarr's GPU code: its kernels are PTX
// for compute capability 7.0 (Volta), which an older GPU cannot load
static inline std::string oldGpuText(const int cc){
    return "the NVIDIA GPU (compute capability "+std::to_string(cc/10)+"."+std::to_string(cc%10)+") is older than cpp-zarr's GPU "
           "code needs (compute capability 7.0, Volta, or newer)";
}

// What an nvCOMP status that a build which cannot run here gives (10, invalid value, or 1000, a CUDA error inside
// nvCOMP: a build for CUDA 13 gave 1000 on a Volta GPU) may mean, after "nvCOMP could not start ...ing (status n, path)";
// verb: "decompress" or "compress"
static inline std::string nvcompCannotRunHint(const int status, const char* verb){
    if(status != 10 && status != 1000) return "";
    return std::string(": that nvCOMP may not run on this GPU or with this driver (a build for CUDA 13 needs a GPU of compute "
                       "capability 7.5, Turing, or newer and a driver for CUDA 13): install the CUDA 12 build (pip install "
                       "\"cpp-zarr[gpu]\"), or set CPPZARR_NVCOMP_LIBRARY to one, or CPPZARR_NVCOMP=0 to ")+verb+" on the CPU";
}

// Whether the loaded nvCOMP runs on a GPU of compute capability cc (major * 10 + minor; 0 when not known) under this
// driver: a build of it for CUDA 13 or later (nvcompGetProperties' CUDA version) needs 7.5 (Turing) or newer, the
// oldest CUDA 13 supports (it failed on a Volta GPU, TITAN V or V100, with status 1000 at its first call), and a
// driver for that CUDA version or a later one (cuDriverGetVersion); why says so when not. (Where it does not run,
// GPU reads and writes on that GPU do without nvCOMP.) (A later CUDA version that drops Turing too would pass this
// check and fail at its first call, as an error: its floor is not known yet.)
static inline bool nvcompRunsOn(const Api* a, const int cc, std::string &why){
    if(a->nv.cudaVersion < 13000) return true;
    const int built = (int)(a->nv.cudaVersion/1000);
    const char* const hint = ": install the CUDA 12 build (pip install \"cpp-zarr[gpu]\", or set CPPZARR_NVCOMP_LIBRARY to a CUDA 12 build)";
    if(a->driverVersion > 0 && a->driverVersion/1000 < built){
        why = std::string("nvCOMP ")+a->nv.version+" (a CUDA "+std::to_string(built)+" build) needs an NVIDIA driver for CUDA "+
              std::to_string(built)+" or newer, and this one is for CUDA "+std::to_string(a->driverVersion/1000)+"."+
              std::to_string(a->driverVersion%1000/10)+hint;
        return false;
    }
    if(cc <= 0 || cc >= 75) return true;
    why = std::string("nvCOMP ")+a->nv.version+" (a CUDA "+std::to_string(built)+" build) does not run on this GPU (compute capability "+
          std::to_string(cc/10)+"."+std::to_string(cc%10)+"; it needs 7.5 or newer)"+hint;
    return false;
}

// A failure of the GPU path itself (see CPPZARR_GPU_ERROR_PREFIX): m with that prefix; and whether a message has it
static inline std::string gpuText(const std::string &m){ return CPPZARR_GPU_ERROR_PREFIX+m; }
static inline bool isGpuText(const std::string &m){ return m.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0; }

// The error of a read or write ("read", "write") whose GPU work did not finish within timeout seconds: it starts with
// "the GPU did not finish this <what> within CPPZARR_GPU_TIMEOUT (<timeout> s); its work may still write into out" (a
// write: "read the data"), the words cpp-tiff's reads and writes use, so that callers can match them
// (work false, for a call that had queued no work of its own on its streams when it failed, so that nothing of it can
// touch the caller's memory: "the streams of this <what> were not idle within CPPZARR_GPU_TIMEOUT (<timeout> s); it
// had queued no GPU work, so nothing of it writes into out"; its buffers are set aside all the same)
static inline std::string noWorkText(const char* what){
    const bool read = !std::strcmp(what, "read");
    return std::string("; it had queued no GPU work, so nothing of it ")+(read ? "writes into out" : "reads the data")+" (the "+what+
           "'s GPU buffers are set aside, and GPU reads and writes fail until those streams answer)";
}
static inline std::string timeoutText(const char* what, const double timeout, const bool work = true){
    char t[64];
    std::snprintf(t, sizeof t, "%g", timeout);
    if(!work) return std::string("the streams of this ")+what+" were not idle within CPPZARR_GPU_TIMEOUT ("+t+" s)"+noWorkText(what);
    const bool read = !std::strcmp(what, "read");
    return std::string("the GPU did not finish this ")+what+" within CPPZARR_GPU_TIMEOUT ("+t+" s); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, and GPU reads and writes fail until that work ends; damaged data can make "
           "nvCOMP hang)";
}

// The error of a read or write whose wait for its GPU work ended in a CUDA error (cudaError) rather than the clock:
// "could not confirm that the GPU finished this <what> (<error>); its work may still write into out" (a write: "read
// the data"). (work false, as timeoutText's: "could not confirm that the streams of this <what> are idle (<error>); it
// had queued no GPU work, so nothing of it writes into out".)
// After an error that ends the CUDA context (endsContext) "until that work ends" would be wrong, and what the caller can do is
// another thing: the text says so, and ends with the same words about the work.
static inline bool endsContext(const CUresult r){
    // (a fault that the GPU contained; an illegal address, a launch's time limit, an assertion; a stack error, an illegal
    // instruction, a misaligned address, a wrong address space, a program counter out of range, a failed launch; tensor memory
    // not given back; the MPS server ended this client; an error of a device outside CUDA: the ones of which the driver's
    // documentation says that the process, or for the assertion the context, cannot use CUDA any more)
    for(const int e : {226, 700, 702, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911}) if(r == e) return true;
    return false;
}
// What the error of a driver call that failed with r ends with, for those errors: every call after the one that met it fails so
#define CPPZARR_GPU_ENDED_WORDS " (after this error nothing in this process can use the GPU any more: start a new process)"
static inline const char* endedText(const CUresult r){ return endsContext(r) ? CPPZARR_GPU_ENDED_WORDS : ""; }
// The same for an error that PyTorch or CuPy met: by its number (CUDA's runtime has the driver's for these), or, where the
// library gives none (-1: PyTorch before 2.8), by whether its text has the driver's words for one of them (a null: the
// driver's own table, loaded if need be)
const char* endedText(const Api* a, CUresult r, const std::string &text);
static inline std::string unconfirmedText(const char* what, const CUresult r, const std::string &cudaError, const bool work = true){
    const bool read = !std::strcmp(what, "read");
    if(endsContext(r))
        return std::string("this ")+what+" ended with a CUDA error ("+cudaError+") after which nothing in this process can use the GPU any "
               "more, PyTorch, CuPy and MATLAB included; what they hold in GPU memory is lost. Start a new process. The cause can be "+
               (!work ? "other GPU work of this program (it had queued no GPU work)." : read ?
                "a damaged file or other GPU work of this program: to find out, read the file in a new process on the CPU, or with "
                "CPPZARR_NVCOMP=0 (its work may still write into out)." : "other GPU work of this program (its work may still read the data).");
    if(!work) return std::string("could not confirm that the streams of this ")+what+" are idle ("+cudaError+")"+noWorkText(what);
    return std::string("could not confirm that the GPU finished this ")+what+" ("+cudaError+"); its work may still "+
           (read ? "write into out" : "read the data")+" (keep "+(read ? "out" : "the data")+" alive and do not reuse it; the "+
           what+"'s GPU buffers are set aside, and GPU reads and writes fail until that work ends)";
}

// Whether message says that a call's GPU work may still run (timeoutText, unconfirmedText)
static inline bool saysWorkMayRun(const std::string &message){
    return message.find("its work may still write into out") != std::string::npos ||
           message.find("its work may still read the data") != std::string::npos;
}

// The error a GPU read or write returns: err, after "<lostWhy>: " when the call's GPU work may still run (lostWhy
// set) and err does not say so already, with CPPZARR_GPU_ERROR_PREFIX in front when err had it or lostWhy is set
static inline std::string gpuCallError(std::string err, const std::string &lostWhy){
    bool gpu = !lostWhy.empty();
    if(isGpuText(err)){
        gpu = true;
        err.erase(0, std::strlen(CPPZARR_GPU_ERROR_PREFIX));
    }
    if(!lostWhy.empty() && !saysWorkMayRun(err) && err.find(lostWhy) == std::string::npos){
        // (once is enough: unconfirmedText says it at length)
        const size_t words = lostWhy.find("nothing in this process can use the GPU any more") != std::string::npos ? err.find(CPPZARR_GPU_ENDED_WORDS) : std::string::npos;
        if(words != std::string::npos) err.erase(words, std::strlen(CPPZARR_GPU_ENDED_WORDS));
        err = lostWhy+(lostWhy.back() == '.' ? " " : ": ")+err;
    }
    return gpu ? gpuText(err) : err;
}

// When an event was last found not completed, and when completed (over)
struct EventSeen {
    std::chrono::steady_clock::time_point busy, ended;
    bool over = false;
    explicit EventSeen(const std::chrono::steady_clock::time_point began) : busy(began), ended(began) {}
    void look(const bool done){ if(!over){ (done ? ended : busy) = std::chrono::steady_clock::now(); over = done; } }
};

// Waits for the GPU's work up to ev, failing after timeout seconds (0: no limit) with timeoutText, and with
// unconfirmedText if a query of an event fails; with after, the clock starts once after has completed (the caller's
// work queued before the call: only the call's own work is timed). what: "read" or "write". (Polled: yielding for
// the first 5 ms, as a short wait, such as a write's of one chunk, ends sooner so; then 50 us apart.) work: whether the
// call has queued work of its own before ev (see timeoutText).
// seen: notes when after was last found not completed, and when completed.
// spent: so many seconds of the limit are over already (roomTaken's): a wait that finds ev not completed takes them, and leaves 0 to the next.
static inline void waitFor(const Api* a, CUevent ev, const double timeout, const char* what, CUevent after = nullptr,
                           const bool work = true, EventSeen* const seen = nullptr, double* const spent = nullptr){
    auto t0 = std::chrono::steady_clock::now();
    const auto first = t0;
    bool started = after == nullptr;
    double over = 0;
    for(;;){
        const CUresult r = a->cuEventQuery(ev);
        if(r == 0){ if(seen) seen->look(true); return; }
        if(spent && *spent > 0){ over = *spent; *spent = 0; }
        // (a CUDA error, not the clock: whether the work has ended is not known)
        if(r != 600 /* CUDA_ERROR_NOT_READY */) throw Fail(unconfirmedText(what, r, errorText(a, r), work));
        // (the clock starts once the caller's work before the call is done: only the call's own work is timed)
        if(!started){
            const CUresult q = a->cuEventQuery(after);
            if(q == 0 || q == 600){ if(seen) seen->look(q == 0); }
            if(q == 0){ started = true; t0 = std::chrono::steady_clock::now(); }
            else if(q != 600) throw Fail(unconfirmedText(what, q, errorText(a, q), work));
        }
        else if(timeout > 0 && over+std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() > timeout)
            throw Fail(timeoutText(what, timeout, work));
        // (on Windows a sleep of 50 us lasts the system timer's period, 1 to 15.6 ms: a wait longer than 5 ms can end that
        // much after its work; not measured, as no Windows machine here has an NVIDIA GPU)
        if(std::chrono::steady_clock::now()-first > std::chrono::milliseconds(5)) std::this_thread::sleep_for(std::chrono::microseconds(50));
        else std::this_thread::yield();
    }
}

// (kept out of line: inlined into the readers' and writers' big functions, such helpers left the compiler less room to
// inline vector's push_back elsewhere in the file, whose out-of-line copy the Windows DLL would then export)
#if defined(__GNUC__)
#define CPPZARR_NOINLINE __attribute__((noinline, unused))
#else
#define CPPZARR_NOINLINE
#endif

// After an error: waits for the work queued so far on streams s[0..n) (at most 4; null ones left out), with one time
// limit for all of them (the first stream waits for the others' events, then the host for one event after it), and
// returns why that work may still run ("" once it has ended): a timeout, or a CUDA error. work: whether the call has
// queued work of its own on them, which may touch the caller's memory; without, only their waits for the caller's
// event are there, and the reason says so (see timeoutText). spent: as waitFor's.
CPPZARR_NOINLINE static std::string waitForStreams(const Api* a, const CUstream* s, const size_t n, const double timeout,
                                         const char* what, CUevent after, const bool work = true, EventSeen* const seen = nullptr,
                                         double* const spent = nullptr){
    CUevent ev[4] = {nullptr, nullptr, nullptr, nullptr};
    CUstream first = nullptr;
    std::string why;
    CUresult r = 0;
    for(size_t i = 0; i < n && i < 4 && !r; i++){
        if(!s[i]) continue;
        if(!first){ first = s[i]; continue; }
        r = a->cuEventCreate(&ev[i], 0x2 /* CU_EVENT_DISABLE_TIMING */);
        if(!r) r = a->cuEventRecord(ev[i], s[i]);
        if(!r) r = a->cuStreamWaitEvent(first, ev[i], 0);
    }
    CUevent end = nullptr;
    if(first && !r) r = a->cuEventCreate(&end, 0x2 /* CU_EVENT_DISABLE_TIMING */);
    if(first && !r) r = a->cuEventRecord(end, first);
    if(r) why = unconfirmedText(what, r, errorText(a, r), work);
    else if(first){
        try{ waitFor(a, end, timeout, what, after, work, seen, spent); }
        catch(const std::exception &e){ why = e.what(); }
    }
    if(end) a->cuEventDestroy(end);
    for(CUevent e : ev) if(e) a->cuEventDestroy(e);
    return why;
}

// The errors of a read or write ("read", "write") given a stream it cannot follow, said before anything is queued
// (checkCallerStream): the stream is being captured into a CUDA graph; or it is the legacy default stream while a
// stream that synchronizes with it (one not made non-blocking) is being captured in its context
static inline std::string capturingStreamText(const char* what, const bool invalidated){
    return std::string("the stream given to this ")+what+" is being captured into a CUDA graph (cuStreamBeginCapture, torch.cuda.graph, "
           "CuPy's begin_capture)"+(invalidated ? ", a capture that an earlier error has invalidated" : "")+": a GPU "+what+
           " runs at once and cannot be captured. Nothing was queued, and the capture is as it was: give the "+what+
           " a stream that is not being captured, or call it once the capture has ended";
}
static inline std::string legacyCaptureText(const char* what){
    return std::string("this ")+what+" was given the legacy default stream (or none), which CUDA lets nobody use while a stream that "
           "is not non-blocking is being captured into a CUDA graph in the same context (CuPy's Stream() is such a stream; "
           "PyTorch's streams are non-blocking). Nothing was queued, and the capture is as it was: give the "+what+
           " a non-blocking stream of your own, capture on a non-blocking stream, or call it once the capture has ended";
}

// Before a call records its event on the caller's stream (the only thing it puts there): fails, with nothing queued and
// without touching a capture under way, when CUDA would refuse that event in every capture mode and invalidate the
// capture. cuStreamIsCapturing only looks: it says that stream is being captured (its status: 1 active, 2 invalidated),
// and for the legacy default stream it fails with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT (906) while a stream that
// synchronizes with the legacy stream is being captured in the context. (An event recorded on a stream that is being
// captured is a captured event, and a stream that waits for one joins the capture: the call's work on its slot's
// stream would be captured instead of run, its own wait would fail with CUDA_ERROR_CAPTURED_EVENT, and the capture
// would be invalidated. The legacy default stream takes nothing while it would depend on a captured stream:
// cuEventRecord fails with CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, and the capture is invalidated.) Anything else it
// answers is left to cuEventRecord. The context must be current. what: "read" or "write". (Kept out of line, as
// waitForStreams is.)
CPPZARR_NOINLINE static void checkCallerStream(const Api* a, CUstream stream, const char* what){
    if(!a->cuStreamIsCapturing) return;
    int status = 0;
    const CUresult r = a->cuStreamIsCapturing(stream, &status);
    if(r == 906 /* CUDA_ERROR_STREAM_CAPTURE_IMPLICIT */) throw Fail(gpuText(legacyCaptureText(what)));
    if(!r && status != 0 /* CU_STREAM_CAPTURE_STATUS_NONE */) throw Fail(gpuText(capturingStreamText(what, status == 2)));
}

// Whether an event recorded on the caller's stream now would go into a capture, or be refused beside one (see checkCallerStream)
static inline bool streamCaptured(const Api* a, CUstream stream){
    int status = 0;
    if(!a->cuStreamIsCapturing) return false;
    const CUresult r = a->cuStreamIsCapturing(stream, &status);
    return r == 906 /* CUDA_ERROR_STREAM_CAPTURE_IMPLICIT */ || (!r && status != 0);
}

// A slot's stream (made the first time: non-blocking, so that it and the legacy default stream do not synchronize with
// each other; the driver can still run the work of both on one hardware channel, where the legacy default stream's
// copies then wait while this stream has two or more kernels or memsets queued that cannot start: see README.md),
// waiting for after (the event a call records on its caller's stream as it starts) before the
// work queued on it next: a call's GPU work goes on its slots' streams, never on the caller's, so that work of a call
// that timed out never holds up the caller's other work on that stream. The stream is part of the call's setup: short of
// GPU memory, it throws NoGpuMemory (ckSetup), which the call takes as it takes a part's shortfall (see setupWithRoom)
static inline void ckSetup(const Api* a, CUresult r, const char* what);
template <typename S>
static inline CUstream slotStream(const Api* a, S &sl, CUevent after){
    if(!sl.stream){
        // (kept only once made: a call that failed is tried again)
        CUstream st = nullptr;
        ckSetup(a, a->cuStreamCreate(&st, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        sl.stream = st;
    }
    if(after) ck(a, a->cuStreamWaitEvent(sl.stream, after, 0), "cuStreamWaitEvent");
    return sl.stream;
}

// Sets a slot aside whose GPU work, on its own stream, may still run (under its context's lock): no call takes it, and
// every GPU read and write in its context fails at once until that work has ended (lostWorkPendingLocked), however long
// it runs; calls in other contexts go on
template <typename S>
static inline void setAside(const Api* a, Ctx &c, S &sl){
    // (a slot of a context found reset meanwhile: its work went with the reset, and the slot is never used again)
    if(c.stale) sl.dead = true;
    else if(!sl.lost){
        sl.lost = true;
        c.lostCount++;
        a->setAsideSlots++;
    }
    sl.busy = false;
}

// Whether a set-aside slot's work may still run (its stream not idle); a slot whose work has ended goes back to use,
// its buffers kept: never freed while the work may run, as a free waits for the GPU's work. A query that fails (a
// sticky CUDA error of the context, or the stream captured into a graph) makes the slot dead: no longer set aside nor
// counted, so that it holds up no free in its context, and never used again (every call in a context with a sticky
// error fails anyway). Under its context's lock.
template <typename S>
static inline bool stillLost(const Api* a, S &sl){
    if(!sl.lost || !sl.stream) return false;
    const CUresult r = a->cuStreamQuery(sl.stream);
    // (900 to 907: a stream capture in another thread; the work may still run, and the stream answers once the capture has ended)
    if(r == 600 /* CUDA_ERROR_NOT_READY */ || (r >= 900 && r <= 907)) return true;
    if(r) sl.dead = true;
    return false;
}
template <typename S>
static inline void backToUse(const Api* a, Ctx &c, S &sl){
    if(!sl.lost) return;
    sl.lost = false;
    c.lostCount--;
    a->setAsideSlots--;
}

// Whether GPU work of an earlier call that timed out (a slot set aside) is still queued or running in c, under c's lock
// (c's context current): its slots are put back to use once the work of all of them has ended: one's may take its
// bytes from another's pinned memory, see Pair. Waits for nothing (cuStreamQuery).
// Every GPU read and write asks it of its own context first (context), before any allocation, free or queued work, and
// fails at once while it is: a free (cuMemFree, cuMemFreeHost) waits for the GPU work of its own context, which may
// never end.
static inline bool lostWorkPendingLocked(const Api* a, Ctx &c){
    bool pending = false;
    for(auto &sl : c.slots) pending = stillLost(a, *sl) || pending;
    for(auto &sl : c.writeSlots) pending = stillLost(a, *sl) || pending;
    if(!pending){ for(auto &sl : c.slots) backToUse(a, c, *sl); for(auto &sl : c.writeSlots) backToUse(a, c, *sl); }
    return pending;
}

// The error of a call made while lostWorkPendingLocked (cpp-tiff's words)
static inline std::string lostWorkText(){
    return "the GPU is still running the work of an earlier call that timed out, so GPU reads and writes cannot run until "
           "it ends (see CPPZARR_GPU_TIMEOUT)";
}

// Whether a slot of c is set aside (its work may still run, or has ended and no call has looked since): one atomic
// load, a hint unless made under c's lock
static inline bool setAsideIn(const Ctx &c){ return c.lostCount.load() > 0; }

// Thrown where a part of a read or a write cannot have its GPU buffers: need more bytes of GPU memory, with freeB free.
// The call then makes room and works in smaller parts (see RoomTurn, freeOrKeep's idle, and the calls' "again"), and
// fails with noMemoryText when that is not enough either. setup: what had no room was the call's setup (its streams and
// events, see ckSetup), which smaller parts do not help: need and freeB 0. (In an unnamed namespace, as RoomTurn is:
// thrown and caught within one source file, on the calling thread, and so no name of it is among the library's exports.)
namespace {
struct NoGpuMemory : Fail {
    uint64_t need, freeB;
    bool setup, host;   // (host: what had no room was pinned host memory of the setup, see ckSetupHost)
    // (extra: the part of need that nvCOMP's start in the context must find free, nvStartExtra; 0: none)
    uint64_t extra;
    // (what had no room was the memory the driver keeps for the context's kernels, see kernelArea: need is about its size,
    // and smaller parts do not help it)
    bool area;
    NoGpuMemory(const uint64_t n, const uint64_t f, const bool s = false, const bool h = false, const uint64_t x = 0, const bool ar = false)
        : Fail(CPPZARR_GPU_ERROR_PREFIX "Not enough GPU memory"), need(n), freeB(f), setup(s), host(h), extra(x), area(ar) {}
};
// nvCOMP's start in a context failed for good (nvStartRetry): the call does that codec's work on the CPU, or fails with this
// (here for the same reason)
struct NvStartFailed : Fail { using Fail::Fail; };
}  // namespace

// For a call's setup (its slots' streams, its events, a read's pinned check buffer): ck, but CUDA_ERROR_OUT_OF_MEMORY
// throws NoGpuMemory(0, 0, true), which the call takes as a shortage (see setupWithRoom), not as an error of its own:
// with 21 MiB free, 4 reads at once failed "cuStreamCreate: out of memory" in the sibling library cpp-tiff
static inline void ckSetup(const Api* a, const CUresult r, const char* what){
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoGpuMemory(0, 0, true);
    ck(a, r, what);
}
// ckSetup for pinned host memory of the setup (cuMemHostAlloc): a shortage the same way (the library's kept pinned
// buffers are freed with its GPU buffers), whose error names pinned host memory
static inline void ckSetupHost(const Api* a, const CUresult r, const char* what){
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoGpuMemory(0, 0, true, true);
    ck(a, r, what);
}

// The device's free memory, as the driver gives it (0 when it does not say; 1 where it says that nothing is free: every
// question here takes 0 as "cannot say" and goes on, and with nothing free a codec's start then failed (status 1000) and
// was marked as one that cannot start in that context, for the life of the process)
static inline uint64_t freeGpuMemory(const Api* a){
    size_t freeB = 0, totalB = 0;
    if(a->cuMemGetInfo(&freeB, &totalB)) return 0;
    return freeB ? freeB : 1;
}

// The bytes a GPU buffer for need bytes is made with: need (at least 1 MiB, so that small calls of changing sizes do
// not make their buffers anew; exact, a call short of GPU memory: at least 16 bytes). No more than that: through
// 1.9.0 a quarter was added, which kept a fifth more GPU memory between calls and saved calls that each need a
// little more than the last 2 ms each (33 reads growing from 0.5 to 1 GiB on an A100: 2523 against 2457 ms).
static inline size_t grownBytes(const size_t need, const bool exact){
    return std::max<size_t>(need, exact ? 16 : 1 << 20);
}

// Whether c is marked "cannot tell" (see Ctx's cannotTell): a slot's GPU buffers are then never let go, by a call short
// of GPU memory or at its end: a buffer let go there could not be freed (a free waits for the context's work, which no
// slot can be asked about) and would stay in the context's list for its life, while the slot, emptied, would need new
// buffers at its next call, which a device short of memory may not have. Kept in the slot, they serve its later calls.
// (One relaxed load, made only where a call lets buffers go or grows one)
static inline bool keepsBuffers(const Ctx &c){
    return c.cannotTell.load(std::memory_order_relaxed);
}

// Room for one more entry in a list of buffers to free (dev, host), made before a buffer is allocated whose outgrown
// one goes in the list after it: that push_back then cannot throw (std::bad_alloc, host memory short), which would
// lose the new buffer. Grows the list geometrically, never by one, and runs only when a buffer grows.
static inline void roomForOne(std::vector<uint64_t> &v){
    if(v.size() == v.capacity()) v.reserve(std::max<size_t>(8, 2*v.size()));
}

// The bytes a buffer of have bytes (0: none there) is grown to for need bytes (growDeviceLater, growComp): grownBytes,
// and in a context c marked "cannot tell" (keepsBuffers) with a buffer there, at least twice have
static inline size_t grownBytesIn(const size_t need, const size_t have, const bool exact, const Ctx* c){
    const size_t n = grownBytes(need, exact);
    return have && c && keepsBuffers(*c) ? std::max<size_t>(n, 2*have) : n;
}

// A buffer of a call's slot grown to at least need bytes: the one it outgrew is not freed now but put in dev (GPU
// memory) or host (pinned host memory), which freeOrKeep frees once the call's GPU work has ended: a free waits for
// the GPU's work, an earlier part's of the same call too, which may never end. Throws NoGpuMemory when the GPU lacks
// the memory. In a context c marked "cannot tell" (keepsBuffers), where what goes to dev stays for the context's life:
// the buffer outgrown is put in dev only once the new one is made (on NoGpuMemory the slot keeps it), and the new one is
// made of twice its size when that is more than the need (never of the need alone), so that each buffer outgrown there
// is at most half the one that replaced it: those one buffer of a slot outgrew come to less than its size, which is less
// than twice the largest need it grew for (or 1 MiB). Its size is grownBytesIn's, which checkGpuMemory counts too.
static inline void growDeviceLater(const Api* a, CUdeviceptr &p, size_t &have, const size_t need, std::vector<uint64_t> &dev,
                                   const bool exact = false, const Ctx* c = nullptr){
    if(need <= have) return;
    if(p && c && keepsBuffers(*c)){
        const size_t n = grownBytesIn(need, have, exact, c);
        roomForOne(dev);
        CUdeviceptr q = 0;
        const CUresult r = a->cuMemAlloc(&q, n);
        if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoGpuMemory(n, freeGpuMemory(a));
        ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
        dev.push_back((uint64_t)p);
        p = q;
        have = n;
        return;
    }
    if(p){
        const uint64_t old = (uint64_t)p;
        dev.push_back(old);
    }
    p = 0;
    have = 0;
    const size_t n = grownBytes(need, exact);
    const CUresult r = a->cuMemAlloc(&p, n);
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */){
        p = 0;
        throw NoGpuMemory(n, freeGpuMemory(a));
    }
    ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
    have = n;
}
// What a part's GPU buffers need more than the device has free, before any of them is made: buffers of n sizes
// (need[i] bytes where have[i] are there) that must grow throw NoGpuMemory together when the device's free memory is
// less than they come to, so that a part that cannot have all of its buffers makes none. (Nothing is asked of the
// driver when none must grow, as in every call after the first of its size.) extra: bytes that must stay free beyond
// the buffers (nvStartExtra: nvCOMP's start at a context's first use of it), counted with them and thrown with them
// (NoGpuMemory's extra); with extra the driver is asked also when no buffer must grow. c: the call's context; marked
// "cannot tell", each buffer counted at the size it grows to there (grownBytesIn: at least twice the one it outgrows,
// which it keeps until the new one is made), so that the check, the allocation and the error's figure agree. Returns the
// bytes the buffers need at the least. spare (when given): what is free beyond the buffers and extra (0: nothing asked, or
// the driver does not say).
static inline uint64_t checkGpuMemory(const Api* a, const size_t* need, const size_t* have, const size_t n, const bool exact,
                                  const uint64_t extra = 0, const Ctx* c = nullptr, uint64_t* spare = nullptr){
    uint64_t more = 0, least = 0;
    if(spare) *spare = 0;
    for(size_t i = 0; i < n; i++){
        if(need[i] <= have[i]) continue;
        more += grownBytesIn(need[i], have[i], exact, c);
        least += grownBytesIn(need[i], have[i], true, c);
    }
    if(!more && !extra) return 0;
    const uint64_t freeB = freeGpuMemory(a);
    // (with the bytes it needs at the least)
    if(freeB && more+extra > freeB) throw NoGpuMemory(least+extra, freeB, false, false, extra);
    if(spare && freeB) *spare = freeB-more-extra;
    return least;
}
static inline void growPinnedLater(const Api* a, uint8_t* &p, size_t &have, const size_t need, const size_t keep,
                                   std::vector<uint64_t> &host, const size_t least = 1 << 20){
    if(need <= have) return;
    if(keep && !p) throw Fail(CPPZARR_GPU_ERROR_PREFIX "An internal error: pinned host memory whose bytes are to be kept is gone");
    size_t n = std::max<size_t>(need+need/4, least);
    if(p) roomForOne(host);
    void* q = nullptr;
    int r = a->cuMemHostAlloc(&q, n, 0);
    // (refused with the quarter more: once more for what is needed alone)
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */ && n > need) r = a->cuMemHostAlloc(&q, n = need, 0);
    ck(a, r, "Could not allocate pinned host memory (cuMemHostAlloc)");
    if(keep && p) memcpy(q, p, keep);
    if(p){
        const uint64_t old = (uint64_t)(uintptr_t)p;
        host.push_back(old);
    }
    p = static_cast<uint8_t*>(q);
    have = n;
}
// A GPU read or write under way, from its start to its end (Api's callsInFlight)
struct CallInFlight {
    const Api* a;
    explicit CallInFlight(const Api* api) : a(api) { a->callsInFlight++; }
    ~CallInFlight(){ a->callsInFlight--; }
};

// A slot's GPU buffers let go into dev, for freeOrKeep to free (its pinned host memory stays: pinning it again takes
// far longer than making GPU buffers again); under its context's lock, or for a slot the call holds with none of its
// work queued. Each size is cleared with its pointer, so that a push_back that throws (std::bad_alloc) leaves no slot
// with a null buffer and a size (which a later call would take as there, and use)
static inline void dropDevice(Slot &s, std::vector<uint64_t> &dev){
    s.waits = 0;
    for(uint64_t &v : s.asIf) v = 0;
    s.single = s.large = false;
    if(s.compRegistered){
        if(const Cufile* cf = cufile(nullptr)) cf->bufDeregister((const void*)(uintptr_t)s.comp);
        s.compRegistered = false;
    }
    CUdeviceptr* const p[4] = {&s.comp, &s.dec, &s.work, &s.temp};
    size_t* const b[4] = {&s.compBytes, &s.decBytes, &s.workBytes, &s.tempBytes};
    for(int k = 0; k < 4; k++){
        if(*p[k]) dev.push_back((uint64_t)*p[k]);
        *p[k] = 0;
        *b[k] = 0;
    }
}
// (only those more than over bytes larger than need)
static inline void dropLarger(Slot &s, const uint64_t* need, const uint64_t over, std::vector<uint64_t> &dev){
    CUdeviceptr* const p[4] = {&s.comp, &s.dec, &s.work, &s.temp};
    size_t* const b[4] = {&s.compBytes, &s.decBytes, &s.workBytes, &s.tempBytes};
    for(int k = 0; k < 4; k++){
        if(!*p[k] || *b[k] <= need[k]+over) continue;
        s.large = false;
        if(!k && s.compRegistered){
            if(const Cufile* cf = cufile(nullptr)) cf->bufDeregister((const void*)(uintptr_t)s.comp);
            s.compRegistered = false;
        }
        dev.push_back((uint64_t)*p[k]);
        *p[k] = 0;
        *b[k] = 0;
    }
}
static inline void dropDevice(WriteSlot &s, std::vector<uint64_t> &dev){
    CUdeviceptr* const p[7] = {&s.din, &s.unc, &s.comp, &s.work, &s.temp, &s.dops, &s.packed};
    size_t* const b[7] = {&s.dinBytes, &s.uncBytes, &s.compBytes, &s.workBytes, &s.tempBytes, &s.dopsBytes, &s.packedBytes};
    for(int k = 0; k < 7; k++){
        if(*p[k]) dev.push_back((uint64_t)*p[k]);
        *p[k] = 0;
        *b[k] = 0;
    }
}

// ---------------------------------------------------------------- room behind the decoded blocks
// A read's decode buffer can have room around it that costs one small block of GPU memory a device (gpuroom.h), so that zstd frames whose headers
// allow more than their place holds need not be followed first. The library's buffers that have it, of every context; never destroyed
cppzarr_gpuroom::Rooms& rooms();
// The driver's calls for it
cppzarr_gpuroom::Calls roomCalls(const Api* a);
// Whether the buffer p that rooms().make has just made for c can be used (Rooms::fit). A device's first one is checked, on the stream s, once a process: that waits for its
// own small work, as a part waits for its own, once `after` has completed (as waitFor), and within the same limit: `seconds`, CPPZARR_GPU_TIMEOUT or the read's own
// (0: as long as it takes). took: how long it waited is added to it, for the read's next wait (waitFor's spent). It gives up a little before the limit
// (CheckShare of it): the stream s alone may be held up, and the read's own work, which nobody has waited for yet, end at once. No lock may be held here
constexpr double CheckShare = 0.9;
bool roomTaken(const Api* a, const Ctx &c, uint64_t p, CUstream s, double seconds, CUevent after, double* took = nullptr);
// The room a buffer is made with: bytes in front and behind, and how often the block lies in the longer of the two. behind 0: none
struct RoomShape {
    size_t front, behind, pieces;
    RoomShape(const size_t f = 0, const size_t b = 0, const size_t p = 0) : front(f), behind(b), pieces(p) {}
};
// Whether a room's block is at most a quarter of what the part's four GPU buffers (holds bytes) come to with it
static inline bool roomFits(const RoomShape &s, const uint64_t holds){ return 3*(uint64_t)(s.behind/s.pieces) <= holds; }
// The shortest that has so much in front and behind, up to most behind: of three, where it fits the part's buffers (roomFits), else of three with a block of
// 16 MiB, for buffers of any size (0, where none has)
static inline RoomShape roomShape(const uint64_t front, const uint64_t behind, const uint64_t most, const uint64_t holds){
    const size_t M = (size_t)1 << 20;
    if(!front && !behind) return RoomShape();
    const auto serves = [&](const RoomShape &s){ return s.behind <= most && front <= s.front && behind <= s.behind; };
    for(const RoomShape &s : {RoomShape(16*M, 256*M, 16), RoomShape(64*M, 1024*M, 16), RoomShape(64*M, 2048*M, 32)})
        if(serves(s)){
            if(roomFits(s, holds)) return s;
            break;
        }
    for(const RoomShape &s : {RoomShape(16*M, 256*M, 16), RoomShape(16*M, 512*M, 32), RoomShape(16*M, 1024*M, 64)}) if(serves(s)) return s;
    return RoomShape();
}
// The GPU memory to be free where one is made that takes `takes` bytes: four times that and three times the part's buffers (holds bytes: two parts in flight, and
// the buffer that this one takes the place of); for a read of one part (and for roomLeast's in any read) eight times the room's block, also where the device has it
// already, and the buffers to be made now (makes bytes): the one that this one takes the place of is there until the call ends, and that much stays for others meanwhile
static inline uint64_t roomNeeds(const bool onePart, const RoomShape &s, const uint64_t takes, const uint64_t holds, const uint64_t makes){
    return onePart ? 8*std::max<uint64_t>(takes, s.behind/s.pieces)+makes : 4*takes+3*holds;
}
// The room where less than that is free, for frames that ask for so much behind: from a block of 4 MiB, 128 MiB behind, or 256 or 512
static inline RoomShape roomLeast(const uint64_t behind){
    const size_t block = (size_t)4 << 20;
    size_t n = 32;
    while(n < 128 && n*block < behind) n *= 2;
    return RoomShape(block, n*block, n);
}
// What a part's decode buffer is to be made anew with: the room that its frames ask for, the one to take where there is not enough memory free for that
// (behind 0: none), whether the read has no other part, and what the least one leaves free for the read's later parts (laterNeeds)
struct RoomWish {
    RoomShape room, least;
    bool onePart;
    uint64_t later;
    RoomWish(const RoomShape &r = RoomShape(), const RoomShape &l = RoomShape(), const bool one = false, const uint64_t n = 0) : room(r), least(l), onePart(one), later(n) {}
};
// What a slot's four GPU buffers hold, and what they have served
struct SlotHolds {
    uint64_t bytes[4] = {0, 0, 0, 0};
    PartsServed served;
    SlotHolds() = default;
    explicit SlotHolds(const Slot &s) : bytes{s.compBytes, s.decBytes, s.workBytes, s.tempBytes}, served(s.served) {}
};
// The GPU memory that a read may still ask for after the part `part`, whose four buffers take `need` bytes, for its later parts (in their order). They go by turns into the
// other slot and into part's own (mine: before part grows it). Each is reckoned from part's needs by its size, and an eighth more, in whole
// pages; nothing for one that its slot's buffers serve already. ~0: of several kinds, which part's needs do not tell
static inline uint64_t laterNeeds(const PartSize &part, const size_t (&need)[4], const std::vector<PartSize> &later, SlotHolds other, SlotHolds mine){
    const uint64_t page = (uint64_t)2 << 20;
    const auto times = [](const uint64_t n, const uint64_t of){ return (double)n/(double)std::max<uint64_t>(1, of); };
    uint64_t all = 0;
    // (once they are grown for it)
    mine.served.add(part, mine.bytes);
    for(size_t i = 0; i < later.size(); i++){
        const PartSize &p = later[i];
        if(!part.kind || p.kind != part.kind) return ~(uint64_t)0;
        SlotHolds &s = i%2 ? mine : other;
        const double larger = std::max(times(p.chunks, part.chunks), times(p.stored, part.stored));
        if(!s.served.serves(p, s.bytes)) for(int k = 0; k < 4; k++){
            const uint64_t about = (uint64_t)((double)need[k]*larger), most = about+about/8;
            if(s.bytes[k] >= most) continue;
            s.bytes[k] = grownBytes((size_t)most, false);
            all += (s.bytes[k]+page-1)/page*page;
        }
    }
    return all;
}
// The room is worth making once following frames that it would have spared took more than RoomWorthNs in the context (Ctx's followedNs, and this part's):
// a room of 16 pieces takes about a third of that to make and to let go again, one of 64 about as long, one of 128 twice.
// Each time it is not had, for want of memory or because the driver refused, or is let go as a read is short of memory, the count starts again and twice
// as much is asked for, up to RoomMostNs: a program that is short again and again has it made ever more seldom
constexpr int64_t RoomWorthNs = 6000000, RoomMostNs = 64*RoomWorthNs;
// (of the time that following n frames takes one thread, what passes where so many threads share them: the others sleep between reads, and the first has
// followed for up to FollowAloneNs before they are there; one that is done by then has shared nothing)
constexpr uint64_t FollowAloneNs = 750000;
static inline int64_t followedIn(const uint64_t ns, const uint64_t n, const int threads){
    const uint64_t share = std::min<uint64_t>(n, (uint64_t)std::max(1, threads));
    return (int64_t)(share < 2 ? ns : std::min(ns, ns/share+FollowAloneNs));
}
static inline void roomAsked(Ctx &c, const bool made){
    c.followedNs = 0;
    if(made) c.roomMade = true;
    else c.roomAtNs = std::min(2*c.roomAtNs.load(), RoomMostNs);
}
// Buffers in list go for want of memory: where one has room, that counts as not had, once for all made since the last time
void roomShort(Ctx &c, const std::vector<uint64_t> &list);
// When buffers with room may be let go: only as a call ends or its program gives them back, and inside a call for want of memory
enum class RoomGoes { No, AtEnd, Short };
// The GPU buffers in list freed, and list emptied; under c's lock, with c current. Those with room last, only when they may (goes) and only where
// all work of the slots' streams is seen to have ended: letting them go waits for none, as a free does. One that is not let go now stays in c's
// laterRooms. Whether all went
bool freeAll(const Api* a, Ctx &c, std::vector<uint64_t> &list, RoomGoes goes);

// Every entry of from appended to to, and from emptied: all or none (std::bad_alloc leaves both lists as they were), so
// that no buffer is ever in two lists (freed twice) or in none
static inline void moveAll(std::vector<uint64_t> &from, std::vector<uint64_t> &to){
    to.insert(to.end(), from.begin(), from.end());
    from.clear();
}
// A call's let-go buffers put in its context's lists, for a later call to free
static inline void keepLater(Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host){
    moveAll(dev, c.laterDev);
    moveAll(host, c.laterHost);
}
namespace {
// A GPU read or write counted as under way in its context (Ctx's inFlight), from enter to its end: counted out by its
// end-of-call freeOrKeep (under c's lock, once its buffers are in c's lists or freed), else as it returns. Order at a
// call's entry: its context made current, its stream checked, context() (which fails while set-aside work may run in
// that context), the context's entry gate (roomGate; after a wait there the context is looked up again, as it may have
// been reset), then enter, before the call takes a slot or queues any work in it. Counting after context() is safe: a
// free in c is decided under c's lock (freeOrKeep), and a call has GPU work in c only once it has taken a slot, under
// that lock: a call counted before the freer's test is seen, and one counted after it waits for a slot until the frees
// are done.
struct CtxCall {
    Ctx* c = nullptr;
    uint64_t mine = 0;
    CtxCall(){}
    CtxCall(const CtxCall&) = delete;
    CtxCall& operator=(const CtxCall&) = delete;
    void enter(Ctx &cx){
        c = &cx;
        c->inFlight++;
        mine = ++c->entered;
    }
    // (whether another call has entered since, under way or not)
    bool joined(const Ctx &cx) const { return cx.entered.load() != mine; }
    // (counted out now, once: at its end-of-call freeOrKeep in c, under c's lock)
    void out(const Ctx &cx){
        if(c == &cx){ c->inFlight--; c = nullptr; }
    }
    ~CtxCall(){ if(c) c->inFlight--; }
};
}  // namespace

// Whether freeOrKeep would free now in context c: no slot of c is set aside, c is not marked "cannot tell" (work may run
// there that no slot can be asked about: a free would wait for it, see Ctx's cannotTell), and no other call is under way
// in c (calls that wait for the others' end for want of GPU memory do not count: see RoomTurn; calls in other contexts do
// not either: c's frees wait for c's own GPU work alone, see Ctx's inFlight; nor does a slot set aside in another
// context, for the same reason). (Only a hint, unless made under ctxMutex.)
static inline bool freesNow(const Api*, const Ctx &c){
    return !setAsideIn(c) && !c.cannotTell.load() && c.inFlight.load()-c.waiting.load() <= 1;
}

// The buffers of large parts that c's slots still keep after such a read met another call (Ctx's largeParts): calls side by side need that memory (c's lock held)
static inline void dropLarge(Ctx &c, std::vector<uint64_t> &dev){
    if(c.largeParts != Ctx::Refused || c.stale) return;
    for(auto &s : c.slots) if(s->large && !s->busy && !s->lost && !s->dead) dropDevice(*s, dev);
}

// At a call's end, once its GPU work has ended or its slots are set aside: the buffers it let go (dev, host) freed,
// with those c kept before, unless a slot of c is set aside or another call is under way in c (a free waits for
// the GPU work of c, theirs too, which may be stuck: then they are kept in c, and freed by a later call in c that ends alone
// with none set aside there, or by gpuReleaseBuffers). Slots set aside in other contexts do not matter: their work is
// not waited for here. The check is made under the contexts' lock (Api's ctxMutex), which
// every call takes in context() before any of its GPU work, and c's lock, which is held through the frees: a call in
// c that starts meanwhile waits for a slot (takeSlot, takeWriteSlot) until the frees are done, before it queues work
// on one, while calls on other GPUs go on (ctxMutex is let go before the frees, which wait for c's work alone). (A
// free still waits for any other GPU work in c, the caller's own on other streams included.) more(arg, host): called
// under c's lock when the frees are made now, to let go more pinned buffers (into host), such as the slots' buffers a
// read keeps only below a cap. c's lock is only tried under ctxMutex, never waited for: it is held by another call's
// frees in c, which wait for the GPU's work, and every call takes ctxMutex in context() first, so that waiting for it
// there would make every GPU read and write of the process, on any GPU, wait for those frees. When it is held, ctxMutex
// is let go and nothing is freed: the call's own buffers are put in c's, for a later call that ends alone, its lock
// then waited for without ctxMutex (only this call waits, as it would for a slot). A call that took no slot outgrew
// no buffer and does not come here.
// Also where a call short of GPU memory makes room, with none of its GPU work queued (idle true): when the frees are
// made now, the GPU buffers of every slot of c that no call holds, reads' and writes', are freed with them (the
// library's own kept buffers; the next call that takes such a slot makes its buffers again). Calls that wait for the
// others' end for want of GPU memory (Ctx's waiting: see RoomTurn) do not count as under way: they have no GPU
// work queued, and the GPU buffers of their slots are in c's list, freed here with the rest. Returns whether the
// frees were made now, all of them (see freeAll).
// ending: the call's CtxCall at its end-of-call freeOrKeep: the call is counted out under c's lock, when it keeps once
// its buffers are in c's lists, when it frees once the frees are done, so that of calls ending together exactly one of
// the last frees what they all kept (the decision counts the deciding call itself, <= 1: a call that decided before it,
// and kept, is out by then), and a call waiting for its turn for want of GPU memory has it only once the memory is
// back; without it two calls ending together could each see the other still under way and both keep (the sibling
// library cpp-tiff's rule too). The call lets c's lock go only as it returns, after it is counted out: a call waiting
// for its turn that then sees itself alone takes and lets go c's lock before it goes on (RoomTurn), so that its own
// freeOrKeep does not find the lock still held and keep. When c's lock is busy (the try below), the call waits for it,
// also with nothing of its own to give back, and frees there when it is then the last (decided as above, the call still
// counted), under c's lock without the contexts' lock, as below.
// shortEnd: a call short of memory lets buffers with room go at its end, still counted, without the idle slots' others.
static inline bool freeOrKeep(const Api* a, Ctx &c, std::vector<uint64_t> &dev, std::vector<uint64_t> &host,
                              void (*more)(void*, std::vector<uint64_t>&) = nullptr, void* arg = nullptr, const bool idle = false,
                              CtxCall* ending = nullptr, const bool shortEnd = false){
    const RoomGoes goes = idle || shortEnd ? RoomGoes::Short : ending ? RoomGoes::AtEnd : RoomGoes::No;
    if(goes == RoomGoes::Short) roomShort(c, dev);
    // (self: whether the deciding call is still counted under way: a call already counted out that comes here again,
    // after an exception past its end-of-call freeOrKeep, decides as one not under way)
    const int self = ending && ending->c != &c ? 0 : 1;
    // (ctxMutex taken by hand and let go before the frees; c's lock held to the end)
    struct Held {
        std::mutex &m;
        bool held;
        ~Held(){ if(held) m.unlock(); }
    } ctxHeld{a->ctxMutex, false};
    a->ctxMutex.lock();
    ctxHeld.held = true;
    std::unique_lock<std::mutex> gc(c.m, std::try_to_lock);
    if(!gc.owns_lock()){
        ctxHeld.held = false;
        a->ctxMutex.unlock();
        if(dev.empty() && host.empty() && !ending) return false;
        gc.lock();
        keepLater(c, dev, host);
        if(!ending) return false;
        if(setAsideIn(c) || c.cannotTell.load() || c.inFlight.load()-c.waiting.load() > self){ ending->out(c); return false; }
        moveAll(c.laterDev, dev);
        moveAll(c.laterHost, host);
        dropLarge(c, dev);
        const bool all = freeAll(a, c, dev, goes);
        for(const uint64_t h : host) a->cuMemFreeHost(reinterpret_cast<void*>((uintptr_t)h));
        host.clear();
        ending->out(c);
        return all;
    }
    // (freesNow's test, with the deciding call counted as it is: see self)
    if(setAsideIn(c) || c.cannotTell.load() || c.inFlight.load()-c.waiting.load() > self){
        keepLater(c, dev, host);
        if(ending) ending->out(c);
        return false;
    }
    moveAll(c.laterDev, dev);
    moveAll(c.laterHost, host);
    if(more) more(arg, host);
    if(ending) dropLarge(c, dev);
    if(idle && !c.stale){
        for(auto &s : c.slots) if(!s->busy && !s->lost && !s->dead) dropDevice(*s, dev);
        for(auto &s : c.writeSlots) if(!s->busy && !s->lost && !s->dead) dropDevice(*s, dev);
    }
    ctxHeld.held = false;
    a->ctxMutex.unlock();
    const bool all = freeAll(a, c, dev, goes);
    for(const uint64_t h : host) a->cuMemFreeHost(reinterpret_cast<void*>((uintptr_t)h));
    host.clear();
    // (counted out once the frees are done, c's lock still held: a call that waits for its turn for want of GPU memory
    // (RoomTurn), which goes by the calls counted, has it only once this memory is back)
    if(ending) ending->out(c);
    return all;
}

// ---------------------------------------------------------------- nvCOMP's start in a context (see Ctx's nvDec)
enum : int { NvNotUsed = 0, NvStarted = 1, NvCannotStart = 2 };
// Ctx's startMod: not tried; loaded, the kernels' memory enlarged; it cannot be loaded here; loaded, with no enlargement seen
enum : int { StartModNotYet = 0, StartModLoaded = 1, StartModNone = 2, StartModNoGrowth = 3 };

// What a context's first use of nvCOMP must find free on the device beyond the call's buffers: 16 MiB (a first use takes
// 2; with up to 5.9 MiB counted free one failed), and when zstd's decompressor is among the first uses 0.5 MiB for each
// multiprocessor more (it takes 0.445 to 0.459: 56 MiB on a TITAN V's 80, 70 on an A100's 108, 90 on a B200's 148). Device memory outside every
// cache: nvCOMP's start is the driver's allocation, which memory lent from PyTorch's or CuPy's allocator cannot serve.
// The multiprocessors' share is no longer asked for once the library's module took it (growForStart, StartModLoaded).
// Where the driver loads modules eagerly (Ctx's eager), any codec's first use loads all of nvCOMP's kernels (58 MiB on a
// TITAN V with nvCOMP 6.1, 20 of them after the module): the share for every codec, and 24 MiB more.
static inline uint64_t nvStartNeed(const Ctx &c, const bool zstdDecompressor){
    const uint64_t base = uint64_t(c.eager ? 40 : 16) << 20, perSm = uint64_t(512) << 10;
    return base+((zstdDecompressor || c.eager) && c.startMod.load() != StartModLoaded ? perSm*(uint64_t)std::max(c.sms, 1) : 0);
}
// The reserve of a part in c: dec[k], whether it decompresses with codec k (nullptr: none); comp, the codec it compresses
// with (-1: none). nvStartNeed once for the part when any of those has not started in c, with the multiprocessors'
// share when zstd's decompressor is among them; 0 once they have (the warm path: relaxed loads, nothing else)
static inline uint64_t nvStartExtra(const Ctx &c, const bool* dec, const int comp){
    bool any = comp >= 0 && c.nvComp[comp].load(std::memory_order_relaxed) == NvNotUsed, zstd = false;
    for(int k = 0; dec && k < NCodecs; k++){
        if(!dec[k] || c.nvDec[k].load(std::memory_order_relaxed) != NvNotUsed) continue;
        any = true;
        zstd = zstd || k == Zstd;
    }
    return any ? nvStartNeed(c, zstd) : 0;
}
// Why a context's first use of nvCOMP does not happen in a call (for "nvCOMP is not available (...)"), after the call
// made room: freeB bytes free on the device, start of them needed for nvCOMP's start and need in all with the call's
// buffers (need == start: the start alone was weighed). Less than start: the start alone has no room; else the call's
// buffers and the start together have none. (The sibling library cpp-tiff's words.)
static inline std::string nvStartShortWhy(const uint64_t need, const uint64_t start, const uint64_t freeB){
    const auto mib = [](const uint64_t b){ return std::to_string((b+(1 << 20)-1) >> 20); };
    if(freeB < start || need <= start)
        return "GPU memory is too short for nvCOMP's start on this GPU ("+std::to_string(freeB >> 20)+" MiB free of the "+mib(start)+
               " MiB its first use there needs once, which nvCOMP takes from the GPU itself, not from memory that PyTorch or CuPy caches); "
               "it is tried again once that much is free";
    return "GPU memory is too short for nvCOMP's start on this GPU beside this call's buffers ("+std::to_string(freeB >> 20)+" MiB free of "
           "the "+mib(need)+" MiB they need together, "+mib(start)+" MiB of it for nvCOMP's first use there, which nvCOMP takes from the GPU "
           "itself, not from memory that PyTorch or CuPy caches); it is tried again once that much is free";
}
// Why a part of nvCOMP (what: "zstd decompressor", "lz4 compressor", ...) is not available in a context whose start of
// it failed (cpp-tiff's words); and the error of the call that met the failure (freeB: the device's free memory then)
static inline std::string nvCannotStartWhy(const char* what){
    return std::string("its ")+what+" could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and "
           "nvCOMP does not let it start there again in this process";
}
// (no free figure: asked after the failed start, it counts the kernel memory the driver dropped then, 338 MiB on an A100)
static inline std::string nvStartFailedText(const char* what){
    return std::string("nvCOMP's ")+what+" could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), "
           "and nvCOMP does not let it start there again in this process: GPU reads and writes on this GPU do its work on the CPU from "
           "now on (with CPPZARR_GPU_STRICT=1 they fail), and a process started with GPU memory free uses nvCOMP again";
}
// After a call of nvCOMP's decompressor or compressor that can be a context's first use of it (state: its Ctx's nvDec[k]
// or nvComp[k]) returned status. 0: the state becomes NvStarted (from NvNotUsed), false. nvCOMP's CUDA error (1000)
// before the state is NvStarted, or right after a start failed in the process (Api's nvStale, in any state, then
// taken): true the first time (again false), for the caller to make the call once more (a first use that failed
// queued nothing), as nvCOMP also reports an earlier call's error, another codec's and another context's, at its next
// call. The second time (again true), before the state is NvStarted, it becomes NvCannotStart (and so does partner's,
// lz4's other direction: its decompressor and compressor were measured to fail together), nvStale is set and
// NvStartFailed(nvStartFailedText) is thrown. Anything else is the caller's: false.
static inline bool nvStartRetry(const Api* a, std::atomic<int> &state, const int status, const bool again, const char* what,
                                std::atomic<int>* partner = nullptr){
    if(!status){
        if(state.load(std::memory_order_relaxed) == NvNotUsed){
            int was = NvNotUsed;
            state.compare_exchange_strong(was, NvStarted);
        }
        return false;
    }
    if(status != 1000 /* nvcompErrorCudaError */) return false;
    const bool starting = state.load() != NvStarted;
    if(!again){
        if(starting) return true;
        return a->nvStale.exchange(false);
    }
    if(!starting) return false;
    int was = NvNotUsed;
    state.compare_exchange_strong(was, NvCannotStart);
    if(partner){
        was = NvNotUsed;
        partner->compare_exchange_strong(was, NvCannotStart);
    }
    a->nvStale.store(true);
    throw NvStartFailed(gpuText(nvStartFailedText(what)));
}
// The name of a part of nvCOMP in errors: "zstd decompressor", "lz4 compressor", ... (codec k, its decompressor or its
// compressor)
static inline const char* nvPartName(const int k, const bool decompressor){
    static const char* const dec[NCodecs] = {"zstd decompressor", "lz4 decompressor", "deflate decompressor", "gzip decompressor",
                                             "snappy decompressor"};
    static const char* const comp[NCodecs] = {"zstd compressor", "lz4 compressor", "deflate compressor", "gzip compressor",
                                              "snappy compressor"};
    return k < 0 || k >= NCodecs ? "" : decompressor ? dec[k] : comp[k];
}
// The other direction of codec k's nvCOMP use that fails together with it (lz4's decompressor and compressor), or null
static inline std::atomic<int>* nvPartner(Ctx &c, const int k, const bool decompressor){
    if(k != LZ4) return nullptr;
    return decompressor ? &c.nvComp[k] : &c.nvDec[k];
}
// For nvCOMP calls that are no start (a decompressor's temporary size, lz4's compressor's): status 1000 right after a
// start failed in the process (Api's nvStale, then taken) may be the error nvCOMP hands on from that start: true, for
// the caller to make the call once more. (Not observed for these calls: measured only for decompressions; cheap)
static inline bool nvStaleRetry(const Api* a, const int status){
    return status == 1000 /* nvcompErrorCudaError */ && a->nvStale.exchange(false);
}
// The first of the parts of nvCOMP a call needs in c (dec[k], comp as for nvStartExtra) that cannot start there, or -1
// (as the call may have waited at the growth lock for another call's start that failed); *isComp: whether it is the compressor
static inline int nvCannotNow(const Ctx &c, const bool* dec, const int comp, bool* isComp = nullptr){
    for(int k = 0; dec && k < NCodecs; k++){
        if(dec[k] && c.nvDec[k].load() == NvCannotStart){ if(isComp) *isComp = false; return k; }
    }
    if(comp >= 0 && c.nvComp[comp].load() == NvCannotStart){ if(isComp) *isComp = true; return comp; }
    return -1;
}
// Whether calls in c do not ask again now whether nvCOMP's start has room (1 s after one found it short), and that mark
static inline int64_t nvClockNow(){
    return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline bool nvShortNow(const Ctx &c){
    const int64_t until = c.nvShortUntil.load(std::memory_order_relaxed);
    return until && nvClockNow() < until;
}
static inline void nvShortFor(Ctx &c, const double seconds){ c.nvShortUntil.store(nvClockNow()+(int64_t)(seconds*1e9)); }
// For a part whose buffers need no reservation (lent memory, or its slot's buffers hold it), and again where its
// nvCOMP work is queued: NoGpuMemory(extra, free, ..., extra) when the device has less than extra free. Returns what is
// free beyond it (0: nothing asked, or the driver does not say)
static inline uint64_t nvStartRoom(const Api* a, const uint64_t extra){
    if(!extra) return 0;
    const uint64_t freeB = freeGpuMemory(a);
    if(freeB && freeB < extra) throw NoGpuMemory(extra, freeB, false, false, extra);
    return freeB ? freeB-extra : 0;
}
// ---------------------------------------------------------------- growing: one call at a time in a context
namespace {
// The seconds one call has waited so far: for its turn (RoomTurn), and for the lock of its context's growth (lock)
struct CallWaits {
    double turn = 0, lock = 0;
};
// The time limit of a call's wait at its context's entry gate (roomGate) and for its growth lock (NvStartGuard): the call's
// own (CPPZARR_GPU_TIMEOUT, else dflt), and dflt when that is "no limit" (0): neither wait is ever without one, as neither
// fails a call, and the call that holds the gate up may wait without a limit itself (its own RoomTurn wait under
// CPPZARR_GPU_TIMEOUT=0)
static inline double gateSeconds(const double own, const double dflt){
    return own > 0 ? own : dflt;
}
// One call at a time that makes a part's GPU buffers in a context (Ctx's growM), so that what a call finds free is still
// there for it: held from a look at the kernels' memory (kernelArea) and at the free memory through the call's allocations, and
// through the nvCOMP call that starts the last codec of a part whose decompressor or compressor has not started there
// (its state then set by nvStartRetry). Never taken by a warm call (both questions are answered by sizes and relaxed
// loads), and never held across a wait for other calls or for GPU work (RoomTurn, roomGate, waitFor, waitForStreams), nor
// while the contexts' lock or the context's (ctxMutex, Ctx::m: freeOrKeep takes both) is taken: its holder waits only
// inside the driver or nvCOMP, never for a lock of the library, so that no cycle of waits is possible. One exception: a
// read with GPUDirect Storage whose buffer of stored bytes must grow for its tables copies those bytes over on the GPU
// under it and waits for that copy (growComp's keep, in reservePart: the start that the lock is held for needs them in
// place). A read that starts zstd's decompressor also follows frames under it (gpuReadZarrCall), on the pool's threads: they take
// no lock but the pool's own, which nobody holds while waiting for this one. Calls that need the lock meanwhile wait up to their
// limit, then go on without it (StartBusy for a start).
// Not under it: a call's setup (streams, events), the stored bytes' buffer that a GPUDirect Storage read makes before it
// reads (readGds), or grows in a call given a scratch, and the buffer a write's stage B makes where one laid out in lent
// memory is too small. Nor does it cover the caller's allocations or those of PyTorch or CuPy. (In an unnamed namespace, as
// RoomTurn is.)
struct NvStartGuard {
    std::unique_lock<std::mutex> held;
    // True once the lock is held (at once when it is already); false when the call's waits (w, this one among them) came to
    // own seconds first (0, no limit: when its waits for this lock came to dflt). It looks first and gives up after, as
    // RoomTurn's wait. (Polled, 1 ms apart: std::timed_mutex would need a newer glibc than the wheels promise.)
    bool take(Ctx &c, CallWaits &w, const double own, const double dflt){
        if(held.owns_lock()) return true;
        held = std::unique_lock<std::mutex>(c.growM, std::try_to_lock);
        if(held.owns_lock()) return true;
        const auto t0 = std::chrono::steady_clock::now();
        const double limit = gateSeconds(own, dflt), before = w.lock+(own > 0 ? w.turn : 0);
        double took = 0;
        while(!held.owns_lock() && before+took <= limit){
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            took = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            if(held.try_lock()) break;
        }
        w.lock += took;
        return held.owns_lock();
    }
    // (nothing where the lock is not held here, as after a take that ran out of time)
    void release(){ if(held.owns_lock()) held.unlock(); }
    bool holds() const { return held.owns_lock(); }
};
// What a call's part needs to grow its buffers or start nvCOMP: the parts of nvCOMP it uses (dec, comp: as for
// nvStartExtra), its stream, its time limit (own) and the default one (dflt), its waits so far, and its guard. (The
// start's reserve is asked anew under the lock, not handed down: another call may have started the codec meanwhile.)
struct GrowPlan {
    const bool* dec;
    int comp;
    CUstream s;
    double own, dflt;
    CallWaits &w;
    NvStartGuard &g;
    CUevent after;      // (a read's: when its caller's work before it is done, from when on its time limit counts; null: at once)
    double* spent;      // (a read's: how much of that limit the check of a spare block took, see roomTaken; null where not given)
};
// Thrown where a part needs nvCOMP's start and the growth lock was not had in time (seconds: how long the call waited for
// it): nothing of the part is queued. Not NoGpuMemory: the memory may well be there, and the call's ladder would wait anew
struct StartBusy : std::runtime_error {
    explicit StartBusy(const double seconds) : std::runtime_error(why(seconds)) {}
    static std::string why(const double seconds){
        char t[32];
        std::snprintf(t, sizeof t, "%.3g", seconds);
        return std::string("another GPU call's first use of nvCOMP on this GPU was still under way after ")+t+" s (it waits for the GPU "
               "work under way there)";
    }
};
}  // namespace
// The driver keeps the memory its kernels run in (one block a context; measured: 3.13 MiB a multiprocessor, 250 MiB on a
// TITAN V, 338 on an A100) until an enlargement of it fails for want of memory (nvCOMP's start, a module's load): it then
// drops the whole block, and every kernel's launch in the context answers "out of memory" until one finds that much free.
// kernelArea launches a kernel that does nothing on stream s, which takes the block back where it was lost (0.03 ms with it
// there): whether it is there now; other errors are thrown. Such a launch queues nothing when it fails, and harms nothing
// queued before it.
static inline bool kernelArea(const Api* a, const Ctx &c, CUstream s){
    uint64_t z = 0;
    void* args[13];
    for(void* &p : args) p = &z;
    const CUresult r = a->cuLaunchKernel(c.resolve, 1, 1, 1, 256, 1, 1, 0, s, args, nullptr);
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) return false;
    ck(a, r, "cuLaunchKernel (a kernel with nothing to do)");
    return true;
}
// About what that block takes in c, for an error's text and the call's ladder: 3.25 MiB a multiprocessor, and 0.5 more once
// zstd's decompressor has started there or the module before it is loaded
static inline uint64_t kernelAreaNeed(const Ctx &c){
    const int mod = c.startMod.load();
    const bool more = c.nvDec[Zstd].load() == NvStarted || mod == StartModLoaded || mod == StartModNoGrowth;
    return (uint64_t)std::max(c.sms, 1)*((uint64_t(3328) << 10)+(more ? uint64_t(512) << 10 : 0));
}
static inline NoGpuMemory noKernelArea(const Api* a, const Ctx &c){
    return NoGpuMemory(kernelAreaNeed(c), freeGpuMemory(a), false, false, 0, true);
}
// What runs a kernel in the context, once more where it finds no memory: it has lost the kernels' block then (kernelArea). The
// same call again under the growth lock, when the call that lost the block is through (without the lock when that is not had
// in time), and then the call is short of GPU memory like one whose buffers have no room (NoGpuMemory's area), so that it
// keeps none of its own. The work queued before it on the stream is untouched, and it takes its place in the stream's order.
template <class Queue>
static inline void queueKernel(const Api* a, Ctx &c, const GrowPlan &g, const Queue &queue, const char* what){
    CUresult r = queue();
    if(!r) return;
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */){
        const bool held = g.g.holds();
        if(!held) g.g.take(c, g.w, g.own, g.dflt);
        r = queue();
        if(!held) g.g.release();
        if(r == 2) throw noKernelArea(a, c);
    }
    ck(a, r, what);
}
// Every kernel of the library is launched here (grid blocks of 256 threads on g's stream; what: for the error)
static inline void launchKernel(const Api* a, Ctx &c, const GrowPlan &g, CUfunction f, const unsigned grid, void** args, const char* what){
    queueKernel(a, c, g, [&](){ return a->cuLaunchKernel(f, grid, 1, 1, 256, 1, 1, 0, g.s, args, nullptr); }, what);
}
// Every fill of GPU memory is queued here (n bytes at p, on g's stream): the driver may do it with a kernel of its own
static inline void fillMemory(const Api* a, Ctx &c, const GrowPlan &g, const CUdeviceptr p, const unsigned char value, const size_t n){
    queueKernel(a, c, g, [&](){ return a->cuMemsetD8Async(p, value, n, g.s); }, "cuMemsetD8Async");
}
// Whether a call of nvCOMP that returned status is to be made once more: nvStartRetry's answer for a first use; and where the
// codec has started, for a CUDA error (1000), which nvCOMP also gives when the kernels' block is lost: yes once the block
// is back (kernelArea, under the growth lock), else NoGpuMemory (area). At most one call more either way
static inline bool nvCallAgain(const Api* a, Ctx &c, const GrowPlan &g, std::atomic<int> &state, const int status, const char* what){
    const bool started = state.load() == NvStarted;
    const bool again = nvStartRetry(a, state, status, false, what);
    if(status != 1000 /* nvcompErrorCudaError */ || !started) return again;
    const bool held = g.g.holds();
    // (the lock not had in time: meant to go on without it, as launchKernel does; release then lets go of nothing)
    if(!held) g.g.take(c, g.w, g.own, g.dflt);
    const bool there = kernelArea(a, c, g.s);
    if(!held) g.g.release();
    if(!there) throw noKernelArea(a, c);
    return true;
}
// Before a call grows a buffer in c or starts a part of nvCOMP there: the growth lock taken and the kernels' memory looked at
// (kernelArea; gone and no room for it: NoGpuMemory, area). Returns the start's reserve, asked under the lock. The lock not
// had in time: StartBusy when a start is needed; else the call goes on without it, as any other allocation may meet it.
// The guard stays held: the caller lets it go once its buffers are made, or the last start is.
static inline uint64_t growBegin(const Api* a, Ctx &c, const GrowPlan &g){
    const double before = g.w.lock;
    if(!g.g.take(c, g.w, g.own, g.dflt)){
        if(nvStartExtra(c, g.dec, g.comp)) throw StartBusy(g.w.lock-before);
        return 0;
    }
    if(!kernelArea(a, c, g.s)) throw noKernelArea(a, c);
    return nvStartExtra(c, g.dec, g.comp);
}
// Between the check of the free memory (extra, the start's reserve, among it) and the allocations it was made for (need
// bytes at the least): the library's module loaded (growForStart), where a start is to come that it serves and it was not
// tried here yet. Refused for want of memory: NoGpuMemory(need+extra, free, ..., extra). spare: what that check found free
// beyond both. With startSlack of it nothing is loaded, and startMod stays StartModNotYet (the reserve stays whole, and a
// later start asks anew): the load waits for the GPU work under way in the context, as each of nvCOMP's own does. The start
// is then as in 1.9.0, and fails for the process's life if other code takes all of that while nvCOMP waits.
static const uint64_t startSlack = uint64_t(1) << 30;
static inline void growModule(const Api* a, Ctx &c, const GrowPlan &g, const uint64_t need, const uint64_t extra, const uint64_t spare){
    if(!extra || spare >= startSlack || c.startMod.load() != StartModNotYet) return;
    if((c.eager || (g.dec && g.dec[Zstd] && c.nvDec[Zstd].load() == NvNotUsed)) && !growForStart(a, c, g.s))
        throw NoGpuMemory(need+extra, freeGpuMemory(a), false, false, extra);
}
// For a part whose buffers need no reservation (lent memory, or its slot's buffers hold it): nothing once its parts of
// nvCOMP have started in c (relaxed loads); else growBegin, NoGpuMemory(extra, free, ..., extra) when the device has
// less than the start's reserve free, and growModule
static inline void startReady(const Api* a, Ctx &c, const GrowPlan &g){
    if(!nvStartExtra(c, g.dec, g.comp)) return;
    const uint64_t extra = growBegin(a, c, g);
    const uint64_t spare = nvStartRoom(a, extra);
    growModule(a, c, g, 0, extra, spare);
}
// After a start that failed for good (NvStartFailed): the kernels' memory, which the driver dropped for it, taken back at once
// under the lock, before other code takes that room (without room for it, each later launch asks again), and the lock let go
static inline void startGone(const Api* a, Ctx &c, const GrowPlan &g){
    // (the lock not had in time: meant to go on without it, as launchKernel does; release then lets go of nothing)
    g.g.take(c, g.w, g.own, g.dflt);
    kernelArea(a, c, g.s);
    g.g.release();
}
// The guard let go once nothing of the plan is left to start (its buffers made)
static inline void growEnd(const Ctx &c, const GrowPlan &g){
    if(g.g.holds() && !nvStartExtra(c, g.dec, g.comp)) g.g.release();
}
// GPU buffers of a call's slot made together, before any of the GPU work that uses them is queued: n buffers p[i] of
// *have[i] bytes that need[i] are asked of (0: not needed). Throws NoGpuMemory when the GPU lacks the memory, before
// it makes any when the driver's count of free memory says so. tight (a call short of GPU memory, with none of its
// GPU work queued): the buffers that are too small are let go first and freed, with the
// buffers of the context's idle slots, when no other call is under way (freeOrKeep; freed: whether they were); not in
// a context marked "cannot tell" (keepsBuffers: they stay, and grow as growDeviceLater says).
// Nothing is asked of the driver, and no lock taken, when every buffer is big enough, as in every call after the first of
// its size, and nothing of nvCOMP is left to start. g: the part's plan: its start's reserve (nvStartExtra) is counted with
// the buffers (as checkGpuMemory's extra; the tight frees only when a buffer must grow: the reserve alone is made room for
// by the call's ladder), and its guard is taken after those frees and left held (growBegin, growEnd). In between, a
// first start's module (growModule), so that what it takes is taken before the buffers.
static inline void reserveDevice(const Api* a, Ctx &c, CUdeviceptr* const* p, size_t* const* have, const size_t* need, const size_t n,
                                 const bool tight, std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool &freed,
                                 const GrowPlan &g){
    bool grows = false;
    for(size_t i = 0; i < n; i++) grows = grows || need[i] > *have[i];
    if(!grows){
        startReady(a, c, g);
        return;
    }
    if(tight){
        for(size_t i = 0; i < n && !keepsBuffers(c); i++){
            if(need[i] <= *have[i] || !*p[i]) continue;
            dev.push_back((uint64_t)*p[i]);
            *p[i] = 0;
            *have[i] = 0;
        }
        freed = freeOrKeep(a, c, dev, host, nullptr, nullptr, true);
    }
    const uint64_t extra = growBegin(a, c, g);
    size_t has[16] = {};
    for(size_t i = 0; i < n && i < 16; i++) has[i] = *have[i];
    uint64_t spare = 0;
    const uint64_t least = checkGpuMemory(a, need, has, std::min<size_t>(n, 16), tight, extra, &c, &spare);
    growModule(a, c, g, least, extra, spare);
    for(size_t i = 0; i < n; i++) if(need[i]) growDeviceLater(a, *p[i], *have[i], need[i], dev, tight, &c);
}

// ---------------------------------------------------------------- GPU memory lent to a call (GpuZarrScratch)
// 4 KiB aligned (the buffers laid out in lent memory)
static inline uint64_t al4k(uint64_t n){ return (n+4095) & ~uint64_t(4095); }

// A part's GPU buffers as the call uses them: n pointers and their bytes, which point into the call's lent memory,
// at the slot's own buffers, or at buffers made for the call alone (freed at its end). The call's own: never put in
// a slot's fields, which the library's own frees and lists reach (growDeviceLater, the later lists, dropDevice).
struct PartBufs {
    CUdeviceptr p[7] = {0, 0, 0, 0, 0, 0, 0};
    size_t b[7] = {0, 0, 0, 0, 0, 0, 0};
    // (where they are: 0 the slot's own, 1 the lent memory, 2 the call's own)
    int from = 0;
};

// The bytes a part's buffers of n sizes take laid out in lent memory, each 4 KiB aligned (0: a buffer not needed)
static inline uint64_t lentBytes(const size_t* need, const size_t n){
    uint64_t t = 0;
    for(size_t i = 0; i < n; i++) if(need[i]) t += al4k(need[i]);
    return t;
}
// The buffers of n sizes laid out from at (each 4 KiB aligned; 0: a buffer not needed, left 0), one after another as they are
// numbered, or in the given order
static inline void layOut(PartBufs &v, const CUdeviceptr at, const size_t* need, const size_t n, const int* order = nullptr){
    CUdeviceptr q = at;
    for(size_t k = 0; k < n; k++){
        const size_t i = order ? (size_t)order[k] : k;
        v.p[i] = need[i] ? q : 0;
        v.b[i] = need[i];
        q += need[i] ? al4k(need[i]) : 0;
    }
    v.from = 1;
}

// The GPU memory lent to one call (GpuZarrScratch), and what the call needed: the parts in flight (up to two; an
// owner each, a part's number or a write's slot) laid out in it, the first from its start and the second from its
// end, so that the two fit whenever their bytes do together, whichever ends first. (In an unnamed namespace, as
// RoomTurn is: no name of it among the library's exports.)
namespace {
struct Lent {
    CUdeviceptr lo = 0, hi = 0;      // (the block's room, 4 KiB aligned inside it: none when lo == hi)
    CUdeviceptr endLo = 0, startHi = 0;
    uint64_t ownerLo = 0, ownerHi = 0;
    uint64_t used = 0, needed = 0;
    // (part: the most one part needed at its planned size, laid out, with the alignment's room: a block of that size runs
    // the call one part at a time as planned; a smaller one holds no part until the call cuts its parts below what it
    // makes with no block. GpuZarrScratch's least)
    uint64_t part = 0;
    // (what each part in flight needs, laid out: the most of their sum is needed)
    uint64_t wantOwner[2] = {0, 0}, wantBytes[2] = {0, 0};
    void set(const void* base, const uint64_t bytes){
        if(!base || !bytes) return;
        const CUdeviceptr b = (CUdeviceptr)(uintptr_t)base, e = (b+bytes) & ~CUdeviceptr(4095);
        lo = al4k(b);
        hi = e > lo ? e : lo;
    }
    bool has() const { return hi > lo; }
    uint64_t room() const { return hi-lo; }
    // A part of owner needs n bytes (laid out): counted, beside the other part in flight, in needed; planned: the part
    // is of its planned size (not cut for want of GPU memory): counted in part
    void want(const uint64_t owner, const uint64_t n, const bool planned = true){
        int k = wantOwner[0] == owner ? 0 : wantOwner[1] == owner ? 1 : wantOwner[0] == 0 ? 0 : 1;
        wantOwner[k] = owner;
        wantBytes[k] = n;
        // (with the alignment inside a block of any alignment: up to 4 KiB at each end)
        needed = std::max<uint64_t>(needed, wantBytes[0]+wantBytes[1]+8192);
        if(planned && n) part = std::max<uint64_t>(part, n+8192);
    }
    // Where n bytes for owner go in the block, or 0 when they do not fit beside the other part in it (a place owner
    // held before is let go first: its part has ended; what owner wants stays counted)
    CUdeviceptr take(const uint64_t owner, const uint64_t n){
        leave(owner);
        if(!has() || !n) return 0;
        const CUdeviceptr top = ownerHi ? startHi : hi, bottom = ownerLo ? endLo : lo;
        if(!ownerLo && n <= top-lo){
            ownerLo = owner;
            endLo = lo+n;
            note();
            return lo;
        }
        if(!ownerHi && hi >= bottom+n){
            ownerHi = owner;
            startHi = hi-n;
            note();
            return startHi;
        }
        return 0;
    }
    // owner's place in the block let go
    void leave(const uint64_t owner){
        if(!owner) return;
        if(ownerLo == owner){ ownerLo = 0; endLo = lo; }
        if(ownerHi == owner){ ownerHi = 0; startHi = hi; }
    }
    // owner's part has ended: its place, and its count in needed, given back
    void give(const uint64_t owner){
        if(!owner) return;
        leave(owner);
        for(int k = 0; k < 2; k++) if(wantOwner[k] == owner){ wantOwner[k] = 0; wantBytes[k] = 0; }
    }
    // The call turned to another route (to the CPU for want of nvCOMP's start): needed and part count from the parts in
    // flight now on (none, where the call turns), no longer what the parts of the route it left wanted (the sibling
    // library cpp-tiff's Lent::restart)
    void restart(){
        needed = wantBytes[0]+wantBytes[1] ? wantBytes[0]+wantBytes[1]+8192 : 0;
        part = 0;
    }
    void note(){ used = std::max<uint64_t>(used, (ownerLo ? endLo-lo : 0)+(ownerHi ? hi-startHi : 0)); }
};
}  // namespace

// Whether lent memory (base, bytes) is GPU memory of context ctx (made current), at its first and its last byte; if
// not, why (said before anything of the call is queued)
static inline bool lentMemoryOk(const Api* a, const void* base, const uint64_t bytes, CUcontext ctx, std::string &why){
    for(const uint64_t off : {uint64_t(0), bytes-1}){
        const void* p = static_cast<const char*>(base)+off;
        unsigned int mt = 0;
        if(a->cuPointerGetAttribute(&mt, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (CUdeviceptr)(uintptr_t)p) || mt != 2 /* DEVICE */){
            why = "is not GPU device memory";
            return false;
        }
        CUcontext c = nullptr;
        try{ c = memoryContext(a, p); }
        catch(const std::exception &e){ why = std::string("is not GPU memory of a CUDA context (")+e.what()+")"; return false; }
        if(c != ctx){
            why = "is not on the GPU of the call's memory (another CUDA context)";
            return false;
        }
    }
    return true;
}

// The turn of a call that found too little GPU memory even for its smallest part while other calls were under way in
// its context: it waits, with none of its GPU work queued and its slots' GPU buffers let go (dropDevice, then
// freeOrKeep, which puts them in the context's list while others are under way, so that whichever call next frees alone
// frees them), until every other call in its context has ended or waits too, and then goes on alone (freeOrKeep then
// frees the idle slots' buffers for it); the others that wait go on one by one as it ends, in no set order. A call that
// has its turn keeps it to its end. Calls that find the memory they need never come here. From the start of its wait
// until, after its turn, a part's GPU buffers have been made (lowerGate: after its frees, and after further cuts of the
// part when they were needed; or to its end, or to the end of a wait that ran out of time) it holds its context's entry
// gate up (Ctx's roomWanted): calls that start meanwhile in that context wait before they count as under way
// (roomGate), so that the calls under way end and it sees itself alone, which calls started back to back in other
// threads kept it from through 1.9.0, and so that they do not take the memory freed for it first. After its turn it
// plans its remaining parts at their planned size again (the parts cut down before the wait would keep it slow). Once
// it is alone by the count, the call takes its context's lock and lets it go before it goes on: a call that ends is
// counted out under that lock and lets it go only as it returns (freeOrKeep's ending), so that without it the waiter's
// freeOrKeep, which only tries the lock, could find it still held and keep instead of freeing (the sibling library
// cpp-tiff's rule too). The turn, the gate and freesNow are kept per context, together (a gate of one scope and a turn
// of another would let a waiter starve behind another context's calls): a free waits for the GPU work of its own
// context alone (see Ctx's inFlight), so calls in other contexts, on its GPU or others, go on.
// A call waits for the others at most once for each of its parts (mayWait): the first time wherever it falls short, and
// again, once it has its turn, at a later part (while it works on one part the gate is down: calls that started since
// can hold what its next, bigger part needs). All of a call's waits together share one time limit (CallWaits).
namespace {
struct RoomTurn {
    const Api* a;
    Ctx* c = nullptr;
    bool held = false, wanted = false;
    CallWaits waits;
    // (the first chunk of the part the call last waited at, -1: none; see mayWait)
    int64_t waitedAt = -1;
    explicit RoomTurn(const Api* api) : a(api) {}
    ~RoomTurn(){ end(); }
    // Its turn given on and the gate let down: the call ends, or needs the GPU no more
    void end(){
        if(held){ held = false; c->roomTurn.unlock(); }
        lowerGate();
    }
    // The gate let down: the call has made its frees and its part's buffers after its turn (or ends)
    void lowerGate(){
        if(wanted){ wanted = false; c->roomWanted--; }
    }
    // The call needs no more GPU memory: its turn (if it has it) and the gate let go
    void done(){
        if(held){ held = false; c->roomTurn.unlock(); }
        lowerGate();
    }
    RoomTurn(const RoomTurn&) = delete;
    RoomTurn& operator=(const RoomTurn&) = delete;
    // Whether the call may wait (again) at the part whose first chunk is first (waited: whether it waited before): the
    // first time, and with its turn at a part past the one it last waited at. First chunks only grow, part by part, and
    // the comparison is "past", not "another": a call can never go back and forth between two parts, waiting at each
    bool mayWait(const bool waited, const int64_t first) const {
        return !waited || (held && first > waitedAt);
    }
    // The call does a codec's work on the CPU from the part it is at on (nvCOMP's start had no room, or failed): that part
    // needs other buffers now, and the call may wait for them once more there. Its wait there was for the buffers it had on
    // the GPU's route; once they were made the gate went down, and calls that began then may hold what it needs now. A codec
    // goes to the CPU once a call (changed: one did now), so that the ladders still end
    void onCpuNow(const bool changed){
        if(changed) waitedAt = -1;
    }
    // Waits for the other calls in context cx, until all of the call's waits (waits, this one among them) come to seconds
    // (0: no limit); false when the others were still under way then. It looks first and gives up after: with nothing
    // to wait for it succeeds also when no time is left. (Polled, 1 ms apart.)
    // Inside another read's question (insideQuestion) false at once, nothing counted and the gate left as it is: that read is
    // under way until this call returns
    bool wait(Ctx &cx, const double seconds){
        if(insideQuestion()) return false;
        const auto t0 = std::chrono::steady_clock::now();
        auto took = [&](){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
        const double before = waits.turn+waits.lock;
        auto late = [&](){ return seconds > 0 && before+took() > seconds; };
        // (counted on every way out)
        struct Count {
            double &sum;
            const std::chrono::steady_clock::time_point t0;
            ~Count(){ sum += std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); }
        } count{waits.turn, t0};
        cx.turnWaits++;
        c = &cx;
        if(!wanted){
            wanted = true;
            c->roomWanted++;
        }
        // (a wait that ran out of time lowers the gate: the call fails, or goes on without its turn)
        auto lower = [&](){
            lowerGate();
            return false;
        };
        if(!held){
            c->waiting++;
            for(;;){
                if(c->inFlight.load()-c->waiting.load() <= 0 && c->roomTurn.try_lock()){ held = true; break; }
                if(late()) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            c->waiting--;
            if(!held) return lower();
        }
        // (its turn: calls that began meanwhile end, or come to wait for this one)
        while(c->inFlight.load()-c->waiting.load() > 1){
            if(late()) return lower();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // (and c's lock taken and let go once: a call ending in c is counted out under that lock (freeOrKeep's ending)
        // and lets it go only as it returns, so that the count may say this call is alone while the lock is still held;
        // the freeOrKeep that follows, which only tries the lock, would then keep rather than free. No holder of c's
        // lock waits for the turn, and no caller of wait holds c's lock or the contexts' lock)
        { std::lock_guard<std::mutex> g(c->m); }
        return true;
    }
};

// The entry gate of context c: a GPU read or write that starts there while another call waits for its turn for want of
// GPU memory (RoomTurn) waits, before it counts as under way, until that call has made a part's buffers after its turn,
// or for seconds at most (gateSeconds: always a limit; then it goes on as it would have: the gate never fails a call). One
// atomic load when no call waits. Passed at once inside another read's question (insideQuestion), which the waiting call waits
// for. (Polled, 1 ms apart.)
static inline void roomGate(const Ctx &c, const double seconds){
    if(c.roomWanted.load() <= 0 || insideQuestion()) return;
    const auto t0 = std::chrono::steady_clock::now();
    while(c.roomWanted.load() > 0){
        if(seconds > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count() > seconds) return;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

// The lender a call was given: null without one, and for one that counts as none (GpuZarrScratch::Lender)
static inline GpuZarrScratch::Lender* lenderOf(const GpuZarrScratch* scratch){
    // (size first: a smaller one may not have the others)
    GpuZarrScratch::Lender* const l = scratch ? scratch->lender : nullptr;
    return l && l->size >= GpuZarrScratch::LenderLeast && l->lend && l->back && l->kind <= 3 ? l : nullptr;
}

// What a call given a lender notes of its caller's thread, before it makes a context of its own current and before it is handed to
// another thread (see ForkSafety); nothing, and no driver call, for the other calls. (a: as api gave it to this call, as each asking
// of that takes a system call)
static inline CallerFacts callerFacts(const Api* a, const GpuZarrScratch* scratch){
    if(!a || !lenderOf(scratch)) return CallerFacts();
    return CallerFacts::here([a](){
        CUcontext c = nullptr;
        a->cuCtxGetCurrent(&c);
        return (void*)c;
    });
}
}  // namespace

// Where the work of a slot set aside may still run, asked of each valid context with one as context() asks of its own
// (under the contexts' lock and that context's, with it current: not to be called with either held; contexts found reset
// or destroyed passed over): 2 in own (the call's context; null: none), else 1 in another context, else 0. For
// noMemoryText's advice only, on the out-of-memory error path: work set aside holds up its own context alone.
int setAsideWhere(const Api* a, const Ctx* own);

// ---------------------------------------------------------------- the give-back (a caller's allocator cache, case b)
// A call that passed lent memory (a GpuZarrScratch, keep or not: in Python a call that borrows, a small one kept on the
// library's buffers too) and whose nvCOMP start in its context finds too little GPU memory beside its buffers, while no
// context of the process has set-aside work that may still run, is asked once for each part of nvCOMP and context to
// have its allocator give what it caches back to the device and call once more: the call fails with the sized error and
// these words after it (the sibling library cpp-tiff's, byte for byte: both libraries' Python wrappers match them). A call
// made again does that work on the CPU as any other call, or starts nvCOMP where the memory came back. A call whose setup
// finds no GPU memory gets its own words (setupGiveBack), at most once a second for each context. Never asked while work
// set aside in any context may still run: an allocator's refusal waits for the GPU work of its own GPU.
// kinds: the parts' names (nvPartName), joined by " and "
static inline std::string giveBackWords(const std::string &kinds){
    return "; nvCOMP's "+kinds+" has not started on this GPU, and its start takes memory from the GPU itself: a caller whose "
           "allocator caches GPU memory gives that back to the device and calls once more (asked once for this GPU)";
}
// Whether a call that passed lent memory (scratched) may still be asked to give its allocator's cache back for a start in
// c: one of the parts of nvCOMP it needs (dec[k], comp as for nvStartExtra) has not started and was not asked for in c,
// and no context of the process has set-aside work that may still run (setAsideWhere: never with ctxMutex or a
// context's lock held), nor is c or any other context marked "cannot tell" (keepsBuffers, cannotTellCtxs: a refusal on
// any GPU could wait for that work; the count may briefly run above the marks, which only keeps this closed). Marks nothing
static inline bool giveBackOpen(const Api* a, const Ctx &c, const bool scratched, const bool* dec, const int comp){
    if(!scratched) return false;
    bool open = comp >= 0 && comp < NCodecs && c.nvComp[comp].load() == NvNotUsed && !c.nvGiveBackAsked[NCodecs+comp].load();
    for(int k = 0; dec && k < NCodecs && !open; k++)
        open = dec[k] && c.nvDec[k].load() == NvNotUsed && !c.nvGiveBackAsked[k].load();
    return open && !keepsBuffers(c) && a->cannotTellCtxs.load() <= 0 && setAsideWhere(a, nullptr) == 0;
}
// The same, asked now: the names of the parts of nvCOMP the call needs that have not started in c, joined by " and ", each
// marked as asked; "" when none of them is new (or not scratched, or set-aside work may still run somewhere, or c or
// another context is marked "cannot tell")
static inline std::string giveBackKinds(const Api* a, Ctx &c, const bool scratched, const bool* dec, const int comp){
    if(!scratched) return "";
    bool want[2*NCodecs] = {}, any = false;
    for(int k = 0; dec && k < NCodecs; k++) any |= want[k] = dec[k] && c.nvDec[k].load() == NvNotUsed;
    if(comp >= 0 && comp < NCodecs) any |= want[NCodecs+comp] = c.nvComp[comp].load() == NvNotUsed;
    if(!any || keepsBuffers(c) || a->cannotTellCtxs.load() > 0 || setAsideWhere(a, nullptr) != 0) return "";
    bool fresh = false;
    std::string kinds;
    for(int i = 0; i < 2*NCodecs; i++){
        if(!want[i]) continue;
        if(!c.nvGiveBackAsked[i].exchange(true)) fresh = true;
        kinds += std::string(kinds.empty() ? "" : " and ")+nvPartName(i < NCodecs ? i : i-NCodecs, i < NCodecs);
    }
    return fresh ? kinds : "";
}
// The setup's words for a call that passed lent memory (scratched) whose setup (its streams and events) found no GPU memory,
// at most once a second in c and while no context has set-aside work that may still run, no context (c or another)
// marked "cannot tell"; "" otherwise
static inline std::string setupGiveBack(const Api* a, const Ctx &c, const bool scratched){
    if(!scratched) return "";
    int64_t was = c.setupAskedAt.load();
    const int64_t now = nvClockNow();
    if(was && now-was < (int64_t)1000000000) return "";
    if(keepsBuffers(c) || a->cannotTellCtxs.load() > 0 || setAsideWhere(a, nullptr) != 0 ||
       !c.setupAskedAt.compare_exchange_strong(was, now)) return "";
    return "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the device "
           "and calls once more (asked at most once a second for this GPU)";
}

// The error of a read or write ("read", "write") that the GPU lacks the memory for, after the library freed its own
// idle buffers (freed) and tried parts down to its smallest (smallest; false: a part that cannot be made smaller, or
// memory for something other than a part): what the part needs more, what is free, and what gives memory back
// (torch.cuda.empty_cache() left out while work is set aside in any context of the process (setAsideWhere), or any other
// context is marked "cannot tell" (cannotTellCtxs): it gives back every GPU's cache, a stuck GPU's too, and so waits for
// that work, which may never end; the sibling library cpp-tiff measured it returning only when a kernel on the other GPU
// ended, 96 s later; and when that work is in c, the call's own context (null: not known yet), no free is advised: every
// free of that GPU's memory waits for it).
// several: a read of several regions. e.extra: the part of the need that is nvCOMP's start ("N MiB more needed (X MiB
// of it for nvCOMP's start on this GPU)"). lent: the call had a GpuZarrScratch with keep false (in Python with CPPZARR_GPU_LEND=1, a read into or a
// write from PyTorch or CuPy memory, which the wrapper may run once more with memory from that library's allocator), and
// lentBytes bytes lent (0: none). e.setup: the call's setup had no room (see setupWithRoom): "(M MiB of GPU memory free, for
// its setup)"; e.area, the kernels' memory (kernelArea): "(N MiB more needed, F MiB free, for the GPU kernels' own memory)"; e.host, its pinned host memory: "Not enough pinned host memory for this read (cuMemHostAlloc, for its setup)".
// scratched: the call passed lent memory (a GpuZarrScratch, keep or not): a setup's error then ends with setupGiveBack's
// words, at most once a second in c. In a context marked "cannot tell", which frees nothing whatever other calls do,
// keptWordsMarked in place of the words on other calls and gpu_release_buffers(), and no free advised (no
// torch.cuda.empty_cache(), free_all_blocks(), clearing gpuArrays, nor asking a lending allocator again: work the library
// cannot ask about may run there, which any free or refusal on that GPU could wait for) but the words for work set aside
// in the call's own context; nor the give-back's words (giveBackOpen, giveBackKinds, setupGiveBack).
// (noMemoryText's words for a context marked "cannot tell": its buffers kept, see keepsBuffers; agreed with the sibling
// library cpp-tiff, whose text says the same)
static inline const char* keptWordsMarked(){
    return "cpp-zarr keeps its own GPU buffers in this CUDA context, where work it cannot ask about may still run (a free there "
           "would wait for it), until the context is reset or destroyed";
}
static inline std::string noMemoryText(const Api* a, const Ctx* c, const char* what, const NoGpuMemory &e, const bool freed,
                                       const bool smallest, const bool several, const bool lent = false, const uint64_t lentBytes = 0,
                                       const bool scratched = false){
    const bool read = !std::strcmp(what, "read");
    const bool marked = c && keepsBuffers(*c);
    std::string t = std::string(CPPZARR_GPU_ERROR_PREFIX)+(e.host ? "Not enough pinned host memory for this " : "Not enough GPU memory for this ")+what+" ("+
                    (e.host ? std::string("cuMemHostAlloc, for its setup") : e.setup ? std::to_string(e.freeB >> 20)+" MiB of GPU memory free, for its setup"
                             : std::to_string((e.need+((1 << 20)-1)) >> 20)+" MiB more needed"+
                               (e.extra ? " ("+std::to_string((e.extra+((1 << 20)-1)) >> 20)+" MiB of it for nvCOMP's start on this GPU)"
                                        : std::string())+", "+std::to_string(e.freeB >> 20)+" MiB free"+
                               (e.area ? std::string(", for the GPU kernels' own memory") :
                                smallest ? std::string(", for its smallest part") : std::string()))+
                    (lent && lentBytes ? ", "+std::to_string(lentBytes >> 20)+" MiB lent to it" : std::string())+"): ";
    t += freed ? "cpp-zarr freed its own kept GPU buffers first"
               : marked ? keptWordsMarked()
               : e.area ? "this call's own GPU buffers are freed as it ends, or once the other GPU reads or writes under way do"
               : "cpp-zarr could not free its own kept GPU buffers while other GPU reads or writes were under way (gpu_release_buffers() "
                 "frees them between calls)";
    if(e.host) return t+"; free host memory that other code holds or pins (pinned memory is also limited by the system's limit on "
                        "locked memory)";
    if(marked) t += "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there "
                    "waits for it)";
    // (not where the kernels' own memory is short: memory lent to a call does not serve it, so that asking the allocator for
    // more does not help; what it caches given back does, as below)
    else if(lent && !e.area) t += "; free GPU memory that other code holds (a caller that lends GPU memory to its calls, as the Python wrapper does from "
                  "PyTorch's or CuPy's allocator, can ask that allocator again for what this call needed)";
    else{
        // (a mark is never c's here: any mark counted is another context's, whose work the library cannot ask about.
        // Its call gets the words for work set aside in another context, CuPy's free alone: PyTorch's empty_cache gives
        // back every GPU's cache, and so would wait for that work. The count may briefly run above the marks: then the
        // words are only more careful)
        int where = setAsideWhere(a, c);
        if(!where && a->cannotTellCtxs.load() > 0) where = 1;
        // (in the call's own context: every free of that GPU's memory waits for that work; in another: CuPy's free with
        // this GPU current does not, PyTorch's empty_cache, which gives back every GPU's cache, does)
        if(where == 2) t += "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there "
                            "waits for it)";
        else if(where) t += "; free GPU memory that other code holds: memory cached by CuPy counts as used until "
                  "cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back (PyTorch's cache cannot "
                  "be given back while another CUDA context's work is stuck: torch.cuda.empty_cache() would wait for it) (in MATLAB, "
                  "clear gpuArrays that are no longer needed)";
        else t += "; free GPU memory that other code holds: memory cached by PyTorch or CuPy counts as used until torch.cuda.empty_cache() or "
                  "cupy.get_default_memory_pool().free_all_blocks() gives it back (in MATLAB, clear gpuArrays that are no longer needed)";
    }
    if(read && several) t += ", or read fewer regions at a time";
    if(!read) t += ", or write on the CPU from a copy of the data in host memory";
    if(e.setup && c) t += setupGiveBack(a, *c, scratched);
    return t;
}

// A call's setup (setup: making its streams and events with ckSetup, nothing of its own GPU work queued), short of GPU
// memory as a part's buffers are, as the sibling library cpp-tiff's: when setup runs out of memory, what it made stays
// (slots keep their streams for later calls), and room is made as for a part: the buffers of the call's own slots
// (dropOwn) and the context's idle ones freed when no other call is under way there, else, once, a wait for the other
// calls (turn, up to timeout for all of the call's waits together) and then the frees; then setup runs once more, and if it still has no room the call fails
// (noMemory set: it keeps no GPU buffer) with noMemoryText's setup text. Other errors of setup are thrown as they are.
// what: "read" or "write"; several: a read of several regions; lent, lentBytes, scratched: as for noMemoryText (a call
// that passed lent memory gets the setup's give-back words, at most once a second for the context).
template <typename Setup, typename Drop>
static void setupWithRoom(const Api* a, Ctx &c, Setup setup, Drop dropOwn, RoomTurn &turn, const double timeout, const char* what,
                          const bool several, std::vector<uint64_t> &dev, std::vector<uint64_t> &host, bool &freedIdle, bool &noMemory,
                          const bool lent = false, const uint64_t lentBytes = 0, const bool scratched = false){
    try{ setup(); return; }
    catch(const NoGpuMemory &e){ if(!e.setup) throw; }
    if(freesNow(a, c)) dropOwn(dev);
    freedIdle = freeOrKeep(a, c, dev, host, nullptr, nullptr, true);
    if(!freedIdle && turn.wait(c, timeout)){
        if(!keepsBuffers(c)) dropOwn(dev);
        freedIdle = freeOrKeep(a, c, dev, host, nullptr, nullptr, true);
    }
    try{
        setup();
        turn.lowerGate();
        return;
    }
    catch(const NoGpuMemory &e){
        turn.lowerGate();
        if(!e.setup) throw;
    }
    noMemory = true;
    throw Fail(noMemoryText(a, &c, what, NoGpuMemory(0, freeGpuMemory(a), true), freedIdle, false, several, lent, lentBytes, scratched));
}

// The seconds a GPU read or write waits for its own GPU work before it fails: CPPZARR_GPU_TIMEOUT (0: no limit), or
// dflt when it is not set or not a number of 0 or more (said once in a process on stderr)
static inline double gpuTimeout(const Api* a, const double dflt){
    const char* e = std::getenv("CPPZARR_GPU_TIMEOUT");
    if(!e || !*e) return dflt;
    char* end = nullptr;
    const double v = std::strtod(e, &end);
    if(end == e || *end || !(v >= 0) || v > 1e9){
        if(!a->timeoutWarned.exchange(true)) std::fprintf(stderr, "cpp-zarr: CPPZARR_GPU_TIMEOUT=\"%s\" is not a number of seconds of 0 (no limit) or more: %.0f s is used\n", e, dflt);
        return dflt;
    }
    return v;
}

// Adds what b's frames hold to a (two of gpu/zstdwork.h's Work): what adding a's and b's frames to one of them gives
template<class Work> inline void addWork(Work &a, const Work &b){
    a.known = a.known && b.known;
    a.frames += b.frames; a.stored += b.stored; a.decoded += b.decoded;
    a.blocks += b.blocks; a.sequenceBlocks += b.sequenceBlocks; a.literalBlocks += b.literalBlocks;
    a.copied += b.copied; a.filled += b.filled; a.literals += b.literals; a.sequences += b.sequences;
    a.mostLiterals = a.mostLiterals > b.mostLiterals ? a.mostLiterals : b.mostLiterals;
    a.mostSequences = a.mostSequences > b.mostSequences ? a.mostSequences : b.mostSequences;
    a.mostCopied = a.mostCopied > b.mostCopied ? a.mostCopied : b.mostCopied;
    a.mostDecoded = a.mostDecoded > b.mostDecoded ? a.mostDecoded : b.mostDecoded;
    a.mostBlocks = a.mostBlocks > b.mostBlocks ? a.mostBlocks : b.mostBlocks;
}

// Whether an environment variable is set to a number other than 0 (CPPZARR_GPU_STRICT=1)
static inline bool envOn(const char* name){
    const char* e = std::getenv(name);
    return e && *e && std::atoi(e) != 0;
}

// Whether GPU reads and writes print their times (CPPZARR_GPU_PROFILE, read once): not where it is unset, empty or 0
static inline bool profileOn(){
    static const bool on = [](){
        const char* e = std::getenv("CPPZARR_GPU_PROFILE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    return on;
}

}  // namespace czcuda
#endif
