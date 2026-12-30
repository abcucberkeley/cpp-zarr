// Work set aside after a timeout, per CUDA context, against a stand-in driver table (no GPU; every system): the
// library's contexts' table is the process's, so this runs in a process of its own (gpuSlotTest). Contexts A and B
// (and C, first seen later) are handles the stand-in makes current; its allocations are numbered, its frees logged with
// the context current, and a stream in its "busy" set answers CUDA_ERROR_NOT_READY.
//   C1 a slot set aside in A (its stream busy): context(A) fails with the lost-work text; context(B) returns B's, and a
//      context first seen now (C) is set up
//   C2 freesNow(B) true, freesNow(A) false; setAsideIn likewise
//   C3 freeOrKeep of a call that ends alone in B frees its buffers now; in A it keeps them in A's list for later
//   C4 releaseGpuBuffers frees B's idle slots' buffers and its list, with B current, and nothing of A's
//   C5 A's stream idle: releaseGpuBuffers frees A's too, with A current; the slot is back in use; context(A) returns
//   C6 a context found reset (its sentinel's ID gone) with a slot set aside: marked stale, its slot dead and not
//      counted, and the handle set up anew
//   C7 setupWithRoom in B, alone, beside A's set-aside slot: room is made (B's buffers freed) and the setup is done
//   C8 the out-of-memory error advises torch.cuda.empty_cache() only while no context has set-aside work that may still run,
//      which it asks of each context, as context() asks of its own (it gives back
//      every GPU's cache and would wait for that work)
// And nvCOMP's start in a context (Ctx's nvDec and nvComp):
//   V1 checkGpuMemory and reserveDevice with extra: the driver is asked also when no buffer grows; with less free than
//      the buffers and extra: NoGpuMemory(their least + extra, free) with extra set, no buffer made; with enough: made
//   E1 a context marked "cannot tell" keeps its slots' buffers (reserveDevice, growDeviceLater): a buffer of 8 MiB grown
//      for 9 MiB is made of 16 and the old one let go after it; with the allocation refused, tight or not, the slot keeps
//      its 8 MiB buffer and nothing is let go; unmarked, as before: made of 9 MiB, and tight and refused the old one let go
//      first; and the out-of-memory error there says that the context keeps its buffers, not gpu_release_buffers()
//   V2 nvStartNeed: 16 MiB, and for zstd's decompressor 56 MiB on 80 multiprocessors, 70 on 108; nvStartExtra: one
//      reserve for a part whatever its codecs not started, 0 once they have; nvStartRoom
//   V3 nvStartRetry: another status is the caller's; 1000 at a first use: once more, then started; 1000 twice: cannot
//      start, and the error's text; once started a 1000 is the caller's, but once more right after another start failed
//      in the process (Api's nvStale, then taken)
//   V4 the texts hold the words callers and other tests match; noMemoryText names the start's share
//   V5 NvStartGuard, startReady: the lock held for a part not started (a second taker waits until it is let go), and none
//      taken, nor the driver called, once the part has started
//   V6 lz4's decompressor and compressor are kept as cannot start together
//   V7 a call that waited at the guard for a start that failed holds nothing and finds the codec cannot start
//   V8 nvStaleRetry: a 1000 right after a failed start is tried once more by calls that are no start
//   V9 a codec marked cannot-start after a call routed it to the GPU, before its part: it has no reserve (nvStartExtra 0),
//      and nvCannotNow, which the part asks whenever its codecs have not started, finds it with no guard taken; a guard
//      never taken can be released
// And the give-back (case b: a call that passed lent memory asked to have its caller's allocator give its cache back):
//   G1 giveBackWords is the shared literal; giveBackKinds: "" without a scratch; a part's name once, then ""; parts joined
//      by " and "; "" and nothing marked while a slot set aside in another context has a busy stream, the name once that
//      stream is idle
//   G2 setupGiveBack: "" without a scratch; the words once, "" within the second, the words again 1.1 s later; "" while
//      set-aside work may run
//   G3 setupWithRoom whose setup runs out of memory twice: with a scratch the error ends with the setup's words, without
//      none; a pinned host memory setup error has none
//   G4 giveBackOpen: false without a scratch, for a part that has started, for a part asked before, and while set-aside
//      work may run; true otherwise, marking nothing
// And a context marked "cannot tell" (its buffers kept, see E1), where a free on its GPU may wait for work no slot can be
// asked about:
//   E2 the out-of-memory error advises no free there, lent or not, read or write, setup or not: the words for work set
//      aside in the call's own context, and none of torch.cuda.empty_cache(), free_all_blocks(), clearing gpuArrays or
//      asking a lending allocator again (an unmarked context's error still has them); and no give-back: giveBackOpen
//      false, giveBackKinds "" marking nothing, setupGiveBack "" for a scratched call, and no give-back words in its error;
//      with another context marked instead (one of another device, then another of the same device), an unmarked
//      context's error (read and write, setup or not) has CuPy's free alone, empty_cache named only as what would wait
//      for that work, never advised, and a scratched call there no give-back (giveBackOpen false, giveBackKinds ""
//      marking nothing, setupGiveBack "", none in its error)
//   E3 checkGpuMemory (through reserveDevice) counts a buffer there at the size it grows to (twice the 8 MiB it
//      outgrows, for 9 MiB): with 14 MiB free, a 4 MiB buffer and that one throw NoGpuMemory(20 MiB) with nothing made;
//      with room, the sizes made (4 and 16 MiB) come to that figure; unmarked, 4 and 9 MiB fit in 14
//   E4 host memory short as a buffer grows (operator new made to throw std::bad_alloc, as when host memory runs out):
//      a marked context's growDeviceLater and growPinnedLater throw it with no new buffer made (none lost: the list of
//      buffers to free has room before the allocation), the slot keeps its old buffer, and the same grow then works
//      (16 MiB, the old one let go); and freeOrKeep's move of a call's buffers into the context's lists, its host list
//      refused, leaves no buffer in two lists; dropDevice of a read slot (4 buffers) and of a write slot (7) whose
//      second push_back throws leaves no buffer with a null pointer and a size, and each buffer in the slot or the list,
//      once
// And setAsideOnDevice, whether any context of a device still has set-aside work (the Python wrapper's question before it
// ends a pause), with contexts on stand-in devices 0 and 1:
//   D1 nothing set aside in the process: 0, with no driver call and no lock (the contexts' lock held by another thread)
//   D2 a context of device 0 with a slot whose stream is not ready: 1 for device 0, also asked while another context of
//      it has nothing; 0 once that stream is ready (the slot back to use)
//   D3 work set aside on device 1 does not count for device 0
//   D4 a context found reset or destroyed with a slot set aside is passed over (0), marked stale, its slot not counted
//   D5 a context marked "cannot tell": -1 for its device (another device: 0) until it is found reset, then 0
//   D6 Api's count of set-aside slots matches the contexts' lostCount after each step
//   D7 a context's lock held by a slow free (freeOrKeep, its cuMemFree waiting for that context's GPU work) while
//      another context of the device has a slot set aside, then is marked "cannot tell": setAsideOnDevice answers at
//      once (1, then -1), and a call's context() on another device meanwhile goes on at once
//   D8 a context marked "cannot tell" frees nothing: freeOrKeep keeps the buffers in its list (freesNow false), and
//      releaseGpuBuffers frees none of its buffers, while an unmarked context still frees its own
//   D9 with work set aside, setAsideOnDevice's first driver call relaxes the thread's capture mode
//      (cuThreadExchangeStreamCaptureMode, relaxed), before cuDeviceGet and every other, and its last sets it back
//   D10 (not Windows) in a child made by fork() while the parent has work set aside: 0 for the device, and for -1 (the
//      counts alone)
// And an allocation refused while the free figure says yes (CUDA_ERROR_OUT_OF_MEMORY with 1 GiB reported free: the
// building blocks of the GPU calls' ladders, whose bounds tests/gpurefuse.h checks on a GPU):
//   U1 reserveDevice, not tight, buffers of 4, 8 and 2 MiB, the second allocation refused: NoGpuMemory of 8 MiB with 1
//      GiB free (need below free), no extra, not setup; the first buffer made, the second null with size 0, the third
//      untouched, nothing let go
//   U2 the same tight and alone, the first allocation refused: freed (the frees made now) with no cuMemFree, as nothing
//      was there to free; the first buffer kept; no allocation left behind
//   U3 U2 200 times: the live allocations, the call's lists and the context's unchanged from round to round
//   U4 U2 beside another call (under way 2), the second buffer an old 1 MiB one: not freed; the old buffer in the
//      context's list once, also after 200 rounds
// And the end of calls:
//   K1 two calls in one context ending together, each counted out at its end-of-call freeOrKeep: the first keeps its
//      buffers, the later frees both sets (through the commit before, both kept theirs in the context's list)
//   K2 a call waiting for its turn gets it only once the ending call's frees (slow, 150 ms each) are done
//   K3 a call counted out that comes to freeOrKeep again while another is under way keeps
//   K4 the busy-lock branch: two ending calls each wait for c's lock; the first keeps, the later frees both sets
//   K5 a call waiting for its turn while the ending call is counted out but still holds c's lock: the turn comes only
//      once that lock is let go, and the waiter's freeOrKeep (idle) then frees the idle slot's GPU buffer (through the
//      commit before, the turn came at once, the freeOrKeep found the lock held and kept)
// And what a call lent GPU memory reports as the smallest block worth lending it (GpuZarrScratch's least):
//   B1 Lent's part: the most one part wanted at its planned size, with 8 KiB for the alignment; a part cut for want of
//      GPU memory does not count (a call that ran only cut parts reports 0); at most needed; a block of that size at an
//      odd address holds the part, one of the part's bytes alone does not
// And how a read's blocks are placed (placePieces):
//   T1 a block of up to 65,536 elements, and a byte-shuffled one of any size, is one row of the table, and so one thread
//      group's work; a larger one that is not shuffled takes a row for each 65,536 elements begun
// And one call at a time growing GPU memory in a context (Ctx's growM), against a stand-in driver that keeps the kernels'
// memory as the real one does (Area below: a launch takes it back when it was lost, or answers out of memory):
//   L1 a second taker of the growth lock waits while it is held; gives up after its 0.2 s, its
//      release then letting go of nothing; an exception lets the lock go
//   L2 a growing reservation's driver calls, in order: the launch with nothing to do, the free memory, the allocations
//   L3 a reservation with nothing to grow or start: no driver call, and the lock, held by another thread, not asked for
//   L4 the module before zstd's first decompression refused for want of memory: a launch at once, no allocation, the sized
//      error with the start's reserve, nothing marked; the next try loads it, then allocates; a third loads nothing; not
//      loaded for lz4; loaded with no fall of the free memory: the whole reserve kept
//   L5 the kernels' memory lost and no room for it: NoGpuMemory with area, no allocation tried
//   L6 launchKernel: out of memory once, then launched; twice: NoGpuMemory with area; with the lock held already it is not
//      taken again and stays held; another status is the error of before
//   L7 the load answers another error, the kernels' memory lost with it: taken back at once (a launch), the module marked
//      as not to be had, the reserve as before, the reservation made. Other code has that room first: the sized error with
//      the start's reserve, no allocation, the codec not marked; again: the error for the kernels' own memory; the room
//      given back: the reservation made, without a load
//   L9 nvStartNeed before and after the module on 80 multiprocessors: 56 and 16 MiB for zstd's decompressor, 16 for the
//      others; 80 and 40 for every codec where modules load eagerly
//   L12 nvCallAgain for a codec that has started, the kernels' memory lost: launched under the lock, then "again", or
//      NoGpuMemory with area where it has no room; the lock let go after, but where it was held before
//   L13 startGone takes that memory back under the lock and lets the lock go; launchKernel's second launch is under it
//   L14 two waits for the lock share one limit
//   L15 a device with nothing free, the buffers there: a codec's start is short of its reserve, not tried
//   L16 the words of the error for the kernels' own memory, of a call alone and of one lent memory
//   L17 1 GiB free beyond the buffers and the start's whole reserve: the module is not loaded, nothing is marked and the
//      reserve stays whole; a page less: loaded, before the allocations. The same where no buffer grows, and for lz4 where
//      modules load eagerly. Not loaded with room, the start not made, then little free: loaded
//   L8 the start's reserve is asked under the lock: another call starts the codec while this one waits for the lock, and
//      this one, with less free than the start needs, has its buffers; not started meanwhile, it is short; the lock not had
//      in time: StartBusy with a start needed, and without one the buffers are made
// And how often and how long a call waits for the others (RoomTurn, CallWaits):
//   L10 mayWait: a call with its turn that asks at chunks 5, 7, 5, 7, 5, 7 (a call that goes back and forth, which no real
//      one does) may wait at the first 5 and the first 7, then never; without its turn once; at 5, 5, then turned to the
//      CPU there, 5, 5: once before and once after
//   L11 one call's waits share one limit, 0.6 s: the first had after 0.2 s, the second, for a call that does not end, gives
//      up 0.4 s later; with no time left and no other call under way a wait still succeeds; the same with a wait for the
//      growth lock between two for the turn; and with the limit 0 the lock's wait ends after its default, the turn's does not
// And the threads GPU reads read their files with (Pool), of a pool with few set to 7, a run of 128 items for 128 threads:
//   P1 the pool's first run has more than the few; after 512 items that did not wait (Linux) two runs at once have at most 7
//      of the pool's threads together, beside the calling ones, and every item runs once
//   P2 then items that sleep 30 ms, as reads from the storage: more than the few threads in the same run, and again from the
//      start of the next; and back to the few after items that do not wait, with none of them lost: 4 to 8 threads at once
//      with the calling one, the most of five runs
//   P3 a run that reads no files, and any run of a pool with no limit, has every thread it asked for, however many items did
//      not wait; and an item's error is returned, the others run
//   P4 the chunks' runs go by the chunks' waits alone; those of shards' indexes and files' sizes by both: every thread while the
//      chunks wait, though they themselves do not, and few again once the chunks are in memory
//   P5 a run with all its threads looks at one item in 16, which counts for the 16, as looking at each would make reads from
//      the storage slower: the pool comes down to the few while only items that are not looked at wait, and keeps every
//      thread while one waits of the 8 that are; a run with few threads looks at every item
//   P6 the item looked at is another one from run to run, each once in 16 runs, so that no grid of chunks can hide those that
//      wait: where all but every 8th do, as with a box that overlaps the one before by a chunk, every run keeps every thread
//   P7 a run that reads no files gets the threads it asked for beside one that keeps the few busy
//   P8 an item that waits is found behind many short ones whose work took longer than its wait
//   P9 items that wait long for a CPU, and hardly otherwise, leave the few threads (Linux)
//   P10 the short sleeps of items are not taken for a wait of a longer one behind them (Linux)
// And the rules for a zstd frame's Huffman trees (gpu/zstdcheck.h) beside zstd's own reader of them:
//   H1 the trees of made data's frames are taken; of those cut short and those with 1 to 3 bytes changed none that zstd refuses, and all
//      that it takes but a few with a count for a weight over 11 (see zstdcheck.h)
//   H2 an offset code is refused where the least offset it names is larger than the frame, and codes 0 and 1, which repeat one, never
//   H3 a zstd frame followed comes out at its size and at no other; of those with a byte changed it says what a plain reader of the format says
//      (tests/offsetframes.h). With bytes in front of it, more come out only where every offset stays within these
//   H4 what a frame's headers allow, beside its place in the decode buffer: at the edges, one byte less and one more
//   H5 which blocks are walked by their lengths alone, counted at every edge of what lies in front (tests/walkframes.h)
//   H6 zstd frames, sound and with one byte changed, followed beside zstd's own decoder (tests/zstdagree.h, about 5 s; CPPZARR_TEST_ZSTDAGREE=0
//      leaves it out)
#ifdef __linux__
#include <sched.h>
#include <time.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <thread>
#include <map>
#include <set>
#include <string>
#include <vector>
#ifdef __linux__
#include <zlib.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#endif
#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
#endif
#include "bloscblocks.h"
#ifdef __linux__
#include "checkedframes.h"
#endif
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#define ZSTDWORK_NAMESPACE gpuslots_zstdwork
#include "gpu/zstdwork.h"
#define ZSTDCHECK_NAMESPACE gpuslots_zstdcheck
#include "gpu/zstdcheck.h"
#include <zstd.h>
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "offsetframes.h"
#include "walkframes.h"
#include "zstdagree.h"

// zstd's own reader of a Huffman tree's description (its huf.h; not in zstd.h)
extern "C" size_t HUF_readStats(unsigned char* weights, size_t size, unsigned* ranks, unsigned* symbols, unsigned* log, const void* src, size_t n);

using namespace czcuda;

// (E4: the next failNews allocations of the process throw std::bad_alloc, as when host memory runs out)
static std::atomic<int> failNews{0};
void* operator new(std::size_t n){
    if(failNews.load(std::memory_order_relaxed) > 0 && failNews.fetch_sub(1) > 0) throw std::bad_alloc();
    if(void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
// (the form that returns nullptr too: std::stable_sort's buffer comes from it and goes back through delete, which frees with free)
void* operator new(std::size_t n, const std::nothrow_t &) noexcept {
    try{ return operator new(n); }
    catch(...){ return nullptr; }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

// GpuZarrScratch's layout (gpureadzarr.h, item 13): a caller built against this header and a library with a field more in
// place of reserved agree on every field before it, as long as the size and the places stay
static_assert(sizeof(GpuZarrScratch) == 120 && offsetof(GpuZarrScratch, nothingCached) == 48 && offsetof(GpuZarrScratch, startShort) == 49 &&
              offsetof(GpuZarrScratch, tight) == 50 && offsetof(GpuZarrScratch, lender) == 56 && offsetof(GpuZarrScratch, reserved) == 64, "GpuZarrScratch's layout");

namespace {
int failures = 0, total = 0, unjudged = 0;
void check(const bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if(!ok) failures++;
}
// The stand-in driver's state
CUcontext current = nullptr;
CUdeviceptr nextPtr = 0x100000;
std::map<CUdeviceptr, unsigned long long> ids;     // (an allocation's buffer ID; erased: the context was reset)
unsigned long long nextId = 1;
std::set<CUstream> busy;
struct Freed { uint64_t p; CUcontext ctx; bool host; };
std::vector<Freed> freed;
// (K2: how long each cuMemFree takes, ms; how many frees were made, read from another thread)
std::atomic<int> slowFreeMs{0};
std::atomic<size_t> freedN{0};
size_t freeBytes = (size_t)1 << 30;
const CUcontext A = (CUcontext)(uintptr_t)0xA000, B = (CUcontext)(uintptr_t)0xB000, C = (CUcontext)(uintptr_t)0xC000;
// (each context's stand-in device, 0 when not listed; and the driver calls the D cases count)
std::map<CUcontext, int> ctxDevice;
std::atomic<int> driverCalls{0};

Api& table(){
    static Api t{};
    static bool made = false;
    if(made) return t;
    made = true;
    t.cuGetErrorString = +[](CUresult, const char** s) -> CUresult { *s = "a stand-in error"; return 0; };
    t.cuCtxGetCurrent = +[](CUcontext* c) -> CUresult { *c = current; return 0; };
    t.cuCtxSetCurrent = +[](CUcontext c) -> CUresult { driverCalls++; current = c; return 0; };
    t.cuCtxGetDevice = +[](CUdevice* d) -> CUresult { auto it = ctxDevice.find(current); *d = it == ctxDevice.end() ? 0 : it->second; return 0; };
    t.cuDeviceGet = +[](CUdevice* d, int ordinal) -> CUresult { driverCalls++; *d = ordinal; return 0; };
    t.cuDeviceGetAttribute = +[](int* v, int what, CUdevice) -> CUresult {
        *v = what == 75 ? 8 : what == 76 ? 0 : what == 16 ? 108 : 0;
        return 0;
    };
    t.cuModuleLoadDataEx = +[](CUmodule* m, const void*, unsigned int, int*, void**) -> CUresult { *m = (CUmodule)(uintptr_t)0x7000; return 0; };
    t.cuModuleGetFunction = +[](CUfunction* f, CUmodule, const char*) -> CUresult { *f = (CUfunction)(uintptr_t)0x7100; return 0; };
    t.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult {
        *p = nextPtr;
        nextPtr += 0x1000;
        ids[*p] = nextId++;
        return 0;
    };
    t.cuPointerGetAttribute = +[](void* out, int what, CUdeviceptr p) -> CUresult {
        if(what != 7) return 1;
        auto it = ids.find(p);
        if(it == ids.end()) return 1;
        *static_cast<unsigned long long*>(out) = it->second;
        return 0;
    };
    t.cuMemFree = +[](CUdeviceptr p) -> CUresult {
        // (K2: each free made slow, as a free waits for the context's GPU work)
        if(const int ms = slowFreeMs.load()) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        freed.push_back({(uint64_t)p, current, false}); ids.erase(p); freedN++; return 0;
    };
    t.cuMemFreeHost = +[](void* p) -> CUresult { freed.push_back({(uint64_t)(uintptr_t)p, current, true}); freedN++; return 0; };
    t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = freeBytes; *tot = (size_t)80 << 30; return 0; };
    t.cuStreamQuery = +[](CUstream s) -> CUresult { driverCalls++; return busy.count(s) ? 600 : 0; };
    return t;
}
// A part's plan (GrowPlan) with its own guard and waits: the decompressors dec and the compressor comp it uses
struct Plan {
    NvStartGuard g;
    CallWaits w;
    GrowPlan p;
    explicit Plan(const bool* dec = nullptr, const int comp = -1, const double own = 10, const double dflt = 10)
        : p{dec, comp, (CUstream)(uintptr_t)0x61, own, dflt, w, g, nullptr, nullptr} {}
};
CUresult launchOk(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, CUstream,
                  void**, void**){ return 0; }
CUresult loadOk(CUmodule* m, const void*, unsigned int, int*, void**){ *m = (CUmodule)(uintptr_t)0x71; return 0; }
const bool lz4Only[NCodecs] = {false, true, false, false, false}, zstdOnly[NCodecs] = {true, false, false, false, false};
bool wasFreed(const uint64_t p, const CUcontext in){
    for(const Freed &f : freed) if(f.p == p && f.ctx == in) return true;
    return false;
}
bool freedAny(const uint64_t p){
    for(const Freed &f : freed) if(f.p == p) return true;
    return false;
}
// A slot of c with a GPU buffer and a pinned one, idle
Slot& idleSlot(Ctx &c){
    Slot &s = takeSlot(c);
    CUdeviceptr d = 0;
    table().cuMemAlloc(&d, 1 << 20);
    s.dec = d;
    s.decBytes = 1 << 20;
    s.pinned = reinterpret_cast<uint8_t*>((uintptr_t)(0x5000000 + nextPtr));
    s.hostBytes = 1 << 20;
    std::lock_guard<std::mutex> g(c.m);
    s.busy = false;
    return s;
}
// (K1: a call's end-of-call freeOrKeep, given its CtxCall where the library takes it, else as through the commit
// before: the same test for both)
template<typename E> auto fokEnd(const Api* a, Ctx &c, std::vector<uint64_t> &d, std::vector<uint64_t> &h, E* e, int)
    -> decltype(freeOrKeep(a, c, d, h, nullptr, nullptr, false, e)){ return freeOrKeep(a, c, d, h, nullptr, nullptr, false, e); }
template<typename E> bool fokEnd(const Api* a, Ctx &c, std::vector<uint64_t> &d, std::vector<uint64_t> &h, E*, long){
    return freeOrKeep(a, c, d, h);
}
std::string thrown(const Api* a, const CUcontext c, Ctx** got = nullptr){
    current = c;
    try{
        Ctx &x = context(a, c);
        if(got) *got = &x;
    }
    catch(const std::exception &e){ return e.what(); }
    return "";
}

#ifdef __linux__
// How often this program and the library in it asked for the process's number, a system call each time
static std::atomic<int> pidsAsked{0};
extern "C" pid_t getpid(void) noexcept { pidsAsked++; return (pid_t)syscall(SYS_getpid); }
#endif
#ifdef __linux__
// ---- W: whole reads and writes short of GPU memory on a GPU that never runs their work (gpuSlotTest --calls <stand-in driver>
// <folder>, a CTest case and a process of its own; Linux: tests/standincuda.cpp is the driver and nvCOMP there): growBegin
// queues a kernel before the buffers, and a cuMemFree beside it waits in the driver without a limit, under the context's lock
//   W1 for each kind of call (reads of raw and zstd chunks, of both at once, with lent memory; writes of raw, lz4 and zstd
//      chunks, with lent memory, through host memory) and free memory from 1 MiB up in steps, the GPU stopping at the call's
//      first launch of a kernel, or at its second, third or seventh: no buffer is freed beside work that is queued, and each
//      call ends soon after its limit, with the timeout's error or the one for want of memory, or goes through host memory (a write); some timed out
//   W2 the same where the codec turns out not to start once a tight part has its buffers (another call's start failed): the
//      call goes to the host, whose bigger buffers replace them
//   W5 the same for a write whose first try came beside another call, so that its slot kept its buffers, and whose next one
//      starts the compressor (the kernel) before it frees them, the other call having ended
//   W3 after a call that timed out: its slot counts as set aside, the next call fails at once and says why, and once the GPU
//      has run the work none is set aside and a call works
//   W4 a write whose second part is refused beside its first: both of its slots set aside
//   W6 an error of a timeout says so once
//   W7 on a GPU that works, whose driver refuses to make an event for want of memory from growBegin's kernel to the next buffer
//      made or freed: each call ends right or with the error for want of memory, as no event is needed to learn that the
//      kernel has ended
//   W11 blosc chunks with their blocks in another order in the file, or with a shorter last one: which go to nvCOMP
//   W13 no stream of 0 bytes goes to nvCOMP, whatever the codec
//   W14 zstd frames with a checksum of their content are the CPU's, which compares it
//   W8 nvCOMP is given the work memory a read's zstd chunks need by their headers, where that is more than its size call says
//      (8-bit RGB of 1,024 colors with clevel 9): in one part and in several, with new buffers, kept ones, the call's own and
//      a lent block of the bytes needed; and a chunk that would need more than 16 times its bytes and 64 KiB never reaches it
//      (Should such a chunk's stream get past zstdFrameOk all the same, its part's zstd chunks all go to the host. No file does that:
//      shown once with zstdFrameOk's return for it taken out, when these checks still pass, and fail with workBytes' 0 ignored as well)
//   W9 after an error that ends the CUDA context (700, 702, 710, 714-719, 810, 911) a read and a write say that nothing in the
//      process can use the GPU any more, why that can be and what to do, and still whether their work may use the caller's memory: "its work may still
//      ..." (Python's work_may_still_run True) where the call had queued work of its own when the context ended, "it had queued no
//      GPU work" (False) where it had not, as when the kernel is one of its buffers' making. The two texts look alike but for that.
//      Every later read and write says as well that only a new process can use the GPU
struct Standin {
    void (*room)(size_t);
    void (*stall)(int);
    void (*stallAt)(long, void (*)());
    long (*beside)();
    void (*hook)(long, void (*)());
    long (*scarceEvents)(int);
    void (*reset)();
    void (*work)(long*, long*, long*);
    long (*spare)(size_t*, size_t*);
    void (*end)(int);
    long (*empty)(long*);
    long (*pageable)();
};
Standin sd;
// A blosc chunk of zlib's with one byte changed in a stream that still decodes to its size (of block b: as many as there are if
// none was found)
bloscblocks::Bytes changedZlib(bloscblocks::Bytes c, size_t &b){
    const size_t size = bloscblocks::rd(c, 8), all = bloscblocks::rd(c, 4), blocks = bloscblocks::count(c);
    for(b = 0; b < blocks; b++){
        const size_t bs = std::min(size, all-b*size), k = !(c[2] & 0x10) && bs == size ? c[3] : 1;
        const size_t p = bloscblocks::rd(c, bloscblocks::header(c)+4*b), n = bloscblocks::rd(c, p);
        if(n >= bs/k || n < 16) continue;
        auto decoded = [&](std::vector<uint8_t> &v){
            v.assign(bs/k+1, 0);
            z_stream s{};
            if(inflateInit2(&s, -15) != Z_OK) return false;
            s.next_in = &c[p+4+2]; s.avail_in = (uInt)(n-6); s.next_out = v.data(); s.avail_out = (uInt)v.size();
            const bool whole = inflate(&s, Z_FINISH) == Z_STREAM_END && s.total_out == bs/k && s.total_in == n-6;
            inflateEnd(&s);
            return whole;
        };
        std::vector<uint8_t> was, is;
        if(!decoded(was)) continue;
        for(size_t at = p+4+n/2; at < p+4+n-4; at++){
            c[at] ^= 1;
            if(decoded(is) && is != was) return c;
            c[at] ^= 1;
        }
    }
    return c;
}
Ctx* failing = nullptr;      // (the calls' context; W2: whose codecs another call finds cannot start)
void codecsFail(){
    for(auto &x : failing->nvDec) x = NvCannotStart;
    for(auto &x : failing->nvComp) x = NvCannotStart;
    sd.stall(1);
}
// (W5: the other call under way ends)
void otherEnds(){ failing->inFlight--; }
// (W9: the kernel launched now ends the context)
int endsWith = 0;
void contextEnds(){ sd.end(endsWith); }
// The stand-in driver loaded, and the library's load finding it by its name: null, and said, when not
const Api* loadStandin(const std::string &driver, void* &lib){
    lib = dlopen(driver.c_str(), RTLD_NOW | RTLD_LOCAL);
    auto get = [&](auto &f, const char* name){ f = reinterpret_cast<std::decay_t<decltype(f)>>(lib ? dlsym(lib, name) : nullptr); return f != nullptr; };
    std::string why;
    const Api* a = nullptr;
    if(!get(sd.room, "standinFree") || !get(sd.stall, "standinStall") || !get(sd.stallAt, "standinStallAt") || !get(sd.beside, "standinBeside") ||
       !get(sd.hook, "standinHook") || !get(sd.scarceEvents, "standinScarceEvents") || !get(sd.reset, "standinReset") || !get(sd.work, "standinWork") || !get(sd.spare, "standinSpare") || !get(sd.end, "standinEnd") || !get(sd.empty, "standinEmpty") ||
       !get(sd.pageable, "standinPageable") || !(a = api(&why)) || (void*)a->cuInit != dlsym(lib, "cuInit")){
        const char* e = lib ? nullptr : dlerror();
        std::printf("FAIL  the stand-in driver was not loaded: %s\n", e ? e : why.c_str());
        return nullptr;
    }
    return a;
}
// ---- Q: whole reads and writes of a caller that gives a lender, and calls begun inside a read's question (gpuSlotTest --lender
// <stand-in driver> <folder>, a process of its own; Linux). The array is not compressed, so no read of it asks: lend and back are never called
//   Q1 a read and a write given a lender end as without, the lender's state NotAsked, its counts as they were, neither function called
//      (a caller built with this header and run with the library from before the field was tried once by hand: the read is right, the state
//      stays NotAsked; one whose size is too small is ignored. 1.9.0 has no GpuZarrScratch, so no lender can reach it)
//   Q2 the CUDA context noted for a lender is that of the thread that called: a read, a write; and a write in a child made by
//      fork(), on the thread that forked, which hands it to another thread
//   Q3 while a read is in its question (counted as under way) and another waits for its turn, the entry gate up: a read, a write and a
//      release of buffers inside the question end right within 1 s, and a read there that is short of memory ends within 1 s with the
//      error for want of memory; the waiting read then ends right. The time limit is 4 s, so that a wait shows
//   Q4 the GPU memory a read leaves held: with a lender asked by the forecast (or where it would fail else) as with no scratch, with one
//      asked always as a call lent nothing
//   Q5 what CPPZARR_GPU_PROFILE's line says of lent memory
//   Q8 with room a read and a write given a lender ask for the process's number as often as without
int lenderCalls(const std::string &driver, const std::string &dir){
    setenv("CPPZARR_NVCOMP_LIBRARY", driver.c_str(), 1);
    setenv("CPPZARR_GPU_TIMEOUT", "4", 1);
    setenv("CPPZARR_GPU_PROFILE", "1", 1);
    for(const char* v : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB", "CPPZARR_GPU_WRITE_PART_MB"}) setenv(v, "2", 1);
    for(const char* v : {"CPPZARR_NVCOMP", "CPPZARR_GPU_STRICT", "CPPZARR_GPU_WRITE_HOST", "CPPZARR_GPU_LEND", "CPPZARR_GDS"}) unsetenv(v);
    const std::vector<uint64_t> shape{64, 64, 64}, zero{0, 0, 0};
    const size_t bytes = 64*64*64*2, MB = 1 << 20;
    std::vector<uint16_t> data(bytes/2, 7);
    auto array = [&](const char* name){
        zarr z;
        z.set_fileName(dir+"/lender_"+name+".zarr");
        z.set_shape(shape);
        z.set_chunks({32, 32, 32});
        z.set_cname("none");
        z.write_zarray();
        z.set_chunkInfo(zero, shape);
        return z;
    };
    {
        // (in parallel, so that the forking thread has a team of threads, as a program that read before it forked)
        zarr z = array("read");
        if(parallelWriteZarr(z, data.data(), zero, shape, shape, 16, true, false)){ std::printf("FAIL  the array was not written\n"); return 1; }
    }
    static std::atomic<int> asked{0};
    GpuZarrScratch::Lender l;
    l.lend = [](void*, const GpuZarrScratch::Need*, GpuZarrScratch::Piece*) -> uint64_t { asked++; return 0; };
    l.back = [](void*, uint64_t, uint64_t){ asked++; };
    auto read = [&](const CUdeviceptr out, GpuZarrScratch* s){
        zarr z(dir+"/lender_read.zarr");
        std::vector<GpuRegion> g(1);
        g[0].array = &z;
        g[0].out = (void*)(uintptr_t)out;
        std::string err;
        return gpuReadZarr(g, false, nullptr, 1, err, false, s) ? err.empty() ? std::string("?") : err : std::string();
    };
    auto write = [&](const CUdeviceptr in, const char* name, GpuZarrScratch* s){
        zarr z = array(name);
        return gpuWriteZarr(z, (const void*)(uintptr_t)in, zero, shape, shape, {1, 64, 64*64}, 16, false, false, true, nullptr, s) ? z.get_errString() : std::string();
    };
    void* const mine = (void*)(uintptr_t)0x51;
    // (the child first: one of a parent that used CUDA has no GPU)
    std::fflush(stdout);
    const pid_t pid = fork();
    if(pid == 0){
        void* lib = nullptr;
        const Api* a = loadStandin(driver, lib);
        if(!a) _exit(9);
        sd.reset();
        CUdeviceptr in = 0;
        a->cuMemAlloc(&in, bytes);
        Ctx &c = context(a, memoryContext(a, (void*)(uintptr_t)in));
        GpuZarrScratch s;
        s.lender = &l;
        a->cuCtxSetCurrent((CUcontext)mine);
        const std::string e = write(in, "child", &s);
        _exit(!e.empty() ? 1 : c.callerContext.load() != mine ? 2 : 0);
    }
    int status = -1;
    waitpid(pid, &status, 0);
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "Q2 a write in a child made by fork(), handed to another thread: the caller's context noted (child "+
          std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1)+": 1 the write failed, 2 another context)");
    void* lib = nullptr;
    const Api* a = loadStandin(driver, lib);
    if(!a) return 1;
    sd.reset();
    CUdeviceptr o[2] = {0, 0};
    for(CUdeviceptr &p : o) a->cuMemAlloc(&p, bytes);
    Ctx &c = context(a, memoryContext(a, (void*)(uintptr_t)o[0]));
    sd.room(4096*MB);
    for(const bool writes : {false, true}){
        GpuZarrScratch s;
        s.lender = &l;
        l.state = writes ? 0 : 77;
        l.reason = writes ? 0 : 77;
        l.ownBatches = l.batches = 5;
        l.askMs = l.backMs = 5;
        c.callerContext = nullptr;
        a->cuCtxSetCurrent((CUcontext)mine);
        const std::string e = writes ? write(o[0], "written", &s) : read(o[0], &s);
        check(e.empty() && l.state == GpuZarrScratch::NotAsked && l.reason == GpuZarrScratch::NoReason && l.ownBatches == (writes ? 5u : 0u) && l.batches == l.ownBatches && l.askMs == (double)l.batches && l.backMs == l.askMs && asked.load() == 0,
              std::string("Q1 a ")+(writes ? "write" : "read")+" given a lender: "+(e.empty() ? "right" : e.substr(0, 150))+", state "+std::to_string(l.state)+", "+std::to_string(asked.load())+" calls of it");
        check(c.callerContext.load() == mine, std::string("Q2 a ")+(writes ? "write" : "read")+": the caller's context noted");
        // (with room a lender costs no system call: each call checks once that it is in the process that loaded the driver)
        int pids[2];
        for(const bool lends : {false, true}){
            pidsAsked = 0;
            const std::string f = writes ? write(o[0], "written", lends ? &s : nullptr) : read(o[0], lends ? &s : nullptr);
            pids[lends] = f.empty() ? pidsAsked.load() : -1;
        }
        check(pids[0] > 0 && pids[1] == pids[0], std::string("Q8 a ")+(writes ? "write" : "read")+" with room: "+std::to_string(pids[1])+" questions for the process with a lender, "+std::to_string(pids[0])+" without");
    }
    {
        GpuZarrScratch s;
        GpuZarrScratch::Lender small;
        small.size = 96;
        small.state = small.reason = 77;
        s.lender = &small;
        c.callerContext = nullptr;
        const std::string e = read(o[0], &s);
        check(e.empty() && small.state == 77 && small.reason == 77 && !c.callerContext.load(), "Q1 a lender whose struct is smaller than the first there was: ignored, nothing written to it"+(e.empty() ? "" : ": "+e.substr(0, 150)));
    }
    {
        // (a caller built against a later header, with more fields behind)
        struct Later { GpuZarrScratch::Lender l; uint64_t more = 77; } later;
        GpuZarrScratch s;
        later.l.size = sizeof(Later);
        later.l.lend = l.lend;
        later.l.back = l.back;
        later.l.state = later.l.reason = 77;
        s.lender = &later.l;
        c.callerContext = nullptr;
        a->cuCtxSetCurrent((CUcontext)mine);
        const std::string e = read(o[0], &s);
        check(e.empty() && later.l.state == GpuZarrScratch::NotAsked && later.l.reason == GpuZarrScratch::NoReason && later.more == 77 && c.callerContext.load() == mine,
              "Q1 a lender whose struct is larger than this library's: served, nothing written behind"+(e.empty() ? "" : ": "+e.substr(0, 150)));
    }
    {
        // (the mark of a question is its thread's alone: another passes no gate for it)
        bool other = true, own = false;
        insideQuestion() = true;
        std::thread([&](){ other = insideQuestion(); }).join();
        own = insideQuestion();
        insideQuestion() = false;
        check(own && !other, "Q3 a thread in a question, and another: "+std::to_string(own)+", "+std::to_string(other));
    }
    // (Q5: what a read says of lent memory in CPPZARR_GPU_PROFILE's line, from stderr by way of a file)
    auto says = [&](GpuZarrScratch* s, std::string &e){
        const std::string f = dir+"/lender_line.txt";
        std::fflush(stderr);
        const int was = dup(2), to = open(f.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
        if(was < 0 || to < 0){ e = "stderr was not taken"; return std::string(); }
        dup2(to, 2);
        e = read(o[0], s);
        std::fflush(stderr);
        dup2(was, 2);
        close(was);
        close(to);
        std::ifstream in(f);
        const std::string t((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::remove(f.c_str());
        return t;
    };
    {
        std::string e[5];
        GpuZarrScratch lentNone, asks, block, both;
        asks.lender = &l;
        CUdeviceptr b = 0;
        a->cuMemAlloc(&b, 16*MB);
        block.base = (void*)(uintptr_t)b;
        block.bytes = 16*MB;
        both.base = block.base;
        both.bytes = block.bytes;
        both.lender = &l;
        const std::string t[5] = {says(nullptr, e[0]), says(&lentNone, e[1]), says(&asks, e[2]), says(&block, e[3]), says(&both, e[4])};
        auto has = [&](const int i, const char* w){ return t[i].find(w) != std::string::npos; };
        check((e[0]+e[1]+e[2]+e[3]).empty() && has(0, "GPU read:") && has(1, "GPU read:") && !has(0, "lent") && has(1, " | lent 0 MiB: used 0, needed ") && has(1, ", made its own ") && has(2, " | not lent: unasked") && has(3, " | lent 16 MiB"),
              "Q5 the profile's line: what was lent, used and needed to a caller with a scratch, a word why nothing was lent to one with a lender, else nothing: "+t[2].substr(t[2].find(" | not") == std::string::npos ? 0 : t[2].find(" | not"), 60));
        check(e[4].empty() && has(4, " | lent 16 MiB") && both.used > 0 && both.used == block.used, "Q5 a block and a lender: the block is used, "+std::to_string(both.used)+" bytes of it, "+std::to_string(block.used)+" with no lender");
        a->cuMemFree(b);
    }
    // (Q4: what a read leaves held on the GPU, once nothing was)
    auto heldBy = [&](GpuZarrScratch* s, std::string &e){
        gpuReleaseBuffers();
        size_t before = 0, after = 0, t = 0;
        a->cuMemGetInfo(&before, &t);
        e = read(o[0], s);
        a->cuMemGetInfo(&after, &t);
        return before-after;
    };
    {
        std::string e[5];
        GpuZarrScratch none, by, else_, always;
        by.lender = else_.lender = always.lender = &l;
        const size_t noScratch = heldBy(nullptr, e[0]), lentNothing = heldBy(&none, e[1]);
        l.when = GpuZarrScratch::ByForecast;
        const size_t held0 = heldBy(&by, e[2]);
        l.when = GpuZarrScratch::ElseFails;
        const size_t held2 = heldBy(&else_, e[3]);
        l.when = GpuZarrScratch::AskAlways;
        const size_t held1 = heldBy(&always, e[4]);
        l.when = GpuZarrScratch::ByForecast;
        check((e[0]+e[1]+e[2]+e[3]+e[4]).empty() && noScratch > lentNothing && held0 == noScratch && held2 == noScratch && held1 == lentNothing,
              "Q4 GPU memory held after a read: "+std::to_string(noScratch)+" bytes with no scratch, "+std::to_string(held0)+" and "+std::to_string(held2)+
              " with a lender asked by the forecast or where it fails else; "+std::to_string(lentNothing)+" lent nothing, "+std::to_string(held1)+" with one asked always");
        // (a block too small for the read: what it makes for itself is not kept, whether a lender is given beside it or not)
        std::string f[2];
        CUdeviceptr small = 0;
        const bool made = a->cuMemAlloc(&small, 64 << 10) == 0;
        GpuZarrScratch alone, beside;
        alone.base = beside.base = (void*)(uintptr_t)small;
        alone.bytes = beside.bytes = 64 << 10;
        beside.lender = &l;
        const size_t heldAlone = heldBy(&alone, f[0]), heldBeside = heldBy(&beside, f[1]);
        a->cuMemFree(small);
        check(made && (f[0]+f[1]).empty() && heldAlone < noScratch && heldBeside == heldAlone,
              "Q4 GPU memory held after a read lent a block too small for it: "+std::to_string(heldAlone)+" bytes, "+std::to_string(heldBeside)+" with a lender beside the block; "+std::to_string(noScratch)+" with no scratch");
    }
    // (Q3: the read in its question is one more under way; the other one short of memory beside it)
    gpuReleaseBuffers();
    // (as a read that has no other way than to fail)
    setenv("CPPZARR_GPU_LIMIT", "0", 1);
    c.inFlight++;
    sd.room(0);
    std::string waited = "never ended";
    std::thread waits([&](){ waited = read(o[1], nullptr); });
    const auto t0 = std::chrono::steady_clock::now();
    auto since = [](const std::chrono::steady_clock::time_point t){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count(); };
    while(c.roomWanted.load() == 0 && since(t0) < 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool up = c.roomWanted.load() > 0;
    std::string er, ew, es;
    double tr = 0, ts = 0;
    std::thread inside([&](){
        insideQuestion() = true;
        auto t = std::chrono::steady_clock::now();
        es = read(o[0], nullptr);
        ts = since(t);
        sd.room(4096*MB);
        t = std::chrono::steady_clock::now();
        er = read(o[0], nullptr);
        ew = write(o[0], "inside", nullptr);
        gpuReleaseBuffers();
        tr = since(t);
        insideQuestion() = false;
    });
    inside.join();
    const bool still = c.roomWanted.load() > 0;
    c.inFlight--;
    waits.join();
    unsetenv("CPPZARR_GPU_LIMIT");
    check(up && still && er.empty() && ew.empty() && tr < 1, "Q3 a read, a write and a release of buffers inside a read's question, another waiting for its turn (gate up "+
          std::to_string(up)+", "+std::to_string(still)+" after): "+std::to_string(tr)+" s"+(er.empty() && ew.empty() ? "" : ": "+er.substr(0, 150)+ew.substr(0, 150)));
    check(es.find("ot enough GPU memory") != std::string::npos && ts < 1, "Q3 a read short of memory there: "+std::to_string(ts)+" s: "+es.substr(0, 120));
    check(waited.empty() && c.inFlight.load() == 0 && c.waiting.load() == 0 && c.roomWanted.load() == 0, "Q3 the read that waited: "+(waited.empty() ? std::string("right") : waited.substr(0, 150)));
    sd.reset();
    std::printf("%d of %d checks of a caller's lender passed\n", total-failures, total);
    return failures ? 1 : 0;
}
int wholeCalls(const std::string &driver, const std::string &dir){
    setenv("CPPZARR_NVCOMP_LIBRARY", driver.c_str(), 1);
    setenv("CPPZARR_GPU_TIMEOUT", "0.02", 1);
    for(const char* v : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB", "CPPZARR_GPU_WRITE_PART_MB"}) setenv(v, "2", 1);
    for(const char* v : {"CPPZARR_NVCOMP", "CPPZARR_GPU_STRICT", "CPPZARR_GPU_WRITE_HOST", "CPPZARR_GPU_LEND", "CPPZARR_GDS"}) unsetenv(v);
    void* lib = nullptr;
    const Api* a = loadStandin(driver, lib);
    if(!a) return 1;
    const size_t MB = 1 << 20;
    const std::vector<uint64_t> shape{128, 128, 256}, zero{0, 0, 0};
    const size_t bytes = 128*128*256*2;
    std::vector<uint16_t> data(bytes/2);
    uint64_t x = 88172645463325252ull;
    for(auto &v : data){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = (uint16_t)((x >> 24)&255); }
    auto array = [&](const std::string &cname, const char* name){
        zarr z;
        z.set_fileName(dir+"/slots_"+name+".zarr");
        z.set_shape(shape);
        z.set_chunks({32, 32, 32});
        z.set_cname(cname);
        z.set_clevel(1);
        z.write_zarray();
        z.set_chunkInfo(zero, shape);
        return z;
    };
    for(const char* c : {"none", "zstd"}){
        zarr z = array(c, c);
        if(parallelWriteZarr(z, data.data(), zero, shape, shape, 16, true, false)){ std::printf("FAIL  the %s array was not written\n", c); return 1; }
    }
    // a kind of call: a read of the arrays named, or a write with the codec named; lent: with a block of 1 MiB lent to it,
    // too small for its parts; hook: the codecs found not to start once it has its first buffer, the GPU stopping there
    struct Kind { const char* name; std::vector<const char*> read, write; int most; bool lent, hook, beside; };
    const std::vector<Kind> kinds = {
        {"read, raw", {"none"}, {}, 24, false, false, false}, {"read, zstd", {"zstd"}, {}, 100, false, false, false},
        {"read, both at once", {"none", "zstd"}, {}, 100, false, false, false}, {"read, zstd, memory lent", {"zstd"}, {}, 100, true, false, false},
        {"write, raw", {}, {"none"}, 36, false, false, false}, {"write, lz4", {}, {"lz4"}, 60, false, false, false}, {"write, zstd", {}, {"zstd"}, 60, false, false, false},
        {"write, lz4, memory lent", {}, {"lz4"}, 60, true, false, false}, {"write through host memory", {}, {"gzip"}, 24, false, false, false},
        {"read, zstd not to start", {"zstd"}, {}, 100, false, true, false}, {"write, lz4 not to start", {}, {"lz4"}, 60, false, true, false},
        {"write, zstd not to start", {}, {"zstd"}, 60, false, true, false},
        {"write, lz4, another call ending", {}, {"lz4"}, 60, false, false, true}, {"write, zstd, another call ending", {}, {"zstd"}, 60, false, false, true}};
    bool both = false;
    std::string twice;
    for(const Kind &k : kinds){
        CUdeviceptr out[2] = {0, 0}, block = 0;
        auto call = [&](){
            GpuZarrScratch lent;
            lent.base = (void*)(uintptr_t)block;
            lent.bytes = MB;
            GpuZarrScratch* const s = k.lent ? &lent : nullptr;
            if(!k.write.empty()){
                zarr z = array(k.write[0], "written");
                return gpuWriteZarr(z, (const void*)(uintptr_t)out[0], zero, shape, shape, {1, 128, 128*128}, 16, false, false, true, nullptr, s) ?
                       z.get_errString() : std::string();
            }
            std::vector<zarr> z;
            for(const char* n : k.read) z.emplace_back(dir+"/slots_"+n+".zarr");
            std::vector<GpuRegion> g(z.size());
            for(size_t i = 0; i < z.size(); i++){ g[i].array = &z[i]; g[i].out = (void*)(uintptr_t)out[i]; }
            std::string err;
            return gpuReadZarr(g, false, nullptr, 1, err, false, s) ? err.empty() ? std::string("?") : err : std::string();
        };
        // (the context, its slots with buffers too small for the parts, and f MiB free)
        auto fresh = [&](const int f){
            sd.reset();
            for(CUdeviceptr &o : out) a->cuMemAlloc(&o, bytes);
            a->cuMemAlloc(&block, MB);
            {
                const CUcontext c = memoryContext(a, (void*)(uintptr_t)out[0]);
                a->cuCtxPushCurrent(c);
                failing = &context(a, c);
                Slot &r = takeSlot(*failing);
                WriteSlot &w1 = takeWriteSlot(*failing), &w2 = takeWriteSlot(*failing);
                for(CUdeviceptr* p : {&r.comp, &r.dec, &r.work, &w1.din, &w1.unc, &w2.din, &w2.unc}) a->cuMemAlloc(p, 4096);
                r.compBytes = r.decBytes = r.workBytes = w1.dinBytes = w1.uncBytes = w2.dinBytes = w2.uncBytes = 4096;
                std::lock_guard<std::mutex> g(failing->m);
                r.busy = w1.busy = w2.busy = false;
                CUcontext was;
                a->cuCtxPopCurrent(&was);
            }
            sd.room((size_t)f*MB);
        };
        long calls = 0, timeouts = 0, beside = 0, stopped = 0;
        double longest = 0;
        std::string other, where, after;
        for(const int at : {1, 2, 3, 7}) for(int f = 1; f <= k.most && !(k.hook && at > 1) && !(k.beside && at != 2 && at != 3); f += at > 1 && !k.beside ? 2 : 1){
            fresh(f);
            const long b0 = sd.beside(), h0 = sd.pageable();
            if(k.hook) sd.hook(1, codecsFail);
            else sd.stallAt(at, k.beside ? otherEnds : nullptr);
            if(k.beside) failing->inFlight++;
            const auto t0 = std::chrono::steady_clock::now();
            const std::string e = call();
            const double took = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            sd.hook(0, nullptr);
            calls++;
            longest = std::max(longest, took);
            if(sd.beside() > b0){ beside++; where += " "+std::to_string(f)+(at > 1 ? "/"+std::to_string(at) : ""); }
            const bool timedOut = e.find("within CPPZARR_GPU_TIMEOUT (0.02 s)") != std::string::npos;
            timeouts += timedOut;
            const size_t said = e.find("within CPPZARR_GPU_TIMEOUT");
            if(twice.empty() && timedOut && e.find("within CPPZARR_GPU_TIMEOUT", said+1) != std::string::npos) twice = std::string(k.name)+": \""+e+"\"";
            both = both || e.find("2 of its 2 sets") != std::string::npos;
            // (one refused all it asks for may queue nothing, one may be done before the GPU stops, and a write whose smallest
            // part has no room copies its data to the host with no kernel)
            if(!timedOut && !(e.empty() && (k.hook || at > 1 || (!k.write.empty() && !k.lent && sd.pageable() > h0))) && e.find("ot enough GPU memory") == std::string::npos) other = std::to_string(f)+" MiB: \""+e.substr(0, 200)+"\"";
            if(timedOut && after.empty()){
                stopped++;
                const int aside = setAsideOnDevice(a, 0);
                const std::string e2 = call();
                sd.stall(0);
                sd.room((size_t)4096*MB);
                const int still = setAsideOnDevice(a, 0);
                const std::string e3 = call();
                if(aside != 1 || a->setAsideSlots.load() != 0 || still != 0 || e2.find(lostWorkText()) == std::string::npos || !e3.empty())
                    after = std::to_string(f)+" MiB: set aside "+std::to_string(aside)+", then "+std::to_string(still)+"; the next call \""+e2.substr(0, 80)+
                            "\"; and then \""+e3.substr(0, 120)+"\"";
            }
        }
        const std::string n = std::string(k.name)+", "+std::to_string(calls)+" calls: ";
        char t[32];
        std::snprintf(t, sizeof t, "%.2f", longest);
        check(!beside && other.empty() && timeouts > 0 && longest < 10, std::string(k.hook ? "W2 " : k.beside ? "W5 " : "W1 ")+n+std::to_string(beside)+" freed memory beside their work"+
              (beside ? " (at"+where.substr(0, 60)+" MiB free/launch)" : "")+", "+std::to_string(timeouts)+" timed out, the longest took "+t+" s"+(other.empty() ? "" : "; another end at "+other));
        check(stopped > 0 && after.empty(), "W3 "+std::string(k.name)+": after each of "+std::to_string(stopped)+" timeouts work is set aside, the next call says so, "
              "and calls work once it has ended"+(after.empty() ? "" : ": NO, at "+after));
        if(k.hook || k.beside) continue;
        const long n0 = sd.scarceEvents(0);
        int ended = 0, shorts = 0;
        std::string unsure;
        for(int f = 1; f <= k.most; f++){
            fresh(f);
            sd.scarceEvents(1);
            const std::string e = call();
            ended += e.empty();
            shorts += e.find("ot enough GPU memory") != std::string::npos;
            if(!e.empty() && e.find("ot enough GPU memory") == std::string::npos && unsure.empty()) unsure = std::to_string(f)+" MiB: \""+e.substr(0, 200)+"\"";
        }
        const long refused = sd.scarceEvents(0)-n0;
        check(ended > 0 && unsure.empty(), "W7 "+std::string(k.name)+", "+std::to_string(refused)+" events refused: "+std::to_string(ended)+
              " calls ended right, "+std::to_string(shorts)+" with the error for want of memory"+(unsure.empty() ? "" : ", BUT at "+unsure));
    }
    check(both, "W4 a write whose second part was refused beside its first set both of its slots aside");
    {
        sd.reset();
        sd.room((size_t)4096*MB);
        setenv("CPPZARR_GPU_TIMEOUT", "30", 1);
        // (chunks of whole pixels: 96 x 64 x 128 values, the first axis contiguous)
        const std::vector<uint64_t> end{384, 128, 128};
        std::vector<uint8_t> colors(3*1024), rgb(end[0]*end[1]*end[2]);
        for(auto &v : colors){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = (uint8_t)(x >> 24); }
        zarr z;
        z.set_fileName(dir+"/slots_rgb.zarr");
        z.set_dtype("|u1");
        z.set_shape(end);
        z.set_chunks({96, 64, 128});
        z.set_cname("zstd");
        z.set_clevel(9);
        z.write_zarray();
        z.set_chunkInfo(zero, end);
        for(size_t i = 0; i+3 <= rgb.size(); i += 3){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; std::memcpy(&rgb[i], &colors[3*((x >> 24)%1024)], 3); }
        std::string bad = parallelWriteZarr(z, rgb.data(), zero, end, end, 8, true, false) ? z.get_errString() : "";
        CUdeviceptr out = 0;
        a->cuMemAlloc(&out, rgb.size());
        long c0 = 0, m0 = 0, l0 = 0, c1 = 0, m1 = 0, l1 = 0;
        sd.work(&c0, &m0, &l0);
        const long short0 = l0;
        auto read = [&](const std::string &name, const uint64_t rows, GpuZarrScratch* s, const char* what){
            zarr y(name);
            std::vector<GpuRegion> g(1);
            g[0].array = &y;
            g[0].out = (void*)(uintptr_t)out;
            if(rows){ g[0].start = zero; g[0].end = {rows, 128, 128}; }
            std::string err;
            if(gpuReadZarr(g, false, nullptr, 1, err, false, s) && bad.empty()) bad = std::string(what)+": "+err;
            sd.work(&c1, &m1, &l1);
            const bool given = c1 != c0;
            if(l1 > l0 && bad.empty()) bad = std::string(what)+": less than its frames need";
            c0 = c1; l0 = l1;
            return given;
        };
        const std::string name = dir+"/slots_rgb.zarr";
        for(const char* part : {"0.5", "2", "64"}){
            setenv("CPPZARR_GPU_PART_MB", part, 1); setenv("CPPZARR_GPU_PART_MAX_MB", part, 1);
            gpuReleaseBuffers();
            read(name, 0, nullptr, "new buffers");
            gpuReleaseBuffers();
            read(name, 288, nullptr, "three quarters of it");
            read(name, 0, nullptr, "kept buffers");
            gpuReleaseBuffers();
            GpuZarrScratch own, lent;
            read(name, 0, &own, "the call's own buffers");
            CUdeviceptr block = 0;
            a->cuMemAlloc(&block, own.needed);
            lent.base = (void*)(uintptr_t)block;
            lent.bytes = own.needed;
            read(name, 0, &lent, "a lent block");
            // (needed: the buffers of the parts in flight, each rounded up to 4 KiB, and 4 KiB at each end to align the block in. With one
            // part they are all in it at once; of two, one can have ended before the other's place is taken)
            const uint64_t buffers = own.needed-2*4096;
            if((!lent.used || lent.used > buffers || (!std::strcmp(part, "64") && lent.used != buffers)) && bad.empty()) bad = "the lent block's use: "+std::to_string(lent.used)+" of "+std::to_string(own.needed);
            a->cuMemFree(block);
        }
        {
            // (two arrays in one call: their streams go to nvCOMP together, in one memory that must hold both)
            zarr y(name), y2(name);
            CUdeviceptr out2 = 0;
            a->cuMemAlloc(&out2, rgb.size());
            std::vector<GpuRegion> g(2);
            g[0].array = &y; g[1].array = &y2;
            g[0].out = (void*)(uintptr_t)out; g[1].out = (void*)(uintptr_t)out2;
            gpuReleaseBuffers();
            std::string err;
            const long c = c0;
            if(gpuReadZarr(g, false, nullptr, 1, err) && bad.empty()) bad = "two arrays in one call: "+err;
            sd.work(&c1, &m1, &l1);
            if(c1 != c+1 && bad.empty()) bad = "two arrays in one call: "+std::to_string(c1-c)+" calls of nvCOMP";
            if(l1 > l0 && bad.empty()) bad = "two arrays in one call: less than their frames need";
            c0 = c1; l0 = l1;
            a->cuMemFree(out2);
        }
        const long more = m1-m0, less = l1-short0;
        // (plain zstd chunks of 128 KiB in many stored blocks, above the limit of 16 times and 64 KiB and below it; and one of 100
        // bytes with a compressed block)
        // (second: another chunk of the array, beside the first)
        auto chunk = [&](const char* label, const std::string &size, const std::string &frame, const std::string &second = "", const std::string &shape = ""){
            const std::string to = dir+"/"+label;
            mkdir(to.c_str(), 0777);
            std::ofstream(to+"/.zarray") << "{\"zarr_format\": 2, \"shape\": "+(shape.empty() ? size : shape)+", \"chunks\": "+size+R"(, "dtype": "|u1", "compressor": {"id": "zstd", "level": 1}, )"
                                            R"("fill_value": 0, "order": "F", "filters": null, "dimension_separator": "."})";
            std::ofstream(to+"/0.0.0", std::ios::binary) << frame;
            if(!second.empty()) std::ofstream(to+"/0.0.1", std::ios::binary) << second;
            return read(to, 0, nullptr, label);
        };
        auto blocks = [&](const uint32_t n, const uint32_t size = 131072){
            std::string b("\x28\xB5\x2F\xFD\xA0", 5);
            b.append((const char*)&size, 4);
            for(uint64_t k = 0; k < n; k++){
                const uint64_t from = size*k/n, to = size*(k+1)/n;
                const uint32_t h = (uint32_t)((to-from) << 3) | (k+1 == n);
                b.append((const char*)&h, 3);
                b.append((const char*)&rgb[from], to-from);
            }
            return b;
        };
        const bool above = chunk("slots_above.zarr", "[32, 64, 64]", blocks(16384)), below = chunk("slots_below.zarr", "[32, 64, 64]", blocks(1000));
        const char hundred[] = "\050\265\057\375\040\144\045\001\000\322\101\005\011\340\351\377\057\033\123\014\030\007\143\307\102\050\053\227\053\007\131\131"
                               "\071\004\000\062\153\000\072\043\147\367\351\225\043";
        const bool tiny = chunk("slots_tiny.zarr", "[10, 10, 1]", std::string(hundred, sizeof(hundred)-1));
        // (and what zstd allows and the reader leaves to the host, also with CPPZARR_GPU_STRICT=1: two frames, a skippable frame in front or
        // behind, a dictionary of number 0)
        const std::string badBefore = bad;
        const std::string skip("\x50\x2A\x4D\x18\4\0\0\0skip", 12), one = blocks(4), half = blocks(4, 65536);
        std::string dictionary = one, others;
        dictionary[4] |= 1;
        dictionary.insert(5, 1, '\0');
        for(const char* strict : {"0", "1"}){
            setenv("CPPZARR_GPU_STRICT", strict, 1);
            if(!chunk("slots_one.zarr", "[32, 64, 64]", one)) others += " one frame did not go to nvCOMP;";
            for(const auto &v : std::vector<std::pair<const char*, std::string>>{{"slots_many.zarr", blocks(16384)}, {"slots_two.zarr", half+half}, {"slots_front.zarr", skip+one},
                                                                                {"slots_behind.zarr", one+skip}, {"slots_dictionary.zarr", dictionary}})
                if(chunk(v.first, "[32, 64, 64]", v.second)) others += std::string(" ")+v.first+" went to nvCOMP;";
            // (beside such a chunk, before or after it, another one of the same part still goes to nvCOMP)
            if(!chunk("slots_beside.zarr", "[32, 64, 64]", one, half+half, "[32, 64, 128]") || !chunk("slots_beside2.zarr", "[32, 64, 64]", blocks(16384), one, "[32, 64, 128]"))
                others += " one frame beside a chunk decoded on the CPU did not go to nvCOMP;";
        }
        unsetenv("CPPZARR_GPU_STRICT");
        check(others.empty() && bad == badBefore, "W8 chunks of several frames, with a skippable frame, a dictionary's number or too many blocks are decoded on the CPU, and only they, with CPPZARR_GPU_STRICT=1 too"+(others.empty() ? "" : ": NO,"+others)+(bad == badBefore ? "" : ": NO, "+bad));
        check(bad.empty() && more >= 15 && !less, "W8 nvCOMP's work memory is what the frames need in each of "+std::to_string(more)+" decompressions that need more than it asks for"+(bad.empty() ? "" : ": NO, "+bad));
        check(!above && below && tiny, std::string("W8 a chunk that would need more than 16 times its bytes and 64 KiB is decoded on the CPU")+(above ? ": NO" : "")+", one below that by nvCOMP"+(below ? "" : ": NO")+
              ", and a tiny one"+(tiny ? "" : ": NO"));
        // (what the reader sums up: for each chunk what its frames hold, then the chunks of a part. The same as all the frames in one
        // sum, however they are shared out: frames of many levels, of colors and of noise, some damaged)
        {
            typedef gpuslots_zstdwork::Work Work;
            std::vector<std::string> frames;
            for(const int level : {1, 3, 5, 7, 9}){
                zarr s(dir+"/slots_sums.zarr", {96, 64, 128}, 0, (uint64_t)level, "zstd", "blosc", 0, ".", "|u1", "0", {}, "F", {96, 64, 128}, 2, {0, 0, 0}, false, {1, 1, 1});
                s.write_zarray();
                s.set_chunkInfo(zero, {96, 64, 128});
                std::vector<uint8_t> v(rgb.begin(), rgb.begin()+96*64*128);
                for(size_t i = v.size()/8*(size_t)level/2; i < v.size(); i++){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; v[i] = (uint8_t)(x%(2+(i >> 12)%60)); }
                if(parallelWriteZarr(s, v.data(), zero, {96, 64, 128}, {96, 64, 128}, 8, false, false, false)) break;
                std::ifstream f(dir+"/slots_sums.zarr/0.0.0", std::ios::binary);
                const std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                uint32_t n[2] = {0, 1};
                if(c.size() > 32) std::memcpy(n, &c[4], 8);
                const size_t header = c.size() > 32 && c[0] >= 4 && (c[2] & 5) == 5 ? 32 : 16;   // (blosc2's own, or blosc 1's)
                for(uint32_t b = 0; b*(uint64_t)n[1] < n[0]; b++){
                    uint32_t from = 0, bytes = 0;
                    std::memcpy(&from, &c[header+4*b], 4);
                    std::memcpy(&bytes, &c[from], 4);
                    const uint32_t decoded = std::min(n[1], n[0]-b*n[1]);
                    if(bytes < decoded) frames.push_back(std::string((const char*)&decoded, 4)+c.substr(from+4, bytes));
                }
            }
            int wrong = 0, sums = 0, known = 0, unknown = 0;
            for(int round = 0; round < 200 && frames.size() > 8; round++){
                Work all, parts;
                const size_t n = 1+(size_t)(x%60);
                Work chunk;
                for(size_t k = 0; k < n; k++){
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    std::string f = frames[x%frames.size()];
                    if(round % 4 == 0 && (x >> 20)%n == 0) f[4] ^= 1;   // (no frame)
                    uint32_t decoded = 0;
                    std::memcpy(&decoded, f.data(), 4);
                    gpuslots_zstdwork::addFrame(all, (const uint8_t*)f.data()+4, f.size()-4, decoded);
                    gpuslots_zstdwork::addFrame(chunk, (const uint8_t*)f.data()+4, f.size()-4, decoded);
                    if((x >> 40)%4 == 0 || k+1 == n){ addWork(parts, chunk); chunk = Work(); }
                }
                auto of = [](const Work &w){
                    return std::vector<uint64_t>{w.known, w.frames, w.stored, w.decoded, w.blocks, w.sequenceBlocks, w.literalBlocks, w.copied, w.filled, w.literals, w.sequences,
                                                 w.mostLiterals, w.mostSequences, w.mostCopied, w.mostDecoded, w.mostBlocks};
                };
                sums++;
                wrong += of(all) != of(parts);
                (all.known ? known : unknown)++;
            }
            check(!wrong && known > 50 && unknown > 10, "W8 "+std::to_string(frames.size())+" frames, summed up by chunk and then over the chunks, "+std::to_string(sums)+" times ("+std::to_string(unknown)+" with one that is none): "+std::to_string(wrong)+" differ from one sum over all");
        }
        a->cuMemFree(out);
        // (the settings of the checks after these, as at the start)
        setenv("CPPZARR_GPU_TIMEOUT", "0.02", 1);
        for(const char* v : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB"}) setenv(v, "2", 1);
    }
    {
        // W11: blosc chunks with their blocks in another order in the file, and with a shorter last block: each compressed stream goes
        // to nvCOMP; with damaged starts none does (the stand-in decodes nothing: gputest looks at the values)
        sd.reset();
        sd.room((size_t)4096*MB);
        setenv("CPPZARR_GPU_TIMEOUT", "30", 1);
        for(const char* v : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB"}) setenv(v, "64", 1);
        const std::vector<uint64_t> end{100, 90, 170};
        std::vector<uint16_t> v(end[0]*end[1]*end[2]);
        for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)(700+(i*7)%1023*(i/20000%2)+((i/512)*(i/512))%5);
        CUdeviceptr out = 0;
        a->cuMemAlloc(&out, 2*v.size());
        std::string wrong, let, said, zlib;
        uint64_t x = 88172645463325252ull;
        int refusals = 0, taken = 0;
        for(const char* cname : {"zstd", "lz4", "zlib"}){
            const std::string to = dir+"/slots_blocks_"+cname+".zarr";
            zarr z(to, end, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", end, 2, {0, 0, 0}, false, {1, 1, 1});
            z.write_zarray();
            z.set_chunkInfo(zero, end);
            if(parallelWriteZarr(z, v.data(), zero, end, end, 16, false, false, false)){ wrong += " "+z.get_errString()+";"; continue; }
            bloscblocks::Bytes c;
            { std::ifstream f(to+"/0.0.0", std::ios::binary); c.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); }
            auto given = [&](const bloscblocks::Bytes &b){
                std::ofstream(to+"/0.0.0", std::ios::binary | std::ios::trunc).write((const char*)b.data(), (std::streamsize)b.size());
                bloscblocks::Counter counter(a);
                const size_t n0 = counter.n();
                zarr y(to);
                std::vector<GpuRegion> g(1);
                g[0].array = &y;
                g[0].out = (void*)(uintptr_t)out;
                said.clear();
                gpuReadZarr(g, false, nullptr, 1, said);
                return counter.n()-n0;
            };
            const size_t streams = bloscblocks::streams(c), n = bloscblocks::count(c);
            if(cname[1] == 'l'){
                // (zlib's stay on the CPU, which compares their checksums: sound, and with one byte changed in a stream that still
                // decodes to its size, to other values)
                size_t block = 0;
                const bloscblocks::Bytes hurt = bloscblocks::moved(changedZlib(c, block), bloscblocks::orders(n)[0].second);
                for(const auto &o : bloscblocks::orders(n)){
                    const size_t got = given(bloscblocks::moved(c, o.second));
                    if(got || !said.empty()) zlib += std::string(" sound, ")+o.first+": "+std::to_string(got)+" streams for nvCOMP "+said+";";
                }
                const size_t want = !(c[2] & 0x10) && c[3] > 1 ? 0 : streams, asWritten = given(c);
                if(asWritten != want || !said.empty()) zlib += " as written, a shorter last block: "+std::to_string(asWritten)+" of "+std::to_string(want)+" streams for nvCOMP "+said+";";
                const size_t changed = given(hurt);
                if(block >= n) zlib += " no byte found to change;";
                if(changed || said.empty() || said.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0) zlib += " a byte changed: "+std::to_string(changed)+" streams for nvCOMP, \""+said+"\";";
                continue;
            }
            auto whole = [&](const char* what, const bloscblocks::Bytes &b){
                const size_t got = given(b);
                if(got != streams || !streams || n < 4 || !(2*v.size() % bloscblocks::rd(c, 8))) wrong += std::string(" ")+cname+", "+what+": "+std::to_string(got)+" of "+std::to_string(streams)+";";
            };
            whole("as written", c);
            for(const auto &o : bloscblocks::orders(n)) whole(o.first, bloscblocks::moved(c, o.second));
            whole("with gaps", bloscblocks::moved(c, bloscblocks::orders(n)[0].second, 7));
            if(cname[0] == 'z'){
                // (a frame whose tree's weights have no end mark: the last byte of the first tree's description made 0)
                size_t trees = 0;
                const bloscblocks::Bytes b = bloscblocks::noEndMark(c, trees);
                if(!trees) let += " zstd, no tree found to change;";
                if((!(c[2] & 0x10) && c[3] > 1 && given(b)) || given(bloscblocks::moved(b, bloscblocks::orders(n)[0].second))) let += " zstd, a tree's weights without their end mark;";
            }
            for(const auto &d : bloscblocks::damaged(c)) if(given(d.second)) let += std::string(" ")+cname+", "+d.first+";";
            if(cname[0] == 'l'){
                // (one byte changed inside a compressed stream, the chunk in order, with its shorter last block, and backwards: what
                // the CPU refuses never goes to nvCOMP)
                const size_t h = bloscblocks::header(c), from = h+4*n;
                for(int t = 0; t < 120; t++){
                    bloscblocks::Bytes b = c;
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    const size_t block = (x >> 40)%n, begin = bloscblocks::rd(c, h+4*block);
                    size_t end2 = 0;
                    bloscblocks::streams(c, (long)block, &end2);
                    size_t at = begin+4+(x >> 8)%(end2-begin-4);
                    if(at < from) continue;
                    b[at] ^= (uint8_t)(1+(x >> 50)%255);
                    if(t % 2){
                        // (the sizes between the streams may be what was changed: such a chunk cannot be taken apart)
                        size_t was = 0, is = 0;
                        for(size_t k = 0, p = begin; k < (!(c[2] & 0x10) && (block+1 < n) ? (size_t)c[3] : 1); k++){ was += bloscblocks::rd(c, p); is += bloscblocks::rd(b, p); p += 4+bloscblocks::rd(c, p); }
                        if(was != is) continue;
                        b = bloscblocks::moved(b, bloscblocks::orders(n)[0].second);
                    }
                    const size_t got = given(b);
                    zarr y(to);
                    y.set_chunkInfo(zero, end);
                    std::vector<uint16_t> cpu(v.size());
                    const bool refused = parallelReadZarr(y, cpu.data(), zero, end, end, 16, true, false, false) != 0;
                    refusals += refused;
                    taken += !refused && got == streams;
                    if(refused && got) let += std::string(" ")+cname+", a byte changed that the CPU refuses;";
                }
            }
        }
        {
            // The coded weights of the trees of every frame that goes into lent memory are read to their end before nvCOMP gets it: a chunk that is one
            // frame, blosc ones with their blocks in order, whole and split into two streams, and with a shorter last block. Sound ones of four levels
            // all go to nvCOMP; with a byte of a tree changed, what zstd's own reader refuses goes to the CPU, once, which reports it in the words it has
            // for it without a GPU
            std::string no;
            int refused = 0, others = 0, own = 0, unused = 0, later = 0;
            const size_t bytes = 1 << 19;
            CUdeviceptr lent = 0;
            a->cuMemAlloc(&lent, 64*MB);
            // (a lender, asked in the middle of a read that is short of memory, gives this. A read that then fails is made again without it)
            struct Lends { CUdeviceptr at; int times = 0, backs = 0; uint64_t end = 99; } lends{lent};
            GpuZarrScratch::Lender l;
            l.arg = &lends;
            l.when = GpuZarrScratch::AskAlways;
            l.lend = [](void* p, const GpuZarrScratch::Need* n, GpuZarrScratch::Piece* to) -> uint64_t {
                Lends &me = *static_cast<Lends*>(p);
                for(uint64_t i = 0; i < n->count; i++) if(n->offers[i].pieces == 1 && n->offers[i].bytes <= 64*MB){
                    to[0].base = (void*)(uintptr_t)me.at;
                    to[0].bytes = n->offers[i].bytes;
                    me.times++;
                    return i+1;
                }
                return 0;
            };
            l.back = [](void* p, const uint64_t state, uint64_t){ sd.room(4096*MB); static_cast<Lends*>(p)->backs++; static_cast<Lends*>(p)->end = state; };
            std::vector<uint8_t> w(bytes);
            for(uint8_t &b : w){ int k = 0; while(k < 250 && (x ^= x << 13, x ^= x >> 7, x ^= x << 17, (x >> 16)%25)) k++; b = (uint8_t)k; }
            for(const int kind : {0, 1, 2, 3}) for(const int memory : {0, 1, 2}) for(const int level : {1, 3, 13, 19}){
                const std::string to = dir+"/slots_trees_"+std::to_string(kind)+".zarr", what = std::string(kind == 0 ? " one frame" : kind == 1 ? " whole blocks" : kind == 2 ? " split blocks" : " a shorter last block")+(memory == 0 ? "" : memory == 1 ? ", lent memory" : ", lent in the middle")+", level "+std::to_string(level);
                const std::vector<uint64_t> cube{64, 64, 64};
                zarr z(to, cube, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", cube, 2, {0, 0, 0}, false, {1, 1, 1});
                z.write_zarray();
                if(!kind) std::ofstream(to+"/.zarray", std::ios::trunc) << R"({"zarr_format": 2, "shape": [64, 64, 64], "chunks": [64, 64, 64], "dtype": "<u2", "compressor": {"id": "zstd", "level": 1}, "fill_value": 0, "order": "F", "filters": null})";
                // (at: where each frame starts)
                bloscblocks::Bytes c;
                std::vector<size_t> at;
                const size_t block = kind == 2 ? 1 << 18 : kind == 3 ? 127 << 10 : 1 << 17, each = kind == 0 ? bytes : kind == 2 ? block/2 : block, blocks = kind ? (bytes+block-1)/block : 0;
                if(kind){
                    c.resize(16+4*blocks);
                    c[0] = 2; c[1] = 1; c[2] = (uint8_t)(4 << 5 | (kind == 2 ? 0 : 0x10)); c[3] = 2;
                    bloscblocks::wr(c, 4, (uint32_t)bytes);
                    bloscblocks::wr(c, 8, (uint32_t)block);
                }
                for(size_t from = 0; from < bytes; from += each){
                    if(kind && from % block == 0) bloscblocks::wr(c, 16+4*(from/block), (uint32_t)c.size());
                    const size_t n = std::min(each, bytes-from);
                    std::vector<uint8_t> f(ZSTD_compressBound(n));
                    f.resize(ZSTD_compress(f.data(), f.size(), &w[from], n, level));
                    if(kind){ c.resize(c.size()+4); bloscblocks::wr(c, c.size()-4, (uint32_t)f.size()); }
                    at.push_back(c.size());
                    c.insert(c.end(), f.begin(), f.end());
                }
                if(kind) bloscblocks::wr(c, 12, (uint32_t)c.size());
                auto given = [&](const bloscblocks::Bytes &b){
                    std::ofstream(to+"/0.0.0", std::ios::binary | std::ios::trunc).write((const char*)b.data(), (std::streamsize)b.size());
                    bloscblocks::Counter counter(a);
                    const size_t n0 = counter.n();
                    zarr y(to);
                    std::vector<GpuRegion> g(1);
                    g[0].array = &y;
                    g[0].out = (void*)(uintptr_t)out;
                    said.clear();
                    GpuZarrScratch s;
                    if(memory == 1){ s.base = (void*)(uintptr_t)lent; s.bytes = 64*MB; }
                    if(memory == 2) s.lender = &l;
                    lends.times = lends.backs = 0;
                    // (the GPU is short of memory, and no buffer is kept, until the lent memory goes back: a read made again has room)
                    if(memory == 2){ gpuReleaseBuffers(); sd.room(MB); }
                    gpuReadZarr(g, false, nullptr, 1, said, false, memory ? &s : nullptr);
                    // (a tree whose table's description is refused, before the memory is asked for: nothing is left for the GPU to decode, and nobody is
                    // asked. One refused in it: it goes back unused)
                    const int asks = said.empty() ? 1 : std::min(lends.times, 1);
                    unused += memory == 2 && asks && !said.empty();
                    if((memory == 1 && !s.used && counter.n() > n0) || (memory == 2 && (lends.times != asks || lends.backs != asks || (asks && lends.end != (said.empty() ? GpuZarrScratch::Used : GpuZarrScratch::Unused)))))
                        no += what+": the lent memory not used as it should be ("+std::to_string(lends.times)+" loans, end "+std::to_string(lends.end)+");";
                    sd.room(4096*MB);
                    return counter.n()-n0;
                };
                const size_t sound = given(c);
                if(sound != at.size() || !said.empty()) no += what+": "+std::to_string(sound)+" of "+std::to_string(at.size())+" sound frames given "+said+";";
                size_t trees = 0;
                for(int t = 0; t < 30; t++){
                    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                    const size_t f = at[(x >> 40)%at.size()];
                    const std::vector<size_t> all = bloscblocks::treesOf(&c[f]);
                    if(all.empty()) continue;
                    const size_t which = (x >> 50)%all.size(), tree = all[which];
                    trees++;
                    later += which > 0;
                    bloscblocks::Bytes b = c;
                    b[f+tree+1+(x >> 8)%c[f+tree]] ^= (uint8_t)(1+(x >> 24)%255);
                    unsigned char weights[256];
                    unsigned ranks[16], symbols = 0, log = 0;
                    if(!ZSTD_isError(HUF_readStats(weights, sizeof(weights), ranks, &symbols, &log, &b[f+tree], 1+(size_t)b[f+tree]))){ others++; continue; }
                    const size_t got = given(b);
                    // (in the library's own memory only its table's description is looked at)
                    if(memory == 0 && got){ own++; continue; }
                    refused++;
                    zarr y(to);
                    y.set_chunkInfo({0, 0, 0}, cube);
                    std::vector<uint16_t> cpu(bytes/2);
                    const bool cpuToo = parallelReadZarr(y, cpu.data(), {0, 0, 0}, cube, cube, 16, true, false, false) != 0;
                    if(got || said.empty() || said.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0 || !cpuToo || said.find("0.0.0") == std::string::npos)
                        no += what+", a tree changed: "+std::to_string(got)+" frames given, \""+said+"\", the CPU alone \""+y.get_errString()+"\";";
                }
                if(trees < 15) no += what+": only "+std::to_string(trees)+" trees;";
            }
            check(no.empty() && refused >= 400 && own >= 150 && unused >= 200 && later >= 100, "W11 the coded weights of the Huffman trees of zstd frames that go into lent memory, given with the call or in its middle, are read to their end: sound frames are given to nvCOMP, "+std::to_string(refused)+" with a tree that zstd refuses are left to the CPU, which reports them ("+
                  std::to_string(others)+" changed ones are trees too; "+std::to_string(later)+" were not their frame's first; "+std::to_string(own)+" in own memory; "+std::to_string(unused)+" found in memory lent in the middle, which goes back unused)"+(no.empty() ? "" : ": NO,"+no.substr(0, 1500)));
            a->cuMemFree(lent);
        }
        // W12: 128 KiB, with zstd 1 MiB, behind each part's decoded bytes that nothing of the read's own is in, before nvCOMP's memory too: in the slots'
        // buffers, the read's own and lent memory, in one part and in several, two of them side by side in one block. With zstd as much in front of
        // them, from the start of their buffer or of the lent memory on
        {
            std::string less;
            long looked = 0;
            // (data that compress to about half: more stored bytes than one of the small parts holds)
            for(size_t i = 0; i < v.size(); i++){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; v[i] = (uint16_t)(700+(x >> 24)%200); }
            for(const char* cname : {"zstd", "lz4"}){
                const std::string to = dir+"/slots_spare_"+cname+".zarr";
                zarr z(to, {50, 45, 17}, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", end, 2, {0, 0, 0}, false, {1, 1, 1});
                z.write_zarray();
                z.set_chunkInfo(zero, end);
                if(parallelWriteZarr(z, v.data(), zero, end, end, 16, false, false, false)){ less += " "+z.get_errString()+";"; continue; }
                for(const char* mb : {"64", "0.02"}){
                    for(const char* p : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB"}) setenv(p, mb, 1);
                    GpuZarrScratch own, lent;
                    CUdeviceptr block = 0;
                    auto read = [&](const char* what, GpuZarrScratch* s, const bool several){
                        size_t least = 0, front = 0;
                        sd.spare(&least, &front);
                        zarr y(to);
                        std::vector<GpuRegion> g(1);
                        g[0].array = &y;
                        g[0].out = (void*)(uintptr_t)out;
                        std::string err;
                        const bool failed = gpuReadZarr(g, false, nullptr, 1, err, false, s);
                        const long n = sd.spare(&least, &front);
                        looked += n;
                        if(failed || n < (several ? 3 : 1) || least < size_t(cname[0] == 'z' ? 1024 : 128) << 10 || front < size_t(cname[0] == 'z' ? 1024 : 0) << 10) less += std::string(" ")+cname+", parts of "+mb+" MB, "+what+": "+(failed ? err : std::to_string(least)+" bytes behind, "+std::to_string(front)+" in front in "+std::to_string(n)+" decompressions")+";";
                    };
                    const bool several = mb[0] == '0';
                    gpuReleaseBuffers();
                    read("the read's own buffers", &own, several);
                    if(a->cuMemAlloc(&block, own.needed)){ less += " no block;"; continue; }
                    lent.base = (void*)(uintptr_t)block;
                    lent.bytes = own.needed;
                    read("lent memory", &lent, several);
                    if(!lent.used) less += " the lent memory was not used;";
                    a->cuMemFree(block);
                    gpuReleaseBuffers();
                    read("the slots' buffers", nullptr, several);
                }
            }
            for(const char* p : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB"}) setenv(p, "64", 1);
            check(less.empty(), "W12 at least 128 KiB, with zstd 1 MiB, behind the decoded bytes, and with zstd 1 MiB in front of them, of "+std::to_string(looked)+" decompressions"+(less.empty() ? "" : ": NO,"+less));
        }
        check(wrong.empty(), "W11 blosc chunks with their blocks in any order, and a shorter last one, go to nvCOMP whole"+(wrong.empty() ? "" : ": NO,"+wrong));
        check(let.empty() && refusals >= 10 && taken >= 10, "W11 blosc chunks with damaged starts of their blocks, and lz4's with a byte changed that the CPU refuses ("+std::to_string(refusals)+", "+std::to_string(taken)+" others for nvCOMP), are left to the CPU"+(let.empty() ? "" : ": NO,"+let));
        check(zlib.empty(), "W11 zlib's blosc chunks with their blocks in other orders are decoded on the CPU, and one with a changed byte is its error"+(zlib.empty() ? "" : ": NO,"+zlib));
        {
            // (snappy's, of lz4 chunks that say they are snappy's: the stand-in decodes nothing. In order, to nvCOMP; with the blocks moved, or
            // with a shorter last one, to the CPU)
            std::string snappy;
            for(const bool shorter : {false, true}){
                const std::string to = dir+"/slots_snappy.zarr";
                const std::vector<uint64_t> box{64, 64, shorter ? 90u : 128u};
                zarr z(to, box, 65536, 1, "lz4", "blosc", 1, ".", "<u2", "0", {}, "F", box, 2, {0, 0, 0}, false, {1, 1, 1});
                z.write_zarray();
                z.set_chunkInfo(zero, box);
                if(parallelWriteZarr(z, v.data(), zero, box, box, 16, false, false, false)){ snappy += " "+z.get_errString()+";"; continue; }
                std::string meta;
                { std::ifstream f(to+"/.zarray"); meta.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); }
                const size_t name = meta.find("lz4");
                if(name != std::string::npos) std::ofstream(to+"/.zarray", std::ios::trunc) << meta.replace(name, 3, "snappy");
                bloscblocks::Bytes c;
                { std::ifstream f(to+"/0.0.0", std::ios::binary); c.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()); }
                const size_t streams = bloscblocks::streams(c), n = bloscblocks::count(c);
                const bool last = bloscblocks::rd(c, 4) % bloscblocks::rd(c, 8) != 0;
                c[2] = (uint8_t)((c[2] & 0x1f) | 2 << 5);
                if(name == std::string::npos || !streams || n < 3 || last != shorter || (c[2] & 0x10) || c[3] != 2){ snappy += " not the chunk the check needs;"; continue; }
                for(const bool moved : {false, true}){
                    const bloscblocks::Bytes b = moved ? bloscblocks::moved(c, bloscblocks::orders(n)[0].second) : c;
                    std::ofstream(to+"/0.0.0", std::ios::binary | std::ios::trunc).write((const char*)b.data(), (std::streamsize)b.size());
                    bloscblocks::Counter counter(a);
                    const size_t n0 = counter.n(), want = moved || shorter ? 0 : streams;
                    zarr y(to);
                    std::vector<GpuRegion> g(1);
                    g[0].array = &y;
                    g[0].out = (void*)(uintptr_t)out;
                    std::string e;
                    gpuReadZarr(g, false, nullptr, 1, e);
                    if(counter.n()-n0 != want) snappy += std::string(moved ? " moved" : " in order")+(shorter ? ", a shorter last block" : "")+": "+std::to_string(counter.n()-n0)+" of "+std::to_string(want)+" "+e+";";
                }
            }
            check(snappy.empty(), "W11 snappy's blosc chunks go to nvCOMP with their blocks in order, and to the CPU moved or with a shorter last one"+(snappy.empty() ? "" : ": NO,"+snappy));
        }
        {
            // W13: a stream without data is the CPU's to judge (in blosc 0 bytes stand for zeros); one with a byte of it goes to nvCOMP
            using bloscblocks::Bytes;
            const std::string to = dir+"/slots_empty.zarr";
            const uint32_t size = 32*32*32*2;
            std::string bad;
            auto le = [](Bytes &b, const uint32_t x){ for(int k = 0; k < 4; k++) b.push_back((uint8_t)(x >> 8*k)); };
            // (blosc: one block, one stream)
            auto blosc = [&](const int comp, const Bytes &stream){
                Bytes b{2, 1, (uint8_t)(comp << 5 | 0x10), 2};
                for(const uint32_t x : {size, size, (uint32_t)(24+stream.size()), 20u, (uint32_t)stream.size()}) le(b, x);
                b.insert(b.end(), stream.begin(), stream.end());
                return b;
            };
            const Bytes nothing, none{0x78, 0x9c, 0, 0, 0, 1}, one{0x78, 0x9c, 3, 0, 0, 0, 1}, gz{0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0};
            Bytes gz1 = gz;
            gz1.insert(gz1.begin()+10, 3);
            const Bytes gz0 = gz1;
            for(int k = 0; k < 4; k++) gz1[gz1.size()-4+k] = (uint8_t)(size >> 8*k);     // (its last 4 bytes tell its size, which is compared first)
            const char *gzip = R"({"id": "gzip", "level": 1})", *deflate = R"({"id": "zlib", "level": 1})", *zstd = R"({"id": "zstd", "level": 1})", *inBlosc = R"({"id": "blosc", "cname": "lz4", "clevel": 1, "shuffle": 0, "blocksize": 0})";
            struct Empty { std::string what, compressor; Bytes b; size_t want; };
            for(const Empty &e : {Empty{"zlib codec", deflate, none, 0}, Empty{"zlib codec, a byte", deflate, one, 1}, Empty{"gzip codec", gzip, gz, 0}, Empty{"gzip codec, a byte", gzip, gz1, 1}, Empty{"gzip codec, a byte, another size told", gzip, gz0, 0},
                                  Empty{"zlib codec, an empty file", deflate, nothing, 0}, Empty{"gzip codec, an empty file", gzip, nothing, 0}, Empty{"zstd codec, an empty file", zstd, nothing, 0},
                                  Empty{"blosc zlib", inBlosc, blosc(3, none), 0}, Empty{"blosc zlib, a byte", inBlosc, blosc(3, one), 1}, Empty{"blosc zlib, 0 bytes", inBlosc, blosc(3, nothing), 0},
                                  Empty{"blosc lz4, 0 bytes", inBlosc, blosc(1, nothing), 0}, Empty{"blosc lz4, a byte", inBlosc, blosc(1, Bytes(1, 0)), 1}, Empty{"blosc zstd, 0 bytes", inBlosc, blosc(4, nothing), 0}}){
                std::filesystem::remove_all(to);
                std::filesystem::create_directories(to);
                std::ofstream(to+"/.zarray") << R"({"zarr_format": 2, "shape": [32, 32, 32], "chunks": [32, 32, 32], "dtype": "<u2", "order": "F", "fill_value": 0, "filters": null, "dimension_separator": ".", "compressor": )"
                                             << e.compressor << "}";
                std::ofstream(to+"/0.0.0", std::ios::binary).write((const char*)e.b.data(), (std::streamsize)e.b.size());
                bloscblocks::Counter counter(a);
                const size_t n0 = counter.n();
                std::string err;
                bool failed = true, cpuFails = true;
                try{
                    zarr y(to);
                    y.set_chunkInfo({0, 0, 0}, {32, 32, 32});
                    std::vector<uint16_t> cpu(size/2);
                    cpuFails = parallelReadZarr(y, cpu.data(), {0, 0, 0}, {32, 32, 32}, {32, 32, 32}, 16, true, false, false) != 0;
                    std::vector<GpuRegion> g(1);
                    g[0].array = &y;
                    g[0].out = (void*)(uintptr_t)out;
                    failed = gpuReadZarr(g, false, nullptr, 1, err) != 0;
                }
                catch(const std::string &x){ err = x; }
                const size_t got = counter.n()-n0;
                if(got != e.want || (!e.want && failed != cpuFails)) bad += " "+e.what+": "+std::to_string(got)+" of "+std::to_string(e.want)+" streams"+(failed ? ", "+err.substr(0, 80) : "")+(cpuFails ? ", an error on the CPU" : "")+";";
            }
            std::filesystem::remove_all(to);
            long all = 0;
            const long empty = sd.empty(&all);
            check(bad.empty() && !empty && all > 0, "W13 no stream of 0 bytes among the "+std::to_string(all)+" for nvCOMP"+(empty ? ": NO, "+std::to_string(empty) : "")+(bad.empty() ? "" : ": NO,"+bad));
        }
        {
            const std::string to = dir+"/slots_checked.zarr";
            std::string bad;
            for(const int kind : {0, 1, 2}) for(const int how : {0, 1, 2}){
                // (how 0: no checksum; 1: a checksum; 2: another one)
                checkedframes::write(to, kind, how > 0, how == 2);
                bloscblocks::Counter counter(a);
                const size_t n0 = counter.n();
                zarr y(to);
                std::vector<GpuRegion> g(1);
                g[0].array = &y;
                g[0].out = (void*)(uintptr_t)out;
                std::string err;
                const bool failed = gpuReadZarr(g, false, nullptr, 1, err) != 0;
                const size_t got = counter.n()-n0, want2 = how ? 0 : 2;
                if(got != want2 || failed != (how == 2) || (failed && err.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0))
                    bad += std::string(" ")+(kind == 0 ? "v2" : kind == 1 ? "v3" : "a v3 shard")+(how == 2 ? ", another checksum" : how ? ", a checksum" : "")+": "+std::to_string(got)+" of "+std::to_string(want2)+" streams for nvCOMP, "+(failed ? err : "no error")+";";
            }
            std::filesystem::remove_all(to);
            check(bad.empty(), "W14 zstd frames with a checksum of their content are decoded on the CPU, and one that does not match is its error"+(bad.empty() ? "" : ": NO,"+bad));
        }
        a->cuMemFree(out);
        setenv("CPPZARR_GPU_TIMEOUT", "0.02", 1);
        for(const char* p : {"CPPZARR_GPU_PART_MB", "CPPZARR_GPU_PART_MAX_MB"}) setenv(p, "2", 1);
    }
    {
        std::string bad;
        for(int r = 1; r < 1000 && bad.empty(); r++){
            const bool ends = r == 226 || r == 721 || r == 700 || r == 702 || r == 710 || (r > 713 && r < 720) || r == 810 || r == 911;
            for(const char* what : {"read", "write"}){
                const std::string t = unconfirmedText(what, r, "e");
                if(endsContext(r) != ends || (t.find("nothing in this process can use the GPU any more") != std::string::npos) != ends ||
                   (t.find("until that work ends") == std::string::npos) != ends || !saysWorkMayRun(t) || saysWorkMayRun(unconfirmedText(what, r, "e", false)) ||
                   (t.find("CPPZARR_NVCOMP=0") != std::string::npos) != (ends && what[0] == 'r')) bad = std::to_string(r)+": "+t;
            }
        }
        // (an error of PyTorch or CuPy: by its number, or by the driver's words for it)
        Api named;
        named.cuGetErrorString = +[](CUresult r, const char** s) -> CUresult {
            static char t[32];
            std::snprintf(t, sizeof t, "error %d of the driver", r);
            *s = t;
            return r == 911 ? 1 : 0;
        };
        for(int r = 1; r < 1000 && bad.empty(); r++){
            const std::string said = "CUDA error: error "+std::to_string(r)+" of the driver\nMore";
            if(std::string(endedText(&named, r, "")) != endedText(r) || std::string(endedText(&named, -1, said)) != endedText(r == 911 ? 1 : r)) bad = "by its words: "+std::to_string(r);
        }
        check(bad.empty(), "W9 the errors that end the CUDA context are told from the others"+(bad.empty() ? "" : ": NO, "+bad));
        setenv("CPPZARR_GPU_TIMEOUT", "30", 1);
        for(const char* what : {"read", "write"}) for(const int r : {719, 700}) for(const int at : {1, 2, 4}){
            const bool reads = what[0] == 'r';
            sd.reset();
            sd.room((size_t)4096*MB);
            CUdeviceptr out = 0;
            a->cuMemAlloc(&out, bytes);
            auto call = [&](const bool reads){
                std::string err;
                if(!reads){
                    zarr z = array("zstd", "written");
                    return gpuWriteZarr(z, (const void*)(uintptr_t)out, zero, shape, shape, {1, 128, 128*128}, 16, false, false, true, nullptr) ? z.get_errString() : std::string();
                }
                zarr z(dir+"/slots_zstd.zarr");
                std::vector<GpuRegion> g(1);
                g[0].array = &z;
                g[0].out = (void*)(uintptr_t)out;
                return gpuReadZarr(g, false, nullptr, 1, err, false) ? err.empty() ? std::string("?") : err : std::string();
            };
            endsWith = r;
            sd.stallAt(at, contextEnds);
            const std::string e = call(reads), second = call(true), third = call(false);
            const std::string words = "(after this error nothing in this process can use the GPU any more: start a new process)";
            // (the first kernel, for a write the second too, runs before the call has queued work of its own on the caller's memory)
            const bool queued = at > (reads ? 1 : 2);
            const bool ok = e.find(std::string(CPPZARR_GPU_ERROR_PREFIX "this ")+what+" ended with a CUDA error (a stand-in error) after which nothing in this process can use the GPU any more, "
                                   "PyTorch, CuPy and MATLAB included; what they hold in GPU memory is lost. Start a new process. The cause can be ") == 0 && saysWorkMayRun(e) == queued && (e.find("it had queued no GPU work") == std::string::npos) == queued &&
                            e.find("until that work ends") == std::string::npos && e.find("ended with a CUDA error", 60) == std::string::npos &&
                            (e.find("read the file in a new process on the CPU, or with CPPZARR_NVCOMP=0 (its work may still write into out).") != std::string::npos) == (reads && queued);
            bool later = e.find(words) == std::string::npos;    // (the first says it at length)
            for(const std::string &t : {second, third}) later = later && t.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0 && t.find(words) != std::string::npos && !saysWorkMayRun(t);
            check(ok && later, std::string("W9 a ")+what+" whose kernel "+std::to_string(at)+" ends the context ("+std::to_string(r)+") says so: \""+e+"\"; a read after it: \""+second+"\", a write: \""+third+"\"");
        }
        setenv("CPPZARR_GPU_TIMEOUT", "0.02", 1);
        sd.reset();
    }
    check(twice.empty(), "W6 an error of a timeout says so once"+(twice.empty() ? std::string() : ": NO, "+twice));
    sd.reset();
    std::printf("%d of %d checks of whole calls passed\n", total-failures, total);
    return failures ? 1 : 0;
}
#endif
}  // namespace

#ifdef __linux__
// W10 (gpuSlotTest --builds): nvCOMP's work memory for a read of high-level zstd: what its frames need where nvCOMP's version and
// build are both known; the careful size, 1.5 times the newest version's, for another build of a known version, one without
// a build id, and another version. Each in a process of its own, as nvCOMP is loaded once in one
int builds(const char* known, const char* other, const char* none, const std::string &dir){
    unsetenv("CPPZARR_NVCOMP");     // (the stand-in is loaded also where the tests run without nvCOMP)
    const std::vector<uint64_t> shape{256, 128, 128}, zero{0, 0, 0};
    {
        // (random colors of three bytes each, 1,024 of them: zstd makes many short sequences of them)
        std::vector<uint8_t> v(shape[0]*shape[1]*shape[2]), colors(3*1024);
        uint32_t x = 7;
        auto next = [&](){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
        for(auto &c : colors) c = (uint8_t)(next() >> 24);
        for(size_t i = 0; i+3 <= v.size(); i += 3) std::memcpy(&v[i], &colors[3*(next()%1024)], 3);
        zarr z;
        z.set_fileName(dir+"/slots_builds.zarr");
        z.set_dtype("|u1");
        z.set_shape(shape);
        z.set_chunks({128, 128, 128});
        z.set_cname("zstd");
        z.set_clevel(9);
        z.write_zarray();
        z.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(z, v.data(), zero, shape, shape, 8, true, false)){ std::printf("FAIL  %s\n", z.get_errString().c_str()); return 1; }
    }
    int failed = 0;
    struct Case { const char* what; const char* lib; const char* version; bool exact; };
    for(const Case &k : {Case{"a known build", known, "6100", true}, Case{"another build of a known version", other, "6100", false},
                         Case{"a build without an id", none, "6100", false}, Case{"another version", known, "6200", false}}){
        std::fflush(stdout);
        const pid_t child = fork();
        if(!child){
            setenv("CPPZARR_NVCOMP_LIBRARY", k.lib, 1);
            setenv("STANDIN_NVCOMP_VERSION", k.version, 1);
            void* lib = dlopen(k.lib, RTLD_NOW | RTLD_LOCAL);
            void (*last)(uint64_t*) = lib ? reinterpret_cast<void (*)(uint64_t*)>(dlsym(lib, "standinWorkLast")) : nullptr;
            const Api* a = last ? api(nullptr) : nullptr;
            if(!a || (void*)a->cuInit != dlsym(lib, "cuInit")){ std::printf("FAIL  W10 %s: the stand-in was not loaded\n", k.what); std::fflush(stdout); _exit(1); }
            CUdeviceptr out = 0, block = 0;
            void* ctx = nullptr;
            a->cuDevicePrimaryCtxRetain((CUcontext*)&ctx, 0);
            a->cuMemAlloc(&out, shape[0]*shape[1]*shape[2]);
            zarr z(dir+"/slots_builds.zarr");
            std::string err;
            GpuZarrScratch own, lent;
            // (in memory lent to the bytes needed nvCOMP gets no more than its size, but for the rounding to 4 KiB)
            auto read = [&](GpuZarrScratch &s){
                std::vector<GpuRegion> g(1);
                g[0].array = &z;
                g[0].out = (void*)(uintptr_t)out;
                return gpuReadZarr(g, false, nullptr, 1, err, false, &s);
            };
            bool ok = !read(own) && !a->cuMemAlloc(&block, own.needed);
            lent.base = (void*)(uintptr_t)block;
            lent.bytes = own.needed;
            ok = ok && !read(lent) && lent.used;
            uint64_t v[4] = {0, 0, 0, 0};
            last(v);
            const uint64_t want = std::max(v[1], k.exact ? v[2] : v[3]);
            ok = ok && v[2] > v[1] && v[3] > v[2] && v[0] >= want && v[0] < want+4096;
            std::printf("%s  W10 %s: %llu bytes for nvCOMP, where its size call says %llu, the frames need %llu and the careful size is %llu%s%s\n", ok ? "ok  " : "FAIL",
                        k.what, (unsigned long long)v[0], (unsigned long long)v[1], (unsigned long long)v[2], (unsigned long long)v[3], err.empty() ? "" : ": ", err.c_str());
            std::fflush(stdout);
            _exit(!ok);
        }
        int st = 1;
        if(child < 0 || waitpid(child, &st, 0) != child || st){
            failed++;
            if(!WIFEXITED(st)) std::printf("FAIL  W10 %s: its process ended with signal %d\n", k.what, WTERMSIG(st));
        }
    }
    std::printf("%d of 4 checks of nvCOMP's versions and builds passed\n", 4-failed);
    return failed ? 1 : 0;
}

// P1 (gpuSlotTest --profile): a read and a write print their lines on stderr with CPPZARR_GPU_PROFILE=1, and nothing where it is
// unset, empty or 0. Each in a process of its own, as it is read once in one
int profiles(const std::string &driver, const std::string &dir){
    const std::vector<uint64_t> shape{32, 32, 32}, zero{0, 0, 0};
    const std::string file = dir+"/slots_profile.zarr", said = dir+"/slots_profile.txt";
    {
        std::vector<uint16_t> v(32*32*32, 7);
        zarr z;
        z.set_fileName(file);
        z.set_shape(shape);
        z.set_chunks({16, 16, 16});
        z.set_cname("none");
        z.write_zarray();
        z.set_chunkInfo(zero, shape);
        if(parallelWriteZarr(z, v.data(), zero, shape, shape, 16, true, false)){ std::printf("FAIL  %s\n", z.get_errString().c_str()); return 1; }
    }
    int failed = 0;
    for(const char* value : {(const char*)nullptr, "", "0", "1"}){
        const std::string what = value ? "CPPZARR_GPU_PROFILE=\""+std::string(value)+"\"" : "CPPZARR_GPU_PROFILE unset";
        std::fflush(stdout);
        const pid_t child = fork();
        if(!child){
            if(value) setenv("CPPZARR_GPU_PROFILE", value, 1);
            else unsetenv("CPPZARR_GPU_PROFILE");
            setenv("CPPZARR_NVCOMP_LIBRARY", driver.c_str(), 1);
            void* lib = dlopen(driver.c_str(), RTLD_NOW | RTLD_LOCAL);
            const Api* a = lib ? api(nullptr) : nullptr;
            if(!a || (void*)a->cuInit != dlsym(lib, "cuInit")){ std::printf("FAIL  P1 %s: the stand-in was not loaded\n", what.c_str()); std::fflush(stdout); _exit(1); }
            if(!freopen(said.c_str(), "w", stderr)) _exit(1);
            CUdeviceptr mem = 0;
            void* ctx = nullptr;
            a->cuDevicePrimaryCtxRetain((CUcontext*)&ctx, 0);
            a->cuMemAlloc(&mem, 32*32*32*2);
            zarr z(file);
            std::string err;
            std::vector<GpuRegion> g(1);
            g[0].array = &z;
            g[0].out = (void*)(uintptr_t)mem;
            const bool read = !gpuReadZarr(g, false, nullptr, 1, err);
            z.set_chunkInfo(zero, shape);
            const bool wrote = !gpuWriteZarr(z, (const void*)(uintptr_t)mem, zero, shape, shape, {1, 32, 32*32}, 16, true, false, false);
            std::fflush(stderr);
            std::ifstream in(said);
            const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const bool on = value && std::string(value) == "1";
            const bool ok = read && wrote && (text.find("cppzarr GPU read: ") != std::string::npos) == on &&
                            (text.find("cppzarr GPU write: ") != std::string::npos) == on && (on || text.empty());
            std::printf("%s  P1 %s: a read and a write %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), text.empty() ? "print nothing" : "print their times",
                        read ? "" : (", the read failed: "+err).c_str(), wrote ? "" : (", the write failed: "+z.get_errString()).c_str());
            std::fflush(stdout);
            _exit(!ok);
        }
        int st = 1;
        if(child < 0 || waitpid(child, &st, 0) != child || st){
            failed++;
            if(!WIFEXITED(st)) std::printf("FAIL  P1 %s: its process ended with signal %d\n", what.c_str(), WTERMSIG(st));
        }
    }
    std::printf("%d of 4 checks of CPPZARR_GPU_PROFILE passed\n", 4-failed);
    return failed ? 1 : 0;
}
#endif

static void zstdTrees(){
    // (t: the tree's description, its first byte the number of the others)
    auto zstd = [](const std::vector<uint8_t> &t){
        unsigned char weights[256];
        unsigned ranks[16], symbols = 0, log = 0;
        return !ZSTD_isError(HUF_readStats(weights, sizeof(weights), ranks, &symbols, &log, t.data(), t.size()));
    };
    // (in memory of just its size, so that a read past it can be seen by a checker)
    auto ours = [](const std::vector<uint8_t> &t){ return gpuslots_zstdcheck::fseWeightsOk(t.data()+1, t.size()-1); };
    uint64_t x = 88172645463325252ull;
    auto next = [&](){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x >> 16; };
    int trees = 0, sound = 0, n = 0, taken = 0, less = 0, more = 0;
    for(const int kind : {5, 6, 8, 10, 14, 24, 40}){
        // (bytes of a falling frequency, the more of them the larger kind is)
        std::vector<uint8_t> v(100000), f(ZSTD_compressBound(v.size()));
        for(uint8_t &b : v){ int k = 0; while(k < 250 && next()%(uint64_t)(kind+1)) k++; b = (uint8_t)k; }
        f.resize(ZSTD_compress(f.data(), f.size(), v.data(), v.size(), 1));
        const size_t at = bloscblocks::treeOf(f.data());
        if(!at) continue;
        const std::vector<uint8_t> tree(f.begin()+(long)at, f.begin()+(long)at+1+f[at]);
        trees++;
        sound += zstd(tree) && ours(tree);
        auto both = [&](const std::vector<uint8_t> &t){
            const bool z = zstd(t), o = ours(t);
            n++;
            taken += z;
            less += z && !o;
            more += o && !z;
        };
        for(size_t k = 1; k < tree.size(); k++){ std::vector<uint8_t> t(tree.begin(), tree.begin()+(long)k); t[0] = (uint8_t)(k-1); both(t); }
        for(int i = 0; i < 20000; i++){
            std::vector<uint8_t> t = tree;
            for(int k = 1+i%3; k > 0; k--) t[1+next()%(t.size()-1)] ^= (uint8_t)(1+next()%255);
            both(t);
        }
    }
    check(trees >= 5 && sound == trees && taken >= 300 && n-taken >= 1000 && !more && less <= taken/100, "H1 zstd's Huffman trees: "+std::to_string(sound)+" of "+std::to_string(trees)+
          " taken; of "+std::to_string(n)+" cut short or changed, "+std::to_string(taken)+" of them sound for zstd, "+std::to_string(less)+" refused that zstd takes, "+std::to_string(more)+" taken that it refuses");
}

static void zstdOffsets(){
    bool ok = true;
    for(const uint64_t size : {(uint64_t)0, (uint64_t)1, (uint64_t)1 << 40}) for(const int code : {0, 1}) ok = ok && !gpuslots_zstdcheck::offsetTooLarge(code, size);
    for(int code = 2; code < 32; code++){
        const uint64_t least = ((uint64_t)1 << code)-3;
        ok = ok && !gpuslots_zstdcheck::offsetTooLarge(code, least) && gpuslots_zstdcheck::offsetTooLarge(code, least-1) && !gpuslots_zstdcheck::offsetTooLarge(code, least+1);
    }
    check(ok, "H2 zstd's offset codes: refused where the least offset they name is larger than the frame, not at its size");
}

static void zstdPlaces(){
    gpuslots_zstdcheck::Reach a;
    bool ok = a.front == 8 && !a.most;
    a.offset(10);
    a.bytes(5000);
    ok = ok && a.front == 2044 && a.staysIn(2044, 7044) && !a.staysIn(2043, 7043) && !a.staysIn(2044, 7043) && a.staysIn(3000, 8000) && !a.staysIn(8001, 8000);
    a.offset(1);
    a.offset(9);
    ok = ok && a.front == 2044;
    a.bytes(~(uint64_t)0);
    ok = ok && !a.staysIn(2044, ~(uint64_t)0) && a.past(2044, 5000) == ~(uint64_t)0;
    // (a block that can name the last offset less 1, by offset code 1 and a literal length of 0: its frame's place decides, as with any other, and a byte more a sequence is reckoned)
    int told = 0;
    for(const uint64_t offs : {1, 2, 3, 4, 5, 6, 7}) for(const uint64_t lits : {1, 2, 3, 4}) for(const uint64_t read : {(uint64_t)0, (uint64_t)1, (uint64_t)2, (uint64_t)12}){
        gpuslots_zstdcheck::SeqTables t;
        t.literals.names(gpuslots_zstdcheck::Literals, lits);
        t.offsets.names(gpuslots_zstdcheck::Offsets, offs);
        t.matches.names(gpuslots_zstdcheck::Matches, 1);
        gpuslots_zstdcheck::Reach b;
        b.block(9, 1, t, read);
        const bool can = ((read ? read : offs) & 2) && (lits & 1);
        told += can;
        const uint64_t most = 9+3+can;
        ok = ok && b.most == most && b.staysIn(1 << 20, (1 << 20)+most) && !b.staysIn(1 << 20, (1 << 20)+most-1);
    }
    ok = ok && told == 7*2+4*2;
    // (a table that `names` was not called for, or whose bytes were set again since: followed wherever it lies, whatever its caller made of the others)
    int marked = 0;
    for(int missing = 0; missing < 8; missing++) for(const bool again : {false, true}) for(const uint64_t read : {(uint64_t)0, (uint64_t)4}){
        gpuslots_zstdcheck::SeqTables t;
        gpuslots_zstdcheck::SeqTable* const three[3] = {&t.literals, &t.offsets, &t.matches};
        for(int k = 0; k < 3; k++){
            const bool none = missing >> k & 1;
            if(!none || again) three[k]->names((gpuslots_zstdcheck::SeqKind)k, 4);
            if(none && again) three[k]->set(gpuslots_zstdcheck::SeqTable::OneCode, nullptr, 0);
            if(none){ three[k]->highest = 2; three[k]->longest = 5; }
        }
        gpuslots_zstdcheck::Reach b;
        b.block(9, 1, t, read);
        marked += !b.staysIn(1 << 20, 2 << 20);
        ok = ok && b.staysIn(1 << 20, 2 << 20) == !missing && b.sequences == 1 && b.past(1 << 20, 2 << 20) == (missing ? ~(uint64_t)0 : 0);
        gpuslots_zstdcheck::Reach c;
        c.block(9, 0, t, read);
        ok = ok && c.staysIn(1 << 20, 2 << 20);                    // (no sequences: no table is asked)
    }
    ok = ok && marked == 7*4;
    // (the longest length of each code: the next one's shortest less 1, reckoned here from the bits that follow the codes, RFC 8878 3.1.1.3.2.1.1)
    static const int litBits[] = {1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, matchBits[] = {1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    uint64_t lit = 0;
    for(int k = 0; k < 36; k++){
        lit += k < 17 ? k > 0 : 0;
        if(k > 16) lit += (uint64_t)1 << litBits[k-17];
        const uint64_t longestLit = lit+(k < 16 ? 0 : ((uint64_t)1 << litBits[k-16])-1);
        uint64_t match = 3;
        for(int j = 0; j < 53; j++){
            match += j < 33 ? j > 0 : 0;
            if(j > 32) match += (uint64_t)1 << matchBits[j-33];
            const uint64_t longestMatch = match+(j < 32 ? 0 : ((uint64_t)1 << matchBits[j-32])-1);
            gpuslots_zstdcheck::SeqTables t;
            t.literals.names(gpuslots_zstdcheck::Literals, (uint64_t)1 << k);
            t.offsets.names(gpuslots_zstdcheck::Offsets, 4);
            t.matches.names(gpuslots_zstdcheck::Matches, (uint64_t)1 << j | 1);
            gpuslots_zstdcheck::Reach b;
            b.block(50, 7, t, 0);
            const uint64_t most = std::max((uint64_t)50, 7*longestLit)+7*longestMatch;
            ok = ok && b.most == most && b.staysIn(8, 8+most) && !b.staysIn(8, 7+most);
        }
    }
    check(ok, "H4 what a zstd frame's headers allow, beside its place in the decode buffer: followed from one byte too many on, in front and behind, and wherever a block has a table whose codes are not known ("+std::to_string(marked)+" of 28)");
    a = gpuslots_zstdcheck::Reach();
    a.bytes(5000);
    a.offset(10);
    check(a.past(2044, 7044) == 0 && a.past(2044, 7043) == 1 && a.past(0, 100) == 4900 && a.past(8001, 8000) == 5001 && a.before(2043) == 1 && a.before(2044) == 0 && a.before(0) == 2044, "H4 how far a frame can go around its place");
    a = gpuslots_zstdcheck::Reach();
    gpuslots_zstdcheck::SeqTables t;
    t.offsets.codes = 4;
    a.block(10, 1000, t, 0);
    a.block(10, 0, t, 0);
    a.block(10, 24, t, 0);
    check(a.followNs() == 8*1024+1300*2, "H4 what following a frame takes, reckoned from its headers: "+std::to_string(a.followNs())+" ns");
    {
        Ctx c;
        std::vector<int64_t> at{c.roomAtNs};
        for(const bool made : {false, false, false, false, false, false, false, false, true}){ c.followedNs = 5; roomAsked(c, made); at.push_back(c.followedNs ? -1 : (int64_t)c.roomAtNs); }
        const int64_t ms = 1000000;
        check(at == std::vector<int64_t>{6*ms, 12*ms, 24*ms, 48*ms, 96*ms, 192*ms, 384*ms, 384*ms, 384*ms, 384*ms}, "H4 when room behind the decoded blocks is asked for: after 6 ms, twice as many each time it is not had or let go for want of memory");
        const int64_t late = FollowAloneNs;
        check(followedIn(80*ms, 10, 8) == 10*ms+late && followedIn(80*ms, 2, 8) == 40*ms+late && followedIn(80*ms, 10, 1) == 80*ms && followedIn(80*ms, 1, 8) == 80*ms && followedIn(80*ms, 0, 8) == 80*ms && followedIn(80*ms, 3, 0) == 80*ms,
              "H4 the time that passes while frames are followed: shared by the threads, one a frame at most, the first alone until the others are awake");
        check(followedIn(80, 10, 8) == 80 && followedIn(late, 10, 8) == late && followedIn(late*8/7, 10, 8) == late*8/7 && followedIn(ms, 10, 8) == ms/8+late, "H4 which no thread shares where the first is done by then");
    }
    // Room behind the decoded blocks: the shortest that serves, its block at most a quarter of the buffers with it
    const uint64_t all = ~(uint64_t)0, MB = (uint64_t)1 << 20;
    const auto is = [](const RoomShape &s, const uint64_t front, const uint64_t behind){ return s.front == front && s.behind == behind; };
    check(is(roomShape(0, 0, all, all), 0, 0) && is(roomShape(8, 256*MB, all, all), 16*MB, 256*MB) && is(roomShape(8, 256*MB+1, all, all), 64*MB, 1024*MB) && is(roomShape(16*MB+1, 0, all, all), 64*MB, 1024*MB) &&
          is(roomShape(8, 2048*MB, all, all), 64*MB, 2048*MB) && is(roomShape(8, 2048*MB+1, all, all), 0, 0) && is(roomShape(64*MB+1, 0, all, all), 0, 0) &&
          is(roomShape(8, 1, 255*MB, all), 0, 0) && is(roomShape(8, 1, 256*MB, all), 16*MB, 256*MB) && is(roomShape(8, 300*MB, 1023*MB, all), 16*MB, 512*MB) && is(roomShape(8, 513*MB, 1023*MB, all), 0, 0), "H4 the room for what frames allow: 256 MiB, 1 GiB, 2 GiB or none");
    const auto fits = [&](const uint64_t behind, const uint64_t holds){ const RoomShape s = roomShape(8, behind, all, holds); return roomFits(s, holds); };
    check(is(roomShape(8, 1, all, 48*MB), 16*MB, 256*MB) && fits(1, 48*MB) && is(roomShape(8, 1, all, 48*MB-1), 16*MB, 256*MB) && !fits(1, 48*MB-1) && is(roomShape(8, 300*MB, all, 192*MB), 64*MB, 1024*MB) && fits(300*MB, 192*MB) &&
          is(roomShape(8, 300*MB, all, 192*MB-1), 16*MB, 512*MB) && fits(300*MB, 192*MB-1) && !fits(300*MB, 48*MB-1) && is(roomShape(8, 512*MB+1, all, 192*MB-1), 16*MB, 1024*MB) && fits(512*MB+1, 48*MB) && is(roomShape(8, 1024*MB+1, all, 192*MB-1), 0, 0) && is(roomShape(16*MB+1, 0, all, 192*MB-1), 0, 0) &&
          is(roomShape(8, 300*MB, 511*MB, MB), 0, 0) && roomNeeds(false, RoomShape(16*MB, 256*MB, 16), 16*MB, 50*MB, 7*MB) == 214*MB && roomNeeds(false, RoomShape(16*MB, 256*MB, 16), 0, 50*MB, 7*MB) == 150*MB &&
          roomNeeds(true, RoomShape(16*MB, 256*MB, 16), 16*MB, 50*MB, 7*MB) == 135*MB && roomNeeds(true, RoomShape(16*MB, 256*MB, 16), 0, 50*MB, 7*MB) == 135*MB,
          "H4 its memory: at most a quarter of what the part's buffers hold with it, or 16 MiB; and how much is free where it is made");
    const RoomShape least = roomLeast(1);
    const auto times = [](const uint64_t behind){ const RoomShape s = roomLeast(behind); return s.front == 4*MB && s.behind == s.pieces*4*MB ? (long)s.pieces : -1L; };
    check(times(0) == 32 && times(128*MB) == 32 && times(128*MB+1) == 64 && times(256*MB) == 64 && times(256*MB+1) == 128 && times(1024*MB) == 128 && times(all) == 128, "H4 how long that is: 128 MiB, 256 or 512");
    check(is(least, 4*MB, 128*MB) && least.behind/least.pieces == 4*MB && roomNeeds(true, least, 4*MB, 50*MB, 7*MB) == 39*MB && roomNeeds(true, least, 0, 50*MB, 7*MB) == 39*MB, "H4 the room where less than that is free: 128 MiB from a block of 4 MiB");
    // What a read's later parts may still ask for: by turns in the other slot and in the part's own
    {
        const uint64_t none = ~(uint64_t)0;
        const auto sized = [](const uint64_t kind, const uint64_t chunks, const uint64_t stored){ PartSize p; p.kind = kind; p.chunks = chunks; p.stored = stored; return p; };
        const PartSize part = sized(5, 100, 1000), half = sized(5, 50, 500), dense = sized(5, 100, 2000), other = sized(6, 100, 1000);
        const size_t need[4] = {40*MB, 64*MB, 8*MB, 200*MB};
        const uint64_t whole = (46+72+10+226)*MB;
        const auto holds = [&](const std::initializer_list<uint64_t> bytes, const std::initializer_list<PartSize> parts){
            SlotHolds s;
            std::copy(bytes.begin(), bytes.end(), s.bytes);
            for(const PartSize &p : parts) s.served.add(p, s.bytes);
            return s;
        };
        const SlotHolds empty, served = holds({40*MB, 64*MB, 8*MB, 200*MB}, {part});
        const auto later = [&](const std::vector<PartSize> &l, const SlotHolds &o, const SlotHolds &m){ return laterNeeds(part, need, l, o, m); };
        const auto with = [&](SlotHolds s, const int k, const uint64_t bytes){ s.bytes[k] = bytes; return s; };
        const auto serves = [](const SlotHolds &s, const PartSize &p){ return s.served.serves(p, s.bytes); };
        check(serves(served, part) && serves(served, half) && !serves(served, dense) && !serves(served, other) && !serves(served, sized(5, 101, 1)) && !serves(empty, PartSize()) &&
              !serves(empty, part) && serves(with(served, 3, 201*MB), part) && !serves(with(served, 0, 39*MB), part) && !serves(with(served, 3, 0), part),
              "H4 what a slot's buffers serve: a part no larger than another that they served, of its kind, while none is smaller than then");
        check(!later({}, empty, empty) && later({part}, empty, empty) == whole && later({half}, empty, served) == (24+36+6+114)*MB && later({dense}, empty, served) == (90+144+18+450)*MB && later({sized(5, 200, 1000)}, empty, served) == (90+144+18+450)*MB && later({sized(5, 1, 1)}, empty, served) == (2+2+2+4)*MB,
              "H4 what a read's later part may need beside this one: by its size, an eighth more, in whole pages");
        check(!later({part}, served, empty) && !later({half}, served, empty) && later({part}, with(served, 1, 63*MB), empty) == whole && later({part}, with(served, 1, 72*MB), empty) == 0, "H4 nothing where its slot's buffers served such a part");
        const SlotHolds larger = holds({45*MB, 72*MB, 9*MB, 225*MB}, {half});
        check(!later({part}, larger, empty) && later({part}, with(larger, 0, 44*MB), empty) == 46*MB && later({part}, holds({40*MB, 64*MB, 8*MB, 200*MB}, {half}), empty) == whole && later({part}, holds({40*MB, 64*MB, 8*MB, 200*MB}, {other}), empty) == whole,
              "H4 nor where it has as much and an eighth, whatever it served");
        check(!later({part, part}, served, empty) && later({part, part}, empty, empty) == whole && later({part, part, part, part, half}, empty, empty) == whole && !later({part, part, part, half}, served, served) &&
              later({part, dense}, served, served) == (90+144+18+450)*MB && later({dense, dense}, served, served) == 2*(90+144+18+450)*MB && later({dense, part, dense}, served, served) == (90+144+18+450)*MB,
              "H4 by turns in the two slots, once for the same, and nothing in this part's own for one like it");
        // (more chunks in one, more stored bytes in the other: they serve both again. Of another kind, or with a smaller buffer since then: the last alone)
        const PartSize many = sized(5, 110, 900);
        const SlotHolds two = holds({40*MB, 64*MB, 8*MB, 200*MB}, {part, many, half}), turned = holds({40*MB, 64*MB, 8*MB, 200*MB}, {part, other});
        SlotHolds anew = with(two, 1, 32*MB);
        anew.served.add(half, anew.bytes);
        check(serves(two, part) && serves(two, many) && !serves(served, many) && !serves(turned, part) && serves(turned, other) && serves(anew, half) && !serves(anew, part) && !later({part}, two, empty),
              "H4 and that is the most of each number of the parts that they served since they were made");
        check(later({other}, served, served) == none && later({part, part, other}, served, served) == none && laterNeeds(PartSize(), need, {PartSize()}, served, served) == none && !laterNeeds(PartSize(), need, {}, empty, empty), "H4 not to be told for another kind");
    }
    // (the byte more a sequence: with it a frame goes 1948 bytes beyond 256 MiB, without it 100 less, so that the longer room is the one that serves)
    gpuslots_zstdcheck::SeqTables u;
    u.literals.names(gpuslots_zstdcheck::Literals, 1);
    u.offsets.names(gpuslots_zstdcheck::Offsets, 2);
    u.matches.names(gpuslots_zstdcheck::Matches, (uint64_t)1 << 52);
    a = gpuslots_zstdcheck::Reach();
    a.block(10, 2048, u, 0);
    const uint64_t size = MB+10+2048*(uint64_t)u.matches.longest+100-256*MB;
    const RoomShape s = roomShape(a.before(MB), a.past(MB, size), all, all);
    check(size > MB && a.past(MB, size) == 256*MB-100+2048 && is(s, 64*MB, 1024*MB) && a.staysIn(s.front+MB, s.front+size+s.behind) && !a.staysIn(16*MB+MB, 16*MB+size+256*MB), "H4 the room for a frame that the byte more a sequence brings over 256 MiB: 1 GiB, and it stays in that");
}

// A frame followed (followFrame), beside a plain reader of the format: sound ones of every kind, block count and level come out at their size,
// and at no other; of those with a byte changed the two say the same
static void zstdFollowed(){
    uint64_t x = 1181783497276652981ull;
    auto next = [&](){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x >> 16; };
    int sound = 0, right = 0, n = 0, fits = 0, differ = 0, passed = 0, lengths = 0, wrong = 0, front = 0, unread = 0, zstds = 0, refused = 0, again = 0, predefined = 0, uneven = 0;
    static gpuslots_zstdcheck::FollowTables t;
    for(const size_t bytes : {(size_t)90, (size_t)200, (size_t)600, (size_t)3000, (size_t)70001, (size_t)400000}) for(int kind = 0; kind < 6; kind++) for(const int level : {1, 3, 9, 19}){
        std::vector<uint8_t> v(bytes), f(ZSTD_compressBound(bytes));
        offsetframes::fill(v, kind, next);
        f.resize(ZSTD_compress(f.data(), f.size(), v.data(), v.size(), level));
        gpuslots_zstdcheck::Followed how;
        auto follow = [&](const std::vector<uint8_t> &g, const uint64_t size){ return gpuslots_zstdcheck::followFrame(g.data(), g.size(), size, t, 0, &how); };
        offsetframes::Whole w;
        sound++;
        right += follow(f, bytes) && !follow(f, bytes-1) && !follow(f, bytes+1) && !offsetframes::far(f, bytes, &w) && w.made == bytes &&
                 gpuslots_zstdcheck::followFrame(f.data(), f.size(), bytes, t, 1 << 28, &how) && how.byLengths == (w.again ? 0 : w.lengths);
        again += w.again;
        // (its blocks with the predefined offsets' table, by themselves, as the look at the headers has them)
        gpuslots_zstdcheck::FrameWalk blocks;
        if(blocks.begin(f.data(), f.size(), bytes, 0, false)) while(!blocks.last && blocks.read(t.of[0])){
            const gpuslots_zstdcheck::SeqBlock &b = blocks.next;
            if(!b.nSeq || b.offs->kind != gpuslots_zstdcheck::SeqTable::Predefined) continue;
            const uint8_t* const p = b.s;
            const uint64_t many = b.nSeq;
            auto walk = [&](const uint8_t* const from, const uint64_t count, uint64_t &seen){
                return gpuslots_zstdcheck::walkSequences<gpuslots_zstdcheck::Walk::Offsets>(from, (uint64_t)(b.s+b.bytes-from), count, const_cast<gpuslots_zstdcheck::SeqTable&>(*b.lits),
                    const_cast<gpuslots_zstdcheck::SeqTable&>(*b.offs), const_cast<gpuslots_zstdcheck::SeqTable&>(*b.matches), bytes, seen, nullptr); };
            uint64_t codes = 0, other = 0;
            predefined++;
            uneven += !walk(p, many, codes) + walk(p, many + 1, other) + walk(p, many - 1, other) + walk(p + 1, many, other);
        }
        for(uint64_t inFront = 1; inFront < (uint64_t)1 << 33; inFront *= 2) front += gpuslots_zstdcheck::followFrame(f.data(), f.size(), bytes, t, inFront);
        for(int i = 0; i < (kind == 4 ? 2000 : bytes > 4000 ? 40 : bytes > 600 ? 400 : 4000); i++){
            std::vector<uint8_t> g = f;
            g[4+next()%(g.size()-4)] ^= (uint8_t)(1+next()%255);
            offsetframes::Whole c;
            const int said = offsetframes::far(g, bytes, &c);
            const bool ours = follow(g, bytes);
            const size_t z = ZSTD_decompress(v.data(), bytes, g.data(), g.size());
            const bool values = !ZSTD_isError(z) && z == bytes;
            n++;
            fits += ours;
            unread += said < 0;
            differ += said < 0 ? ours : ours != (said == 0) || (ours && !how.byLengths && !how.byNews && !std::equal(how.last, how.last+3, c.last));   // (and the last offsets are the same)
            // (with bytes in front, where offsets may be passed over: what comes out without them does, and nothing that would go back before them)
            const uint64_t inFront = i%3 == 0 ? 300 : i%3 == 1 ? 1 << 16 : 1 << 30;
            const bool there = gpuslots_zstdcheck::followFrame(g.data(), g.size(), bytes, t, inFront, &how);
            const int least = offsetframes::far(g, bytes, nullptr, 0) < 0 ? -1 : offsetframes::far(g, bytes, &(c = offsetframes::Whole()), inFront);
            passed += there && !ours;
            lengths += there && how.byLengths;
            wrong += (ours && !there) || (there && least);
            zstds += values;
            refused += values && !ours;
        }
    }
    check(right == sound && front == 33*sound && !differ && !wrong && lengths > 1000 && fits > 1000 && n-fits > 1000 && again && refused <= zstds/100, "H3 zstd frames followed: "+std::to_string(right)+" of "+std::to_string(sound)+
          " sound ones come out at their size and no other, "+std::to_string(again)+" followed twice, "+std::to_string(front)+" of "+std::to_string(33*sound)+" times with bytes in front; of "+std::to_string(n)+" with a byte changed "+std::to_string(fits)+" do, "+std::to_string(differ)+
          " otherwise for a plain reader of the format, which cannot read "+std::to_string(unread)+"; zstd has values for "+std::to_string(zstds)+", of which "+std::to_string(refused)+" are refused; with bytes in front "+std::to_string(passed)+" more come out, "+std::to_string(lengths)+" with blocks walked by their lengths, "+std::to_string(wrong)+" wrongly");
    check(predefined && !uneven, "H3 and the sequences of each of the "+std::to_string(predefined)+" blocks of the sound ones with the predefined offsets come out even, but not with one more or less, nor without a byte"+(uneven ? ": NOT "+std::to_string(uneven) : std::string()));
}

// Which blocks of a frame are walked by their lengths alone: the ones of 32 sequences or more whose offset codes cannot name one that goes back
// before what lies in front, at every edge of that, and the frame comes out at its size alone each time
static void zstdLoops(){
    static gpuslots_zstdcheck::SeqTables t, other;
    static gpuslots_zstdcheck::FollowTables ft;
    int n = 0, right = 0;
    std::string bad;
    // (the predefined tables are made once: every block that uses one has the same)
    for(gpuslots_zstdcheck::SeqTables* x : {&t, &other}) for(gpuslots_zstdcheck::SeqTable* y : {&x->literals, &x->offsets, &x->matches}) y->set(gpuslots_zstdcheck::SeqTable::Predefined, nullptr, 0);
    const bool once = gpuslots_zstdcheck::cellsOf(t.literals, gpuslots_zstdcheck::Literals) == gpuslots_zstdcheck::cellsOf(other.literals, gpuslots_zstdcheck::Literals) &&
                      gpuslots_zstdcheck::cellsOf(t.offsets, gpuslots_zstdcheck::Offsets) == gpuslots_zstdcheck::cellsOf(other.offsets, gpuslots_zstdcheck::Offsets) &&
                      gpuslots_zstdcheck::cellsOf(t.matches, gpuslots_zstdcheck::Matches) == gpuslots_zstdcheck::cellsOf(other.matches, gpuslots_zstdcheck::Matches);
    // (each frame, and what its first blocks are alone: the last of these marked as the last)
    std::vector<walkframes::Frame> frames;
    for(const walkframes::Frame &f : walkframes::all()){
        size_t p = 5+!(f.bytes[4] >> 5 & 1)+(f.bytes[4] >> 6 ? (size_t)1 << (f.bytes[4] >> 6) : f.bytes[4] >> 5 & 1);
        walkframes::Frame g = {f.name, 0, {}, {}};
        for(const walkframes::Block &b : f.blocks){
            g.blocks.push_back(b);
            g.size += b.makes;
            g.bytes = f.bytes;
            g.bytes[p] |= 1;
            p += 3+((size_t)f.bytes[p] | (size_t)f.bytes[p+1] << 8 | (size_t)f.bytes[p+2] << 16)/8;
            g.bytes.resize(p);
            frames.push_back(g);
        }
    }
    for(const walkframes::Frame &f : frames){
        std::vector<uint64_t> fronts = {0, 7, 8, 1 << 20};
        uint64_t at = 0;
        for(const walkframes::Block &b : f.blocks){
            if(b.offset > at) for(const uint64_t less : {0, 1}) fronts.push_back(b.offset-at-less);
            at += b.makes;
        }
        for(const uint64_t front : fronts){
            uint64_t want = 0, large = 0, least = 0, before = 0;
            at = 0;
            for(const walkframes::Block &b : f.blocks){ want += b.sequences >= 32 && b.offset <= front+at; least += b.sequences >= 32 && b.offset <= front+before; large += b.sequences >= 32; before = at; at += b.makes; }
            gpuslots_zstdcheck::Followed how;
            const bool ok = gpuslots_zstdcheck::followFrame(f.bytes.data(), f.bytes.size(), f.size, ft, front, &how) && how.at == f.size &&
                            // (with nothing in front the others are walked by their new offsets, and so may a second block be that is sent before the first one's bytes count)
                            (front ? how.byLengths == want && !how.byNews : how.byLengths >= least && how.byLengths <= want && how.byLengths+how.byNews == large) &&
                            !gpuslots_zstdcheck::followFrame(f.bytes.data(), f.bytes.size(), f.size-1, ft, front) &&
                            !gpuslots_zstdcheck::followFrame(f.bytes.data(), f.bytes.size(), f.size+1, ft, front);
            n++;
            right += ok;
            if(!ok) bad += std::string(" ")+f.name+" with "+std::to_string(front)+" in front: "+std::to_string(how.byLengths)+" of "+std::to_string(want)+";";
        }
    }
    check(right == n && n > 20 && once, "H5 zstd blocks walked by their lengths where no offset can go back too far, one by one elsewhere: "+std::to_string(right)+" of "+std::to_string(n)+bad+(once ? "" : "; the predefined tables are made more than once"));
    // H6
    const char* const agree = std::getenv("CPPZARR_TEST_ZSTDAGREE");
    if(agree && std::string(agree) == "0") std::printf("H6 left out: CPPZARR_TEST_ZSTDAGREE=0\n");
    else{
        const zstdagree::Result a = zstdagree::compare([&](const uint8_t* const p, const size_t bytes, const uint64_t size, uint64_t &made){
            gpuslots_zstdcheck::Followed how = {};
            const bool comes = gpuslots_zstdcheck::followFrame(p, bytes, size, ft, 0, &how);
            made = how.at;
            return comes;
        }, 400);
        check(a.ok(), "H6 "+a.text());
    }
}

int main(int argc, char** argv){
#ifdef __linux__
    if(argc == 6 && std::string(argv[1]) == "--builds") return builds(argv[2], argv[3], argv[4], argv[5]);
    if(argc == 4 && std::string(argv[1]) == "--calls") return wholeCalls(argv[2], argv[3]);
    if(argc == 4 && std::string(argv[1]) == "--profile") return profiles(argv[2], argv[3]);
    if(argc == 4 && std::string(argv[1]) == "--lender") return lenderCalls(argv[2], argv[3]);
#else
    (void)argc;
    (void)argv;
#endif
    zstdTrees();
    zstdOffsets();
    zstdFollowed();
    zstdLoops();
    zstdPlaces();
    const Api* a = &table();
    const std::string lost = gpuText(lostWorkText());
    Ctx* pa = nullptr;
    Ctx* pb = nullptr;
    if(!thrown(a, A, &pa).empty() || !thrown(a, B, &pb).empty() || !pa || !pb || pa == pb){
        std::printf("FAIL  the stand-in contexts could not be set up\n");
        return 1;
    }
    Ctx &ca = *pa, &cb = *pb;
    // (A: a slot set aside, its stream busy, with buffers; an idle slot with buffers; a buffer kept for later)
    Slot &lostSlot = takeSlot(ca);
    lostSlot.stream = (CUstream)(uintptr_t)0x51;
    busy.insert(lostSlot.stream);
    {
        CUdeviceptr d = 0;
        table().cuMemAlloc(&d, 1 << 20);
        lostSlot.dec = d;
        lostSlot.decBytes = 1 << 20;
    }
    Slot &idleA = idleSlot(ca);
    {
        std::lock_guard<std::mutex> g(ca.m);
        setAside(a, ca, lostSlot);
        ca.laterDev.push_back(0xA1A1);
    }
    // (B: an idle slot with buffers, and a buffer kept for later)
    Slot &idleB = idleSlot(cb);
    {
        std::lock_guard<std::mutex> g(cb.m);
        cb.laterDev.push_back(0xB1B1);
    }
    const uint64_t idleADec = idleA.dec, idleBDec = idleB.dec, idleBHost = (uint64_t)(uintptr_t)idleB.pinned, lostDec = lostSlot.dec;

    // C1
    {
        const std::string ea = thrown(a, A), eb = thrown(a, B);
        Ctx* pc = nullptr;
        const std::string ec = thrown(a, C, &pc);
        check(ea == lost, "C1 a call in A, whose slot is set aside, fails with the lost-work text: \""+ea.substr(0, 70)+"\"");
        check(eb.empty() && ec.empty() && pc && pc != &ca && pc != &cb,
              "C1 a call in B goes on, and a context first seen now (C) is set up: \""+eb.substr(0, 60)+"\" \""+ec.substr(0, 60)+"\"");
    }
    // C2
    check(freesNow(a, cb) && !freesNow(a, ca) && setAsideIn(ca) && !setAsideIn(cb),
          "C2 freesNow and setAsideIn are per context: B frees now, A does not");
    // C3
    {
        freed.clear();
        current = B;
        std::vector<uint64_t> dev{0xB2B2}, host{0xB3B3};
        {
            CtxCall self;
            self.enter(cb);
            freeOrKeep(a, cb, dev, host);
        }
        const bool inB = wasFreed(0xB2B2, B) && wasFreed(0xB3B3, B) && wasFreed(0xB1B1, B) && dev.empty() && cb.laterDev.empty();
        current = A;
        std::vector<uint64_t> dev2{0xA2A2}, host2;
        {
            CtxCall self;
            self.enter(ca);
            freeOrKeep(a, ca, dev2, host2);
        }
        const bool keptA = !freedAny(0xA2A2) && std::count(ca.laterDev.begin(), ca.laterDev.end(), (uint64_t)0xA2A2) == 1;
        check(inB && keptA, "C3 a call that ends alone in B frees its buffers now (and B's kept ones), with B current; one in A keeps them for "
              "later ("+std::to_string(freed.size())+" frees)");
    }
    // C4
    {
        freed.clear();
        {
            std::lock_guard<std::mutex> g(cb.m);
            cb.laterDev.push_back(0xB4B4);
        }
        current = nullptr;
        releaseGpuBuffers(a);
        const bool bFreed = wasFreed(idleBDec, B) && wasFreed(idleBHost, B) && wasFreed(0xB4B4, B) && !idleB.dec && cb.laterDev.empty();
        const bool aKept = !freedAny(idleADec) && !freedAny(lostDec) && !freedAny(0xA2A2) && !freedAny(0xA1A1) && idleA.dec == idleADec &&
                           lostSlot.dec == lostDec && ca.laterDev.size() == 2 && lostSlot.lost;
        check(bFreed && aKept, "C4 releaseGpuBuffers frees B's buffers, with B current, and leaves A's as they are ("+std::to_string(freed.size())+
              " frees)");
    }
    // C7 (before A's work ends)
    {
        freed.clear();
        current = B;
        Slot &own = takeSlot(cb);
        CUdeviceptr d = 0;
        table().cuMemAlloc(&d, 1 << 20);
        own.dec = d;
        own.decBytes = 1 << 20;
        Slot &idle2 = idleSlot(cb);
        const uint64_t ownDec = own.dec, idle2Dec = idle2.dec;
        int tries = 0;
        bool freedIdle = false, noMemory = false;
        std::vector<uint64_t> dev, host;
        RoomTurn turn(a);
        std::string err;
        {
            CtxCall self;
            self.enter(cb);
            try{
                setupWithRoom(a, cb, [&](){ if(tries++ == 0) throw NoGpuMemory(0, 0, true); },
                              [&](std::vector<uint64_t> &d2){ dropDevice(own, d2); }, turn, 2, "read", false, dev, host, freedIdle, noMemory);
            }
            catch(const std::exception &e){ err = e.what(); }
        }
        check(err.empty() && tries == 2 && freedIdle && !noMemory && wasFreed(ownDec, B) && wasFreed(idle2Dec, B),
              "C7 a setup short of GPU memory in B, alone, beside A's set-aside slot: B's own and idle buffers freed, the setup done ("+
              (err.empty() ? std::to_string(tries)+" tries" : err.substr(0, 80))+")");
        std::lock_guard<std::mutex> g(cb.m);
        own.busy = false;
    }
    // C8
    {
        const NoGpuMemory e(64 << 20, 10 << 20);
        // (a call in B beside A's set-aside work; a call in A itself)
        const std::string beside = noMemoryText(a, &cb, "read", e, false, true, false);
        const std::string own = noMemoryText(a, &ca, "read", e, false, true, false);
        // (A's work ended: nothing asks A meanwhile, the error's advice itself finds it ended)
        busy.erase(lostSlot.stream);
        const std::string after = noMemoryText(a, &cb, "read", e, false, true, false);
        const bool backInUse = !lostSlot.lost && ca.lostCount.load() == 0;
        busy.insert(lostSlot.stream);
        {
            std::lock_guard<std::mutex> g(ca.m);
            lostSlot.busy = true;
            setAside(a, ca, lostSlot);
        }
        check(own.find("; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there waits for it)") !=
              std::string::npos && own.find("empty_cache") == std::string::npos && own.find("free_all_blocks") == std::string::npos &&
              own.find("another") == std::string::npos,
              "C8 a call in the context whose set-aside work may still run is advised no free (every free there waits for that work)");
        check(beside.find("torch.cuda.empty_cache() or") == std::string::npos &&
              beside.find("cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back (PyTorch's cache cannot be "
                          "given back while another CUDA context's work is stuck: torch.cuda.empty_cache() would wait for it)") != std::string::npos &&
              after.find("memory cached by PyTorch or CuPy counts as used until torch.cuda.empty_cache() or "
                         "cupy.get_default_memory_pool().free_all_blocks() gives it back") != std::string::npos && backInUse,
              "C8 the out-of-memory error leaves torch.cuda.empty_cache() out while a context has set-aside work, and gives it once that work "
              "has ended, asking the context itself");
    }
    // C5
    {
        freed.clear();
        busy.erase(lostSlot.stream);
        current = nullptr;
        releaseGpuBuffers(a);
        const bool aFreed = wasFreed(idleADec, A) && wasFreed(lostDec, A) && wasFreed(0xA1A1, A) && wasFreed(0xA2A2, A) && ca.laterDev.empty();
        const bool back = !lostSlot.lost && !lostSlot.dead && ca.lostCount.load() == 0;
        const std::string ea = thrown(a, A);
        check(aFreed && back && ea.empty(), "C5 once A's work has ended, releaseGpuBuffers frees A's buffers with A current, the slot is back in use "
              "and calls in A go on ("+std::to_string(freed.size())+" frees"+(ea.empty() ? "" : ", "+ea.substr(0, 60))+")");
    }
    // C6
    {
        Slot &s = takeSlot(ca);
        s.stream = (CUstream)(uintptr_t)0x52;
        busy.insert(s.stream);
        {
            std::lock_guard<std::mutex> g(ca.m);
            setAside(a, ca, s);
        }
        const bool counted = ca.lostCount.load() == 1;
        ids.erase(ca.sentinel);   // (the context was reset: its sentinel's buffer is gone)
        // (its set-aside slot no longer counts for the advice, before any call looks at it)
        const std::string advice = noMemoryText(a, &cb, "read", NoGpuMemory(64 << 20, 10 << 20), false, true, false);
        check(advice.find("torch.cuda.empty_cache() or") != std::string::npos,
              "C6 a context found reset (or destroyed) with a slot set aside does not count for the out-of-memory advice");
        Ctx* fresh = nullptr;
        const std::string e = thrown(a, A, &fresh);
        check(counted && e.empty() && fresh && fresh != &ca && ca.stale && s.dead && !s.lost && ca.lostCount.load() == 0,
              "C6 a context found reset with a slot set aside: marked stale, its slot dead and not counted, the handle set up anew"+
              (e.empty() ? std::string() : ": "+e.substr(0, 60)));
    }
    // V1
    {
        static int infos = 0, allocs = 0;
        static Api t2{};
        t2.cuGetErrorString = +[](CUresult, const char** s2) -> CUresult { *s2 = "a stand-in error"; return 0; };
        t2.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { infos++; *f = freeBytes; *tot = (size_t)80 << 30; return 0; };
        t2.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { allocs++; *p = nextPtr; nextPtr += 0x1000; return 0; };
        t2.cuMemFree = +[](CUdeviceptr) -> CUresult { return 0; };
        t2.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        t2.cuLaunchKernel = &launchOk;
        const size_t mb = (size_t)1 << 20;
        const size_t need[2] = {8*mb, 4*mb}, have[2] = {8*mb, 4*mb}, small[2] = {0, 0};
        auto thrown2 = [&](const std::function<void()> &f, uint64_t &n, uint64_t &fb, uint64_t &x){
            try{ f(); }
            catch(const NoGpuMemory &e){ n = e.need; fb = e.freeB; x = e.extra; return true; }
            return false;
        };
        uint64_t n = 0, fb = 0, x = 0;
        infos = 0;
        checkGpuMemory(&t2, need, have, 2, false);
        const bool quiet = infos == 0;
        freeBytes = 10*mb;
        const bool t1 = thrown2([&](){ checkGpuMemory(&t2, need, have, 2, false, 16*mb); }, n, fb, x);
        const bool ok1 = quiet && t1 && infos == 1 && n == 16*mb && fb == 10*mb && x == 16*mb;
        freeBytes = 20*mb;
        const bool t2b = thrown2([&](){ checkGpuMemory(&t2, need, small, 2, true, 16*mb); }, n, fb, x);
        const bool ok2 = t2b && n == 12*mb+16*mb && fb == 20*mb && x == 16*mb;
        Ctx c2;
        CUdeviceptr p0 = 0, p1 = 0;
        size_t h0 = 0, h1 = 0;
        CUdeviceptr* const pp[2] = {&p0, &p1};
        size_t* const hh[2] = {&h0, &h1};
        std::vector<uint64_t> dev, host;
        bool freedR = false;
        allocs = 0;
        const bool t3 = thrown2([&](){ reserveDevice(&t2, c2, pp, hh, need, 2, false, dev, host, freedR, Plan(lz4Only).p); }, n, fb, x);
        const bool ok3 = t3 && allocs == 0 && !p0 && !p1 && x == 16*mb;
        freeBytes = 40*mb;
        const bool t4 = thrown2([&](){ reserveDevice(&t2, c2, pp, hh, need, 2, false, dev, host, freedR, Plan(lz4Only).p); }, n, fb, x);
        const bool ok4 = !t4 && allocs == 2 && p0 && p1;
        infos = 0;
        freeBytes = 10*mb;
        const bool t5 = thrown2([&](){ reserveDevice(&t2, c2, pp, hh, need, 2, true, dev, host, freedR, Plan(lz4Only).p); }, n, fb, x);
        const bool ok5 = t5 && infos == 1 && n == 16*mb && x == 16*mb && allocs == 2 && dev.empty();
        check(ok1 && ok2 && ok3 && ok4 && ok5, "V1 checkGpuMemory and reserveDevice with extra: asked also when nothing grows ("+std::to_string(ok1)+
              "), the sized shortfall with extra ("+std::to_string(ok2)+std::to_string(ok3)+"), made with room ("+std::to_string(ok4)+
              "), the reserve alone frees nothing ("+std::to_string(ok5)+")");
        freeBytes = (size_t)1 << 30;
    }
    // E1
    {
        static bool refuse = false;
        static std::vector<size_t> sizes;
        static Api t3{};
        t3.cuGetErrorString = +[](CUresult, const char** s3) -> CUresult { *s3 = "a stand-in error"; return 0; };
        t3.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)1 << 30; *tot = (size_t)80 << 30; return 0; };
        t3.cuMemAlloc = +[](CUdeviceptr* p, size_t n) -> CUresult {
            if(refuse) return (CUresult)2;
            sizes.push_back(n);
            *p = nextPtr;
            nextPtr += 0x1000;
            return 0;
        };
        t3.cuMemFree = +[](CUdeviceptr) -> CUresult { return 0; };
        t3.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        t3.cuLaunchKernel = &launchOk;
        const size_t mb = (size_t)1 << 20;
        const CUdeviceptr old = 0xE100;
        struct Out { bool threw; CUdeviceptr p; size_t h; std::vector<uint64_t> dev, later; };
        auto grow = [&](const bool marked, const bool tight, const bool fail){
            Ctx c;
            if(marked) markCannotTell(&t3, c);
            Out o{false, old, 8*mb, {}, {}};
            CUdeviceptr* const pp[1] = {&o.p};
            size_t* const hh[1] = {&o.h};
            const size_t need[1] = {9*mb};
            std::vector<uint64_t> host;
            bool freed = false;
            refuse = fail;
            sizes.clear();
            try{ reserveDevice(&t3, c, pp, hh, need, 1, tight, o.dev, host, freed, Plan().p); }
            catch(const NoGpuMemory &){ o.threw = true; }
            refuse = false;
            o.later = c.laterDev;
            if(c.cannotTell.exchange(false)) t3.cannotTellCtxs--;
            return o;
        };
        const Out ma = grow(true, false, false), mb2 = grow(true, true, true), mc = grow(true, false, true);
        const Out ud = grow(false, false, false), ue = grow(false, true, true);
        auto none = [&](const Out &o){ return o.dev.empty() && o.later.empty(); };
        const bool okA = !ma.threw && ma.h == 16*mb && ma.p != old && ma.dev == std::vector<uint64_t>{old};
        const bool okB = mb2.threw && mb2.p == old && mb2.h == 8*mb && none(mb2);
        const bool okC = mc.threw && mc.p == old && mc.h == 8*mb && none(mc);
        const bool okD = !ud.threw && ud.h == 9*mb && ud.p != old && ud.dev == std::vector<uint64_t>{old};
        const bool okE = ue.threw && ue.p == 0 && ue.h == 0;
        Ctx cm;
        markCannotTell(a, cm);
        const std::string wm = noMemoryText(a, &cm, "read", NoGpuMemory(64 << 20, 10 << 20), false, true, false);
        if(cm.cannotTell.exchange(false)) table().cannotTellCtxs--;
        Ctx cu;
        const std::string wu = noMemoryText(a, &cu, "read", NoGpuMemory(64 << 20, 10 << 20), false, true, false);
        const bool okF = wm.find("cpp-zarr keeps its own GPU buffers in this CUDA context, where work it cannot ask about may still run (a free "
                                 "there would wait for it), until the context is reset or destroyed") != std::string::npos &&
                         wm.find("gpu_release_buffers") == std::string::npos && wm.find("other GPU reads or writes") == std::string::npos &&
                         wu.find("gpu_release_buffers") != std::string::npos;
        auto st = [](const Out &o){ return " ("+std::to_string(o.threw)+" "+std::to_string(o.h >> 20)+" MiB, "+std::to_string(o.dev.size())+" let go, "+
                                    std::to_string(o.later.size())+" kept in the list)"; };
        check(okA && okB && okC && okD && okE && okF, "E1 a marked context keeps its slots' buffers: grown to twice "+std::to_string(okA)+st(ma)+
              ", tight and refused kept "+std::to_string(okB)+st(mb2)+", refused kept "+std::to_string(okC)+st(mc)+"; unmarked as before "+
              std::to_string(okD)+st(ud)+std::to_string(okE)+st(ue)+"; the words "+std::to_string(okF)+": "+wm.substr(wm.find("): ")+3, 160));
    }
    // V2
    {
        Ctx c80, c108;
        c80.sms = 80;
        c108.sms = 108;
        const uint64_t mb = 1 << 20;
        const bool need = nvStartNeed(c108, false) == 16*mb && nvStartNeed(c80, true) == 56*mb && nvStartNeed(c108, true) == 70*mb;
        const bool zl[NCodecs] = {true, true, false, false, false}, l[NCodecs] = {false, true, false, false, false};
        const bool e1 = nvStartExtra(c108, zl, -1) == 70*mb && nvStartExtra(c108, l, -1) == 16*mb && nvStartExtra(c108, nullptr, LZ4) == 16*mb &&
                        nvStartExtra(c108, nullptr, -1) == 0;
        c108.nvDec[Zstd] = NvStarted;
        const bool e2 = nvStartExtra(c108, zl, -1) == 16*mb;
        c108.nvDec[LZ4] = NvCannotStart;
        const bool e3 = nvStartExtra(c108, zl, -1) == 0 && nvStartExtra(c108, nullptr, Zstd) == 16*mb;
        c108.nvComp[Zstd] = NvStarted;
        const bool e4 = nvStartExtra(c108, nullptr, Zstd) == 0;
        freeBytes = 10*mb;
        bool room = false;
        try{ nvStartRoom(&table(), 16*mb); } catch(const NoGpuMemory &e){ room = e.need == 16*mb && e.extra == 16*mb && e.freeB == 10*mb; }
        bool quiet = true;
        try{ nvStartRoom(&table(), 0); nvStartRoom(&table(), 8*mb); } catch(const NoGpuMemory&){ quiet = false; }
        freeBytes = (size_t)1 << 30;
        check(need && e1 && e2 && e3 && e4 && room && quiet, "V2 nvStartNeed 16 MiB, 56 and 70 MiB for zstd's decompressor on 80 and 108 multiprocessors; "
              "nvStartExtra by the states; nvStartRoom ("+std::to_string(need)+std::to_string(e1)+std::to_string(e2)+std::to_string(e3)+
              std::to_string(e4)+std::to_string(room)+std::to_string(quiet)+")");
    }
    // V3
    {
        static Api t3{};
        Ctx c;
        std::atomic<int> &z = c.nvDec[Zstd];
        std::string err;
        const bool other = !nvStartRetry(&t3, z, 3, false, "zstd decompressor") && z.load() == NvNotUsed;
        const bool once = nvStartRetry(&t3, z, 1000, false, "zstd decompressor");
        const bool then = !nvStartRetry(&t3, z, 0, true, "zstd decompressor") && z.load() == NvStarted;
        std::atomic<int> &l = c.nvDec[LZ4];
        bool twice = nvStartRetry(&t3, l, 1000, false, "lz4 decompressor");
        try{ nvStartRetry(&t3, l, 1000, true, "lz4 decompressor", nvPartner(c, LZ4, true)); twice = false; }
        catch(const Fail &e){ err = e.what(); }
        const bool kept = twice && l.load() == NvCannotStart && t3.nvStale.load() &&
                          err.rfind("GPU: nvCOMP's lz4 decompressor could not start on this GPU (status 1000 at its first use there, as when GPU "
                                    "memory is short), and nvCOMP does not let it start there again in this process", 0) == 0;
        // (lz4's compressor marked with its decompressor: they fail together)
        const bool partner = c.nvComp[LZ4].load() == NvCannotStart && c.nvComp[Zstd].load() == NvNotUsed && !nvPartner(c, Zstd, true);
        const bool stale = nvStartRetry(&t3, z, 1000, false, "zstd decompressor") && !t3.nvStale.load() &&
                           !nvStartRetry(&t3, z, 1000, false, "zstd decompressor") && !nvStartRetry(&t3, z, 1000, true, "zstd decompressor") &&
                           z.load() == NvStarted;
        const bool stays = !nvStartRetry(&t3, l, 0, false, "lz4 decompressor") && l.load() == NvCannotStart;
        check(other && once && then && kept && stale && stays, "V3 nvStartRetry: other statuses the caller's; a first use's 1000 once more, then "
              "started; twice kept as cannot start, with its text; once started, once more only right after another start failed ("+
              std::to_string(other)+std::to_string(once)+std::to_string(then)+std::to_string(kept)+std::to_string(stale)+std::to_string(stays)+
              "): "+err.substr(0, 80));
        check(partner, "V6 lz4's decompressor and compressor are kept as cannot start together (and no other codec's)");
        // V8: a call that is no start, given 1000 right after a start failed, once more; else not
        t3.nvStale = true;
        const bool s1 = nvStaleRetry(&t3, 1000) && !t3.nvStale.load() && !nvStaleRetry(&t3, 1000);
        t3.nvStale = true;
        const bool s2 = !nvStaleRetry(&t3, 3) && t3.nvStale.load() && !nvStaleRetry(&t3, 0);
        t3.nvStale = false;
        check(s1 && s2, "V8 nvStaleRetry: a 1000 right after a failed start once more, then not; other statuses left alone");
    }
    // V4
    {
        const std::string sw = nvStartShortWhy((uint64_t)70 << 20, (uint64_t)70 << 20, (uint64_t)10 << 20), cw = nvCannotStartWhy("zstd decompressor");
        // (the start fits alone, not beside the call's buffers: the combined need, never "100 MiB free of the 70 MiB")
        const std::string both = nvStartShortWhy((uint64_t)136 << 20, (uint64_t)70 << 20, (uint64_t)100 << 20);
        const NoGpuMemory e((uint64_t)90 << 20, (uint64_t)10 << 20, false, false, (uint64_t)70 << 20);
        const std::string nm = noMemoryText(&table(), nullptr, "read", e, true, true, false);
        check(sw.rfind("GPU memory is too short for nvCOMP's start on this GPU (10 MiB free of the 70 MiB its first use there needs once", 0) == 0 &&
              both.rfind("GPU memory is too short for nvCOMP's start on this GPU beside this call's buffers (100 MiB free of the 136 MiB they "
                         "need together, 70 MiB of it for nvCOMP's first use there", 0) == 0 && both.find("of the 70 MiB its") == std::string::npos &&
              cw == "its zstd decompressor could not start on this GPU (status 1000 at its first use there, as when GPU memory is short), and "
                    "nvCOMP does not let it start there again in this process" &&
              nm.find("(90 MiB more needed (70 MiB of it for nvCOMP's start on this GPU), 10 MiB free, for its smallest part)") != std::string::npos,
              "V4 the start's texts: \""+sw.substr(0, 60)+"...\", \""+cw.substr(0, 40)+"...\", and the share in the sized error");
    }
    // V5
    {
        static int launches = 0;
        static Api t6{};
        t6.cuGetErrorString = +[](CUresult, const char** s6) -> CUresult { *s6 = "a stand-in error"; return 0; };
        t6.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { launches++; *f = (size_t)1 << 30; *tot = (size_t)80 << 30; return 0; };
        t6.cuLaunchKernel = +[](CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                CUstream, void**, void**) -> CUresult { launches++; return 0; };
        t6.cuModuleLoadDataEx = &loadOk;
        Ctx c;
        std::atomic<int> took{0};
        bool held1 = false, none = false;
        {
            Plan p1(zstdOnly, LZ4);
            startReady(&t6, c, p1.p);
            held1 = p1.g.holds();
            // (as a call whose part asked for the start before it was made: it waits, finds it made, and lets the lock go)
            std::thread other([&](){
                Plan p2(zstdOnly);
                const uint64_t extra = growBegin(&t6, c, p2.p);
                const bool held = p2.g.holds();
                growEnd(c, p2.p);
                took = held && !extra && !p2.g.holds() ? 2 : 1;
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const bool waited = took.load() == 0;
            c.nvDec[Zstd] = NvStarted;
            // (the compressor of the same part has not started: kept until it has)
            growEnd(c, p1.p);
            const bool kept = p1.g.holds();
            c.nvComp[LZ4] = NvStarted;
            growEnd(c, p1.p);
            other.join();
            held1 = held1 && waited && kept && took.load() == 2 && !p1.g.holds();
        }
        {
            Plan p3(zstdOnly);
            launches = 0;
            startReady(&t6, c, p3.p);
            none = !p3.g.holds() && launches == 0;
        }
        check(held1 && none, "V5 the guard holds the lock for a part not started (a second taker waits, and holds nothing once it has started), "
              "none for a started one, with no driver call");
    }
    // V7: a call that waited at the guard for another's start that failed holds nothing and finds the codec cannot start
    {
        Ctx c;
        const bool* const dec = zstdOnly;
        static Api t7{};
        t7.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)1 << 30; *tot = (size_t)80 << 30; return 0; };
        t7.cuLaunchKernel = &launchOk;
        t7.cuModuleLoadDataEx = &loadOk;
        std::atomic<int> got{-2};
        std::atomic<bool> held2{true};
        {
            Plan p1(dec);
            startReady(&t7, c, p1.p);
            std::thread other([&](){
                Plan p2(dec);
                startReady(&t7, c, p2.p);
                growEnd(c, p2.p);
                held2 = p2.g.holds();
                got = nvCannotNow(c, dec, -1);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            c.nvDec[Zstd] = NvCannotStart;
            p1.g.release();
            other.join();
        }
        bool isComp = true;
        const bool comp = (c.nvComp[LZ4] = NvCannotStart, nvCannotNow(c, nullptr, LZ4, &isComp) == LZ4 && isComp) && nvCannotNow(c, nullptr, Zstd) == -1;
        check(!held2.load() && got.load() == Zstd && comp, "V7 after waiting at the guard for a start that failed, a call holds nothing and finds "
              "that codec cannot start (nvCannotNow), its decompressor's and a compressor's");
    }
    // V9
    {
        Ctx c;
        const bool dec[NCodecs] = {false, false, true, false, false};
        c.nvDec[Deflate] = NvCannotStart;
        c.nvComp[Zstd] = NvCannotStart;
        NvStartGuard g;
        g.release();
        bool isComp = false;
        const bool ok = nvStartExtra(c, dec, -1) == 0 && nvStartExtra(c, nullptr, Zstd) == 0 && nvCannotNow(c, dec, -1) == Deflate &&
                        nvCannotNow(c, nullptr, Zstd, &isComp) == Zstd && isComp && !g.holds();
        check(ok, "V9 a codec turned cannot-start after the route has no reserve, and nvCannotNow finds it with no guard taken");
    }
    // G1 to G4 (no context has set-aside work here but where a case makes some, in B)
    const std::string setupWords = "; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to "
                                   "the device and calls once more (asked at most once a second for this GPU)";
    Slot &asideB = takeSlot(cb);
    asideB.stream = (CUstream)(uintptr_t)0x53;
    auto holdB = [&](const bool on){
        if(on){
            busy.insert(asideB.stream);
            std::lock_guard<std::mutex> g(cb.m);
            asideB.busy = true;
            setAside(a, cb, asideB);
        }
        else{
            busy.erase(asideB.stream);
            // (asked as a call would: the slot back to use once its stream is idle)
            setAsideWhere(a, nullptr);
        }
    };
    {
        std::lock_guard<std::mutex> g(cb.m);
        asideB.busy = false;
    }
    // G1
    {
        Ctx g, g2, g3;
        const bool z[NCodecs] = {true, false, false, false, false}, zl[NCodecs] = {true, true, false, false, false};
        const bool words = giveBackWords("zstd decompressor") ==
            "; nvCOMP's zstd decompressor has not started on this GPU, and its start takes memory from the GPU itself: a caller whose allocator "
            "caches GPU memory gives that back to the device and calls once more (asked once for this GPU)";
        const bool none = giveBackKinds(a, g, false, z, -1).empty() && !g.nvGiveBackAsked[Zstd].load();
        const std::string k1 = giveBackKinds(a, g, true, z, -1), k2 = giveBackKinds(a, g, true, z, -1);
        const std::string both = giveBackKinds(a, g2, true, zl, LZ4), both2 = giveBackKinds(a, g2, true, zl, LZ4);
        g2.nvDec[LZ4] = NvStarted;
        g2.nvGiveBackAsked[Zstd] = false;
        const std::string fresh = giveBackKinds(a, g2, true, zl, LZ4);
        holdB(true);
        const std::string held = giveBackKinds(a, g3, true, z, -1);
        const bool unmarked = !g3.nvGiveBackAsked[Zstd].load();
        holdB(false);
        const std::string after = giveBackKinds(a, g3, true, z, -1);
        check(words && none && k1 == "zstd decompressor" && k2.empty() && both == "zstd decompressor and lz4 decompressor and lz4 compressor" &&
              both2.empty() && fresh == "zstd decompressor and lz4 compressor" && held.empty() && unmarked && after == "zstd decompressor",
              "G1 giveBackWords' literal ("+std::to_string(words)+"); giveBackKinds: none without a scratch ("+std::to_string(none)+"), once '"+k1+
              "' then '"+k2+"', '"+both+"' then '"+both2+"', one part new again: '"+fresh+"'; beside set-aside work '"+held+
              "' (unmarked "+std::to_string(unmarked)+"), after it '"+after+"'");
    }
    // G2
    {
        Ctx g;
        const bool none = setupGiveBack(a, g, false).empty() && g.setupAskedAt.load() == 0;
        const std::string s1 = setupGiveBack(a, g, true), s2 = setupGiveBack(a, g, true);
        g.setupAskedAt -= (int64_t)1100000000;
        const std::string s3 = setupGiveBack(a, g, true);
        g.setupAskedAt = 0;
        holdB(true);
        const std::string s4 = setupGiveBack(a, g, true);
        holdB(false);
        const std::string s5 = setupGiveBack(a, g, true);
        check(none && s1 == setupWords && s2.empty() && s3 == setupWords && s4.empty() && s5 == setupWords,
              "G2 setupGiveBack: none without a scratch, the words once a second ("+std::to_string(!s1.empty())+std::to_string(s2.empty())+
              std::to_string(!s3.empty())+"), none beside set-aside work ("+std::to_string(s4.empty())+"), the words after it ("+
              std::to_string(!s5.empty())+")");
    }
    // G3
    {
        auto twice = [&](const bool scratched){
            Ctx g;
            int tries = 0;
            bool freedIdle = false, noMemory = false;
            std::vector<uint64_t> dev, host;
            RoomTurn turn(a);
            std::string err;
            current = B;
            {
                CtxCall self;
                self.enter(g);
                try{
                    setupWithRoom(a, g, [&](){ tries++; throw NoGpuMemory(0, 0, true); }, [&](std::vector<uint64_t>&){}, turn, 2, "read", false, dev, host,
                                  freedIdle, noMemory, false, 0, scratched);
                }
                catch(const std::exception &e){ err = e.what(); }
            }
            return err;
        };
        const std::string with = twice(true), without = twice(false);
        Ctx g;
        const std::string host = noMemoryText(a, &g, "read", NoGpuMemory(0, 0, true, true), true, false, false, false, 0, true);
        const bool ends = with.size() > setupWords.size() && with.compare(with.size()-setupWords.size(), setupWords.size(), setupWords) == 0 &&
                          with.find("Not enough GPU memory for this read (") != std::string::npos;
        check(ends && without.find("gives that back") == std::string::npos && without.find("Not enough GPU memory") != std::string::npos &&
              host.find("pinned host memory") != std::string::npos && host.find("gives that back") == std::string::npos,
              "G3 a setup out of memory twice: with a scratch its error ends with the setup's words ("+std::to_string(ends)+"), without none; a pinned "
              "host memory setup error none: ..."+with.substr(with.size() > 90 ? with.size()-90 : 0));
    }
    // G4
    {
        Ctx g;
        const bool z[NCodecs] = {true, false, false, false, false};
        const bool none = !giveBackOpen(a, g, false, z, -1);
        const bool open2 = giveBackOpen(a, g, true, z, -1) && giveBackOpen(a, g, true, z, -1) && !g.nvGiveBackAsked[Zstd].load();
        holdB(true);
        const bool beside = !giveBackOpen(a, g, true, z, -1);
        holdB(false);
        const bool comp = giveBackOpen(a, g, true, nullptr, LZ4);
        g.nvGiveBackAsked[Zstd] = true;
        const bool asked = !giveBackOpen(a, g, true, z, -1);
        g.nvGiveBackAsked[Zstd] = false;
        g.nvDec[Zstd] = NvStarted;
        const bool started = !giveBackOpen(a, g, true, z, -1);
        check(none && open2 && beside && comp && asked && started, "G4 giveBackOpen: false without a scratch ("+std::to_string(none)+"), true twice "
              "marking nothing ("+std::to_string(open2)+"), false beside set-aside work ("+std::to_string(beside)+"), a compressor ("+
              std::to_string(comp)+"), false once asked ("+std::to_string(asked)+") and once started ("+std::to_string(started)+")");
    }
    // E2
    {
        const bool z[NCodecs] = {true, false, false, false, false};
        const std::string own = "; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there "
                                "waits for it)";
        auto advises = [](const std::string &t){
            return t.find("empty_cache") != std::string::npos || t.find("free_all_blocks") != std::string::npos ||
                   t.find("clear gpuArrays") != std::string::npos || t.find("ask that allocator again") != std::string::npos;
        };
        Ctx cm, cu;
        markCannotTell(a, cm);
        std::vector<std::string> marked;
        for(const char* what : {"read", "write"})
            for(const bool lent : {false, true}){
                marked.push_back(noMemoryText(a, &cm, what, NoGpuMemory(64 << 20, 10 << 20), false, true, true, lent, lent ? 32 << 20 : 0, lent));
                marked.push_back(noMemoryText(a, &cm, what, NoGpuMemory(0, 10 << 20, true), false, false, false, lent, 0, true));
            }
        bool okM = true;
        std::string bad;
        for(const std::string &t : marked){
            const bool good = t.find(own) != std::string::npos && !advises(t) && t.find("gives that back") == std::string::npos;
            if(!good && bad.empty()) bad = t.substr(t.find("): ")+3, 260);
            okM = okM && good;
        }
        const bool tails = marked[0].find(own+", or read fewer regions at a time") != std::string::npos &&
                           marked[4].find(own+", or write on the CPU from a copy of the data in host memory") != std::string::npos;
        const bool openM = !giveBackOpen(a, cm, true, z, -1);
        const std::string kindsM = giveBackKinds(a, cm, true, z, -1);
        const bool unmarkedAsk = !cm.nvGiveBackAsked[Zstd].load();
        cm.setupAskedAt = 0;   // (the setup errors above asked it: asked afresh)
        const std::string setupM = setupGiveBack(a, cm, true);
        const bool setupQuiet = cm.setupAskedAt.load() == 0;
        if(cm.cannotTell.exchange(false)) table().cannotTellCtxs--;
        // (another context marked: one of another device, then one of the same device as cu)
        const std::string cupyOnly = "; free GPU memory that other code holds: memory cached by CuPy counts as used until "
                                     "cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back";
        cu.device = 0;
        bool okO = true;
        std::string badO;
        for(const int dev : {1, 0}){
            Ctx co;
            co.device = dev;
            markCannotTell(a, co);
            std::vector<std::string> other;
            for(const char* what : {"read", "write"}){
                other.push_back(noMemoryText(a, &cu, what, NoGpuMemory(64 << 20, 10 << 20), false, true, true));
                other.push_back(noMemoryText(a, &cu, what, NoGpuMemory(0, 10 << 20, true), false, false, false, false, 0, true));
            }
            for(const std::string &t : other){
                // (empty_cache named only as what would wait, never advised)
                const bool good = t.find(cupyOnly) != std::string::npos && t.find("torch.cuda.empty_cache() or") == std::string::npos &&
                                  t.find("empty_cache() would wait for it") != std::string::npos && t.find("gives that back") == std::string::npos;
                if(!good && badO.empty()) badO = "device "+std::to_string(dev)+": "+t.substr(t.find("): ")+3, 260);
                okO = okO && good;
            }
            cu.setupAskedAt = 0;
            const bool openO = giveBackOpen(a, cu, true, z, -1);
            const std::string kindsO = giveBackKinds(a, cu, true, z, -1), setupO = setupGiveBack(a, cu, true);
            const bool quietO = !cu.nvGiveBackAsked[Zstd].load() && cu.setupAskedAt.load() == 0;
            if(openO || !kindsO.empty() || !setupO.empty() || !quietO){
                okO = false;
                if(badO.empty()) badO = "device "+std::to_string(dev)+": give-back open "+std::to_string(openO)+", kinds '"+kindsO+"', setup '"+
                                        setupO.substr(0, 40)+"', asked nothing "+std::to_string(quietO);
            }
            if(co.cannotTell.exchange(false)) table().cannotTellCtxs--;
            cu.nvGiveBackAsked[Zstd] = false;
            cu.setupAskedAt = 0;
        }
        const std::string uPlain = noMemoryText(a, &cu, "read", NoGpuMemory(64 << 20, 10 << 20), false, true, false);
        const std::string uLent = noMemoryText(a, &cu, "write", NoGpuMemory(64 << 20, 10 << 20), false, true, false, true, 32 << 20, true);
        const bool okU = uPlain.find("torch.cuda.empty_cache() or") != std::string::npos && uPlain.find(own) == std::string::npos &&
                         uLent.find("ask that allocator again") != std::string::npos && giveBackOpen(a, cu, true, z, -1) &&
                         giveBackKinds(a, cu, true, z, -1) == "zstd decompressor" && setupGiveBack(a, cu, true) == setupWords;
        check(okM && tails && openM && kindsM.empty() && unmarkedAsk && setupM.empty() && setupQuiet && okU && okO,
              "E2 a marked context's out-of-memory error advises no free, lent or not ("+std::to_string(okM)+", tails "+std::to_string(tails)+
              "), no give-back (open "+std::to_string(!openM)+", kinds '"+kindsM+"', asked "+std::to_string(!unmarkedAsk)+", setup '"+
              setupM.substr(0, 40)+"'); another context marked: CuPy's free alone, no give-back ("+std::to_string(okO)+"); unmarked as before ("+
              std::to_string(okU)+")"+(bad.empty() ? std::string() : ": "+bad)+(badO.empty() ? std::string() : "; other: "+badO));
    }
    // E3
    {
        static int tries = 0;
        static std::vector<size_t> made;
        static Api t4{};
        t4.cuGetErrorString = +[](CUresult, const char** s4) -> CUresult { *s4 = "a stand-in error"; return 0; };
        t4.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = freeBytes; *tot = (size_t)80 << 30; return 0; };
        t4.cuMemAlloc = +[](CUdeviceptr* p, size_t n) -> CUresult {
            tries++;
            if(n > freeBytes) return (CUresult)2;
            freeBytes -= n;
            made.push_back(n);
            *p = nextPtr;
            nextPtr += 0x1000;
            return 0;
        };
        t4.cuMemFree = +[](CUdeviceptr) -> CUresult { return 0; };
        t4.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        t4.cuLaunchKernel = &launchOk;
        const size_t mb = (size_t)1 << 20;
        struct Out { bool threw; uint64_t need; size_t sum; int tries; std::vector<size_t> made; };
        auto reserve = [&](const bool marked, const size_t freeB){
            Ctx c;
            if(marked) markCannotTell(&t4, c);
            CUdeviceptr p0 = 0, p1 = 0xE300;
            size_t h0 = 0, h1 = 8*mb;
            CUdeviceptr* const pp[2] = {&p0, &p1};
            size_t* const hh[2] = {&h0, &h1};
            const size_t need[2] = {4*mb, 9*mb};
            std::vector<uint64_t> dev, host;
            bool freedR = false;
            Out o{false, 0, 0, 0, {}};
            tries = 0;
            made.clear();
            freeBytes = freeB;
            try{ reserveDevice(&t4, c, pp, hh, need, 2, false, dev, host, freedR, Plan().p); }
            catch(const NoGpuMemory &e){ o.threw = true; o.need = e.need; }
            freeBytes = (size_t)1 << 30;
            o.tries = tries;
            o.made = made;
            for(const size_t n : made) o.sum += n;
            if(c.cannotTell.exchange(false)) t4.cannotTellCtxs--;
            return o;
        };
        const Out short1 = reserve(true, 14*mb), room = reserve(true, 1 << 30), plain = reserve(false, 14*mb);
        const bool okS = short1.threw && short1.need == 20*mb && short1.tries == 0 && short1.made.empty();
        const bool okR = !room.threw && room.made == std::vector<size_t>{4*mb, 16*mb} && room.sum == 20*mb;
        const bool okP = !plain.threw && plain.made == std::vector<size_t>{4*mb, 9*mb};
        auto st = [](const Out &o){ return " ("+std::to_string(o.threw)+", "+std::to_string(o.need >> 20)+" MiB thrown, "+std::to_string(o.tries)+
                                    " tried, "+std::to_string(o.made.size())+" made, "+std::to_string(o.sum >> 20)+" MiB)"; };
        check(okS && okR && okP, "E3 a marked context's memory check counts the doubled growth: short "+std::to_string(okS)+st(short1)+
              ", with room "+std::to_string(okR)+st(room)+", unmarked "+std::to_string(okP)+st(plain));
    }
    // E4
    {
        // (the stand-in driver's buffers made and not freed, which allocates nothing itself)
        static int liveDev = 0, liveHost = 0;
        static Api t5{};
        t5.cuGetErrorString = +[](CUresult, const char** s5) -> CUresult { *s5 = "a stand-in error"; return 0; };
        t5.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)1 << 30; *tot = (size_t)80 << 30; return 0; };
        t5.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult { liveDev++; *p = nextPtr; nextPtr += 0x1000; return 0; };
        t5.cuMemHostAlloc = +[](void** p, size_t, unsigned int) -> CUresult {
            liveHost++;
            *p = reinterpret_cast<void*>((uintptr_t)(0x7000000 + nextPtr));
            nextPtr += 0x1000;
            return 0;
        };
        t5.cuMemFree = +[](CUdeviceptr) -> CUresult { liveDev--; return 0; };
        t5.cuMemFreeHost = +[](void*) -> CUresult { liveHost--; return 0; };
        const size_t mb = (size_t)1 << 20;
        Ctx c;
        markCannotTell(&t5, c);
        // a slot's 8 MiB GPU buffer (not the stand-in's: none of its buffers is live) grown for 9 MiB, the list empty
        const CUdeviceptr oldD = 0xE400;
        CUdeviceptr p = oldD;
        size_t h = 8*mb;
        std::vector<uint64_t> dev;
        bool threwD = false;
        failNews = 1;
        try{ growDeviceLater(&t5, p, h, 9*mb, dev, false, &c); }
        catch(const std::bad_alloc &){ threwD = true; }
        failNews = 0;
        // (lost: made by the stand-in and neither in the slot nor in the list)
        const int lostD = liveDev-(p != oldD ? 1 : 0);
        const bool keptD = p == oldD && h == 8*mb && dev.empty();
        growDeviceLater(&t5, p, h, 9*mb, dev, false, &c);
        const bool thenD = p != oldD && h == 16*mb && dev == std::vector<uint64_t>{oldD} && liveDev == 1;
        // the same for a pinned host buffer of 8 MiB grown for 9 MiB (to 1.25 times the need)
        uint8_t* const oldH = reinterpret_cast<uint8_t*>((uintptr_t)0x6E400);
        uint8_t* q = oldH;
        size_t hq = 8*mb;
        std::vector<uint64_t> host;
        bool threwH = false;
        failNews = 1;
        try{ growPinnedLater(&t5, q, hq, 9*mb, 0, host); }
        catch(const std::bad_alloc &){ threwH = true; }
        failNews = 0;
        const int lostH = liveHost-(q != oldH ? 1 : 0);
        const bool keptH = q == oldH && hq == 8*mb && host.empty();
        growPinnedLater(&t5, q, hq, 9*mb, 0, host);
        const bool thenH = q != oldH && hq == 9*mb+9*mb/4 && host == std::vector<uint64_t>{(uint64_t)(uintptr_t)oldH} && liveHost == 1;
        // freeOrKeep in the marked context (it keeps them): the GPU list has room in the context's, the host list none
        std::vector<uint64_t> d2{0xE501, 0xE502}, h2{0xE601};
        c.laterDev.reserve(16);
        c.laterHost.clear();
        c.laterHost.shrink_to_fit();
        bool threwK = false;
        failNews = 1;
        try{ freeOrKeep(&t5, c, d2, h2); }
        catch(const std::bad_alloc &){ threwK = true; }
        failNews = 0;
        int twice = 0, listed = 0;
        for(const uint64_t x : {(uint64_t)0xE501, (uint64_t)0xE502, (uint64_t)0xE601}){
            const int n = (int)std::count(d2.begin(), d2.end(), x)+(int)std::count(h2.begin(), h2.end(), x)+
                          (int)std::count(c.laterDev.begin(), c.laterDev.end(), x)+(int)std::count(c.laterHost.begin(), c.laterHost.end(), x);
            if(n > 1) twice++;
            if(n) listed++;
        }
        // dropDevice with its list's second push_back refused (room for one entry)
        int nullSized = 0, misplaced = 0;
        bool threwR = false, threwW = false;
        {
            Slot rs;
            rs.comp = 0xE701; rs.dec = 0xE702; rs.work = 0xE703; rs.temp = 0xE704;
            rs.compBytes = rs.decBytes = rs.workBytes = rs.tempBytes = mb;
            std::vector<uint64_t> l;
            l.reserve(1);
            failNews = 1;
            try{ dropDevice(rs, l); }
            catch(const std::bad_alloc &){ threwR = true; }
            failNews = 0;
            const CUdeviceptr ps[4] = {rs.comp, rs.dec, rs.work, rs.temp};
            const size_t bs[4] = {rs.compBytes, rs.decBytes, rs.workBytes, rs.tempBytes};
            for(int k = 0; k < 4; k++){
                if(!ps[k] && bs[k]) nullSized++;
                const uint64_t x = 0xE701+k;
                int n = (int)std::count(l.begin(), l.end(), x);
                for(int j = 0; j < 4; j++) n += ps[j] == x;
                if(n != 1) misplaced++;
            }
        }
        {
            WriteSlot ws;
            CUdeviceptr* const p7[7] = {&ws.din, &ws.unc, &ws.comp, &ws.work, &ws.temp, &ws.dops, &ws.packed};
            size_t* const b7[7] = {&ws.dinBytes, &ws.uncBytes, &ws.compBytes, &ws.workBytes, &ws.tempBytes, &ws.dopsBytes, &ws.packedBytes};
            for(int k = 0; k < 7; k++){ *p7[k] = 0xE801+k; *b7[k] = mb; }
            std::vector<uint64_t> l;
            l.reserve(1);
            failNews = 1;
            try{ dropDevice(ws, l); }
            catch(const std::bad_alloc &){ threwW = true; }
            failNews = 0;
            for(int k = 0; k < 7; k++){
                if(!*p7[k] && *b7[k]) nullSized++;
                const uint64_t x = 0xE801+k;
                int n = (int)std::count(l.begin(), l.end(), x);
                for(int j = 0; j < 7; j++) n += *p7[j] == x;
                if(n != 1) misplaced++;
            }
        }
        const bool okP = threwR && threwW && nullSized == 0 && misplaced == 0;
        if(c.cannotTell.exchange(false)) t5.cannotTellCtxs--;
        const bool okD = threwD && lostD == 0 && keptD && thenD, okH = threwH && lostH == 0 && keptH && thenH, okK = threwK && twice == 0 && listed == 3;
        check(okD && okH && okK && okP, "E4 host memory short as a buffer grows: GPU "+std::to_string(okD)+" (threw "+std::to_string(threwD)+", "+
              std::to_string(lostD)+" lost, old kept "+std::to_string(keptD)+", then grown "+std::to_string(thenD)+"), pinned "+std::to_string(okH)+
              " (threw "+std::to_string(threwH)+", "+std::to_string(lostH)+" lost, old kept "+std::to_string(keptH)+", then grown "+std::to_string(thenH)+
              "), freeOrKeep "+std::to_string(okK)+" (threw "+std::to_string(threwK)+", "+std::to_string(twice)+" in two lists, "+std::to_string(listed)+
              " of 3 listed), dropDevice "+std::to_string(okP)+" (threw "+std::to_string(threwR)+std::to_string(threwW)+", "+
              std::to_string(nullSized)+" null with a size, "+std::to_string(misplaced)+" lost or listed twice)");
    }
    // D1 to D6
    {
        const CUcontext D0a = (CUcontext)(uintptr_t)0xD100, D0b = (CUcontext)(uintptr_t)0xD200, D1a = (CUcontext)(uintptr_t)0xD300,
                        Z = (CUcontext)(uintptr_t)0xD400, M = (CUcontext)(uintptr_t)0xD500;
        ctxDevice[D1a] = 1;
        Ctx *p0a = nullptr, *p0b = nullptr, *p1a = nullptr, *pz = nullptr, *pm = nullptr;
        const bool made = thrown(a, D0a, &p0a).empty() && thrown(a, D0b, &p0b).empty() && thrown(a, D1a, &p1a).empty() &&
                          thrown(a, Z, &pz).empty() && thrown(a, M, &pm).empty() && p0a && p0b && p1a && pz && pm;
        if(!made){
            check(false, "D the stand-in contexts could not be set up");
        }
        else{
            std::vector<Ctx*> all{&ca, &cb, p0a, p0b, p1a, pz, pm};
            auto counted = [&](){
                int sum = 0;
                for(Ctx* x : all) sum += x->lostCount.load();
                return a->setAsideSlots.load() == sum;
            };
            std::string d6;
            auto step = [&](const char* name){ if(!counted()) d6 += std::string(" ")+name+" (count "+std::to_string(a->setAsideSlots.load())+")"; };
            step("start");
            // D1
            int r1 = -9;
            double held = 0;
            {
                std::atomic<bool> locked{false};
                std::thread holder([&](){
                    std::lock_guard<std::mutex> g(a->ctxMutex);
                    locked = true;
                    std::this_thread::sleep_for(std::chrono::milliseconds(800));
                });
                while(!locked) std::this_thread::yield();
                driverCalls = 0;
                const auto t0 = std::chrono::steady_clock::now();
                r1 = setAsideOnDevice(a, 0);
                held = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                holder.join();
            }
            check(r1 == 0 && driverCalls.load() == 0 && held < 0.2, "D1 nothing set aside: "+std::to_string(r1)+", "+
                  std::to_string(driverCalls.load())+" driver calls, "+std::to_string(held)+" s beside the held lock");
            // D2
            Slot &s0 = takeSlot(*p0a);
            s0.stream = (CUstream)(uintptr_t)0x61;
            busy.insert(s0.stream);
            {
                std::lock_guard<std::mutex> g(p0a->m);
                setAside(a, *p0a, s0);
            }
            step("D2 set aside");
            const int busy0 = setAsideOnDevice(a, 0);
            busy.erase(s0.stream);
            const int idle0 = setAsideOnDevice(a, 0);
            step("D2 ended");
            check(busy0 == 1 && idle0 == 0 && !s0.lost && p0a->lostCount.load() == 0,
                  "D2 a slot of device 0 not ready: "+std::to_string(busy0)+"; once ready: "+std::to_string(idle0));
            // (two slots of one read, set aside together: the first one's pinned memory may still be read by the second one's work)
            for(const size_t late : {0, 1}){
                Slot* const two[2] = {&takeSlot(*p0a), &takeSlot(*p0a)};
                std::unique_lock<std::mutex> g(p0a->m);
                for(size_t i = 0; i < 2; i++){
                    two[i]->stream = (CUstream)(uintptr_t)(0x67+i);
                    busy.insert(two[i]->stream);
                    setAside(a, *p0a, *two[i]);
                }
                const std::string name = std::string("D2 two slots set aside, the ")+(late ? "second" : "first")+" one's work ends last: ";
                busy.erase(two[1-late]->stream);
                const bool pending = lostWorkPendingLocked(a, *p0a);
                check(pending && two[0]->lost && two[1]->lost && p0a->lostCount.load() == 2, name+"one went back to use before");
                busy.erase(two[late]->stream);
                const bool still = lostWorkPendingLocked(a, *p0a);
                check(!still && !two[0]->lost && !two[1]->lost && p0a->lostCount.load() == 0, name+"not back to use then");
                g.unlock();
                step("D2 two slots");
            }
            // D3
            Slot &s1 = takeSlot(*p1a);
            s1.stream = (CUstream)(uintptr_t)0x62;
            busy.insert(s1.stream);
            {
                std::lock_guard<std::mutex> g(p1a->m);
                setAside(a, *p1a, s1);
            }
            step("D3 set aside");
            const int on0 = setAsideOnDevice(a, 0), on1 = setAsideOnDevice(a, 1);
            busy.erase(s1.stream);
            const int on1after = setAsideOnDevice(a, 1);
            step("D3 ended");
            check(on0 == 0 && on1 == 1 && on1after == 0, "D3 work on device 1: device 0 "+std::to_string(on0)+", device 1 "+
                  std::to_string(on1)+", then "+std::to_string(on1after));
            // D4
            Slot &sz = takeSlot(*pz);
            sz.stream = (CUstream)(uintptr_t)0x63;
            busy.insert(sz.stream);
            {
                std::lock_guard<std::mutex> g(pz->m);
                setAside(a, *pz, sz);
            }
            step("D4 set aside");
            const int before = setAsideOnDevice(a, 0);
            ids.erase(pz->sentinel);   // (reset or destroyed: its sentinel's buffer is gone)
            const int after = setAsideOnDevice(a, 0);
            step("D4 reset");
            check(before == 1 && after == 0 && pz->stale && sz.dead && !sz.lost && pz->lostCount.load() == 0,
                  "D4 a context found reset with a slot set aside: "+std::to_string(before)+", then "+std::to_string(after)+
                  " (stale "+std::to_string(pz->stale)+")");
            busy.erase(sz.stream);
            // D5
            markCannotTell(a, *pm);
            const int marked = setAsideOnDevice(a, 0), other = setAsideOnDevice(a, 1);
            const int again = setAsideOnDevice(a, 0);
            const int marks = a->cannotTellCtxs.load();
            ids.erase(pm->sentinel);
            const int reset = setAsideOnDevice(a, 0);
            check(marked == -1 && other == 0 && again == -1 && marks == 1 && reset == 0 && a->cannotTellCtxs.load() == 0,
                  "D5 a context marked \"cannot tell\": "+std::to_string(marked)+" (device 1: "+std::to_string(other)+"), still "+
                  std::to_string(again)+"; once found reset: "+std::to_string(reset)+", marks "+std::to_string(a->cannotTellCtxs.load()));
            step("D5");
            // D7
            {
                static std::atomic<int> inFree{0};
                static std::atomic<uint64_t> slowPtr{0};
                Api &tt = table();
                auto free0 = tt.cuMemFree;
                tt.cuMemFree = +[](CUdeviceptr p) -> CUresult {
                    if((uint64_t)p == slowPtr.load()){
                        inFree = 1;
                        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
                        inFree = 2;
                    }
                    return 0;
                };
                const CUcontext P7 = (CUcontext)(uintptr_t)0xD600, X7 = (CUcontext)(uintptr_t)0xD700, Q7 = (CUcontext)(uintptr_t)0xD800;
                ctxDevice[Q7] = 1;
                Ctx *pp = nullptr, *px = nullptr;
                const bool ok7 = thrown(a, P7, &pp).empty() && thrown(a, X7, &px).empty() && pp && px;
                Slot &s7 = takeSlot(*px);
                s7.stream = (CUstream)(uintptr_t)0x64;
                busy.insert(s7.stream);
                {
                    std::lock_guard<std::mutex> g(px->m);
                    setAside(a, *px, s7);
                }
                std::string got7;
                bool fast7 = ok7;
                for(int arm = 0; arm < 2 && ok7; arm++){
                    if(arm == 1){
                        // (X7's work ended and the slot back to use; X7 marked instead)
                        busy.erase(s7.stream);
                        setAsideOnDevice(a, 0);
                        markCannotTell(a, *px);
                    }
                    inFree = 0;
                    slowPtr = 0xDEAD000 + (uint64_t)arm;
                    current = P7;
                    std::thread f([&]{
                        std::vector<uint64_t> dev{0xDEAD000 + (uint64_t)arm}, host;
                        freeOrKeep(a, *pp, dev, host);
                    });
                    while(inFree.load() != 1) std::this_thread::yield();
                    double tg = -1;
                    std::thread g([&]{
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                        const auto t1 = std::chrono::steady_clock::now();
                        thrown(a, Q7);
                        tg = std::chrono::duration<double>(std::chrono::steady_clock::now()-t1).count();
                    });
                    const auto tq0 = std::chrono::steady_clock::now();
                    const int r = setAsideOnDevice(a, 0);
                    const double tq = std::chrono::duration<double>(std::chrono::steady_clock::now()-tq0).count();
                    g.join();
                    f.join();
                    got7 += " "+std::string(arm ? "marked" : "set aside")+": "+std::to_string(r)+" in "+std::to_string(tq)+" s, context() on device 1 "+
                            std::to_string(tg)+" s;";
                    fast7 = fast7 && r == (arm ? -1 : 1) && tq < 0.5 && tg >= 0 && tg < 0.5;
                }
                tt.cuMemFree = free0;
                check(fast7, "D7 a context's lock held by a slow free beside set-aside or marked work of the device:"+got7);
                // D8
                freed.clear();
                current = X7;
                std::vector<uint64_t> dm{0xE8E8}, hm{0xE9E9};
                const bool nowM = freesNow(a, *px);
                const bool madeM = freeOrKeep(a, *px, dm, hm);
                const bool keptM = !madeM && !freedAny(0xE8E8) && !freedAny(0xE9E9) && std::find(px->laterDev.begin(), px->laterDev.end(), 0xE8E8) != px->laterDev.end();
                Slot &idleM = idleSlot(*px);
                const uint64_t idleMDec = idleM.dec;
                current = P7;
                Slot &idleP = idleSlot(*pp);
                const uint64_t idlePDec = idleP.dec;
                current = nullptr;
                releaseGpuBuffers(a);
                const bool relM = !freedAny(idleMDec) && !freedAny(0xE8E8);
                const bool relP = wasFreed(idlePDec, P7);
                check(ok7 && !nowM && keptM && relM && relP, "D8 a marked context frees nothing: freesNow "+std::to_string(nowM)+", freeOrKeep kept "+
                      std::to_string(keptM)+", releaseGpuBuffers left it alone "+std::to_string(relM)+", and freed an unmarked one's "+
                      std::to_string(relP));
                ids.erase(px->sentinel);
                setAsideOnDevice(a, 0);
            }
            // D9
            {
                static std::vector<std::string> calls;
                Api &tt = table();
                auto ex0 = tt.cuThreadExchangeStreamCaptureMode;
                auto dg0 = tt.cuDeviceGet;
                auto sq0 = tt.cuStreamQuery;
                auto sc0 = tt.cuCtxSetCurrent;
                auto pa0 = tt.cuPointerGetAttribute;
                static auto pa = pa0;
                static int mode = 0;   // (the thread's mode in the stand-in: 0 global, 2 relaxed)
                tt.cuThreadExchangeStreamCaptureMode = +[](int* m) -> CUresult {
                    const int was = mode;
                    mode = *m;
                    *m = was;
                    calls.push_back("exchange "+std::to_string(mode));
                    return 0;
                };
                tt.cuDeviceGet = +[](CUdevice* d, int o) -> CUresult { calls.push_back("cuDeviceGet in "+std::to_string(mode)); *d = o; return 0; };
                tt.cuStreamQuery = +[](CUstream s) -> CUresult { calls.push_back("cuStreamQuery in "+std::to_string(mode)); return busy.count(s) ? 600 : 0; };
                tt.cuCtxSetCurrent = +[](CUcontext c) -> CUresult { calls.push_back("cuCtxSetCurrent in "+std::to_string(mode)); current = c; return 0; };
                tt.cuPointerGetAttribute = +[](void* out, int what, CUdeviceptr p) -> CUresult {
                    calls.push_back("cuPointerGetAttribute in "+std::to_string(mode));
                    return pa(out, what, p);
                };
                const CUcontext X9 = (CUcontext)(uintptr_t)0xD900;
                Ctx* p9 = nullptr;
                const bool ok9 = thrown(a, X9, &p9).empty() && p9;
                Slot &s9 = takeSlot(*p9);
                s9.stream = (CUstream)(uintptr_t)0x65;
                busy.insert(s9.stream);
                {
                    std::lock_guard<std::mutex> g(p9->m);
                    setAside(a, *p9, s9);
                }
                calls.clear();
                mode = 0;
                const int r9 = setAsideOnDevice(a, 0);
                std::string seq;
                for(const std::string &c : calls) seq += " | "+c;
                bool inOrder = ok9 && r9 == 1 && calls.size() >= 3 && calls.front() == "exchange 2" && calls.back() == "exchange 0" && mode == 0;
                for(size_t i = 1; i + 1 < calls.size(); i++) if(calls[i].find(" in 2") == std::string::npos) inOrder = false;
#ifndef _WIN32
                // D10 (the work still set aside here: the parent's counts are not 0)
                const pid_t pid = fork();
                if(pid == 0){
                    const int dev0 = setAsideOnDevice(nullptr, 0), any = setAsideOnDevice(nullptr, -1);
                    _exit(dev0 == 0 && any == 0 ? 0 : 10+dev0*3+any);
                }
                int status = -1;
                waitpid(pid, &status, 0);
                const int parentAny = setAsideOnDevice(nullptr, -1);
                check(WIFEXITED(status) && WEXITSTATUS(status) == 0 && parentAny == 1,
                      "D10 in a child made by fork() while the parent has work set aside: 0 for the device and for -1 (child status "+
                      std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1)+"; the parent's -1: "+std::to_string(parentAny)+")");
#endif
                busy.erase(s9.stream);
                setAsideOnDevice(a, 0);
                tt.cuThreadExchangeStreamCaptureMode = ex0;
                tt.cuDeviceGet = dg0;
                tt.cuStreamQuery = sq0;
                tt.cuCtxSetCurrent = sc0;
                tt.cuPointerGetAttribute = pa0;
                check(inOrder, "D9 with work set aside, the capture mode relaxed before every driver call and set back after: "+
                      std::to_string(r9)+seq);
            }
            // D6
            check(d6.empty(), "D6 the count of set-aside slots matched the contexts' after every step:"+(d6.empty() ? std::string(" yes") : d6));
        }
    }
    // U1-U4: what the bounds of the GPU calls' ladders rest on, an allocation refused while the free figure says yes
    {
        static int refuseAt = 0, allocsNow = 0;
        static std::set<CUdeviceptr> live;
        static int frees = 0;
        static Api t4{};
        t4.cuGetErrorString = +[](CUresult, const char** s4) -> CUresult { *s4 = "a stand-in error"; return 0; };
        t4.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = (size_t)1 << 30; *tot = (size_t)80 << 30; return 0; };
        t4.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult {
            if(++allocsNow == refuseAt) return (CUresult)2;
            *p = nextPtr;
            nextPtr += 0x1000;
            live.insert(*p);
            return 0;
        };
        t4.cuMemFree = +[](CUdeviceptr p) -> CUresult { frees++; live.erase(p); return 0; };
        t4.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        t4.cuLaunchKernel = &launchOk;
        const size_t mb = (size_t)1 << 20;
        CUdeviceptr q[3] = {0, 0, 0};
        size_t h[3] = {0, 0, 0};
        CUdeviceptr* const pp[3] = {&q[0], &q[1], &q[2]};
        size_t* const hh[3] = {&h[0], &h[1], &h[2]};
        const size_t need[3] = {4*mb, 8*mb, 2*mb};
        std::vector<uint64_t> dev, host;
        bool freedU = false;
        Ctx c;
        struct Got { bool threw = false; uint64_t need = 0, freeB = 0, extra = 0; bool setup = false; };
        auto reserve = [&](const bool tight, const int at){
            Got g;
            allocsNow = 0;
            refuseAt = at;
            try{ reserveDevice(&t4, c, pp, hh, need, 3, tight, dev, host, freedU, Plan().p); }
            catch(const NoGpuMemory &e){ g = {true, e.need, e.freeB, e.extra, e.setup}; }
            refuseAt = 0;
            return g;
        };
        // U1
        const Got g1 = reserve(false, 2);
        const bool ok1 = g1.threw && g1.need == 8*mb && g1.freeB == ((size_t)1 << 30) && !g1.extra && !g1.setup && q[0] && h[0] == 4*mb &&
                         !q[1] && !h[1] && !q[2] && !h[2] && dev.empty() && live.size() == 1;
        check(ok1, "U1 reserveDevice, its second allocation refused with 1 GiB reported free: NoGpuMemory of "+std::to_string(g1.need >> 20)+" MiB, "+
              std::to_string(g1.freeB >> 20)+" MiB free (need below free), extra "+std::to_string(g1.extra)+", setup "+std::to_string(g1.setup)+
              "; the first buffer made ("+std::to_string(h[0] >> 20)+" MiB), the second null ("+std::to_string(h[1])+"), the third untouched, nothing let go");
        // U2, U3: tight and alone, its first allocation refused, 200 times
        const CUdeviceptr first = q[0];
        bool ok2 = true, ok3 = true;
        int frees0 = frees;
        for(int i = 0; i < 200; i++){
            const Got g = reserve(true, 1);
            const bool once = g.threw && freedU && frees == frees0 && q[0] == first && h[0] == 4*mb && !q[1] && !h[1] && live.size() == 1 &&
                              dev.empty() && host.empty() && c.laterDev.empty() && c.laterHost.empty();
            if(!i) ok2 = once;
            else ok3 = ok3 && once;
        }
        check(ok2, "U2 the same tight and alone, its first allocation refused: frees made now (freed "+std::to_string(freedU)+") with no cuMemFree ("+
              std::to_string(frees-frees0)+"), the first buffer kept, no allocation left behind ("+std::to_string(live.size())+" live)");
        check(ok3, "U3 U2 200 times: the live allocations ("+std::to_string(live.size())+"), the call's and the context's lists unchanged");
        // U4: beside another call (under way 2), the second buffer an old 1 MiB one
        {
            CUdeviceptr old = 0;
            t4.cuMemAlloc(&old, mb);
            q[1] = old;
            h[1] = mb;
            c.inFlight = 2;
            bool ok4 = true, freedOnce = false;
            for(int i = 0; i < 200; i++){
                const Got g = reserve(true, 1);
                size_t inList = 0;
                for(const uint64_t d : c.laterDev) inList += d == (uint64_t)old;
                ok4 = ok4 && g.threw && !freedU && inList == 1 && c.laterDev.size() == 1 && !q[1] && dev.empty();
                freedOnce = freedOnce || freedU;
            }
            c.inFlight = 0;
            check(ok4 && !freedOnce, "U4 U2 beside another call, the second buffer an old 1 MiB one: frees not made, the old buffer in the "
                  "context's list once, also after 200 rounds ("+std::to_string(c.laterDev.size())+" in the list)");
            std::vector<uint64_t> d2, h2;
            freeOrKeep(&t4, c, d2, h2);
        }
        for(CUdeviceptr* p : pp) if(*p){ t4.cuMemFree(*p); *p = 0; }
    }
    // B1: what a call lent GPU memory reports as the smallest block worth lending it (Lent's part, GpuZarrScratch's
    // least): the most one part wanted at its planned size, with the alignment's room; parts cut for want of GPU memory
    // do not count, and it is at most needed
    {
        Lent l;
        const uint64_t a = uint64_t(1223) << 20, b = uint64_t(1100) << 20, c = uint64_t(927) << 20;
        l.want(1, a, true);                 // part 0 as planned
        const bool one = l.part == a+8192 && l.needed == a+8192;
        l.want(2, b, true);                 // part 1 beside it
        const bool two = l.part == a+8192 && l.needed == a+b+8192;
        l.give(1); l.give(2);
        l.want(1, c, false);                // a part cut to fit: not its planned size
        const bool cut = l.part == a+8192 && l.needed == a+b+8192;
        Lent t;
        t.want(1, c, false);                // a call that only ever ran cut parts reports none: the caller lends needed or nothing
        const bool none = t.part == 0 && t.needed == c+8192;
        // (a block of exactly part bytes, at any alignment, holds that part)
        Lent k;
        k.set(reinterpret_cast<const void*>(uintptr_t(0x10000123)), a+8192);
        const bool fits = k.take(1, al4k(a)) != 0;
        // (and one of the part's bytes alone, at that alignment, does not: the room is for the alignment)
        Lent s;
        s.set(reinterpret_cast<const void*>(uintptr_t(0x10000123)), a);
        const bool tooSmall = s.take(1, al4k(a)) == 0;
        check(one && two && cut && none && fits && tooSmall && l.part <= l.needed,
              "B1 a lent call's least: one planned part with the alignment's room ("+std::to_string(l.part >> 20)+" MiB of "+
              std::to_string(l.needed >> 20)+" needed), cut parts not counted, a block of that size holds the part");
    }
    // K1: two calls in one context ending together (both counted under way, each at its end-of-call freeOrKeep, then
    // both returning): of the two, the later frees both calls' buffers. Through the commit before, each saw the other
    // still under way (counted until it returned) and both kept theirs in the context's list
    {
        Ctx* pk = nullptr;
        const std::string ek = thrown(a, C, &pk);
        if(pk){
            Ctx &ck = *pk;
            {
                std::lock_guard<std::mutex> g(ck.m);
                ck.laterDev.clear();
                ck.laterHost.clear();
            }
            const bool clear = !setAsideIn(ck) && !ck.cannotTell.load() && ck.inFlight.load() == 0;
            freed.clear();
            std::vector<uint64_t> d1{0xC1C1}, h1{0xC2C2}, d2{0xC3C3}, h2;
            bool r1 = false, r2 = false;
            {
                CtxCall one, two;
                one.enter(ck);
                two.enter(ck);
                r1 = fokEnd(a, ck, d1, h1, &one, 0);
                r2 = fokEnd(a, ck, d2, h2, &two, 0);
            }
            const bool both = wasFreed(0xC1C1, C) && wasFreed(0xC2C2, C) && wasFreed(0xC3C3, C);
            const size_t left = ck.laterDev.size()+ck.laterHost.size();
            check(clear && !r1 && r2 && both && left == 0 && ck.inFlight.load() == 0,
                  "K1 two calls ending together in one context: the first keeps, the later frees both calls' buffers ("+
                  std::string(r1 ? "first freed" : "first kept")+", "+(r2 ? "later freed" : "later kept")+"; "+std::to_string(left)+
                  " left in the context's lists, "+std::to_string(ck.inFlight.load())+" under way after)");
        }
        else check(false, "K1 context C: "+ek.substr(0, 80));
    }
    // K2: a call short of GPU memory waiting for its turn (RoomTurn) while the call it waits for ends and frees (150 ms a
    // buffer, the waiter's in the context's list among them): its turn comes only once those frees are done, as when the
    // ending call was counted to its return. With the first form of the change, which counted a freeing call out before
    // its frees, the turn came with none of them made, and the waiter, its memory not back, failed
    // K3: a call counted out at its end-of-call freeOrKeep that comes to freeOrKeep again (after an exception past it)
    // while another call is under way: it keeps; the other call then ends and frees (with the first form: it freed, the
    // other call's GPU work still under way)
    // K4: the busy-lock branch (c's lock held by another thread 200 ms): the first of two ending calls waits for the
    // lock and keeps, the later waits and frees both sets; nothing left counted
    {
        Ctx* pk = nullptr;
        thrown(a, C, &pk);
        if(pk){
            Ctx &ck = *pk;
            auto clearLists = [&](){ std::lock_guard<std::mutex> g(ck.m); ck.laterDev.clear(); ck.laterHost.clear(); };
            // K2
            clearLists();
            {
                std::lock_guard<std::mutex> g(ck.m);
                ck.laterDev.push_back(0xC5C5);
            }
            freed.clear();
            freedN = 0;
            bool r = false;
            std::atomic<long> freedAtTurn{-1};
            std::atomic<bool> turned{false};
            {
                CtxCall w, o;
                w.enter(ck);
                o.enter(ck);
                std::thread wt([&]{
                    RoomTurn turn(a);
                    const bool got = turn.wait(ck, 5.0);
                    freedAtTurn = (long)freedN.load();
                    turned = got;
                });
                while(ck.waiting.load() < 1) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                slowFreeMs = 150;
                std::vector<uint64_t> dO{0xC6C6}, hO;
                r = fokEnd(a, ck, dO, hO, &o, 0);
                slowFreeMs = 0;
                wt.join();
            }
            check(r && turned.load() && freedAtTurn.load() == 2,
                  "K2 a call waiting for its turn gets it only once the ending call's frees are done ("+std::string(r ? "freed" : "kept")+"; turn "+
                  (turned.load() ? "had" : "not had")+" with "+std::to_string(freedAtTurn.load())+" of 2 buffers freed)");
            // K3
            clearLists();
            freed.clear();
            {
                CtxCall one, two;
                one.enter(ck);
                two.enter(ck);
                std::vector<uint64_t> d1{0xC7C7}, h1, d2{0xC8C8}, h2, e1, eh1;
                const bool r1 = fokEnd(a, ck, d1, h1, &one, 0);
                const int after = ck.inFlight.load();
                const bool again = fokEnd(a, ck, e1, eh1, &one, 0);
                const bool early = wasFreed(0xC7C7, C);
                const bool r2 = fokEnd(a, ck, d2, h2, &two, 0);
                check(!r1 && after == 1 && !again && !early && r2 && wasFreed(0xC7C7, C) && wasFreed(0xC8C8, C),
                      "K3 a call counted out that comes to freeOrKeep again while another is under way keeps; the other then frees both (first "+
                      std::string(r1 ? "freed" : "kept")+", "+std::to_string(after)+" under way after it; again: "+(again ? "FREED" : "kept")+
                      "; the other: "+(r2 ? "freed" : "kept")+")");
            }
            // K4
            clearLists();
            freed.clear();
            {
                CtxCall one, two;
                one.enter(ck);
                two.enter(ck);
                std::vector<uint64_t> d1{0xC9C9}, h1{0xCACA}, d2{0xCBCB}, h2;
                auto busyThen = [&](const std::function<bool()> &f, bool &res, bool &waited){
                    // (by the order, not the time taken, which a busy CPU changes: whether the lock was let go before f was through)
                    std::atomic<bool> holding{false}, begun{false}, letGo{false};
                    std::thread th([&]{
                        std::lock_guard<std::mutex> g(ck.m);
                        holding = true;
                        while(!begun.load()) std::this_thread::yield();
                        std::this_thread::sleep_for(std::chrono::milliseconds(200));
                        letGo = true;
                    });
                    while(!holding.load()) std::this_thread::yield();
                    begun = true;
                    res = f();
                    waited = letGo.load();
                    th.join();
                };
                bool r1 = true, w1 = false, r2 = false, w2 = false;
                busyThen([&]{ return fokEnd(a, ck, d1, h1, &one, 0); }, r1, w1);
                const size_t kept1 = ck.laterDev.size()+ck.laterHost.size();
                const int in1 = ck.inFlight.load();
                busyThen([&]{ return fokEnd(a, ck, d2, h2, &two, 0); }, r2, w2);
                const bool all = wasFreed(0xC9C9, C) && wasFreed(0xCACA, C) && wasFreed(0xCBCB, C);
                const size_t left = ck.laterDev.size()+ck.laterHost.size();
                check(!r1 && w1 && kept1 == 2 && in1 == 1 && r2 && w2 && all && left == 0 && ck.inFlight.load() == 0,
                      "K4 the busy-lock branch: the first waits and keeps ("+std::to_string(kept1)+" kept, "+std::to_string(in1)+" under way), the later "
                      "waits and frees both sets ("+(r2 ? "freed" : "kept")+", "+std::to_string(left)+" left, "+std::to_string(ck.inFlight.load())+
                      " under way)");
            }
        }
        else check(false, "K2-K4 context C");
    }
    // K5: a call waiting for its turn (RoomTurn) in a context with an idle slot holding a GPU buffer; the call it waits
    // for ends: counted out under c's lock (as freeOrKeep's ending does), which it lets go only as it returns, here 50
    // ms later. The waiter, alone by the count from the count-out on, calls freeOrKeep(idle) after its turn, as a write
    // short of memory for nvCOMP's start does: it must get its turn only once c's lock is free, and then free the idle
    // slot's buffer. Through the commit before, the turn came while the lock was still held, freeOrKeep's try of it
    // failed and it returned false with nothing freed
    {
        Ctx* pk = nullptr;
        thrown(a, C, &pk);
        if(pk){
            Ctx &ck = *pk;
            {
                std::lock_guard<std::mutex> g(ck.m);
                ck.laterDev.clear();
                ck.laterHost.clear();
            }
            const int before = ck.inFlight.load();
            Slot &idleK = idleSlot(ck);
            const uint64_t idleKDec = (uint64_t)idleK.dec;
            freed.clear();
            std::atomic<bool> got{false}, res{false};
            std::atomic<long> waitedMs{-1};
            {
                CtxCall o;
                o.enter(ck);
                std::thread wt([&]{
                    CtxCall w;
                    w.enter(ck);
                    RoomTurn turn(a);
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool g = turn.wait(ck, 5.0);
                    waitedMs = (long)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-t0).count();
                    got = g;
                    if(g){
                        std::vector<uint64_t> dev, host;
                        res = freeOrKeep(a, ck, dev, host, nullptr, nullptr, true);
                    }
                });
                while(ck.waiting.load() < 1) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                {
                    std::lock_guard<std::mutex> g(ck.m);
                    o.out(ck);
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
                wt.join();
            }
            const bool idleFreed = wasFreed(idleKDec, C) && !idleK.dec;
            check(before == 0 && got.load() && waitedMs.load() >= 60 && res.load() && idleFreed && ck.inFlight.load() == 0,
                  "K5 a call waiting for its turn while the ending call, counted out, still holds c's lock: the turn comes once the lock "
                  "is let go and its freeOrKeep frees the idle slot's buffer (turn "+std::string(got.load() ? "had" : "not had")+" after "+
                  std::to_string(waitedMs.load())+" ms; "+(res.load() ? "freed" : "kept")+"; idle buffer "+(idleFreed ? "freed" : "still there")+
                  "; "+std::to_string(ck.inFlight.load())+" under way after)");
        }
        else check(false, "K5 context C");
    }
    // L10
    {
        auto asked = [&](const bool turnHad){
            RoomTurn t(a);
            std::string got;
            bool waited = false;
            t.held = turnHad;
            for(const int64_t c0 : {5, 7, 5, 7, 5, 7}){
                const bool may = t.mayWait(waited, c0);
                got += may ? '1' : '0';
                if(may){ waited = true; t.waitedAt = c0; }
            }
            t.held = false;
            return got;
        };
        const std::string with = asked(true), without = asked(false);
        check(with == "110000" && without == "100000", "L10 a call asking at chunks 5, 7, 5, 7, 5, 7 may wait "+with+" with its turn, "+without+" without");
        RoomTurn t(a);
        std::string got;
        bool waited = false;
        t.held = true;
        for(int i = 0; i < 6; i++){
            if(i == 2) t.onCpuNow(true);
            if(i == 4) t.onCpuNow(false);
            const bool may = t.mayWait(waited, 5);
            got += may ? '1' : '0';
            if(may){ waited = true; t.waitedAt = 5; }
        }
        t.held = false;
        check(got == "101000", "L10 a call asking at chunk 5 twice, twice once a codec of it went to the CPU, twice more: may wait "+got);
    }
    // L11
    {
        Ctx c;
        CtxCall self;
        self.enter(c);
        auto secondsSince = [](const std::chrono::steady_clock::time_point t0){ return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count(); };
        auto secondsOf = [&](const std::function<void()> &f){
            const auto t0 = std::chrono::steady_clock::now();
            f();
            return secondsSince(t0);
        };
        bool r1 = false, r2 = true, r3 = false;
        double s1 = 0, s2 = 0, s3 = 0, sum = 0;
        {
            RoomTurn t(a);
            c.inFlight++;
            // (the clock started before the thread that ends the wait: on a busy CPU the wait may begin after it)
            const auto t0 = std::chrono::steady_clock::now();
            std::thread ends([&](){ std::this_thread::sleep_for(std::chrono::milliseconds(200)); c.inFlight--; });
            r1 = t.wait(c, 0.6);
            s1 = secondsSince(t0);
            ends.join();
            c.inFlight++;
            s2 = secondsOf([&](){ r2 = t.wait(c, 0.6); });
            c.inFlight--;
            sum = t.waits.turn;
            s3 = secondsOf([&](){ r3 = t.wait(c, 0.6); });
        }
        const bool clear = c.waiting.load() == 0 && c.roomWanted.load() == 0 && c.turnWaits.load() == 3;
        check(r1 && s1 > 0.15 && !r2 && s1+s2 > 0.55 && s1+s2 < 0.7 && sum > 0.55 && sum < 0.7 && r3 && s3 < 0.1 && clear,
              "L11 a call's waits share one limit of 0.6 s: had after "+std::to_string(s1)+" s, given up after "+std::to_string(s2)+" s more ("+
              std::to_string(sum)+" in all), and with no time left had at once with no other call under way ("+std::to_string(s3)+" s)");
        // (with a wait for the growth lock between two for the turn; then the limit 0)
        // (and inside another read's question: false at once with others under way, nothing counted, the gate not raised; and the gate
        // passed while another call holds it up)
        {
            RoomTurn t(a);
            const int64_t n0 = c.turnWaits.load();
            c.inFlight++;
            insideQuestion() = true;
            bool had = true;
            const double inS = secondsOf([&](){ had = t.wait(c, 0.6); });
            const bool none = c.turnWaits.load() == n0 && c.roomWanted.load() == 0 && c.waiting.load() == 0;
            c.roomWanted++;
            const double gateS = secondsOf([&](){ roomGate(c, 0.6); });
            insideQuestion() = false;
            const double outS = secondsOf([&](){ roomGate(c, 0.1); });
            c.roomWanted--;
            c.inFlight--;
            check(!had && inS < 0.1 && none && gateS < 0.1 && outS > 0.09, "L11 inside another read's question a call has no turn, at once ("+std::to_string(inS)+
                  " s), and passes the entry gate ("+std::to_string(gateS)+" s; outside it waited its "+std::to_string(outS)+" s)");
        }
        double firstS = 0, lockS = 0, turnS = 0, zeroLock = 0, zeroTurn = 0;
        bool l1 = true, l2 = true, z1 = true, z2 = false;
        {
            std::unique_lock<std::mutex> busyLock(c.growM);
            RoomTurn t(a);
            c.inFlight++;
            std::thread ends([&](){ std::this_thread::sleep_for(std::chrono::milliseconds(200)); c.inFlight--; });
            t.wait(c, 0.6);
            firstS = t.waits.turn;   // (0.2 s, or longer on a busy CPU: the lock's wait is that much shorter)
            ends.join();
            {
                NvStartGuard g;
                lockS = secondsOf([&](){ l1 = g.take(c, t.waits, 0.6, 30); });
            }
            c.inFlight++;
            turnS = secondsOf([&](){ l2 = t.wait(c, 0.6); });
            c.inFlight--;
        }
        {
            std::unique_lock<std::mutex> busyLock(c.growM);
            RoomTurn t(a);
            {
                NvStartGuard g;
                zeroLock = secondsOf([&](){ z1 = g.take(c, t.waits, 0, 0.3); });
            }
            c.inFlight++;
            const auto t0 = std::chrono::steady_clock::now();
            std::thread ends([&](){ std::this_thread::sleep_for(std::chrono::milliseconds(700)); c.inFlight--; });
            z2 = t.wait(c, 0);
            zeroTurn = secondsSince(t0);
            ends.join();
        }
        check(!l1 && firstS+lockS > 0.55 && firstS+lockS < 0.7 && !l2 && turnS < 0.1 && !z1 && zeroLock > 0.25 && zeroLock < 0.4 && z2 && zeroTurn > 0.6,
              "L11 the growth lock in the same limit: after "+std::to_string(firstS)+" s for the turn given up after "+std::to_string(lockS)+" s, the next turn after "+
              std::to_string(turnS)+"; with the limit 0 the lock after its default of 0.3 ("+std::to_string(zeroLock)+"), the turn never (had after "+
              std::to_string(zeroTurn)+")");
    }
    // The growth lock (L1 to L8), against a driver that keeps the kernels' memory
    {
        const size_t mb = (size_t)1 << 20;
        struct Area {
            size_t freeB, size;
            bool there;
            std::vector<std::string> log;
            std::vector<int> answers;     // (the next launches' answers, before the model's)
            int grid = 0;                 // (the last launch's blocks)
            size_t module = 38;           // (what a module's load enlarges it by, MiB)
            int refuse = 0;               // (the next load's error)
            size_t taken = 0;             // (what other code takes as a load fails, bytes)
        };
        static Area m{};
        static Api t8{};
        t8.cuGetErrorString = +[](CUresult, const char** s8) -> CUresult { *s8 = "a stand-in error"; return 0; };
        t8.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { m.log.push_back("free"); *f = m.freeB; *tot = (size_t)80 << 30; return 0; };
        t8.cuMemAlloc = +[](CUdeviceptr* p, size_t n) -> CUresult {
            m.log.push_back("alloc "+std::to_string(n >> 20));
            if(n > m.freeB) return (CUresult)2;
            m.freeB -= n;
            *p = nextPtr;
            nextPtr += 0x1000;
            return 0;
        };
        t8.cuMemFree = +[](CUdeviceptr) -> CUresult { m.log.push_back("release"); return 0; };
        t8.cuMemFreeHost = +[](void*) -> CUresult { return 0; };
        t8.cuLaunchKernel = +[](CUfunction, unsigned int gx, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                CUstream, void**, void**) -> CUresult {
            m.log.push_back("launch");
            m.grid = (int)gx;
            if(!m.answers.empty()){
                const int r = m.answers.front();
                m.answers.erase(m.answers.begin());
                return (CUresult)r;
            }
            if(m.there) return 0;
            if(m.freeB < m.size) return (CUresult)2;
            m.freeB -= m.size;
            m.there = true;
            return 0;
        };
        t8.cuModuleLoadDataEx = +[](CUmodule* p, const void* ptx, unsigned int, int*, void**) -> CUresult {
            m.log.push_back("load");
            if(!std::strstr(static_cast<const char*>(ptx), "vprintf")) return (CUresult)218;
            int r = m.refuse;
            m.refuse = 0;
            if(!r && m.freeB < (m.module << 20)) r = 2;
            if(r && m.there){ m.there = false; m.freeB += m.size; }
            if(r) m.freeB -= m.taken;
            if(r) return (CUresult)r;
            m.freeB -= m.module << 20;
            m.size += m.module << 20;
            *p = (CUmodule)(uintptr_t)0x71;
            return 0;
        };
        auto fresh = [&](const size_t freeMiB, const bool there){ m = Area{freeMiB*mb, 250*mb, there, {}, {}, 0, 38, 0, 0}; };
        auto logged = [&](){ std::string t; for(const auto &l : m.log) t += (t.empty() ? "" : ", ")+l; return t; };
        auto seconds = [](const std::chrono::steady_clock::time_point t0){
            return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        };
        // (a reservation of 4 and 8 MiB where nothing is there, or of nothing: what it threw, if anything)
        struct Got { bool memory = false, busy = false; uint64_t need = 0, extra = 0; bool area = false; std::string log, busyWhy; bool holds = false; };
        auto reserve = [&](Ctx &c, Plan &p, const bool grows){
            CUdeviceptr q[2] = {0, 0};
            size_t h[2] = {0, 0};
            CUdeviceptr* const pp[2] = {&q[0], &q[1]};
            size_t* const hh[2] = {&h[0], &h[1]};
            const size_t need[2] = {grows ? 4*mb : 0, grows ? 8*mb : 0};
            std::vector<uint64_t> dev, host;
            bool freedR = false;
            Got g;
            try{ reserveDevice(&t8, c, pp, hh, need, 2, false, dev, host, freedR, p.p); }
            catch(const NoGpuMemory &e){ g.memory = true; g.need = e.need; g.extra = e.extra; g.area = e.area; }
            catch(const StartBusy &e){ g.busy = true; g.busyWhy = e.what(); }
            g.log = logged();
            g.holds = p.g.holds();
            return g;
        };
        // L1
        {
            Ctx c;
            bool second = true, let = false, later = false, still = false;
            double waited = 0;
            {
                NvStartGuard g1;
                CallWaits w1;
                g1.take(c, w1, 10, 10);
                std::thread other([&](){
                    NvStartGuard g2;
                    CallWaits w2;
                    const auto t0 = std::chrono::steady_clock::now();
                    second = g2.take(c, w2, 0.2, 10);
                    waited = seconds(t0);
                    // (let go after it was not had: nothing happens, the first still holds it)
                    g2.release();
                    still = !g2.holds() && !c.growM.try_lock();
                });
                other.join();
                still = still && g1.holds();
            }
            try{
                NvStartGuard g3;
                CallWaits w3;
                g3.take(c, w3, 10, 10);
                throw Fail("an error");
            }
            catch(const Fail&){
                let = c.growM.try_lock();
                if(let) c.growM.unlock();
            }
            {
                NvStartGuard g4;
                CallWaits w4;
                later = g4.take(c, w4, 0.2, 10) && w4.lock == 0 && g4.take(c, w4, 0.2, 10);
            }
            check(!second && waited > 0.18 && waited < 0.35 && still && let && later, "L1 a second taker of the growth lock gives up after "+std::to_string(waited)+
                  " s of its 0.2, and its release lets go of nothing ("+std::to_string(still)+"); an exception lets the lock go ("+std::to_string(let)+"); free, it is had at once ("+std::to_string(later)+")");
        }
        // L2, L3
        {
            Ctx c;
            fresh(100, true);
            Plan p;
            const Got g = reserve(c, p, true);
            check(!g.memory && g.log == "launch, free, alloc 4, alloc 8" && g.holds, "L2 a growing reservation's driver calls: "+g.log);
            p.g.release();
            fresh(100, true);
            std::unique_lock<std::mutex> busyLock(c.growM);
            Plan p2(zstdOnly, -1, 0.2, 0.2);
            c.nvDec[Zstd] = NvStarted;
            std::atomic<bool> held{true};
            Got g2;
            std::thread other([&](){ g2 = reserve(c, p2, false); held = p2.g.holds(); });
            other.join();
            check(!g2.memory && !g2.busy && g2.log.empty() && !held && p2.w.lock == 0,
                  "L3 a reservation with nothing to grow or start, the lock held by another: driver calls '"+g2.log+"', waited "+std::to_string(p2.w.lock)+" s");
        }
        // L4
        {
            Ctx c;
            c.sms = 80;
            fresh(100, true);
            m.refuse = 2;
            Plan p(zstdOnly);
            const Got g1 = reserve(c, p, true);
            const bool ok1 = g1.memory && !g1.area && g1.extra == 56*mb && g1.need == 68*mb && c.startMod == StartModNotYet && !c.startModule &&
                             g1.log == "launch, free, free, load, launch, free" && m.there && c.nvDec[Zstd] == NvNotUsed;
            p.g.release();
            m.log.clear();
            const Got g2 = reserve(c, p, true);
            const bool ok2 = !g2.memory && c.startMod == StartModLoaded && c.startModule && nvStartExtra(c, zstdOnly, -1) == 16*mb && g2.holds &&
                             g2.log == "launch, free, free, load, free, alloc 4, alloc 8";
            p.g.release();
            m.log.clear();
            const Got g3 = reserve(c, p, true);
            const bool ok3 = !g3.memory && g3.log == "launch, free, alloc 4, alloc 8";
            Ctx l, n;
            l.sms = n.sms = 80;
            fresh(100, true);
            Plan pl(lz4Only);
            const Got g4 = reserve(l, pl, true);
            const bool ok4 = !g4.memory && l.startMod == StartModNotYet && g4.log == "launch, free, alloc 4, alloc 8";
            fresh(100, true);
            m.module = 0;
            Plan pn(zstdOnly);
            const Got g5 = reserve(n, pn, true);
            const bool ok5 = !g5.memory && n.startMod == StartModNoGrowth && nvStartExtra(n, zstdOnly, -1) == 56*mb;
            check(ok1 && ok2 && ok3 && ok4 && ok5, "L4 the module's load refused: "+g1.log+" ("+std::to_string(g1.need >> 20)+" MiB, "+
                  std::to_string(g1.extra >> 20)+" of it the start's); again: "+g2.log+"; a third: "+g3.log+"; lz4: "+g4.log+
                  "; no fall of the free memory "+std::to_string(ok5));
        }
        // L7
        {
            Ctx c;
            c.sms = 80;
            fresh(100, true);
            m.refuse = 209;
            Plan p(zstdOnly);
            const Got g = reserve(c, p, true);
            const bool okThere = m.there;
            Ctx d;
            d.sms = 80;
            fresh(100, true);
            m.refuse = 209;
            m.taken = 200*mb;
            Plan q(zstdOnly);
            const Got g1 = reserve(d, q, true);
            const bool ok1 = g1.memory && !g1.area && g1.extra == 56*mb && g1.need == 68*mb && g1.log == "launch, free, free, load, launch, free" &&
                             d.startMod == StartModNone && !d.startModule && d.nvDec[Zstd] == NvNotUsed && !m.there;
            q.g.release();
            m.log.clear();
            const Got g2 = reserve(d, q, true);
            const bool ok2 = g2.memory && g2.area && g2.log == "launch, free" && d.nvDec[Zstd] == NvNotUsed;
            q.g.release();
            m.log.clear();
            m.freeB += m.taken;
            const Got g3 = reserve(d, q, true);
            const bool ok3 = !g3.memory && g3.log == "launch, free, alloc 4, alloc 8" && m.there && g3.extra == 0;
            check(!g.memory && okThere && c.startMod == StartModNone && !c.startModule && nvStartExtra(c, zstdOnly, -1) == 56*mb &&
                  g.log == "launch, free, free, load, launch, alloc 4, alloc 8" && ok1 && ok2 && ok3, "L7 the module's load answers another error: "+g.log+
                  "; the kernels' memory "+(okThere ? "there" : "NOT there")+", the reserve "+std::to_string(nvStartExtra(c, zstdOnly, -1) >> 20)+
                  " MiB; that room taken by other code: "+(g1.memory ? "short of "+std::to_string(g1.need >> 20)+" MiB" : std::string("NOT short"))+": "+
                  g1.log+"; again: "+(g2.area ? "the kernels' own memory" : "NOT the kernels' own memory")+": "+g2.log+"; given back: "+g3.log);
        }
        // L9
        {
            std::string got;
            for(const bool eager : {false, true}){
                Ctx c;
                c.sms = 80;
                c.eager = eager;
                for(const int mod : {(int)StartModNotYet, (int)StartModNone, (int)StartModNoGrowth, (int)StartModLoaded}){
                    c.startMod = mod;
                    got += std::to_string(nvStartNeed(c, true) >> 20)+"/"+std::to_string(nvStartNeed(c, false) >> 20)+" ";
                }
            }
            check(got == "56/16 56/16 56/16 16/16 80/80 80/80 80/80 40/40 ", "L9 nvStartNeed, zstd's decompressor and the others (MiB; module not tried, "
                  "not to be had, no fall seen, loaded; lazy, then eager loading): "+got);
        }
        // L5
        {
            Ctx c;
            c.sms = 80;
            fresh(100, false);
            Plan p;
            const Got g = reserve(c, p, true);
            const std::string text = noMemoryText(a, &cb, "read", NoGpuMemory(g.need, 100*mb, false, false, 0, g.area), false, false, false);
            check(g.memory && g.area && g.need == 260*mb && !g.extra && g.log == "launch, free" &&
                  text.find("Not enough GPU memory for this read (260 MiB more needed, 100 MiB free, for the GPU kernels' own memory): ") != std::string::npos,
                  "L5 the kernels' memory lost and no room for it: "+g.log+"; "+text.substr(0, 130));
        }
        // L6
        {
            Ctx c;
            void* args[1] = {nullptr};
            auto run = [&](const std::vector<int> &answers, const bool heldBefore, std::string &err, bool &area, bool &holds){
                fresh(100, true);
                m.answers = answers;
                Plan p(nullptr, -1, 0.5, 0.5);
                if(heldBefore) p.g.take(c, p.w, 1, 1);
                err.clear();
                area = false;
                try{ launchKernel(&t8, c, p.p, nullptr, 7, args, "cuLaunchKernel (test)"); }
                catch(const NoGpuMemory &e){ area = e.area; err = "memory"; }
                catch(const Fail &e){ err = e.what(); }
                holds = p.g.holds();
                return (int)std::count(m.log.begin(), m.log.end(), std::string("launch"));
            };
            std::string e1, e2, e3, e4, e5;
            bool a1, a2, a3, a4, a5, h1, h2, h3, h4, h5;
            const int n1 = run({2, 0}, false, e1, a1, h1), n2 = run({2, 2}, false, e2, a2, h2), n3 = run({2, 0}, true, e3, a3, h3),
                      n4 = run({400}, false, e4, a4, h4), n5 = run({0}, false, e5, a5, h5);
            const bool free = c.growM.try_lock();
            if(free) c.growM.unlock();
            check(n1 == 2 && e1.empty() && !h1 && n2 == 2 && e2 == "memory" && a2 && !h2 && n3 == 2 && e3.empty() && h3 && n4 == 1 && !a4 && !h4 &&
                  e4 == gpuText("cuLaunchKernel (test): a stand-in error") && n5 == 1 && e5.empty() && m.grid == 7 && free,
                  "L6 launchKernel: out of memory once "+std::to_string(n1)+" launches '"+e1+"'; twice "+std::to_string(n2)+" '"+e2+"' area "+
                  std::to_string(a2)+"; the lock held before "+std::to_string(n3)+" '"+e3+"', still held "+std::to_string(h3)+"; another status "+
                  std::to_string(n4)+" '"+e4+"'; launched at once "+std::to_string(n5));
        }
        // L12 to L14 (whether the growth lock is held by the launching thread's call: asked from another thread)
        {
            static std::mutex* growth = nullptr;
            static std::vector<bool> lockedAt;
            const auto plainLaunch = t8.cuLaunchKernel;
            static CUresult (*next)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                    CUstream, void**, void**) = nullptr;
            next = plainLaunch;
            t8.cuLaunchKernel = +[](CUfunction f, unsigned int gx, unsigned int gy, unsigned int gz, unsigned int bx, unsigned int by, unsigned int bz,
                                    unsigned int sh, CUstream s, void** p, void** x) -> CUresult {
                bool locked = true;
                std::thread([&](){ if(growth->try_lock()){ locked = false; growth->unlock(); } }).join();
                lockedAt.push_back(locked);
                return next(f, gx, gy, gz, bx, by, bz, sh, s, p, x);
            };
            auto locks = [&](){ std::string t; for(const bool l : lockedAt) t += l ? '1' : '0'; return t; };
            // (a codec that has started, nvCOMP answering 1000; the kernels' memory lost, freeMiB free; the lock held before or not)
            auto again = [&](const size_t freeMiB, const bool heldBefore){
                Ctx c;
                c.sms = 80;
                c.nvDec[LZ4] = NvStarted;
                growth = &c.growM;
                lockedAt.clear();
                fresh(freeMiB, false);
                t8.nvStale = false;
                Plan p(lz4Only, -1, 0.5, 0.5);
                if(heldBefore) p.g.take(c, p.w, 1, 1);
                std::string t;
                try{ t = nvCallAgain(&t8, c, p.p, c.nvDec[LZ4], 1000, "lz4 decompressor") ? "again" : "not again"; }
                catch(const NoGpuMemory &e){ t = e.area ? "area" : "memory"; }
                t += ", launches under the lock "+locks()+(m.there ? ", back" : ", not back")+(p.g.holds() ? ", held" : ", let go");
                return t+(c.nvDec[LZ4] == NvStarted ? "" : ", STATE CHANGED");
            };
            const std::string a1 = again(300, false), a2 = again(100, false), a3 = again(300, true);
            check(a1 == "again, launches under the lock 1, back, let go" && a2 == "area, launches under the lock 1, not back, let go" &&
                  a3 == "again, launches under the lock 1, back, held", "L12 nvCallAgain, a codec that has started, the kernels' memory lost: room for it: "+
                  a1+"; none: "+a2+"; the lock held before: "+a3);
            // L13
            std::string gone, relaunch;
            {
                Ctx c;
                growth = &c.growM;
                lockedAt.clear();
                fresh(300, false);
                Plan p(zstdOnly);
                p.g.take(c, p.w, 1, 1);
                startGone(&t8, c, p.p);
                gone = locks()+(m.there ? " back" : " not back")+(p.g.holds() ? " held" : " let go");
                lockedAt.clear();
                fresh(300, true);
                m.answers = {2, 0};
                void* args[1] = {nullptr};
                launchKernel(&t8, c, p.p, nullptr, 7, args, "cuLaunchKernel (test)");
                relaunch = locks()+(p.g.holds() ? " held" : " let go");
            }
            check(gone == "1 back let go" && relaunch == "01 let go", "L13 startGone: the kernels' memory "+gone+"; launchKernel's second launch is under the lock: "+relaunch);
            t8.cuLaunchKernel = plainLaunch;
            // L14
            Ctx c;
            CallWaits w;
            bool had = false, second = true;
            double first = 0, took = 0;
            {
                std::unique_lock<std::mutex> busyLock(c.growM);
                // (timed here, not taken from w: a wait that w does not count must show)
                std::thread other([&](){
                    NvStartGuard g;
                    const auto t0 = std::chrono::steady_clock::now();
                    had = g.take(c, w, 0.6, 10);
                    first = seconds(t0);
                });
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                busyLock.unlock();
                other.join();
            }
            {
                std::unique_lock<std::mutex> busyLock(c.growM);
                std::thread other([&](){
                    NvStartGuard g;
                    const auto t0 = std::chrono::steady_clock::now();
                    second = g.take(c, w, 0.6, 10);
                    took = seconds(t0);
                });
                other.join();
            }
            check(had && !second && w.lock > 0.55 && w.lock < 0.7 && first+took < 0.7, "L14 two waits for the growth lock within one limit of 0.6 s: the first had after "+std::to_string(first)+" s, the "
                  "second given up after "+std::to_string(took)+" s ("+std::to_string(w.lock)+" in all)");
        }
        // L15
        {
            Ctx c;
            c.sms = 80;
            fresh(0, true);
            Plan p(lz4Only);
            const Got g = reserve(c, p, false);
            const std::string alone = noMemoryText(a, &cb, "read", NoGpuMemory(260*mb, 1, false, false, 0, true), false, false, false),
                              lentT = noMemoryText(a, &cb, "read", NoGpuMemory(260*mb, 1, false, false, 0, true), false, false, false, true, 64*mb);
            const bool words = alone.find("for the GPU kernels' own memory): this call's own GPU buffers are freed as it ends") != std::string::npos &&
                               alone.find("could not free") == std::string::npos && lentT.find("ask that allocator") == std::string::npos &&
                               lentT.find("torch.cuda.empty_cache()") != std::string::npos &&
                               lentT.rfind("GPU: Not enough GPU memory for this read (260 MiB more needed, 0 MiB free, for the GPU kernels' own memory", 0) == 0;
            check(g.memory && g.extra == 16*mb && g.log == "launch, free", "L15 nothing free on the device, the buffers there and lz4's decompressor to start: "+
                  std::string(g.memory ? "short of " : "NOT short, ")+std::to_string(g.extra >> 20)+" MiB: "+g.log);
            check(words, "L16 the error for the kernels' own memory: "+alone+" | lent: "+lentT);
        }
        // L17
        {
            std::string got;
            bool ok = true;
            const std::string load = "free, load, free";
            for(const int kind : {0, 1, 2}){     // (buffers that grow; none; lz4, eager loading)
                const bool grows = kind != 1;
                const size_t start = (kind == 2 ? 80 : 56)*mb, buffers = grows ? 12*mb : 0;
                for(const size_t less : {(size_t)0, (size_t)4096}){
                    Ctx c;
                    c.sms = 80;
                    c.eager = kind == 2;
                    const bool* const dec = kind == 2 ? lz4Only : zstdOnly;
                    fresh(0, true);
                    m.freeB = buffers+start+1024*mb-less;
                    Plan p(dec);
                    const Got g = reserve(c, p, grows);
                    const bool loaded = less > 0;
                    const std::string want = std::string("launch, free")+(loaded ? ", "+load : "")+(grows ? ", alloc 4, alloc 8" : "");
                    const bool one = !g.memory && g.holds && g.log == want && c.startMod == (loaded ? StartModLoaded : StartModNotYet) &&
                                     (c.startModule != nullptr) == loaded && nvStartExtra(c, dec, -1) == start-(loaded ? 40*mb : 0);
                    if(!one) got += " (kind "+std::to_string(kind)+", "+std::to_string(less)+" less: "+g.log+"; startMod "+std::to_string(c.startMod.load())+
                                    ", reserve "+std::to_string(nvStartExtra(c, dec, -1) >> 20)+")";
                    ok = ok && one;
                    if(kind || loaded) continue;
                    p.g.release();
                    m.log.clear();
                    m.freeB = 100*mb;
                    const Got g2 = reserve(c, p, true);
                    const bool two = !g2.memory && g2.log == "launch, free, "+load+", alloc 4, alloc 8" && c.startMod == StartModLoaded;
                    if(!two) got += " (then little free: "+g2.log+")";
                    ok = ok && two;
                }
            }
            check(ok, "L17 the module not loaded with 1 GiB free beyond the buffers and the start's reserve, loaded with a page less"+got);
        }
        // L8
        {
            auto beside = [&](const bool starts, const double own, const bool* dec){
                Ctx c;
                c.sms = 80;
                fresh(20, true);
                c.startMod = StartModNone;
                std::unique_lock<std::mutex> busyLock(c.growM);
                Got g;
                std::thread other([&](){ Plan p(dec, -1, own, 10); g = reserve(c, p, true); });
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if(starts) c.nvDec[Zstd] = NvStarted;
                if(own > 1) busyLock.unlock();
                other.join();
                return g;
            };
            const Got started = beside(true, 10, zstdOnly), not1 = beside(false, 10, zstdOnly), late = beside(false, 0.2, zstdOnly),
                      lateGrow = beside(false, 0.2, nullptr);
            // (how long it waited, by the words: its limit of 0.2 s, or longer on a busy CPU, and not the default one of 10)
            const std::string busyWords = "another GPU call's first use of nvCOMP on this GPU was still under way after ";
            const double waited = late.busyWhy.find(busyWords) == 0 ? std::atof(late.busyWhy.c_str()+busyWords.size()) : 0;
            check(!started.memory && !started.busy && not1.memory && not1.extra == 56*mb && not1.need == 68*mb && late.busy && !late.memory && late.log.empty() &&
                  waited >= 0.2 && waited < 2 &&
                  !lateGrow.busy && !lateGrow.memory && lateGrow.log == "free, alloc 4, alloc 8" && !lateGrow.holds,
                  "L8 the reserve asked under the lock: the codec started meanwhile "+started.log+"; not started short of "+std::to_string(not1.need >> 20)+
                  " MiB; the lock not had: '"+late.busyWhy+"', and with nothing to start "+lateGrow.log);
        }
    }
    // P1 to P10
    {
        typedef Pool::Files Files;
        // (the most items under way at once, and whether each ran once: us of work, or of sleep, where given of those items only)
        struct Seen { int most; bool once; std::string err; };
        std::atomic<int> in{0}, peak{0};
        auto look = [&](Pool &p, const Files files, const int us, const bool sleeps, const int64_t bad = -1,
                        const std::function<bool(int64_t)> &only = [](int64_t){ return true; }){
            std::vector<std::atomic<int>> ran(128);
            for(auto &r : ran) r = 0;
            const std::string err = p.run(128, 128, [&](int64_t i){
                const int n = ++in;
                for(int was = peak; n > was && !peak.compare_exchange_weak(was, n);){}
                ran[i]++;
                if(!only(i));
                else if(sleeps) std::this_thread::sleep_for(std::chrono::microseconds(us));
                else for(const auto t = std::chrono::steady_clock::now(); std::chrono::steady_clock::now()-t < std::chrono::microseconds(us);){}
                in--;
                if(i == bad) throw Fail("item "+std::to_string(i));
            }, files);
            return Seen{peak.exchange(0), std::all_of(ran.begin(), ran.end(), [](const std::atomic<int> &r){ return r == 1; }), err};
        };
    #ifdef __linux__
        const bool limits = true;
    #else
        const bool limits = false;
    #endif
        // (never destroyed, as the library's: their threads wait on them)
        Pool &p = *new Pool(7), &all = *new Pool();
        // (runs of files in memory until the pool has come down to the few, at most n; how many)
        auto settle = [&](Pool &q, const Files files, const int n){ int k = 0; for(; k < n && !q.narrow(files); k++) look(q, files, 20, false); return k; };
        // (the most a run kept to the few has at once: the pool's 7 threads and the caller. More than that shows it was not kept to
        // them, which is what these checks ask; how many more depends on how fast a busy machine wakes threads)
        const int narrowMost = 8;
        // (30 ms each: on a loaded machine the threads take that long to start)
        const Seen first = look(p, Pool::Data, 30000, true);
        const int runs = settle(p, Pool::Data, 100);
        const bool few = p.narrow(Pool::Data) == limits;
        Seen two[2];
        {
            // (the most of both runs together: 7 and the two calling threads)
            std::thread other([&](){ two[1] = look(p, Pool::Data, 1000, false); });
            two[0] = look(p, Pool::Data, 1000, false);
            other.join();
        }
        const int most = std::max(two[0].most, two[1].most);
        check(first.most > narrowMost && first.once && few && two[0].once && two[1].once && (!limits || most <= 9),
              "P1 at first "+std::to_string(first.most)+" of 128 threads; files in memory, after "+std::to_string(runs)+" runs "+std::to_string(most)+" for two at once");
        settle(p, Pool::Data, 100);
        const Seen cold = look(p, Pool::Data, 30000, true);
        const bool wide = !p.narrow(Pool::Data);
        const Seen cold2 = look(p, Pool::Data, 30000, true);
        const int back = settle(p, Pool::Data, 100);
        const bool again = p.narrow(Pool::Data) == limits;
        int left = 0;
        for(int k = 0; k < 5; k++){
            // (the pool's threads asleep again, so that the run has to wake its few)
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            left = std::max(left, look(p, Pool::Data, 1000, false).most);
        }
        check(cold.most > narrowMost && cold.once && wide && cold2.most > narrowMost && cold2.once && again && left >= 4 && (!limits || left <= narrowMost),
              "P2 items that wait: "+std::to_string(cold.most)+" threads in the run that finds them, "+std::to_string(cold2.most)+" in the next; few again after "+
              std::to_string(back)+" runs: "+std::to_string(left));
        // (30 ms each, as for P1)
        const Seen host = look(p, Pool::NoFiles, 30000, true, 5);
        // (6 runs of files in memory: on Linux 4 bring a pool with a limit down to its few. Asked before the next run, whose items wait)
        const bool never = settle(all, Pool::Data, 6) == 6;
        const Seen unlimited = look(all, Pool::Data, 30000, true);
        check(host.most > narrowMost && host.once && host.err == "item 5" && never && unlimited.most > narrowMost && !all.narrow(Pool::Data),
              "P3 no files: "+std::to_string(host.most)+" threads; no limit: "+std::to_string(unlimited.most)+(never ? "" : ", BUT few after files in memory")+"; an item's error: "+host.err);
        const bool unread = !p.narrow(Pool::Index) && p.narrow(Pool::Data) == limits;
        settle(p, Pool::Index, 100);
        const bool both = p.narrow(Pool::Index) == limits && p.narrow(Pool::Data) == limits;
        look(p, Pool::Data, 5000, true);
        const bool beside = !p.narrow(Pool::Index) && !p.narrow(Pool::Data);
        settle(p, Pool::Data, 100);
        const bool after = p.narrow(Pool::Index) == limits && p.narrow(Pool::Data) == limits;
        check(unread && both && beside && after, std::string("P4 shards' indexes ")+(unread ? "not yet read: every thread, the chunks few; " : "NOT READ: WRONG; ")+
              (both ? "read: few; " : "READ: WRONG; ")+(beside ? "every thread while the chunks wait; " : "WHILE THE CHUNKS WAIT: WRONG; ")+(after ? "few again after" : "AFTER: WRONG"));
        Pool &q = *new Pool(7), &r = *new Pool(7);
        // (which items wait, by their place and the run's number)
        const std::function<bool(int64_t, int64_t)> others = [](int64_t i, int64_t run){ return !Pool::looks(i, run); },
                                                    one = [](int64_t i, int64_t run){ return i < 16 && Pool::looks(i, run); };
        // (runs until few threads, at most 40; before each the threads wait for a CPU, more threads than CPUs working: time that a
        // look must not take for the item's, as it would if it did not ask for it as the item begins)
        auto until = [&](Pool &x, const std::function<bool(int64_t, int64_t)> &only){
            int k = 0;
            for(; k < 40 && !x.narrow(Pool::Data); k++){
                look(x, Pool::NoFiles, 300, false);
                look(x, Pool::Data, 500, true, -1, [&](int64_t i){ return only(i, k); });
            }
            return k;
        };
        const int passed = until(q, others), kept = until(r, one);
        // (that wait counts for 16 too: a run without any still leaves the next every thread)
        look(r, Pool::Data, 20, false);
        const Seen found = look(q, Pool::Data, 30000, true, -1, [&](int64_t i){ return others(i, passed); });
        check((passed < 40) == limits && kept == 40 && !r.narrow(Pool::Data) && found.most > narrowMost,
              "P5 waits at the 15 items of 16 not looked at: few threads after "+std::to_string(passed)+" runs, then "+std::to_string(found.most)+
              " in one that finds such a wait; at one of the 8 looked at: every thread for "+std::to_string(kept)+" runs of 40"+(r.narrow(Pool::Data) ? ", but few after one more" : ""));
        // (how often each of 1,024 items is looked at in 16 runs from any one on, and how many of each 16 items in a run)
        bool once = true;
        for(int64_t run = 0; run < 64; run++) for(int64_t i = 0; i < 1024; i++){
            int runs16 = 0, items16 = 0;
            for(int64_t k = 0; k < 16; k++){ runs16 += Pool::looks(i, run+k); items16 += Pool::looks(i/16*16+k, run); }
            once = once && runs16 == 1 && items16 == 1;
        }
        const int edge = until(*new Pool(7), [](int64_t i, int64_t){ return i%8 != 0; });
        check(once && edge == 40, std::string("P6 one item in each 16 looked at, and each item once in 16 runs")+(once ? "" : ": NO")+
              "; all but every 8th wait: every thread for "+std::to_string(edge)+" runs of 40");
        settle(p, Pool::Data, 100);
        // (asleep, not spinning, which would take every core of a small machine: an item is looked at only once it is through, so
        // that the run keeps to its few threads until all 8 are let go)
        std::atomic<bool> over{false};
        std::atomic<int> busy{0};
        std::thread files([&](){ p.run(128, 128, [&](int64_t i){ if(i < 8){ busy++; while(!over) std::this_thread::sleep_for(std::chrono::milliseconds(1)); } }, Pool::Data); });
        // (10 s at most: with the few threads lost the 8 never come)
        for(int k = 0; k < 10000 && busy < (limits ? narrowMost : 1); k++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        // (the case itself: the pool's runs of files begin with few, and those few are all taken)
        const int taken = busy;
        const bool full = taken >= (limits ? narrowMost : 1) && p.narrow(Pool::Data) == limits;
        const Seen beside2 = look(p, Pool::NoFiles, 30000, true);
        over = true;
        files.join();
        check(full && beside2.most > narrowMost && beside2.once, "P7 no files, beside a run with few threads: "+std::to_string(beside2.most)+" threads; "+
              std::to_string(taken)+" in the run beside"+(full ? "" : ", NOT the case to test"));
        // (short items of work, then one that sleeps for less time than those took together, in every run until every thread is asked for: found by
        // its own time, whatever its thread did before it. Up to 16 runs, as a thread's first such item may be missed)
        settle(p, Pool::Data, 100);
        int tries = 0;
        const bool from = p.narrow(Pool::Data) == limits;
        for(; tries < 16 && p.narrow(Pool::Data); tries++){
            p.run(1024, 128, [&](int64_t i){
                if(i%128 == 127) std::this_thread::sleep_for(std::chrono::microseconds(300));
                else for(const auto t = std::chrono::steady_clock::now(); std::chrono::steady_clock::now()-t < std::chrono::microseconds(30);){}
            }, Pool::Data);
        }
        check(from && !p.narrow(Pool::Data), std::string("P8 items that wait 0.3 ms among many short ones: ")+(p.narrow(Pool::Data) ? "NOT FOUND in " : "found in ")+std::to_string(tries)+" runs");
    #ifdef __linux__
        // (all on one CPU: each item sleeps for a moment, computes for longer than that and waits longest for the CPU, which the others have.
        // It computes for 400 us of its thread's own time: by the wall clock one that lost the CPU at its start would be done as it came back, having slept for longer
        // than it computed, which is what the pool takes for a wait. Now and then one still counts as waiting: in every run where the time waited for the CPU
        // is not taken off. 10 runs in which no item lost its CPU to something outside of this system while it computed, where it can neither sleep nor wait for a
        // lock: time that the kernel counts neither as its own nor as waited for the CPU. So it is where a virtual machine's CPU is taken away or the whole program is
        // stopped, and the pool cannot tell that from a wait for the storage. A pool that holds its threads up between the items is judged. Up to 150 runs for the 10.
        // Where the CPU is lost often, runs that lost it between two such loops are left among the 10, and more than 5 fail there too: the line says how many were left out,
        // and in how many items the moment of sleep took over 300 us, which where nothing takes the CPU away are a few at most.
        // Not where the kernel does not tell it)
        {
            const auto ns = [](clockid_t c){ timespec t{}; clock_gettime(c, &t); return (int64_t)t.tv_sec*1000000000+t.tv_nsec; };
            // (how long this thread has waited for a CPU; -1: not told)
            const auto queued = [](){ std::ifstream f("/proc/thread-self/schedstat"); int64_t ran = 0, q = 0; return (f >> ran >> q) && ran ? q : int64_t(-1); };
            // (what other machines had of this CPU meanwhile, in ticks, where the kernel tells it)
            const auto stolen = [](int c){
                std::ifstream f("/proc/stat");
                for(std::string l; std::getline(f, l);){
                    std::istringstream w(l);
                    std::string name;
                    long v = 0;
                    if(w >> name && name == "cpu"+std::to_string(c)){ for(int k = 0; k < 8; k++) w >> v; return v; }
                }
                return 0L;
            };
            const bool told = queued() >= 0;
            int unsettled = 0, taken9 = 0, judged = 0, gone = 0;
            long steal = 0;
            std::atomic<int> late{0};   // (items whose moment of sleep took over 300 us, the wait for a CPU aside)
            std::thread one9([&](){
                cpu_set_t may, cpu;
                CPU_ZERO(&may);
                CPU_ZERO(&cpu);
                int c = 0;
                if(!sched_getaffinity(0, sizeof(may), &may)) while(c < CPU_SETSIZE-1 && !CPU_ISSET(c, &may)) c++;
                CPU_SET(c, &cpu);
                sched_setaffinity(0, sizeof(cpu), &cpu);
                steal = stolen(c);
                // (its threads are started by this one, and so stay on its CPU)
                Pool &s = *new Pool(7);
                for(int k = 0; k < 150 && judged < 10; k++){
                    for(int n = 0; n < 100 && !s.narrow(Pool::Data); n++) look(s, Pool::Data, 20, false);
                    unsettled += !s.narrow(Pool::Data);
                    std::atomic<bool> away{false};
                    s.run(128, 128, [&](int64_t){
                        const int64_t asked = queued(), slept = ns(CLOCK_MONOTONIC);
                        std::this_thread::sleep_for(std::chrono::microseconds(1));
                        // (the wait is asked for before and after the clocks: one in between makes the difference smaller, never larger)
                        const int64_t before = queued(), from = ns(CLOCK_MONOTONIC), own = ns(CLOCK_THREAD_CPUTIME_ID);
                        if(from-slept-(before-asked) > 300000) late++;
                        int64_t did = 0;
                        while((did = ns(CLOCK_THREAD_CPUTIME_ID)-own) < 400000){}
                        const int64_t took = ns(CLOCK_MONOTONIC)-from;
                        if(took-did-(queued()-before) > 250000) away = true;
                    }, Pool::Data);
                    if(told && away){ gone++; continue; }
                    judged++;
                    taken9 += !s.narrow(Pool::Data);
                }
                steal = stolen(c)-steal;
            });
            one9.join();
            const std::string beside = " (the CPU was taken away in "+std::to_string(gone)+" more; steal "+std::to_string(steal)+" ticks; "+std::to_string(late.load())+" sleeps over 300 us)";
            if(told && !unsettled && judged < 10)
                unjudged++, std::printf("NOT JUDGED  P9 items that wait for a CPU, not for the storage: taken for the latter in %d of %d runs%s\n", taken9, judged, beside.c_str());
            else check(!told || (!unsettled && taken9 <= 5), "P9 items that wait for a CPU, not for the storage: taken for the latter in "+std::to_string(taken9)+" of 10 runs"+(gone || steal || taken9 > 5 ? beside : "")+
                       (unsettled ? ", BUT not begun with few threads" : "")+(told ? "" : " (the kernel does not tell)"));
        }
    #endif
    #ifdef __linux__
        // (on one thread, the other busy with the first item: 16 short ones, half of them asleep for about 20 us, as threads that read one
        // page of a tmpfs are, then one that computes. No more than these: every item that did not wait takes one off what a wait left.
        // Up to 160 runs for 40 whose sleeps ended within 45 us: one that took over 50 is no short item)
        {
            Pool &s = *new Pool(1);
            int unsettled = 0, taken10 = 0, judged = 0;
            for(int k = 0; k < 160 && judged < 40; k++){
                // (for two threads, as below: a run for 128 starts as many, and one that has not been asked before counts all the time it ever waited for a CPU)
                for(int n = 0; n < 100 && !s.narrow(Pool::Data); n++) s.run(128, 2, [](int64_t){
                    for(const auto t = std::chrono::steady_clock::now(); std::chrono::steady_clock::now()-t < std::chrono::microseconds(20);){}
                }, Pool::Data);
                unsettled += !s.narrow(Pool::Data);
                std::atomic<bool> through{false}, slow{false};
                s.run(18, 2, [&](int64_t i){
                    const auto t = std::chrono::steady_clock::now();
                    if(i && i < 17 && i%2){
                        prctl(PR_SET_TIMERSLACK, 1);
                        std::this_thread::sleep_for(std::chrono::microseconds(15));
                        if(std::chrono::steady_clock::now()-t > std::chrono::microseconds(45)) slow = true;
                    }
                    // (the first until the last is through, 10 ms at most)
                    else while(!(i ? false : through.load()) && std::chrono::steady_clock::now()-t < std::chrono::microseconds(i ? i < 17 ? 2 : 100 : 10000)){}
                    if(i == 17) through = true;
                }, Pool::Data);
                if(slow) continue;
                judged++;
                taken10 += !s.narrow(Pool::Data);
            }
            if(judged < 20 && !unsettled) unjudged++, std::printf("NOT JUDGED  P10 an item that computes behind short ones that slept: this machine sleeps too long (%d of 160 runs left)\n", judged);
            else check(!unsettled && 8*taken10 <= judged, "P10 an item that computes behind short ones that slept: taken for one that waits in "+std::to_string(taken10)+" of "+std::to_string(judged)+" runs"+(unsettled ? ", BUT not begun with few threads" : ""));
        }
    #endif
    }
    // T1
    {
        const uint64_t P = PlacePiece;
        const bool whole = placePieces(0, false) == 1 && placePieces(1, false) == 1 && placePieces(P, false) == 1 && placePieces(uint64_t(1) << 33, true) == 1;
        const bool cut = placePieces(P+1, false) == 2 && placePieces(2*P, false) == 2 && placePieces(128*128*128, false) == 32 &&
                         placePieces(uint64_t(1) << 33, false) == uint64_t(1) << 17;
        check(whole && cut, "T1 rows of the placing table: a block of up to 65,536 elements, and a shuffled one of any size, takes one ("+std::to_string(whole)+
              "); a larger one that is not shuffled a row for each 65,536 begun ("+std::to_string(cut)+")");
    }
    // (77: nothing failed, but not all could be judged on this machine, which is not passed: CTest says "Skipped", not "Passed")
    std::printf("%d of %d slot checks passed%s\n", total-failures, total, unjudged ? (", "+std::to_string(unjudged)+" NOT JUDGED").c_str() : "");
    return failures ? 1 : unjudged ? 77 : 0;
}
