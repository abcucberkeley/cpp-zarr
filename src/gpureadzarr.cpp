#include "gpureadzarr.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <thread>
#include <tuple>
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpu/gpurounds.h"
// (hidden: its functions are inline, and the library would export some of them and their tables, on Linux as symbols of which a
// process has only one. On Windows there is no such setting, and the names, in a namespace of this library, are harmless)
#define ZSTDWORK_NAMESPACE cppzarr_zstdwork
#define BORROWFORECAST_NAMESPACE cppzarr_zstdwork
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif
#include "gpu/zstdwork.h"
#define ZSTDCHECK_NAMESPACE cppzarr_zstdcheck
#include "gpu/zstdcheck.h"
#include "zstd.h"
#include "gpu/lz4walk.h"
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#include "gpu/gpuaskwhen.h"
#include "gpu/lender_form.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "pathutil.h"
#if defined(__GLIBCXX__)
// (abi::__forced_unwind: a thread cancelled while in a call unwinds through it, see the catch(...) below)
#include <cxxabi.h>
#endif
#ifdef _WIN32
// (without windows.h's min and max macros, which the std::min and std::max calls would expand)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#include <unistd.h>
#endif

using namespace czcuda;

namespace {

// ---------------------------------------------------------------- files
// A file read at offsets (pread; positioned ReadFile on Windows)
class File {
#ifdef _WIN32
    HANDLE h = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif
    int openErr = 0;
public:
    File(){}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File(){ close(); }
    bool open(const std::string &path){
    #ifdef _WIN32
        // (by its wide-character name: see pathutil.h)
        const std::wstring wide = widePath(path);
        h = wide.empty() ? INVALID_HANDLE_VALUE
                         : CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                       nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if(h != INVALID_HANDLE_VALUE) openErr = 0;
        else{
            const DWORD g = wide.empty() ? ERROR_FILE_NOT_FOUND : GetLastError();
            // (a file that another handle is in the way of: EBUSY, as the library's other opens report it,
            // see openFailure in pathutil.h)
            openErr = g == ERROR_FILE_NOT_FOUND || g == ERROR_PATH_NOT_FOUND ? ENOENT : g == ERROR_ACCESS_DENIED ? EACCES :
                      g == ERROR_TOO_MANY_OPEN_FILES ? EMFILE : g == ERROR_SHARING_VIOLATION || g == ERROR_LOCK_VIOLATION ? EBUSY : EIO;
        }
        return h != INVALID_HANDLE_VALUE;
    #else
        errno = 0;
        fd = openRetrying(path.c_str(), O_RDONLY | O_CLOEXEC);
        openErr = fd >= 0 ? 0 : errno;
        return fd >= 0;
    #endif
    }
    // Why its last open failed (an errno; see missingOnOpen)
    int openError() const { return openErr; }
    void close(){
    #ifdef _WIN32
        if(h != INVALID_HANDLE_VALUE) CloseHandle(h);
        h = INVALID_HANDLE_VALUE;
    #else
        if(fd >= 0) ::close(fd);
        fd = -1;
    #endif
    }
    int64_t size(){
    #ifdef _WIN32
        LARGE_INTEGER s;
        return GetFileSizeEx(h, &s) ? (int64_t)s.QuadPart : -1;
    #else
        struct stat st;
        return fstat(fd, &st) == 0 ? (int64_t)st.st_size : -1;
    #endif
    }
    bool readAt(uint64_t off, void* buf, uint64_t n){
        uint8_t* p = static_cast<uint8_t*>(buf);
        while(n > 0){
        #ifdef _WIN32
            OVERLAPPED o{};
            o.Offset = (DWORD)(off & 0xffffffffULL);
            o.OffsetHigh = (DWORD)(off >> 32);
            DWORD got = 0;
            const DWORD ask = (DWORD)std::min<uint64_t>(n, 1u << 30);
            if(!ReadFile(h, p, ask, &got, &o) || got == 0) return false;
            const uint64_t r = got;
        #else
            const ssize_t rr = pread(fd, p, n, (off_t)off);
            if(rr < 0 && errno == EINTR) continue;
            if(rr <= 0) return false;
            const uint64_t r = (uint64_t)rr;
        #endif
            p += r;
            off += r;
            n -= r;
        }
        return true;
    }
};

// ---------------------------------------------------------------- GPU buffers
// What CPPZARR_GPU_PROFILE says of a call's lent memory (GpuZarrScratch): its bytes, the most of it used, what the call
// needed, and the buffers the call made for itself alone; where none was lent to a caller that gave a lender, one word that says why
// (GpuZarrScratch::Reason) instead
std::string lentProfile(const GpuZarrScratch* scratch, const Lent &lent, const uint64_t own){
    if(!scratch) return "";
    const GpuZarrScratch::Lender* const l = lenderOf(scratch);
    if(!lent.room() && l){
        static const char* const why[] = {"nothing", "context", "memory", "size", "room", "capture", "aside", "thread", "threw", "off", "unread", "busy", "back", "not now", "ending"};
        return std::string(" | not lent: ")+(l->reason < sizeof(why)/sizeof(*why) && (l->reason || l->state != GpuZarrScratch::NotAsked) ? why[l->reason] : "unasked");
    }
    char t[200];
    std::snprintf(t, sizeof t, " | lent %.0f MiB%s: used %.0f, needed %.0f, made its own %.0f MiB", (double)lent.room()/1048576.0,
                  scratch->keep ? " (keep)" : "", (double)lent.used/1048576.0, (double)lent.needed/1048576.0, (double)own/1048576.0);
    return t;
}

// Where two parts lie in it at once, the second begins so many bytes at least behind the first one's decoded blocks
const size_t LentApart = size_t(1) << 20;
static_assert(LentApart == gpuask::Apart, "an offer for two parts at once is laid out as the reader lays them out");

// A slot's buffer for stored bytes of at least need bytes, keeping its first keep bytes (copied on
// stream s, the GDS reads' own, which then finishes); registered with cuFile when cf is given, so
// that GDS reads go straight into it. The buffer it outgrew goes to dev (see growDeviceLater, as for exact and
// NoGpuMemory, and for a context c marked "cannot tell": then let go only once the new one is made, of at least twice
// its size (grownBytesIn), so that those it outgrew there come to less than twice the largest need it grew for (or
// 1 MiB)).
void growComp(const Api* a, const Cufile* cf, Slot &sl, const size_t need, const size_t keep, CUstream s,
              std::vector<uint64_t> &dev, const bool exact = false, const Ctx* c = nullptr){
    if(need <= sl.compBytes) return;
    const bool marked = sl.comp && c && keepsBuffers(*c);
    // (the push first: if it throws, the slot is as it was, its buffer still registered)
    auto release = [&](){
        const uint64_t old = (uint64_t)sl.comp;
        dev.push_back(old);
        if(sl.compRegistered){
            if(const Cufile* c = cufile(nullptr)) c->bufDeregister((const void*)(uintptr_t)sl.comp);
        }
        sl.comp = 0;
        sl.compBytes = 0;
        sl.compRegistered = false;
    };
    if(sl.comp && !keep && !marked) release();
    // (the buffer outgrown goes to dev only after the new one is made: room for it first, see roomForOne)
    if(sl.comp) roomForOne(dev);
    const size_t n = grownBytesIn(need, sl.compBytes, exact, marked ? c : nullptr);
    CUdeviceptr p = 0;
    const CUresult r = a->cuMemAlloc(&p, n);
    if(r == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) throw NoGpuMemory(n, freeGpuMemory(a));
    ck(a, r, "Could not allocate GPU memory (cuMemAlloc)");
    if(sl.comp){
        if(keep){
            // (a failed copy: the new buffer to dev, in the room made for the outgrown one, which the slot keeps)
            try{
                ck(a, a->cuMemcpyDtoDAsync(p, sl.comp, keep, s), "cuMemcpyDtoDAsync");
                ck(a, a->cuStreamSynchronize(s), "cuStreamSynchronize");
            }
            catch(...){
                dev.push_back((uint64_t)p);
                throw;
            }
        }
        release();
    }
    sl.comp = p;
    sl.compBytes = n;
    sl.compRegistered = cf && cf->bufRegister((const void*)(uintptr_t)p, n, 0).err == 0;
}

// What the four GPU buffers of a part's slot hold once they are grown to need (reservePart)
uint64_t grownTo(const Slot &s, const size_t (&need)[4]){
    const size_t has[4] = {s.compBytes, s.decBytes, s.workBytes, s.tempBytes};
    uint64_t n = 0;
    for(int k = 0; k < 4; k++) n += need[k] > has[k] ? grownBytes(need[k], false) : has[k];
    return n;
}

// A slot's decode buffer, of need[1] bytes at least, made anew with room around it (gpuroom.h). Only with plenty of GPU memory free (roomNeeds), and what nvCOMP's
// start needs beside it.
// Else, or where the driver refuses, all stays as it is, as while another call makes buffers: never an error for want of memory
void makeRoom(const Api* a, Ctx &cx, Slot &slot, const size_t (&need)[4], const RoomWish &wish, std::vector<uint64_t> &dev, const GrowPlan &g,
              uint64_t &spare){
    // (spare: what is free beside the part's buffers with the room chosen; 0 where none is made)
    if(g.g.holds()) return;
    struct UnderWay {
        std::atomic<bool> &on;
        const bool mine;
        explicit UnderWay(std::atomic<bool> &o) : on(o), mine(!o.exchange(true)) {}
        ~UnderWay(){ if(mine) on = false; }
    } way(cx.roomUnderWay);
    if(!way.mine) return;
    const cppzarr_gpuroom::Calls calls = roomCalls(a);
    const size_t n = need[1] > slot.decBytes ? grownBytes(need[1], false) : slot.decBytes;
    const uint64_t makes = n+(need[0] > slot.compBytes ? grownBytes(need[0], false) : 0)+(need[2] > slot.workBytes ? grownBytes(need[2], false) : 0)+
                           (need[3] > slot.tempBytes ? grownBytes(need[3], false) : 0);
    // (the room asked for, else the least one, which leaves the read's later parts what they may still need: behind 0, not enough is free for either)
    const auto allowed = [&](){
        const uint64_t left = freeGpuMemory(a), beside = nvStartExtra(cx, g.dec, g.comp), holds = grownTo(slot, need);
        spare = 0;
        const auto plenty = [&](const RoomShape &s, const bool onePart, const uint64_t later){
            const uint64_t takes = rooms().takes(calls, cx.device, s.front, s.behind, s.pieces);
            const bool enough = left && left >= roomNeeds(onePart, s, takes, holds, makes)+later+beside;
            if(enough) spare = left > takes+makes ? left-takes-makes : 0;
            return enough;
        };
        const bool little = wish.least.behind && plenty(wish.least, true, wish.later);
        // (a read of one part with too little for the least one has too little for the other)
        if(wish.onePart && wish.least.behind && !little) return RoomShape();
        return plenty(wish.room, wish.onePart, 0) ? wish.room : little ? wish.least : RoomShape();
    };
    // (for the check of the device's first one: not the slot's stream, which may wait for the caller's work. Made where there is memory for the room, before the
    // growth lock is held, which is never while the context's is taken)
    const auto copyStream = [&](const bool make){
        std::lock_guard<std::mutex> l(cx.m);
        if(make && !cx.copyStream && a->cuStreamCreate(&cx.copyStream, 1 /* CU_STREAM_NON_BLOCKING */)) cx.copyStream = nullptr;
        return cx.copyStream;
    };
    CUstream copy = copyStream(false);
    if(!copy && allowed().behind) copy = copyStream(true);
    cppzarr_gpuroom::Ptr p = 0;
    roomForOne(dev);
    bool made = false;
    if(copy){
        std::unique_lock<std::mutex> grows(cx.growM, std::try_to_lock);
        if(!grows.owns_lock()) return;
        const RoomShape s = allowed();
        made = s.behind && !rooms().make(calls, cx.device, &cx, n, s.front, s.behind, s.pieces, p);
    }
    // (the growth lock is held across no wait: the check comes after it. Nothing in between can throw, so that the buffer is either the slot's or gone)
    const bool given = made;
    made = made && roomTaken(a, cx, p, copy, g.own, g.after, g.spent);
    if(given && !made && rooms().of(p, &rooms()).behind){
        // (its check was not seen to end: it is the rooms' own now, until that has)
        std::lock_guard<std::mutex> l(cx.m);
        cx.unseen = p;
    }
    roomAsked(cx, made);
    if(!made) spare = 0;
    if(!made) return;
    if(slot.dec) dev.push_back((uint64_t)slot.dec);
    slot.dec = p;
    slot.decBytes = n;
}

// A part's GPU buffers, made together before any of its GPU work is queued: the stored bytes and tables (total, the
// first keep of them there already: GDS), the decoded blocks, the streams' pointers and results (work) and nvCOMP's
// own (temp; 0: none). Throws NoGpuMemory when the GPU lacks the memory, before it makes any when the driver's count
// of free memory says so (in a context marked "cannot tell", growing as growDeviceLater says, and with nothing let go
// first). tight (a read short of GPU memory, with none of its GPU work queued): the buffers that are
// too small are let go first and freed, with the buffers of the context's idle slots,
// when no other call is under way (freeOrKeep; freed: whether they were). Nothing is asked of the driver when every
// buffer is big enough, as for every part of a read after the first of its size, and nothing of nvCOMP is left to start.
// g: as reserveDevice's (the start's reserve checked with the buffers, its guard taken after the tight frees and left held).
// wish: what the decode buffer is to have around it (makeRoom; not of a read short of GPU memory)
// left: what the driver said is free, less what the part takes, nvCOMP's start not counted (0: nothing asked, or it does not say).
// pages: refused too where less than a page for each of the four would stay free, as the driver gives whole pages: a large part, which can still go in
// smaller ones, and those, which can go on as any part short of memory
void reservePart(const Api* a, const Cufile* cf, Ctx &cx, Slot &slot, const size_t total, const size_t keep, const size_t dec,
                 const size_t work, const size_t temp, const bool tight, std::vector<uint64_t> &dev, std::vector<uint64_t> &host,
                 bool &freed, const GrowPlan &g, const RoomWish &wish = RoomWish(), uint64_t* const left = nullptr, const bool pages = false){
    uint64_t spare = 0;
    const size_t need[4] = {total, dec, work, temp};
    if(wish.room.behind && !tight && !keepsBuffers(cx)) makeRoom(a, cx, slot, need, wish, dev, g, spare);
    if(left) *left = spare;
    if(total <= slot.compBytes && dec <= slot.decBytes && work <= slot.workBytes && temp <= slot.tempBytes){
        startReady(a, cx, g);
        return;
    }
    if(tight && !keepsBuffers(cx)){
        if(total > slot.compBytes && !keep && slot.comp){
            if(slot.compRegistered){
                if(const Cufile* c = cufile(nullptr)) c->bufDeregister((const void*)(uintptr_t)slot.comp);
                slot.compRegistered = false;
            }
            dev.push_back((uint64_t)slot.comp);
            slot.comp = 0;
            slot.compBytes = 0;
        }
        CUdeviceptr* p[3] = {&slot.dec, &slot.work, &slot.temp};
        size_t* b[3] = {&slot.decBytes, &slot.workBytes, &slot.tempBytes};
        for(int k = 0; k < 3; k++){
            if(need[k+1] <= *b[k] || !*p[k]) continue;
            dev.push_back((uint64_t)*p[k]);
            *p[k] = 0;
            *b[k] = 0;
        }
        freed = freeOrKeep(a, cx, dev, host, nullptr, nullptr, true);
    }
    const uint64_t extra = growBegin(a, cx, g);
    const size_t have[4] = {slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes};
    const uint64_t least = checkGpuMemory(a, need, have, 4, tight, extra, &cx, &spare);
    if(pages && least && spare < 4*gpurounds::Page) throw NoGpuMemory(least+extra+4*gpurounds::Page, least+extra+spare, false, false, extra);
    if(left && spare) *left = spare+extra;
    growModule(a, cx, g, least, extra, spare);
    growComp(a, cf, slot, total, keep, cx.copyStream, dev, tight, &cx);
    growDeviceLater(a, slot.dec, slot.decBytes, dec, dev, tight, &cx);
    growDeviceLater(a, slot.work, slot.workBytes, work, dev, tight, &cx);
    if(temp) growDeviceLater(a, slot.temp, slot.tempBytes, temp, dev, tight, &cx);
}

// What comes back beyond the pages of the buffers when those of c's idle slots and own, the part's, are let go together: gpuroom.h's blocks. Under c's lock
uint64_t sharedBlocks(const Ctx &c, const CUdeviceptr own){
    if(!rooms().held()) return 0;
    std::vector<cppzarr_gpuroom::Ptr> these{own};
    for(const auto &s : c.slots) if(!s->busy && !s->lost && !s->dead && s->dec) these.push_back(s->dec);
    return rooms().gives(these, &c);
}

// The GPU buffers of c's slots that no call holds, reads' and writes', which freeOrKeep's idle frees let go: their pages, and of those of
// at most half a page, which share pages, the bytes and how many. Under c's lock
void idleBuffers(const Ctx &c, gpurounds::Holds &h){
    const auto add = [&](const std::initializer_list<size_t> b){
        for(const size_t v : b){
            h.others += gpurounds::pages(v);
            if(v && v <= gpurounds::Page/2){ h.small += v; h.smalls++; }
        }
    };
    for(const auto &s : c.slots) if(!s->busy && !s->lost && !s->dead) add({s->compBytes, s->decBytes, s->workBytes, s->tempBytes});
    for(const auto &s : c.writeSlots)
        if(!s->busy && !s->lost && !s->dead) add({s->dinBytes, s->uncBytes, s->compBytes, s->workBytes, s->tempBytes, s->dopsBytes, s->packedBytes});
}

// A slot of the context for a read's next part: prefer, the slot its last part used, whose buffers fit, when no other
// call has taken it meanwhile; any other otherwise (takeSlot)
Slot& takeSlotAgain(Ctx &c, Slot* prefer){
    {
        std::lock_guard<std::mutex> g(c.m);
        if(prefer && !prefer->busy && !prefer->lost && !prefer->dead){
            prefer->busy = true;
            return *prefer;
        }
    }
    return takeSlot(c);
}

// A slot for a large part (Slot's large): prefer or another idle one that keeps the buffers of one, else as for any part
Slot& takeLargeSlot(Ctx &c, Slot* const prefer){
    {
        std::lock_guard<std::mutex> g(c.m);
        Slot* one = nullptr;
        for(const auto &s : c.slots) if(s->large && !s->busy && !s->lost && !s->dead && (!one || s.get() == prefer)) one = s.get();
        if(one){
            one->busy = true;
            return *one;
        }
    }
    return takeSlotAgain(c, prefer);
}

// ---------------------------------------------------------------- host phase
// What a region needs of its array
struct Region {
    zarr* z;
    std::vector<uint64_t> start, end, rshape, shape, inner, shard, cps;
    uint64_t ndim = 0, ts = 0, nInner = 1, chunkElems = 1, chunkBytes = 0, nChunks = 1;
    bool sharded = false, checksum = false, indexAtStart = false, indexCrc = true;
    std::string compressor;
    std::vector<uint64_t> axes;      // a stored chunk's axes, slowest first
    DtypeInfo dt;
    uint8_t fill[16];
    int swapUnit = 0;
    int widen = 0;                   // 16-bit floats written as float32s: 1 float16, 2 bfloat16
    uint64_t outTs = 0;              // an output element's bytes
    uint64_t present = 0;            // its chunks that were found
    uint64_t group = 0;
};

// The nvCOMP decompressors a region's chunks can need (codec[k] set): blosc's by its compressor (but blosclz), the zstd
// codec's, and the gzip codec's (a gzip stream, or a zlib stream's deflate data)
void regionCodecs(const Region &r, bool* codec){
    if(r.compressor == "zstd") codec[Zstd] = true;
    else if(r.compressor == "gzip") codec[Gzip] = codec[Deflate] = true;
    else if(r.compressor == "blosc"){
        const std::string n = r.z->get_cname();
        if(n == "zstd") codec[Zstd] = true;
        else if(n == "lz4" || n == "lz4hc") codec[LZ4] = true;
        else if(n == "zlib") codec[Deflate] = true;
        else if(n == "snappy") codec[Snappy] = true;
    }
}

// A file to read: a shard (and the inner chunks of it the region needs: grid coordinates and
// their position in the shard) or a chunk
struct FileJob {
    uint32_t region;
    std::string path;
    std::vector<std::pair<std::vector<uint64_t>, uint64_t>> want;
    // found: (grid coordinates, offset, bytes)
    std::vector<std::tuple<std::vector<uint64_t>, uint64_t, uint64_t>> found;
    std::string error;
};

// A stored chunk, read
struct Chunk {
    uint32_t region;
    std::vector<uint64_t> grid;
    const std::string* path;
    uint64_t at, bytes;              // in its file, then (once its part is read) in the staging buffer
    bool host;                       // decoded on the host whatever its codec: nvCOMP failed in the read (see onHostNow in it)
    bool roomy;                      // its frame got more room than it decodes to (see zstdFrameOk): on the host where that lacks GPU memory
};

// A block of a chunk's decoded data, and the compressed streams it decodes from
struct Block {
    uint32_t chunk;
    uint64_t first, nelem, bytes;
    bool shuffled;
    int64_t storedAt;                // staging offset of a block that is stored as is, or -1
    uint64_t room;                   // (0 if not given) in the decode buffer, where that is more than its bytes (see zstdFrameOk)
};
inline uint64_t roomOf(const Block &b){ return std::max(b.bytes, b.room); }
struct Stream {
    uint32_t block;
    int codec;                       // a czcuda::Codec, or -1: stored (copied)
    uint64_t at, bytes, outBytes, outOffset;
    uint64_t room;                   // (its block's)
    cppzarr_zstdcheck::Reach allows; // (what a zstd frame's headers allow)
    bool unread;                     // (a zstd frame with a tree whose coded weights have not been read to their end; they are where it goes into lent memory)
};

// What a run of zstd streams holds, as counted from their headers
void holds(gpurounds::Run &r, const cppzarr_zstdwork::Work &w){
    r.blocks = w.blocks; r.sequenceBlocks = w.sequenceBlocks; r.literalBlocks = w.literalBlocks;
    r.literals = w.literals; r.sequences = w.sequences;
}

uint32_t rd32(const uint8_t* p){ uint32_t v; memcpy(&v, p, 4); return v; }
int32_t rdi32(const uint8_t* p){ int32_t v; memcpy(&v, p, 4); return v; }

// Bits of a byte range from its start, lowest first, as zstd writes its table descriptions; bits
// past the end read as 0
struct Bits {
    const uint8_t* p;
    uint64_t n, at;
    uint32_t peek(const int k) const {
        uint64_t w = 0;
        if((at >> 3)+8 <= n) memcpy(&w, p+(at >> 3), 8);
        else for(uint64_t i = 0; i < 5 && (at >> 3)+i < n; i++) w |= (uint64_t)p[(at >> 3)+i] << (8*i);
        return (uint32_t)((w >> (at & 7)) & ((uint64_t(1) << k)-1));
    }
    uint32_t get(const int k){ const uint32_t v = peek(k); at += (uint64_t)k; return v; }
};

// Whether bytes start a zstd FSE table description (RFC 8878 4.1.1) that zstd accepts: an
// accuracy log of at most maxLog, probabilities that add up, symbols up to maxSymbol; used, its
// bytes, and highest, its last symbol; codes: a bit for each symbol it has (of up to 64)
bool fseTableOk(const uint8_t* p, const uint64_t n, const int maxLog, const int maxSymbol, uint64_t &used, int &highest, uint64_t* const codes = nullptr){
    Bits r{p, n, 0};
    const int log = (int)r.get(4)+5;
    if(log > maxLog) return false;
    int remaining = (1 << log)+1, threshold = 1 << log, nbBits = log+1, symbol = 0;
    bool zero = false;
    while(true){
        if(zero){
            // (symbols of probability 0 after one: 2-bit counts of more, 3 meaning more follow)
            uint32_t k;
            do{ k = r.get(2); symbol += (int)k; } while(k == 3 && symbol <= maxSymbol);
            if(symbol > maxSymbol) return false;
        }
        const int max = (2*threshold-1)-remaining;
        const uint32_t v = r.peek(nbBits);
        int count;
        if((int)(v & (uint32_t)(threshold-1)) < max){ count = (int)(v & (uint32_t)(threshold-1)); r.at += (uint64_t)(nbBits-1); }
        else{
            count = (int)(v & (uint32_t)(2*threshold-1));
            if(count >= threshold) count -= max;
            r.at += (uint64_t)nbBits;
        }
        count--;
        remaining -= count >= 0 ? count : -count;
        if(codes && count) *codes |= (uint64_t)1 << symbol;
        symbol++;
        zero = count == 0;
        if(remaining < threshold){
            if(remaining <= 1) break;
            int hb = 0;
            while((2 << hb) <= remaining) hb++;
            nbBits = hb+1;
            threshold = 1 << hb;
        }
        if(symbol > maxSymbol) break;
    }
    if(remaining != 1 || symbol > maxSymbol+1) return false;
    used = (r.at+7)/8;
    highest = symbol-1;
    return used <= n;
}

// What a zstd frame's blocks have set up for the blocks after them
// (tables: made for a frame's first block with sequences, and too large for the stack)
struct ZstdFrameState { bool huffman = false, seqTables = false, unread = false; std::unique_ptr<cppzarr_zstdcheck::SeqTables> tables; };

// Whether a compressed zstd block (RFC 8878 3.1.1.3) is laid out as zstd decodes it: its literals
// section (the header, a Huffman tree description that zstd accepts, the streams' sizes and end
// marks) and its sequences section (their number, a mode and table description for each kind of
// symbol, the bitstream's end mark), within the block, and no more output than a block holds. weights: the tree's weights are
// decoded too, by zstd's rules (zstdcheck.h; the few trees that zstd takes but never writes, and that these rules refuse, are decoded on
// the CPU); else st.unread says that there are some. A block whose header or few sequences name offsets larger than its frame, of `whole`
// decoded bytes, fails too
bool zstdBlockOk(const uint8_t* b, const uint64_t size, const uint64_t blockMax, const uint64_t whole, const bool weights, ZstdFrameState &st,
                 cppzarr_zstdcheck::Reach &reach){
    const uint8_t* const end = b+size;
    // ---- literals
    const int ltype = b[0] & 3, sf = (b[0] >> 2) & 3;
    uint64_t regen = 0, comp = 0, hdr = 0;
    if(ltype <= 1){
        if(sf == 0 || sf == 2){ hdr = 1; regen = b[0] >> 3; }
        else if(sf == 1){ hdr = 2; if(size < 2) return false; regen = (b[0] >> 4) | ((uint64_t)b[1] << 4); }
        else{ hdr = 3; if(size < 3) return false; regen = (b[0] >> 4) | ((uint64_t)b[1] << 4) | ((uint64_t)b[2] << 12); }
        comp = ltype == 0 ? regen : 1;
    }
    else{
        hdr = sf <= 1 ? 3 : sf == 2 ? 4 : 5;
        if(size < hdr) return false;
        uint64_t v = 0;
        for(uint64_t k = 0; k < hdr; k++) v |= (uint64_t)b[k] << (8*k);
        v >>= 4;
        const int bits = sf <= 1 ? 10 : sf == 2 ? 14 : 18;
        regen = v & ((uint64_t(1) << bits)-1);
        comp = (v >> bits) & ((uint64_t(1) << bits)-1);
    }
    if(regen > blockMax || hdr+comp > size) return false;
    if(ltype >= 2){
        const uint8_t* l = b+hdr;
        uint64_t tree = 0;
        if(ltype == 2){
            // the Huffman tree description: FSE-compressed weights, or 4-bit weights
            if(comp < 1) return false;
            const uint8_t h = l[0];
            if(h < 128){
                uint64_t used = 0;
                int highest = 0;
                if(h == 0 || 1+(uint64_t)h > comp || !fseTableOk(l+1, h, 6, 255, used, highest) || (weights && !cppzarr_zstdcheck::fseWeightsOk(l+1, h))) return false;
                st.unread = st.unread || !weights;
                tree = 1+(uint64_t)h;
            }
            else{
                const uint64_t nw = (uint64_t)h-127, nb = (nw+1)/2;
                if(1+nb > comp) return false;
                uint32_t total = 0, ones = 0;
                for(uint64_t i = 0; i < nw; i++){
                    const uint32_t w = (i & 1) ? (l[1+i/2] & 15) : (l[1+i/2] >> 4);
                    if(w > 12) return false;
                    if(w) total += (1u << w) >> 1;
                    ones += w == 1;
                }
                if(!total) return false;
                int hb = 0;
                while((2u << hb) <= total) hb++;
                if(hb+1 > 12) return false;
                const uint32_t rest = (1u << (hb+1))-total;
                if(rest & (rest-1)) return false;           // (the last weight's share: a power of 2)
                if(rest == 1) ones++;
                if(ones < 2 || (ones & 1)) return false;
                tree = 1+nb;
            }
            st.huffman = true;
        }
        else if(!st.huffman) return false;                  // (treeless, with no tree before it)
        const uint8_t* q = l+tree;
        const uint64_t streams = comp-tree;
        if(sf == 0){
            if(streams < 1 || q[streams-1] == 0) return false;
        }
        else{
            if(streams < 10 || regen < 6) return false;
            const uint64_t s1 = q[0] | ((uint64_t)q[1] << 8), s2 = q[2] | ((uint64_t)q[3] << 8), s3 = q[4] | ((uint64_t)q[5] << 8);
            if(!s1 || !s2 || !s3 || 6+s1+s2+s3 >= streams) return false;
            const uint64_t ends[4] = {6+s1, 6+s1+s2, 6+s1+s2+s3, streams};
            for(const uint64_t e : ends) if(q[e-1] == 0) return false;
        }
    }
    // ---- sequences
    const uint8_t* s = b+hdr+comp;
    if(s >= end) return false;
    uint64_t nseq = *s++;
    if(nseq == 0xff){
        if(s+2 > end) return false;
        nseq = s[0]+((uint64_t)s[1] << 8)+0x7f00;
        s += 2;
    }
    else if(nseq > 0x7f){
        if(s >= end) return false;
        nseq = ((nseq-0x80) << 8)+*s++;
    }
    if(nseq == 0){
        reach.bytes(regen);
        return s == end;
    }
    // (every sequence makes at least 3 bytes)
    if(regen+3*nseq > blockMax) return false;
    if(s >= end || (*s & 3)) return false;
    const uint8_t modes = *s++;
    static const int maxLog[3] = {9, 8, 9}, maxSym[3] = {35, 31, 52}, predefinedMost[3] = {35, 28, 52};
    typedef cppzarr_zstdcheck::SeqTable SeqTable;
    for(int k = 0; k < 3; k++){
        const int mode = (modes >> (6-2*k)) & 3;
        SeqTable::Kind kind = SeqTable::Predefined;
        const uint8_t* const from = s;
        uint64_t used = 0;
        int highest = predefinedMost[k];
        uint64_t named = 0;
        if(mode == 1){
            if(s >= end || *s > maxSym[k]) return false;
            kind = SeqTable::OneCode;
            highest = *s++;
        }
        else if(mode == 2){
            kind = SeqTable::Described;
            if(!fseTableOk(s, (uint64_t)(end-s), maxLog[k], maxSym[k], used, highest, &named)) return false;
            s += used;
        }
        else if(mode == 3){
            if(!st.seqTables) return false;                 // (repeats a table no block had)
            continue;
        }
        if(!st.tables) st.tables.reset(new cppzarr_zstdcheck::SeqTables);
        SeqTable &t = k == 0 ? st.tables->literals : k == 1 ? st.tables->offsets : st.tables->matches;
        t.set(kind, from, used);
        t.names((cppzarr_zstdcheck::SeqKind)k, mode == 0 ? ((uint64_t)2 << highest)-1 : mode == 1 ? (uint64_t)1 << highest : named);
    }
    st.seqTables = true;
    if(s >= end || end[-1] == 0) return false;
    uint64_t codes = 0;
    if((modes >> 4) & 3){ if(cppzarr_zstdcheck::offsetTooLarge(st.tables->offsets.highest, whole)) return false; }
    else if(!cppzarr_zstdcheck::walkSequences<cppzarr_zstdcheck::Walk::Offsets>(s, (uint64_t)(end-s), nseq, st.tables->literals, st.tables->offsets, st.tables->matches, whole, codes, nullptr)) return false;
    reach.block(regen, nseq, *st.tables, codes);
    return true;
}

// The most room a chunk's frame that does not tell its size is given in the decode buffer, in chunks
constexpr uint64_t MostRoom = 4;

// Whether a zstd stream is one whole frame that decodes to `want` bytes, as far as its structure
// tells. Checked: the magic number, the header (reserved bits, no dictionary, no checksum of the content, a window of at most 128 MiB, the content
// size when it is there), every block's type and size and a compressed block's layout
// (zstdBlockOk), and that the blocks end where the stream does. A stream that fails is decoded on the host.
// work: what the stream holds is added to it, for nvCOMP's work memory; a stream that
// cannot be counted fails too, also one that would need more than 16 times its decoded bytes and 64 KiB (zstd makes such frames
// only when it is flushed every couple of hundred bytes or less)
// (allows: what its headers allow, see zstdcheck.h; room: for a frame that does not tell its size and whose blocks can hold more than `want`: what they can hold; unchanged else; unread: whether it has trees whose weights were not decoded)
bool zstdFrameOk(const uint8_t* p, const uint64_t n, const uint64_t want, cppzarr_zstdwork::Work &work, const bool weights = false, uint64_t* const room = nullptr,
                 cppzarr_zstdcheck::Reach* const allows = nullptr, bool* const unread = nullptr){
    if(n < 9 || rd32(p) != 0xFD2FB528u) return false;
    const uint8_t fhd = p[4];
    if(fhd & 0x08) return false;                               // (reserved)
    const int fcsFlag = fhd >> 6, single = (fhd >> 5) & 1, checksum = (fhd >> 2) & 1, did = fhd & 3;
    if(did) return false;                                      // (a dictionary)
    if(checksum) return false;                                 // (the content's: such a chunk goes to the host)
    uint64_t q = 5;
    uint64_t window = 0;
    if(!single){
        const uint8_t wd = p[q++];
        const uint64_t e = wd >> 3, m = wd & 7;
        window = (uint64_t(1) << (10+e)) + ((uint64_t(1) << (10+e))/8)*m;
        if(10+e > 27) return false;
    }
    const int fcsBytes = fcsFlag == 0 ? (single ? 1 : 0) : fcsFlag == 1 ? 2 : fcsFlag == 2 ? 4 : 8;
    if(q+fcsBytes > n) return false;
    if(fcsBytes){
        uint64_t fcs = 0;
        for(int k = 0; k < fcsBytes; k++) fcs |= (uint64_t)p[q+k] << (8*k);
        if(fcsBytes == 2) fcs += 256;
        if(fcs != want) return false;
        if(single) window = fcs;
    }
    q += fcsBytes;
    const uint64_t blockMax = std::min<uint64_t>(window ? window : (uint64_t(1) << 17), uint64_t(1) << 17);
    uint64_t made = 0, upTo = 0;                               // (decoded bytes known, and at most)
    ZstdFrameState st;
    cppzarr_zstdcheck::Reach reach;
    while(true){
        if(q+3 > n) return false;
        const uint32_t h = (uint32_t)p[q] | ((uint32_t)p[q+1] << 8) | ((uint32_t)p[q+2] << 16);
        q += 3;
        const int last = h & 1, type = (h >> 1) & 3;
        const uint64_t size = h >> 3;
        if(type == 3) return false;                            // (reserved)
        if(type == 0){                                         // raw
            if(size > blockMax || q+size > n) return false;
            q += size; made += size; upTo += size; reach.bytes(size);
        }
        else if(type == 1){                                    // one byte, repeated
            if(size > blockMax || q+1 > n) return false;
            q += 1; made += size; upTo += size; reach.bytes(size);
        }
        else{                                                  // compressed
            if(size == 0 || size > blockMax || q+size > n || !zstdBlockOk(p+q, size, blockMax, want, weights, st, reach)) return false;
            q += size;
            upTo += blockMax;
        }
        if(made > want) return false;
        if(last) break;
    }
    if(q != n || upTo < want) return false;
    // (a frame that does not tell its size: only where its blocks cannot hold more than `want`, or than the room made for it)
    if(!fcsBytes && upTo > want){
        if(!room || upTo > MostRoom*want) return false;
        *room = upTo;
    }
    if(allows) *allows = reach;
    if(unread) *unread = st.unread;
    return cppzarr_zstdwork::addFrame(work, p, (size_t)n, want);
}

// The coded weights of all Huffman trees of a frame that zstdFrameOk took without decoding them: whether zstd accepts them
bool zstdTreesOk(const uint8_t* p){
    const int fcsFlag = p[4] >> 6, single = (p[4] >> 5) & 1;
    p += 5+!single+(fcsFlag ? 1 << fcsFlag : single);
    while(true){
        const uint32_t h = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
        const int type = (h >> 1) & 3;
        p += 3;
        if(type == 2 && (p[0] & 3) == 2){                      // (a compressed block, whose literals bring a tree)
            const int sf = (p[0] >> 2) & 3;
            const uint8_t* const t = p+(sf <= 1 ? 3 : sf == 2 ? 4 : 5);
            if(t[0] < 128 && !cppzarr_zstdcheck::fseWeightsOk(t+1, t[0])) return false;
        }
        if(h & 1) return true;
        p += type == 1 ? 1 : h >> 3;
    }
}

// Splits a blosc chunk into its blocks and streams for the GPU; false if the GPU cannot decode
// it (it is then decoded on the host): bitshuffle and other filters, blosclz, run-length and
// special-value streams, dictionaries, zstd frames that do not check out
bool bloscPlan(const uint8_t* c, const uint64_t at, const uint64_t size, const uint32_t chunk, const uint64_t chunkBytes,
               const uint64_t elemBytes, std::vector<Block> &blocks, std::vector<Stream> &streams, const std::vector<bool> &gpuCodec, cppzarr_zstdwork::Work &work){
    if(size < 16) return false;
    const uint8_t ver = c[0], flags = c[2], ts = c[3];
    const uint64_t nbytes = rd32(c+4), blocksize = rd32(c+8), cbytes = rd32(c+12);
    // (version 5 is blosc2's newest header here; the host refuses newer ones)
    if(nbytes != chunkBytes || cbytes > size || ts == 0 || ver > 5) return false;
    // (blosc's shuffle unit is its typesize: the GPU unshuffles whole elements only)
    const bool extended = ver >= 4 && (flags & 0x5) == 0x5;
    const uint64_t hdr = extended ? 32 : 16;
    if(extended){
        if(size < 32) return false;
        // filters: none, or byte shuffle as the last one; no dictionary, no special values
        const uint8_t* filters = c+16;
        int shuffles = 0;
        for(int k = 0; k < 6; k++){
            if(filters[k] == 0) continue;
            if(filters[k] == 1 && k == 5) { shuffles++; continue; }
            return false;
        }
        // (any blosc2 flag: a dictionary, big-endian data, special values (zeros, NaNs, a
        // repeated value), lazy chunks; and user codecs)
        if(c[31] != 0 || ((flags >> 5) & 0x7) > 5) return false;
        // (a shuffle by another number of bytes than the type size)
        if(c[29] != 0 && c[29] != ts) return false;
        (void)shuffles;
    }
    else if(flags & 0xc) return false;             // (bitshuffle, delta)
    const bool shuffle = extended ? (c[16+5] == 1) : (flags & 0x1) != 0;
    if(shuffle && ts != elemBytes && ts > 1) return false;
    if(flags & 0x2){                               // memcpyed: the data after the header, as it is
        if(cbytes != hdr+nbytes) return false;
        blocks.push_back({chunk, 0, nbytes/elemBytes, nbytes, false, (int64_t)(at+hdr)});
        return true;
    }
    if(blocksize == 0 || nbytes % ts || blocksize % elemBytes) return false;
    const int comp = (flags >> 5) & 0x7;
    const int codec = comp == 1 ? LZ4 : comp == 2 ? Snappy : comp == 4 ? Zstd : comp == 3 ? Deflate : -1;
    if(codec < 0 || !gpuCodec[codec]) return false;
    const uint64_t nblocks = (nbytes+blocksize-1)/blocksize;
    if(hdr+4*nblocks > size) return false;
    const bool dontSplit = (flags & 0x10) != 0;
    // where the blocks start: in order, but where blosc compressed the chunk with several threads: each then wrote its block
    // when it was ready
    bool inOrder = true;
    for(uint64_t b = 0; b < nblocks; b++){
        const int32_t bst = rdi32(c+hdr+4*b);
        if(bst < 0 || (uint64_t)bst < hdr+4*nblocks || (uint64_t)bst >= size) return false;
        inOrder = inOrder && (b == 0 || bst > rdi32(c+hdr+4*(b-1)));
    }
    std::vector<int32_t> starts;
    if(!inOrder){
        starts.resize(nblocks);
        memcpy(starts.data(), c+hdr, 4*nblocks);
        std::sort(starts.begin(), starts.end());
        // (two blocks with the same start: damaged)
        if(std::adjacent_find(starts.begin(), starts.end()) != starts.end()) return false;
    }
    // Chunks with their blocks in another order, and split ones with a shorter last block: the lengths and distances of lz4 streams
    // and the weights of zstd frames' Huffman trees are looked through first. zlib's and snappy's streams stay on the host
    const bool lookInside = !inOrder || (!dontSplit && ts > 1 && nbytes % blocksize);
    if(lookInside && (codec == Deflate || codec == Snappy)) return false;
    for(uint64_t b = 0; b < nblocks; b++){
        const uint64_t bs = std::min(blocksize, nbytes-b*blocksize);
        if(bs % ts) return false;
        const int32_t bst = rdi32(c+hdr+4*b);
        // (a block's streams end where the next one in the chunk starts, or at the chunk's end)
        uint64_t blockEnd = cbytes;
        if(inOrder){ if(b+1 < nblocks) blockEnd = (uint64_t)rdi32(c+hdr+4*(b+1)); }
        else{
            const auto next = std::upper_bound(starts.begin(), starts.end(), bst);
            if(next != starts.end()) blockEnd = (uint64_t)*next;
        }
        // (a block is split into its bytes' streams unless the chunk says not; never the last one if it is shorter than the
        // others: so in c-blosc and c-blosc2, writers and readers)
        const uint64_t nst = (!dontSplit && ts > 1 && bs == blocksize) ? ts : 1;
        const uint64_t sub = bs/nst;
        uint64_t p = (uint64_t)bst;
        const uint32_t blk = (uint32_t)blocks.size();
        uint64_t off = 0;
        bool stored = nst == 1;
        int64_t storedAt = -1;
        for(uint64_t k = 0; k < nst; k++){
            if(p+4 > size) return false;
            const int32_t csize = rdi32(c+p);
            p += 4;
            if(csize <= 0 || (uint64_t)csize > sub || p+(uint64_t)csize > std::min(size, blockEnd)) return false;
            if((uint64_t)csize == sub){
                if(nst == 1) storedAt = (int64_t)(at+p);
                else streams.push_back({blk, -1, at+p, sub, sub, off, 0, {}, false});
            }
            else{
                stored = false;
                if(codec == Deflate){
                    // (blosc's zlib streams: a zlib header, deflate data, an Adler-32)
                    if(csize <= 6 || (c[p+1] & 0x20)) return false;
                    streams.push_back({blk, Deflate, at+p+2, (uint64_t)csize-6, sub, off, 0, {}, false});
                }
                else{
                    cppzarr_zstdcheck::Reach allows;
                    bool unread = false;
                    if(codec == Zstd && !zstdFrameOk(c+p, (uint64_t)csize, sub, work, lookInside, nullptr, &allows, &unread)) return false;
                    if(codec == LZ4 && lookInside && !lz4Fits(c+p, (uint64_t)csize, sub)) return false;
                    streams.push_back({blk, codec, at+p, (uint64_t)csize, sub, off, 0, allows, unread});
                }
            }
            p += (uint64_t)csize;
            off += sub;
        }
        blocks.push_back({chunk, b*blocksize/elemBytes, bs/elemBytes, bs, shuffle && ts > 1, stored ? storedAt : -1});
    }
    return true;
}

struct Plan {
    std::vector<Region> regions;
    std::vector<std::unique_ptr<FileJob>> files;
    std::vector<Chunk> chunks;
};

void planRegions(std::vector<GpuRegion> &in, const bool cOrder, const bool widen16, Plan &P){
    for(auto &g : in){
        Region r;
        r.z = g.array;
        zarr &z = *g.array;
        r.ndim = z.get_ndims();
        for(uint64_t d = 0; d < r.ndim; d++) r.shape.push_back(z.get_shape(d));
        r.start = g.start;
        r.end = g.end;
        if(r.start.empty() && r.end.empty()){
            r.start.assign(r.ndim, 0);
            r.end = r.shape;
        }
        if(r.start.size() != r.ndim || r.end.size() != r.ndim) throw Fail("The region of "+z.get_fileName()+" has the wrong number of coordinates");
        for(uint64_t d = 0; d < r.ndim; d++){
            if(r.end[d] > r.shape[d] || r.start[d] >= r.end[d]) throw Fail("The region of "+z.get_fileName()+" is outside the array on axis "+std::to_string(d));
            r.rshape.push_back(r.end[d]-r.start[d]);
        }
        if(!g.out) throw Fail("No GPU memory to read "+z.get_fileName()+" into");
        r.dt = dtypeInfo(z.get_dtype());
        if(!r.dt.kind) throw Fail(z.get_fileName()+": its data type is not supported");
        r.ts = r.dt.bytes;
        r.swapUnit = r.dt.bigEndian && r.dt.swapBytes() > 1 ? (int)r.dt.swapBytes() : 0;
        fillValueElement(z.get_fill_value(), z.get_dtype(), r.fill);
        // (the element as stored: big-endian data's in its byte order, which the GPU output,
        // in this machine's order, does not have)
        if(r.swapUnit)
            for(uint64_t u = 0; u+r.swapUnit <= r.ts; u += r.swapUnit) std::reverse(r.fill+u, r.fill+u+r.swapUnit);
        r.outTs = r.ts;
        if(widen16 && r.dt.kind == 'f' && r.ts == 2){
            r.widen = r.dt.bfloat16 ? 2 : 1;
            r.outTs = 4;
            uint16_t h;
            memcpy(&h, r.fill, 2);
            const float f = r.dt.bfloat16 ? bfloat16ToFloat(h) : halfToFloat(h);
            memcpy(r.fill, &f, 4);
        }
        r.sharded = z.get_shard();
        for(uint64_t d = 0; d < r.ndim; d++){
            r.inner.push_back(r.sharded ? z.get_chunk_shape(d) : z.get_chunks(d));
            if(r.sharded){
                r.shard.push_back(z.get_chunks(d));
                r.cps.push_back((r.shard[d]+r.inner[d]-1)/r.inner[d]);
                r.nInner *= r.cps[d];
            }
            r.chunkElems *= r.inner[d];
        }
        r.chunkBytes = r.chunkElems*r.ts;
        r.compressor = z.get_compressor();
        if(r.compressor != "none" && r.compressor != "blosc" && r.compressor != "gzip" && r.compressor != "zstd")
            throw Fail("The \""+r.compressor+"\" compressor is not supported");
        r.checksum = z.get_chunkChecksum();
        r.axes = z.get_chunkAxisOrder();
        if(r.sharded){
            r.indexAtStart = z.get_shardIndexAtStart();
            r.indexCrc = z.get_shardIndexChecksum();
        }
        (void)cOrder;
        P.regions.push_back(r);
    }
}

// The files each region needs, and the inner chunks of each shard
void planFiles(Plan &P){
    for(uint32_t ri = 0; ri < P.regions.size(); ri++){
        Region &r = P.regions[ri];
        zarr &z = *r.z;
        const uint64_t n = r.ndim;
        std::vector<uint64_t> lo(n), hi(n);
        r.nChunks = 1;
        for(uint64_t d = 0; d < n; d++){
            lo[d] = r.start[d]/r.inner[d];
            hi[d] = (r.end[d]+r.inner[d]-1)/r.inner[d];
            r.nChunks *= hi[d]-lo[d];
        }
        auto name = [&](const std::vector<uint64_t> &c){
            std::string s;
            for(uint64_t d = 0; d < n; d++){
                if(d) s += z.get_dimension_separator();
                s += std::to_string(c[d]);
            }
            return n ? s : std::string("0");
        };
        auto pathOf = [&](const std::vector<uint64_t> &c){
            const std::string sub = z.get_subfoldersString(c);
            return z.get_fileName()+"/"+(sub.empty() ? "" : sub+"/")+z.chunkKey(name(c));
        };
        if(!r.sharded){
            std::vector<uint64_t> c(lo);
            for(uint64_t i = 0; i < r.nChunks; i++){
                std::unique_ptr<FileJob> f(new FileJob());
                f->region = ri;
                f->path = pathOf(c);
                f->want.push_back({c, 0});
                P.files.push_back(std::move(f));
                for(int64_t d = (int64_t)n-1; d >= 0; d--){ if(++c[d] < hi[d]) break; c[d] = lo[d]; }
            }
            continue;
        }
        std::vector<uint64_t> slo(n), shi(n);
        uint64_t nShards = 1;
        for(uint64_t d = 0; d < n; d++){
            slo[d] = lo[d]/r.cps[d];
            shi[d] = (hi[d]-1)/r.cps[d]+1;
            nShards *= shi[d]-slo[d];
        }
        std::vector<uint64_t> s(slo);
        for(uint64_t i = 0; i < nShards; i++){
            std::unique_ptr<FileJob> f(new FileJob());
            f->region = ri;
            f->path = pathOf(s);
            // its inner chunks inside the region, last axis fastest
            std::vector<uint64_t> a(n), b(n), c(n);
            for(uint64_t d = 0; d < n; d++){
                a[d] = std::max(lo[d], s[d]*r.cps[d]);
                b[d] = std::min(hi[d], (s[d]+1)*r.cps[d]);
            }
            c = a;
            while(true){
                uint64_t pos = 0;
                for(uint64_t d = 0; d < n; d++) pos = pos*r.cps[d]+(c[d]-s[d]*r.cps[d]);
                f->want.push_back({c, pos});
                int64_t d = (int64_t)n-1;
                for(; d >= 0; d--){ if(++c[d] < b[d]) break; c[d] = a[d]; }
                if(d < 0) break;
            }
            P.files.push_back(std::move(f));
            for(int64_t d = (int64_t)n-1; d >= 0; d--){ if(++s[d] < shi[d]) break; s[d] = slo[d]; }
        }
    }
}

// Finds each file's stored chunks: a chunk file's size, or a shard's index (checked)
void findChunks(FileJob &f, const Region &r){
    File file;
    // (a chunk or shard that was never written reads as the fill value; one that is there but cannot be
    // opened is an error, see missingOnOpen)
    if(!file.open(f.path)){
        if(missingOnOpen(f.path, file.openError())) return;
        throw Fail(std::string(r.sharded ? "The shard " : "The chunk file ")+f.path+" could not be opened ("+openFailure(file.openError())+")");
    }
    const int64_t sz = file.size();
    if(sz < 0){ f.error = "could not be read"; return; }
    if(!r.sharded){
        f.found.emplace_back(f.want[0].first, 0, (uint64_t)sz);
        return;
    }
    const uint64_t entries = 2*r.nInner*8, indexBytes = entries+(r.indexCrc ? 4 : 0);
    if((uint64_t)sz < indexBytes){ f.error = "is smaller than its index"; return; }
    std::vector<uint64_t> idx(2*r.nInner+1);
    if(!file.readAt(r.indexAtStart ? 0 : (uint64_t)sz-indexBytes, idx.data(), indexBytes)){ f.error = "could not be read"; return; }
    if(r.indexCrc){
        uint32_t crc;
        memcpy(&crc, reinterpret_cast<const uint8_t*>(idx.data())+entries, 4);
        if(crc != crc32c(reinterpret_cast<const uint8_t*>(idx.data()), entries)){ f.error = "has an index that does not match its checksum"; return; }
    }
    const uint64_t lo = r.indexAtStart ? indexBytes : 0, hi = r.indexAtStart ? (uint64_t)sz : (uint64_t)sz-indexBytes;
    const uint64_t empty = ~uint64_t(0);
    for(const auto &w : f.want){
        const uint64_t off = idx[2*w.second], n = idx[2*w.second+1];
        if(off == empty && n == empty) continue;
        if(off < lo || off > hi || n > hi-off){ f.error = "has an index entry outside the file"; return; }
        f.found.emplace_back(w.first, off, n);
    }
}

// (freeOrKeep's more for a read decoded on the host that ends alone, under the context's lock) The pinned buffers
// above half of keptBufferCap of every idle slot of the context (arg), its own and those that overlapping reads left,
// let go into host
void trimSlots(void* arg, std::vector<uint64_t> &host){
    for(auto &s : static_cast<Ctx*>(arg)->slots){
        Slot* sl = s.get();
        if(sl->busy || sl->lost || sl->dead || !sl->pinned || sl->hostBytes <= keptBufferCap()/2) continue;
        const uint64_t h = (uint64_t)(uintptr_t)sl->pinned;
        host.push_back(h);
        sl->pinned = nullptr;
        sl->hostBytes = 0;
    }
}

// What the statuses of a batch are filled with before nvCOMP sets them (no status of nvCOMP's)
const int32_t NoStatus = -1;

// Whether zstd decodes these n bytes to their end, whatever they hold
bool zstdSound(const uint8_t* p, const size_t n){
    std::vector<uint8_t> some(ZSTD_DStreamOutSize());
    ZSTD_DCtx* const d = ZSTD_createDCtx();
    ZSTD_inBuffer in{p, n, 0};
    ZSTD_outBuffer out{some.data(), some.size(), 0};
    size_t left = 1, was = n;
    while(d && left && !ZSTD_isError(left) && (out.pos || in.pos != was)){
        was = in.pos;
        out.pos = 0;
        left = ZSTD_decompressStream(d, &out, &in);
    }
    ZSTD_freeDCtx(d);
    return !left && in.pos == n;
}

// The end of a read's error where nvCOMP failed on data that the host cannot decode either (see refused in the read)
const char* const AfterDamage = ". Don't rely on what this process holds on the GPU any more: start a new process";

// How a part's GPU buffers lie: the decoded bytes have DecodedSpare bytes behind them that nothing of the read's own is in (in the
// slot's buffer, the read's own or lent memory alike: it counts as theirs), and in lent memory they come after the stored bytes
// with the tables and the streams' pointers and results, before nvCOMP's work memory (the numbers: comp, dec, work, temp)
// (with zstd's streams more, and as much in front of them: gpurounds::withRoom)
const size_t DecodedSpare = 128 << 10;
static_assert(gpurounds::ZstdRuns == Zstd && DecodedSpare <= gpurounds::ZstdSpare, "");
const int LentOrder[4] = {0, 2, 1, 3};
// (a part whose stored bytes were sent to the block's end before the rest of it was known, see Pending's early: they lie last)
const int BytesLast[4] = {2, 1, 3, 0};

// Guards: known bytes behind the last chunk of each array of the call (of those in the part), and at the end of the room, set
// before nvCOMP's call and compared after it: one more check of its output, beside its statuses and sizes (GuardBytes each, none
// between an array's chunks; cz_resolve, cz_check: no launch and no wait of their own). Where one of the first fails the read is made again on the host, as
// where nvCOMP reports an error (see hostAgain); where the last does the read ends with an error. Random bytes, made once a
// process, from the system's source
const uint64_t GuardBytes = 16;
const uint64_t* guardPattern(){
    static const std::array<uint64_t, 4> g = [](){
        std::random_device r;
        std::array<uint64_t, 4> v;
        for(uint64_t &x : v) x = (uint64_t)r() << 32 | r();
        return v;
    }();
    return g.data();
}

// A part of a read whose GPU work is under way: its slot, the event its work ends with, and what
// the check of its decompression needs (the chunk of each codec's streams)
struct Pending {
    Slot* slot = nullptr;
    uint64_t id = 0;                 // (its number in the call: its owner of lent memory, see Lent)
    PartBufs bufs;                   // (its GPU buffers: comp, dec, work, temp; see PartBufs)
    // (its stored bytes and tables in pinned memory, and its checks' results: the slot's own, but for two parts in one slot's, see Pair)
    uint8_t* host = nullptr;
    uint8_t* small = nullptr;
    // (two parts at once. up: the last copy out of the pinned memory has run, which the next part may write over then. early: where its stored bytes
    // were sent as soon as they were read, 0 if not; at the block's end (earlyTop) with so much room for them and the tables behind them)
    CUevent up = nullptr;
    CUdeviceptr early = 0;
    uint64_t earlyRoom = 0;
    bool earlyTop = false;
    uint64_t lentNeed = 0;           // (their bytes laid out in lent memory)
    CUevent done = nullptr;
    CUevent ev[4] = {nullptr, nullptr, nullptr, nullptr};   // (for CPPZARR_GPU_PROFILE)
    uint64_t decBytes = 0;
    bool guarded = false;            // (guards were set in it: see GuardBytes)
    bool roomy = false;              // (its decode buffer has room behind it: what changed its last guard lies in the part's own memory)
    std::vector<uint32_t> streamChunk[NCodecs];
    // (for the streams nvCOMP fails on: the part's first chunk, its chunks' places in their files, and per codec its
    // streams' decoded sizes and statuses in the work buffer, and their tables in the staging buffer)
    size_t firstChunk = 0;
    std::vector<std::pair<uint64_t, uint64_t>> inFile;
    struct Results { CUdeviceptr got, status; uint64_t in, bytes, want; } results[NCodecs] = {};
};

// Two parts of a read at once in the block that its caller lent it, each on the stream of a slot of its own. Nothing more is pinned for it than
// one part at a time has: the bytes, the tables and the results of both go through the first slot's pinned buffers, whichever part is where. The staging
// buffer goes whole from one part to the next once the part's bytes are on the GPU (Pending's up): a part that nvCOMP fails on cannot be looked at
// on the host then, and the read is made once more there (see hostAgain). So both slots stay the read's until its last part in the block
// has ended, and work that did not end sets both aside
struct Pair {
    bool on = false;
    uint64_t tables = 0, chunks = 0; // (the first part's: see gpuask::laterTables)
    Slot* slot[2] = {nullptr, nullptr};
    int64_t waits = 0;               // (parts that had to wait for the one before them after all, for room)
    int64_t larger = 0;              // (parts whose tables took more room than told)
    bool has(const Slot* s) const { return s && (s == slot[0] || s == slot[1]); }
};

// The version whose sizes of zstd's work memory hold for the nvCOMP loaded (gpu/zstdwork.h's workBytes): its own where this very
// build was compared with the table; else 0, for which workBytes gives a careful size: no less than nvCOMP asks for, nor than
// 1.5 times what the newest known version needs. (When a new nvCOMP comes out: tests/gputest.cpp's workSizeChecks compares
// its sizes with the table and prints its build, which is then added there)
uint32_t workVersion(const Api* a){ return cppzarr_zstdwork::versionTried(a->nv.versionNumber, a->nv.build); }

// A run of a part's chunks in one file: its bytes in the file, and its place in the part's buffers;
// and a piece of a run that one thread reads
struct Run { const std::string* path; uint64_t off, bytes, at; };
struct Piece { size_t run; uint64_t off, bytes; };

// A part's reads with cuFile (GPUDirect Storage, or its compatibility mode): each run's whole
// 4 KiB blocks (pieces from the block its first byte is in) into the slot's GPU buffer, then the
// stored bytes copied to the host, where its chunks are set up. A file cuFile does not take (its
// registering failed, as it did for a small chunk file under several threads' reads) or a piece it
// does not read is read as other reads are, into host memory, and copied to the GPU buffer.
void readGds(const Api* a, const Cufile* cf, CUcontext ctx, CUstream copyStream, Slot &slot,
             const std::vector<Run> &runs, const std::vector<Piece> &pieces, const uint64_t stored, const int readers,
             std::vector<uint64_t> &dev, const bool exact, const Ctx* cx){
    // (with room for the tables after the stored bytes; exact: a read short of GPU memory, see reservePart)
    growComp(a, cf, slot, stored+(exact ? std::max<uint64_t>(stored/16, 1 << 20) : std::max<uint64_t>(stored/4, 64 << 20)), 0, nullptr, dev, exact,
             cx);
    // the part's files, opened without the page cache (as GDS reads them) and registered
    std::vector<const std::string*> paths;
    std::map<const std::string*, size_t> fileOf;
    for(const auto &r : runs) if(fileOf.emplace(r.path, paths.size()).second) paths.push_back(r.path);
    struct Files {
        const Api* a;
        CUcontext ctx;
        const Cufile* cf;
        std::vector<int> fds;
        std::vector<CUfileHandle_t> fhs;
        ~Files(){
            const CtxFor current(a, ctx);
            for(size_t i = 0; i < fds.size(); i++){
                if(fhs[i]) cf->handleDeregister(fhs[i]);
            #ifndef _WIN32
                if(fds[i] >= 0) ::close(fds[i]);
            #endif
            }
        }
    } files{a, ctx, cf, std::vector<int>(paths.size(), -1), std::vector<CUfileHandle_t>(paths.size(), nullptr)};
    std::string err = pool().run((int64_t)paths.size(), readers, [&](int64_t i){
    #ifndef __linux__
        (void)i;
        throw Fail("GPUDirect Storage is only available on Linux");
    #else
        files.fds[i] = openRetrying(paths[i]->c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if(files.fds[i] < 0) throw Fail("The file "+*paths[i]+" could not be opened");
        CUfileDescr_t d{};
        d.type = 1;                  // CU_FILE_HANDLE_TYPE_OPAQUE_FD
        d.handle.fd = files.fds[i];
        const CaptureRelaxed relaxed(a);
        const CtxFor current(a, ctx);
        if(cf->handleRegister(&files.fhs[i], &d).err) files.fhs[i] = nullptr;
    #endif
    });
    if(!err.empty()) throw Fail(err);
    // (the host's pieces: their places, and bytes, to copy to the GPU buffer)
    std::vector<std::pair<uint64_t, uint64_t>> onHost(pieces.size(), {0, 0});
    err = pool().run((int64_t)pieces.size(), readers, [&](int64_t i){
        const Piece &p = pieces[i];
        const Run &r = runs[p.run];
        const uint64_t from = r.off & ~uint64_t(4095), place = r.at-(r.off-from);
        // (the bytes of the run in this piece: past the file's end there are fewer than the piece)
        const uint64_t need = std::min<uint64_t>(p.bytes, r.off+r.bytes-from-std::min<uint64_t>(p.off, r.off+r.bytes-from));
        const CUfileHandle_t fh = files.fhs[fileOf.at(r.path)];
        if(fh){
            const CaptureRelaxed relaxed(a);
            const CtxFor current(a, ctx);
            const long long got = cf->read(fh, (void*)(uintptr_t)slot.comp, p.bytes, (long long)(from+p.off), (long long)(place+p.off));
            if(got >= (long long)need) return;
        }
        File f;
        if(!f.open(*r.path) || !f.readAt(from+p.off, slot.pinned+place+p.off, need)) throw Fail("The file "+*r.path+" could not be read");
        onHost[i] = {place+p.off, need};
    });
    if(!err.empty()) throw Fail(err);
    for(const auto &h : onHost){
        if(h.second) ck(a, a->cuMemcpyHtoDAsync(slot.comp+h.first, slot.pinned+h.first, h.second, copyStream), "cuMemcpyHtoDAsync");
    }
    ck(a, a->cuMemcpyDtoHAsync(slot.pinned, slot.comp, stored, copyStream), "cuMemcpyDtoHAsync");
    ck(a, a->cuStreamSynchronize(copyStream), "cuStreamSynchronize");
}

// What CPPZARR_GPU_PROFILE prints about a read
struct ReadStats {
    uint64_t stored = 0, onHost = 0, streams = 0;
    size_t parts = 0, rounds = 0;
    double find = 0, host = 0, read = 0;
    float gpu[3] = {0, 0, 0};
    int gds = 0;                     // read with cuFile: 1 compatibility mode, 2 GPUDirect Storage
};

// Said once on stderr: a read whose streams nvCOMP reports an error for, which is made again on the CPU (see hostAgain)
void noteNvcompFailed(const std::string &what){
    static std::once_flag once;
    std::call_once(once, [&](){
        fprintf(stderr, "cpp-zarr: %s; such a read is made on the CPU instead, which is slower (the values are those of a read on the CPU); "
                "CPPZARR_GPU_STRICT=1 makes such reads fail instead\n", what.c_str());
    });
}

}  // namespace

bool gpuReadAvailable(std::string &why){
    const Api* a = api(&why);
    if(!a) return false;
    const CaptureRelaxed relaxed(a);
    CUdevice dev = 0;
    if(a->cuDeviceGet(&dev, 0)){
        why = "no NVIDIA GPU was found";
        return false;
    }
    // (the kernels are PTX for compute capability 7.0, which an older GPU cannot load: true when any device can, as
    // the caller's data may be on any of them; a read or write on an older one fails with the same reason)
    int newest = 0;
    for(int i = 0; i < 64 && !a->cuDeviceGet(&dev, i); i++){
        int major = 0, minor = 0;
        if(a->cuDeviceGetAttribute(&major, 75 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */, dev) ||
           a->cuDeviceGetAttribute(&minor, 76 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */, dev)) return true;
        newest = std::max(newest, major*10+minor);
        if(newest >= 70) return true;
    }
    why = oldGpuText(newest);
    return false;
}

bool gpuZarrNvcompVersion(std::string &version, std::string &why, const bool load){
    version.clear();
    why.clear();
    if(!load){
        // (what the process's reads and writes have found, loading nothing)
        const Api* a = apiIfLoaded();
        const int st = a ? a->nvcompStatus(&why) : 0;
        if(st == 1) version = a->nv.version;
        else if(st != 2) why.clear();
        return st == 1;
    }
    // (without a GPU the driver can start on, that is the reason: a read would not get to nvCOMP)
    if(!gpuReadAvailable(why)) return false;
    const Api* a = api(&why);
    if(!a) return false;
    const CaptureRelaxed relaxed(a);
    if(!a->nvcomp(&why)) return false;
    // (and that it runs on device 0, the GPU gpuReadAvailable checked)
    CUdevice dev = 0;
    int major = 0, minor = 0;
    if(!a->cuDeviceGet(&dev, 0) && !a->cuDeviceGetAttribute(&major, 75, dev) && !a->cuDeviceGetAttribute(&minor, 76, dev) &&
       !nvcompRunsOn(a, major*10+minor, why)) return false;
    version = a->nv.version;
    return true;
}

void gpuSetNvcompLibrary(const std::string &path){
    setNvcompLibrary(path);
}

void gpuSetCufileLibrary(const std::string &path){
    setCufileLibrary(path);
}

void gpuReleaseBuffers(){
    // (no GPU read or write has loaded the driver: nothing was kept)
    if(const Api* a = apiIfLoaded()){
        // (its frees and stream queries with the thread's capture mode relaxed: see CaptureRelaxed)
        const CaptureRelaxed relaxed(a);
        releaseGpuBuffers(a);
    }
}

int gpuZarrRelaxCaptureMode(){
    const Api* a = api(nullptr);
    if(!a || !a->cuThreadExchangeStreamCaptureMode) return -1;
    int mode = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
    return a->cuThreadExchangeStreamCaptureMode(&mode) ? -1 : mode;
}

void gpuZarrRestoreCaptureMode(const int mode){
    const Api* a = mode >= 0 ? apiIfLoaded() : nullptr;
    if(!a || !a->cuThreadExchangeStreamCaptureMode) return;
    int m = mode;
    a->cuThreadExchangeStreamCaptureMode(&m);
}

uint8_t gpuReadZarr(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                    std::string &errString, const bool float16AsFloat32){
    return gpuReadZarr(regionsIn, cOrder, stream, threadsIn, errString, float16AsFloat32, nullptr);
}

// With CPPZARR_GPU_PROFILE=1, one line for every call, failed ones too, as it ends: whether the GPU was short of memory for it (for a part whole by
// nvCOMP's own figure: one that fits by the count alone, too), whether it used lent memory, its batches of decompression, and the thread that called:
// "short: yes (wants 1225 MiB, 361 counted, 400 MiB free), borrowed: no, batches: 4, thread 12345"; "not asked" in the brackets: it did not look
namespace {
struct SayShort {
    const CallEnd &e;
    ~SayShort(){
        if(!profileOn()) return;
        const auto up = [](const uint64_t b){ return (unsigned long long)std::max<uint64_t>(1, (b+(1 << 20)-1) >> 20); };
        char look[200] = "not asked)", counted[40] = "";
        if(e.counted) std::snprintf(counted, sizeof(counted), ", %llu counted", up(e.counted));
        if(e.looked) std::snprintf(look, sizeof(look), "wants %llu MiB%s, %llu MiB free), %llu MiB in idle buffers", up(e.wants), counted,
                                   (unsigned long long)(e.freeB >> 20), (unsigned long long)(e.own >> 20));
        long thread = 0;
    #ifdef __linux__
        thread = syscall(SYS_gettid);
    #endif
        std::fprintf(stderr, "cppzarr GPU read: short: %s (%s, borrowed: %s, batches: %llu, thread %ld\n", e.isShort ? "yes" : "no", look, e.borrowed ? "yes" : "no",
                     (unsigned long long)e.batches, thread);
    }
};
}  // namespace

namespace {
// Whether a read that is short of GPU memory asks for idle memory of the program's, and what it tells at its end (gpuaskwhen.h)
struct Asking {
    gpuaskwhen::Facts facts;
    gpuaskwhen::Read read;
    gpuaskwhen::Decision decision;
    gpuask::Work work;                       // (read.work)
    std::shared_ptr<gpuask::Offers> offers;  // (what read.offers were made from: the rounds of each)
    std::shared_ptr<gpuaskwhen::Memory> memory;
    gpuaskwhen::Time from, at;               // (when the look at whom to ask began, and when the question was put)
    bool isShort = false, buffersWait = false;
    double units = 0;                        // (what the CPU's threads share of the first part: gpuask::Crew)
    bool busyThen = false;                   // (the program's earlier work still ran then)
};

// The memory that a read's caller lends in the middle of the call (GpuZarrScratch's lender), and what outlives gpuReadZarrCall for it: the
// pieces go back once the read's slots are let go, on the thread that they came from
struct Borrow {
    std::unique_ptr<LenderThread<GpuZarrScratch, insideQuestion>> asker;
    // (over: asks no more, as with CPPZARR_GPU_ASK=never: the read made once more without them. out: pieces are out; touched: the read's work may
    // have used them; through: its parts are done in them, and that work has ended)
    bool over = false, asked = false, out = false, touched = false, through = false;
    // (nvFailed: see the read's; it is made once more then with onHost, nothing decoded on the GPU, but where that ends it: ended)
    bool nvFailed = false, ended = false, onHost = false;
    std::string pairFailed;                  // (nvCOMP failed on one of two parts at once: said on stderr once the host has decoded the read)
    // (refused: the read's first part was, before the question: a read that then fails in what it was lent lets go its buffers, as one refused does)
    bool refused = false;
    uint64_t reason = GpuZarrScratch::NoReason;  // (why pieces go back unused, where the read stops before its first use of them)
    gpuaskwhen::Time from;                   // (the question)
    uint64_t block = 0;                      // (the bytes of the offer that was lent)
    double waitMs = 0;                       // (its wait for the program's work before it)
    double costMs = 0;                       // (all that the read did only because it asked, without that wait)
    double goneMs = 0, askingMs = 0;         // (what the lender was not told of an offer's time: what the read had done since the decision, and what a question takes)
    // (for the forecast: the read's clock, when the program's work ended, and whether it waited or went another way than the one asked about)
    gpuaskwhen::Time began;
    gpuaskwhen::Clock clock{std::chrono::steady_clock::now()};
    EventSeen callerSeen{std::chrono::steady_clock::now()};
    Asking ask;
    bool waited = false, otherwise = false, pair = false;
    bool noMemory = false;                   // (the read failed for want of GPU memory)
    std::string line;                        // (the profile's, of a read whose pieces are still out as it is made)
};

// Gives back what is out. No lock of the library's may be held here, nor where the lender is asked (not a context's, its growth's, the contexts'
// table's, nor the turn): the lender may call the library, or wait for a thread that does
void giveBack(Borrow &b, GpuZarrScratch::Lender &l, const uint64_t state, const uint64_t reason){
    b.out = false;
    const gpuaskwhen::Clock::Stop stop(b.clock, gpuaskwhen::Clock::Look);
    const gpuaskwhen::Time t = std::chrono::steady_clock::now();
    l.state = state;
    l.reason = reason;
    b.asker->back(state, reason);
    l.backMs = gpuaskwhen::msBetween(t, std::chrono::steady_clock::now());
}

// The clock the forecasts' prices go by (gpucrew.h's pricedClock)
double priceClock(const Ctx &cx){
    return gpuask::pricedClock(cx.cc/10, cx.ghz, cx.sms);
}
// The profile's line on the prices of the forecasts, once a device
void sayPrices(const Ctx &cx){
    static std::atomic<uint64_t> said{0};
    const uint64_t bit = uint64_t(1) << ((unsigned)cx.device%64);
    if(said.load(std::memory_order_relaxed) & bit || said.fetch_or(bit) & bit) return;
    const double priced = priceClock(cx);
    const bool measured = gpuask::pricesFor(cx.cc/10, priced).measured;
    char to[48] = "";
    if(measured) std::snprintf(to, sizeof(to), "; prices for %.3f GHz", priced);
    std::fprintf(stderr, "cppzarr GPU: forecast prices: %s for this card (compute capability %d.%d, %d multiprocessors, clock %.3f GHz%s)\n", measured ? "measured" : "not measured", cx.cc/10, cx.cc%10, cx.sms, cx.ghz, to);
}
// What a read that was short of GPU memory leaves for the next ones: the time it took, and what came of the question. Returns the profile's words.
// lostMs: of a read that failed in lent memory and is made once more, from the question on (what the first run took before it, and the second takes again, is left out: little, without the files)
std::string tellAsked(Borrow &b, const GpuZarrScratch::Lender* const l, const double lostMs = 0){
    using namespace gpuaskwhen;
    Asking &ask = b.ask;
    if(ask.facts.ask == Switch::Never) return "";
    if(!ask.memory) return ask.buffersWait ? std::string(" | asks nobody: ")+words(Why::BuffersWait) : "";
    Outcome o;
    const Time t = std::chrono::steady_clock::now();
    if(b.asked && l){
        o = outcomeOf<GpuZarrScratch>(l->state, l->reason);
        o.block = b.block;
        o.lookMs = l->askMs+l->backMs+lostWaitMs(ask.read, ask.decision, b.waitMs);
        // (nothing was lent: the thread that asked ends here, which takes its time too)
        if(o.came == Came::Nothing) b.asker.reset();
        const Time now = std::chrono::steady_clock::now();
        notePause(*ask.memory, ask.facts, ask.read, o, b.costMs+msBetween(t, now), b.waitMs, now);
    }
    // (failed before the block's first use, and made once more: that time isn't the own way's, it is lost)
    if(lostMs > 0 && o.came == Came::Unused) o.came = Came::Again;
    const bool borrowed = o.came == Came::Borrowed;
    const double ms = ownMs(*ask.memory, ask.read, ask.decision, b.clock.at(t, borrowed), b.clock.took(Clock::Reading));
    // (busyMs: on the read's clock; seen to end somewhere between two looks, it held up nothing where both came before the question, as all until then is
    // the host's work, and else what it held up is not known)
    const CallerWork c = CallerWork::of(b.clock.at(b.callerSeen.busy, borrowed), b.clock.at(b.callerSeen.ended, borrowed)),
                     wall = CallerWork::of(msBetween(b.began, b.callerSeen.busy), msBetween(b.began, b.callerSeen.ended));
    const double busyMs = b.callerSeen.over && (c.exact || (ask.isShort && b.callerSeen.ended <= ask.at)) ? c.ms : -1;
    o.waited = b.waited;
    o.otherwise = b.otherwise;
    o.hidden = b.pair && hides(ask.decision, b.clock.took(Clock::Reading)-ask.read.readMs, ms);
    o.lostMs = lostMs;
    afterRead(*ask.memory, ask.decision, o, ms, busyMs, b.clock.whole(t));
    std::string w = profileWords(ask.read, ask.decision);
    if(ask.decision.why != Why::NoPrice && ask.read.fitted) w += ask.memory->constants[ask.read.codec].measured ? ", prices of this card" : ", prices not measured for this card";
    char s[240];
    if(b.asked && l){
        static const char* const came[] = {"not asked", "nothing", "not used", "borrowed", "failed in it", "work may run in it"};
        std::snprintf(s, sizeof(s), " | asked: %s (reason %llu), %.3f ms, back in %.3f ms; told %.3f ms, its own way %.3f, after a wait of %.3f ms (%.3f forecast), %.3f of it lost", came[std::min<uint64_t>(l->state, 5)], (unsigned long long)l->reason, l->askMs, l->backMs,
                      ask.decision.ms.empty() ? 0 : ask.decision.ms[0], ask.decision.zeroMs, b.waitMs, ask.decision.answer.busyMs, o.lookMs-l->askMs-l->backMs);
        w += s;
        // (the forecast's account of what borrowing cost, this read's in it)
        if(ask.decision.codec >= 0){
            std::snprintf(s, sizeof(s), "; %.3f ms lost by it so far", (double)ask.memory->state[ask.decision.codec].lostUs.load(std::memory_order_relaxed)/1e3);
            w += s;
        }
        std::snprintf(s, sizeof(s), "; to the lender without %.3f ms since that and %.3f of asking", b.goneMs, b.askingMs);
        w += s;
    }
    static const char* const own[] = {"whole", "one whole part at a time", "in rounds", "in smaller parts", "on the CPU", "failing"};
    if(ask.read.work){
        std::snprintf(s, sizeof(s), " | without lent memory %s, by %d threads, %.0f pieces at once%s", own[(int)ask.read.own], ask.read.cpus, ask.units, b.otherwise ? "; it went another way" : "");
        w += s;
    }
    if(whatToTell(ask.decision, o).tells){
        std::snprintf(s, sizeof(s), " | told %.3f ms of its own (%.3f before the question), the program's work %.3f ms, %.3f on that clock; forecast %.3f ms", ms, ask.read.before, wall.exact ? wall.ms : -1, busyMs,
                      borrowed ? ask.decision.answer.lentMs : ask.decision.answer.zeroMs);
        w += s;
        std::snprintf(s, sizeof(s), " for %.0f bytes decoded in %.0f frames, %.0f of them unshuffled, %.0f decoded before a wait", ask.read.decoded, ask.read.frames, ask.read.afterBytes, ask.read.cpuAheadBytes);
        w += s;
        long long batches = 0;
        for(const forecast::Batch &x : ask.read.ownBatches.batch) batches += x.times;
        std::snprintf(s, sizeof(s), "; without lent memory %s, %lld batches; %.3f ms of asking for the free memory left out", own[(int)ask.read.own], batches, b.clock.took(Clock::Free));
        w += s;
    }
    // (both forecasts, wherever there was one, whatever came of it: at the end of what was said last)
    const auto &a = ask.decision.answer;
    if(a.lentMs > 0 || a.zeroMs > 0){
        std::snprintf(s, sizeof(s), "; lent %.3f, own %.3f", a.lentMs, a.zeroMs);
        w += s;
    }
    return w;
}
}  // namespace

// The read itself (gpuReadZarr, below, around it): end, its context once known and how many slots it set aside
static uint8_t gpuReadZarrCall(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                               std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch, CallEnd &end, Borrow &borrow);

uint8_t gpuReadZarr(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                    std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch){
    // (a lender that counts as none, and no block: a read with no scratch, for all that follows. The scratch says that nothing was lent or needed)
    if(scratch && scratch->lender && !lenderOf(scratch) && !(scratch->base && scratch->bytes)){
        scratch->needed = scratch->used = scratch->least = 0;
        scratch->startShort = scratch->tight = false;
        scratch = nullptr;
    }
    // (a read whose error says its work may still run but set no slot aside, or from which an exception escaped once its
    // context was known: its context marked "cannot tell", for setAsideOnDevice: the work it may have left is on no slot
    // the library can ask. A safety net: every part of a read takes a slot (takePart), and a wait with no slot's stream
    // waits for nothing and says nothing (waitForStreams), so no error the read builds itself is known to say its work
    // may still run with none set aside; what remains is an exception escaping the read's own error handling, and paths
    // not foreseen)
    GpuZarrScratch::Lender* const lender = lenderOf(scratch);
    bool mayRun = false;
    CallEnd end;
    const SayShort say{end};
    auto once = [&](Borrow &b) -> uint8_t {
        // (of a read made once more, the profile tells the second)
        end = CallEnd();
        try{
            const uint8_t r = gpuReadZarrCall(regionsIn, cOrder, stream, threadsIn, errString, float16AsFloat32, scratch, end, b);
            mayRun = r && (end.setAside || saysWorkMayRun(errString));
            if(end.cx && mayRun && !end.setAside){
                std::string why;
                if(const Api* a = api(&why)) markCannotTell(a, *end.cx);
            }
            return r;
        }
        catch(...){
            if(end.cx){
                std::string why;
                if(const Api* a = api(&why)) markCannotTell(a, *end.cx);
            }
            throw;
        }
    };
    // (an exception that leaves the read: b's end gives the pieces back, as ones that work may still use once the read had claimed them)
    Borrow b;
    const uint8_t r = once(b);
    // (without lent memory: whether the next ones like it ask whatever is told. One that was known to fail beforehand always asks)
    if(b.ask.memory && b.ask.read.wholeBytes != UINT64_MAX && !b.out && (r ? b.noMemory && b.ask.read.own != gpuaskwhen::Own::Fails : !b.through)) b.ask.memory->pauses.failed((uint64_t)b.ask.read.wholeBytes, r != 0);
    if(!b.out) return r;
    // The read's slots are let go, its context popped, no lock held: the pieces go back. Work that may still run in them says so. A read that failed
    // otherwise is made once more without them: its result is that one's (but where nvCOMP's failure ends it)
    const bool used = !r || b.touched;
    giveBack(b, *lender, !r ? GpuZarrScratch::Used : !used ? GpuZarrScratch::Unused : mayRun ? GpuZarrScratch::MayRun : GpuZarrScratch::Again, used ? (uint64_t)GpuZarrScratch::NoReason : b.reason);
    const std::string told = tellAsked(b, lender, r ? gpuaskwhen::msBetween(b.from, std::chrono::steady_clock::now()) : 0);
    if(profileOn()) fprintf(stderr, "%s%s\n", r ? "cppzarr GPU read: failed after it was lent memory" : b.line.c_str(), told.c_str());
    if(!r || mayRun || b.ended) return r;
    b.asker.reset();
    errString.clear();
    Borrow again;
    again.over = true;
    again.onHost = b.nvFailed;
    const uint8_t second = once(again);
    if(!second && !b.pairFailed.empty()) noteNvcompFailed(b.pairFailed);
    return second;
}

static uint8_t gpuReadZarrCall(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                               std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch, CallEnd &end, Borrow &borrow){
    if(scratch){ scratch->needed = 0; scratch->used = 0; scratch->least = 0; scratch->startShort = false; scratch->tight = false; }
    GpuZarrScratch::Lender* const lender = lenderOf(scratch);
    if(lender && !borrow.over){ lender->state = GpuZarrScratch::NotAsked; lender->reason = GpuZarrScratch::NoReason; lender->ownBatches = lender->batches = 0; lender->askMs = lender->backMs = 0; }
    std::string why;
    const Api* a = api(&why);
    if(!a){
        errString = gpuText("GPU reads are not available: "+why);
        return 1;
    }
    const CallerFacts facts = callerFacts(a, scratch);
    if(regionsIn.empty()) return 0;
    // (what the read itself takes, for the forecast that tells whether borrowing is worth it: see gpuaskwhen.h. timed: for making and freeing buffers.
    // callerSeen: until when the program's earlier work went on)
    const gpuaskwhen::Time began = std::chrono::steady_clock::now();
    gpuaskwhen::Clock &clock = borrow.clock;
    EventSeen &callerSeen = borrow.callerSeen;
    Asking &ask = borrow.ask;
    borrow.began = began;
    clock = gpuaskwhen::Clock(began);
    callerSeen = EventSeen(began);
    auto timed = [&](const std::function<bool()> &f){ const gpuaskwhen::Clock::Stop stop(clock, gpuaskwhen::Clock::Buffers); return f(); };
    // (freeThen: what the first part's look found before the question)
    auto deviceFree = [&](const Api* const a){ const gpuaskwhen::Clock::Stop stop(clock, gpuaskwhen::Clock::Free); return freeGpuMemory(a); };
    uint64_t freeThen = 0;
    const CallInFlight inFlight(a);
    // (counted as under way in its context once that is known, after its entry gate: see CtxCall)
    CtxCall ctxCall;
    // (the thread's capture mode relaxed for the call, so that it runs beside a CUDA graph capture and leaves it
    // valid: see CaptureRelaxed)
    const CaptureRelaxed relaxed(a);
    CUcontext ctx = nullptr;
    bool pushed = false;
    Ctx*& cx = end.cx;
    const int threads = threadsIn > 0 ? threadsIn : std::max(1, cppzarrCallThreads());
    // The files are read with at least CPPZARR_GPU_READS (128) threads, however few the call has:
    // reading mostly waits on the storage, and cold reads from network storage need many at once
    // (batches of 4 hypercubes of 128 MiB over NFS, 5 cores: 1.3 times as fast at 32 as at 5;
    // batches of 512 single time points, 16 cores of a B200 node: 1.33-1.40 times as fast at 128 as
    // at 32, 1.23-1.36 at 64, and as fast from the page cache). Files in memory are read with fewer (see Pool), unless
    // CPPZARR_GPU_READS is set
    static const char* const readsSet = std::getenv("CPPZARR_GPU_READS");
    static const int minReaders = readsSet ? std::max(1, std::atoi(readsSet)) : 128;
    const Pool::Files indexes = readsSet ? Pool::NoFiles : Pool::Index, chunksData = readsSet ? Pool::NoFiles : Pool::Data;
    const int readers = std::max(threads, minReaders);
    // The time limit of the read's own GPU work (CPPZARR_GPU_TIMEOUT, see gpuTimeout; set once the outputs' bytes are
    // known; timeoutDflt: the limit it has by default), and an event recorded on the stream as the call starts: the clock starts once the work the caller
    // queued before the call is done. lostWhy: why the read's GPU work may still run when the call returns (a
    // timeout, or a wait that ended in a CUDA error), which then starts its error.
    // (spent: how much of the limit the check of a device's first spare block took, for the read's next wait, see waitFor; spentIn: the part that made it)
    double timeout = 30.0, timeoutDflt = 30.0, spent = 0;
    uint64_t spentIn = 0;
    CUevent callerDone = nullptr;
    std::string lostWhy;
    // (whether the read has queued work on its slots' streams: without, an error waits for nothing; ownWork: whether
    // any of it is work of its own, which may write into the outputs, and not only the streams' waits for the caller's
    // event: without, an error whose wait fails does not say that work may still write into out)
    bool queued = false, ownWork = false;
    // (whether the read took a slot: a read that took none outgrew no buffer, and frees nothing at its end, see
    // freeOrKeep)
    bool tookSlot = false;
    // (what each slot's stream waits for before the read's work on it: callerDone, or once the fills are queued an
    // event after them, fillsDone, so that no part places chunks before the fills; see the fills)
    CUevent after = nullptr, fillsDone = nullptr;
    // (the buffers the read's slots outgrew, GPU and pinned host memory: freed as the read ends, see freeOrKeep)
    std::vector<uint64_t> laterDev, laterHost;
    // (with CPPZARR_GPU_PROFILE=1, each read prints where its time went to stderr)
    const bool prof = profileOn();
    // (CPPZARR_GPU_STRICT=1: a read whose chunks would be decompressed on the host for want of nvCOMP fails
    // instead)
    const bool strict = envOn("CPPZARR_GPU_STRICT");
    // nvCOMP is loaded when a part first has streams it would decompress (below): asked, whether a part
    // had; have, whether it is there; why, the reason when not
    bool nvAsked = false, nvHave = false;
    std::string nvWhy;
    // (whether the read's chunks of nvCOMP's codecs are known to be decoded on the host for want of it, before
    // its parts are made: their parts are then sized by the bytes they stage, and their pinned buffers are not
    // kept above a cap, see below)
    bool hostRoute = false;
    // (whether the chunks of the decompressors that have not started in the read's context are decoded on the host in
    // this read, as nvCOMP's start there has no room: see Ctx's nvDec and the parts' "again")
    bool startShort = false;
    int startTries = 0;
    Plan P;
    ReadStats stats;
    std::deque<Pending> pending;
    Pair pair;
    // A read that the GPU lacks the memory for goes on "tight" (see the parts, below). noMemory: it failed for want of
    // GPU memory, and gives back its slots' GPU buffers as it ends; freedIdle: whether the library's idle buffers were
    // freed for it the last time it made room; turn: its waits for the other calls under way (after pending in
    // this scope, so that it ends before the call stops counting as under way)
    // (onHost: a read made once more after nvCOMP's failure in lent memory, which was short of it before)
    bool &noMemory = borrow.noMemory = false;
    bool tight = borrow.onHost, freedIdle = false, waited = false;
    // (for the profile: what the read has decompressed on the CPU for the way below, and how much of it before it first waited for work on the GPU, -1: it has not)
    uint64_t cpuDecoded = 0;
    int64_t cpuAtWait = -1;
    // (fromHost: from a part on, the read makes no GPU buffer: its chunks are decompressed on the CPU into its slot's pinned buffer, and the GPU
    // places the values straight from there: see toCpu)
    bool fromHost = false;
    // (gateWaited: the seconds it waited at its entry for a call short of GPU memory, for the profile)
    double gateWaited = 0;
    // (droppedOwn: whether the buffers of the slot its part is tried in were let go while no other call was under way: a
    // read whose first shortfall came beside another call keeps them then, and lets them go at a later one, see again)
    bool droppedOwn = false;
    // (dropsAfter: the part that the CPU's way began with, where GPU buffers were held then and the program's work was under way: they go once that part is
    // done, as a free waits for that work, beside which the CPU can decompress it; -1: none)
    int64_t dropsAfter = -1;
    // (freedAgainAt: the part, by its first chunk, tried again as it was after later frees that let go nothing of its
    // own: once a part, then it is cut; see again)
    size_t freedAgainAt = ~size_t(0);
    // (leftAt: the smallest part, by its first chunk, that was tried again without what its refused try had made)
    size_t leftAt = ~size_t(0);
    RoomTurn turn(a);
    // GPU memory lent to the read (scratch, see GpuZarrScratch): its parts' places in it, and what they needed; lending:
    // a scratch whose call makes no buffers of its own to keep (keep false). mine: the buffers the read made for itself
    // alone, by the slot the part that uses them took (freed at its end, never put in a slot); partIds: the parts'
    // numbers.
    Lent lent;
    // (byItself: GpuZarrScratch's item 13: a lender to be asked by the forecast, and no block: a call with no scratch, whose own
    // buffers are kept. AskAlways is a call that was lent nothing)
    const bool byItself = lender && lender->when != GpuZarrScratch::AskAlways && !(scratch->base && scratch->bytes);
    const bool lending = scratch && !scratch->keep && !byItself;
    // (asked: a call that passed lent memory, keep or not, and may be asked or answered as one for nvCOMP's start or a
    // setup: not one whose caller says its allocators cache nothing, which is treated there as a call with no scratch
    // (GpuZarrScratch's item 10); lending still decides the block and its layout. startShortCpu: chunks decoded on
    // the CPU for want of nvCOMP's start, within the short second too (the scratch's startShort, item 11))
    const bool asked = scratch && !scratch->nothingCached && !byItself;
    // (nowhere: a call that is to run in lent memory, got none, and says that no allocator caches any. Short of GPU memory its parts are done as
    // those of a call with no scratch, rounds and all (planOf), in its slots' buffers (inSlots), which it doesn't keep: letGoSlots. Not on the CPU:
    // with no room for its smallest part it gets the error, see mayCpu)
    const bool nowhere = lending && scratch->nothingCached && !(scratch->base && scratch->bytes);
    bool inSlots = false;
    // (such a call whose lender, always asked otherwise, was not: see planOf)
    bool unasked = false;
    // (what the part in its slots and the one before it take of their planned size, laid out)
    uint64_t thisNeed = 0, beforeNeed = 0;
    size_t atPart = 0;
    // (the read turned to another way: what it needs counts from here on, without the part before)
    auto needAnew = [&](){
        lent.restart();
        thisNeed = beforeNeed = 0;
    };
    bool startShortCpu = false;
    std::vector<std::pair<Slot*, PartBufs>> mine;
    uint64_t partIds = 0, ownMade = 0;
    auto mineOf = [&](Slot* sl) -> PartBufs& {
        for(auto &m : mine) if(m.first == sl) return m.second;
        mine.emplace_back(sl, PartBufs());
        mine.back().second.from = 2;
        return mine.back().second;
    };
    // (the read's own buffers of a slot's parts let go into laterDev, for freeOrKeep to free: of slot sl, or of every
    // slot (nullptr), or with except of every slot but sl)
    auto dropMine = [&](Slot* sl, const bool except = false){
        for(auto &m : mine){
            if(sl && (except ? m.first == sl : m.first != sl)) continue;
            for(int k = 0; k < 4; k++) if(m.second.p[k]){
                laterDev.push_back((uint64_t)m.second.p[k]);
                ownMade += m.second.b[k];
                m.second.p[k] = 0;
                m.second.b[k] = 0;
            }
        }
    };
    // (inSlots: the buffers of the slots that the read used, into laterDev likewise; not in a context that frees nothing. Under the context's lock)
    std::vector<Slot*> usedSlots;
    auto letGoSlots = [&](){
        if(!inSlots || !cx || keepsBuffers(*cx)) return;
        for(Slot* sl : usedSlots) if(!sl->busy && !sl->lost && !sl->dead){
            ownMade += sl->compBytes+sl->decBytes+sl->workBytes+sl->tempBytes;
            dropDevice(*sl, laterDev);
        }
        roomShort(*cx, laterDev);
    };
    auto report = [&](){
        if(!scratch) return;
        scratch->needed = lent.needed;
        scratch->used = lent.used;
        scratch->least = lent.part;
        scratch->startShort = startShortCpu;
        scratch->tight = tight && !borrow.through;
    };
    // A part's end: waits for its GPU work, with a time limit (timeout, from the end of the caller's work before
    // the call: nvCOMP never finished on some damaged data, and a call that waited for it would never return),
    // checks its decompression, frees its slot. A part whose work did not finish, or whose wait ended in a CUDA
    // error, has its slot set aside until that work ends, and the read's error says that its work may still write into
    // out.
    // (nvCOMP failed on a stream: once the parts in flight have ended the whole read is made again with every chunk decoded on the
    // host, onHostNow from then on)
    bool &nvFailed = borrow.nvFailed;
    bool onHostNow = borrow.onHost;
    nvFailed = onHostNow;
    // (a chunk the host cannot decode: the read's error)
    auto refused = [&](const Chunk &c, const std::string &why){
        borrow.ended = nvFailed;
        return Fail("The chunk "+*c.path+" "+why+(nvFailed ? AfterDamage : ""));
    };
    // nvCOMP reported an error for streams of codec k in part q, or nothing at all: the whole read is made again on the host. All of
    // it: after such an error no part of the read is taken as good. The first chunk nvCOMP failed on is decoded on the host at once: if the
    // host cannot either, the data is damaged, and the read fails here with the host's reason, as a read on the CPU does, and not
    // after a damaged array was read and decoded twice. With CPPZARR_GPU_STRICT a chunk that the host decodes and nvCOMP does not
    // fails the read. The part's GPU work has ended, and its slot is still the read's.
    // (alone: nothing else in the part failed. Sound zstd frames of another size than the chunk's are no damage)
    auto hostAgain = [&](Pending &q, const int k, const bool alone){
        // (two parts at once: its bytes may be gone, see Pair. The read made once more on the host tells damaged data from sound data. With
        // CPPZARR_GPU_STRICT it is made as with nobody to ask, finds the same, and says it)
        if(pair.slot[0]){
            nvFailed = !strict;
            if(nvFailed) borrow.pairFailed = "nvCOMP "+std::string(a->nv.version)+" reported an error in a read of "+std::to_string(P.chunks.size())+" chunks";
            throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP failed in a read in lent memory");
        }
        static const char* names[NCodecs] = {"zstd", "lz4", "deflate", "gzip", "snappy"};
        const Pending::Results &w = q.results[k];
        const uint64_t n = q.streamChunk[k].size();
        uint8_t* const h = q.host;
        // (into the staging buffer, over the streams' tables, which the GPU is done with)
        ck(a, a->cuMemcpyDtoHAsync(h+w.in, w.got, 8*n, q.slot->stream), "cuMemcpyDtoHAsync");
        ck(a, a->cuMemcpyDtoHAsync(h+w.bytes, w.status, 4*n, q.slot->stream), "cuMemcpyDtoHAsync");
        lostWhy = waitForStreams(a, &q.slot->stream, 1, timeout, "read", callerDone, ownWork, nullptr, &spent);
        if(!lostWhy.empty()) throw Fail(lostWhy);
        const uint64_t* got = reinterpret_cast<const uint64_t*>(h+w.in);
        const uint64_t* want = reinterpret_cast<const uint64_t*>(h+w.want);
        const int32_t* status = reinterpret_cast<const int32_t*>(h+w.bytes);
        uint64_t bad = 0, first = n;
        for(uint64_t i = 0; i < n; i++) if((status[i] != 0 || got[i] != want[i]) && !bad++) first = i;
        if(!bad) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP's results could not be read back");
        nvFailed = true;
        const Chunk &c = P.chunks[q.streamChunk[k][first]];
        {
            const Region &r = P.regions[c.region];
            std::vector<uint8_t> decoded(r.chunkBytes);
            std::string w2;
            if(decodeChunk(r.compressor, false, h+c.at, c.bytes, decoded.data(), r.chunkBytes, w2)){
                bool sound = alone;
                for(uint64_t i = first; i < n && sound; i++) if(status[i] != 0 || got[i] != want[i]){
                    const Chunk &o = P.chunks[q.streamChunk[k][i]];
                    sound = P.regions[o.region].compressor == "zstd" && zstdSound(h+o.at, (size_t)o.bytes);
                }
                nvFailed = !sound;
                throw refused(c, w2);
            }
        }
        const std::string what = "nvCOMP "+std::string(a->nv.version)+" could not decompress "+std::to_string(bad)+" of "+std::to_string(n)+" "+names[k]+
                                 " streams that the CPU does decompress (the first in "+*c.path+", "+
                                 (status[first] == NoStatus ? "no status" : "status "+std::to_string(status[first]))+")";
        borrow.ended = strict;
        if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and "+what);
        noteNvcompFailed(what);
    };
    // The check of part q's guards failed (see GuardBytes): the read is made again on the host, or, for the last guard, ends
    auto guardChanged = [&](const Pending &q, const bool last){
        const std::string what = "a check of nvCOMP "+std::string(a->nv.version)+"'s output failed";
        nvFailed = true;
        borrow.ended = last || strict;
        if(last) throw Fail(CPPZARR_GPU_ERROR_PREFIX+what+AfterDamage);
        const std::string where = " in a read of "+std::to_string(P.chunks.size())+" chunks (the first "+*P.chunks[q.firstChunk].path+")";
        if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and "+what+where);
        noteNvcompFailed(what+where);
    };
    // (keep: its slot stays the read's, for the next part)
    auto finishPart = [&](Pending &q, const bool keep = false){
        if(cpuDecoded && cpuAtWait < 0 && a->cuEventQuery(q.done)) cpuAtWait = (int64_t)cpuDecoded;
        try{ waitFor(a, q.done, timeout, "read", callerDone, true, &callerSeen, &spent); }
        catch(const std::exception &e){
            lostWhy = e.what();
            throw;
        }
        // (the time of a check counts until the part that made it has ended, and no longer)
        if(q.id >= spentIn) spent = 0;
        if(q.ev[0]){
            for(int k = 0; k < 3; k++){
                float g = 0;
                a->cuEventElapsedTime(&g, q.ev[k], q.ev[k+1]);
                stats.gpu[k] += g;
            }
        }
        for(CUevent &e : q.ev) if(e){ a->cuEventDestroy(e); e = nullptr; }
        if(q.up) a->cuEventDestroy(q.up);
        a->cuEventDestroy(q.done);
        q.up = q.done = nullptr;
        // (its GPU work done: its place in lent memory free for the parts after it)
        lent.give(q.id);
        if(!q.slot) return;
        uint64_t hit[2] = {0, 0}, bad[NCodecs] = {}, all = 0;
        if(q.small && q.guarded) memcpy(hit, q.small+16*NCodecs, 16);
        for(int k = 0; k < NCodecs && q.small; k++) if(!q.streamChunk[k].empty()){
            memcpy(&bad[k], q.small+16*k, 8);
            all += bad[k];
        }
        const bool last = hit[1] && !q.roomy;
        for(int k = 0; k < NCodecs && !nvFailed && !last && !(hit[0] && pair.slot[0]); k++) if(bad[k]) hostAgain(q, k, all == bad[k] && !hit[0] && !hit[1]);
        if(last || ((hit[0] || hit[1]) && !nvFailed)) guardChanged(q, last);
        // (its chunks' places in their files again, for a read made again on the host)
        for(size_t i = 0; i < q.inFile.size(); i++){
            P.chunks[q.firstChunk+i].at = q.inFile[i].first;
            P.chunks[q.firstChunk+i].bytes = q.inFile[i].second;
        }
        if(keep || pair.has(q.slot)) return;
        std::lock_guard<std::mutex> g(cx->m);
        q.slot->busy = false;
        q.slot = nullptr;
    };
    // The slots of two parts at once let go, once both have ended
    auto endPair = [&](){
        if(!pair.slot[0]) return;
        std::lock_guard<std::mutex> g(cx->m);
        for(Slot* &x : pair.slot) if(x){ x->busy = false; x = nullptr; }
        pair.on = false;
    };
    // After an error: the GPU work queued so far on the streams of the parts in flight ends before their slots are
    // reused, waited for with the same limit, one for all of them (never without one); if it does not end in time, or
    // the wait ends in a CUDA error, those slots are set aside until it ends (see lostWorkPendingLocked) and lostWhy
    // says why. The buffers the read outgrew are freed or kept, and the context is popped.
    auto fail = [&](){
        if(pushed && queued && lostWhy.empty()){
            CUstream st[2] = {nullptr, nullptr};
            size_t n = 0;
            for(auto &q : pending) if(q.slot && q.slot->stream && n < 2) st[n++] = q.slot->stream;
            lostWhy = waitForStreams(a, st, n, timeout, "read", callerDone, ownWork, nullptr, &spent);
        }
        if(cx){
            std::lock_guard<std::mutex> g(cx->m);
            // (of two parts at once both slots, whichever part still runs: its bytes and its results lie in the first one's pinned memory)
            for(Slot* x : pair.slot) if(x && std::none_of(pending.begin(), pending.end(), [&](const Pending &q){ return q.slot == x; })){
                pending.emplace_back();
                pending.back().slot = x;
            }
            for(auto &q : pending){
                if(!q.slot) continue;
                if(!lostWhy.empty()){
                    setAside(a, *cx, *q.slot);
                    end.setAside++;
                }
                else{
                    // (a read that failed for want of GPU memory keeps none: its slots' GPU buffers go with the ones
                    // it outgrew; but in a context marked "cannot tell", which frees nothing, its slots keep them, see
                    // keepsBuffers)
                    if((noMemory || borrow.refused || dropsAfter >= 0) && !keepsBuffers(*cx)) dropDevice(*q.slot, laterDev);
                    q.slot->busy = false;
                }
            }
            letGoSlots();
        }
        for(auto &q : pending){
            for(CUevent e : q.ev) if(e) a->cuEventDestroy(e);
            if(q.up) a->cuEventDestroy(q.up);
            if(q.done) a->cuEventDestroy(q.done);
        }
        pending.clear();
        // (the buffers the read made for itself go with the ones it outgrew: while work that may still use them may run, a
        // slot of the context is set aside, and freeOrKeep keeps them in the context's list until no slot is)
        dropMine(nullptr);
        // (after a failure for want of GPU memory, or before what was to go had gone, see dropsAfter, with the idle slots' GPU buffers when they are freed now)
        if(cx && tookSlot) freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, (noMemory || dropsAfter >= 0) && lostWhy.empty(), &ctxCall);
        report();
        if(pushed){ CUcontext c; a->cuCtxPopCurrent(&c); }
    };
    try{
        // the outputs' context (the same for all), made current for the call
        for(const auto &g : regionsIn){
            if(!isGpuMemory(a, g.out)) throw Fail("The output for "+g.array->get_fileName()+" is not GPU memory");
            const CUcontext c = memoryContext(a, g.out);
            if(ctx && c != ctx) throw Fail("All outputs of one GPU read must be on the same GPU");
            ctx = c;
        }
        ck(a, a->cuCtxPushCurrent(ctx), "cuCtxPushCurrent");
        pushed = true;
        // (lent memory that is not device memory of the outputs' context: fails here, with nothing queued)
        if(scratch && scratch->base && scratch->bytes){
            std::string w;
            if(!lentMemoryOk(a, scratch->base, scratch->bytes, ctx, w)) throw Fail("The GPU memory lent to this read (GpuZarrScratch) "+w);
            lent.set(scratch->base, scratch->bytes);
        }
        // (a stream that is being captured into a CUDA graph, or the legacy default stream beside such a capture of a
        // stream that synchronizes with it: fails here, with nothing set up or queued and the capture as it was)
        checkCallerStream(a, (CUstream)stream, "read");
        // (fails at once while the work of an earlier call that timed out may still run in this context: see
        // lostWorkPendingLocked)
        cx = &context(a, ctx);
        // (while another call in the context waits for its turn for want of GPU memory, this one waits for it first, up to
        // CPPZARR_GPU_TIMEOUT if set, else 30 s: its outputs, by which its own limit goes, are not looked at yet; see
        // roomGate)
        if(cx->roomWanted.load() > 0){
            const auto tg = std::chrono::steady_clock::now();
            roomGate(*cx, gateSeconds(gpuTimeout(a, 30.0), 30.0));
            gateWaited = std::chrono::duration<double>(std::chrono::steady_clock::now()-tg).count();
            // (a capture begun on its stream meanwhile is refused before anything is recorded there)
            checkCallerStream(a, (CUstream)stream, "read");
            cx = &context(a, ctx);
        }
        ctxCall.enter(*cx);
        if(lender) cx->callerContext = facts.context;
        if(prof) sayPrices(*cx);
        // (before anything else on the caller's stream, the only thing the read queues there: its slots' streams wait
        // for it, see timeout)
        // (made as setup, short of GPU memory as a part is: see setupWithRoom)
        setupWithRoom(a, *cx, [&](){
            CUevent e = nullptr;
            ckSetup(a, a->cuEventCreate(&e, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            callerDone = e;
        }, [](std::vector<uint64_t>&){}, turn, gpuTimeout(a, 30.0), "read", regionsIn.size() > 1, laterDev, laterHost, freedIdle, noMemory,
           lending, lent.room(), asked);
        ck(a, a->cuEventRecord(callerDone, (CUstream)stream), "cuEventRecord");
        after = callerDone;
        // (the codecs the chunks are planned for: every one until nvCOMP has been asked for, then the
        // ones it has)
        std::vector<bool> gpuCodec(NCodecs, true);

        // ---- what to read: every region's chunks, from their shards' indexes or as files
        const auto t0 = std::chrono::steady_clock::now();
        auto now = [&](){ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count(); };
        planRegions(regionsIn, cOrder, float16AsFloat32, P);
        planFiles(P);
        std::string err;
        {
            const gpuaskwhen::Clock::Stop stop(clock, gpuaskwhen::Clock::Reading);
            err = pool().run((int64_t)P.files.size(), readers, [&](int64_t i){
                findChunks(*P.files[i], P.regions[P.files[i]->region]);
            }, indexes);
        }
        if(!err.empty()) throw Fail(err);
        for(const auto &f : P.files) if(!f->error.empty()) throw Fail("The shard "+f->path+" "+f->error+" (it may be damaged, or not match the array's metadata)");
        // (in file and offset order)
        for(auto &f : P.files){
            typedef std::tuple<std::vector<uint64_t>, uint64_t, uint64_t> Found;
            std::sort(f->found.begin(), f->found.end(), [](const Found &x, const Found &y){ return std::get<1>(x) < std::get<1>(y); });
            for(const auto &e : f->found){
                P.chunks.push_back({f->region, std::get<0>(e), &f->path, std::get<1>(e), std::get<2>(e), onHostNow && P.regions[f->region].compressor != "none", false});
                P.regions[f->region].present++;
                stats.stored += std::get<2>(e);
            }
        }
        stats.find = now();
        // the regions' groups: how the GPU places their blocks (data type size, chunk shape and
        // axis order, byte swapping, widening)
        std::map<std::tuple<uint64_t, std::vector<uint64_t>, std::vector<uint64_t>, int, int>, uint64_t> groups;
        for(auto &r : P.regions){
            auto key = std::make_tuple(r.ts, r.inner, r.axes, r.swapUnit, r.widen);
            auto it = groups.find(key);
            if(it == groups.end()) it = groups.emplace(key, groups.size()).first;
            r.group = it->second;
        }
        const uint64_t ndim = P.regions[0].ndim, nr = P.regions.size();
        for(const auto &r : P.regions) if(r.ndim != ndim) throw Fail("All arrays of one GPU read must have the same number of dimensions");
        // the tables of the regions and groups, the same for every part
        std::vector<uint64_t> rout(nr);
        std::vector<int64_t> rshape(nr*ndim), rstride(nr*ndim);
        for(size_t i = 0; i < nr; i++){
            const Region &r = P.regions[i];
            rout[i] = (uint64_t)(uintptr_t)regionsIn[i].out;
            int64_t acc = 1;
            for(uint64_t k = 0; k < ndim; k++){
                const uint64_t d = cOrder ? ndim-1-k : k;
                rshape[i*ndim+d] = (int64_t)r.rshape[d];
                rstride[i*ndim+d] = acc;
                acc *= (int64_t)r.rshape[d];
            }
        }
        // (per group: the chunk's dimensions in storage order and the array axis of each)
        std::vector<int64_t> gdims(groups.size()*ndim);
        std::vector<int32_t> gaxes(groups.size()*ndim);
        for(const auto &kv : groups){
            const auto &inner = std::get<1>(kv.first);
            const auto &axes = std::get<2>(kv.first);
            for(uint64_t k = 0; k < ndim; k++){
                gdims[kv.second*ndim+k] = (int64_t)inner[axes[k]];
                gaxes[kv.second*ndim+k] = (int32_t)axes[k];
            }
        }
        // (the time limit: by default 30 s and 1 s per 50 MB of the read's outputs; before the fills, which
        // an error waits for with it)
        {
            uint64_t outAll = 0;
            for(const auto &r : P.regions){
                uint64_t n = r.outTs;
                for(auto v : r.rshape) n *= v;
                outAll += n;
            }
            timeoutDflt = 30.0+(double)outAll/50e6;
            timeout = gpuTimeout(a, timeoutDflt);
        }
        // A part's slot, taken for the read: its stream waits for after (the caller's work, or the fills) first. Its stream
        // is made the first time, as setup: short of GPU memory with no part of the read in flight, room is made for it
        // (setupWithRoom); with one in flight, the stream is left unmade and the read goes on tight in that part's slot
        // (see the parts below)
        // (large: the read's parts are large ones, see mayLarge)
        bool large = false;
        // (kept: one that keeps a large part's buffers, if any is idle)
        auto takePart = [&](Slot* prefer = nullptr, const bool kept = false){
            pending.emplace_back();
            Pending &q = pending.back();
            q.id = ++partIds;
            q.slot = large || kept ? &takeLargeSlot(*cx, prefer) : prefer ? &takeSlotAgain(*cx, prefer) : &takeSlot(*cx);
            tookSlot = true;
            queued = true;
            if(pending.size() > 1){
                try{ slotStream(a, *q.slot, after); }
                catch(const NoGpuMemory &e){ if(!e.setup) throw; }
                return;
            }
            Slot* sl = q.slot;
            setupWithRoom(a, *cx, [&](){ slotStream(a, *sl, after); }, [&](std::vector<uint64_t> &dev){ dropDevice(*sl, dev); }, turn, timeout,
                          "read", nr > 1, laterDev, laterHost, freedIdle, noMemory, lending, lent.room(), asked);
        };
        // regions with chunks that were not found start as the fill value: on the stream of the first part's slot,
        // taken for them, and every part's slot's stream waits for them (a part places its chunks over a fill)
        auto fillMissing = [&](){
            for(size_t i = 0; i < nr; i++){
                const Region &r = P.regions[i];
                if(r.present >= r.nChunks) continue;
                uint64_t elems = 1;
                for(auto v : r.rshape) elems *= v;
                bool same = true;
                for(uint64_t j = 1; j < r.outTs; j++) same = same && r.fill[j] == r.fill[0];
                if(pending.empty()) takePart(nullptr, true);
                const CUstream s = pending.back().slot->stream;
                ownWork = true;
                NvStartGuard guard;
                const GrowPlan grow{nullptr, -1, s, timeout, timeoutDflt, turn.waits, guard, callerDone, nullptr};
                if(same) fillMemory(a, *cx, grow, (CUdeviceptr)rout[i], r.fill[0], elems*r.outTs);
                else{
                    uint64_t lo = 0, hi = 0;
                    memcpy(&lo, r.fill, 8);
                    memcpy(&hi, r.fill+8, 8);
                    CUdeviceptr o = (CUdeviceptr)rout[i];
                    int tsv = (int)r.outTs;
                    void* args[] = {&o, &elems, &tsv, &lo, &hi};
                    launchKernel(a, *cx, grow, cx->fill,
                                 (unsigned)std::max<uint64_t>(1, std::min<uint64_t>((elems+255)/256, 32*(uint64_t)cx->sms)), args, "cuLaunchKernel (fill)");
                }
            }

            if(!pending.empty()){
                ck(a, a->cuEventCreate(&fillsDone, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
                ck(a, a->cuEventRecord(fillsDone, pending.back().slot->stream), "cuEventRecord");
                after = fillsDone;
            }
        };
        fillMissing();

        // ---- the parts: up to 4 runs of consecutive chunks of at least CPPZARR_GPU_PART_MB (32) MB
        // of stored bytes each, each in a slot of its own (staging and GPU buffers). A part is read
        // and set up on the host while the GPU decompresses and places the one before it: a call's
        // reading overlaps its GPU work, and its GPU buffers hold a part of it, not all of it. (Each
        // part costs the GPU about 1.5 ms more on a TITAN V, nvCOMP's own: 10 parts of a 4x128 MiB
        // read took longer than 4, and a 10x8 MiB read was faster in one.) Bigger reads are split
        // into parts of at most CPPZARR_GPU_PART_MAX_MB (64) MB, so that the buffers of the parts in
        // flight stay small next to the outputs, however much a call reads: batches of 128
        // hypercubes of 128 MiB, two calls at once on a B200, read as fast in 256 MB parts as in
        // 1024 MB ones with half the GPU memory (51 GiB against 102), and batches of 512 ran out of
        // memory in 1024 MB parts. 64 MB by default (256 through 1.9.0): a 1 GiB read of uint16
        // in blosc zstd chunks of 128^3 kept 1.1 GiB of GPU memory against 2.4. Uncompressed chunks, blosc lz4 and
        // blosc zlib are as fast or faster in 64 MB parts; zstd, blosc zstd and gzip are slower, reads of several GiB most
        // (zstd up to 1.2 times 1.9.0's time, gzip twice): nvCOMP takes nearly as long for a small part of those as for
        // a large one, for gzip as long as for the part's longest stream. So a read of more than 256 MB of them goes in parts
        // of a quarter of it, at most 256 MB, where the GPU has room for them: see mayLarge and roomForLarge.
        // GPUDirect Storage: each part's stored bytes read with cuFile straight into its GPU buffer
        // (then copied to the host, where its chunks are set up as for other reads) where nvidia-fs
        // is loaded, or wherever CPPZARR_GDS=1 asks for it (without nvidia-fs cuFile reads through
        // host memory: for testing). CPPZARR_GDS=0: never. (Not loaded at all without nvidia-fs:
        // opening cuFile's driver can leave a cufile.log in the working folder.)
        static const int gdsWanted = [](){
            const char* e = std::getenv("CPPZARR_GDS");
            return e && *e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
        }();
        const Cufile* cf = nullptr;
        if(gdsWanted > 0 || (gdsWanted < 0 && nvidiaFsLoaded())){
            std::string w;
            cf = cufile(&w);
            if(!cf && gdsWanted > 0) throw Fail(gpuText("GPUDirect Storage was asked for (CPPZARR_GDS=1), but "+w));
        }
        if(cf){
            std::lock_guard<std::mutex> g(cx->m);
            if(!cx->copyStream) ck(a, a->cuStreamCreate(&cx->copyStream, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        }
        stats.gds = cf ? (cf->nvfs ? 2 : 1) : 0;
        double partMB = 32, partMaxMB = 64;
        if(const char* e = std::getenv("CPPZARR_GPU_PART_MB")) partMB = std::atof(e);
        if(const char* e = std::getenv("CPPZARR_GPU_PART_MAX_MB")) partMaxMB = std::atof(e);
        // Without nvCOMP the chunks of its codecs are decoded on the host into the part's pinned staging, after
        // its stored bytes, and uploaded: those parts are sized by the bytes they stage, stored and decoded, so
        // that a part's pinned and GPU buffers stay within CPPZARR_GPU_PART_MAX_MB however well the data
        // compresses (by stored bytes alone, a part of 256 MB of constant data staged GBs). Known before the
        // parts are made when a region's codec is one nvCOMP decompresses (blosc but blosclz, the zstd and gzip
        // codecs): nvCOMP is then asked for here, which loads it (with nvCOMP, the parts are those of the
        // stored bytes, as before; the note and CPPZARR_GPU_STRICT wait for a part with streams for it, below)
        bool nvCodecs = false;
        for(const Region &r : P.regions)
            nvCodecs = nvCodecs || r.compressor == "zstd" || r.compressor == "gzip" || (r.compressor == "blosc" && r.z->get_cname() != "blosclz");
        if(nvCodecs){
            std::string w;
            hostRoute = !a->nvcomp(nullptr) || !nvcompRunsOn(a, cx->cc, w);
            // (nvCOMP is there: a decompressor the regions need whose start failed in this context, or has not started
            // while a call here found its start short of GPU memory within the second (Ctx's nvShortUntil) and the device
            // still has less than the start needs free (asked then only: the call does not make room for it again), is as
            // no nvCOMP for this read: its chunks are decoded on the host, said once on stderr; with CPPZARR_GPU_STRICT the
            // read fails)
            bool codec[NCodecs] = {false, false, false, false, false};
            if(!hostRoute) for(const Region &r : P.regions) regionCodecs(r, codec);
            std::string why, file;
            for(int k = 0; k < NCodecs && !hostRoute; k++){
                if(!codec[k]) continue;
                const int st = cx->nvDec[k].load();
                if(st == NvCannotStart) why = nvCannotStartWhy(nvPartName(k, true));
                // (a read that may still ask its caller to give its allocator's cache back for the start (giveBackOpen) is
                // planned for nvCOMP within the second too, so that it reaches that question)
                else if(st == NvNotUsed && nvShortNow(*cx) && !giveBackOpen(a, *cx, asked, codec, -1)){
                    const uint64_t need = nvStartNeed(*cx, codec[Zstd] && cx->nvDec[Zstd].load() == NvNotUsed), freeB = deviceFree(a);
                    if(!freeB || freeB >= need) continue;
                    why = nvStartShortWhy(need, need, freeB);
                    startShort = true;
                }
                else continue;
                for(const Region &r : P.regions){
                    bool rc[NCodecs] = {false, false, false, false, false};
                    regionCodecs(r, rc);
                    if(rc[k]){ file = r.z->get_fileName(); break; }
                }
                if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and chunks of "+file+
                                      " would be decompressed on the CPU: nvCOMP is not available ("+why+")");
                a->noteNoNvcomp(why);
                hostRoute = true;
                // (within the short second: on the CPU for want of nvCOMP's start, GpuZarrScratch's item 11)
                if(startShort) startShortCpu = true;
            }
        }
        auto staged = [&](const Chunk &c){
            return c.bytes+((hostRoute || c.host) && P.regions[c.region].compressor != "none" ? P.regions[c.region].chunkBytes : 0);
        };
        uint64_t stagedAll = 0;
        if(hostRoute) for(const Chunk &c : P.chunks) stagedAll += staged(c);
        else stagedAll = stats.stored;
        // (CPPZARR_GPU_PART_SCALE, for the tests alone: the 64 and the 256 MB times so much)
        const char* const scaleSet = std::getenv("CPPZARR_GPU_PART_SCALE");
        const double partScale = scaleSet && *scaleSet ? std::atof(scaleSet) : 1;
        if(!std::getenv("CPPZARR_GPU_PART_MAX_MB")) partMaxMB *= partScale;
        const uint64_t largeMost = envBytes(256*partScale, 1e6);
        auto partOf = [&](const uint64_t most){ return std::max<uint64_t>({1, envBytes(partMB, 1e6), std::min<uint64_t>((stagedAll+3)/4, most)}); };
        const uint64_t smallBytes = partOf(envBytes(partMaxMB, 1e6)), largeBytes = partOf(largeMost);
        uint64_t partBytes = smallBytes;
        // Whether the read may go in large parts at all: of more than 256 MB of chunks for nvCOMP that are all zstd's or blosc zstd's, or all the gzip codec's, whose parts take
        // nearly as long whatever they hold (its first part says whether they are: mostly; others are as fast or faster in parts of 64), in buffers of the library's own that are kept, not after a borrowed or a failed read, and
        // alone in its context (below). Not with GPUDirect Storage, for which there are no times
        const bool gzips = !P.regions.empty() && P.regions[0].compressor == "gzip";
        const bool largeKind = !std::getenv("CPPZARR_GPU_PART_MAX_MB") && stagedAll > largeMost && largeBytes > smallBytes && !cf && !hostRoute && !onHostNow && !tight &&
                              (!scratch || byItself) && !borrow.over &&
                              std::all_of(P.regions.begin(), P.regions.end(), [&](const Region &r){
                                  bool codec[NCodecs] = {};
                                  regionCodecs(r, codec);
                                  return gzips ? r.compressor == "gzip" : codec[Zstd];
                              });
        // (beside another GPU read or write, also one that waits for memory, its parts are as ever, and so are those of the next reads: calls side by side keep no more
        // than they did. One that others join goes on so from its next part on, see smaller)
        auto beside = [&](){ return cx->inFlight.load() != 1 || cx->roomWanted.load() > 0 || !freesNow(a, *cx); };
        bool mayLarge = largeKind;
        if(largeKind && beside()){
            std::lock_guard<std::mutex> g(cx->m);
            cx->largeParts = Ctx::Refused;
            cx->largeSince = 0;
            mayLarge = false;
        }
        // (large: the read's parts are large ones, from part largeFrom on. The first of them at once where two idle slots keep the buffers of such parts:
        // the driver is not asked, whatever is free beside them. Those let go since they were chosen: Refused)
        // (tooLarge: a large part of this read found no room: none is planned any more; looked: whether there is room was asked)
        bool tooLarge = false, looked = false;
        size_t largeFrom = 0;
        if(mayLarge){
            std::lock_guard<std::mutex> g(cx->m);
            // (the fills' slot, which the read has already, will be its first part's)
            const Slot* const own = pending.empty() ? nullptr : pending.back().slot;
            int idle = 0, all = 0;
            for(const auto &s : cx->slots) if(s->large && !s->lost && !s->dead){ all++; idle += !s->busy || s.get() == own; }
            if(cx->largeParts == Ctx::Large && all < 2){
                cx->largeParts = Ctx::Refused;
                cx->largeSince = 0;
                for(const auto &s : cx->slots) s->large = false;
            }
            large = cx->largeParts == Ctx::Large && idle >= 2 && (!own || own->large);
        }
        if(large) partBytes = largeBytes;
        std::vector<std::pair<size_t, size_t>> parts;
        {
            size_t c0 = 0;
            uint64_t acc = 0;
            for(size_t i = 0; i < P.chunks.size(); i++){
                acc += staged(P.chunks[i]);
                if(acc >= partBytes){
                    parts.push_back({c0, i+1});
                    c0 = i+1;
                    acc = 0;
                }
            }
            if(c0 < P.chunks.size()) parts.push_back({c0, P.chunks.size()});
        }
        // A part whose GPU buffers the GPU lacks the memory for (NoGpuMemory, thrown before any of the part's GPU work
        // is queued; the part's host work is then done again): the read goes on tight. One part in flight, not two:
        // the part before it ends first, and its slot, whose buffers fit a part of that size, takes this one.
        // The buffers of the context's idle slots freed first, when no other call is under
        // way (reservePart). If that is not enough the part is cut to what the free memory holds, going by what the
        // try needed, and at least halved each time, down to minPart of staged bytes (a quarter of CPPZARR_GPU_PART_MB:
        // 8 MB) or one chunk; the parts after
        // it are cut to the size that fit (partCap). A read whose smallest part still lacks the memory waits for
        // the other calls under way to end (RoomTurn: their buffers are then freed for it), and fails with what it
        // needs after that: once at a part, and again at a later one that falls short (RoomTurn's mayWait: the calls
        // that started once its turn's first part had its buffers can hold what a later, bigger one needs), all its
        // waits within one time limit. The outputs are the same whatever the parts: each chunk goes to its own place.
        // (toCpu: a read with no room for even its smallest part, after its wait, goes on without GPU buffers in place of the error)
        uint64_t partCap = 0;
        // (halves: the last part, of minPart at most and so not cut above, is cut in two for want of room, see halved: what is left of the read are
        // pieces of it, none of planned size, and count as those that partCap cuts do)
        bool halves = false;
        const uint64_t minPart = std::max<uint64_t>(1, envBytes(partMB, 1e6)/4);
        bool fillsWaited = false;
        // Cuts part pi so that it stages at most cap bytes (one chunk at least); what is left of it becomes the part
        // after it. False when it has one chunk.
        auto cutPart = [&](const size_t pi, const uint64_t cap){
            const size_t c0 = parts[pi].first, c1 = parts[pi].second;
            uint64_t acc = 0;
            size_t mid = c0;
            while(mid < c1 && (mid == c0 || acc+staged(P.chunks[mid]) <= cap)) acc += staged(P.chunks[mid++]);
            if(mid >= c1) return false;
            parts[pi].second = mid;
            parts.insert(parts.begin()+(std::ptrdiff_t)pi+1, {mid, c1});
            return true;
        };
        // The parts from pi on planned again at their planned size, as above (after a wait that got its turn: the parts
        // cut down before it would keep the read slow; see RoomTurn)
        auto replan = [&](const size_t from){
            const size_t c0 = parts[from].first;
            if(hostRoute || onHostNow){ large = false; partBytes = smallBytes; }
            halves = false;
            parts.resize(from);
            size_t s0 = c0;
            uint64_t acc = 0;
            for(size_t i = c0; i < P.chunks.size(); i++){
                acc += staged(P.chunks[i]);
                if(acc >= partBytes){
                    parts.push_back({s0, i+1});
                    s0 = i+1;
                    acc = 0;
                }
            }
            if(s0 < P.chunks.size()) parts.push_back({s0, P.chunks.size()});
        };
        // A first part with no room whole, in a read alone in its context, is done in rounds (gpurounds.h), and the parts after it too, one
        // part in flight: its files read once, its GPU work in buffers that stay for the next read. ladder: what the read would hold
        // at its end by the smaller parts below, which it never goes above; roundsSlot: the slot of its rounds; noRounds: smaller parts from here
        // on. They live as long as the read
        std::unique_ptr<gpurounds::Ladder> ladder;
        Slot* roundsSlot = nullptr;
        bool noRounds = onHostNow;
        // (past: served only by what smaller parts do before they fail, see again; lastSlot: the last part's)
        bool past = false;
        Slot* lastSlot = nullptr;
        // (hadRounds: some of its parts were done in rounds; ladderTo: the chunk that ladder was followed to)
        bool hadRounds = false;
        size_t ladderTo = 0;
        // (oneSlot: one of them, or buffers of rounds let go for it; askedOf: the most that the read's parts asked of each slot)
        bool oneSlot = false;
        std::vector<std::pair<Slot*, gpurounds::Four>> askedOf;
        // The read from part pi on without GPU buffers, one part at a time in one slot: decompressed on the CPU into the slot's pinned buffer and placed from there, which
        // the kernels read at its host address (on 64-bit Linux the driver maps all pinned memory for every GPU). heldTo: the chunks before it lie in
        // that buffer already (their stored bytes, heldBytes of it), read for a part that was to go to the GPU: they are not read again, and the parts
        // up to there take turns in the room behind them. A part takes at most CPPZARR_GPU_PART_MAX_MB, stored and decoded bytes together, or what
        // is pinned already; more only where the threads would not have a chunk each
        // (CPPZARR_GPU_ROOM, for tests and measurements: 0, no room behind the decoded blocks; else at most so many MiB of it, from the first frame on that it helps)
        const char* const roomText = std::getenv("CPPZARR_GPU_ROOM");
        const bool roomSet = roomText && *roomText;
        const uint64_t roomMost = roomSet ? (uint64_t)std::max(std::atoll(roomText), 0ll) << 20 : ~(uint64_t)0;
        // (CPPZARR_GPU_LIMIT, for the tests alone: 0, never on the CPU for want of memory; 2, every read short of it; 3, every read)
        const char* const limitSet = std::getenv("CPPZARR_GPU_LIMIT");
        const int limitTest = limitSet && *limitSet ? std::atoi(limitSet) : 1;
        size_t heldTo = 0;
        uint64_t heldBytes = 0;
        // (their places in their files, from chunk heldFrom on, for a read that starts again on the host: see more)
        size_t heldFrom = 0;
        std::vector<std::pair<uint64_t, uint64_t>> heldFile;
        // (not for a caller that can lend memory, which gets the error first, nor for one that is to run in lent memory and got none, nothing cached or
        // not: called again with no scratch it goes the way of any other; with CPPZARR_GPU_STRICT only where nothing is compressed)
        auto cpuWay = [&](){
            bool codecs = false;
            for(const Region &r : P.regions) codecs = codecs || r.compressor != "none";
            return !(strict && codecs) && limitTest;
        };
        auto mayCpu = [&](){ return !asked && !lending && cpuWay(); };
        // (the most decoded bytes behind bytes held, of chunks of at most largest: in what is pinned already, or as much as the first such read pins)
        auto roomBehind = [&](const uint64_t bytes, const uint64_t largest, const size_t pinned){
            const uint64_t most = std::max<uint64_t>(1, envBytes(partMaxMB, 1e6)), room = std::max<uint64_t>(most, pinned), other = bytes+(2 << 20);
            return std::max(room > other ? room-other : 0, std::min(most, (uint64_t)threads*largest));
        };
        auto decodedOf = [&](const size_t i){ const Region &r = P.regions[P.chunks[i].region]; return r.compressor != "none" ? al16(r.chunkBytes) : 0; };
        // How large part p is, of a read of several as it was planned (kinds: what tells the regions' chunks apart, made once)
        std::vector<uint64_t> kinds;
        auto sizeOf = [&](const std::pair<size_t, size_t> &p){
            if(kinds.empty()) for(const Region &r : P.regions){
                bool codec[NCodecs] = {};
                regionCodecs(r, codec);
                uint64_t v = r.compressor == "blosc";
                for(const bool c : codec) v = 2*v+c;
                kinds.push_back((r.chunkBytes << (NCodecs+1))+v);
            }
            PartSize z;
            for(size_t i = p.first; i < p.second; i++){
                const uint64_t kind = kinds[P.chunks[i].region];
                z.kind = i == p.first || z.kind == kind ? kind : 0;
                if(!z.kind) return PartSize();
                z.chunks++;
                z.stored += staged(P.chunks[i]);
            }
            return z;
        };
        // (where the part ends that begins at chunk i on the CPU, the chunks before to held: behind them, as many as fit)
        auto cpuTurn = [&](size_t i, const size_t to, const uint64_t behind){
            const bool held = i < to;
            const uint64_t most = held ? behind : std::max<uint64_t>(1, envBytes(partMaxMB, 1e6));
            uint64_t acc = 0;
            for(const size_t s0 = i; i < P.chunks.size(); i++){
                const uint64_t b = held ? decodedOf(i) : staged(P.chunks[i]);
                if(i > s0 && (i == to || acc+b > most)) break;
                acc += b;
            }
            return i;
        };
        auto toCpu = [&](const size_t pi, const size_t to, const uint64_t bytes, const size_t pinned, const std::vector<std::pair<uint64_t, uint64_t>>* const inFile = nullptr){
            if(inFile && heldFile.empty()){ heldFrom = parts[pi].first; heldFile = *inFile; }
            fromHost = hostRoute = tight = noRounds = true;
            for(int k = 0; k < NCodecs; k++) gpuCodec[k] = false;
            cf = nullptr;
            // (no part of it was read with cuFile, whatever was tried)
            if(!pi) stats.gds = 0;
            partCap = 0;
            heldTo = to;
            heldBytes = bytes;
            turn.done();
            size_t s0 = parts[pi].first;
            uint64_t largest = 0;
            for(size_t i = s0; i < heldTo; i++) largest = std::max(largest, decodedOf(i));
            const uint64_t behind = roomBehind(bytes, largest, pinned);
            parts.resize(pi);
            while(s0 < P.chunks.size()){
                const size_t e = cpuTurn(s0, heldTo, behind);
                parts.push_back({s0, e});
                s0 = e;
            }
        };
        // A read whose caller lends it memory (borrowFor, below) runs in that, one part after the other (inBlock), and then once more dry: every part's
        // buffers are made, refused, kept and let go as by a read that was lent nothing, with nothing read, copied or decoded, so that the
        // library holds the same GPU memory afterwards. (Not for one asked always, whose own buffers go at its end. Pinned memory is not made for it:
        // at most what such a read would have.) onceRead: what each chunk was found to hold; planned, inFile: the parts and the chunks' places as they were
        struct Once { std::vector<Block> blocks; std::vector<Stream> streams; cppzarr_zstdwork::Work work; uint8_t onHost; uint64_t at, bytes; };
        std::vector<Once> onceRead;
        std::vector<std::pair<size_t, size_t>> planned;
        std::vector<std::pair<uint64_t, uint64_t>> inFile;
        ReadStats statsLent;
        std::string lentSays;
        bool inBlock = false, dry = false;
        // (where the first part was refused whole before its caller was asked: that refusal, from which the dry pass goes on, as the read would have)
        struct Refused { NoGpuMemory e; int tried; gpurounds::Holds asked; };
        std::unique_ptr<Refused> refusal;
        const bool mayLend = lender && !borrow.over;
        const bool askAlways = mayLend && lender->when == GpuZarrScratch::AskAlways && !lent.room();
        auto secondPass = [&](size_t &pi){
            if(!inBlock) return false;
            while(!pending.empty()){ finishPart(pending.front()); pending.pop_front(); }
            const std::string two = !pair.slot[0] ? "" : " | two parts at once, "+std::to_string(pair.waits)+" waited, "+std::to_string(pair.larger)+" with larger tables than told";
            borrow.pair = pair.slot[0] != nullptr;
            endPair();
            inBlock = false;
            borrow.through = true;
            borrow.waited = gateWaited > 0 || turn.waits.turn > 0 || turn.waits.lock > 0;
            statsLent = stats;
            statsLent.parts = parts.size();
            lentSays = lentProfile(scratch, lent, ownMade)+two;
            lent.hi = lent.lo;
            if(askAlways) return false;
            dry = true;
            for(size_t i = 0; i < P.chunks.size(); i++){ P.chunks[i].at = inFile[i].first; P.chunks[i].bytes = inFile[i].second; }
            parts = planned;
            pi = 0;
            return true;
        };
        // The part in front ended before the next one is set up, where that has no room beside it (two parts at once: see Pair)
        auto endFront = [&](){
            pair.waits++;
            finishPart(pending.front());
            pending.pop_front();
            if(nvFailed) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP failed in a read in lent memory");
        };
        // The next of two parts at once: on the stream of the slot that no part in flight uses, its bytes in the first slot's pinned memory once those of
        // the part in front are on the GPU, and its results in the other half of that slot's page for them. A second stream that the driver
        // refuses: one part at a time from here on, in the first slot
        auto pairPart = [&](){
            if(pair.on && !pair.slot[1]){
                Slot* const sl = &takeSlot(*cx);
                bool made = true;
                try{ slotStream(a, *sl, after); }
                catch(const NoGpuMemory &e){ made = false; if(!e.setup){ std::lock_guard<std::mutex> g(cx->m); sl->busy = false; throw; } }
                catch(...){ std::lock_guard<std::mutex> g(cx->m); sl->busy = false; throw; }
                if(made) pair.slot[1] = sl;
                else{
                    std::lock_guard<std::mutex> g(cx->m);
                    sl->busy = false;
                    pair.on = false;
                }
            }
            if(!pair.on) while(!pending.empty()) endFront();
            Slot* const other = pending.empty() ? nullptr : pending.front().slot;
            Slot &h = *pair.slot[0];
            pending.emplace_back();
            Pending &q = pending.back();
            q.id = ++partIds;
            q.slot = pair.on && other == pair.slot[0] ? pair.slot[1] : pair.slot[0];
            queued = true;
            q.host = h.pinned;
            q.small = h.small;
            if(!other) return;
            // (the one guard of the pinned memory: nothing is written there before the part in front has sent all of its bytes)
            Pending &f = pending.front();
            try{ waitFor(a, f.up, timeout, "read", callerDone, true, &callerSeen, &spent); }
            catch(const std::exception &e){
                lostWhy = e.what();
                throw;
            }
            if(f.small == h.small) q.small = h.small+2048;
        };
        // Pinned memory for n bytes of part q, the first keep of them there already (in the first slot, of two parts at once)
        auto hostRoom = [&](Pending &q, Slot &slot, const uint64_t n, const uint64_t keep){
            Slot &h = pair.slot[0] ? *pair.slot[0] : slot;
            growPinnedLater(a, h.pinned, h.hostBytes, n, keep, laterHost, (size_t)((64 << 20)*std::min(1.0, partScale)));
            q.host = h.pinned;
        };
        // Whether there is a part pi. Where nvCOMP failed (nvFailed) the parts in flight end, and the read starts again, once, from its
        // fills and its first part, with every chunk decoded on the host
        auto more = [&](size_t &pi){
            if(pi < parts.size() && (!nvFailed || onHostNow)) return true;
            // (a part that is tried again has no event yet, and none of its work is queued: its slot is the first part's then)
            while(!parts.empty() && !pending.empty() && pending.front().done){
                finishPart(pending.front());
                pending.pop_front();
            }
            if(!nvFailed || onHostNow) return false;
            // (in memory lent for the read: that goes back first, and the read is made once more, with nothing decoded on the GPU: see gpuReadZarr)
            if(inBlock) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP failed in a read in lent memory");
            onHostNow = true;
            for(Chunk &c : P.chunks) c.host = P.regions[c.region].compressor != "none";
            if(fillsDone) a->cuEventDestroy(fillsDone);
            fillsDone = after = nullptr;
            fillsWaited = false;
            fillMissing();
            for(size_t i = 0; i < heldFile.size(); i++){
                P.chunks[heldFrom+i].at = heldFile[i].first;
                P.chunks[heldFrom+i].bytes = heldFile[i].second;
            }
            heldTo = 0;
            heldBytes = 0;
            pi = 0;
            replan(0);
            // (no rounds, and nothing to follow, with nothing decoded on the GPU)
            noRounds = true;
            ladder.reset();
            return true;
        };
        for(size_t pi = 0; more(pi) || secondPass(pi); ){
            // (from here on without GPU buffers: nothing more to make)
            if(dry && fromHost) break;
            if(tight && partCap) cutPart(pi, partCap);
            const std::pair<size_t, size_t> part = parts[pi];
            // (the first part takes the fills' slot, when they took one)
            const double h0 = now();
            // (its bytes are in the slot of the part before it: that slot is not let go in between)
            const bool here = part.first < heldTo;
            if(here && pending.back().done){
                Slot* const sl = pending.back().slot;
                finishPart(pending.back(), true);
                pending.back() = Pending();
                pending.back().id = ++partIds;
                pending.back().slot = sl;
            }
            if(pending.empty() || pending.back().done){
                // (tight: the slot the part before it used)
                // (in lent memory tight says nothing: two parts at once have room beside each other, tight or not. No test has a pair with
                // tight set: if it were looked at, that pair's parts would go one at a time, with the same values)
                Slot* last = nullptr;
                while(pending.size() >= ((inBlock ? !pair.on : tight) ? 1u : 2u)){
                    last = pending.front().slot;
                    finishPart(pending.front());
                    pending.pop_front();
                }
                if(pair.slot[0]) pairPart();
                else takePart(tight || inBlock ? last : nullptr);
                // (its slot waits for the caller's work before the lent memory was had, as the first part's: see borrowFor)
                if(inBlock && pending.back().slot->stream) ck(a, a->cuStreamWaitEvent(pending.back().slot->stream, callerDone, 0), "cuStreamWaitEvent");
                if(!pending.back().slot->stream){
                    // (its slot's stream could not be made for want of GPU memory, beside a part in flight: as after a
                    // part's first shortfall, the part before it ends and this one goes on in its slot, which has its
                    // stream, one part in flight from now on; if another call took that slot meanwhile, room is made
                    // for the stream as for a read's first, see takePart)
                    Slot* prev = nullptr;
                    while(pending.size() > 1){
                        prev = pending.front().slot;
                        finishPart(pending.front());
                        pending.pop_front();
                    }
                    tight = true;
                    bool swapped = false;
                    if(prev){
                        std::lock_guard<std::mutex> g(cx->m);
                        if(!prev->busy && !prev->lost && !prev->dead){
                            prev->busy = true;
                            pending.back().slot->busy = false;
                            pending.back().slot = prev;
                            swapped = true;
                        }
                    }
                    Slot* sl = pending.back().slot;
                    if(swapped) slotStream(a, *sl, after);
                    else setupWithRoom(a, *cx, [&](){ slotStream(a, *sl, after); }, [&](std::vector<uint64_t> &dev){ dropDevice(*sl, dev); }, turn,
                                       timeout, "read", nr > 1, laterDev, laterHost, freedIdle, noMemory, lending, lent.room(), asked);
                }
            }
            Pending &q = pending.back();
            Slot &slot = *q.slot;
            lastSlot = &slot;
            if(!pair.slot[0]) q.host = slot.pinned;
            q.early = 0;
            const CUstream s = slot.stream;
            const size_t c0 = part.first, nc = part.second-part.first;
            // (the part's chunks as they are before it is set up, and the profile's counts, for a part that is tried again)
            std::vector<std::pair<uint64_t, uint64_t>> asWas(nc);
            for(size_t i = 0; i < nc; i++) asWas[i] = {P.chunks[c0+i].at, P.chunks[c0+i].bytes};
            const ReadStats statsWas = stats;
            const PartSize partSize = parts.size() > 1 ? sizeOf(part) : PartSize();
            for(auto &v : q.streamChunk) v.clear();
            // Before a free of the read's that may follow growBegin's kernel, which does nothing, queued on the part's stream:
            // after its buffers were refused, and where it is planned again for the host with its buffers made. The stream's
            // end, with the read's time limit: a free would wait for it without one, holding the context's lock. (Asked first: the
            // wait makes an event, which a driver short of memory may refuse, and the kernel has mostly ended by now)
            auto kernelDone = [&](){
                const CUstream st = pending.back().slot->stream;
                if(!st || !a->cuStreamQuery(st)) return;
                if(cpuAtWait < 0) cpuAtWait = (int64_t)cpuDecoded;
                lostWhy = waitForStreams(a, &st, 1, timeout, "read", callerDone, ownWork, &callerSeen, &spent);
                if(!lostWhy.empty()) throw Fail(lostWhy);
            };
            const auto letGo = [&](){
                dropsAfter = -1;
                kernelDone();
                dropDevice(slot, laterDev);
                freedIdle = timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
            };
            if(dropsAfter >= 0 && (int64_t)pi > dropsAfter) letGo();
            // (which of the part's chunks nvCOMP decompresses: all, until their streams are known)
            std::vector<char> coded(nc, 1);
            // After NoGpuMemory: returns for the part to be tried again (see above), or throws the read's error. dec: the
            // part's decompressors (decNeed; null where it has none yet), for the give-back's question below
            auto again = [&](const NoGpuMemory &e, const bool* dec = nullptr){
                // (its count in lent memory given back: it counts again as it is tried again)
                lent.give(pending.back().id);
                for(size_t i = 0; i < nc; i++){
                    P.chunks[c0+i].at = asWas[i].first;
                    P.chunks[c0+i].bytes = asWas[i].second;
                }
                stats = statsWas;
                const bool first = !tight;
                tight = true;
                // (the read's GPU work so far ends first, each wait with the read's time limit: the parts in flight,
                // and the fills; nothing of the read's is queued after that, so that frees wait for none of it)
                Slot* last = nullptr;
                while(pending.size() > 1){
                    last = pending.front().slot;
                    finishPart(pending.front());
                    pending.pop_front();
                }
                if(fillsDone && !fillsWaited){
                    try{ waitFor(a, fillsDone, timeout, "read", callerDone, true, &callerSeen, &spent); }
                    catch(const std::exception &x){
                        lostWhy = x.what();
                        throw;
                    }
                    fillsWaited = true;
                }
                kernelDone();
                // (nvCOMP failed on a part that ended here: the read is made again on the host, whose parts need other buffers)
                if(nvFailed && !onHostNow) return;
                uint64_t need = e.need, freeB = e.freeB;
                // (declined: the part fitted after later frees, but was tried again so once already, see below)
                bool declined = false;
                // (only nvCOMP's start lacks room, the part's buffers being there: smaller parts and lent memory do not
                // help it, see Ctx's nvDec)
                const bool startOnly = e.extra && e.need <= e.extra;
                if(first){
                    // (the slot of the part before it, if no other call took it meanwhile: its buffers fit)
                    if(last){
                        bool swapped = false;
                        {
                            std::lock_guard<std::mutex> g(cx->m);
                            if(!last->busy && !last->lost && !last->dead){
                                last->busy = true;
                                pending.back().slot->busy = false;
                                pending.back().slot = last;
                                swapped = true;
                            }
                        }
                        if(swapped){
                            // (the read's own buffers of the other slots let go: their parts are done)
                            dropMine(last, true);
                            slotStream(a, *last, after);
                            return;
                        }
                    }
                    // (the read's own buffers of the other parts' slots let go: those parts are done)
                    dropMine(pending.back().slot, true);
                    // (room made now, when no other call is under way: this slot's buffers and the idle slots'. While
                    // others are, the slot keeps its buffers: they could only wait in the context's list, and the part
                    // tried again uses those that fit)
                    if(freesNow(a, *cx)){
                        dropDevice(*pending.back().slot, laterDev);
                        dropMine(pending.back().slot);
                        droppedOwn = true;
                    }
                    freedIdle = timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
                    freeB = deviceFree(a);
                    if(!freeB || need <= freeB) return;
                    // (lent memory, with the other part's work done: the part tried again may fit it now)
                    if(!startOnly && pending.back().lentNeed && pending.back().lentNeed <= lent.room()) return;
                }
                else{
                    // (a later shortfall. The slot's own buffers, kept at the first one beside another call, are let go
                    // once none is under way: the ones big enough for the part stay otherwise, however big, and the read
                    // would fail holding them. And the idle slots' buffers freed before the part is cut, when they were
                    // not yet: with GPUDirect Storage the stored bytes' buffer is made in readGds, which frees nothing,
                    // after the first try took the slot of the part before it)
                    bool room = false;
                    // (also the buffers of rounds, where this part cannot go on in them: the ones made after are those of smaller parts)
                    if((!droppedOwn || (noRounds && roundsSlot)) && freesNow(a, *cx)){
                        dropDevice(*pending.back().slot, laterDev);
                        dropMine(pending.back().slot);
                        droppedOwn = true;
                        roundsSlot = nullptr;
                        room = true;
                    }
                    if(room || !freedIdle){
                        freedIdle = timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
                        if(freedIdle){
                            freeB = deviceFree(a);
                            // (the frees are "made now" also with nothing to free, and other calls coming and going in
                            // the context make them so again at every try: the same part once more at most; a part that
                            // fits then, its once spent, is declined: cut, or given the part's one wait for its turn)
                            if(!freeB || need <= freeB){
                                if(room || freedAgainAt != c0){
                                    if(!room) freedAgainAt = c0;
                                    return;
                                }
                                declined = true;
                            }
                        }
                    }
                }
                // (a smaller part: what the free memory holds of it, at most half)
                const uint64_t all = [&](){ uint64_t n = 0; for(size_t i = c0; i < c0+nc; i++) n += staged(P.chunks[i]); return n; }();
                uint64_t cap = all/2;
                // (lent memory counts as room: the part goes in it whole when it fits, else in buffers of its own)
                uint64_t room = freeB, want = need;
                if(lent.room() > room && pending.back().lentNeed){ room = lent.room(); want = pending.back().lentNeed; }
                if(want > 0 && room > 0 && room < want) cap = std::min<uint64_t>(cap, (uint64_t)((double)all*(double)room/(double)want*0.9));
                cap = std::max<uint64_t>(cap, minPart);
                // (not for its setup, nor the kernels' own memory, nor nvCOMP's start alone: a smaller part does not help them)
                if(!e.setup && !e.area && !startOnly && nc > 1 && all > minPart && cutPart(pi, cap)){
                    partCap = cap;
                    return;
                }
                // (more: 0 does without, for the tests)
                const char* const roundsSet = std::getenv("CPPZARR_GPU_ROUNDS");
                const bool more = !roundsSet || std::atoi(roundsSet) != 0;
                // (its smallest part, beside the buffers that a refused try of it made: they go as well, and it is tried once more)
                Slot &own = *pending.back().slot;
                if(more && !e.setup && !e.area && !startOnly && leftAt != c0 && (own.compBytes || own.decBytes || own.workBytes || own.tempBytes) && freesNow(a, *cx)){
                    leftAt = c0;
                    past = true;
                    dropDevice(own, laterDev);
                    dropMine(&own);
                    droppedOwn = true;
                    freedIdle = timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
                    return;
                }
                // (whether it is nvCOMP's start that lacks room, the part's buffers alone fitting the free memory: then the
                // read does without it, below; a read whose buffers alone do not fit is short of memory as it was before)
                uint64_t nowFree = 0;
                bool startShortOnly = false;
                auto judge = [&](){
                    nowFree = e.extra ? deviceFree(a) : 0;
                    startShortOnly = e.extra && !startShort && nowFree && need-std::min(need, e.extra) <= nowFree;
                };
                judge();
                // (its smallest part: once a part, the other calls under way end first, and their buffers are freed for it; also when
                // its last try could not free them, as the calls then under way may have ended since: the wait then ends at once;
                // and when it was declined above, the others having come and gone: alone, its turn comes at once, and the part
                // is tried again in it). True: its turn had, and the read planned again from this part on
                auto waitTurn = [&](){
                    // (not while lent memory is out)
                    if(dry) return false;
                    if(!turn.mayWait(waited, (int64_t)c0) || (freedIdle && !declined && cx->inFlight.load()-cx->waiting.load() <= 1)) return false;
                    waited = true;
                    turn.waitedAt = (int64_t)c0;
                    // (with none of its GPU work queued, and its slot's GPU buffers let go: into the context's list
                    // while others are under way, for whichever call next frees alone; kept in a context marked "cannot
                    // tell", see keepsBuffers)
                    if(!keepsBuffers(*cx)){
                        dropDevice(*pending.back().slot, laterDev);
                        droppedOwn = true;
                    }
                    dropMine(pending.back().slot);
                    freedIdle = timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
                    if(!turn.wait(*cx, timeout)) return false;
                    // (its turn: the rest of the read in parts of their planned size again, one in flight)
                    replan(pi);
                    partCap = 0;
                    leftAt = ~size_t(0);
                    return true;
                };
                // (for nvCOMP's start alone a read that is not strict does not wait: it goes on without it, below, unless the
                // memory for its buffers has gone meanwhile)
                const bool skipped = startShortOnly && !strict;
                if(!skipped && waitTurn()) return;
                // Only nvCOMP's start in this context still has no room (see Ctx's nvDec): the read's chunks of the codecs
                // not started here are decoded on the host, as without nvCOMP (said once on stderr; with CPPZARR_GPU_STRICT
                // the read fails), and nvCOMP starts in a later call that finds the room (this ladder is run again 1 s later
                // at the soonest; until then a call asks the free memory only). But a caller that lends memory, with the
                // start's room on the device and not its buffers' beside it, gets the error below: it can run the call once
                // more with its buffers in lent memory (the Python wrapper does), and nvCOMP then starts on the GPU
                judge();
                // (the memory came back meanwhile: the part again, a few times at most)
                if(e.extra && nowFree >= need && startTries++ < 3) return;
                if(startShortOnly && !(lending && asked && nowFree >= e.extra)){
                    // (b) a caller that passed lent memory is first asked, once for each part of nvCOMP and context, to give
                    // its allocator's cache back (giveBackKinds): the sized error with the give-back words, the short second
                    // not started, so that the call made once more asks the driver again
                    const std::string kinds = giveBackKinds(a, *cx, asked, dec, -1);
                    if(!kinds.empty()){
                        noMemory = true;
                        throw Fail(noMemoryText(a, cx, "read", NoGpuMemory(need, e.setup ? freeGpuMemory(a) : freeB, e.setup, e.host, e.extra), freedIdle,
                                                !e.setup && !startOnly, nr > 1, lending, lent.room(), asked)+giveBackWords(kinds));
                    }
                    const std::string why = nvStartShortWhy(need, e.extra, nowFree);
                    // (the second without making room again only when the start alone has no room)
                    if(nowFree < e.extra) nvShortFor(*cx, 1.0);
                    if(strict){
                        noMemory = true;
                        throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and chunks of "+P.regions[P.chunks[c0].region].z->get_fileName()+
                                   " would be decompressed on the CPU: nvCOMP is not available ("+why+")");
                    }
                    a->noteNoNvcomp(why);
                    startShort = true;
                    bool changed = false;
                    for(int k = 0; k < NCodecs; k++) if(cx->nvDec[k].load() != NvStarted){ changed = changed || gpuCodec[k]; gpuCodec[k] = false; }
                    turn.onCpuNow(changed);
                    hostRoute = true;
                    startShortCpu = true;
                    replan(pi);
                    // (what the read reports as needed is this route's from here on, not the GPU route's plan nor what the
                    // part that found the start short wanted: no block gives nvCOMP's start its memory, and a caller told
                    // of the GPU route's need asked its allocator, about once a second while the start stayed short, for a
                    // block the device could not give (GpuZarrScratch's item 10; the sibling library cpp-tiff's toHostDecode))
                    needAnew();
                    partCap = 0;
                    return;
                }
                // (the start alone lacked room when first asked, and now its buffers do too, taken by another call between the
                // two questions: the wait passed over above, still once a part)
                if(skipped && !startShortOnly && waitTurn()) return;
                // (its smallest part has no room, and waiting does not help. Of several chunks: halved. Down to one, but down to two where the read may
                // go to the CPU: one chunk a decompression is slower there than the CPU. Not for a caller that can lend memory: the error asks it first; but
                // one that said that nothing is cached, in its slots' buffers, where the CPU wouldn't take the part anyway)
                const bool buffers = !e.setup && !e.area && !e.host, toHost = buffers && mayCpu();
                // (before that, the chunks with more room than they decode to: decoded on the host instead, and the part tried again)
                bool roomy = false;
                for(size_t i = c0; i < c0+nc && buffers && !startOnly; i++) if(P.chunks[i].roomy && !P.chunks[i].host) P.chunks[i].host = roomy = true;
                if(roomy) return;
                // (there by its chunks, not by their bytes: four are cut into two and two; three of them would go to the CPU where two have room.
                // Only those that nvCOMP decompresses count: a stored one beside them makes no decompression larger)
                const auto halved = [&](){
                    if(!toHost) return nc > 1 && cutPart(pi, all/2);
                    if(std::count(coded.begin(), coded.end(), 1) == 0) coded.assign(nc, 1);
                    const size_t several = (size_t)std::count(coded.begin(), coded.end(), 1);
                    if(several < 4) return false;
                    size_t mid = c0;
                    for(size_t n = 0; n < several/2; mid++) n += (size_t)coded[mid-c0];
                    parts[pi].second = mid;
                    parts.insert(parts.begin()+(std::ptrdiff_t)pi+1, {mid, c0+nc});
                    return true;
                };
                if(more && !e.setup && !e.area && !startOnly && (!lending || (inSlots && !cpuWay())) && halved()){
                    halves = true;
                    leftAt = ~size_t(0);
                    past = true;
                    return;
                }
                // (on the CPU, but for what that needs too)
                if(toHost){
                    if(!keepsBuffers(*cx)) dropDevice(*pending.back().slot, laterDev);
                    dropMine(pending.back().slot);
                    roundsSlot = nullptr;
                    // (nvCOMP's start had no room either: said, and only this way's need reported, as where the start alone has none)
                    if(e.extra){
                        a->noteNoNvcomp(nvStartShortWhy(need, e.extra, nowFree));
                        startShortCpu = true;
                        needAnew();
                    }
                    toCpu(pi, 0, 0, pending.back().slot->hostBytes);
                    return;
                }
                noMemory = true;
                throw Fail(noMemoryText(a, cx, "read", NoGpuMemory(need, e.setup ? freeGpuMemory(a) : freeB, e.setup, e.host, e.extra, e.area), freedIdle,
                                        !e.setup && !e.area && !startOnly, nr > 1, lending, lent.room(), asked)+
                           (buffers && strict && !asked ? " (CPPZARR_GPU_STRICT=1 keeps this read from going on, decompressed on the CPU)" : ""));
            };
            // Nothing of the read's is queued any more: its parts in flight and the fills have ended
            auto endOthers = [&](){
                while(pending.size() > 1){
                    finishPart(pending.front());
                    pending.pop_front();
                }
                if(fillsDone && !fillsWaited){
                    try{ waitFor(a, fillsDone, timeout, "read", callerDone, true, &callerSeen, &spent); }
                    catch(const std::exception &x){
                        lostWhy = x.what();
                        throw;
                    }
                    fillsWaited = true;
                }
                kernelDone();
            };
            // The rest of the read in parts as ever, before anything else that a read short of memory does: a large part has no room after all. The parts in flight
            // end first, what this one was given goes, and the idle slots' buffers with it, and its files are read again. Pinned memory stays, for the smaller parts.
            // Beside another call nothing can be freed: the slots stay marked, and their buffers go with the last of the calls (dropLarge)
            auto smaller = [&](){
                lent.give(pending.back().id);
                for(size_t i = 0; i < nc; i++){
                    P.chunks[c0+i].at = asWas[i].first;
                    P.chunks[c0+i].bytes = asWas[i].second;
                }
                stats = statsWas;
                endOthers();
                large = false;
                tooLarge = true;
                partBytes = smallBytes;
                {
                    std::lock_guard<std::mutex> g(cx->m);
                    cx->largeParts = Ctx::Refused;
                    cx->largeSince = 0;
                }
                if(nvFailed && !onHostNow) return;
                // (beside other calls nothing is freed: the slot's buffers serve the smaller parts)
                if(!keepsBuffers(*cx) && freesNow(a, *cx)) dropDevice(*pending.back().slot, laterDev);
                timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
                // (its first part: looked at anew, as a read's first)
                if(!pi){
                    noRounds = onHostNow;
                    ladder.reset();
                    freeThen = 0;
                }
                replan(pi);
            };
            // The part's pinned memory (hostRoom). false: refused to a large part, and the read goes on in smaller ones. Refused to another: once more without what the
            // idle slots have pinned, and the part's own unless its first keep bytes stay, where no other call is under way
            auto hostHas = [&](const uint64_t n, const uint64_t keep){
                try{
                    timed([&](){ hostRoom(q, slot, n, keep); return true; });
                    return true;
                }
                catch(const Fail&){ if(!large && (keepsBuffers(*cx) || !freesNow(a, *cx))) throw; }
                if(large){
                    smaller();
                    return false;
                }
                endOthers();
                {
                    std::lock_guard<std::mutex> g(cx->m);
                    for(auto &s : cx->slots){
                        if((s.get() == &slot ? keep > 0 || pair.slot[0] : s->busy) || s->lost || s->dead || !s->pinned) continue;
                        roomForOne(laterHost);
                        laterHost.push_back((uint64_t)(uintptr_t)s->pinned);
                        s->pinned = nullptr;
                        s->hostBytes = 0;
                    }
                }
                timed([&](){ freeOrKeep(a, *cx, laterDev, laterHost); hostRoom(q, slot, n, keep); return true; });
                return true;
            };
            if(large && pi >= largeFrom && beside()){
                smaller();
                continue;
            }
            // runs of the part's chunks in each file (gaps up to 64 KiB read too), laid out in the
            // staging buffer; a chunk's at becomes its place there
            std::vector<Run> runs;
            std::vector<size_t> runOf(nc);
            for(size_t i = 0; i < nc && !here; i++){
                const Chunk &c = P.chunks[c0+i];
                if(!runs.empty() && runs.back().path == c.path && c.at >= runs.back().off && c.at <= runs.back().off+runs.back().bytes+(64 << 10))
                    runs.back().bytes = std::max(runs.back().bytes, c.at+c.bytes-runs.back().off);
                else runs.push_back({c.path, c.at, c.bytes, 0});
                runOf[i] = runs.size()-1;
            }
            // (cuFile reads whole 4 KiB blocks into 4 KiB-aligned places: a run's bytes start as far
            // into their block as in the file)
            uint64_t stored = here ? heldBytes : 0;
            if(cf){
                for(auto &r : runs){ stored = (stored+4095) & ~uint64_t(4095); r.at = stored+(r.off & 4095); stored = r.at+r.bytes; }
                stored = al16(stored);
            }
            else for(auto &r : runs){ r.at = stored; stored += al16(r.bytes); }
            for(size_t i = 0; i < nc && !here; i++){
                Chunk &c = P.chunks[c0+i];
                const Run &r = runs[runOf[i]];
                c.at = r.at+(c.at-r.off);
            }
            // (where its chunks are decoded there too, with their room at once: made larger later, it would be pinned twice)
            uint64_t alsoDecoded = 0;
            for(size_t i = 0; i < nc && fromHost; i++) alsoDecoded += decodedOf(c0+i);
            if(!dry && !hostHas(stored+alsoDecoded+(1 << 20), here ? stored : 0)) continue;
            // the reads, in pieces of at most 4 MiB (so that every thread shares big runs), and of
            // 1 MiB (the NFS client's largest read) in runs under 8 MiB, so that small runs keep
            // more reads going: single time points of 128^3 x 2 hypercubes (5 MB runs) read cold
            // over NFS up to 1.14 times as fast in 1 MiB pieces, but 4 processes reading 42 MB
            // runs at once were 1.36 times as slow in them
            std::vector<Piece> pieces;
            for(size_t i = 0; i < runs.size() && !dry; i++){
                // (with cuFile: from the run's first whole block to past its end)
                const uint64_t from = cf ? runs[i].off & ~uint64_t(4095) : runs[i].off;
                const uint64_t span = cf ? ((runs[i].off+runs[i].bytes+4095) & ~uint64_t(4095))-from : runs[i].bytes;
                const uint64_t pieceBytes = span < (8 << 20) ? (1 << 20) : (4 << 20);
                for(uint64_t o = 0; o < span; o += pieceBytes) pieces.push_back({i, o, std::min(pieceBytes, span-o)});
            }
            const double r0 = now();
            clock.stop(gpuaskwhen::Clock::Reading, std::chrono::steady_clock::now());
            if(cf){
                // (its GPU buffer for the stored bytes is made first: when the GPU lacks the memory, the part again)
                try{ readGds(a, cf, ctx, cx->copyStream, slot, runs, pieces, stored, readers, laterDev, tight, cx); }
                catch(const NoGpuMemory &e){
                    clock.go(std::chrono::steady_clock::now());
                    again(e);
                    continue;
                }
            }
            else{
                // (a run of several pieces is opened once, by whichever of its pieces comes first, and
                // closed after its last: on network storage an open waits on the server, and a single
                // time point's 5 MB run read in 1 MiB pieces opened its shard five times. On Windows
                // each piece opens its own, as reads at once through one handle may take turns)
                if(dry) runs.clear();
                std::vector<int64_t> piecesOf(runs.size(), 0);
                for(const auto &p : pieces) piecesOf[p.run]++;
            #ifndef _WIN32
                std::vector<File> runFile(runs.size());
                std::vector<std::once_flag> opening(runs.size());
                std::vector<uint8_t> isOpen(runs.size(), 0);
                std::vector<std::atomic<int64_t>> left(runs.size());
                for(size_t k = 0; k < runs.size(); k++) left[k].store(piecesOf[k], std::memory_order_relaxed);
            #endif
                err = pool().run((int64_t)pieces.size(), readers, [&](int64_t i){
                    const Piece &p = pieces[i];
                    const Run &r = runs[p.run];
                #ifndef _WIN32
                    if(piecesOf[p.run] > 1){
                        std::call_once(opening[p.run], [&](){ isOpen[p.run] = runFile[p.run].open(*r.path); });
                        const bool ok = isOpen[p.run] && runFile[p.run].readAt(r.off+p.off, q.host+r.at+p.off, p.bytes);
                        if(left[p.run].fetch_sub(1, std::memory_order_acq_rel) == 1) runFile[p.run].close();
                        if(!ok) throw Fail("The file "+*r.path+" could not be read");
                        return;
                    }
                #endif
                    File f;
                    if(!f.open(*r.path) || !f.readAt(r.off+p.off, q.host+r.at+p.off, p.bytes))
                        throw Fail("The file "+*r.path+" could not be read");
                }, chunksData);
            }
            stats.read += now()-r0;
            clock.go(std::chrono::steady_clock::now());
            if(!err.empty()) throw Fail(err);
            // (of two parts at once, a later one, or the first one tried again: its stored bytes on their way while the host makes the rest.
            // From the block's start they come first whatever the part needs; at its end last, with room for the tables as it was told. They
            // are sent again where the part goes elsewhere after all)
            if(inBlock && pair.on && !here && stored){
                q.earlyTop = lent.ownerLo != 0;
                q.earlyRoom = al4k(stored+gpuask::laterTables(pair.tables, pair.chunks, nc));
                const uint64_t n = q.earlyTop ? q.earlyRoom : stored;
                const CUdeviceptr from = q.earlyTop ? lent.endLo : lent.lo, to = lent.ownerHi ? lent.startHi : lent.hi;
                if(to >= from+n && !(q.earlyTop && lent.ownerHi)){
                    q.early = q.earlyTop ? to-n : from;
                    if(prof) for(CUevent &e : q.ev) if(!e) ck(a, a->cuEventCreate(&e, 0), "cuEventCreate");
                    if(prof) a->cuEventRecord(q.ev[0], s);
                    // (the read's first use of what it was lent, where this is its first part)
                    borrow.touched = true;
                    ck(a, a->cuMemcpyHtoDAsync(q.early, q.host, stored, s), "cuMemcpyHtoDAsync");
                }
            }
            const ReadStats statsRead = stats;

            // the chunks' blocks and streams (their chunk: the chunk's index in the part); chunks
            // the GPU cannot decode are decoded here
            std::vector<std::vector<Block>> cb(nc);
            std::vector<std::vector<Stream>> cs(nc);
            std::vector<cppzarr_zstdwork::Work> cw(nc);   // (what each chunk's zstd streams hold; for one decoded on the host it means nothing)
            std::vector<uint8_t> onHost(nc, 0);
            for(size_t i = 0; i < nc && dry; i++){
                // (as they were found, from where the chunk lies in this part; one that this pass has sent to the host since has no streams)
                const Once &o = onceRead[c0+i];
                Chunk &c = P.chunks[c0+i];
                onHost[i] = o.onHost || c.host;
                c.bytes = o.bytes;
                if(!onHost[i]){
                    cs[i] = o.streams;
                    cw[i] = o.work;
                    cb[i] = o.blocks;
                }
                for(Block &b : cb[i]){
                    b.chunk = (uint32_t)i;
                    if(b.storedAt >= 0) b.storedAt += (int64_t)c.at-(int64_t)o.at;
                }
                for(Stream &t : cs[i]) t.at += c.at-o.at;
            }
            if(!dry) err = pool().run((int64_t)nc, threads, [&](int64_t i){
                Chunk &c = P.chunks[c0+i];
                const Region &r = P.regions[c.region];
                const uint8_t* p = q.host+c.at;
                uint64_t n = c.bytes, room = 0;
                cppzarr_zstdcheck::Reach allows;
                bool unread = false;
                if(r.checksum && !here){
                    uint32_t want = 0;
                    if(n >= 4) memcpy(&want, p+n-4, 4);
                    if(n < 4 || want != crc32c(p, (size_t)n-4)) throw Fail("The chunk "+*c.path+" does not match its checksum (it may be damaged)");
                    n -= 4;
                    c.bytes = n;
                }
                if(c.host) onHost[i] = 1;
                else if(r.compressor == "none"){
                    if(n != r.chunkBytes) throw Fail("Uncompressed chunk is "+std::to_string(n)+" bytes instead of "+std::to_string(r.chunkBytes)+": "+*c.path);
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, (int64_t)c.at});
                }
                else if(r.compressor == "zstd" && gpuCodec[Zstd] && zstdFrameOk(p, n, r.chunkBytes, cw[i], false, &room, &allows, &unread)){
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, -1, room});
                    cs[i].push_back({0, Zstd, c.at, n, r.chunkBytes, 0, room, allows, unread});
                    c.roomy = room > 0;
                }
                else if(r.compressor == "gzip" && n > 18 && p[0] == 0x1f && p[1] == 0x8b && gpuCodec[Gzip] && rd32(p+n-4) == (uint32_t)r.chunkBytes){
                    // (its last 4 bytes: the size it decodes to)
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, -1});
                    cs[i].push_back({0, Gzip, c.at, n, r.chunkBytes, 0, 0, {}, false});
                }
                else if(r.compressor == "gzip" && n > 6 && (p[0] & 0x0f) == 8 && ((p[0] << 8) | p[1]) % 31 == 0 && !(p[1] & 0x20) && gpuCodec[Deflate]){
                    // (a zlib stream: its deflate data, between a 2-byte header and an Adler-32)
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, -1});
                    cs[i].push_back({0, Deflate, c.at+2, n-6, r.chunkBytes, 0, 0, {}, false});
                }
                else if(r.compressor == "blosc" && bloscPlan(p, c.at, n, (uint32_t)i, r.chunkBytes, r.ts, cb[i], cs[i], gpuCodec, cw[i]) && (!fromHost || cs[i].empty())){
                }
                else{
                    cb[i].clear();
                    cs[i].clear();
                    onHost[i] = 1;
                }
            });
            if(!err.empty()) throw Fail(err);
            // nvCOMP, loaded the first time a part has streams for it (a read of uncompressed chunks,
            // or of chunks the host decodes anyway, never loads it). Without it (not found, or a
            // version other than 5 or 6) the chunks with such streams are decoded on the host too,
            // which the first read or write of the process to do so says once on stderr; with
            // CPPZARR_GPU_STRICT the read fails instead. (Only for want of nvCOMP: chunks that go to
            // the host for another reason, damaged ones among them, had no streams planned.)
            if(!nvAsked){
                const Chunk* first = nullptr;
                for(size_t i = 0; i < nc && !first; i++)
                    for(const Stream &st : cs[i]) if(st.codec >= 0){ first = &P.chunks[c0+i]; break; }
                if(first){
                    nvAsked = true;
                    // (and that it runs on this GPU: a CUDA 13 build does not on a Volta one)
                    nvHave = a->nvcomp(&nvWhy) && nvcompRunsOn(a, cx->cc, nvWhy);
                    bool every = true;
                    for(int k = 0; k < NCodecs; k++){
                        // (and that it can start in this context: see Ctx's nvDec)
                        const int st = cx->nvDec[k].load();
                        gpuCodec[k] = nvHave && a->nv.decompressAsync[k] != nullptr && st != NvCannotStart && !(startShort && st == NvNotUsed);
                        every = every && gpuCodec[k];
                    }
                    if(!nvHave){
                        if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and chunks of "+P.regions[first->region].z->get_fileName()+
                                              " would be decompressed on the CPU: nvCOMP is not available ("+nvWhy+")");
                        a->noteNoNvcomp(nvWhy);
                    }
                    // (this part was planned before nvCOMP was asked for: its chunks with streams of a
                    // codec that is not there after all are decoded on the host; later parts are
                    // planned with the codecs there are. Nothing to do with every codec there, as with
                    // nvCOMP 5 and 6)
                    for(size_t i = 0; i < nc && !every; i++){
                        bool there = true;
                        for(const Stream &st : cs[i]) if(st.codec >= 0 && !gpuCodec[st.codec]){ there = false; break; }
                        if(there) continue;
                        cb[i].clear();
                        cs[i].clear();
                        onHost[i] = 1;
                    }
                }
            }
            // What nvCOMP's work memory must hold: all the part's zstd streams, which go to it in one call. (0: a frame is among them
            // that could not be counted. zstdFrameOk lets none through; if one is there all the same, the size of the memory is
            // not known, and the part's zstd streams never go to nvCOMP: their chunks are decoded on the host)
            cppzarr_zstdwork::Work zstdWork;
            for(size_t i = 0; i < nc; i++) if(!cs[i].empty()) addWork(zstdWork, cw[i]);   // (empty: decoded on the host, or stored as it is)
            if(!zstdWork.known || (zstdWork.frames && !cppzarr_zstdwork::workBytes(zstdWork, workVersion(a), 1))){
                zstdWork = {};
                for(size_t i = 0; i < nc; i++){
                    bool zstd = false;
                    for(const Stream &st : cs[i]) zstd = zstd || st.codec == Zstd;
                    if(!zstd) continue;
                    cb[i].clear();
                    cs[i].clear();
                    onHost[i] = 1;
                }
            }
            // chunks decoded on the host go after the stored bytes
            uint64_t hostAt = stored;
            std::vector<uint64_t> hostPlace(nc, 0);
            for(size_t i = 0; i < nc; i++){
                if(!onHost[i]) continue;
                hostPlace[i] = hostAt;
                hostAt += al16(P.regions[P.chunks[c0+i].region].chunkBytes);
                stats.onHost++;
            }
            if(hostAt > stored){
                if(!dry && !hostHas(hostAt+(1 << 20), stored)) continue;
                std::vector<HostChunk> todo;
                for(size_t i = 0; i < nc && !dry; i++){
                    if(!onHost[i]) continue;
                    const Chunk &c = P.chunks[c0+i];
                    const Region &r = P.regions[c.region];
                    todo.push_back({&r.compressor, c.path, q.host+c.at, c.bytes, q.host+hostPlace[i], r.chunkBytes, nvFailed ? AfterDamage : nullptr});
                }
                if(!todo.empty()) err = decodeOnHost(todo, threads);
                if(!err.empty()){
                    // (as refused says it: only a chunk that cannot be decoded has that end, not host memory that ran out)
                    const size_t end = std::strlen(AfterDamage);
                    if(err.size() > end && !err.compare(err.size()-end, end, AfterDamage)) borrow.ended = true;
                    throw Fail(err);
                }
                for(size_t i = 0; i < nc && fromHost && !dry; i++) if(onHost[i]) cpuDecoded += P.regions[P.chunks[c0+i].region].chunkBytes;
                // (up to here the way on the CPU needed nothing of the GPU: work of the program's that ended meanwhile held nothing up)
                if(!pi && !dry && fromHost && ask.isShort){ callerSeen.look(!a->cuEventQuery(callerDone)); ask.at = std::chrono::steady_clock::now(); }
                for(size_t i = 0; i < nc; i++){
                    if(!onHost[i]) continue;
                    const Region &r = P.regions[P.chunks[c0+i].region];
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, (int64_t)hostPlace[i]});
                }
            }
            for(size_t i = 0; i < nc; i++) coded[i] = std::any_of(cs[i].begin(), cs[i].end(), [](const Stream &t){ return t.codec >= 0; });
            // (the part's rounds, new for each part and each try of it: the chunk each ends before, one round without; roundNeed: the buffers, where they are not just the part's; shift: from
            // a round's stored bytes' places in the staging buffer to theirs on the GPU, where they follow the part's tables)
            std::vector<size_t> ends{nc};
            gpurounds::Four roundNeed{};
            std::vector<uint64_t> shift{0};
            bool chosen = false;
            // (refused whole though it seemed to fit: see planPart; asked: the room there is then, everything let go)
            int tried = 0;
            gpurounds::Holds asked;
            // (partNeed: what the part needs whole; asCut: smaller parts from this later part on, at most this large, as they would be by now)
            gpurounds::Four partNeed{};
            uint64_t asCut = 0;
            // (what chunk i of the part decodes to on the GPU, with room for a guard behind it)
            auto decodedIn = [&](const size_t i){
                uint64_t n = 0;
                for(const Block &b : cb[i]) if(b.storedAt < 0) n += al16(roomOf(b));
                return n ? n+GuardBytes : 0;
            };
            bool askedAgain = false;
        layOutPart:
            const size_t nRounds = ends.size();
            // one list of the part's blocks, round by round and group by group, and of its streams
            std::vector<Block> blocks;
            std::vector<Stream> streams;
            std::vector<uint64_t> groupStart(nRounds*groups.size()+1, 0);
            for(uint64_t rg = 0; rg < nRounds*groups.size(); rg++){
                const uint64_t gi = rg%groups.size(), rd = rg/groups.size();
                groupStart[rg] = blocks.size();
                for(size_t i = rd ? ends[rd-1] : 0; i < ends[rd]; i++){
                    if(P.regions[P.chunks[c0+i].region].group != gi) continue;
                    for(auto &st : cs[i]){
                        Stream t = st;
                        t.block = (uint32_t)(blocks.size()+st.block);
                        streams.push_back(t);
                    }
                    for(auto &b : cb[i]) blocks.push_back(b);
                }
            }
            groupStart[nRounds*groups.size()] = blocks.size();
            stats.streams += streams.size();
            // decoded blocks' places in the decode buffer, from the room in front of them on in every round
            std::vector<uint64_t> decAt(blocks.size(), 0);
            const bool zstdHere = std::any_of(streams.begin(), streams.end(), [](const Stream &t){ return t.codec == Zstd; });
            const uint64_t front = gpurounds::frontOf(zstdHere);
            uint64_t decTotal = front, decEnd = front;
            // (and the guards' offsets there: of every round, from guardFrom on, behind the last chunk of each array, and at the end of
            // DecodedSpare. decB: the part as one, with the room in front of it and behind it. It has room for a guard behind every chunk, and so has the table, so that neither goes by
            // how the part is cut into rounds)
            std::vector<uint64_t> guard, guardFrom(nRounds+1, 0);
            size_t decB = 0;
            for(size_t i = 0; i < nc; i++) decB += decodedIn(i);
            decB = gpurounds::withRoom(decB, zstdHere, DecodedSpare, front);
            size_t rdAt = 0;
            auto roundEnds = [&](){
                if(decTotal > front){
                    guard.push_back(decEnd);
                    guard.push_back(decTotal+DecodedSpare-GuardBytes);
                }
                decTotal = front;
                guardFrom[++rdAt] = guard.size();
            };
            uint32_t regionWas = 0;
            for(size_t i = 0; i < blocks.size(); i++){
                while(i >= groupStart[(rdAt+1)*groups.size()]) roundEnds();
                if(blocks[i].storedAt >= 0) continue;
                const uint32_t region = P.chunks[c0+blocks[i].chunk].region;
                if(decTotal > front && region != regionWas){
                    guard.push_back(decEnd);
                    decTotal = al16(decEnd+GuardBytes);
                }
                regionWas = region;
                decAt[i] = decTotal;
                decEnd = decTotal+roomOf(blocks[i]);
                decTotal = al16(decEnd);
            }
            while(rdAt < nRounds) roundEnds();
            guard.resize(2*nc, 0);

            // ---- the tables the GPU reads, after the data in the staging buffer
            // (a row a thread group's work: a block, or a piece of an unshuffled one, see placePieces; rowStart: each group's first)
            std::vector<uint64_t> rowStart(groupStart.size(), 0);
            uint64_t nb = 0;
            for(size_t rg = 0, i = 0; rg+1 < rowStart.size(); rg++){
                for(; i < groupStart[rg+1]; i++) nb += placePieces(blocks[i].nelem, blocks[i].shuffled);
                rowStart[rg+1] = nb;
            }
            std::vector<std::pair<const void*, uint64_t>> tables;
            std::vector<uint64_t> bsrc(nb), bfirst(nb);
            std::vector<uint32_t> bnel(nb), bchunk(nb);
            std::vector<uint8_t> bflags(nb);
            for(size_t i = 0, row = 0, rd = 0; i < blocks.size(); i++){
                const Block &b = blocks[i];
                while(b.chunk >= ends[rd]) rd++;
                const uint64_t src = b.storedAt >= 0 ? (((uint64_t)b.storedAt+shift[rd]) | (uint64_t(1) << 63)) : decAt[i];
                const uint64_t pieces = placePieces(b.nelem, b.shuffled), ts = b.nelem ? b.bytes/b.nelem : 0;
                for(uint64_t k = 0; k < pieces; k++, row++){
                    const uint64_t e = k*PlacePiece;
                    bsrc[row] = src+e*ts;
                    bfirst[row] = b.first+e;
                    bnel[row] = (uint32_t)(pieces == 1 ? b.nelem : std::min(PlacePiece, b.nelem-e));
                    bchunk[row] = b.chunk;
                    bflags[row] = b.shuffled ? 1 : 0;
                }
            }
            std::vector<uint32_t> creg(nc);
            std::vector<int64_t> corg(nc*ndim);
            for(size_t i = 0; i < nc; i++){
                const Chunk &c = P.chunks[c0+i];
                const Region &r = P.regions[c.region];
                creg[i] = c.region;
                for(uint64_t d = 0; d < ndim; d++) corg[i*ndim+d] = (int64_t)(c.grid[d]*r.inner[d])-(int64_t)r.start[d];
            }
            // per codec: the streams' input offsets (in the copy of the staging buffer), sizes,
            // room and output offsets (in the decode buffer), and decoded sizes, for where a stream's room is more (roomy)
            std::vector<std::vector<uint64_t>> sin(NCodecs), sbytes(NCodecs), sout(NCodecs), scap(NCodecs), swant(NCodecs);
            bool roomy[NCodecs] = {};
            // (a stream that does not start where nvCOMP needs it to, deflate's at a multiple of 4
            // bytes, is copied to a place that does, after the chunks decoded on the host)
            struct Copy { uint64_t from, to, bytes; size_t round; };
            std::vector<Copy> copies, moves;
            uint64_t dataEnd = hostAt;
            // (each round's first stream of a codec, and past the last round's)
            std::vector<std::array<uint64_t, NCodecs>> firstOf(nRounds+1);
            size_t inRound = 0;
            firstOf[0].fill(0);
            auto roundsTo = [&](const size_t rd){
                while(inRound < rd){
                    inRound++;
                    for(int k = 0; k < NCodecs; k++) firstOf[inRound][k] = sin[k].size();
                }
            };
            for(size_t i = 0; i < streams.size(); i++){
                const Stream &st = streams[i];
                size_t rd = inRound;
                while(blocks[st.block].chunk >= ends[rd]) rd++;
                roundsTo(rd);
                const uint64_t to = decAt[st.block]+st.outOffset;
                if(st.codec < 0){ copies.push_back({st.at+shift[rd], to, st.bytes, rd}); continue; }
                uint64_t at = st.at;
                const uint64_t need = std::max<uint64_t>(a->nv.decAlign[st.codec].input, 1);
                if(at % need){
                    const uint64_t al = std::max<uint64_t>(need, 16);
                    at = (dataEnd+al-1)/al*al;
                    moves.push_back({st.at, at, st.bytes, rd});
                    dataEnd = at+st.bytes;
                }
                sin[st.codec].push_back(at+shift[rd]);
                sbytes[st.codec].push_back(st.bytes);
                scap[st.codec].push_back(std::max(st.outBytes, st.room));
                swant[st.codec].push_back(st.outBytes);
                roomy[st.codec] = roomy[st.codec] || st.room > st.outBytes;
                sout[st.codec].push_back(to);
                q.streamChunk[st.codec].push_back((uint32_t)(c0+blocks[st.block].chunk));
            }
            roundsTo(nRounds);
            if(!moves.empty() && !dry){
                if(!hostHas(dataEnd, hostAt)) continue;
                for(const auto &m : moves) memcpy(q.host+m.to, q.host+m.from, m.bytes);
            }
            uint64_t tab = al16(dataEnd);
            std::map<std::string, uint64_t> where;
            auto put = [&](const std::string &k, const void* p, uint64_t n){ tables.push_back({p, n}); where[k] = tab; tab = al16(tab+n); };
            put("bsrc", bsrc.data(), 8*nb); put("bfirst", bfirst.data(), 8*nb); put("bnel", bnel.data(), 4*nb);
            put("bchunk", bchunk.data(), 4*nb); put("bflags", bflags.data(), nb); put("creg", creg.data(), 4*nc);
            put("corg", corg.data(), 8*nc*ndim); put("rout", rout.data(), 8*nr); put("rshape", rshape.data(), 8*nr*ndim);
            put("rstride", rstride.data(), 8*nr*ndim); put("gdims", gdims.data(), 8*gdims.size()); put("gaxes", gaxes.data(), 4*gaxes.size());
            for(int k = 0; k < NCodecs; k++){
                if(sin[k].empty()) continue;
                const std::string n = std::to_string(k);
                put("in"+n, sin[k].data(), 8*sin[k].size()); put("bytes"+n, sbytes[k].data(), 8*sbytes[k].size());
                put("cap"+n, scap[k].data(), 8*scap[k].size()); put("out"+n, sout[k].data(), 8*sout[k].size());
                if(roomy[k]) put("want"+n, swant[k].data(), 8*swant[k].size());
            }
            q.guarded = false;
            for(int k = 0; k < NCodecs; k++) q.guarded = q.guarded || !sin[k].empty();
            put("guard", guard.data(), 8*guard.size());
            const uint64_t total = tab;
            if(!dry){
                if(!hostHas(total, dataEnd)) continue;
                uint64_t t = al16(dataEnd);
                for(const auto &p : tables){ if(p.second) memcpy(q.host+t, p.first, p.second); t = al16(t+p.second); }
            }

            // ---- the part's GPU work: first its buffers, all of them before any of it is queued (a part that cannot
            // have them queues nothing, and is tried again: see again)
            uint64_t nmax = 1;
            for(int k = 0; k < NCodecs; k++) nmax = std::max<uint64_t>(nmax, sin[k].size());
            // per codec: input and output pointer arrays, decoded sizes, statuses; then the checks
            const uint64_t perCodec = al16(8*nmax)*3+al16(4*nmax);
            // (nvCOMP's own memory: the most any of the part's codecs asks for, one after the other on the stream. For zstd what
            // nvCOMP asks for is a guess from the decoded sizes (3.2 times them for most), and data of high levels can need more,
            // up to 6.4 times in a writer's ordinary output: its kernel then stops with an error that ends the process's CUDA context. So never
            // less than the frames' headers say)
            // workMemory: for any run of its streams, the whole part's or a round's
            // (nvCOMP says the same for the same streams: asked once for each)
            gpuask::SizeCalls sizesSaid;
            auto workMemory = [&](const int k, const gpurounds::Run &r, const bool exact, uint64_t &bytes){
                NvcompOpts o{};
                size_t tb = 0;
                auto size = [&](){ return a->nv.tempSize6[k] ? a->nv.tempSize6[k](r.n, r.most, o, &tb, r.sum, s) : a->nv.tempSize5[k](r.n, r.most, o, &tb, r.sum); };
                const int tr = sizesSaid.ask(k, r, bytes, [&](uint64_t &b){
                    int t = size();
                    // (a 1000 right after a start failed in the process may be that start's error, handed on: once more)
                    if(nvStaleRetry(a, t)) t = size();
                    b = tb;
                    return t;
                });
                if(k == Zstd){
                    cppzarr_zstdwork::Work w;
                    w.frames = r.n; w.decoded = r.sum;
                    w.blocks = r.blocks; w.sequenceBlocks = r.sequenceBlocks; w.literalBlocks = r.literalBlocks; w.literals = r.literals; w.sequences = r.sequences;
                    const uint64_t count = cppzarr_zstdwork::workBytes(w, workVersion(a), bytes);
                    // (64 bytes more, then rounded up to whole pages)
                    bytes = std::max(bytes, (count+64+4095)/4096*4096);
                    if(exact && workVersion(a)) bytes = gpurounds::byCount(count, bytes);
                }
                return tr;
            };
            size_t tempBytes = 0;
            for(int k = 0; k < NCodecs; k++){
                if(sin[k].empty()) continue;
                gpurounds::Run run;
                for(const uint64_t v : swant[k]) run.add(v);           // (what the streams decode to, not their room)
                if(k == Zstd) holds(run, zstdWork);
                uint64_t tb = 0;
                const int tr = workMemory(k, run, false, tb);
                if(tr) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP could not size its work memory (status "+std::to_string(tr)+")");
                tempBytes = std::max<size_t>({tempBytes, (size_t)tb, 16});
            }
            // (where the part's buffers are: lent memory when they fit it, else the slot's own (kept), or the read's own;
            // see GpuZarrScratch. A part whose decompression is a context's first use of a decompressor needs nvStartNeed
            // free beyond its buffers, else it is short of GPU memory, and nvCOMP's start is not tried: see Ctx's nvDec)
            bool decNeed[NCodecs];
            for(int k = 0; k < NCodecs; k++) decNeed[k] = !sin[k].empty();
            // (one call at a time grows GPU memory or starts nvCOMP in the context: the guard, taken where a buffer must grow or
            // a decompressor has not started, and held through the decompression that starts the last of them; see growBegin)
            NvStartGuard startGuard;
            const GrowPlan grow{decNeed, -1, s, timeout, timeoutDflt, turn.waits, startGuard, callerDone, &spent};
            const size_t workB = perCodec*NCodecs+16*NCodecs+64;
            // The part's needs, whole and for any run of its chunks (null: they do not add up as counted there). Changes nothing
            // (partFacts, fixed: what they were made from)
            std::vector<gpurounds::Fact> partFacts;
            gpurounds::Tables fixed;
            auto needsOf = [&](const gpurounds::Four &whole){
                partFacts.assign(nc, gpurounds::Fact());
                for(size_t i = 0; i < nc; i++){
                    const Chunk &c = P.chunks[c0+i];
                    gpurounds::Fact &f = partFacts[i];
                    f.path = c.path;
                    f.at = asWas[i].first;
                    f.bytes = asWas[i].second;
                    f.placed = c.at;
                    f.stored = c.bytes;
                    for(const Block &b : cb[i]) f.rows += placePieces(b.nelem, b.shuffled);
                    f.dec = decodedIn(i);
                    for(const Stream &t : cs[i]) if(t.codec >= 0) f.runs[t.codec].add(t.outBytes);
                    if(f.runs[Zstd].n) holds(f.runs[Zstd], cw[i]);
                    for(const Stream &t : cs[i]) f.dear = f.dear || ((t.codec == Zstd || t.codec == Deflate || t.codec == Gzip) && t.outBytes > gpurounds::DearStream);
                }
                fixed.chunk = 8*ndim+16;     // (the guards' table: two a chunk)
                fixed.spare = DecodedSpare;
                for(int k = 0; k < NCodecs; k++) fixed.streams[k] = roomy[k] ? 5 : 4;
                fixed.fixed = al16(8*nr)+2*al16(8*nr*ndim)+al16(8*gdims.size())+al16(4*gaxes.size());
                std::unique_ptr<gpurounds::Needs> needs(new gpurounds::Needs(partFacts, fixed, workMemory, whole, workVersion(a) != 0));
                gpurounds::Four same{};
                if(!needs->ascending() || !needs->part(0, nc, same) || same != whole) needs.reset();
                return needs;
            };
            // Whether a read short of memory has nothing to let go: no GPU buffer of its slot's or of an idle one's, and none waits to be freed
            auto nothingHeld = [&](){
                if(slot.comp || slot.dec || slot.work || slot.temp || !laterDev.empty() || !laterHost.empty()) return false;
                std::lock_guard<std::mutex> g(cx->m);
                gpurounds::Holds h;
                idleBuffers(*cx, h);
                return cx->laterDev.empty() && cx->laterHost.empty() && !h.others && !h.smalls;
            };
            // How the part is done (gpurounds::planPart), once its needs are known: whole, or in rounds where it has no room whole. Not asked where
            // its slot's buffers hold it, nor beside another call, where a buffer waits to be freed, with GPUDirect Storage, chunks decoded on
            // the host, streams moved for their alignment or a decompressor still to start: as ever then, in smaller parts where there is no
            // room, and so for the read's later parts. In two steps: lookAt says how, and changes nothing of the read, its slot or the context's
            // buffers (only the kernels, where the driver had dropped them, are loaded again, as any try of a part does); carryOut does it.
            // asked: whether there is anything to do; planned: whether planPart was asked, whose answer way is; needs, holds: what it went by; steps:
            // the ladder after it; follows: a later part, in smaller parts after rounds: what those alone would hold is followed on, in steps.
            // onCpu: the limit's answer: the part, and the read from there on, is decompressed on the
            // CPU; keeps: the GPU buffers there stay as they are. fails: the GPU has no room for one of the chunks, even alone; mayFail: or
            // the driver may refuse one of its buffers;
            // smaller: the smaller parts it would come to (0: cannot be told)
            struct Look {
                bool asked = false, planned = false, follows = false;
                std::unique_ptr<gpurounds::Needs> needs;
                gpurounds::Holds holds;
                std::unique_ptr<gpurounds::Ladder> steps;
                gpurounds::Plan way;
                bool onCpu = false, keeps = false, fails = false, mayFail = false;
                std::vector<size_t> roomy;      // chunks whose frames get more room than they decode to and the GPU has: on the host, and the part tried again
                size_t smaller = 0;
                bool buffersWait = false;
                bool room = false;      // (askAlways: the part has room whole)
                bool single = false;    // (it has room, but the part after it has none beside it: the read goes one part at a time. Only two at once are offered)
            };
            const gpurounds::Four whole{{total, decB, workB, tempBytes}};
            // Buffers of these sizes in lent memory against what the part as it is laid out now puts there, whoever reckoned them: every byte the read
            // writes, the last guard's too, the room behind the decoded blocks, and nvCOMP's own memory. Empty: all of it lies in them. Looked at
            // before any of the part's work is queued
            auto beyond = [&](const gpurounds::Four &room) -> std::string {
                const auto more = [](const char* const what, const uint64_t needs, const uint64_t has){
                    return std::string(what)+", "+std::to_string(needs)+" bytes in "+std::to_string(has);
                };
                const uint64_t tablesB = nRounds > 1 ? total-al16(dataEnd) : total, front = nRounds > 1 ? al16(tablesB)+workB : tablesB;
                if(front > room[0]) return more("tables", front, room[0]);
                if(nRounds == 1 && workB > room[2]) return more("pointers and results", workB, room[2]);
                for(size_t rd = 0, b = 0; rd < nRounds; rd++){
                    const size_t i0 = rd ? ends[rd-1] : 0;
                    if(nRounds > 1){
                        const Chunk &from = P.chunks[c0+i0], &to = P.chunks[c0+ends[rd]-1];
                        if(shift[rd]+from.at/16*16 != front) return more("a round's stored bytes, at", shift[rd]+from.at/16*16, front);
                        if(shift[rd]+to.at+to.bytes > room[0]) return more("stored bytes", shift[rd]+to.at+to.bytes, room[0]);
                    }
                    uint64_t end = 0;
                    bool zstd = false;
                    for(; b < groupStart[(rd+1)*groups.size()]; b++) if(blocks[b].storedAt < 0) end = std::max(end, decAt[b]+roomOf(blocks[b]));
                    const uint64_t blocksEnd = end;
                    for(uint64_t v = guardFrom[rd]; v < guardFrom[rd+1]; v++) end = std::max(end, guard[v]+GuardBytes);
                    for(int k = 0; k < NCodecs; k++){
                        gpurounds::Run run;
                        for(uint64_t v = firstOf[rd][k]; v < firstOf[rd+1][k]; v++) run.add(swant[k][v]);
                        if(!run.n) continue;
                        if(k == Zstd){
                            cppzarr_zstdwork::Work w;
                            for(size_t i = i0; i < ends[rd]; i++) if(!cs[i].empty()) addWork(w, cw[i]);
                            holds(run, w);
                        }
                        zstd = zstd || k == Zstd;
                        uint64_t least = 0;
                        if(workMemory(k, run, true, least)) return "nvCOMP's memory, of a size it does not say";
                        if(least > room[3]) return more("nvCOMP's memory", least, room[3]);
                    }
                    // (with the room behind them)
                    if(blocksEnd) end = std::max(end, gpurounds::withRoom(blocksEnd, zstd, DecodedSpare, 0));
                    if(end > room[1]) return more("decoded blocks", end, room[1]);
                }
                return "";
            };
            // (CPPZARR_GPU_ROUNDS=2, for the tests: such a read fails, and is not made once more)
            auto sizesFail = [](){
                const char* const set = std::getenv("CPPZARR_GPU_ROUNDS");
                return set && std::atoi(set) == 2;
            };
            // Whether to ask the caller for idle memory for the part, once it is known how it is done without (l): the Decision in ask.
            // The read's first part alone, until somebody was asked. It changes nothing of the read
            auto askWhen = [&](const Look &l){
                using namespace gpuaskwhen;
                if(dry || borrow.asked || unasked) return;
                const gpurounds::Plan* const p = l.planned ? &l.way : nullptr;
                const bool room = p && !p->untold && p->ends.size() < 2 && (p->way == gpurounds::Plan::Whole || p->roomy);
                // (one whole part at a time, and looked at again for how that is done: what was said of it stands)
                if(askedAgain && ask.read.own == Own::OnePart && room) return;
                ask = Asking();
                ask.from = std::chrono::steady_clock::now();
                if(l.buffersWait){ ask.buffersWait = true; return; }
                const gpurounds::Needs* const needs = l.needs.get();
                ask.facts.ask = borrow.over ? Switch::Never : switchOf(std::getenv("CPPZARR_GPU_ASK"), mayLend);
                ask.facts.pauses = ask.facts.ask != Switch::Always;
                if(askAlways && ask.facts.ask != Switch::Never) ask.facts.ask = Switch::Always;
                Read &r = ask.read;
                r.own = l.single ? Own::OnePart : l.onCpu ? Own::Cpu : l.fails ? Own::Fails : l.room ? Own::Whole : !p ? Own::SmallerParts : room ? Own::Whole : p->way == gpurounds::Plan::Rounds ? Own::Rounds : Own::SmallerParts;
                r.noRoom = l.fails || l.mayFail;
                ask.isShort = l.single || l.onCpu || l.fails || (p && !room);
                if(ask.isShort) callerSeen.look(!a->cuEventQuery(callerDone));
                ask.busyThen = ask.isShort && !callerSeen.over;
                ask.at = std::chrono::steady_clock::now();
                Facts &f = ask.facts;
                if(f.ask == Switch::Never){
                    if(mayLend && (ask.isShort || askAlways)) lender->reason = GpuZarrScratch::Off;
                    return;
                }
                const Time t = ask.at;
                f.lender = true;                                   // (a call without one says what it would ask for)
                f.onlyElseFails = mayLend && lender->when == GpuZarrScratch::ElseFails;
                f.kind = mayLend ? (int)lender->kind : 0;
                f.inside = insideQuestion();
                f.otherContext = facts.context && facts.context != (void*)ctx;
                f.capture = streamCaptured(a, (CUstream)stream);
                f.setAside = a->cannotTellCtxs.load() > 0 || setAsideWhere(a, nullptr) != 0;
                f.gds = cf != nullptr;
                f.nvcomp = !hostRoute;
                f.otherCalls = !freesNow(a, *cx);
                f.started = !nvStartExtra(*cx, decNeed, -1);
                f.turn = turn.held || turn.wanted;
                f.waited = gateWaited > 0 || turn.waits.turn > 0 || turn.waits.lock > 0;
                int codecs = 0;
                gpuask::Streams streamsOf{};
                for(int k = 0; k < NCodecs; k++){
                    streamsOf[k] = sin[k].size();
                    if(decNeed[k]){ r.codec = k; codecs++; }
                }
                r.twoCodecs = codecs > 1;
                for(const Region &g : P.regions) r.chunkBytes = std::max<uint64_t>(r.chunkBytes, g.chunkBytes);
                {
                    std::lock_guard<std::mutex> g(cx->m);
                    if(!cx->learnt){
                        ask.memory = std::make_shared<Memory>();
                        for(auto &c : ask.memory->constants) c = gpuask::pricesFor(cx->cc/10, priceClock(*cx));
                        cx->learnt = ask.memory;
                    }
                    ask.memory = std::static_pointer_cast<Memory>(cx->learnt);
                }
                r.wholeBytes = 0;
                for(const Chunk &q : P.chunks) r.wholeBytes += P.regions[q.region].chunkBytes;
                if(r.own != Own::Whole && ask.memory->pauses.fails((uint64_t)r.wholeBytes)) r.own = Own::Fails;
                Decision &d = ask.decision;
                d.why = mayAsk(f, r);
                if(d.why != Why::NoOffer || !needs) return;
                // (the whole read, its later parts like this one: their files are not read yet)
                ask.work = gpuask::workOf(cw, [&](const size_t i){ for(const Stream &x : cs[i]) if(x.codec == Zstd) return true; return false; }, streamsOf);
                // (where the prices are for other data, nobody is asked, and nothing is counted as if somebody had been)
                bool blosc = false;
                std::vector<HostChunk> stays;
                for(size_t i = 0; i < nc; i++){
                    const Chunk &c = P.chunks[c0+i];
                    const Region &g = P.regions[c.region];
                    blosc = blosc || g.compressor == "blosc";
                    stays.push_back({&g.compressor, c.path, q.host+c.at, c.bytes, nullptr, g.chunkBytes, nullptr});
                }
                r.fitted = ask.work.known && gpuask::fitted(blosc, r.chunkBytes, ask.work.mostDecoded);
                d.why = mayAsk(f, r);
                if(d.why != Why::NoOffer) return;
                // (the parts as they are cut, of which this one is the first)
                std::vector<PartOf> cut;
                double after = 0, k = 0;
                for(size_t i = pi; i < parts.size(); i++){
                    PartOf q;
                    q.chunks = parts[i].second-parts[i].first;
                    for(size_t c = parts[i].first; c < parts[i].second; c++){ q.stored += (double)P.chunks[c].bytes; q.decoded += (double)P.regions[P.chunks[c].region].chunkBytes; }
                    r.stored += q.stored;
                    k += q.decoded/(cut.empty() ? q.decoded : cut[0].decoded);
                    cut.push_back(q);
                }
                for(const auto &v : cb) for(const Block &b : v) if(b.shuffled) after += (double)b.bytes;
                // (the CPU decodes a part in turns, and which chunks its threads share is settled for each turn: asked the same way here)
                uint64_t whole = 0, ahead = 0, pieces = 0;
                int crewThreads = 0;
                bool shared = false;
                if(l.onCpu){
                    uint64_t largest = 0;
                    for(size_t i = 0; i < nc; i++){ largest = std::max(largest, decodedOf(c0+i)); whole += decodedOf(c0+i); }
                    const uint64_t behind = roomBehind(stored, largest, slot.hostBytes);
                    for(size_t s0 = c0; s0 < c0+nc; ){
                        const size_t e = cpuTurn(s0, c0+nc, behind);
                        if(s0 == c0) for(size_t i = s0; i < e; i++) ahead += decodedOf(i);
                        const HostCrew h = hostPieces(std::vector<HostChunk>(stays.begin()+(s0-c0), stays.begin()+(e-c0)), threads);
                        shared = shared || h.pieces;
                        crewThreads = std::max(crewThreads, h.pieces ? h.threads : (int)std::min<uint64_t>(threads, e-s0));
                        pieces += h.pieces ? h.pieces : e-s0;
                        s0 = e;
                    }
                }
                const gpuask::Crew crew = gpuask::threadsFor(shared ? crewThreads : threads, nc, shared ? pieces : 0);
                r.decoded = k*(double)ask.work.decoded; r.frames = k*(double)ask.work.frames; r.afterBytes = k*after;
                r.work = &ask.work;
                r.cpus = crew.cpus;
                ask.units = crew.units;
                auto batches = [&](const size_t n, const bool lent){ return byParts(cut, (double)ask.work.decoded, (double)ask.work.frames, crew.units, n, lent); };
                const size_t own = l.single ? 1 : r.own == Own::Rounds ? p->ends.size() : r.own == Own::SmallerParts ? l.smaller : 0;
                // (smaller parts: the later ones are cut to what the first one's came down to, as cutPart does)
                if(const uint64_t cap = r.own == Own::SmallerParts && p ? p->cap : 0) for(size_t i = pi+1; i < parts.size(); i++){
                    uint64_t acc = 0;
                    size_t times = 1;
                    for(size_t c = parts[i].first; c < parts[i].second; c++){
                        const uint64_t v = staged(P.chunks[c]);
                        if(acc && acc+v > cap){ times++; acc = 0; }
                        acc += v;
                    }
                    cut[i-pi].times = times;
                }
                if(own) r.ownBatches = batches(own, false);
                gpuask::Asked with;
                // (none for a read that the driver may refuse: it goes to the CPU then. Else a read of one chunk is offered nothing)
                with.ownBatches = l.mayFail || l.single ? 0 : own;
                with.rounds = hostAt == stored && moves.empty();
                with.canCount = workVersion(a) != 0;
                for(size_t i = pi+1; i < parts.size(); i++){
                    gpuask::LaterPart q;
                    q.chunks = parts[i].second-parts[i].first;
                    for(size_t c = parts[i].first; c < parts[i].second; c++){
                        q.mostStored = std::max<uint64_t>(q.mostStored, P.chunks[c].bytes);
                        q.mostDecoded = std::max<uint64_t>(q.mostDecoded, P.regions[P.chunks[c].region].chunkBytes);
                        q.stored += P.chunks[c].bytes;
                        q.decoded += P.regions[P.chunks[c].region].chunkBytes;
                    }
                    with.later.push_back(q);
                }
                with.pair = parts.size() > 1 && !cf && !askAlways;
                ask.offers = std::make_shared<gpuask::Offers>(partFacts, fixed, workMemory, *needs, with);
                const gpuask::Offers &offers = *ask.offers;
                if(offers.pair()){
                    Offer o;
                    o.bytes = offers.pair();
                    o.lent = alike(r.stored, r.decoded, r.frames, k*crew.units, parts.size());
                    o.lent.inFlight = 2;
                    o.pair = true;
                    r.offers.push_back(std::move(o));
                }
                for(size_t i = 0; i < offers.size() && !l.single; i++){
                    Offer o;
                    o.bytes = offers[i].bytes;
                    o.rounds = offers[i].batches;
                    o.lent = batches(o.rounds, true);
                    r.offers.push_back(std::move(o));
                }
                r.before = clock.at(t);
                r.readMs = clock.took(Clock::Reading);
                // (as long as lately, on this read's clock, and until now at the least)
                const double lately = lastBusy(cx->busyTimes);
                r.busyMs = callerSeen.over ? CallerWork::of(clock.at(callerSeen.busy), clock.at(callerSeen.ended)).ms : lately < 0 ? -1 : std::max(r.before, lately-(msBetween(began, t)-r.before));
                // (the CPU's parts take turns in one slot: the second waits for the first one's work on the GPU, which waits for the program's)
                // (of the bytes that r.decoded counts: chunks and blocks stored as they are have no frame, and take the CPU next to nothing)
                if(l.onCpu) r.cpuAheadBytes = whole ? (double)ahead/(double)whole*(double)ask.work.decoded : 0;
                d = decide(f, r, *ask.memory);
                lookAtPause(d, f, r, *ask.memory, std::chrono::steady_clock::now());
                if(mayLend && (d.why == Why::InVain || d.why == Why::OthersRan)) lender->reason = reasonOf<GpuZarrScratch>(d.why);
                // (one asked always teaches the forecast nothing)
                if(askAlways) d.counts = false;
                if(mayLend) lender->ownBatches = own;
            };
            const auto hasStreams = [&](const size_t i){ return std::any_of(cs[i].begin(), cs[i].end(), [](const Stream &t){ return t.codec >= 0; }); };
            // Rounds of one of nvCOMP's chunks each, which is slower than the CPU
            const auto singly = [&](const Look &l){
                size_t i = 0, most = 0, sum = 0, runs = 0;
                for(const size_t end : l.way.ends){
                    size_t n = 0;
                    for(; i < end; i++) n += hasStreams(i);
                    most = std::max(most, n);
                    sum += n;
                    runs += n > 0;
                }
                // (where stored chunks take part of the room: also where hardly any round has more than one)
                return sum > 1 && (most < 2 || (sum < nc && 2*sum <= 3*runs));
            };
            // Next to nothing decompressed at a time, in rounds or in smaller parts (gpurounds::dribbles). How many smaller parts, the plan says; 0 where it cannot tell
            const auto littleAtATime = [&](const Look &l){
                if(!l.planned) return false;
                const bool inRounds = l.way.way == gpurounds::Plan::Rounds;
                // (what is counted is the times something is decompressed: of the smaller parts, at most as many as there are such chunks. And all values, for what it takes
                // the CPU to place many that need no decompression was never measured)
                uint64_t values = 0;
                size_t compressed = 0, filled = 0, i = 0;
                for(size_t k = 0; k < nc; k++){ values += decodedOf(c0+k); compressed += hasStreams(k); }
                if(inRounds) for(const size_t end : l.way.ends){
                    bool some = false;
                    for(; i < end; i++) some = some || hasStreams(i);
                    filled += some;
                }
                return gpurounds::dribbles(values, inRounds ? filled : std::min(compressed, l.way.parts));
            };
            auto planOf = [&](){
                Look l;
                if(fromHost) return l;
                gpurounds::Holds &holds = l.holds;
                holds.have = {{slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes}};
                // (the first of several parts, for a caller that can lend: whether the part after it, taken to be like it, has room beside it. As a part as
                // ever goes, by what nvCOMP asks for)
                const bool several = !pi && !askedAgain && parts.size() > 1 && mayLend && !askAlways && !dry && !borrow.asked && gpuaskwhen::switchOf(std::getenv("CPPZARR_GPU_ASK"), true) != gpuaskwhen::Switch::Never;
                const bool oneOnly = several && !tight && !tried && !ladder && !noRounds && !cf && !hostRoute && !lent.room() && pending.size() == 1 && hostAt == stored && moves.empty() &&
                                     !nvStartExtra(*cx, decNeed, -1) && freesNow(a, *cx);
                auto forOne = [&](const gpurounds::Holds &h){
                    const uint64_t each = gpurounds::held(whole), one = gpurounds::fits(whole, h.have) ? 0 : each, room = h.freeB+h.others;
                    if(!h.freeB || one > room || one+each <= room || (!l.needs && !(l.needs = needsOf(whole)))) return false;
                    return l.asked = l.single = true;
                };
                // (buffers of rounds that hold the part whole, but more than smaller parts would have kept for it: asked too)
                for(int k = 0; k < 4; k++) holds.asIf[k] = slot.asIf[k];
                const bool theirs = !pi && gpurounds::ownBuffers(whole, holds.have, holds.asIf);
                if(noRounds && ladder && pi){
                    if(c0 < ladderTo) return l;
                    l.asked = l.follows = true;
                    const std::unique_ptr<gpurounds::Needs> n = cf || hostRoute || nvStartExtra(*cx, decNeed, -1) ? nullptr : needsOf(whole);
                    if(!n) return l;
                    size_t cuts = 0;
                    gpurounds::Four most{};
                    l.steps.reset(new gpurounds::Ladder(*ladder));
                    if(!l.steps->next(*n, 0, cuts, most)) l.steps->someServe();
                    return l;
                }
                const bool fitsNow = gpurounds::fits(whole, holds.have) && !theirs;
                // (buffers kept that hold the part: the device is asked only where the last such read had no room for two. One with room asks it nothing)
                if(oneOnly && fitsNow && cx->oneByOne.load()){
                    gpurounds::Holds there = holds;
                    there.freeB = freeThen = deviceFree(a);
                    std::lock_guard<std::mutex> g(cx->m);
                    if(cx->laterDev.empty() && cx->laterHost.empty()){
                        idleBuffers(*cx, there);
                        if(forOne(there)) return l;
                    }
                }
                if(noRounds || (!tried && !ladder && (pi || tight || fitsNow))) return l;
                l.asked = true;
                const char* const set = std::getenv("CPPZARR_GPU_ROUNDS");
                const bool always = askAlways && !pi && !dry && !borrow.asked && !unasked && gpuaskwhen::switchOf(std::getenv("CPPZARR_GPU_ASK"), true) != gpuaskwhen::Switch::Never;
                if((set && !std::atoi(set)) || cf || hostRoute || (lending && !nowhere && !always) || lent.room() || pending.size() != 1 || hostAt > stored || !moves.empty() ||
                   nvStartExtra(*cx, decNeed, -1) || !freesNow(a, *cx)) return l;
                l.needs = needsOf(whole);
                if(!l.needs) return l;
                // (the device is asked once a read, and once the kernels have their memory back where the driver had dropped it, as in a part's
                // first try; without room for that, that try says so. The lock let go: the frees come before it is taken for new buffers)
                if(tried) holds = asked;
                else if(!ladder){
                    try{ growBegin(a, *cx, grow); }
                    catch(const NoGpuMemory&){ startGuard.release(); return l; }
                    catch(const StartBusy&){ return l; }
                    // (dry: by what there was before the question, as the read's own way would have gone. One look a read, whichever way it takes)
                    holds.freeB = (dry || !borrow.asked) && freeThen ? freeThen : deviceFree(a);
                    if(!dry) freeThen = holds.freeB;
                    startGuard.release();
                    if(!holds.freeB) return l;
                }
                {
                    std::lock_guard<std::mutex> g(cx->m);
                    if(!cx->laterDev.empty() || !cx->laterHost.empty()) { l.buffersWait = true; return l; }
                    if(!tried){
                        idleBuffers(*cx, holds);
                        holds.shared = sharedBlocks(*cx, slot.dec);
                    }
                }
                if(oneOnly && forOne(holds)) return l;
                if(always){
                    // (its own way is smaller parts, planned as they come: only whether it has room, or no chunk has)
                    const uint64_t room = holds.letGo().freeB;
                    l.room = gpurounds::held(whole) <= room;
                    for(size_t i = 0; i < nc && !l.room && !l.fails; i++){
                        gpurounds::Four one{};
                        l.fails = !l.needs->part(i, i+1, one) || gpurounds::held(one) > room;
                    }
                    return l;
                }
                holds.waits = slot.waits;
                holds.last = pi+1 == parts.size();
                if(ladder && !tried) l.steps.reset(new gpurounds::Ladder(*ladder));
                l.way = gpurounds::planPart(*l.needs, holds, minPart, l.steps, tried);
                l.planned = true;
                l.smaller = l.way.cuts;
                // (room for one only as counted: none for two)
                l.single = several && l.way.way == gpurounds::Plan::Whole && !l.way.untold;
                // (the CPU would take it, see limitOf: its caller, who has nothing to lend, gets the error and calls it as a read that borrows nothing)
                if(nowhere && !pi && cpuWay() &&
                   ((l.way.way == gpurounds::Plan::Rounds && l.steps && l.steps->beyond() && singly(l)) || littleAtATime(l))) l.planned = false;
                // (2, for the tests: such a read says so)
                if(set && l.way.untold && std::atoi(set) == 2) throw Fail(CPPZARR_GPU_ERROR_PREFIX "What smaller parts would hold cannot be told");
                return l;
            };
            // The limit: a read short of GPU memory, alone in its context, goes to the CPU at its first part where the GPU has no room for one of its
            // chunks, or in rounds for one of nvCOMP's at a time only; or where it would decompress next to nothing at a time, in rounds or in smaller parts
            // (gpurounds::dribbles). No other read goes there for its speed. With room for the whole part, nothing is asked.
            // A caller that passes a scratch and may hold idle memory gets the error first, or lends: its read is never moved (mayCpu, lending)
            auto limitOf = [&](Look &l){
                if(!l.asked || (l.single && !l.planned) || pi || cf || hostRoute || lending || lent.room() || pending.size() != 1 || !freesNow(a, *cx)) return;
                uint64_t room = 0;
                if(l.planned){
                    if(l.way.roomy || l.way.way == gpurounds::Plan::Whole) return;
                    room = l.holds.letGo().freeB;
                }
                else{
                    // (parts that rounds don't take. The device is asked for its free memory only where the read may go to the CPU)
                    if(!mayCpu()) return;
                    gpurounds::Holds h = l.holds;
                    if(!h.freeB) h.freeB = deviceFree(a);
                    if(!h.freeB) return;
                    uint64_t grown = nvStartExtra(*cx, decNeed, -1);
                    const uint64_t start = grown;
                    for(int k = 0; k < 4; k++) if(whole[k] > h.have[k]) grown += std::max<uint64_t>(whole[k], gpurounds::Page/2);
                    if(grown <= h.freeB){
                        end.look(false, gpurounds::held(whole)+start, h.freeB);
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> g(cx->m);
                        if(!cx->laterDev.empty() || !cx->laterHost.empty()) return;
                        h.others = h.small = h.smalls = 0;
                        idleBuffers(*cx, h);
                        h.shared = sharedBlocks(*cx, slot.dec);
                    }
                    l.holds = h;
                    room = h.letGo().freeB;
                    if(gpurounds::held(whole)+start <= room) return;
                    room -= std::min(room, start);
                }
                // (not where rounds have room: the plan knows, this count knows one chunk alone. But where smaller parts could not
                // serve the read and no round has room for two of nvCOMP's chunks, it goes to the CPU. Large chunks, one to a part, are served by those)
                const bool inRounds = l.planned && l.way.way == gpurounds::Plan::Rounds;
                if(inRounds && l.steps && l.steps->beyond() && mayCpu()){
                    l.fails = singly(l);
                    if(l.fails) for(size_t i = 0; i < nc; i++) if(P.chunks[c0+i].roomy && !P.chunks[c0+i].host) l.roomy.push_back(c0+i);
                    if(!l.roomy.empty()) l.fails = false;
                }
                // (sure: without the small buffers, which may find room on pages that are there. Where only a page of their own has none, the driver is
                // asked, and the read goes to the CPU if it refuses, see again)
                bool perhaps = false;
                auto noRoom = [&](const gpurounds::Four &b){
                    // (a read that never goes to the CPU has no such second try: all of its buffers count, for the lender is asked by this)
                    if(!mayCpu() || perhaps) return gpurounds::held(b) > room;
                    uint64_t sum = 0;
                    for(const uint64_t v : b) sum += gpurounds::pages(v);
                    return sum > room;
                };
                for(size_t i = 0; l.needs && !inRounds && i < nc && !l.fails; i++){
                    gpurounds::Four one{};
                    // (as the smallest part, whose nvCOMP memory never goes by the count: the plan found no rounds, and it wants a page more for them
                    // than they hold where smaller parts cannot serve the read. So a chunk that has room as a round, but not that page, has none)
                    if(l.needs->part(i, i+1, one) && !noRoom(one)) continue;
                    if(mayCpu() && P.chunks[c0+i].roomy && !P.chunks[c0+i].host) l.roomy.push_back(c0+i);
                    else l.fails = true;
                }
                if(!mayCpu()) return;
                // (chunks whose frames get more room than they decode to go to the CPU by themselves, as in again, where the GPU still has two others to
                // decompress at the least)
                if(!l.roomy.empty()){
                    size_t others = 0;
                    for(size_t i = 0, k = 0; i < nc; i++){
                        if(k < l.roomy.size() && l.roomy[k] == c0+i) k++;
                        else others += hasStreams(i);
                    }
                    l.fails = l.fails || others < 2;
                    if(l.fails) l.roomy.clear();
                }
                // (what the driver may refuse: without prices, or for a lender asked by the forecast, the question comes first)
                l.mayFail = l.fails || !l.roomy.empty();
                perhaps = true;
                for(size_t i = 0; l.needs && !inRounds && i < nc && !l.mayFail; i++){
                    gpurounds::Four one{};
                    l.mayFail = !l.needs->part(i, i+1, one) || noRoom(one);
                }
                // (littleAtATime: a choice for its speed, not for want of room: fails stays as it is. dry: as it was told before the question)
                l.onCpu = l.fails || littleAtATime(l) || limitTest == 2 || (dry && !pi && ask.read.own == gpuaskwhen::Own::Cpu);
                // (the GPU buffers there stay, but where smaller parts would leave less, or cannot serve the read and leave none)
                l.keeps = !l.fails && !l.holds.others && !l.holds.smalls && !(l.steps && l.steps->beyond()) && (l.way.there || (l.steps && l.steps->allows(l.holds.have)));
            };
            auto lookAt = [&](){
                Look l = planOf();
                if(limitTest == 3 && !pi && !fromHost && mayCpu()) l.asked = l.onCpu = l.keeps = true;
                else limitOf(l);
                if(l.asked && !tried && l.holds.freeB){
                    // (for the profile. nvCOMP's start is among what the read wants, where it would make it)
                    const uint64_t wants = gpurounds::held(whole)+(l.planned ? 0 : nvStartExtra(*cx, decNeed, -1)), room = l.holds.letGo().freeB;
                    const bool counted = l.planned && l.way.counted;
                    end.look(l.planned ? !l.way.roomy : wants > room, wants, l.holds.freeB, counted ? gpurounds::held(l.needs->now()) : 0, room-l.holds.freeB);
                }
                // (where the read would ask its caller for memory: after the limit's choice, before anything is done)
                if(l.asked && !pi) askWhen(l);
                return l;
            };
            // (the buffers of rounds go, before smaller parts make theirs)
            auto roundsGo = [&](){
                kernelDone();
                dropDevice(slot, laterDev);
                droppedOwn = true;
                roundsSlot = nullptr;
            };
            auto carryOut = [&](Look &l){
                if(!l.asked) return;
                const gpurounds::Holds &holds = l.holds;
                if(l.follows){
                    ladder = std::move(l.steps);
                    ladderTo = c0+nc;
                    if(roundsSlot && ladder && pi+1 == parts.size() && !ladder->allows(holds.have)) roundsGo();
                    return;
                }
                const gpurounds::Plan &p = l.way;
                noRounds = true;
                partNeed = whole;
                asCut = !pi ? 0 : l.planned && p.cap ? p.cap : !tried && ladder ? ladder->cap() : 0;
                if(l.planned || tried) ladder = std::move(l.steps);
                if(l.onCpu){
                    if(l.keeps || keepsBuffers(*cx)) return;
                    // (what is held goes once the first part is done, see dropsAfter; at once where there is no work of the program's to wait for: others
                    // may need that memory)
                    droppedOwn = true;
                    freedIdle = nothingHeld();
                    if(!freedIdle && a->cuEventQuery(callerDone)) dropsAfter = (int64_t)pi;
                    else if(!freedIdle) letGo();
                    return;
                }
                if(!l.planned) return;
                if(nowhere && !inSlots && !p.roomy){
                    // (from here on in its slots' buffers. Those made for itself before this part was refused go first)
                    if(!mine.empty()){
                        kernelDone();
                        dropMine(nullptr);
                        droppedOwn = true;
                    }
                    inSlots = true;
                }
                tried = !p.close ? 0 : p.way == gpurounds::Plan::AsEver ? 1 : 2;
                if(tried) asked = holds.letGo();
                // (a free waits for the kernel that starts nvCOMP's memory, without the read's time limit: waited for here)
                if(p.way != gpurounds::Plan::AsEver && !p.there) kernelDone();
                if(p.way != gpurounds::Plan::AsEver && !p.there && !p.grown){
                    // (every buffer let go first, as where smaller parts are tried)
                    dropDevice(slot, laterDev);
                    droppedOwn = true;
                    freedIdle = timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
                }
                slot.waits = p.waits;
                for(int k = 0; k < 4; k++) slot.asIf[k] = p.asIf[k];
                if(p.anew){
                    // (CPPZARR_GPU_ROUNDS=4, for the tests: fails here, and says so)
                    const char* const set = std::getenv("CPPZARR_GPU_ROUNDS");
                    if(set && std::atoi(set) == 4) throw Fail(CPPZARR_GPU_ERROR_PREFIX "This read makes new buffers of its own");
                    oneSlot = true;
                    kernelDone();
                    dropDevice(slot, laterDev);
                }
                ladderTo = c0+nc;
                if(p.way == gpurounds::Plan::AsEver){
                    // (smaller parts from here: the buffers of rounds go first, those that take this part now and at its shortfall are its own)
                    if(roundsSlot && (!gpurounds::fits(whole, holds.have) || (holds.last && ladder && !ladder->allows(holds.have)))) roundsGo();
                    if(!hadRounds) ladder.reset();
                    return;
                }
                noRounds = false;
                asCut = 0;
                tight = true;
                roundsSlot = &slot;
                hadRounds = oneSlot = true;
                if(p.larger || p.counted) roundNeed = p.need;
                if(p.way == gpurounds::Plan::Whole) return;
                ends = p.ends;
                roundNeed = p.need;
                shift.clear();
                for(size_t rd = 0; rd < ends.size(); rd++) shift.push_back(l.needs->dataAt()-l.needs->from(rd ? ends[rd-1] : 0));
            };
            // The first part, short of GPU memory: asks the caller for idle memory, on a thread of its own (lender_form.h), and has the read run in what
            // it gets, in the rounds that the offer was made for. False: nobody is asked, or the read goes on as if nobody could lend anything
            auto borrowFor = [&](const Look &l){
                typedef GpuZarrScratch Z;
                gpuaskwhen::Decision &d = ask.decision;
                if(dry || pi || !mayLend || borrow.asked || !ask.offers || d.offers.empty() || d.why != gpuaskwhen::Why::Asks || pending.size() != 1) return false;
                // (no lock of the context's growth held: see giveBack)
                startGuard.release();
                borrow.from = std::chrono::steady_clock::now();
                std::vector<Z::Offer> offers;
                Z::Piece pieces[8] = {};
                uint64_t k = 0, reason = Z::NoReason;
                {
                    const gpuaskwhen::Clock::Stop stop(clock, gpuaskwhen::Clock::Look);
                    // (the program's own work on the stream first: what waits for it would hold the memory all that time)
                    try{ waitFor(a, callerDone, timeout, "read", callerDone, ownWork, &callerSeen); }
                    catch(const std::exception &e){ lostWhy = e.what(); throw; }
                    borrow.waitMs = gpuaskwhen::msBetween(borrow.from, std::chrono::steady_clock::now());
                    // (that wait is over, for both ways)
                    if(callerSeen.over) gpuaskwhen::afterWait(d, ask.read, gpuaskwhen::CallerWork::of(clock.at(callerSeen.busy, true), clock.at(callerSeen.ended, true)).ms);
                    // (from here on, without what the read did since the decision and what the question takes: the lender takes both off the own way)
                    const gpuaskwhen::Time now = std::chrono::steady_clock::now();
                    borrow.goneMs = clock.at(now, true)-ask.read.before-borrow.waitMs;
                    borrow.askingMs = ask.memory->costs.last(now);
                    for(size_t i = 0; i < d.offers.size(); i++) offers.push_back({ask.read.offers[d.offers[i]].bytes, 1, gpuaskwhen::fromQuestion(d.ms[i], borrow.goneMs, borrow.askingMs)});
                    if(streamCaptured(a, (CUstream)stream)){
                        ask.decision.why = gpuaskwhen::Why::Capture;
                        ask.decision.offers.clear();
                        lender->reason = Z::Capture;
                        return false;
                    }
                    borrow.asker.reset(new LenderThread<Z, insideQuestion>(*lender, [a, ctx](){
                        ck(a, a->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
                        int mode = 2 /* CU_STREAM_CAPTURE_MODE_RELAXED */;
                        if(a->cuThreadExchangeStreamCaptureMode) a->cuThreadExchangeStreamCaptureMode(&mode);
                    }));
                    Z::Need n{};
                    n.size = sizeof(n);
                    n.stream = stream;
                    n.context = (void*)ctx;
                    n.callerContext = facts.context;
                    n.offers = offers.data();
                    n.count = offers.size();
                    n.part = pi;
                    n.restReads = parts.size()-1;
                    // (from the read's beginning by the lender's clock, which takes all the time gone by off it. So with what asking for the free memory and making buffers
                    // took until now, however long the driver held them up: none of that brought the read's own way any further. askAlways: whatever
                    // it takes, the caller wants it to borrow)
                    n.zeroMs = d.zeroMs > 0 && !askAlways ? d.zeroMs+clock.took(gpuaskwhen::Clock::Free)+clock.took(gpuaskwhen::Clock::Buffers) : 0;
                    borrow.asked = true;
                    const gpuaskwhen::Time t = std::chrono::steady_clock::now();
                    k = borrow.asker->lend(n, pieces);
                    lender->askMs = gpuaskwhen::msBetween(t, std::chrono::steady_clock::now());
                    // (one that the lender turned down itself was none)
                    if(k || lender->reason != Z::OthersRun) ask.memory->costs.took(lender->askMs, std::chrono::steady_clock::now());
                    lender->backMs = 0;
                    borrow.costMs = gpuaskwhen::msBetween(ask.from, std::chrono::steady_clock::now())-borrow.waitMs;
                }
                if(!k){ lender->state = Z::Nothing; return false; }
                borrow.out = true;
                const size_t at = d.offers[(size_t)k-1];
                const uint64_t bytes = borrow.block = ask.read.offers[at].bytes;
                // Time has passed, and other threads ran: what was looked at before the question is looked at again. The pieces are claimed first, and
                // nothing is recorded on a stream that is being captured, nor queued in memory that will not do
                std::string w;
                // (by an event: what cuStreamQuery says of a stream leaves out work on the default stream that an event there waits for)
                auto quiet = [&](){
                    ck(a, a->cuEventRecord(callerDone, (CUstream)stream), "cuEventRecord");
                    const gpuaskwhen::Time from = std::chrono::steady_clock::now();
                    while(a->cuEventQuery(callerDone)) if(gpuaskwhen::msBetween(from, std::chrono::steady_clock::now()) > 0.1) return false;
                    return true;
                };
                if(!borrow.asker->claim()) reason = Z::TakenBack;
                else if(a->cannotTellCtxs.load() > 0 || setAsideWhere(a, nullptr) != 0) reason = Z::SetAside;
                else if(streamCaptured(a, (CUstream)stream)) reason = Z::Capture;
                else if(parts.size() == 1 && !quiet()) reason = Z::Busy;
                else if(!pieces[0].base || pieces[0].bytes < bytes) reason = Z::TooSmall;
                else if(!lentMemoryOk(a, pieces[0].base, bytes, ctx, w)) reason = w.find("another CUDA context") != std::string::npos ? Z::OtherContext : Z::NotGpuMemory;
                else{
                    // (the kernels' own memory, where the driver has dropped it, is the device's, not lent)
                    try{ growBegin(a, *cx, grow); }
                    catch(const NoGpuMemory&){ reason = Z::NoRoom; }
                    catch(const StartBusy&){ reason = Z::NoRoom; }
                    startGuard.release();
                }
                if(reason != Z::NoReason){
                    giveBack(borrow, *lender, Z::Unused, reason);
                    return false;
                }
                // (memory freed since the call's first event, with work queued after that which still uses it: the read's work waits for it too, and
                // the time limit counts from there)
                ck(a, a->cuEventRecord(callerDone, (CUstream)stream), "cuEventRecord");
                ck(a, a->cuStreamWaitEvent(slot.stream, callerDone, 0), "cuStreamWaitEvent");
                lent.set(pieces[0].base, bytes);
                inBlock = true;
                planned = parts;
                onceRead.resize(P.chunks.size());
                for(const Chunk &c : P.chunks) inFile.push_back({c.at, c.bytes});
                for(size_t i = 0; i < nc; i++) inFile[c0+i] = asWas[i];
                // (two parts at once: laid out as the first of the offers of one at a time)
                const size_t pairs = ask.offers->pair() ? 1 : 0, of = at < pairs ? 0 : at-pairs;
                ends = ask.offers->ends(of);
                roundNeed = (*ask.offers)[of].need;
                if(at < pairs){
                    pair.on = true;
                    pair.slot[0] = &slot;
                    lent.give(q.id);   // (its count in what the read needs, which is one part's from here on: see want below)
                    roundNeed = gpuask::apart(roundNeed);
                    pair.tables = total-stored;
                    pair.chunks = nc;
                }
                ask.decision.answer = d.answers[(size_t)k-1];
                partNeed = whole;
                shift.assign(1, 0);
                if(ends.size() > 1){
                    shift.clear();
                    for(size_t rd = 0; rd < ends.size(); rd++) shift.push_back(l.needs->dataAt()-l.needs->from(rd ? ends[rd-1] : 0));
                }
                lender->batches = ends.size();
                return true;
            };
            const auto laidOut = [&](const gpurounds::Four &own){
                const gpurounds::Four n = gpurounds::inBlock(own, front);
                const size_t b[4] = {(size_t)n[0], (size_t)n[1], (size_t)n[2], (size_t)n[3]};
                return lentBytes(b, 4);
            };
            // A later part, in the memory that the read was lent: whole, or in as few rounds as fit there (else it is refused below)
            auto fitLent = [&](){
                std::unique_ptr<gpurounds::Needs> needs;
                if(hostAt == stored && moves.empty()) needs = needsOf(whole);
                partNeed = whole;
                if(needs) needs->byCount(true);
                if(needs){
                    // (apart here as where it is laid out, or a number of rounds could be taken that has no room then, and the read made once more
                    // without the block. No test has a part of such a size)
                    const auto in = [&](const gpurounds::Four &n){ return laidOut(pair.slot[0] ? gpuask::apart(n) : n) <= lent.room(); };
                    ends = gpurounds::fewest(*needs, nc, in, in, roundNeed);
                    if(const size_t r = ends.size()){
                        if(pair.slot[0]) roundNeed = gpuask::apart(roundNeed);
                        shift.assign(1, 0);
                        if(r > 1){
                            shift.clear();
                            for(size_t rd = 0; rd < r; rd++) shift.push_back(needs->dataAt()-needs->from(rd ? ends[rd-1] : 0));
                        }
                        lender->batches += r;
                        return;
                    }
                }
                ends.assign(1, nc);
                roundNeed = pair.slot[0] ? gpuask::apart(whole) : whole;
                lender->batches++;
            };
            // (CPPZARR_GPU_ROUNDS=3, for the tests: looks twice, and fails where the first look changed anything)
            // True: the part goes on on the CPU, from its bytes in the staging buffer (planned again, the read's other chunks too), or is tried
            // again with the chunks of l.roomy on the host
            auto plan = [&](){
                const char* const set = std::getenv("CPPZARR_GPU_ROUNDS");
                const bool twice = set && std::atoi(set) == 3;
                auto state = [&](){
                    std::lock_guard<std::mutex> g(cx->m);
                    std::vector<uint64_t> v{(uint64_t)slot.waits, slot.busy, tight, noRounds, droppedOwn, freedIdle, (uint64_t)tried, (uint64_t)(uintptr_t)ladder.get(), (uint64_t)(uintptr_t)roundsSlot,
                                            cx->laterDev.size(), cx->laterHost.size(), laterDev.size(), laterHost.size(), slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes,
                                            slot.comp, slot.dec, slot.work, slot.temp, slot.hostBytes, parts.size(), ends.size(), shift.size(), hadRounds, ladderTo, slot.asIf[0], slot.asIf[1], slot.asIf[2], slot.asIf[3]};
                    v.insert(v.end(), roundNeed.begin(), roundNeed.end());
                    return v;
                };
                std::vector<uint64_t> was;
                if(twice) was = state();
                Look l = lookAt();
                if(twice){
                    freeThen = 0;
                    const Look o = lookAt();
                    if(state() != was || o.asked != l.asked || o.planned != l.planned || o.way.way != l.way.way || o.way.ends != l.way.ends || o.way.need != l.way.need || o.way.waits != l.way.waits ||
                       o.way.there != l.way.there || o.way.grown != l.way.grown || o.way.close != l.way.close || o.way.cap != l.way.cap || o.way.asIf != l.way.asIf || o.way.anew != l.way.anew || o.follows != l.follows || o.onCpu != l.onCpu || o.roomy != l.roomy || o.keeps != l.keeps || !o.steps != !l.steps || (o.steps && !o.steps->same(*l.steps)))
                        throw Fail(CPPZARR_GPU_ERROR_PREFIX "Looking at how a part is done changed it");
                }
                if(borrowFor(l)) return false;
                // (asked in vain: the device's free memory may be another by now. Or nobody was asked: of a read that goes one whole part at a time, how it
                // does; or, as during a pause, what a lender that is always asked would be asked for was all that was looked at: how the read does it by
                // itself is planned now, as after a question in vain)
                if((borrow.asked || (l.single && !l.planned) || (askAlways && scratch->nothingCached && l.asked && !l.planned && !l.room)) && !dry && !pi && !askedAgain){
                    askedAgain = true;
                    unasked = (nowhere || (askAlways && scratch->nothingCached)) && !borrow.asked;
                    const gpuaskwhen::Time t = std::chrono::steady_clock::now();
                    l = lookAt();
                    borrow.costMs += gpuaskwhen::msBetween(t, std::chrono::steady_clock::now());
                }
                if(!l.roomy.empty() && !l.onCpu){
                    for(const size_t i : l.roomy) P.chunks[i].host = true;
                    lent.give(q.id);
                    for(size_t i = 0; i < nc; i++){
                        P.chunks[c0+i].at = asWas[i].first;
                        P.chunks[c0+i].bytes = asWas[i].second;
                    }
                    stats = statsWas;
                    return true;
                }
                carryOut(l);
                if(!l.onCpu) return false;
                // (what of it was not read into the staging buffer, or made for the GPU, starts anew)
                stats = statsRead;
                stats.host += now()-h0;
                toCpu(pi, c0+nc, stored, slot.hostBytes, &asWas);
                return true;
            };
            if(large && !pi && !chosen){
                // (buffers kept that do not hold the first of the parts: what they lack is free, and two such parts have room, or as ever. Looked at before rounds, the CPU
                // or a lender are)
                const gpurounds::Four have{{slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes}};
                if(!gpurounds::fits(whole, have) && freesNow(a, *cx)){
                    uint64_t more = 0;
                    for(int k = 0; k < 4; k++) if(whole[k] > have[k]) more += (grownBytes((size_t)whole[k], false)+gpurounds::Page-1)/gpurounds::Page*gpurounds::Page;
                    gpurounds::Holds h;
                    {
                        std::lock_guard<std::mutex> g(cx->m);
                        idleBuffers(*cx, h);
                    }
                    freeThen = deviceFree(a);
                    if(freeThen < more || freeThen+h.others < 2*gpurounds::held(whole)){
                        smaller();
                        continue;
                    }
                }
            }
            const bool first = mayLarge && !large && !tooLarge && !pi && !chosen;
            // (ownSlot: the part's buffers are its slot's; start: nvCOMP's memory, where it had not started before them; left: see reservePart)
            const uint64_t start = first ? nvStartExtra(*cx, decNeed, -1) : 0;
            uint64_t left = 0;
            bool ownSlot = false;
            if(!chosen){
                chosen = true;
                if(inBlock) fitLent();
                else if(!refusal && plan()) continue;
                if(asCut){
                    partCap = asCut;
                    if(cutPart(pi, asCut)){
                        // (planned again from its chunks as they were: nothing of it is queued)
                        lent.give(q.id);
                        for(size_t i = 0; i < nc; i++){
                            P.chunks[c0+i].at = asWas[i].first;
                            P.chunks[c0+i].bytes = asWas[i].second;
                        }
                        stats = statsWas;
                        continue;
                    }
                }
                stats.rounds += ends.size();
                if(ends.size() > 1){
                    stats.streams -= streams.size();
                    for(auto &v : q.streamChunk) v.clear();
                    goto layOutPart;
                }
            }
            // The part's chunks of the decompressors off names decoded on the host after all, as for a decompressor that could
            // not start before this read, for want of nvCOMP for the reason why (said once on stderr; with CPPZARR_GPU_STRICT
            // the read fails): the part, and those after it, planned again. None of its GPU work is queued, or it has ended (kernelDone)
            auto toHost = [&](const std::string &why, const std::function<bool(int)> &off){
                startGuard.release();
                if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and chunks of "+P.regions[P.chunks[c0].region].z->get_fileName()+
                                      " would be decompressed on the CPU: nvCOMP is not available ("+why+")");
                a->noteNoNvcomp(why);
                bool changed = false;
                for(int k = 0; k < NCodecs; k++) if(off(cx->nvDec[k].load())){ changed = changed || gpuCodec[k]; gpuCodec[k] = false; }
                // (it may wait at this part once more, and the buffers made since it last let its own go are let go again
                // if it falls short alone)
                turn.onCpuNow(changed);
                if(changed) droppedOwn = false;
                hostRoute = true;
                lent.give(pending.back().id);
                for(size_t i = 0; i < nc; i++){
                    P.chunks[c0+i].at = asWas[i].first;
                    P.chunks[c0+i].bytes = asWas[i].second;
                }
                stats = statsWas;
                replan(pi);
                // (what the read reports as needed is this route's from here on, as where the ladder turns to the CPU)
                needAnew();
                partCap = 0;
            };
            // Whether room that the part's buffers (holds bytes) allow would spare a zstd frame that has to be followed without any in a decode buffer of that many bytes
            auto roomHelps = [&](const Stream &st, const uint64_t bytes, const uint64_t holds, uint64_t &front, uint64_t &behind){
                const uint64_t place = decAt[st.block]+st.outOffset;
                if(st.codec != Zstd || st.allows.staysIn(place, bytes)) return false;
                const uint64_t f = st.allows.before(place), b = st.allows.past(place, bytes);
                if(!roomShape(f, b, roomMost, holds).behind) return false;
                front = std::max(front, f);
                behind = std::max(behind, b);
                return true;
            };
            // What the read's parts after this one, whose buffers need so much, may still ask of the GPU's memory (laterNeeds)
            auto laterMakes = [&](const size_t (&need)[4]) -> uint64_t {
                if(pi+1 >= parts.size()) return 0;
                std::vector<PartSize> later;
                for(size_t i = pi+1; i < parts.size(); i++) later.push_back(sizeOf(parts[i]));
                SlotHolds other;
                // (the slot of the part in front, else the one that the next part takes: see takeSlot)
                if(pending.size() > 1) other = SlotHolds(*pending.front().slot);
                else{
                    std::lock_guard<std::mutex> g(cx->m);
                    for(const auto &s : cx->slots) if(!s->busy && !s->lost && !s->dead){ other = SlotHolds(*s); break; }
                }
                return laterNeeds(partSize, need, later, other, SlotHolds(slot));
            };
            // Whether the read's parts after this one, its first, have room as large ones: the buffers of the two in flight, reckoned from what this part needs, as laterNeeds
            // reckons, a page for each of a part's buffers (reservePart) and an eighth more, with nvCOMP's memory (start: where it had not started before), in what is free beside this part (left: 0, not known), its own buffers and
            // the library's idle ones; and those two in what is free alone, as none of these goes before the read's end. Refused in this context, or let go since: the 16th
            // such read from then on asks again, and wants half as much again. So large and short reads in turn make those buffers anew once in 16 large reads
            // at most. Beside another call: no, as at the read's start. later: the parts as they would be
            auto roomForLarge = [&](const std::vector<std::pair<size_t, size_t>> &later, uint64_t left, const uint64_t start){
                looked = true;
                if(beside()){
                    std::lock_guard<std::mutex> g(cx->m);
                    cx->largeParts = Ctx::Refused;
                    cx->largeSince = 0;
                    return false;
                }
                uint64_t most = 0;
                for(const auto &p : later){
                    const PartSize z = sizeOf(p);
                    if(!partSize.kind || z.kind != partSize.kind) return false;
                    const double times = 1.125*std::max((double)z.chunks/(double)partSize.chunks, (double)z.stored/(double)std::max<uint64_t>(1, partSize.stored));
                    uint64_t each = 0;
                    for(const uint64_t v : whole) each += (grownBytes((size_t)((double)v*times), false)+gpurounds::Page-1)/gpurounds::Page*gpurounds::Page;
                    most = std::max(most, each);
                }
                const uint64_t two = 2*most+4*gpurounds::Page+start, limit = two+most/4;
                std::unique_lock<std::mutex> g(cx->m);
                const bool before = cx->largeParts != Ctx::Undecided;
                if(before && ++cx->largeSince < 16) return false;
                cx->largeSince = 0;
                // (where the read's own way did not ask: buffers kept that hold its first part)
                if(!left){
                    g.unlock();
                    left = deviceFree(a);
                    g.lock();
                }
                gpurounds::Holds h;
                idleBuffers(*cx, h);
                for(const size_t v : {slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes}) h.others += gpurounds::pages(v);
                if(left >= two && left+h.others >= (before ? limit+limit/2 : limit)){
                    cx->largeParts = Ctx::Large;
                    return true;
                }
                cx->largeParts = Ctx::Refused;
                return false;
            };
            // The room the part's decode buffer is to be made anew with (makeRoom), if it is worth it
            auto wantedRoom = [&](){
                // (nor for a read that gives its slots' buffers back at its end)
                if(!roomMost || dry || tight || inSlots || !cx->sentinel || !roomCalls(a).all()) return RoomWish();
                const size_t need[4] = {total, decB, workB, tempBytes};
                const bool grows = decB > slot.decBytes;
                const uint64_t bytes = grows ? grownBytes(decB, false) : slot.decBytes, holds = grownTo(slot, need);
                const cppzarr_gpuroom::Room had = rooms().of(slot.dec, cx), r = grows ? cppzarr_gpuroom::Room{0, 0, 0} : had;
                uint64_t front = 0, behind = 0, ns = 0, spared = 0, frames = 0;
                const auto spares = [&](const Stream &st, const size_t f, const size_t b){ return st.allows.staysIn(f+decAt[st.block]+st.outOffset, f+bytes+b); };
                for(const Stream &st : streams) if(roomHelps(st, bytes, holds, front, behind) && !spares(st, r.front, r.behind)){
                    ns += st.allows.followNs();
                    frames++;
                }
                const RoomShape least = roomLeast(behind);
                for(const Stream &st : streams) if(roomHelps(st, bytes, holds, front, behind) && !spares(st, r.front, r.behind) && spares(st, least.front, least.behind)) spared += st.allows.followNs();
                // (the least one where it spares a quarter of what is followed: nothing where the buffer has it; and where it can be told what the read's later parts may need)
                const auto wish = [&](const RoomShape &s){
                    const uint64_t later = 4*spared >= ns ? laterMakes(need) : ~(uint64_t)0;
                    return RoomWish(s, later != ~(uint64_t)0 ? least : RoomShape(), parts.size() == 1, later);
                };
                // (one that grows keeps the room it had, as far as the buffers allow it)
                if(grows && had.behind){
                    for(uint64_t b = std::max<uint64_t>(behind, had.behind); ; b /= 2){
                        const RoomShape s = roomShape(front, b, roomMost, holds);
                        if(s.behind || b <= behind || b < ((uint64_t)16 << 20)) return wish(s);
                    }
                }
                const RoomShape s = roomShape(front, behind, roomMost, holds);
                if(!ns || !s.behind || (!roomSet && cx->followedNs+followedIn(ns, frames, threads) <= cx->roomAtNs)) return RoomWish();
                return wish(s);
            };
            if(fromHost){
                // (a part that goes over the CPU starts with empty notes of its buffers: those of an earlier try are gone)
                q.bufs = PartBufs();
                q.bufs.p[0] = (CUdeviceptr)(uintptr_t)q.host;
            }
            else try{
                if(dry && refusal){
                    const std::unique_ptr<Refused> before = std::move(refusal);
                    tried = before->tried;
                    asked = before->asked;
                    throw before->e;
                }
                // (the slot's pinned buffer for the part's checks, made the first time as setup: see ckSetup)
                Slot &owns = pair.slot[0] ? *pair.slot[0] : slot;
                if(!owns.small){
                    const gpuaskwhen::Clock::Stop stop(clock, gpuaskwhen::Clock::Buffers);
                    void* p = nullptr;
                    ckSetupHost(a, a->cuMemHostAlloc(&p, 4096, 0), "cuMemHostAlloc");
                    owns.small = static_cast<uint8_t*>(p);
                }
                if(!pair.slot[0] || !q.small) q.small = owns.small;
                // (with GPUDirect Storage the stored bytes and tables stay in the slot's buffer, registered with cuFile)
                const size_t lendNeed[4] = {cf ? 0 : (size_t)total, decB, workB, tempBytes};
                size_t blockNeed[4] = {lendNeed[0], lendNeed[1], lendNeed[2], lendNeed[3]};
                // (inBlock: what the read tells its caller that it needs: whole, whatever it was lent)
                if(nRounds > 1 || inBlock) for(int k = 0; k < 4; k++) blockNeed[k] = (size_t)(inBlock ? whole : partNeed)[k];
                if(parts.size() > 1) blockNeed[3] = std::max(blockNeed[3], LentApart);
                // (what of the room in front of the decoded blocks the buffers before them are)
                const auto there = [&](const size_t* n){ return (size_t)gpurounds::frontThere({{n[0], n[1], n[2], n[3]}}, front); };
                const auto layInBlock = [&](PartBufs &v, const CUdeviceptr from, const size_t* n, const size_t before){
                    layOut(v, from, n, 4, LentOrder);
                    v.p[1] -= before;
                    v.b[1] += before;
                };
                const size_t before = there(blockNeed);
                blockNeed[1] -= before;
                q.lentNeed = lentBytes(blockNeed, 4);
                // (two parts at once: what one at a time needs, as if there were no room for two)
                if(!dry) lent.want(pair.slot[0] ? ~uint64_t(0) : q.id, q.lentNeed, !partCap);
                // (one part at a time, for want of memory: at ease this one and the one before it would be in flight, and a block for both is what its caller is told of)
                if(inSlots && !dry){
                    // (part by part: one that is tried again is not beside itself)
                    if(pi != atPart){
                        beforeNeed = thisNeed;
                        atPart = pi;
                    }
                    thisNeed = partCap || halves ? 0 : q.lentNeed;
                    if(beforeNeed && thisNeed) lent.needed = std::max<uint64_t>(lent.needed, beforeNeed+thisNeed+8192);
                }
                PartBufs &v = q.bufs;
                auto slotView = [&](){
                    const CUdeviceptr p[4] = {slot.comp, slot.dec, slot.work, slot.temp};
                    const size_t b[4] = {slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes};
                    for(int k = 0; k < 4; k++){ v.p[k] = p[k]; v.b[k] = b[k]; }
                    v.from = 0;
                };
                CUdeviceptr at = 0;
                if(scratch && !byItself && cf) growComp(a, cf, slot, total, stored, cx->copyStream, laterDev, tight, cx);
                if(inBlock){
                    // (as the offer was reckoned)
                    size_t need[4] = {(size_t)roundNeed[0], (size_t)roundNeed[1], (size_t)roundNeed[2], (size_t)roundNeed[3]};
                    pair.larger += q.early && q.earlyTop && total > q.earlyRoom;
                    bool last = q.early && q.earlyTop && nRounds == 1 && total <= q.earlyRoom;
                    if(last){
                        need[0] = q.earlyRoom;
                        at = lent.take(q.id, lentBytes(need, 4));
                        last = at != 0;
                        if(!last) need[0] = (size_t)roundNeed[0];
                    }
                    if(!at) at = lent.take(q.id, laidOut(roundNeed));
                    // (larger than told beside the part in front: once that has ended)
                    if(!at && pending.size() > 1){ endFront(); at = lent.take(q.id, laidOut(roundNeed)); }
                    if(!at) throw Fail(CPPZARR_GPU_ERROR_PREFIX "A part of the read does not fit the GPU memory lent to it");
                    end.borrowed = true;
                    const std::string over = beyond(roundNeed);
                    if(!over.empty()){
                        // (its first part: the memory goes back unused, and the read goes on as one that was lent nothing)
                        borrow.reason = GpuZarrScratch::TooSmall;
                        borrow.ended = sizesFail();
                        throw Fail(CPPZARR_GPU_ERROR_PREFIX "A part of the read does not lie in the buffers reckoned for it in lent memory: "+over);
                    }
                    // (a part at the block's end has nothing of its own in front of its decoded blocks but its pointers: it keeps the whole room there)
                    if(last) layOut(v, at, need, 4, BytesLast);
                    else{
                        const size_t inIt = there(need);
                        need[1] -= inIt;
                        layInBlock(v, at, need, inIt);
                    }
                    if(nRounds > 1 || v.p[0] != q.early) q.early = 0;
                    startReady(a, *cx, grow);
                }
                else if(scratch) at = lent.take(q.id, q.lentNeed);
                if(at && !inBlock){
                    const std::string over = beyond({{cf ? total : blockNeed[0], blockNeed[1]+before, blockNeed[2], blockNeed[3]}});
                    if(!over.empty() && sizesFail()) throw Fail(CPPZARR_GPU_ERROR_PREFIX "A part of the read does not lie in the buffers reckoned for it in lent memory: "+over);
                    // (as where the block has no room for the part)
                    if(!over.empty()){ lent.leave(q.id); at = 0; }
                }
                if(inBlock){}
                else if(at){
                    end.borrowed = true;
                    layInBlock(v, at, blockNeed, before);
                    if(cf){ v.p[0] = slot.comp; v.b[0] = slot.compBytes; }
                    startReady(a, *cx, grow);
                }
                // (in a context marked "cannot tell", which frees nothing, a call lent no room uses and grows the slot's own
                // buffers as with keep: buffers of its own would stay in the context's list for the context's life, call after call)
                else if(!lending || inSlots || cx->cannotTell.load()){
                    const gpuaskwhen::Clock::Stop stop(clock, gpuaskwhen::Clock::Buffers);
                    if(inSlots && std::find(usedSlots.begin(), usedSlots.end(), &slot) == usedSlots.end()) usedSlots.push_back(&slot);
                    {
                        const gpurounds::Four need = roundNeed[0] ? roundNeed : gpurounds::Four{{total, decB, workB, tempBytes}};
                        size_t i = 0;
                        while(i < askedOf.size() && askedOf[i].first != &slot) i++;
                        if(i == askedOf.size()) askedOf.push_back({&slot, need});
                        for(int k = 0; k < 4; k++) askedOf[i].second[k] = std::max(askedOf[i].second[k], need[k]);
                    }
                    if(!spent) spentIn = q.id;
                    ownSlot = true;
                    if(roundNeed[0]) reservePart(a, cf, *cx, slot, roundNeed[0], 0, roundNeed[1], roundNeed[2], roundNeed[3], tight, laterDev, laterHost, freedIdle, grow);
                    // (a large part's stored bytes with a 32nd more, as parts of one read differ by little: a buffer that lasts)
                    else reservePart(a, cf, *cx, slot, total+(large && total > slot.compBytes ? total/32 : 0), cf ? stored : 0, decB, workB, tempBytes, tight, laterDev, laterHost, freedIdle, grow, wantedRoom(), &left, large || (tooLarge && !tight));
                    if(!roundNeed[0] && partSize.chunks) slot.served.add(partSize, SlotHolds(slot).bytes);
                    slot.large = slot.large || (large && pi >= largeFrom);
                    // (a part as ever: smaller parts would have grown theirs for it too)
                    if(roundsSlot != &slot && slot.asIf[0]){
                        const uint64_t need[4] = {total, decB, workB, tempBytes};
                        for(int k = 0; k < 4; k++) if(need[k]) slot.asIf[k] = std::max(slot.asIf[k], tight ? need[k] : std::max(need[k], gpurounds::Page/2));
                    }
                    slotView();
                }
                else if(total <= slot.compBytes && decB <= slot.decBytes && workB <= slot.workBytes && tempBytes <= slot.tempBytes){
                    slotView();
                    startReady(a, *cx, grow);
                }
                else{
                    // (buffers of the read's own, by its slot: kept for its later parts, freed at its end)
                    PartBufs &m = mineOf(&slot);
                    CUdeviceptr* const p[4] = {&m.p[0], &m.p[1], &m.p[2], &m.p[3]};
                    size_t* const h[4] = {&m.b[0], &m.b[1], &m.b[2], &m.b[3]};
                    const size_t o = cf ? 1 : 0;
                    reserveDevice(a, *cx, p+o, h+o, lendNeed+o, 4-o, tight, laterDev, laterHost, freedIdle, grow);
                    v = m;
                    if(cf){ v.p[0] = slot.comp; v.b[0] = slot.compBytes; }
                }
                growEnd(*cx, grow);
                // (chunks named zstd or gzip that hold something else, such as blosc's raw ones: more than a 16th of the part's stored bytes, and the parts after it go as ever)
                uint64_t theirs = 0;
                if(mayLarge && !pi) for(const Stream &st : streams) if(gzips ? st.codec == Gzip || st.codec == Deflate : st.codec == Zstd) theirs += st.bytes;
                const bool mostly = theirs >= partSize.stored-partSize.stored/16;
                if(mayLarge && !pi && !mostly && !fromHost){
                    looked = true;
                    if(large){
                        large = false;
                        partBytes = smallBytes;
                        if(parts.size() > 1) replan(1);
                    }
                }
                if(first && ownSlot && mostly && !tight && !fromHost && !dry && !borrow.asked && !partCap && !tried && !roundNeed[0] && parts.size() > 1){
                    // (the parts after it, planned large)
                    const std::vector<std::pair<size_t, size_t>> asEver = parts;
                    partBytes = largeBytes;
                    replan(1);
                    large = parts.size() > 2 && parts.size() < asEver.size() &&
                            roomForLarge(std::vector<std::pair<size_t, size_t>>(parts.begin()+1, parts.end()), left, start);
                    largeFrom = 1;
                    if(!large){
                        parts = asEver;
                        partBytes = smallBytes;
                    }
                }
            }
            catch(const NoGpuMemory &e){
                startGuard.release();
                // (in lent memory: the read is made once more without it)
                if(inBlock){
                    borrow.reason = GpuZarrScratch::NoRoom;
                    throw Fail(CPPZARR_GPU_ERROR_PREFIX "Not enough GPU memory beside what the read was lent");
                }
                if(large){
                    smaller();
                    continue;
                }
                if(!e.setup) end.look(true, gpurounds::held({{total, decB, workB, tempBytes}})+e.extra, e.freeB);
                // (refused whole where it seemed to fit, by less than a page: planned again, whole in new buffers or in rounds)
                if(tried && !e.setup && !e.area && !e.extra){
                    std::unique_ptr<Refused> met(new Refused{e, tried, asked});
                    noRounds = false;
                    roundNeed = gpurounds::Four{};
                    stats.rounds--;
                    if(plan()) continue;
                    if(inBlock){ refusal = std::move(met); borrow.refused = true; }
                    stats.rounds += ends.size();
                    if(!noRounds){
                        stats.streams -= streams.size();
                        for(auto &v : q.streamChunk) v.clear();
                        goto layOutPart;
                    }
                }
                // (rounds refused after all: smaller parts)
                noRounds = true;
                {
                    // (its files are read: where it goes to the CPU after all, from where they are)
                    std::vector<std::pair<uint64_t, uint64_t>> placed(nc);
                    for(size_t i = 0; i < nc; i++) placed[i] = {P.chunks[c0+i].at, P.chunks[c0+i].bytes};
                    const bool inHost = cf == nullptr;
                    try{ again(e, decNeed); }
                    catch(const std::exception&){
                        // (the read would have failed without the lent memory, and leaves no buffers then)
                        if(!dry || !noMemory) throw;
                        noMemory = false;
                        if(!keepsBuffers(*cx)) for(auto &x : pending) if(x.slot) dropDevice(*x.slot, laterDev);
                        break;
                    }
                    if(dry) continue;
                    if(fromHost && inHost && pending.back().slot == &slot){
                        for(size_t i = 0; i < nc; i++){ P.chunks[c0+i].at = placed[i].first; P.chunks[c0+i].bytes = placed[i].second; }
                        stats = statsRead;
                        stats.host += now()-h0;
                        toCpu(pi, c0+nc, stored, slot.hostBytes, &asWas);
                    }
                }
                continue;
            }
            // (a decompressor to start here, and the lock that needs not had within the read's time limit: this read does without
            // the decompressors that have not started; the context keeps no mark of it, and the next call tries again)
            catch(const StartBusy &e){
                if(inBlock) throw Fail(e.what());
                if(dry) break;
                toHost(e.what(), [](const int st){ return st != NvStarted; });
                continue;
            }
            // (a decompressor whose start failed in another call, while this one waited for it at the guard or after this
            // read planned its chunks for the GPU: on the host. Relaxed loads while the part's decompressors have started)
            bool unstarted = false;
            for(int k = 0; k < NCodecs; k++) unstarted = unstarted || (decNeed[k] && cx->nvDec[k].load(std::memory_order_relaxed) != NvStarted);
            if(unstarted && dry) break;
            if(unstarted){
                const int cannot = nvCannotNow(*cx, decNeed, -1);
                if(cannot >= 0){
                    // (not under the growth lock)
                    startGuard.release();
                    kernelDone();
                    toHost(nvCannotStartWhy(nvPartName(cannot, true)), [](const int st){ return st == NvCannotStart; });
                    continue;
                }
            }
            // zstd frames near the start or the end of the part's decode buffer whose headers allow more than their place holds are followed
            // first; a chunk with one that does not come out at its size, or has an offset back before its own start, is decoded on the CPU, and the
            // part laid out again without it
            // (the buffer as it is, with the room around it, from its start in every round)
            const cppzarr_gpuroom::Room r = rooms().of(q.bufs.p[1], cx);
            q.roomy = r.behind > 0;
            if(!dry && decNeed[Zstd]){
                std::vector<const Stream*> look;
                uint64_t spared = 0, front = 0, behind = 0;
                // (memory lent, or buffers of the read's own: never with room, so what is followed there does not count towards one)
                const bool own = q.bufs.p[1] == slot.dec;
                const uint64_t holds = own ? (uint64_t)slot.compBytes+slot.decBytes+slot.workBytes+slot.tempBytes : 0;
                for(const Stream &st : streams){
                    if(st.codec != Zstd || st.allows.staysIn(r.front+decAt[st.block]+st.outOffset, r.front+q.bufs.b[1]+r.behind)) continue;
                    look.push_back(&st);
                    if(!tight && own && roomHelps(st, q.bufs.b[1], holds, front, behind)) spared += st.allows.followNs();
                }
                std::vector<uint8_t> bad(look.size(), 0);
                // (each thread follows two at once, but for the last ones, one for each thread)
                std::atomic<int64_t> next{0};
                const int64_t count = (int64_t)look.size(), workers = std::min<int64_t>(count, std::max<int64_t>(1, threads));
                err = pool().run(workers, threads, [&](int64_t){
                    // (large: neither on the stack nor kept for each thread)
                    const std::unique_ptr<cppzarr_zstdcheck::FollowTables> tables(new cppzarr_zstdcheck::FollowTables);
                    cppzarr_zstdcheck::followSome([&](cppzarr_zstdcheck::FrameAt &a, const bool second) -> int64_t {
                        if(second && count-next.load(std::memory_order_relaxed) < workers) return -1;
                        const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if(i >= count) return -1;
                        a = cppzarr_zstdcheck::FrameAt{q.host+look[i]->at, look[i]->bytes, look[i]->outBytes, 0};
                        return i;
                    }, [&](const int64_t i, const bool ok, const cppzarr_zstdcheck::Followed &){ bad[i] = !ok; }, *tables);
                });
                if(!err.empty()) throw Fail(err);
                cx->followedNs += followedIn(spared, look.size(), threads);
                bool some = false;
                // (into lent memory, or where the read failed in it and is made again: the trees that the look at the headers left)
                std::vector<const Stream*> trees;
                if(q.bufs.from == 1 || borrow.over) for(const Stream &st : streams) if(st.unread) trees.push_back(&st);
                std::vector<uint8_t> refused(trees.size(), 0);
                if(!trees.empty()) err = pool().run((int64_t)trees.size(), threads, [&](const int64_t i){ refused[i] = !zstdTreesOk(q.host+trees[i]->at); });
                if(!err.empty()) throw Fail(err);
                for(size_t i = 0; i < trees.size(); i++) if(refused[i]) P.chunks[c0+blocks[trees[i]->block].chunk].host = some = true;
                for(size_t i = 0; i < look.size(); i++) if(bad[i]) P.chunks[c0+blocks[look[i]->block].chunk].host = some = true;
                if(some){
                    // (not under the growth lock)
                    startGuard.release();
                    kernelDone();
                    lent.give(pending.back().id);
                    for(size_t i = 0; i < nc; i++){
                        P.chunks[c0+i].at = asWas[i].first;
                        P.chunks[c0+i].bytes = asWas[i].second;
                    }
                    stats = statsWas;
                    continue;
                }
            }
            // (after a wait for its turn: its frees made and its part tried again, the gate let down)
            turn.lowerGate();
            if(dry){
                // (its buffers are there, and nothing uses them. Its end is that of growBegin's kernel; no decompression to check)
                for(auto &v : q.streamChunk) v.clear();
                q.guarded = false;
                ck(a, a->cuEventCreate(&q.done, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
                ck(a, a->cuEventRecord(q.done, s), "cuEventRecord");
                pi++;
                continue;
            }
            // (from here on the read's work may use what it was lent, if its stored bytes did not go there early)
            if(inBlock) borrow.touched = true;
            queued = true;
            // (in rounds the buffer of the stored bytes starts with the tables, which go up once, before the first round's bytes and apart
            // from them, and the streams' pointers and results; tabs: where the tables would start if the whole staging buffer were on the GPU)
            const uint64_t tabAt = al16(dataEnd);
            const CUdeviceptr comp = q.bufs.p[0], tabs = nRounds > 1 ? comp-tabAt : comp, dec = q.bufs.p[1], work = nRounds > 1 ? comp+al16(total-tabAt) : q.bufs.p[2];
            const CUdeviceptr checks = work+perCodec*NCodecs;
            if(prof) for(CUevent &e : q.ev) if(!e) ck(a, a->cuEventCreate(&e, 0), "cuEventCreate");
            // (from here on the part's own work is queued: before, an error has only allocated)
            ownWork = true;
            if(prof && !q.early) a->cuEventRecord(q.ev[0], s);
            const uint64_t onGpu = cf || q.early ? stored : 0;
            // (a round's stored bytes, over the ones of the round before it, which are placed by then: one stream)
            auto upload = [&](const size_t rd){
                const Chunk &from = P.chunks[c0+(rd ? ends[rd-1] : 0)], &to = P.chunks[c0+ends[rd]-1];
                const uint64_t at = from.at/16*16;
                ck(a, a->cuMemcpyHtoDAsync(comp+shift[rd]+at, q.host+at, to.at+to.bytes-at, s), "cuMemcpyHtoDAsync");
            };
            auto copyRaw = [&](const size_t rd){
                for(const auto &cpy : copies) if(cpy.round == rd) ck(a, a->cuMemcpyDtoDAsync(dec+cpy.to, comp+cpy.from, cpy.bytes, s), "cuMemcpyDtoDAsync");
            };
            // (nvCOMP's own memory of a round, taken once the round's stored bytes are on their way)
            auto roundTemp = [&](const size_t){ return std::make_pair(q.bufs.p[3], q.bufs.b[3]); };
            if(nRounds > 1){
                ck(a, a->cuMemcpyHtoDAsync(comp, q.host+tabAt, total-tabAt, s), "cuMemcpyHtoDAsync");
                upload(0);
            }
            else if(total > onGpu && !fromHost) ck(a, a->cuMemcpyHtoDAsync(comp+onGpu, q.host+onGpu, total-onGpu, s), "cuMemcpyHtoDAsync");
            // (every copy out of the pinned memory is queued: see pairPart)
            auto sent = [&](const size_t rd){
                if(!pair.on || rd+1 != nRounds) return;
                if(!q.up) ck(a, a->cuEventCreate(&q.up, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
                ck(a, a->cuEventRecord(q.up, s), "cuEventRecord");
            };
            sent(0);
            copyRaw(0);
            if(prof) a->cuEventRecord(q.ev[1], s);
            if(!fromHost) fillMemory(a, *cx, grow, checks, 0, 16*NCodecs+16);
            // (the guards: each round's set with its first codec's pointers, and compared after its last one's streams)
            CUdeviceptr ghit = checks+16*NCodecs;
            const uint64_t* const gp = guardPattern();
            auto groupsFor = [](const uint64_t n){ return (unsigned)std::min<uint64_t>((n+255)/256, 1024); };
            auto compareGuards = [&](CUdeviceptr gat, uint64_t gn){
                if(!gn) return;
                CUdeviceptr none = 0;
                uint64_t n0 = 0;
                void* cargs[] = {&none, &none, &none, &n0, &none, (void*)&dec, &gat, &gn, &ghit, (void*)&gp[0], (void*)&gp[1], (void*)&gp[2], (void*)&gp[3]};
                launchKernel(a, *cx, grow, cx->check, groupsFor(gn), cargs, "cuLaunchKernel (check)");
            };
            // (the decoded sizes and statuses filled with NoStatus first: a stream nvCOMP says nothing about does not pass
            // for a good one with what an earlier part left there)
            for(int k = 0; k < NCodecs; k++){
                const uint64_t n = sin[k].size();
                if(!n) continue;
                const std::string kn = std::to_string(k);
                const CUdeviceptr got = work+perCodec*k+2*al16(8*nmax), st = got+al16(8*nmax);
                fillMemory(a, *cx, grow, got, 0xff, (st-got)+4*n);
                q.results[k] = {got, st, where["in"+kn], where["bytes"+kn], where[(roomy[k] ? "want" : "cap")+kn]};
            }
            const uint64_t batchesWas = end.batches;
            if(!streams.empty()) end.batches += nRounds;
            // (one round after the other: decompressed, checked after the last one, and placed)
            bool startFailed = false;
            for(size_t rd = 0; rd < nRounds && !startFailed; rd++){
            if(rd){
                upload(rd);
                sent(rd);
                copyRaw(rd);
            }
            const std::pair<CUdeviceptr, size_t> tempAt = roundTemp(rd);
            CUdeviceptr gat = tabs+where["guard"]+8*guardFrom[rd];
            uint64_t gn = q.guarded ? guardFrom[rd+1]-guardFrom[rd] : 0, gset = gn;
            try{
                for(int k = 0; k < NCodecs; k++){
                    const uint64_t n0 = firstOf[rd][k], n = firstOf[rd+1][k]-n0;
                    if(!n) continue;
                    const std::string kn = std::to_string(k);
                    const CUdeviceptr inp = work+perCodec*k+8*n0, outp = inp+al16(8*nmax), got = outp+al16(8*nmax), st = work+perCodec*k+3*al16(8*nmax)+4*n0;
                    CUdeviceptr tin = tabs+where["in"+kn]+8*n0, tout = tabs+where["out"+kn]+8*n0;
                    CUdeviceptr pin = inp, pout = outp;
                    uint64_t nn = n;
                    void* rargs[] = {&tin, &tout, &pin, &pout, (void*)&comp, (void*)&dec, &nn, &gat, &gset, (void*)&gp[0], (void*)&gp[1], (void*)&gp[2], (void*)&gp[3]};
                    launchKernel(a, *cx, grow, cx->resolve, groupsFor(std::max(n, gset)), rargs, "cuLaunchKernel (resolve)");
                    gset = 0;
                    NvcompOpts o{};
                    auto decompress = [&](){
                        return a->nv.decompressAsync[k]((const void* const*)(uintptr_t)inp, (const size_t*)(uintptr_t)(tabs+where["bytes"+kn]+8*n0),
                                                        (const size_t*)(uintptr_t)(tabs+where["cap"+kn]+8*n0), (size_t*)(uintptr_t)got, n,
                                                        (void*)(uintptr_t)tempAt.first, tempAt.second, (void* const*)(uintptr_t)outp, o,
                                                        (int*)(uintptr_t)st, s);
                    };
                    // (a context's first decompression with codec k is nvCOMP's start there: a CUDA error of it is tried once
                    // more (it queued nothing), and a second one kept, see nvStartRetry; so is one right after another start
                    // failed in the process, and one where the kernels' memory was lost, see nvCallAgain)
                    int dr = decompress();
                    if(nvCallAgain(a, *cx, grow, cx->nvDec[k], dr, nvPartName(k, true))){
                        dr = decompress();
                        nvStartRetry(a, cx->nvDec[k], dr, true, nvPartName(k, true), nvPartner(*cx, k, true));
                    }
                    if(dr) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP could not start decompressing (status "+std::to_string(dr)+", "+a->nvcompPath+")"+
                                      nvcompCannotRunHint(dr, "decompress"));
                }
                // (the decompressions' results, every round's, looked at once, after the last one, and its guards with them; another round's by themselves)
                uint64_t gcmp = gset ? 0 : gn;
                if(rd+1 < nRounds){ compareGuards(gat, gcmp); gcmp = 0; }
                for(int k = 0; k < NCodecs && rd+1 == nRounds; k++){
                    uint64_t nn = sin[k].size();
                    if(!nn) continue;
                    CUdeviceptr pgot = work+perCodec*k+2*al16(8*nmax), pst = pgot+al16(8*nmax), pwant = tabs+where[(roomy[k] ? "want" : "cap")+std::to_string(k)], pck = checks+16*k;
                    // (the first bad stream's index starts as the largest: atomicMin lowers it)
                    fillMemory(a, *cx, grow, pck+8, 0xff, 8);
                    void* cargs[] = {&pst, &pgot, &pwant, &nn, &pck, (void*)&dec, &gat, &gcmp, &ghit, (void*)&gp[0], (void*)&gp[1], (void*)&gp[2], (void*)&gp[3]};
                    launchKernel(a, *cx, grow, cx->check, groupsFor(std::max(nn, gcmp)), cargs, "cuLaunchKernel (check)");
                    gcmp = 0;
                }
            }
            // (a decompressor that could not start here after all, and does not again: nothing of the part has written into
            // out yet, and once its work queued so far has ended (uploads, tables, streams of other codecs into its own
            // buffers) it is planned again with that codec on the host, as in a read that starts after this. With
            // CPPZARR_GPU_STRICT the read fails with the start's error)
            catch(const NvStartFailed&){
                startGone(a, *cx, grow);
                if(strict) throw;
                lostWhy = waitForStreams(a, &s, 1, timeout, "read", callerDone, true, nullptr, &spent);
                if(!lostWhy.empty()) throw Fail(lostWhy);
                for(CUevent &e : q.ev) if(e){ a->cuEventDestroy(e); e = nullptr; }
                toHost(nvCannotStartWhy(nvPartName(std::max(nvCannotNow(*cx, decNeed, -1), 0), true)), [](const int st){ return st == NvCannotStart; });
                startFailed = true;
                end.batches = batchesWas;
                break;
            }
            // (the part's decompressors have started)
            if(!rd) startGuard.release();
            if(prof && rd+1 == nRounds) a->cuEventRecord(q.ev[2], s);
            // place every block, group by group
            for(const auto &kv : groups){
                const uint64_t gi = kv.second, b0 = rowStart[rd*groups.size()+gi], b1 = rowStart[rd*groups.size()+gi+1];
                if(b1 == b0) continue;
                const uint64_t ts = std::get<0>(kv.first);
                const auto &inner = std::get<1>(kv.first);
                uint64_t ce = 1;
                for(auto v : inner) ce *= v;
                CUdeviceptr pbsrc = tabs+where["bsrc"]+8*b0, pbnel = tabs+where["bnel"]+4*b0, pbfirst = tabs+where["bfirst"]+8*b0;
                CUdeviceptr pbchunk = tabs+where["bchunk"]+4*b0, pbflags = tabs+where["bflags"]+b0, pcreg = tabs+where["creg"];
                CUdeviceptr pcorg = tabs+where["corg"], prout = tabs+where["rout"], prshape = tabs+where["rshape"];
                CUdeviceptr prstride = tabs+where["rstride"], pgdims = tabs+where["gdims"]+8*gi*ndim, pgaxes = tabs+where["gaxes"]+4*gi*ndim;
                CUdeviceptr phost = comp, pdec = dec;
                int nd = (int)ndim, tsv = (int)ts, sw = std::get<3>(kv.first), wd = std::get<4>(kv.first);
                void* args[] = {&pbsrc, &pbnel, &pbfirst, &pbchunk, &pbflags, &pcreg, &pcorg, &prout, &prshape, &prstride,
                                &pgdims, &pgaxes, &phost, &pdec, &nd, &tsv, &sw, &wd};
                const uint64_t nblk = b1-b0;
                if(nblk > 0x7fffffffULL) throw Fail(CPPZARR_GPU_ERROR_PREFIX "Too many chunk blocks for one GPU read: read fewer regions at a time");
                const auto place = [&](){ launchKernel(a, *cx, grow, ce < 0xffffffffULL ? cx->scatter32 : cx->scatter64, (unsigned)nblk, args, "cuLaunchKernel (scatter)"); };
                try{ place(); }
                catch(const NoGpuMemory&){
                    // (the driver dropped the kernels' memory meanwhile, for a request of the program's, and it has no room beside what is still held)
                    if(dropsAfter < 0) throw;
                    letGo();
                    place();
                }
            }
            // (in a read of several parts in lent memory the check is made twice: once more when the part's blocks are placed)
            if(q.bufs.from == 1 && parts.size() > 1 && !gset) compareGuards(gat, gn);
            }
            if(startFailed) continue;
            if(!fromHost) ck(a, a->cuMemcpyDtoHAsync(q.small, checks, 16*NCodecs+16, s), "cuMemcpyDtoHAsync");
            if(prof) a->cuEventRecord(q.ev[3], s);
            ck(a, a->cuEventCreate(&q.done, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            ck(a, a->cuEventRecord(q.done, s), "cuEventRecord");
            q.decBytes = decB;
            q.firstChunk = c0;
            q.inFile = std::move(asWas);
            stats.host += now()-h0;
            for(size_t i = 0; i < nc && inBlock; i++) onceRead[c0+i] = {std::move(cb[i]), std::move(cs[i]), cw[i], onHost[i], P.chunks[c0+i].at, P.chunks[c0+i].bytes};
            pi++;
        }
        stats.parts = parts.size();
        if(borrow.through){
            stats = statsLent;
            // (the slot of a part that the dry pass did not end)
            if(!pending.empty() && !pending.back().done){
                std::lock_guard<std::mutex> g(cx->m);
                if(pending.back().slot) pending.back().slot->busy = false;
                pending.pop_back();
            }
        }
        // (a read with no chunks at all: only the fills, which the call also waits for)
        if(parts.empty() && !pending.empty()){
            ck(a, a->cuEventCreate(&pending.back().done, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            ck(a, a->cuEventRecord(pending.back().done, pending.back().slot->stream), "cuEventRecord");
        }
        while(!pending.empty()){
            finishPart(pending.front());
            pending.pop_front();
        }
        if(dropsAfter >= 0){
            if(lastSlot){
                std::lock_guard<std::mutex> g(cx->m);
                if(!lastSlot->busy && !lastSlot->lost && !lastSlot->dead) dropDevice(*lastSlot, laterDev);
            }
            timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true); });
        }
        if(tookSlot && parts.size() > 1) cx->oneByOne = tight;
        // (one short of memory at its first part already: none for large parts either)
        // (and one that met another call, if only for a moment, says nothing for the next ones)
        if(mayLarge){
            std::lock_guard<std::mutex> g(cx->m);
            if(ctxCall.joined(*cx)){
                cx->largeParts = Ctx::Refused;
                cx->largeSince = 0;
            }
            else if(!looked && cx->largeParts == Ctx::Undecided && !large) cx->largeParts = Ctx::Refused;
        }
        // Without nvCOMP its codecs' chunks were decoded into the slots' pinned buffers: once the read is done, a
        // slot's buffer is kept for the next call only when it is at most half of CPPZARR_KEEP_MB's cap
        // (keptBufferCap: two slots are in flight). (At the end, not after each part: the parts of the read reuse it.)
        // A buffer above it is taken from its slot only when it is freed now, by a read that ends alone (freeOrKeep's
        // more, under the context's lock), which takes those of every idle slot of the context: while other calls are
        // under way it stays in its slot for the next read, which a buffer taken and kept for later would leave to make
        // a new one, each read.
        // (and the buffers the read made for itself alone)
        dropMine(nullptr);
        // What a read short of GPU memory that went well leaves for the next ones: how long the program's work went on after it began, the time
        // it took, and, where the forecast was asked, what it says of that (one in lent memory once that is back: gpuReadZarr). Returns the profile's words
        auto tellAfter = [&]() -> std::string {
            using namespace gpuaskwhen;
            if(!ask.isShort && !tight && !borrow.asked) return "";
            const CallerWork wall = CallerWork::of(msBetween(began, callerSeen.busy), msBetween(began, callerSeen.ended));
            // (where its end is not known closely, but it outlasted the question: until when it was seen. Else no read would ever ask beside work
            // that always ends while the host is busy)
            if(callerSeen.over && (wall.exact || ask.busyThen)) noteBusy(cx->busyTimes, wall.ms);
            if(borrow.through) return "";
            // (borrowforecast.h takes a wait for room on the GPU for the own way's time. Not here: it lasts as long as the other calls' reads, up to 30 s, and would be learnt as what this one takes. It never
            // concerns a loan: a read that waited before the question isn't asked about, and one in lent memory waits for no turn. What went without is compared again instead)
            borrow.waited = gateWaited > 0 || turn.waits.turn > 0 || turn.waits.lock > 0;
            // (on the CPU after all: by its last try, or for want of nvCOMP)
            borrow.otherwise = (noRounds && ask.read.own == Own::Rounds) || (stats.rounds > stats.parts && ask.read.own == Own::SmallerParts) || (fromHost || hostRoute || onHostNow) != (ask.read.own == Own::Cpu);
            return tellAsked(borrow, lender);
        };
        // (after rounds: no more held than by smaller parts, the later parts' too)
        if(roundsSlot || (((borrow.onHost && !keepsBuffers(*cx)) || (hadRounds && ladder)) && lastSlot)){
            std::lock_guard<std::mutex> g(cx->m);
            Slot &r = roundsSlot ? *roundsSlot : *lastSlot;
            if(!r.busy && !r.lost && !r.dead && (!ladder || !ladder->allows({r.compBytes, r.decBytes, r.workBytes, r.tempBytes}))) dropDevice(r, laterDev);
        }
        // (such a read failed once, and left nothing: the first two of them leave nothing either, their program may still be making buffers of its own)
        if((past || (hadRounds && ladder && ladder->beyond())) && lastSlot && cx->pastSmallest.fetch_add(1) < 2){
            std::lock_guard<std::mutex> g(cx->m);
            if(!lastSlot->busy && !lastSlot->lost && !lastSlot->dead) dropDevice(*lastSlot, laterDev);
        }
        // (after rounds all parts have gone through one slot, which holds the most that any needs: the next read that goes through
        // two leaves in each what its own parts need, as smaller parts would)
        const char* const roundsSet = std::getenv("CPPZARR_GPU_ROUNDS");
        if(tookSlot && !lending && (!roundsSet || std::atoi(roundsSet)) && freesNow(a, *cx)){
            std::lock_guard<std::mutex> g(cx->m);
            for(auto &q : cx->slots){
                Slot &r = *q;
                if(r.busy || r.lost || r.dead) continue;
                const gpurounds::Four have{{r.compBytes, r.decBytes, r.workBytes, r.tempBytes}};
                if(tight && oneSlot) r.single = gpurounds::held(have) > 0;
                if(tight || !r.single || askedOf.size() < 2) continue;
                r.single = false;
                gpurounds::Four need{};
                for(const auto &w : askedOf) if(w.first == &r) need = w.second;
                if(gpurounds::held(have) > gpurounds::held(need)+2*gpurounds::Page) dropLarger(r, need.data(), gpurounds::Page, laterDev);
            }
        }
        if(inSlots){
            std::lock_guard<std::mutex> g(cx->m);
            letGoSlots();
        }
        // (short of memory: no room behind the decoded blocks is kept. Such a buffer goes, and one without room takes its place, as such a read left it: before the
        // call is counted out, so that a call that waits for its turn does not see that memory as free)
        if(tookSlot && (ask.isShort || tight) && rooms().buffers() && freesNow(a, *cx)){
            struct Plain { Slot* slot; size_t bytes; CUdeviceptr p; };
            std::vector<Plain> plain;
            {
                std::lock_guard<std::mutex> g(cx->m);
                for(auto &s : cx->slots){
                    if(s->busy || s->lost || s->dead || !rooms().of(s->dec, cx).behind) continue;
                    roomForOne(laterDev);
                    plain.push_back({s.get(), s->decBytes, 0});
                    laterDev.push_back((uint64_t)s->dec);
                    s->dec = 0;
                    s->decBytes = 0;
                }
            }
            if(!plain.empty() && timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, false, nullptr, true); })){
                // (before they are made: none is lost for want of host memory)
                laterDev.reserve(laterDev.size()+plain.size());
                {
                    std::unique_lock<std::mutex> grows(cx->growM, std::try_to_lock);
                    for(Plain &s : plain) if(!grows.owns_lock() || a->cuMemAlloc(&s.p, s.bytes)) s.p = 0;
                }
                std::lock_guard<std::mutex> g(cx->m);
                for(const Plain &s : plain){
                    if(!s.p) continue;
                    if(s.slot->busy || s.slot->dec) laterDev.push_back((uint64_t)s.p);
                    else{
                        s.slot->dec = s.p;
                        s.slot->decBytes = s.bytes;
                    }
                }
            }
        }
        if(tookSlot) timed([&](){ return freeOrKeep(a, *cx, laterDev, laterHost, hostRoute || onHostNow || (nvAsked && !nvHave) ? trimSlots : nullptr, cx, false, &ctxCall); });
        const std::string told = tellAfter();
        report();
        if(prof){
            uint64_t outBytes = 0;
            for(const auto &r : P.regions){
                uint64_t n = r.outTs;
                for(auto v : r.rshape) n *= v;
                outBytes += n;
            }
            // (the GPU buffers the context's read slots hold after it: stored bytes and tables, decoded blocks, nvCOMP's own)
            double held[3] = {0, 0, 0};
            size_t around = 0;
            if(cx){
                std::lock_guard<std::mutex> g(cx->m);
                for(const auto &sl : cx->slots){
                    held[0] += (double)(sl->compBytes+sl->workBytes);
                    held[1] += (double)sl->decBytes;
                    around = std::max(around, rooms().of(sl->dec, cx).behind);
                    held[2] += (double)sl->tempBytes;
                }
            }
            std::vector<char> text(2048);
            std::snprintf(text.data(), text.size(), "cppzarr GPU read: %zu regions, %zu chunks (%llu decoded on the host), %llu streams in %zu parts, %.1f MB "
                    "read, %.1f MB out | find %.1f ms, then reading %.1f ms%s and setting up %.1f ms | on the GPU: copy %.1f, decompress "
                    "%.1f, place %.1f ms | done at %.1f ms | GPU buffers kept: %.0f MiB (stored %.0f, decoded %.0f, nvCOMP's %.0f)%s%s%s%s%s",
                    P.regions.size(), P.chunks.size(), (unsigned long long)stats.onHost,
                    (unsigned long long)stats.streams, stats.parts, stats.stored/1e6, outBytes/1e6, stats.find, stats.read,
                    stats.gds == 2 ? " (GPUDirect Storage)" : stats.gds == 1 ? " (cuFile, compatibility mode)" : "",
                    stats.host-stats.read, stats.gpu[0], stats.gpu[1], stats.gpu[2], now(),
                    (held[0]+held[1]+held[2])/1048576.0, held[0]/1048576.0, held[1]/1048576.0, held[2]/1048576.0,
                    around ? (" | room behind the decoded blocks: "+std::to_string(around >> 20)+" MiB").c_str() : "",
                    borrow.through ? " | short of GPU memory: in idle memory of the program's" :
                    fromHost ? (" | short of GPU memory: decompressed on the CPU, placed from pinned host memory ("+
                                (cpuAtWait < 0 ? "no wait" : std::to_string(cpuAtWait)+" bytes decompressed at its first wait")+")").c_str() :
                    tight ? " | short of GPU memory: one part at a time, in smaller parts where needed" : "",
                    stats.rounds > stats.parts ? (" | "+std::to_string(stats.rounds)+" rounds (all but the first one's copy and the last one's placing under decompress)").c_str() : "",
                    nvAsked && !nvHave ? " | no nvCOMP: its codecs' chunks decoded on the host" :
                    startShort ? " | nvCOMP's start short of GPU memory: its codecs' chunks decoded on the host" : "",
                    (borrow.through ? lentSays : lentProfile(scratch, lent, ownMade)+told).c_str());
            // (one in lent memory says so once that is back)
            if(borrow.through) borrow.line = text.data();
            else fprintf(stderr, "%s\n", text.data());
            if(gateWaited > 0) fprintf(stderr, "cppzarr GPU read: waited %.3f s at entry for a call short of GPU memory\n", gateWaited);
            if(turn.waits.turn > 0) fprintf(stderr, "cppzarr GPU read: short of GPU memory, waited %.3f s for other calls (%lld such waits on this GPU so far)\n",
                                            turn.waits.turn, (long long)cx->turnWaits.load());
        }
    }
    catch(const NoGpuMemory &e){
        // (GPU memory for something other than a part's buffers, which smaller parts do not help; or the kernels' own memory,
        // lost while the part's work was being queued: fail waits for what is queued, and the read keeps no GPU buffer)
        noMemory = true;
        end.look(true, e.need, e.setup && prof ? freeGpuMemory(a) : e.freeB);
        errString = noMemoryText(a, cx, "read", e, freedIdle, false, regionsIn.size() > 1, lending, lent.room(), asked);
        fail();
        errString = gpuCallError(errString, lostWhy);
        if(callerDone) a->cuEventDestroy(callerDone);
        if(fillsDone) a->cuEventDestroy(fillsDone);
        return 1;
    }
    catch(const std::exception &e){
        errString = e.what();
        fail();
        errString = gpuCallError(errString, lostWhy);
        if(callerDone) a->cuEventDestroy(callerDone);
        if(fillsDone) a->cuEventDestroy(fillsDone);
        return 1;
    }
    catch(const std::string &e){
        errString = e;
        fail();
        errString = gpuCallError(errString, lostWhy);
        if(callerDone) a->cuEventDestroy(callerDone);
        if(fillsDone) a->cuEventDestroy(fillsDone);
        return 1;
    }
#if defined(__GLIBCXX__)
    // (a thread cancelled (pthread_cancel) while in the call unwinds with this; swallowed, the process would abort)
    catch(abi::__forced_unwind &){
        throw;
    }
#endif
    catch(...){
        // (any other exception from the library's own code once work may be queued comes back as the read's error, saying so
        // if its work may still run; one raised inside this error handling itself would still escape)
        errString = "The GPU read failed with an unexpected error";
        fail();
        errString = gpuCallError(errString, lostWhy);
        if(callerDone) a->cuEventDestroy(callerDone);
        if(fillsDone) a->cuEventDestroy(fillsDone);
        return 1;
    }
    if(callerDone) a->cuEventDestroy(callerDone);
    if(fillsDone) a->cuEventDestroy(fillsDone);
    if(pushed){ CUcontext c; a->cuCtxPopCurrent(&c); }
    return 0;
}
