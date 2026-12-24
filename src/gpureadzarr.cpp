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
// needed, and the buffers the call made for itself alone
std::string lentProfile(const GpuZarrScratch* scratch, const Lent &lent, const uint64_t own){
    if(!scratch) return "";
    char t[200];
    std::snprintf(t, sizeof t, " | lent %.0f MiB%s: used %.0f, needed %.0f, made its own %.0f MiB", (double)lent.room()/1048576.0,
                  scratch->keep ? " (keep)" : "", (double)lent.used/1048576.0, (double)lent.needed/1048576.0, (double)own/1048576.0);
    return t;
}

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

// Pinned host memory of at least need bytes, keeping the first keep bytes (the buffer it outgrew goes to host)
void growHost(const Api* a, Slot &s, const size_t need, const size_t keep, std::vector<uint64_t> &host){
    growPinnedLater(a, s.host, s.hostBytes, need, keep, host, 64 << 20);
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
void reservePart(const Api* a, const Cufile* cf, Ctx &cx, Slot &slot, const size_t total, const size_t keep, const size_t dec,
                 const size_t work, const size_t temp, const bool tight, std::vector<uint64_t> &dev, std::vector<uint64_t> &host,
                 bool &freed, const GrowPlan &g){
    const size_t need[4] = {total, dec, work, temp};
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
    uint64_t spare = 0;
    const uint64_t least = checkGpuMemory(a, need, have, 4, tight, extra, &cx, &spare);
    growModule(a, cx, g, least, extra, spare);
    growComp(a, cf, slot, total, keep, cx.copyStream, dev, tight, &cx);
    growDeviceLater(a, slot.dec, slot.decBytes, dec, dev, tight, &cx);
    growDeviceLater(a, slot.work, slot.workBytes, work, dev, tight, &cx);
    if(temp) growDeviceLater(a, slot.temp, slot.tempBytes, temp, dev, tight, &cx);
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
        for(uint64_t i = 0; i < 5 && (at >> 3)+i < n; i++) w |= (uint64_t)p[(at >> 3)+i] << (8*i);
        return (uint32_t)((w >> (at & 7)) & ((uint64_t(1) << k)-1));
    }
    uint32_t get(const int k){ const uint32_t v = peek(k); at += (uint64_t)k; return v; }
};

// Whether bytes start a zstd FSE table description (RFC 8878 4.1.1) that zstd accepts: an
// accuracy log of at most maxLog, probabilities that add up, symbols up to maxSymbol; used, its
// bytes
bool fseTableOk(const uint8_t* p, const uint64_t n, const int maxLog, const int maxSymbol, uint64_t &used){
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
    return used <= n;
}

// What a zstd frame's blocks have set up for the blocks after them
struct ZstdFrameState { bool huffman = false, seqTables = false; };

// Whether a compressed zstd block (RFC 8878 3.1.1.3) is laid out as zstd decodes it: its literals
// section (the header, a Huffman tree description that zstd accepts, the streams' sizes and end
// marks) and its sequences section (their number, a mode and table description for each kind of
// symbol, the bitstream's end mark), within the block, and no more output than a block holds. weights: the tree's weights are
// decoded too, by zstd's rules (zstdcheck.h)
bool zstdBlockOk(const uint8_t* b, const uint64_t size, const uint64_t blockMax, const bool weights, ZstdFrameState &st){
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
                if(h == 0 || 1+(uint64_t)h > comp || !fseTableOk(l+1, h, 6, 255, used) || (weights && !cppzarr_zstdcheck::fseWeightsOk(l+1, h))) return false;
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
    if(nseq == 0) return s == end;
    // (every sequence makes at least 3 bytes)
    if(regen+3*nseq > blockMax) return false;
    if(s >= end || (*s & 3)) return false;
    const uint8_t modes = *s++;
    static const int maxLog[3] = {9, 8, 9}, maxSym[3] = {35, 31, 52};
    for(int k = 0; k < 3; k++){
        const int mode = (modes >> (6-2*k)) & 3;
        if(mode == 1){
            if(s >= end || *s > maxSym[k]) return false;
            s++;
        }
        else if(mode == 2){
            uint64_t used = 0;
            if(!fseTableOk(s, (uint64_t)(end-s), maxLog[k], maxSym[k], used)) return false;
            s += used;
        }
        else if(mode == 3 && !st.seqTables) return false;   // (repeats a table no block had)
    }
    st.seqTables = true;
    return s < end && end[-1] != 0;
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
// (room: for a frame that does not tell its size and whose blocks can hold more than `want`: what they can hold; unchanged else)
bool zstdFrameOk(const uint8_t* p, const uint64_t n, const uint64_t want, cppzarr_zstdwork::Work &work, const bool weights = false, uint64_t* const room = nullptr){
    if(n < 9 || rd32(p) != 0xFD2FB528u) return false;
    const uint8_t fhd = p[4];
    if(fhd & 0x08) return false;                               // (reserved)
    const int fcsFlag = fhd >> 6, single = (fhd >> 5) & 1, checksum = (fhd >> 2) & 1, did = fhd & 3;
    if(did) return false;                                      // (a dictionary)
    if(checksum) return false;                                 // (the content's: the host compares it, nvCOMP does not)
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
    while(true){
        if(q+3 > n) return false;
        const uint32_t h = (uint32_t)p[q] | ((uint32_t)p[q+1] << 8) | ((uint32_t)p[q+2] << 16);
        q += 3;
        const int last = h & 1, type = (h >> 1) & 3;
        const uint64_t size = h >> 3;
        if(type == 3) return false;                            // (reserved)
        if(type == 0){                                         // raw
            if(size > blockMax || q+size > n) return false;
            q += size; made += size; upTo += size;
        }
        else if(type == 1){                                    // one byte, repeated
            if(size > blockMax || q+1 > n) return false;
            q += 1; made += size; upTo += size;
        }
        else{                                                  // compressed
            if(size == 0 || size > blockMax || q+size > n || !zstdBlockOk(p+q, size, blockMax, weights, st)) return false;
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
    return cppzarr_zstdwork::addFrame(work, p, (size_t)n, want);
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
    // and the weights of zstd frames' Huffman trees are looked through first. zlib's streams, which end with a checksum that the host
    // compares and the GPU does not, and snappy's stay on the host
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
                else streams.push_back({blk, -1, at+p, sub, sub, off});
            }
            else{
                stored = false;
                if(codec == Deflate){
                    // (blosc's zlib streams: a zlib header, deflate data, an Adler-32)
                    if(csize <= 6 || (c[p+1] & 0x20)) return false;
                    streams.push_back({blk, Deflate, at+p+2, (uint64_t)csize-6, sub, off});
                }
                else{
                    if(codec == Zstd && !zstdFrameOk(c+p, (uint64_t)csize, sub, work, lookInside)) return false;
                    if(codec == LZ4 && lookInside && !lz4Fits(c+p, (uint64_t)csize, sub)) return false;
                    streams.push_back({blk, codec, at+p, (uint64_t)csize, sub, off});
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
        if(sl->busy || sl->lost || sl->dead || !sl->host || sl->hostBytes <= keptBufferCap()/2) continue;
        const uint64_t h = (uint64_t)(uintptr_t)sl->host;
        host.push_back(h);
        sl->host = nullptr;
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
    uint64_t lentNeed = 0;           // (their bytes laid out in lent memory)
    CUevent done = nullptr;
    CUevent ev[4] = {nullptr, nullptr, nullptr, nullptr};   // (for CPPZARR_GPU_PROFILE)
    uint64_t decBytes = 0;
    bool guarded = false;            // (guards were set in it: see GuardBytes)
    std::vector<uint32_t> streamChunk[NCodecs];
    // (for the streams nvCOMP fails on: the part's first chunk, its chunks' places in their files, and per codec its
    // streams' decoded sizes and statuses in the work buffer, and their tables in the staging buffer)
    size_t firstChunk = 0;
    std::vector<std::pair<uint64_t, uint64_t>> inFile;
    struct Results { CUdeviceptr got, status; uint64_t in, bytes, want; } results[NCodecs] = {};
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
        if(!f.open(*r.path) || !f.readAt(from+p.off, slot.host+place+p.off, need)) throw Fail("The file "+*r.path+" could not be read");
        onHost[i] = {place+p.off, need};
    });
    if(!err.empty()) throw Fail(err);
    for(const auto &h : onHost){
        if(h.second) ck(a, a->cuMemcpyHtoDAsync(slot.comp+h.first, slot.host+h.first, h.second, copyStream), "cuMemcpyHtoDAsync");
    }
    ck(a, a->cuMemcpyDtoHAsync(slot.host, slot.comp, stored, copyStream), "cuMemcpyDtoHAsync");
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

// The read itself (gpuReadZarr, below, around it): end, its context once known and how many slots it set aside
static uint8_t gpuReadZarrCall(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                               std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch, CallEnd &end);

uint8_t gpuReadZarr(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                    std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch){
    // (a read whose error says its work may still run but set no slot aside, or from which an exception escaped once its
    // context was known: its context marked "cannot tell", for setAsideOnDevice: the work it may have left is on no slot
    // the library can ask. A safety net: every part of a read takes a slot (takePart), and a wait with no slot's stream
    // waits for nothing and says nothing (waitForStreams), so no error the read builds itself is known to say its work
    // may still run with none set aside; what remains is an exception escaping the read's own error handling, and paths
    // not foreseen)
    CallEnd end;
    try{
        const uint8_t r = gpuReadZarrCall(regionsIn, cOrder, stream, threadsIn, errString, float16AsFloat32, scratch, end);
        if(r && end.cx && !end.setAside && saysWorkMayRun(errString)){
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
}

static uint8_t gpuReadZarrCall(std::vector<GpuRegion> &regionsIn, const bool cOrder, void* stream, const int threadsIn,
                               std::string &errString, const bool float16AsFloat32, GpuZarrScratch* scratch, CallEnd &end){
    if(scratch){ scratch->needed = 0; scratch->used = 0; scratch->least = 0; scratch->startShort = false; scratch->tight = false; }
    std::string why;
    const Api* a = api(&why);
    if(!a){
        errString = gpuText("GPU reads are not available: "+why);
        return 1;
    }
    if(regionsIn.empty()) return 0;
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
    double timeout = 30.0, timeoutDflt = 30.0;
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
    // A read that the GPU lacks the memory for goes on "tight" (see the parts, below). noMemory: it failed for want of
    // GPU memory, and gives back its slots' GPU buffers as it ends; freedIdle: whether the library's idle buffers were
    // freed for it the last time it made room; turn: its waits for the other calls under way (after pending in
    // this scope, so that it ends before the call stops counting as under way)
    bool tight = false, noMemory = false, freedIdle = false, waited = false;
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
    const bool lending = scratch && !scratch->keep;
    // (asked: a call that passed lent memory, keep or not, and may be asked or answered as one for nvCOMP's start or a
    // setup: not one whose caller says its allocators cache nothing, which is treated there as a call with no scratch
    // (GpuZarrScratch's item 10); lending still decides the block and its layout. startShortCpu: chunks decoded on
    // the CPU for want of nvCOMP's start, within the short second too (the scratch's startShort, item 11))
    const bool asked = scratch && !scratch->nothingCached;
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
    auto report = [&](){
        if(!scratch) return;
        scratch->needed = lent.needed;
        scratch->used = lent.used;
        scratch->least = lent.part;
        scratch->startShort = startShortCpu;
        scratch->tight = tight;
    };
    // A part's end: waits for its GPU work, with a time limit (timeout, from the end of the caller's work before
    // the call: nvCOMP never finished on some damaged data, and a call that waited for it would never return),
    // checks its decompression, frees its slot. A part whose work did not finish, or whose wait ended in a CUDA
    // error, has its slot set aside until that work ends, and the read's error says that its work may still write into
    // out.
    // (nvCOMP failed on a stream: once the parts in flight have ended the whole read is made again with every chunk decoded on the
    // host, onHostNow from then on)
    bool nvFailed = false, onHostNow = false;
    // (a chunk the host cannot decode: the read's error)
    auto refused = [&](const Chunk &c, const std::string &why){
        return Fail("The chunk "+*c.path+" "+why+(nvFailed ? AfterDamage : ""));
    };
    // nvCOMP reported an error for streams of codec k in part q, or nothing at all: the whole read is made again on the host. All of
    // it: after such an error no part of the read is taken as good. The first chunk nvCOMP failed on is decoded on the host at once: if the
    // host cannot either, the data is damaged, and the read fails here with the host's reason, as a read on the CPU does, and not
    // after a damaged array was read and decoded twice. With CPPZARR_GPU_STRICT a chunk that the host decodes and nvCOMP does not
    // fails the read. The part's GPU work has ended, and its slot is still the read's.
    // (alone: nothing else in the part failed. Sound zstd frames of another size than the chunk's are no damage)
    auto hostAgain = [&](Pending &q, const int k, const bool alone){
        static const char* names[NCodecs] = {"zstd", "lz4", "deflate", "gzip", "snappy"};
        const Pending::Results &w = q.results[k];
        const uint64_t n = q.streamChunk[k].size();
        uint8_t* const h = q.slot->host;
        // (into the staging buffer, over the streams' tables, which the GPU is done with)
        ck(a, a->cuMemcpyDtoHAsync(h+w.in, w.got, 8*n, q.slot->stream), "cuMemcpyDtoHAsync");
        ck(a, a->cuMemcpyDtoHAsync(h+w.bytes, w.status, 4*n, q.slot->stream), "cuMemcpyDtoHAsync");
        lostWhy = waitForStreams(a, &q.slot->stream, 1, timeout, "read", callerDone, ownWork);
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
        if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and "+what);
        noteNvcompFailed(what);
    };
    // The check of part q's guards failed (see GuardBytes): the read is made again on the host, or, for the last guard, ends
    auto guardChanged = [&](const Pending &q, const bool last){
        const std::string what = "a check of nvCOMP "+std::string(a->nv.version)+"'s output failed";
        nvFailed = true;
        if(last) throw Fail(CPPZARR_GPU_ERROR_PREFIX+what+AfterDamage);
        const std::string where = " in a read of "+std::to_string(P.chunks.size())+" chunks (the first "+*P.chunks[q.firstChunk].path+")";
        if(strict) throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and "+what+where);
        noteNvcompFailed(what+where);
    };
    // (keep: its slot stays the read's, for the next part)
    auto finishPart = [&](Pending &q, const bool keep = false){
        if(cpuDecoded && cpuAtWait < 0 && a->cuEventQuery(q.done)) cpuAtWait = (int64_t)cpuDecoded;
        try{ waitFor(a, q.done, timeout, "read", callerDone); }
        catch(const std::exception &e){
            lostWhy = e.what();
            throw;
        }
        if(q.ev[0]){
            for(int k = 0; k < 3; k++){
                float g = 0;
                a->cuEventElapsedTime(&g, q.ev[k], q.ev[k+1]);
                stats.gpu[k] += g;
            }
        }
        for(CUevent &e : q.ev) if(e){ a->cuEventDestroy(e); e = nullptr; }
        a->cuEventDestroy(q.done);
        q.done = nullptr;
        // (its GPU work done: its place in lent memory free for the parts after it)
        lent.give(q.id);
        if(!q.slot) return;
        uint64_t hit[2] = {0, 0}, bad[NCodecs] = {}, all = 0;
        if(q.slot->small && q.guarded) memcpy(hit, q.slot->small+16*NCodecs, 16);
        for(int k = 0; k < NCodecs && q.slot->small; k++) if(!q.streamChunk[k].empty()){
            memcpy(&bad[k], q.slot->small+16*k, 8);
            all += bad[k];
        }
        for(int k = 0; k < NCodecs && !nvFailed && !hit[1]; k++) if(bad[k]) hostAgain(q, k, all == bad[k] && !hit[0]);
        if(hit[1] || (hit[0] && !nvFailed)) guardChanged(q, hit[1] != 0);
        // (its chunks' places in their files again, for a read made again on the host)
        for(size_t i = 0; i < q.inFile.size(); i++){
            P.chunks[q.firstChunk+i].at = q.inFile[i].first;
            P.chunks[q.firstChunk+i].bytes = q.inFile[i].second;
        }
        if(keep) return;
        std::lock_guard<std::mutex> g(cx->m);
        q.slot->busy = false;
        q.slot = nullptr;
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
            lostWhy = waitForStreams(a, st, n, timeout, "read", callerDone, ownWork);
        }
        if(cx){
            std::lock_guard<std::mutex> g(cx->m);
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
                    if((noMemory || dropsAfter >= 0) && !keepsBuffers(*cx)) dropDevice(*q.slot, laterDev);
                    q.slot->busy = false;
                }
            }
        }
        for(auto &q : pending){
            for(CUevent e : q.ev) if(e) a->cuEventDestroy(e);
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
        std::string err = pool().run((int64_t)P.files.size(), readers, [&](int64_t i){
            findChunks(*P.files[i], P.regions[P.files[i]->region]);
        }, indexes);
        if(!err.empty()) throw Fail(err);
        for(const auto &f : P.files) if(!f->error.empty()) throw Fail("The shard "+f->path+" "+f->error+" (it may be damaged, or not match the array's metadata)");
        // (in file and offset order)
        for(auto &f : P.files){
            typedef std::tuple<std::vector<uint64_t>, uint64_t, uint64_t> Found;
            std::sort(f->found.begin(), f->found.end(), [](const Found &x, const Found &y){ return std::get<1>(x) < std::get<1>(y); });
            for(const auto &e : f->found){
                P.chunks.push_back({f->region, std::get<0>(e), &f->path, std::get<1>(e), std::get<2>(e), false, false});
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
        auto takePart = [&](Slot* prefer = nullptr){
            pending.emplace_back();
            Pending &q = pending.back();
            q.id = ++partIds;
            q.slot = prefer ? &takeSlotAgain(*cx, prefer) : &takeSlot(*cx);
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
                if(pending.empty()) takePart();
                const CUstream s = pending.back().slot->stream;
                ownWork = true;
                NvStartGuard guard;
                const GrowPlan grow{nullptr, -1, s, timeout, timeoutDflt, turn.waits, guard};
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
        // in blosc zstd chunks of 128^3 kept 1.1 GiB of GPU memory against 2.4, and was as fast or
        // faster, warm and cold, on an A100 and an RTX 6000 Ada.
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
                    const uint64_t need = nvStartNeed(*cx, codec[Zstd] && cx->nvDec[Zstd].load() == NvNotUsed), freeB = freeGpuMemory(a);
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
        const uint64_t partBytes = std::max<uint64_t>({1, envBytes(partMB, 1e6),
                                                       std::min<uint64_t>((stagedAll+3)/4, envBytes(partMaxMB, 1e6))});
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
        bool noRounds = false;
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
        auto mayCpu = [&](){
            bool codecs = false;
            for(const Region &r : P.regions) codecs = codecs || r.compressor != "none";
            return !asked && !lending && !(strict && codecs) && limitTest;
        };
        // (the most decoded bytes behind bytes held, of chunks of at most largest: in what is pinned already, or as much as the first such read pins)
        auto roomBehind = [&](const uint64_t bytes, const uint64_t largest, const size_t pinned){
            const uint64_t most = std::max<uint64_t>(1, envBytes(partMaxMB, 1e6)), room = std::max<uint64_t>(most, pinned), other = bytes+(2 << 20);
            return std::max(room > other ? room-other : 0, std::min(most, (uint64_t)threads*largest));
        };
        auto decodedOf = [&](const size_t i){ const Region &r = P.regions[P.chunks[i].region]; return r.compressor != "none" ? al16(r.chunkBytes) : 0; };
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
        for(size_t pi = 0; more(pi); ){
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
                Slot* last = nullptr;
                while(pending.size() >= (tight ? 1u : 2u)){
                    last = pending.front().slot;
                    finishPart(pending.front());
                    pending.pop_front();
                }
                takePart(tight ? last : nullptr);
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
            const CUstream s = slot.stream;
            const size_t c0 = part.first, nc = part.second-part.first;
            // (the part's chunks as they are before it is set up, and the profile's counts, for a part that is tried again)
            std::vector<std::pair<uint64_t, uint64_t>> asWas(nc);
            for(size_t i = 0; i < nc; i++) asWas[i] = {P.chunks[c0+i].at, P.chunks[c0+i].bytes};
            const ReadStats statsWas = stats;
            for(auto &v : q.streamChunk) v.clear();
            // Before a free of the read's that may follow growBegin's kernel, which does nothing, queued on the part's stream:
            // after its buffers were refused, and where it is planned again for the host with its buffers made. The stream's
            // end, with the read's time limit: a free would wait for it without one, holding the context's lock. (Asked first: the
            // wait makes an event, which a driver short of memory may refuse, and the kernel has mostly ended by now)
            auto kernelDone = [&](){
                const CUstream st = pending.back().slot->stream;
                if(!st || !a->cuStreamQuery(st)) return;
                if(cpuAtWait < 0) cpuAtWait = (int64_t)cpuDecoded;
                lostWhy = waitForStreams(a, &st, 1, timeout, "read", callerDone, ownWork);
                if(!lostWhy.empty()) throw Fail(lostWhy);
            };
            const auto letGo = [&](){
                dropsAfter = -1;
                kernelDone();
                dropDevice(slot, laterDev);
                freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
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
                    try{ waitFor(a, fillsDone, timeout, "read", callerDone); }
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
                    freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                    freeB = freeGpuMemory(a);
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
                        freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        if(freedIdle){
                            freeB = freeGpuMemory(a);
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
                    freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                    return;
                }
                // (whether it is nvCOMP's start that lacks room, the part's buffers alone fitting the free memory: then the
                // read does without it, below; a read whose buffers alone do not fit is short of memory as it was before)
                uint64_t nowFree = 0;
                bool startShortOnly = false;
                auto judge = [&](){
                    nowFree = e.extra ? freeGpuMemory(a) : 0;
                    startShortOnly = e.extra && !startShort && nowFree && need-std::min(need, e.extra) <= nowFree;
                };
                judge();
                // (its smallest part: once a part, the other calls under way end first, and their buffers are freed for it; also when
                // its last try could not free them, as the calls then under way may have ended since: the wait then ends at once;
                // and when it was declined above, the others having come and gone: alone, its turn comes at once, and the part
                // is tried again in it). True: its turn had, and the read planned again from this part on
                auto waitTurn = [&](){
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
                    freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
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
                    lent.restart();
                    partCap = 0;
                    return;
                }
                // (the start alone lacked room when first asked, and now its buffers do too, taken by another call between the
                // two questions: the wait passed over above, still once a part)
                if(skipped && !startShortOnly && waitTurn()) return;
                // (its smallest part has no room, and waiting does not help. Of several chunks: halved. Down to one, but down to two where the read may
                // go to the CPU: one chunk a decompression is slower there than the CPU. Not for a caller that can lend memory: the error asks it first)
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
                if(more && !e.setup && !e.area && !startOnly && !lending && halved()){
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
                        lent.restart();
                    }
                    toCpu(pi, 0, 0, pending.back().slot->hostBytes);
                    return;
                }
                noMemory = true;
                throw Fail(noMemoryText(a, cx, "read", NoGpuMemory(need, e.setup ? freeGpuMemory(a) : freeB, e.setup, e.host, e.extra, e.area), freedIdle,
                                        !e.setup && !e.area && !startOnly, nr > 1, lending, lent.room(), asked)+
                           (buffers && strict && !asked ? " (CPPZARR_GPU_STRICT=1 keeps this read from going on, decompressed on the CPU)" : ""));
            };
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
            growHost(a, slot, stored+alsoDecoded+(1 << 20), here ? stored : 0, laterHost);
            // the reads, in pieces of at most 4 MiB (so that every thread shares big runs), and of
            // 1 MiB (the NFS client's largest read) in runs under 8 MiB, so that small runs keep
            // more reads going: single time points of 128^3 x 2 hypercubes (5 MB runs) read cold
            // over NFS up to 1.14 times as fast in 1 MiB pieces, but 4 processes reading 42 MB
            // runs at once were 1.36 times as slow in them
            std::vector<Piece> pieces;
            for(size_t i = 0; i < runs.size(); i++){
                // (with cuFile: from the run's first whole block to past its end)
                const uint64_t from = cf ? runs[i].off & ~uint64_t(4095) : runs[i].off;
                const uint64_t span = cf ? ((runs[i].off+runs[i].bytes+4095) & ~uint64_t(4095))-from : runs[i].bytes;
                const uint64_t pieceBytes = span < (8 << 20) ? (1 << 20) : (4 << 20);
                for(uint64_t o = 0; o < span; o += pieceBytes) pieces.push_back({i, o, std::min(pieceBytes, span-o)});
            }
            const double r0 = now();
            if(cf){
                // (its GPU buffer for the stored bytes is made first: when the GPU lacks the memory, the part again)
                try{ readGds(a, cf, ctx, cx->copyStream, slot, runs, pieces, stored, readers, laterDev, tight, cx); }
                catch(const NoGpuMemory &e){
                    again(e);
                    continue;
                }
            }
            else{
                // (a run of several pieces is opened once, by whichever of its pieces comes first, and
                // closed after its last: on network storage an open waits on the server, and a single
                // time point's 5 MB run read in 1 MiB pieces opened its shard five times. On Windows
                // each piece opens its own, as reads at once through one handle may take turns)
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
                        const bool ok = isOpen[p.run] && runFile[p.run].readAt(r.off+p.off, slot.host+r.at+p.off, p.bytes);
                        if(left[p.run].fetch_sub(1, std::memory_order_acq_rel) == 1) runFile[p.run].close();
                        if(!ok) throw Fail("The file "+*r.path+" could not be read");
                        return;
                    }
                #endif
                    File f;
                    if(!f.open(*r.path) || !f.readAt(r.off+p.off, slot.host+r.at+p.off, p.bytes))
                        throw Fail("The file "+*r.path+" could not be read");
                }, chunksData);
            }
            stats.read += now()-r0;
            if(!err.empty()) throw Fail(err);
            const ReadStats statsRead = stats;

            // the chunks' blocks and streams (their chunk: the chunk's index in the part); chunks
            // the GPU cannot decode are decoded here
            std::vector<std::vector<Block>> cb(nc);
            std::vector<std::vector<Stream>> cs(nc);
            std::vector<cppzarr_zstdwork::Work> cw(nc);   // (what each chunk's zstd streams hold; for one decoded on the host it means nothing)
            std::vector<uint8_t> onHost(nc, 0);
            err = pool().run((int64_t)nc, threads, [&](int64_t i){
                Chunk &c = P.chunks[c0+i];
                const Region &r = P.regions[c.region];
                const uint8_t* p = slot.host+c.at;
                uint64_t n = c.bytes, room = 0;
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
                else if(r.compressor == "zstd" && gpuCodec[Zstd] && zstdFrameOk(p, n, r.chunkBytes, cw[i], false, &room)){
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, -1, room});
                    cs[i].push_back({0, Zstd, c.at, n, r.chunkBytes, 0, room});
                    c.roomy = room > 0;
                }
                else if(r.compressor == "gzip" && n > 18 && p[0] == 0x1f && p[1] == 0x8b && gpuCodec[Gzip] && rd32(p+n-4) == (uint32_t)r.chunkBytes){
                    // (its last 4 bytes: the size it decodes to)
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, -1});
                    cs[i].push_back({0, Gzip, c.at, n, r.chunkBytes, 0});
                }
                else if(r.compressor == "gzip" && n > 6 && (p[0] & 0x0f) == 8 && ((p[0] << 8) | p[1]) % 31 == 0 && !(p[1] & 0x20) && gpuCodec[Deflate]){
                    // (a zlib stream: its deflate data, between a 2-byte header and an Adler-32)
                    cb[i].push_back({(uint32_t)i, 0, r.chunkElems, r.chunkBytes, false, -1});
                    cs[i].push_back({0, Deflate, c.at+2, n-6, r.chunkBytes, 0});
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
                growHost(a, slot, hostAt+(1 << 20), stored, laterHost);
                std::vector<HostChunk> todo;
                for(size_t i = 0; i < nc; i++){
                    if(!onHost[i]) continue;
                    const Chunk &c = P.chunks[c0+i];
                    const Region &r = P.regions[c.region];
                    todo.push_back({&r.compressor, c.path, slot.host+c.at, c.bytes, slot.host+hostPlace[i], r.chunkBytes, nvFailed ? AfterDamage : nullptr});
                }
                err = decodeOnHost(todo, threads);
                if(!err.empty()) throw Fail(err);
                for(size_t i = 0; i < nc && fromHost; i++) if(onHost[i]) cpuDecoded += P.regions[P.chunks[c0+i].region].chunkBytes;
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
            if(!moves.empty()){
                growHost(a, slot, dataEnd, hostAt, laterHost);
                for(const auto &m : moves) memcpy(slot.host+m.to, slot.host+m.from, m.bytes);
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
            growHost(a, slot, total, dataEnd, laterHost);
            {
                uint64_t t = al16(dataEnd);
                for(const auto &p : tables){ if(p.second) memcpy(slot.host+t, p.first, p.second); t = al16(t+p.second); }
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
            auto workMemory = [&](const int k, const gpurounds::Run &r, const bool exact, uint64_t &bytes){
                NvcompOpts o{};
                size_t tb = 0;
                auto size = [&](){ return a->nv.tempSize6[k] ? a->nv.tempSize6[k](r.n, r.most, o, &tb, r.sum, s) : a->nv.tempSize5[k](r.n, r.most, o, &tb, r.sum); };
                int tr = size();
                // (a 1000 right after a start failed in the process may be that start's error, handed on: once more)
                if(nvStaleRetry(a, tr)) tr = size();
                bytes = tb;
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
            const GrowPlan grow{decNeed, -1, s, timeout, timeoutDflt, turn.waits, startGuard};
            const size_t workB = perCodec*NCodecs+16*NCodecs+64;
            // The part's needs, whole and for any run of its chunks (null: they do not add up as counted there). Changes nothing
            auto needsOf = [&](const gpurounds::Four &whole){
                std::vector<gpurounds::Fact> facts(nc);
                for(size_t i = 0; i < nc; i++){
                    const Chunk &c = P.chunks[c0+i];
                    gpurounds::Fact &f = facts[i];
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
                gpurounds::Tables fixed;
                fixed.chunk = 8*ndim+16;     // (the guards' table: two a chunk)
                fixed.spare = DecodedSpare;
                for(int k = 0; k < NCodecs; k++) fixed.streams[k] = roomy[k] ? 5 : 4;
                fixed.fixed = al16(8*nr)+2*al16(8*nr*ndim)+al16(8*gdims.size())+al16(4*gaxes.size());
                std::unique_ptr<gpurounds::Needs> needs(new gpurounds::Needs(facts, fixed, workMemory, whole, workVersion(a) != 0));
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
            // the driver may refuse one of its buffers
            struct Look {
                bool asked = false, planned = false, follows = false;
                std::unique_ptr<gpurounds::Needs> needs;
                gpurounds::Holds holds;
                std::unique_ptr<gpurounds::Ladder> steps;
                gpurounds::Plan way;
                bool onCpu = false, keeps = false, fails = false, mayFail = false;
            };
            const gpurounds::Four whole{{total, decB, workB, tempBytes}};
            auto planOf = [&](){
                Look l;
                if(fromHost) return l;
                gpurounds::Holds &holds = l.holds;
                holds.have = {{slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes}};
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
                if(noRounds || (!tried && !ladder && (pi || tight || (gpurounds::fits(whole, holds.have) && !theirs)))) return l;
                l.asked = true;
                const char* const set = std::getenv("CPPZARR_GPU_ROUNDS");
                if((set && !std::atoi(set)) || cf || hostRoute || lending || lent.room() || pending.size() != 1 || hostAt > stored || !moves.empty() ||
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
                    holds.freeB = freeGpuMemory(a);
                    startGuard.release();
                    if(!holds.freeB) return l;
                }
                {
                    std::lock_guard<std::mutex> g(cx->m);
                    if(!cx->laterDev.empty() || !cx->laterHost.empty()) return l;
                    if(!tried) idleBuffers(*cx, holds);
                }
                holds.waits = slot.waits;
                holds.last = pi+1 == parts.size();
                if(ladder && !tried) l.steps.reset(new gpurounds::Ladder(*ladder));
                l.way = gpurounds::planPart(*l.needs, holds, minPart, l.steps, tried);
                l.planned = true;
                // (2, for the tests: such a read says so)
                if(set && l.way.untold && std::atoi(set) == 2) throw Fail(CPPZARR_GPU_ERROR_PREFIX "What smaller parts would hold cannot be told");
                return l;
            };
            // The limit: a read short of GPU memory, alone in its context, goes to the CPU at its first part where the GPU has no room for one of its
            // chunks, or in rounds for one of nvCOMP's at a time only. No read goes there for its speed. With room for the whole part, nothing is asked.
            // A caller that passes a scratch and may hold idle memory gets the error first, or lends: its read is never moved (mayCpu, lending)
            auto limitOf = [&](Look &l){
                if(!l.asked || pi || cf || hostRoute || lending || lent.room() || pending.size() != 1 || !freesNow(a, *cx)) return;
                uint64_t room = 0;
                if(l.planned){
                    if(l.way.roomy || l.way.way == gpurounds::Plan::Whole) return;
                    room = l.holds.letGo().freeB;
                }
                else{
                    // (parts that rounds don't take. The device is asked for its free memory only where the read may go to the CPU)
                    if(!mayCpu()) return;
                    gpurounds::Holds h = l.holds;
                    if(!h.freeB) h.freeB = freeGpuMemory(a);
                    if(!h.freeB) return;
                    uint64_t grown = nvStartExtra(*cx, decNeed, -1);
                    const uint64_t start = grown;
                    for(int k = 0; k < 4; k++) if(whole[k] > h.have[k]) grown += std::max<uint64_t>(whole[k], gpurounds::Page/2);
                    if(grown <= h.freeB) return;
                    {
                        std::lock_guard<std::mutex> g(cx->m);
                        if(!cx->laterDev.empty() || !cx->laterHost.empty()) return;
                        h.others = h.small = h.smalls = 0;
                        idleBuffers(*cx, h);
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
                    size_t i = 0, most = 0, sum = 0, runs = 0;
                    for(const size_t end : l.way.ends){
                        size_t n = 0;
                        for(; i < end; i++) n += std::any_of(cs[i].begin(), cs[i].end(), [](const Stream &t){ return t.codec >= 0; });
                        most = std::max(most, n);
                        sum += n;
                        runs += n > 0;
                    }
                    // (where stored chunks take part of the room: also where hardly any round has more than one)
                    l.fails = sum > 1 && (most < 2 || (sum < nc && 2*sum <= 3*runs));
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
                    l.fails = !l.needs->part(i, i+1, one) || noRoom(one);
                }
                if(!mayCpu()) return;
                // (what the driver may refuse: without prices, or for a lender asked by the forecast, the question comes first)
                l.mayFail = l.fails;
                perhaps = true;
                for(size_t i = 0; l.needs && !inRounds && i < nc && !l.mayFail; i++){
                    gpurounds::Four one{};
                    l.mayFail = !l.needs->part(i, i+1, one) || noRoom(one);
                }
                l.onCpu = l.fails || limitTest == 2;
                // (the GPU buffers there stay, but where smaller parts would leave less, or cannot serve the read and leave none)
                l.keeps = !l.fails && !l.holds.others && !l.holds.smalls && !(l.steps && l.steps->beyond()) && (l.way.there || (l.steps && l.steps->allows(l.holds.have)));
            };
            auto lookAt = [&](){
                Look l = planOf();
                if(limitTest == 3 && !pi && !fromHost && mayCpu()) l.asked = l.onCpu = l.keeps = true;
                else limitOf(l);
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
                tried = !p.close ? 0 : p.way == gpurounds::Plan::AsEver ? 1 : 2;
                if(tried) asked = holds.letGo();
                // (a free waits for the kernel that starts nvCOMP's memory, without the read's time limit: waited for here)
                if(p.way != gpurounds::Plan::AsEver && !p.there) kernelDone();
                if(p.way != gpurounds::Plan::AsEver && !p.there && !p.grown){
                    // (every buffer let go first, as where smaller parts are tried)
                    dropDevice(slot, laterDev);
                    droppedOwn = true;
                    freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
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
            // (CPPZARR_GPU_ROUNDS=3, for the tests: looks twice, and fails where the first look changed anything)
            // True: the part goes on on the CPU, from its bytes in the staging buffer (planned again, the read's other chunks too)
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
                    const Look o = lookAt();
                    if(state() != was || o.asked != l.asked || o.planned != l.planned || o.way.way != l.way.way || o.way.ends != l.way.ends || o.way.need != l.way.need || o.way.waits != l.way.waits ||
                       o.way.there != l.way.there || o.way.grown != l.way.grown || o.way.close != l.way.close || o.way.cap != l.way.cap || o.way.asIf != l.way.asIf || o.way.anew != l.way.anew || o.follows != l.follows || o.onCpu != l.onCpu || o.keeps != l.keeps || !o.steps != !l.steps || (o.steps && !o.steps->same(*l.steps)))
                        throw Fail(CPPZARR_GPU_ERROR_PREFIX "Looking at how a part is done changed it");
                }
                carryOut(l);
                if(!l.onCpu) return false;
                // (what of it was not read into the staging buffer, or made for the GPU, starts anew)
                stats = statsRead;
                stats.host += now()-h0;
                toCpu(pi, c0+nc, stored, slot.hostBytes, &asWas);
                return true;
            };
            if(!chosen){
                chosen = true;
                if(plan()) continue;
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
                lent.restart();
                partCap = 0;
            };
            if(fromHost){
                // (a part that goes over the CPU starts with empty notes of its buffers: those of an earlier try are gone)
                q.bufs = PartBufs();
                q.bufs.p[0] = (CUdeviceptr)(uintptr_t)slot.host;
            }
            else try{
                // (the slot's pinned buffer for the part's checks, made the first time as setup: see ckSetup)
                if(!slot.small){
                    void* p = nullptr;
                    ckSetupHost(a, a->cuMemHostAlloc(&p, 4096, 0), "cuMemHostAlloc");
                    slot.small = static_cast<uint8_t*>(p);
                }
                // (with GPUDirect Storage the stored bytes and tables stay in the slot's buffer, registered with cuFile)
                const size_t lendNeed[4] = {cf ? 0 : (size_t)total, decB, workB, tempBytes};
                size_t blockNeed[4] = {lendNeed[0], lendNeed[1], lendNeed[2], lendNeed[3]};
                if(nRounds > 1) for(int k = 0; k < 4; k++) blockNeed[k] = (size_t)partNeed[k];
                // (what of the room in front of the decoded blocks the buffers before them are)
                const size_t before = (size_t)gpurounds::frontThere({{blockNeed[0], blockNeed[1], blockNeed[2], blockNeed[3]}}, front);
                blockNeed[1] -= before;
                q.lentNeed = lentBytes(blockNeed, 4);
                lent.want(q.id, q.lentNeed, !partCap);
                PartBufs &v = q.bufs;
                auto slotView = [&](){
                    const CUdeviceptr p[4] = {slot.comp, slot.dec, slot.work, slot.temp};
                    const size_t b[4] = {slot.compBytes, slot.decBytes, slot.workBytes, slot.tempBytes};
                    for(int k = 0; k < 4; k++){ v.p[k] = p[k]; v.b[k] = b[k]; }
                    v.from = 0;
                };
                CUdeviceptr at = 0;
                if(scratch && cf) growComp(a, cf, slot, total, stored, cx->copyStream, laterDev, tight, cx);
                if(scratch) at = lent.take(q.id, q.lentNeed);
                if(at){
                    layOut(v, at, blockNeed, 4, LentOrder);
                    v.p[1] -= before;
                    v.b[1] += before;
                    if(cf){ v.p[0] = slot.comp; v.b[0] = slot.compBytes; }
                    startReady(a, *cx, grow);
                }
                // (in a context marked "cannot tell", which frees nothing, a call lent no room uses and grows the slot's own
                // buffers as with keep: buffers of its own would stay in the context's list for the context's life, call after call)
                else if(!scratch || scratch->keep || cx->cannotTell.load()){
                    {
                        const gpurounds::Four need = roundNeed[0] ? roundNeed : gpurounds::Four{{total, decB, workB, tempBytes}};
                        size_t i = 0;
                        while(i < askedOf.size() && askedOf[i].first != &slot) i++;
                        if(i == askedOf.size()) askedOf.push_back({&slot, need});
                        for(int k = 0; k < 4; k++) askedOf[i].second[k] = std::max(askedOf[i].second[k], need[k]);
                    }
                    if(roundNeed[0]) reservePart(a, cf, *cx, slot, roundNeed[0], 0, roundNeed[1], roundNeed[2], roundNeed[3], tight, laterDev, laterHost, freedIdle, grow);
                    else reservePart(a, cf, *cx, slot, total, cf ? stored : 0, decB, workB, tempBytes, tight, laterDev, laterHost, freedIdle, grow);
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
            }
            catch(const NoGpuMemory &e){
                startGuard.release();
                // (refused whole where it seemed to fit, by less than a page: planned again, whole in new buffers or in rounds)
                if(tried && !e.setup && !e.area && !e.extra){
                    noRounds = false;
                    stats.rounds--;
                    if(plan()) continue;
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
                    again(e, decNeed);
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
                toHost(e.what(), [](const int st){ return st != NvStarted; });
                continue;
            }
            // (a decompressor whose start failed in another call, while this one waited for it at the guard or after this
            // read planned its chunks for the GPU: on the host. Relaxed loads while the part's decompressors have started)
            bool unstarted = false;
            for(int k = 0; k < NCodecs; k++) unstarted = unstarted || (decNeed[k] && cx->nvDec[k].load(std::memory_order_relaxed) != NvStarted);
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
            // (after a wait for its turn: its frees made and its part tried again, the gate let down)
            turn.lowerGate();
            queued = true;
            // (in rounds the buffer of the stored bytes starts with the tables, which go up once, before the first round's bytes and apart
            // from them, and the streams' pointers and results; tabs: where the tables would start if the whole staging buffer were on the GPU)
            const uint64_t tabAt = al16(dataEnd);
            const CUdeviceptr comp = q.bufs.p[0], tabs = nRounds > 1 ? comp-tabAt : comp, dec = q.bufs.p[1], work = nRounds > 1 ? comp+al16(total-tabAt) : q.bufs.p[2];
            const CUdeviceptr checks = work+perCodec*NCodecs;
            if(prof) for(CUevent &e : q.ev) ck(a, a->cuEventCreate(&e, 0), "cuEventCreate");
            // (from here on the part's own work is queued: before, an error has only allocated)
            ownWork = true;
            if(prof) a->cuEventRecord(q.ev[0], s);
            const uint64_t onGpu = cf ? stored : 0;
            // (a round's stored bytes, over the ones of the round before it, which are placed by then: one stream)
            auto upload = [&](const size_t rd){
                const Chunk &from = P.chunks[c0+(rd ? ends[rd-1] : 0)], &to = P.chunks[c0+ends[rd]-1];
                const uint64_t at = from.at/16*16;
                ck(a, a->cuMemcpyHtoDAsync(comp+shift[rd]+at, slot.host+at, to.at+to.bytes-at, s), "cuMemcpyHtoDAsync");
            };
            auto copyRaw = [&](const size_t rd){
                for(const auto &cpy : copies) if(cpy.round == rd) ck(a, a->cuMemcpyDtoDAsync(dec+cpy.to, comp+cpy.from, cpy.bytes, s), "cuMemcpyDtoDAsync");
            };
            // (nvCOMP's own memory of a round, taken once the round's stored bytes are on their way)
            auto roundTemp = [&](const size_t){ return std::make_pair(q.bufs.p[3], q.bufs.b[3]); };
            if(nRounds > 1){
                ck(a, a->cuMemcpyHtoDAsync(comp, slot.host+tabAt, total-tabAt, s), "cuMemcpyHtoDAsync");
                upload(0);
            }
            else if(total > onGpu && !fromHost) ck(a, a->cuMemcpyHtoDAsync(comp+onGpu, slot.host+onGpu, total-onGpu, s), "cuMemcpyHtoDAsync");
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
            // (one round after the other: decompressed, checked after the last one, and placed)
            bool startFailed = false;
            for(size_t rd = 0; rd < nRounds && !startFailed; rd++){
            if(rd){
                upload(rd);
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
                lostWhy = waitForStreams(a, &s, 1, timeout, "read", callerDone, true);
                if(!lostWhy.empty()) throw Fail(lostWhy);
                for(CUevent &e : q.ev) if(e){ a->cuEventDestroy(e); e = nullptr; }
                toHost(nvCannotStartWhy(nvPartName(std::max(nvCannotNow(*cx, decNeed, -1), 0), true)), [](const int st){ return st == NvCannotStart; });
                startFailed = true;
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
            if(!fromHost) ck(a, a->cuMemcpyDtoHAsync(slot.small, checks, 16*NCodecs+16, s), "cuMemcpyDtoHAsync");
            if(prof) a->cuEventRecord(q.ev[3], s);
            ck(a, a->cuEventCreate(&q.done, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            ck(a, a->cuEventRecord(q.done, s), "cuEventRecord");
            q.decBytes = decB;
            q.firstChunk = c0;
            q.inFile = std::move(asWas);
            stats.host += now()-h0;
            pi++;
        }
        stats.parts = parts.size();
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
            freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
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
        // (after rounds: no more held than by smaller parts, the later parts' too)
        if(roundsSlot || (hadRounds && ladder && lastSlot)){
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
        if(tookSlot && !scratch && (!roundsSet || std::atoi(roundsSet)) && freesNow(a, *cx)){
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
        if(tookSlot) freeOrKeep(a, *cx, laterDev, laterHost, hostRoute || onHostNow || (nvAsked && !nvHave) ? trimSlots : nullptr, cx, false, &ctxCall);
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
            if(cx){
                std::lock_guard<std::mutex> g(cx->m);
                for(const auto &sl : cx->slots){
                    held[0] += (double)(sl->compBytes+sl->workBytes);
                    held[1] += (double)sl->decBytes;
                    held[2] += (double)sl->tempBytes;
                }
            }
            fprintf(stderr, "cppzarr GPU read: %zu regions, %zu chunks (%llu decoded on the host), %llu streams in %zu parts, %.1f MB "
                    "read, %.1f MB out | find %.1f ms, then reading %.1f ms%s and setting up %.1f ms | on the GPU: copy %.1f, decompress "
                    "%.1f, place %.1f ms | done at %.1f ms | GPU buffers kept: %.0f MiB (stored %.0f, decoded %.0f, nvCOMP's %.0f)%s%s%s%s\n",
                    P.regions.size(), P.chunks.size(), (unsigned long long)stats.onHost,
                    (unsigned long long)stats.streams, stats.parts, stats.stored/1e6, outBytes/1e6, stats.find, stats.read,
                    stats.gds == 2 ? " (GPUDirect Storage)" : stats.gds == 1 ? " (cuFile, compatibility mode)" : "",
                    stats.host-stats.read, stats.gpu[0], stats.gpu[1], stats.gpu[2], now(),
                    (held[0]+held[1]+held[2])/1048576.0, held[0]/1048576.0, held[1]/1048576.0, held[2]/1048576.0,
                    fromHost ? (" | short of GPU memory: decompressed on the CPU, placed from pinned host memory ("+
                                (cpuAtWait < 0 ? "no wait" : std::to_string(cpuAtWait)+" bytes decompressed at its first wait")+")").c_str() :
                    tight ? " | short of GPU memory: one part at a time, in smaller parts where needed" : "",
                    stats.rounds > stats.parts ? (" | "+std::to_string(stats.rounds)+" rounds (all but the first one's copy and the last one's placing under decompress)").c_str() : "",
                    nvAsked && !nvHave ? " | no nvCOMP: its codecs' chunks decoded on the host" :
                    startShort ? " | nvCOMP's start short of GPU memory: its codecs' chunks decoded on the host" : "",
                    lentProfile(scratch, lent, ownMade).c_str());
            if(gateWaited > 0) fprintf(stderr, "cppzarr GPU read: waited %.3f s at entry for a call short of GPU memory\n", gateWaited);
            if(turn.waits.turn > 0) fprintf(stderr, "cppzarr GPU read: short of GPU memory, waited %.3f s for other calls (%lld such waits on this GPU so far)\n",
                                            turn.waits.turn, (long long)cx->turnWaits.load());
        }
    }
    catch(const NoGpuMemory &e){
        // (GPU memory for something other than a part's buffers, which smaller parts do not help; or the kernels' own memory,
        // lost while the part's work was being queued: fail waits for what is queued, and the read keeps no GPU buffer)
        noMemory = true;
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
