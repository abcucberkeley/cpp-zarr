#include "gpuwritezarr.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <omp.h>
#ifndef _WIN32
#include <climits>
#include <fcntl.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#include "blosc.h"
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpureadzarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwork.h"
#include "pathutil.h"
#if defined(__GLIBCXX__)
// (abi::__forced_unwind: a thread cancelled while in a call unwinds through it, see the catch(...) below)
#include <cxxabi.h>
#endif
#include "parallelwritezarr.h"
#include "storedchunks.h"

using namespace czcuda;

namespace {

uint32_t rd32(const uint8_t* p){ uint32_t v; memcpy(&v, p, 4); return v; }
void wr32(uint8_t* p, const uint64_t v){ const uint32_t w = (uint32_t)v; memcpy(p, &w, 4); }

// The biggest streams nvCOMP compresses, per codec
uint64_t maxStream(const int codec){
    return codec == Zstd || codec == LZ4 ? (uint64_t(1) << 24) : 0;
}

typedef std::tuple<std::string, int, int, uint64_t, uint64_t, uint64_t> HeaderKey;
struct Headers : Known<std::map<HeaderKey, std::array<uint8_t, 16>>> {};
Headers &headers = lasting<Headers>();

// A write that lacks the GPU memory for its smallest part and goes through host memory says so, once in a process
void noteShortWrite(const std::string &why){
    static std::once_flag once;
    std::call_once(once, [&](){
        std::fprintf(stderr, "cpp-zarr: %s, so this GPU write copies its data to host memory and compresses it on the CPU, as others will that "
                     "find too little, which can be much slower; CPPZARR_GPU_STRICT=1 makes them fail instead%s\n", why.c_str(),
                     envOn("CPPZARR_GPU_LEND") ? "" : ". In Python, if PyTorch or CuPy holds memory idle on this GPU, CPPZARR_GPU_LEND=1, set before "
                     "the process's first GPU read or write, lets them borrow it: see README.md");
    });
}

// Whether a region of this shape, strides elements apart along each axis, fills one block of memory without gaps, in any
// order of its axes; own: its strides then, those of its axes of one element among them (they mean nothing)
bool isDense(const std::vector<uint64_t> &shape, const std::vector<uint64_t> &strides, std::vector<uint64_t> &own){
    std::vector<size_t> axes;
    own.assign(shape.size(), 1);
    for(size_t d = 0; d < shape.size(); d++) if(shape[d] > 1) axes.push_back(d);
    std::sort(axes.begin(), axes.end(), [&](const size_t x, const size_t y){ return strides[x] < strides[y]; });
    uint64_t n = 1;
    for(const size_t d : axes){
        if(strides[d] != n) return false;
        own[d] = n;
        n *= shape[d];
    }
    return true;
}

// blosc's header for a write's chunks: what blosc_compress_ctx writes for them (the block size,
// shuffle, whether blocks are split into their bytes' streams, the codec), found by compressing
// zeros as long as a chunk, with the chunk's size in it. Bigger chunks take 4 MiB, whose blocks
// blosc sizes the same (at most 1 MiB), or as long as the block size asked for (blocksize; 0 for
// blosc's own); a block bigger than nvCOMP compresses comes out at 32 MiB, still too big. Kept for
// later writes.
bool bloscHeader(const std::string &cname, const int clevel, const int shuffle, const uint64_t ts, const uint64_t sB,
                 const uint64_t blocksize, uint8_t header[16]){
    const HeaderKey key(cname, clevel, shuffle, ts, sB, blocksize);
    {
        std::lock_guard<std::mutex> g(headers.m);
        auto it = headers.known.find(key);
        if(it != headers.known.end()){
            memcpy(header, it->second.data(), 16);
            return true;
        }
    }
    const uint64_t most = std::max<uint64_t>(uint64_t(4) << 20, std::min<uint64_t>(blocksize, 2*maxStream(Zstd)));
    const uint64_t probe = sB <= most ? sB : (most/ts)*ts;
    std::vector<uint8_t> zeros(probe, 0), dest(probe+BLOSC_MAX_OVERHEAD);
    const int n = blosc_compress_ctx(clevel, shuffle, (size_t)ts, (size_t)probe, zeros.data(), dest.data(), dest.size(),
                                     cname.c_str(), (size_t)blocksize, 1);
    if(n < BLOSC_MIN_HEADER_LENGTH) return false;
    memcpy(header, dest.data(), 16);
    wr32(header+4, sB);
    std::array<uint8_t, 16> h;
    memcpy(h.data(), header, 16);
    std::lock_guard<std::mutex> g(headers.m);
    headers.known[key] = h;
    return true;
}

// How a write's chunks are stored, and laid out in the GPU's buffer
struct Layout {
    int kind = 0;                   // 0: as they are (no compressor), 1: blosc, 2: one zstd frame (the zstd codec)
    int codec = -1;                 // the nvCOMP codec compressing them (-1: not compressed)
    bool shuffle = false, split = false;
    uint8_t header[16] = {0};       // blosc's chunk header (but each chunk's compressed size)
    uint64_t ts = 0, celems = 0, sB = 0;
    // a chunk's blocks (blosc's; one of the whole chunk otherwise) of be elements, bstride apart in
    // its buffer, and a split block's streams pstride apart
    uint64_t be = 0, nblocks = 1, bstride = 0, pstride = 0;
    uint64_t U = 0;                 // a chunk's bytes in the GPU's buffer (aligned)
    // a chunk's streams (every chunk has the same): their place in its buffer, bytes and block
    std::vector<uint64_t> sOff, sLen;
    std::vector<uint32_t> sBlock;
    uint64_t maxLen = 0;
};

// The layout of a write's chunks; false when the GPU does not compress them (why says what). With a codec
// (L.codec >= 0) it is nvCOMP that compresses them: whether it is there, and compresses that codec, is the
// caller's to find out (gpuWriteZarr loads nvCOMP only for a layout that needs it)
bool makeLayout(zarr &Z, const uint64_t ts, const uint64_t celems, const int bloscShuffle, const uint64_t align,
                Layout &L, std::string &why){
    L.ts = ts;
    L.celems = celems;
    L.sB = ts*celems;
    L.be = celems;
    L.nblocks = 1;
    auto alA = [&](const uint64_t n){ return (n+align-1)/align*align; };
    const std::string comp = Z.get_compressor();
    if(comp == "none"){
        L.U = alA(L.sB);
        return true;
    }
    if(comp == "zstd"){
        if(L.sB > maxStream(Zstd)){
            why = "chunks of more than "+std::to_string(maxStream(Zstd) >> 20)+" MiB are more than nvCOMP compresses in one zstd frame";
            return false;
        }
        L.kind = 2;
        L.codec = Zstd;
        L.U = alA(L.sB);
        L.sOff.assign(1, 0);
        L.sLen.assign(1, L.sB);
        L.sBlock.assign(1, 0);
        L.maxLen = L.sB;
        return true;
    }
    if(comp != "blosc"){
        why = "the GPU does not compress "+comp;
        return false;
    }
    L.kind = 1;
    // (blosc's block size as the CPU writer takes it: a Zarr v3 array's, at most the chunk)
    const uint64_t asked = Z.get_zarr_format() == 3 ? std::min<uint64_t>(Z.get_blocksize(), L.sB) : 0;
    if(!bloscHeader(Z.get_cname(), (int)Z.get_clevel(), bloscShuffle, ts, L.sB, asked, L.header)){
        why = "blosc does not compress \""+Z.get_cname()+"\"";
        return false;
    }
    const uint8_t flags = L.header[2];
    const uint64_t blocksize = rd32(L.header+8);
    if(flags & 0x4){
        why = "the GPU does not bitshuffle";
        return false;
    }
    if(!blocksize || blocksize % ts || L.header[3] != ts){
        why = "blosc's blocks do not hold whole elements";
        return false;
    }
    // (blosc stores the chunks as they are: clevel 0, or chunks of under 128 bytes)
    if(flags & 0x2){
        L.U = alA(L.sB);
        return true;
    }
    const int format = flags >> 5;
    L.codec = format == 1 ? LZ4 : format == 4 ? Zstd : -1;
    if(L.codec < 0){
        why = "the GPU does not compress blosc's \""+Z.get_cname()+"\" streams";
        return false;
    }
    L.shuffle = (flags & 0x1) != 0;
    // (a block split into the streams of its ts bytes; one stream when ts is 1)
    L.split = !(flags & 0x10) && ts > 1;
    L.be = blocksize/ts;
    L.nblocks = (L.sB+blocksize-1)/blocksize;
    const uint64_t leftover = L.sB % blocksize;
    L.pstride = L.split ? alA(L.be) : 0;
    L.bstride = L.split ? ts*L.pstride : alA(blocksize);
    uint64_t end = 0;
    for(uint64_t b = 0; b < L.nblocks; b++){
        // (blosc never splits a last block shorter than the others)
        const uint64_t n = b+1 == L.nblocks && leftover ? leftover/ts : L.be;
        const uint64_t at = b*L.bstride;
        if(L.split && n == L.be){
            for(uint64_t j = 0; j < ts; j++){
                L.sOff.push_back(at+j*L.pstride);
                L.sLen.push_back(L.be);
                L.sBlock.push_back((uint32_t)b);
            }
            end = at+ts*L.pstride;
        }
        else{
            L.sOff.push_back(at);
            L.sLen.push_back(n*ts);
            L.sBlock.push_back((uint32_t)b);
            end = at+n*ts;
        }
    }
    L.U = alA(end);
    for(const uint64_t v : L.sLen) L.maxLen = std::max(L.maxLen, v);
    if(L.maxLen > maxStream(L.codec)){
        why = "blosc's blocks are bigger than nvCOMP compresses";
        return false;
    }
    return true;
}

// The index of a shard's current file, checked as parallelWriteZarr checks it (all entries empty
// for a shard with no file yet); false with the problem
bool readShardIndex(const std::string &path, const uint64_t perShard, const bool atStart, const bool checksum,
                    std::vector<uint64_t> &index, std::string &problem){
    const uint64_t emptyEntry = ~uint64_t(0);
    const uint64_t entryBytes = 2*perShard*sizeof(uint64_t), indexBytes = entryBytes+(checksum ? 4 : 0);
    index.assign(2*perShard, emptyEntry);
    std::ifstream f;
    errno = 0;
    openPath(f, path, std::ios::binary);
    // (a shard that is not there holds nothing yet; one that is there but cannot be opened is an
    // error, see missingOnOpen: written over, its other inner chunks would be lost)
    if(!f.is_open()){
        const int e = errno;
        if(missingOnOpen(path, e)) return true;
        problem = "could not be opened ("+openFailure(e)+")";
        return false;
    }
    f.seekg(0, std::ios::end);
    const uint64_t len = (uint64_t)f.tellg();
    if(len < indexBytes){
        problem = "is smaller than its index";
        return false;
    }
    f.seekg(atStart ? 0 : (std::streamoff)(len-indexBytes), std::ios::beg);
    f.read(reinterpret_cast<char*>(index.data()), entryBytes);
    uint32_t crc = 0;
    if(checksum) f.read(reinterpret_cast<char*>(&crc), sizeof(crc));
    if(!f){
        problem = "could not be read";
        return false;
    }
    if(checksum && crc != crc32c(reinterpret_cast<const uint8_t*>(index.data()), entryBytes)){
        problem = "has an index that does not match its checksum";
        return false;
    }
    const uint64_t lo = atStart ? indexBytes : 0, hi = atStart ? len : len-indexBytes;
    for(uint64_t i = 0; i < perShard; i++){
        const uint64_t off = index[2*i], nb = index[2*i+1];
        if(off == emptyEntry && nb == emptyEntry) continue;
        if(off < lo || off > hi || nb > hi-off){
            problem = "has an index entry outside the file";
            return false;
        }
    }
    return true;
}

// A part of a write: the chunks [f0, f1) of the chunk list (whole shards of a sharded array), the
// ones it touches, and what the GPU made of them
struct Part {
    int64_t f0 = 0, f1 = 0;
    std::vector<int64_t> chunks;         // the touched chunks
    std::vector<int64_t> local;          // (each chunk f's place in chunks, at f-f0; -1 if untouched)
    std::vector<int64_t> cbase;          // (a chunk's current contents in the slot's input, or -1)
    WriteSlot* slot = nullptr;
    PartBufs bufs;                       // (its GPU buffers: din, unc, work, comp, temp, packed, dops; see PartBufs)
    uint64_t lentNeed = 0;               // (their bytes laid out in lent memory)
    bool begun = false, filed = false;   // (its chunks' GPU work queued: stage A; its files written: stage C)
    // its GPU work's ends (the compressed sizes back, the stored chunks back), and for
    // CPPZARR_GPU_PROFILE its start and the ends of putting the chunks together, compressing and
    // putting the stored chunks together
    CUevent ev[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    uint64_t nst = 0;                    // streams compressed
    uint64_t resAt[3] = {0, 0, 0};       // (in the slot's work buffer: sizes, statuses, nonzero flags)
    uint64_t baseAt = 0;                 // (in the slot's input: the chunks' current contents)
    std::vector<uint8_t> zero;           // all zero, left out (sparse writes)
    std::vector<uint64_t> at, size;      // each chunk's place and bytes in the slot's stored chunks
    uint64_t stored = 0;
};

// A shard a GPU write stores whole (not a crop write, which keeps the inner chunks it does not
// touch: those go through parallelWriteZarr): its inner chunks appended to its file part by part,
// in order, each part's run of them at once, and its index written after its last one, as
// parallelWriteZarr writes a shard (the index at its start or end, with its CRC32C; a temporary file
// moved into place with useUuid)
struct ShardFile {
    std::string path, writePath;
    bool opened = false, done = false;
    uint64_t bytes = 0;
    std::vector<uint64_t> index;
    int64_t left = 0;              // its touched inner chunks not yet appended
#ifdef _WIN32
    std::ofstream f;
#else
    int fd = -1;
#endif
    // Opens its file (making its folder first if it is missing), with room for an index at the start
    bool open(const uint64_t room){
#ifdef _WIN32
        openPath(f, writePath, std::ios::binary | std::ios::trunc);
        if(!f.is_open()){
            const size_t slash = writePath.find_last_of("/\\");
            if(slash != std::string::npos) mkdirRecursive(writePath.substr(0, slash).c_str());
            f.clear();
            openPath(f, writePath, std::ios::binary | std::ios::trunc);
        }
        if(!f.is_open()) return false;
#else
        fd = openRetrying(writePath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
        if(fd < 0 && errno == ENOENT){
            const size_t slash = writePath.find_last_of('/');
            if(slash != std::string::npos){
                mkdirRecursive(writePath.substr(0, slash).c_str());
                fd = openRetrying(writePath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
            }
        }
        if(fd < 0) return false;
#endif
        opened = true;
        bytes = room;
        if(room){
            const std::vector<uint8_t> zeros(room, 0);
            return append({{zeros.data(), room}});
        }
        return true;
    }
    // Appends pieces of memory, in order (writev: no copy of them is made)
    bool append(const std::vector<std::pair<const uint8_t*, uint64_t>> &pieces){
#ifdef _WIN32
        for(const auto &q : pieces) f.write(reinterpret_cast<const char*>(q.first), (std::streamsize)q.second);
        return (bool)f;
#else
        std::vector<iovec> iov(pieces.size());
        for(size_t i = 0; i < pieces.size(); i++){
            iov[i].iov_base = const_cast<uint8_t*>(pieces[i].first);
            iov[i].iov_len = (size_t)pieces[i].second;
        }
        size_t i = 0;
        while(i < iov.size()){
            if(!iov[i].iov_len){
                i++;
                continue;
            }
            const ssize_t w = writev(fd, iov.data()+i, (int)std::min<size_t>(iov.size()-i, IOV_MAX));
            if(w < 0){
                if(errno == EINTR) continue;
                return false;
            }
            // (past what was written: whole pieces, and the start of the next)
            for(size_t left = (size_t)w; left && i < iov.size(); ){
                const size_t m = std::min(left, iov[i].iov_len);
                iov[i].iov_base = static_cast<uint8_t*>(iov[i].iov_base)+m;
                iov[i].iov_len -= m;
                left -= m;
                if(!iov[i].iov_len) i++;
            }
        }
        return true;
#endif
    }
    // Writes its index (and its CRC32C) after its inner chunks or in the room at its start, closes it
    bool finish(const bool atStart, const bool checksum){
        const uint32_t crc = crc32c(reinterpret_cast<const uint8_t*>(index.data()), index.size()*sizeof(uint64_t));
        std::vector<std::pair<const uint8_t*, uint64_t>> tail{{reinterpret_cast<const uint8_t*>(index.data()), index.size()*sizeof(uint64_t)}};
        if(checksum) tail.push_back({reinterpret_cast<const uint8_t*>(&crc), sizeof(crc)});
        bool ok = true;
#ifdef _WIN32
        if(atStart) f.seekp(0, std::ios::beg);
        ok = append(tail);
        f.close();
        ok = ok && (bool)f;
#else
        if(atStart){
            uint64_t at = 0;
            for(const auto &q : tail){
                for(uint64_t done = 0; done < q.second && ok; ){
                    const ssize_t w = pwrite(fd, q.first+done, (size_t)(q.second-done), (off_t)(at+done));
                    if(w < 0 && errno == EINTR) continue;
                    if(w <= 0) ok = false;
                    else done += (uint64_t)w;
                }
                at += q.second;
            }
        }
        else ok = append(tail);
        if(::close(fd) != 0) ok = false;
        fd = -1;
#endif
        opened = false;
        return ok;
    }
    // (after an error: closed, and a temporary file removed)
    void abandon(const bool tmp){
#ifdef _WIN32
        if(opened) f.close();
#else
        if(fd >= 0) ::close(fd);
        fd = -1;
#endif
        if(opened && tmp) removePath(writePath);
        opened = false;
    }
};

// What CPPZARR_GPU_PROFILE prints about a write
struct WriteStats {
    uint64_t chunks = 0, inBytes = 0, outBytes = 0, again = 0;
    size_t parts = 0;
    double plan = 0, prep = 0, layout = 0, files = 0, wait = 0;
    float gpu[4] = {0, 0, 0, 0};   // (put together, compress, stored chunks put together, copied to the host)
};

}  // namespace

bool gpuWriteAvailable(std::string &why){
    return gpuReadAvailable(why);
}

uint8_t gpuWriteZarr(zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                     const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                     const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                     const bool crop, const bool sparse, void* stream){
    return gpuWriteZarr(Zarr, data, startCoords, endCoords, writeShape, inStrides, bits, useUuid, crop, sparse, stream, nullptr);
}

// The write itself (gpuWriteZarr, below, around it): end, its context once known and how many slots it set aside
static uint8_t gpuWriteZarrCall(zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                                const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                                const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                                const bool crop, const bool sparse, void* stream, GpuZarrScratch* scratch,
                                const CallerFacts* handed, CallEnd &end);

// (handed: those of the thread that called gpuWriteZarr, where a forked child hands the write to its helper thread; else null)
static uint8_t gpuWriteZarrFor(const CallerFacts* handed, zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                               const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                               const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                               const bool crop, const bool sparse, void* stream, GpuZarrScratch* scratch){
    // (as gpuReadZarr: a write whose error says its work may still run but set no slot aside, or from which an exception
    // escaped once its context was known, marks that context "cannot tell"; a safety net, as there: the write's work is
    // queued only on the streams of slots it then marks used (streamOf), which are set aside when that work may still
    // run. In a child made by fork() the write runs on the child's helper thread, inside this function called there,
    // which marks it)
    CallEnd end;
    try{
        const uint8_t r = gpuWriteZarrCall(Zarr, data, startCoords, endCoords, writeShape, inStrides, bits, useUuid, crop, sparse,
                                           stream, scratch, handed, end);
        if(r && end.cx && !end.setAside && saysWorkMayRun(Zarr.get_errString())){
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

uint8_t gpuWriteZarr(zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                     const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                     const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                     const bool crop, const bool sparse, void* stream, GpuZarrScratch* scratch){
    return gpuWriteZarrFor(nullptr, Zarr, data, startCoords, endCoords, writeShape, inStrides, bits, useUuid, crop, sparse, stream, scratch);
}

static uint8_t gpuWriteZarrCall(zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                                const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                                const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                                const bool crop, const bool sparse, void* stream, GpuZarrScratch* scratch,
                                const CallerFacts* handed, CallEnd &end){
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        uint8_t r = 1;
        std::string no;
        const CallerFacts mine = callerFacts(lenderOf(scratch) ? api(&no) : nullptr, scratch);
        ForkSafety::get().onRegionThread([&]{
            r = gpuWriteZarrFor(&mine, Zarr, data, startCoords, endCoords, writeShape, inStrides, bits, useUuid, crop, sparse, stream, scratch);
        });
        return r;
    }
    if(scratch){ scratch->needed = 0; scratch->used = 0; scratch->least = 0; scratch->startShort = false; scratch->tight = false; }
    std::string why;
    const Api* a = api(&why);
    if(!a){
        Zarr.set_errString(gpuText("GPU writes are not available: "+why)+"\n");
        return 1;
    }
    const CallerFacts facts = handed ? *handed : callerFacts(a, scratch);
    const CallInFlight inFlight(a);
    // (counted as under way in its context once that is known, after its entry gate: see CtxCall)
    CtxCall ctxCall;
    // (the thread's capture mode relaxed for the call, so that it runs beside a CUDA graph capture and leaves it
    // valid: see CaptureRelaxed)
    const CaptureRelaxed relaxed(a);
    const uint64_t nDims = Zarr.get_ndims();
    if(writeShape.size() != nDims || inStrides.size() != nDims || startCoords.size() != nDims || endCoords.size() != nDims){
        Zarr.set_errString("The input has "+std::to_string(writeShape.size())+" dimensions and "+
                           std::to_string(inStrides.size())+" strides but the array has "+std::to_string(nDims)+" dimensions\n");
        return 1;
    }
    if(nDims == 0 && Zarr.get_shard()){
        Zarr.set_errString("Sharding is not supported for 0-dimensional arrays\n");
        return 1;
    }
    const std::string compressor = Zarr.get_compressor();
    if(compressor != "none" && compressor != "blosc" && compressor != "gzip" && compressor != "zstd"){
        Zarr.set_errString("Writing arrays with the \""+Zarr.get_cname()+"\" compressor is not supported\n");
        return 1;
    }
    if(oppositeEndianness(Zarr.get_dtype())){
        Zarr.set_errString("Writing arrays of data type \""+Zarr.get_dtype()+"\" (opposite byte order) is not supported\n");
        return 1;
    }
    const uint64_t ts = bits/8;
    if(ts < 1 || ts > 16 || dtypeInfo(Zarr.get_dtype()).bytes != ts){
        Zarr.set_errString("The data's elements are "+std::to_string(ts)+" bytes, not the array's \""+Zarr.get_dtype()+"\" elements\n");
        return 1;
    }
    for(uint64_t d = 0; d < nDims; d++){
        if(endCoords[d] > Zarr.get_shape(d) || startCoords[d] >= endCoords[d] || endCoords[d]-startCoords[d] != writeShape[d]){
            Zarr.set_errString("The region to write is outside the array, or not the data's shape, on axis "+std::to_string(d)+"\n");
            return 1;
        }
    }
    const bool prof = profileOn();
    const auto t0 = std::chrono::steady_clock::now();
    auto now = [&](){ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t0).count(); };
    WriteStats stats;

    bool pushed = false;
    Ctx*& cx = end.cx;
    std::vector<WriteSlot*> slots;
    // (whether work of the write was queued on each slot's stream: a slot whose work may still run is set aside)
    std::vector<uint8_t> slotUsed(2, 0);
    // (the buffers the write's slots outgrew, GPU and pinned host memory: freed as the write ends, see freeOrKeep)
    std::vector<uint64_t> laterDev, laterHost;
    std::deque<Part> parts;
    // A write that the GPU lacks the memory for goes on "tight" (see the parts, below). noMemory: it failed for want
    // of GPU memory, and gives back its slots' GPU buffers as it ends; freedIdle: whether the library's idle buffers
    // were freed for it the last time it made room; turn: its waits for the other calls under way
    bool tight = false, noMemory = false, freedIdle = false, waited = false;
    // (partCap: the size the write's parts are cut to while it is short of GPU memory, 0 while they are as planned: see
    // the parts, below)
    uint64_t partCap = 0;
    // (gateWaited: the seconds it waited at its entry for a call short of GPU memory, for the profile)
    double gateWaited = 0;
    // (droppedOwn: whether its slots' buffers were let go while no other call was under way: a write whose first shortfall
    // came beside another call keeps those of the slot it goes on in, and lets them go at a later one, see beginPart)
    bool droppedOwn = false;
    RoomTurn turn(a);
    // (a write whose compressor's start finds no room before any of its parts is queued goes through host memory, and so
    // does one whose smallest part has none (smallest), at any part: thrown from a part's stage A or ladder to where the
    // parts begin; startTries: the parts tried again because the memory came back while the start lacked it)
    struct ToHost { std::string why; bool smallest; };
    int startTries = 0;
    // GPU memory lent to the write (scratch, see GpuZarrScratch): its two slots' parts' places in it (owners 1 and 2), and
    // what they needed; lending: a scratch whose call makes no buffers of its own to keep (keep false). mine: the buffers
    // the write made for itself alone, by slot (freed at its end, never put in a slot)
    Lent lent;
    const bool lending = scratch && !scratch->keep;
    // (asked: a call that passed lent memory and may be asked or answered as one for nvCOMP's start or a setup, not one
    // whose caller says its allocators cache nothing (GpuZarrScratch's item 10, gpureadzarr.h); lending still decides the
    // block and its layout. startShortCpu: the write went through host memory for want of nvCOMP's start (the
    // scratch's startShort, item 11))
    const bool asked = scratch && !scratch->nothingCached;
    bool startShortCpu = false;
    PartBufs mine[2];
    mine[0].from = mine[1].from = 2;
    auto dropMine = [&](const size_t i){
        for(int k = 0; k < 7; k++) if(mine[i].p[k]){ laterDev.push_back((uint64_t)mine[i].p[k]); mine[i].p[k] = 0; mine[i].b[k] = 0; }
    };
    // A part's (or the slabs') GPU buffers in slot i, of the sizes need[0..n) (the slot's fields ptr, have): lent memory when
    // they fit it, else the slot's own (made and kept, see reserveDevice), or with lending the slot's own when they hold
    // them already, else the write's own (made for it alone, freed at its end). Throws NoGpuMemory as reserveDevice.
    // g: as reserveDevice's (what nvCOMP's start in the context must find free beyond them, and the guard, taken where a
    // buffer must grow or the compressor has not started, and left held; see Ctx's nvComp).
    auto partBuffers = [&](PartBufs &v, uint64_t &lentNeed, const size_t i, CUdeviceptr* const* ptr, size_t* const* have,
                           const size_t* need, const size_t n, const GrowPlan &g, const bool planned = true){
        lentNeed = lentBytes(need, n);
        lent.want(i+1, lentNeed, planned);
        const CUdeviceptr at = scratch ? lent.take(i+1, lentNeed) : 0;
        if(at){
            layOut(v, at, need, n);
            startReady(a, *cx, g);
            return;
        }
        bool holds = true;
        for(size_t k = 0; k < n; k++) holds = holds && need[k] <= *have[k];
        // (in a context marked "cannot tell", which frees nothing, the slot's own as with keep: see gpuReadZarr's parts)
        if(!scratch || scratch->keep || holds || cx->cannotTell.load()){
            reserveDevice(a, *cx, ptr, have, need, n, tight, laterDev, laterHost, freedIdle, g);
            for(size_t k = 0; k < n; k++){ v.p[k] = *ptr[k]; v.b[k] = *have[k]; }
            v.from = 0;
            return;
        }
        CUdeviceptr* const mp[7] = {&mine[i].p[0], &mine[i].p[1], &mine[i].p[2], &mine[i].p[3], &mine[i].p[4], &mine[i].p[5], &mine[i].p[6]};
        size_t* const mh[7] = {&mine[i].b[0], &mine[i].b[1], &mine[i].b[2], &mine[i].b[3], &mine[i].b[4], &mine[i].b[5], &mine[i].b[6]};
        reserveDevice(a, *cx, mp, mh, need, n, tight, laterDev, laterHost, freedIdle, g);
        v = mine[i];
    };
    auto report = [&](){
        if(!scratch) return;
        scratch->needed = lent.needed;
        scratch->used = lent.used;
        scratch->least = lent.part;
        scratch->startShort = startShortCpu;
        scratch->tight = tight;
    };
    // The time limit of the write's own GPU work (CPPZARR_GPU_TIMEOUT: by default 30 s and 1 s per 50 MB of the
    // write's data, 0 for none), timed from when the work the caller queued on the stream before the call is done
    // (callerDone, recorded as the call starts); lostWhy: why the write's GPU work may still run when the call
    // returns (a timeout, or a wait that ended in a CUDA error), which then starts its error
    uint64_t dataBytes = ts;
    for(uint64_t d = 0; d < nDims; d++) dataBytes *= writeShape[d];
    const double timeoutDflt = 30.0+(double)dataBytes/50e6, timeout = gpuTimeout(a, timeoutDflt);
    CUevent callerDone = nullptr;
    std::string lostWhy;
    // (whether the write has queued work on its slots' streams: without, an error waits for nothing; allDone: all of
    // it waited for already, as at the end of a write that worked; ownWork: whether any of it is work of its own, which
    // reads the data, and not only the streams' waits for the caller's event: without, an error whose wait fails does
    // not say that work may still read the data)
    bool queued = false, allDone = false, ownWork = false;
    // (whether the write took its slots: a write that took none outgrew no buffer, and frees nothing at its end, see
    // freeOrKeep)
    bool tookSlots = false;
    // The stream of slot i, which the write's work in that slot goes on (never on the caller's stream): the first time,
    // it waits for the caller's work before the call (callerDone). Made as setup: short of GPU memory, NoGpuMemory (a
    // part's, see beginPart; the slabs', see setupWithRoom)
    auto streamOf = [&](const size_t i){
        if(!slotUsed[i]){
            queued = true;
            slotStream(a, *slots[i], callerDone);
            slotUsed[i] = 1;
        }
        return slots[i]->stream;
    };
    // Waits for the write's GPU work up to ev (lostWhy set when it may still run)
    auto wait = [&](CUevent ev){
        try{ waitFor(a, ev, timeout, "write", callerDone); }
        catch(const std::exception &e){
            lostWhy = e.what();
            throw;
        }
    };
    // (before a free of the write's that may follow growBegin's kernel, which does nothing, queued on slot i's stream: after a
    // part's buffers were refused, in a tight part between its compressor's start and its buffers, and where the write turns
    // to host memory. The stream's end, with the write's time limit: a free would wait for it without one, holding the
    // context's lock. Asked first: the wait makes an event, which a driver short of memory may refuse)
    auto kernelDone = [&](const size_t i){
        if(!slotUsed[i] || !slots[i]->stream || !a->cuStreamQuery(slots[i]->stream)) return;
        lostWhy = waitForStreams(a, &slots[i]->stream, 1, timeout, "write", callerDone, ownWork);
        if(!lostWhy.empty()) throw Fail(lostWhy);
    };
    int setAsideCount = 0;
    // At the end, and after an error: the GPU work queued so far on the slots' streams ends before the slots are
    // given back, waited for with the same limit, one for both (never without one): if it does not end in time, or the
    // wait ends in a CUDA error, the slots it used are set aside until it ends (see lostWorkPendingLocked). The
    // buffers the write outgrew are freed or kept, and the context is popped.
    auto release = [&](){
        if(pushed && queued && !allDone && lostWhy.empty()){
            CUstream st[2] = {nullptr, nullptr};
            size_t n = 0;
            for(size_t i = 0; i < slots.size() && i < 2; i++) if(slotUsed[i] && slots[i]->stream) st[n++] = slots[i]->stream;
            lostWhy = waitForStreams(a, st, n, timeout, "write", callerDone, ownWork);
        }
        for(auto &p : parts) for(CUevent &e : p.ev) if(e){ a->cuEventDestroy(e); e = nullptr; }
        if(cx){
            std::lock_guard<std::mutex> g(cx->m);
            for(size_t i = 0; i < slots.size(); i++){
                if(!lostWhy.empty() && slotUsed[i]){
                    setAside(a, *cx, *slots[i]);
                    setAsideCount++;
                    end.setAside++;
                }
                else{
                    // (a write that failed for want of GPU memory keeps none: its slots' GPU buffers go with the
                    // ones it outgrew; but in a context marked "cannot tell", which frees nothing, its slots keep them,
                    // see keepsBuffers)
                    if(noMemory && !keepsBuffers(*cx)) dropDevice(*slots[i], laterDev);
                    slots[i]->busy = false;
                }
            }
        }
        slots.clear();
        // (the buffers the write made for itself go with the ones it outgrew: while work that may still use them may run, a
        // slot of the context is set aside, and freeOrKeep keeps them in the context's list until no slot is)
        dropMine(0);
        dropMine(1);
        // (after a failure for want of GPU memory, with the idle slots' GPU buffers when they are freed now)
        if(cx && tookSlots) freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, noMemory && lostWhy.empty(), &ctxCall);
        report();
        if(callerDone){ a->cuEventDestroy(callerDone); callerDone = nullptr; }
        if(pushed){ CUcontext c; a->cuCtxPopCurrent(&c); }
        pushed = false;
    };
    try{
        if(!isGpuMemory(a, data)) throw Fail("The data to write to "+Zarr.get_fileName()+" is not GPU memory");
        ck(a, a->cuCtxPushCurrent(memoryContext(a, data)), "cuCtxPushCurrent");
        pushed = true;
        CUcontext ctx = nullptr;
        ck(a, a->cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
        // (lent memory that is not device memory of the data's context: fails here, with nothing queued)
        if(scratch && scratch->base && scratch->bytes){
            std::string w;
            if(!lentMemoryOk(a, scratch->base, scratch->bytes, ctx, w)) throw Fail("The GPU memory lent to this write (GpuZarrScratch) "+w);
            lent.set(scratch->base, scratch->bytes);
        }
        // (a stream that is being captured into a CUDA graph, or the legacy default stream beside such a capture of a
        // stream that synchronizes with it: fails here, with nothing set up or queued and the capture as it was)
        checkCallerStream(a, (CUstream)stream, "write");
        // (fails at once while the work of an earlier call that timed out may still run in this context: see
        // lostWorkPendingLocked)
        cx = &context(a, ctx);
        // (while another call in the context waits for its turn for want of GPU memory, this one waits for it first, up to
        // its own time limit, that of its GPU work: CPPZARR_GPU_TIMEOUT, by default 30 s and 1 s per 50 MB of its data; see
        // roomGate)
        if(cx->roomWanted.load() > 0){
            const auto tg = std::chrono::steady_clock::now();
            roomGate(*cx, gateSeconds(timeout, timeoutDflt));
            gateWaited = std::chrono::duration<double>(std::chrono::steady_clock::now()-tg).count();
            // (a capture begun on its stream meanwhile is refused before anything is recorded there)
            checkCallerStream(a, (CUstream)stream, "write");
            cx = &context(a, ctx);
        }
        ctxCall.enter(*cx);
        if(lenderOf(scratch)) cx->callerContext = facts.context;
        // (before anything else on the caller's stream, the only thing the write queues there: its slots' streams wait
        // for it, see timeout)
        // (made as setup, short of GPU memory as a part is: see setupWithRoom)
        setupWithRoom(a, *cx, [&](){
            CUevent e = nullptr;
            ckSetup(a, a->cuEventCreate(&e, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            callerDone = e;
        }, [](std::vector<uint64_t>&){}, turn, timeout, "write", false, laterDev, laterHost, freedIdle, noMemory, lending, lent.room(),
           asked);
        ck(a, a->cuEventRecord(callerDone, (CUstream)stream), "cuEventRecord");
        slots.push_back(&takeWriteSlot(*cx));
        slots.push_back(&takeWriteSlot(*cx));
        tookSlots = true;

        // ---- the chunks: the (inner) chunk shape, its storage order, the fill value
        const bool sharded = Zarr.get_shard();
        std::vector<uint64_t> chunkDims(nDims), cps(nDims, 1);
        uint64_t celems = 1;
        for(uint64_t d = 0; d < nDims; d++){
            chunkDims[d] = sharded ? Zarr.get_chunk_shape(d) : Zarr.get_chunks(d);
            if(sharded) cps[d] = (Zarr.get_chunks(d)+chunkDims[d]-1)/chunkDims[d];
            celems *= chunkDims[d];
        }
        const uint64_t sB = celems*ts;
        if(compressor == "blosc" && sB > (uint64_t)BLOSC_MAX_BUFFERSIZE)
            throw Fail("Chunk is too large for the \""+Zarr.get_cname()+"\" compressor: "+std::to_string(sB)+" bytes exceeds the "
                       "blosc limit of "+std::to_string((uint64_t)BLOSC_MAX_BUFFERSIZE)+" bytes (~2 GB). Reduce the chunk size, or use "
                       "the gzip compressor.");
        const std::vector<uint64_t> axes = Zarr.get_chunkAxisOrder();
        uint8_t fillElem[16] = {0};
        fillValueElement(Zarr.get_fill_value(), Zarr.get_dtype(), fillElem);
        uint64_t fillLo = 0, fillHi = 0;
        {
            uint8_t f[16] = {0};
            memcpy(f, fillElem, ts);
            memcpy(&fillLo, f, 8);
            memcpy(&fillHi, f+8, 8);
        }
        // (sparse writes leave out all-zero chunks, when that is how a missing chunk reads back)
        const bool zeroRule = sparse && fillValueIsZero(Zarr.get_fill_value(), Zarr.get_dtype());
        const bool chunkChecksum = Zarr.get_chunkChecksum();
        const uint64_t shuffle = Zarr.get_shuffle();
        const int bloscShuffle = Zarr.get_zarr_format() != 3 || shuffle > 2 ? BLOSC_SHUFFLE : (int)shuffle;

        // ---- how the GPU stores them (or, for codecs it does not compress, that a copy of the
        // region in host memory is written by parallelWriteZarr)
        uint64_t align = 16;
        Layout L;
        std::string notOnGpu;
        bool onGpu = makeLayout(Zarr, ts, celems, bloscShuffle, align, L, notOnGpu);
        // (CPPZARR_GPU_WRITE_HOST=1: always through host memory, for testing)
        if(envOn("CPPZARR_GPU_WRITE_HOST")){
            onGpu = false;
            notOnGpu = "CPPZARR_GPU_WRITE_HOST is set";
        }
        NvcompOpts opts{};
        if(onGpu && L.codec >= 0){
            // nvCOMP, loaded only now, when a write would compress with it. Without it (not found, or a
            // version other than 5 or 6) the chunks are compressed on the host, as for the codecs the GPU
            // does not compress, which the first read or write of the process to do so says once on
            // stderr; with CPPZARR_GPU_STRICT=1 the write fails instead
            std::string nvWhy;
            // (and that it runs on this GPU: a CUDA 13 build does not on a Volta one)
            if(!a->nvcomp(&nvWhy) || !nvcompRunsOn(a, cx->cc, nvWhy)){
                if(envOn("CPPZARR_GPU_STRICT"))
                    throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and the chunks of "+Zarr.get_fileName()+" would be compressed on the CPU: "
                               "nvCOMP is not available ("+nvWhy+")");
                a->noteNoNvcomp(nvWhy);
                onGpu = false;
                notOnGpu = "nvCOMP is not available: "+nvWhy;
            }
            else if(!a->nv.compressAsync[L.codec]){
                onGpu = false;
                notOnGpu = "the nvCOMP loaded ("+a->nvcompPath+") does not compress "+
                           (L.kind == 2 ? std::string("zstd") : "blosc's \""+Zarr.get_cname()+"\" streams");
            }
            else{
                NvcompAlignments al{1, 1, 1};
                if(!a->nv.compAlignments[L.codec](opts, &al)){
                    const uint64_t need = std::max<uint64_t>({16, al.input, al.output, al.temp});
                    if(need > align){
                        align = need;
                        L = Layout();
                        onGpu = makeLayout(Zarr, ts, celems, bloscShuffle, align, L, notOnGpu);
                    }
                }
            }
        }
        // nvCOMP's compressor in this context (see Ctx's nvComp): one whose start failed here is as no nvCOMP; before its
        // first use here the device must have nvStartNeed free, after the write's own slots' buffers (when no other call
        // is under way) and the context's idle ones were freed (a strict write waits once for the other calls first),
        // else this write is compressed on the host, said once on stderr (with CPPZARR_GPU_STRICT it fails), and calls
        // here do not run that ladder again for 1 s (they ask the free memory only). A write that passed lent memory is
        // first asked, once for each compressor and context, to give its allocator's cache back (giveBackKinds), and runs
        // that ladder within the second too while it may still be asked (giveBackOpen)
        if(onGpu && L.codec >= 0){
            std::string why;
            // (foundShort: the start found short of GPU memory, by the ladder or within the short second)
            bool foundShort = false;
            const int st = cx->nvComp[L.codec].load();
            if(st == NvCannotStart) why = nvCannotStartWhy(nvPartName(L.codec, false));
            else if(st == NvNotUsed){
                const uint64_t need = nvStartNeed(*cx, false);
                uint64_t freeB = freeGpuMemory(a);
                if(freeB && freeB < need && (!nvShortNow(*cx) || giveBackOpen(a, *cx, asked, nullptr, L.codec))){
                    // (room, with nothing of the write queued: its own slots' GPU buffers let go (into the context's list
                    // while other calls are under way) and the idle ones freed; then a strict write waits once for the other
                    // calls, as RoomTurn wants, holding none of its buffers; kept in a context marked "cannot tell", see
                    // keepsBuffers)
                    if(!keepsBuffers(*cx)){
                        dropDevice(*slots[0], laterDev);
                        dropDevice(*slots[1], laterDev);
                    }
                    freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                    freeB = freeGpuMemory(a);
                    if(freeB && freeB < need && envOn("CPPZARR_GPU_STRICT") && !waited){
                        waited = true;
                        // (as at its first part, which then does not wait again)
                        turn.waitedAt = 0;
                        if(turn.wait(*cx, timeout)) freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        freeB = freeGpuMemory(a);
                    }
                    turn.lowerGate();
                    if(freeB && freeB < need){
                        // (b) the sized error with the give-back words, the window not started (a call asked does not
                        // start it: the call made once more asks the driver again)
                        const std::string kinds = giveBackKinds(a, *cx, asked, nullptr, L.codec);
                        if(!kinds.empty()){
                            noMemory = true;
                            throw Fail(noMemoryText(a, cx, "write", NoGpuMemory(need, freeB, false, false, need), freedIdle, false, false, lending,
                                                    lent.room(), asked)+giveBackWords(kinds));
                        }
                        // (the window starts only when this ladder ran: calls within it ask the free memory alone)
                        nvShortFor(*cx, 1.0);
                    }
                }
                if(freeB && freeB < need){
                    why = nvStartShortWhy(need, need, freeB);
                    foundShort = true;
                }
            }
            if(!why.empty()){
                if(envOn("CPPZARR_GPU_STRICT"))
                    throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and the chunks of "+Zarr.get_fileName()+" would be compressed on "
                               "the CPU: nvCOMP is not available ("+why+")");
                a->noteNoNvcomp(why);
                onGpu = false;
                notOnGpu = "nvCOMP is not available: "+why;
                startShortCpu = foundShort;
            }
        }
        uint64_t outSlot = 0;
        if(onGpu && L.codec >= 0){
            size_t maxOut = 0;
            const int mr = a->nv.compMaxOutput[L.codec](L.maxLen, opts, &maxOut);
            if(mr) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP could not size its compressed streams (status "+std::to_string(mr)+")");
            outSlot = (maxOut+align-1)/align*align;
        }
        // the region's geometry, the same for every part (before each part's tables in its input):
        // the input's element strides, the region's start and shape, the array's shape, the
        // chunk's dimensions in storage order, slowest first, and their array axes
        const uint64_t nd1 = std::max<uint64_t>(nDims, 1);
        std::vector<int64_t> geo(5*nd1, 0);
        std::vector<int32_t> saxis(nd1, 0);
        for(uint64_t d = 0; d < nDims; d++){
            geo[d] = (int64_t)inStrides[d];
            geo[nd1+d] = (int64_t)startCoords[d];
            geo[2*nd1+d] = (int64_t)writeShape[d];
            geo[3*nd1+d] = (int64_t)Zarr.get_shape(d);
            geo[4*nd1+d] = (int64_t)chunkDims[axes[d]];
            saxis[d] = (int32_t)axes[d];
        }
        const uint64_t saxisAt = al16(8*geo.size()), geoBytes = saxisAt+al16(4*saxis.size());

        // Puts chunks together (cz_gather): nch chunks of chunkElems elements, their origins, places
        // in out and current contents in base at corg, cout and cbase, the geometry at geoAt; on g's stream
        auto gather = [&](const CUdeviceptr geoAt, const CUdeviceptr corg, const CUdeviceptr cout, const CUdeviceptr cbase,
                          const CUdeviceptr base, const CUdeviceptr out, const CUdeviceptr nonzero, const uint64_t nch,
                          const uint64_t chunkElems, const uint64_t be, const uint64_t nblocks, const uint64_t bstride,
                          const uint64_t pstride, int shuf, int split, int fillpast, const GrowPlan &g){
            if(!nch) return;
            CUdeviceptr pin = (CUdeviceptr)(uintptr_t)data, pistride = geoAt, pwstart = geoAt+8*nd1, pwshape = geoAt+16*nd1;
            CUdeviceptr pashape = geoAt+24*nd1, psdims = geoAt+32*nd1, psaxis = geoAt+saxisAt;
            CUdeviceptr pcorg = corg, pcout = cout, pcbase = cbase, pbase = base, pout = out, pnz = nonzero;
            unsigned long long ce = chunkElems, bel = be, nb = nblocks, bs = bstride, ps = pstride, lo = fillLo, hi = fillHi;
            // (about 8K elements to a thread block)
            int pieces = (int)std::min<uint64_t>({std::max<uint64_t>(1, (chunkElems+8191)/8192), 4096,
                                                  std::max<uint64_t>(1, 0x7fffffffULL/nch)});
            int ndv = (int)nDims, tsv = (int)ts;
            void* args[] = {&pin, &pistride, &pwstart, &pwshape, &pashape, &psdims, &psaxis, &pcorg, &pcout, &pcbase, &pbase, &pout,
                            &pnz, &ce, &bel, &nb, &bs, &ps, &pieces, &ndv, &tsv, &shuf, &split, &fillpast, &lo, &hi};
            const bool small = chunkElems+1024 < 0xffffffffULL;
            launchKernel(a, *cx, g, small ? cx->gather32 : cx->gather64, (unsigned)(nch*(uint64_t)pieces), args, "cuLaunchKernel (gather)");
        };

        // ---- the region copied to host memory in F order, in slabs along its last axis (each
        // put together on the GPU), then written as parallelWriteZarr writes it: for codecs the GPU does not compress,
        // without nvCOMP, for a write whose compressor's start finds no room before any of its parts is queued, and for one
        // whose smallest part has none (direct). Data without gaps needs no slab: direct, or where the GPU lacks the memory
        // for one, it is copied as it lies, which takes no GPU memory
        bool direct = false;
        // (whether the host has room, beside what is held now, for the data and the two buffers of a chunk's size that
        // parallelWriteZarr has for each thread, of no more threads than chunks. Asked by a write that lacks the GPU memory
        // for its smallest part, or for a slab: without that room it keeps its error, rather than have the system end the
        // process)
        uint64_t hostBytes = ts;
        for(uint64_t d = 0; d < nDims; d++) hostBytes *= writeShape[d];
        auto hostHasRoom = [&](){
            const uint64_t left = hostMemoryLeft();
            const uint64_t threads = std::min<uint64_t>((uint64_t)std::max(1, cppzarrCallThreads()), std::max<uint64_t>(1, Zarr.get_numChunks()));
            return hostBytes <= left && threads <= (left-hostBytes)/(2*celems*ts);
        };
        auto hostWrite = [&]() -> uint8_t {
            uint64_t elems = 1;
            for(uint64_t d = 0; d < nDims; d++) elems *= writeShape[d];
            const uint64_t depth = nDims ? writeShape[nDims-1] : 1, plane = elems/depth;
            std::unique_ptr<uint8_t[]> host(new (std::nothrow) uint8_t[std::max<uint64_t>(elems*ts, 1)]);
            if(!host) throw Fail(std::string(direct ? CPPZARR_GPU_ERROR_PREFIX : "")+"Not enough host memory to write "+Zarr.get_fileName()+" from the GPU ("+std::to_string(elems*ts >> 20)+
                                 " MiB, through host memory: "+notOnGpu+")");
            // (not for a write lent memory where its slabs lack it: its caller lends it more, or calls again with none; nor for
            // a strict one, which fails there as before)
            std::vector<uint64_t> hStrides;
            const bool dense = isDense(writeShape, inStrides, hStrides);
            direct = direct && dense;
            uint64_t per = std::max<uint64_t>(1, std::min<uint64_t>(depth, (uint64_t(256) << 20)/std::max<uint64_t>(plane*ts, 1)));
            WriteSlot &sl = *slots[0];
            // (its stream made as setup: see setupWithRoom)
            setupWithRoom(a, *cx, [&](){ streamOf(0); }, [&](std::vector<uint64_t> &dev){ dropDevice(*slots[0], dev); dropDevice(*slots[1], dev); },
                          turn, timeout, "write", false, laterDev, laterHost, freedIdle, noMemory, lending, lent.room(), asked);
            const CUstream s = streamOf(0);
            // (a slab is one chunk of the region's shape, k deep, with F order's storage order)
            std::vector<int64_t> g(geo);
            std::vector<int32_t> ax(saxis);
            for(uint64_t k = 0; k < nDims; k++){
                ax[k] = (int32_t)(nDims-1-k);
                g[4*nd1+k] = (int64_t)writeShape[nDims-1-k];
            }
            const uint64_t corgAt = geoBytes, coutAt = corgAt+al16(8*nd1), cbaseAt = coutAt+16, tabBytes = cbaseAt+16;
            growPinnedLater(a, sl.hin, sl.hinBytes, tabBytes, 0, laterHost);
            // (the slabs' GPU buffers, made before any slab is queued. A GPU that lacks the memory for them:
            // the idle slots' buffers freed when no other call is under way, then thinner slabs,
            // halved down to one plane, then once the end of the other calls under way: as for the parts, below)
            PartBufs v;
            uint64_t vNeed = 0;
            const uint64_t per0 = per;
            NvStartGuard guard;
            const GrowPlan grow{nullptr, -1, s, timeout, timeoutDflt, turn.waits, guard, nullptr, nullptr};
            while(!direct){
                const size_t need[3] = {(size_t)tabBytes, (size_t)(per*plane*ts), 16};
                CUdeviceptr* const ptr[3] = {&sl.din, &sl.unc, &sl.work};
                size_t* const have[3] = {&sl.dinBytes, &sl.uncBytes, &sl.workBytes};
                try{
                    partBuffers(v, vNeed, 0, ptr, have, need, 3, grow, per == per0);
                    guard.release();
                    // (after a wait for its turn: its frees made and its slabs' buffers made, the gate let down)
                    turn.lowerGate();
                    break;
                }
                catch(const NoGpuMemory &e){
                    guard.release();
                    lent.give(1);
                    kernelDone(0);
                    if(!tight){
                        tight = true;
                        continue;
                    }
                    // (its slots' other buffers let go, once, when no other call is under way: the write would fail holding
                    // them, see beginPart)
                    if(!droppedOwn && freesNow(a, *cx)){
                        droppedOwn = true;
                        dropDevice(*slots[0], laterDev);
                        dropDevice(*slots[1], laterDev);
                        dropMine(0);
                        dropMine(1);
                        freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        continue;
                    }
                    // (not for the kernels' own memory: thinner slabs do not help it)
                    if(per > 1 && !e.area){
                        per = (per+1)/2;
                        continue;
                    }
                    if(dense && !scratch && !envOn("CPPZARR_GPU_STRICT") && hostHasRoom()){
                        direct = true;
                        break;
                    }
                    // (also where the write waited at its first part and then turned to the CPU: RoomTurn's onCpuNow)
                    if(turn.mayWait(waited, 0) && (!freedIdle || cx->inFlight.load()-cx->waiting.load() > 1)){
                        waited = true;
                        turn.waitedAt = 0;
                        // (its slots' GPU buffers let go: into the context's list while others are under way; kept in a
                        // context marked "cannot tell", see keepsBuffers)
                        if(!keepsBuffers(*cx)){
                            droppedOwn = true;
                            dropDevice(*slots[0], laterDev);
                            dropDevice(*slots[1], laterDev);
                        }
                        dropMine(0);
                        dropMine(1);
                        freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        if(turn.wait(*cx, timeout)){
                            // (its turn: slabs of their planned size again)
                            per = per0;
                            continue;
                        }
                    }
                    noMemory = true;
                    throw Fail(noMemoryText(a, cx, "write", e, freedIdle, true, false, lending, lent.room(), asked));
                }
            }
            if(direct){
                // (once the caller's work on the data is done: the copy into pageable memory would wait for it with no limit.
                // Nothing else is on the stream)
                turn.lowerGate();
                wait(callerDone);
                ownWork = true;
                ck(a, a->cuMemcpyDtoHAsync(host.get(), (CUdeviceptr)(uintptr_t)data, elems*ts, s), "cuMemcpyDtoHAsync");
            }
            const CUdeviceptr din = v.p[0], unc = v.p[1], work = v.p[2];
            for(uint64_t z0 = 0; z0 < depth && !direct; z0 += per){
                const uint64_t k = std::min(per, depth-z0);
                if(nDims) g[4*nd1] = (int64_t)k;
                std::vector<int64_t> corg(nd1, 0);
                for(uint64_t d = 0; d < nDims; d++) corg[d] = (int64_t)startCoords[d];
                if(nDims) corg[nDims-1] += (int64_t)z0;
                const uint64_t zero = 0;
                const int64_t none = -1;
                memcpy(sl.hin, g.data(), 8*g.size());
                memcpy(sl.hin+saxisAt, ax.data(), 4*ax.size());
                memcpy(sl.hin+corgAt, corg.data(), 8*corg.size());
                memcpy(sl.hin+coutAt, &zero, 8);
                memcpy(sl.hin+cbaseAt, &none, 8);
                ownWork = true;
                ck(a, a->cuMemcpyHtoDAsync(din, sl.hin, tabBytes, s), "cuMemcpyHtoDAsync");
                gather(din, din+corgAt, din+coutAt, din+cbaseAt, din, unc, work, 1, plane*k, plane*k, 1, 0, 0, 0, 0, 0, grow);
                // (the slab put together, waited for with the write's time limit before its copy to host memory,
                // which is pageable: a copy into pageable memory waits inside the driver, with no limit, for the
                // work before it on the stream, and returns once it is done)
                CUevent slab = nullptr;
                ck(a, a->cuEventCreate(&slab, 0x2 /* CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
                try{
                    ck(a, a->cuEventRecord(slab, s), "cuEventRecord");
                    wait(slab);
                }
                catch(...){
                    a->cuEventDestroy(slab);
                    throw;
                }
                a->cuEventDestroy(slab);
                ck(a, a->cuMemcpyDtoHAsync(host.get()+z0*plane*ts, unc, plane*k*ts, s), "cuMemcpyDtoHAsync");
            }
            // (the copies into pageable memory return once done)
            allDone = true;
            release();
            if(!lostWhy.empty()) throw Fail(lostWhy);
            // (its GPU work is done: a call that waits for its turn has it now, not once the files are written)
            turn.end();
            if(!direct){
                uint64_t acc = 1;
                for(uint64_t d = 0; d < nDims; d++){ hStrides[d] = acc; acc *= writeShape[d]; }
            }
            const double h1 = now();
            const uint8_t r = parallelWriteZarr(Zarr, host.get(), startCoords, endCoords, writeShape, hStrides, bits, useUuid, crop, sparse);
            if(prof) fprintf(stderr, "cppzarr GPU write: %s through host memory (%s): copied in %.1f ms, written in %.1f ms%s\n",
                             Zarr.get_fileName().c_str(), notOnGpu.c_str(), h1, now()-h1,
                             direct ? " | with no GPU memory" : !scratch ? "" : v.from == 1 ? " | its slabs in lent memory" : v.from == 2 ? " | its slabs in buffers of its own" :
                             " | its slabs in its slot's buffers");
            return r;
        };
        if(!onGpu) return hostWrite();

        // ---- the chunk list's chunks: their grid coordinates (as set_chunkInfo lists them: chunks,
        // or a sharded array's inner chunks shard by shard, last axis fastest), and the ones the
        // write touches (in a sharded array, as parallelWriteZarr finds them: inner chunks inside
        // the array that the region cuts)
        const int64_t numChunks = (int64_t)Zarr.get_numChunks();
        const int64_t perShard = sharded ? (int64_t)Zarr.get_numChunksPerShard() : 1;
        std::vector<uint64_t> grid((size_t)numChunks*nd1, 0);
        std::vector<uint8_t> touched((size_t)numChunks, 1);
        const int team = std::max(1, omp_get_max_threads());
        {
            std::vector<uint64_t> first(nDims), count(nDims);
            uint64_t nOuter = 1;
            for(uint64_t d = 0; d < nDims; d++){
                const uint64_t extent = cps[d]*chunkDims[d];
                first[d] = startCoords[d]/extent;
                const uint64_t last = endCoords[d]/extent+(endCoords[d]%extent ? 1 : 0);
                count[d] = last > first[d] ? last-first[d] : 0;
                nOuter *= count[d];
            }
            const bool regular = nOuter*(uint64_t)perShard == (uint64_t)numChunks;
            std::atomic<int> bad{0};
            // (in a region of all of the threads: see parallelWriteZarr)
            #pragma omp parallel num_threads(team)
            {
                std::vector<uint64_t> idx(nDims);
                const int w = omp_get_thread_num(), nt = omp_get_num_threads();
                for(int64_t f = w; f < numChunks && !bad; f += nt){
                    try{
                        if(regular){
                            uint64_t o = (uint64_t)f/(uint64_t)perShard, c = (uint64_t)f%(uint64_t)perShard;
                            for(int64_t d = (int64_t)nDims-1; d >= 0; d--){
                                idx[d] = (first[d]+o%count[d])*cps[d]+c%cps[d];
                                o /= count[d];
                                c /= cps[d];
                            }
                        }
                        else idx = Zarr.get_chunkAxisVals(Zarr.get_chunkNames(f));
                        uint8_t kind = 1;
                        for(uint64_t d = 0; d < nDims; d++){
                            grid[(size_t)f*nd1+d] = idx[d];
                            const uint64_t lo = idx[d]*chunkDims[d];
                            if(!sharded || kind == 2) continue;
                            if(lo >= Zarr.get_shape(d)) kind = 2;
                            else if(lo >= endCoords[d] || lo+chunkDims[d] <= startCoords[d]) kind = 0;
                        }
                        touched[(size_t)f] = kind;
                    }
                    catch(...){ bad = 1; }
                }
            }
            if(bad) throw Fail("The chunks of "+Zarr.get_fileName()+" could not be listed");
        }
        stats.plan = now();

        // ---- the parts: runs of chunks of at most CPPZARR_GPU_WRITE_PART_MB (256) MB put together,
        // as even as they go, so that the files of one are written while the GPU works on the next
        // (and the GPU's buffers stay small however much a write writes); no more than that: nvCOMP
        // compresses small batches much slower (128 MiB in parts of 32 MB took 2.7 times as long on a
        // B200 as in one). A shard's inner chunks can span parts (but in crop writes, whose shards
        // parallelWriteZarr stores, keeping the inner chunks they do not touch).
        double partMaxMB = 256;
        if(const char* e = std::getenv("CPPZARR_GPU_WRITE_PART_MB")) partMaxMB = std::max(1.0, std::atof(e));
        uint64_t nTouched = 0;
        for(const uint8_t t : touched) nTouched += t == 1;
        const uint64_t maxBytes = std::max<uint64_t>(1, envBytes(partMaxMB, 1e6));
        const uint64_t nParts = std::max<uint64_t>(1, (nTouched*L.U+maxBytes-1)/maxBytes);
        const uint64_t partBytes = std::max<uint64_t>(1, (nTouched*L.U+nParts-1)/nParts);
        const bool wholeShards = sharded && crop;
        {
            int64_t f0 = 0;
            uint64_t acc = 0;
            for(int64_t f = 0; f < numChunks; f++){
                acc += touched[(size_t)f] == 1 ? L.U : 0;
                if(acc >= partBytes && (!wholeShards || (f+1) % perShard == 0)){
                    parts.emplace_back();
                    parts.back().f0 = f0;
                    parts.back().f1 = f+1;
                    f0 = f+1;
                    acc = 0;
                }
            }
            if(f0 < numChunks){
                parts.emplace_back();
                parts.back().f0 = f0;
                parts.back().f1 = numChunks;
            }
        }
        stats.parts = parts.size();
        const std::string fileName = Zarr.get_fileName();
        const bool indexAtStart = Zarr.get_shardIndexAtStart(), indexChecksum = Zarr.get_shardIndexChecksum();
        const uint64_t emptyEntry = ~uint64_t(0);
        const uint64_t per = L.codec >= 0 ? L.sOff.size() : 0;

        // ---- A: a part's chunks put together on the GPU (with the current contents of the chunks a
        // crop write cuts, read and decoded here) and compressed; their compressed sizes, the
        // compression's statuses and whether each chunk has a byte that is not zero then copied back
        auto stageA = [&](Part &p, WriteSlot &sl){
            const double h0 = now();
            p.slot = &sl;
            // (its stream and the events the host waits for, made as setup: short of GPU memory, NoGpuMemory before any of
            // the part's work is queued, see beginPart)
            const CUstream s = streamOf(&sl == slots[0] ? 0 : 1);
            for(int k = 0; k < 2; k++)
                if(!p.ev[k]) ckSetup(a, a->cuEventCreate(&p.ev[k], prof ? 0x1 /* CU_EVENT_BLOCKING_SYNC */ : 0x1 | 0x2 /* and CU_EVENT_DISABLE_TIMING */),
                                     "cuEventCreate");
            p.chunks.clear();
            for(int64_t f = p.f0; f < p.f1; f++) if(touched[(size_t)f] == 1) p.chunks.push_back(f);
            p.local.assign((size_t)(p.f1-p.f0), -1);
            for(size_t i = 0; i < p.chunks.size(); i++) p.local[(size_t)(p.chunks[i]-p.f0)] = (int64_t)i;
            const uint64_t nch = p.chunks.size(), nst = nch*per;
            p.nst = nst;
            // (in a crop write, the chunks the region cuts, whose other elements keep their values)
            p.cbase.assign(nch, -1);
            std::vector<size_t> partial;
            if(crop){
                for(size_t i = 0; i < nch; i++){
                    const uint64_t* idx = &grid[(size_t)p.chunks[i]*nd1];
                    bool cut = false;
                    for(uint64_t d = 0; d < nDims; d++){
                        cut = cut || idx[d]*chunkDims[d] < startCoords[d] ||
                              ((idx[d]+1)*chunkDims[d] > endCoords[d] && endCoords[d] < Zarr.get_shape(d));
                    }
                    if(cut) partial.push_back(i);
                }
            }
            // the input: the geometry; the chunks' origins, places in the buffer and current
            // contents; the streams' places in the buffer, places for their output and bytes; the
            // current contents
            const uint64_t corgAt = geoBytes, coutAt = corgAt+al16(8*nch*nd1), cbaseAt = coutAt+al16(8*nch);
            const uint64_t inoffAt = cbaseAt+al16(8*nch), outoffAt = inoffAt+al16(8*nst), inlenAt = outoffAt+al16(8*nst);
            p.baseAt = inlenAt+al16(8*nst);
            const uint64_t inBytes = p.baseAt+partial.size()*al16(sB);
            growPinnedLater(a, sl.hin, sl.hinBytes, inBytes, 0, laterHost);
            uint8_t* h = sl.hin;
            memcpy(h, geo.data(), 8*geo.size());
            memcpy(h+saxisAt, saxis.data(), 4*saxis.size());
            int64_t* corg = reinterpret_cast<int64_t*>(h+corgAt);
            uint64_t* cout = reinterpret_cast<uint64_t*>(h+coutAt);
            for(size_t i = 0; i < nch; i++){
                const uint64_t* idx = &grid[(size_t)p.chunks[i]*nd1];
                for(uint64_t d = 0; d < nDims; d++) corg[i*nDims+d] = (int64_t)(idx[d]*chunkDims[d]);
                cout[i] = i*L.U;
            }
            if(!partial.empty()){
                // (each one's current contents decoded, as parallelWriteZarr decodes them; none, and
                // the fill value, for one that is not stored; a sharded array's from its shard's index)
                std::vector<std::string> shardOf(partial.size());
                std::map<std::string, std::vector<uint64_t>> indexes;
                if(sharded){
                    for(size_t k = 0; k < partial.size(); k++){
                        const std::string &name = Zarr.get_chunkNames(p.chunks[partial[k]]);
                        const std::vector<uint64_t> sAV = Zarr.chunkToShard(Zarr.get_chunkAxisVals(name));
                        shardOf[k] = fileName+"/"+Zarr.get_subfoldersString(sAV)+"/"+Zarr.chunkKey(Zarr.chunkNameToShardName(name));
                        if(indexes.count(shardOf[k])) continue;
                        std::string problem;
                        if(!readShardIndex(shardOf[k], (uint64_t)perShard, indexAtStart, indexChecksum, indexes[shardOf[k]], problem))
                            throw Fail("The shard "+shardOf[k]+" "+problem+(problem.rfind("could not be opened", 0) == 0 ? "" :
                                       " (it may be damaged, or not match the array's metadata)"));
                    }
                }
                std::vector<std::string> errs(partial.size());
                std::vector<uint8_t> present(partial.size(), 0);
                #pragma omp parallel num_threads(team)
                {
                    std::vector<uint8_t> stored;
                    const int w = omp_get_thread_num(), nt = omp_get_num_threads();
                    for(size_t k = (size_t)w; k < partial.size(); k += (size_t)nt){
                        const int64_t f = p.chunks[partial[k]];
                        const std::string &name = Zarr.get_chunkNames(f);
                        uint8_t* dst = h+p.baseAt+k*al16(sB);
                        std::string why2;
                        try{
                            std::string path = shardOf[k];
                            uint64_t off = 0, len = 0;
                            if(sharded){
                                const std::vector<uint64_t> &index = indexes.at(shardOf[k]);
                                const int64_t pos = f%perShard;
                                if(index[2*pos] == emptyEntry && index[2*pos+1] == emptyEntry) continue;
                                off = index[2*pos];
                                len = index[2*pos+1];
                            }
                            else path = fileName+"/"+Zarr.get_subfoldersString(Zarr.get_chunkAxisVals(name))+"/"+Zarr.chunkKey(name);
                            std::ifstream file;
                            errno = 0;
                            openPath(file, path, std::ios::binary);
                            // (a chunk file that is not there holds the fill value; one that is there but
                            // cannot be opened is an error, see missingOnOpen: written over, its elements
                            // outside the region would be lost; the shard, whose index was read, is there)
                            if(!file.is_open()){
                                const int e = errno;
                                if(sharded) errs[k] = "The shard "+path+" could not be opened ("+openFailure(e)+")";
                                else if(!missingOnOpen(path, e)) errs[k] = "The chunk file "+path+" could not be opened ("+openFailure(e)+")";
                                continue;
                            }
                            if(!sharded){
                                file.seekg(0, std::ios::end);
                                len = (uint64_t)file.tellg();
                            }
                            stored.resize((size_t)len);
                            file.seekg((std::streamoff)off, std::ios::beg);
                            file.read(reinterpret_cast<char*>(stored.data()), (std::streamsize)len);
                            if(!file){
                                errs[k] = sharded ? "Could not read the shard "+path : "Error in Writer Read. Chunk: "+name;
                                continue;
                            }
                            if(decodeChunk(compressor, chunkChecksum, stored.data(), stored.size(), dst, sB, why2)){
                                errs[k] = sharded ? "An inner chunk of the shard "+path+" "+why2 : "Error in Writer Read. Chunk: "+name+" ("+why2+")";
                                continue;
                            }
                            present[k] = 1;
                        }
                        catch(const std::exception &e){ errs[k] = std::string("Write error: ")+e.what()+" (chunk "+name+")"; }
                    }
                }
                for(const auto &e : errs) if(!e.empty()) throw Fail(e);
                for(size_t k = 0; k < partial.size(); k++) if(present[k]) p.cbase[partial[k]] = (int64_t)(k*al16(sB));
            }
            memcpy(h+cbaseAt, p.cbase.data(), 8*nch);
            if(nst){
                uint64_t* inoff = reinterpret_cast<uint64_t*>(h+inoffAt);
                uint64_t* outoff = reinterpret_cast<uint64_t*>(h+outoffAt);
                uint64_t* inlen = reinterpret_cast<uint64_t*>(h+inlenAt);
                for(size_t i = 0; i < nch; i++){
                    for(uint64_t t = 0; t < per; t++){
                        inoff[i*per+t] = i*L.U+L.sOff[t];
                        outoff[i*per+t] = (i*per+t)*outSlot;
                        inlen[i*per+t] = L.sLen[t];
                    }
                }
            }
            // the GPU's buffers, all of them before any of the part's GPU work is queued (a part that the GPU lacks
            // the memory for queues nothing, and is begun again: NoGpuMemory, see the parts below);
            // in work: the streams' input and output pointers, then their compressed sizes and
            // statuses and the chunks' nonzero flags, copied back together
            p.resAt[0] = 2*al16(8*nst);
            p.resAt[1] = p.resAt[0]+al16(8*nst);
            p.resAt[2] = p.resAt[1]+al16(4*nst);
            const uint64_t workEnd = p.resAt[2]+al16(4*nch);
            // (and the stored chunks' buffers, here and in host memory, for as much as they can come to,
            // so that they are not made bigger part by part: a bigger buffer of pinned host memory took
            // longer than the part's GPU work)
            const uint64_t storedMax = std::max<uint64_t>(16, nch*al16(std::max<uint64_t>(sB+16, L.kind == 2 ? outSlot : 0)));
            // (nvCOMP's own memory. One call at a time grows GPU memory or starts nvCOMP in the context: a part that is the
            // context's first use of the compressor takes the guard for its sizing, which may be the start, lets it go
            // before the part's buffers are made room for (a tight part's frees must not hold it), and takes it again with
            // them, held through the compression below; the reserve is checked each time; see growBegin and Ctx's nvComp)
            size_t tb = 0;
            NvStartGuard startGuard;
            const GrowPlan grow{nullptr, nst ? L.codec : -1, s, timeout, timeoutDflt, turn.waits, startGuard, nullptr, nullptr};
            // The write goes through host memory for want of the compressor (why), when none of its parts is begun yet (else
            // it fails with late); with CPPZARR_GPU_STRICT it fails
            auto toHost = [&](const std::string &why, const std::string &late){
                startGuard.release();
                lent.give((&sl == slots[0] ? 0 : 1)+1);
                if(envOn("CPPZARR_GPU_STRICT"))
                    throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and the chunks of "+Zarr.get_fileName()+" would be "
                               "compressed on the CPU: nvCOMP is not available ("+why+")");
                if(&p != &parts.front() || parts.front().begun) throw Fail(gpuText(late));
                a->noteNoNvcomp(why);
                // (what the write reports as needed is the host route's from here on, as where the ladder turns to the CPU)
                lent.restart();
                throw ToHost{why, false};
            };
            // (a compressor whose start failed in another call, while this one waited at the guard or after this
            // write chose the GPU's route: as for one that could not start before it. A relaxed load once the compressor
            // has started)
            auto cannot = [&](){
                if(nst && cx->nvComp[L.codec].load(std::memory_order_relaxed) != NvStarted && nvCannotNow(*cx, nullptr, L.codec) >= 0)
                    toHost(nvCannotStartWhy(nvPartName(L.codec, false)), nvStartFailedText(nvPartName(L.codec, false)));
            };
            // (the lock not had within the write's time limit, with the compressor to start: this write does without it; the
            // context keeps no mark of it, and the next call tries again)
            auto busyLock = [&](const StartBusy &e){
                toHost(e.what(), std::string("nvCOMP's ")+nvPartName(L.codec, false)+" could not be used for the rest of this write: "+e.what());
            };
            // (the compressor could not start here after all, in its sizing or its first compression, and does not again:
            // the write goes through host memory, as one that starts after this, once the part's work queued so far has
            // ended (it touches the write's own buffers and reads the data) and the part counts as not begun; with a part
            // before it, or with CPPZARR_GPU_STRICT, the write fails with the start's error. In that error's handler)
            auto startFailed = [&](){
                startGone(a, *cx, grow);
                if(envOn("CPPZARR_GPU_STRICT") || &p != &parts.front()) throw;
                if(p.begun){
                    lostWhy = waitForStreams(a, &s, 1, timeout, "write", callerDone, true);
                    if(!lostWhy.empty()) throw Fail(lostWhy);
                    p.begun = false;
                    stats.chunks -= nch;
                    stats.inBytes -= nch*sB;
                }
                cannot();
                throw;
            };
            if(nst){
                try{ startReady(a, *cx, grow); }
                catch(const StartBusy &e){ busyLock(e); }
                cannot();
                auto ask = [&](){
                    return a->nv.compTempSize6[L.codec] ? a->nv.compTempSize6[L.codec](nst, L.maxLen, opts, &tb, nst*L.maxLen, s)
                                                        : a->nv.compTempSize5[L.codec](nst, L.maxLen, opts, &tb, nst*L.maxLen);
                };
                // (zstd's sizing with nvCOMP 6, given the stream, is its compressor's start in the context; nvCOMP 5's asks
                // nothing of the GPU, nor does lz4's, whose start is the first compression: a CUDA error of a start is
                // tried once more and a second one kept, see nvStartRetry)
                const bool starts = a->nv.compTempSize6[L.codec] && L.codec == Zstd;
                int tr = ask();
                if(starts){
                    if(nvCallAgain(a, *cx, grow, cx->nvComp[L.codec], tr, nvPartName(L.codec, false))){
                        tr = ask();
                        try{ nvStartRetry(a, cx->nvComp[L.codec], tr, true, nvPartName(L.codec, false), nvPartner(*cx, L.codec, false)); }
                        catch(const NvStartFailed&){ startFailed(); }
                    }
                }
                // (a sizing that is no start: a 1000 right after a start failed in the process, once more)
                else if(nvStaleRetry(a, tr)) tr = ask();
                if(tr) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP could not size its work memory (status "+std::to_string(tr)+")");
                startGuard.release();
                // (tight, partBuffers frees the buffers that are too small: beside startReady's kernel, and what the sizing
                // may have queued, see kernelDone)
                if(tight) kernelDone(&sl == slots[0] ? 0 : 1);
            }
            // (and stage B's tables, for as many pieces as the stored chunks can come to: each chunk's header and
            // block starts, and its streams, or its bytes as they are, in pieces of 64 KiB; and the chunks put
            // together again)
            const uint64_t npMax = nch*(per+3+(std::max<uint64_t>(sB, outSlot)+16+65535)/65536+(16+4*L.nblocks+65535)/65536);
            const uint64_t opsMax = 2*al16(8*npMax)+2*al16(4*npMax)+al16(npMax)+al16(nch*(16+4*L.nblocks))+al16(8*nch*nd1)+
                                    2*al16(8*nch)+al16(4*nch);
            {
                const size_t need[7] = {(size_t)inBytes, (size_t)std::max<uint64_t>(nch*L.U, 16), (size_t)workEnd, (size_t)(nst*outSlot),
                                        nst ? std::max<size_t>(tb, 16) : 0, (size_t)storedMax, (size_t)std::max<uint64_t>(opsMax, 16)};
                CUdeviceptr* const ptr[7] = {&sl.din, &sl.unc, &sl.work, &sl.comp, &sl.temp, &sl.packed, &sl.dops};
                size_t* const have[7] = {&sl.dinBytes, &sl.uncBytes, &sl.workBytes, &sl.compBytes, &sl.tempBytes, &sl.packedBytes, &sl.dopsBytes};
                try{ partBuffers(p.bufs, p.lentNeed, &sl == slots[0] ? 0 : 1, ptr, have, need, 7, grow, !partCap); }
                catch(const StartBusy &e){ busyLock(e); }
                growEnd(*cx, grow);
                cannot();
            }
            const CUdeviceptr din = p.bufs.p[0], unc = p.bufs.p[1], work = p.bufs.p[2], cmp = p.bufs.p[3], temp = p.bufs.p[4];
            growPinnedLater(a, sl.hout, sl.houtBytes, storedMax, 0, laterHost);
            growPinnedLater(a, sl.hres, sl.hresBytes, workEnd-p.resAt[0], 0, laterHost);
            p.begun = true;
            stats.chunks += nch;
            stats.inBytes += nch*sB;
            if(prof){
                for(int k = 0; k < 6; k++) if(!p.ev[k]) ck(a, a->cuEventCreate(&p.ev[k], k < 2 ? 0x1 /* CU_EVENT_BLOCKING_SYNC */ : 0), "cuEventCreate");
                a->cuEventRecord(p.ev[2], s);
            }
            ownWork = true;
            ck(a, a->cuMemcpyHtoDAsync(din, sl.hin, inBytes, s), "cuMemcpyHtoDAsync");
            fillMemory(a, *cx, grow, work+p.resAt[2], 0, 4*nch);
            gather(din, din+corgAt, din+coutAt, din+cbaseAt, din+p.baseAt, unc, work+p.resAt[2], nch, celems, L.be,
                   L.nblocks, L.bstride, L.pstride, L.shuffle ? 1 : 0, L.split ? 1 : 0, sharded ? 0 : 1, grow);
            if(prof) a->cuEventRecord(p.ev[3], s);
            if(nst){
                CUdeviceptr tin = din+inoffAt, tout = din+outoffAt, pin = work, pout = work+al16(8*nst);
                CUdeviceptr punc = unc, pcomp = cmp;
                unsigned long long nn = nst, none = 0;
                void* rargs[] = {&tin, &tout, &pin, &pout, &punc, &pcomp, &nn, &none, &none, &none, &none, &none, &none};
                launchKernel(a, *cx, grow, cx->resolve, (unsigned)std::min<uint64_t>((nst+255)/256, 1024), rargs, "cuLaunchKernel (resolve)");
                auto compress = [&](){
                    return a->nv.compressAsync[L.codec]((const void* const*)(uintptr_t)pin, (const size_t*)(uintptr_t)(din+inlenAt),
                                                        L.maxLen, nst, (void*)(uintptr_t)temp, p.bufs.b[4],
                                                        (void* const*)(uintptr_t)pout, (size_t*)(uintptr_t)(work+p.resAt[0]), opts,
                                                        (int*)(uintptr_t)(work+p.resAt[1]), s);
                };
                // (statuses that are no success until nvCOMP sets them: a stream it says nothing about fails the write)
                fillMemory(a, *cx, grow, work+p.resAt[1], 0xff, 4*nst);
                // (as for the sizing above: the compressor's first compression in the context, lz4's start)
                int cr = compress();
                if(nvCallAgain(a, *cx, grow, cx->nvComp[L.codec], cr, nvPartName(L.codec, false))){
                    cr = compress();
                    try{ nvStartRetry(a, cx->nvComp[L.codec], cr, true, nvPartName(L.codec, false), nvPartner(*cx, L.codec, false)); }
                    catch(const NvStartFailed&){ startFailed(); }
                }
                if(cr) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP could not start compressing (status "+std::to_string(cr)+", "+a->nvcompPath+")"+
                                  nvcompCannotRunHint(cr, "compress"));
                // (the compressor has started)
                startGuard.release();
            }
            if(prof) a->cuEventRecord(p.ev[4], s);
            if(workEnd > p.resAt[0]) ck(a, a->cuMemcpyDtoHAsync(sl.hres, work+p.resAt[0], workEnd-p.resAt[0], s), "cuMemcpyDtoHAsync");
            // (the host waits for these events without spinning: CU_EVENT_BLOCKING_SYNC)
            if(!p.ev[0]) ck(a, a->cuEventCreate(&p.ev[0], 0x1 | 0x2 /* CU_EVENT_BLOCKING_SYNC, CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            ck(a, a->cuEventRecord(p.ev[0], s), "cuEventRecord");
            stats.prep += now()-h0;
        };

        // ---- B: once a part's compressed sizes are back, its stored chunks laid out (blosc's chunk
        // header and blocks' starts, each stream after its size, a stream that does not get
        // smaller as it is, a chunk that does not as it is: as blosc stores them), put together on
        // the GPU and copied to the host
        auto stageB = [&](Part &p){
            WriteSlot &sl = *p.slot;
            const CUstream s = sl.stream;
            const double w0 = now();
            wait(p.ev[0]);
            const double h0 = now();
            stats.wait += h0-w0;
            const uint64_t nch = p.chunks.size(), nst = p.nst;
            const uint8_t* res = sl.hres;
            const uint64_t* csize = reinterpret_cast<const uint64_t*>(res);
            const int32_t* status = reinterpret_cast<const int32_t*>(res+(p.resAt[1]-p.resAt[0]));
            const uint32_t* nonzero = reinterpret_cast<const uint32_t*>(res+(p.resAt[2]-p.resAt[0]));
            for(uint64_t i = 0; i < nst; i++){
                if(status[i]) throw Fail(CPPZARR_GPU_ERROR_PREFIX "nvCOMP could not compress a chunk of "+fileName+" (status "+std::to_string(status[i])+")");
            }
            // the copies (pieces of at most 64 KiB) that put the stored chunks together: from the
            // compressed streams (kind 0), the chunks put together (1) or the headers (2), after their
            // stream's size (kind | 4)
            std::vector<uint64_t> psrc, pdst;
            std::vector<uint32_t> pn, ppre;
            std::vector<uint8_t> pkind, tab;
            auto add = [&](uint64_t src, uint64_t dst, uint64_t n, const uint8_t kind, const uint32_t pre){
                bool first = true;
                do{
                    const uint64_t m = std::min<uint64_t>(n, 64 << 10);
                    psrc.push_back(src);
                    pdst.push_back(dst);
                    pn.push_back((uint32_t)m);
                    ppre.push_back(first ? pre : 0);
                    pkind.push_back(first ? kind : (uint8_t)(kind & 3));
                    src += m;
                    dst += m;
                    n -= m;
                    first = false;
                } while(n > 0);
            };
            // (blosc chunks that do not get smaller: put together again, in order, after their header)
            std::vector<size_t> again;
            p.zero.assign(nch, 0);
            p.at.assign(nch, 0);
            p.size.assign(nch, 0);
            std::vector<uint64_t> kept(per);
            uint64_t total = 0;
            for(size_t i = 0; i < nch; i++){
                if(zeroRule && !nonzero[i]){
                    p.zero[i] = 1;
                    continue;
                }
                p.at[i] = total;
                const uint64_t u = i*L.U;
                if(L.kind == 0){
                    add(u, total, sB, 1, 0);
                    p.size[i] = sB;
                }
                else if(L.kind == 2){
                    add(i*outSlot, total, csize[i], 0, 0);
                    p.size[i] = csize[i];
                }
                else{
                    uint8_t hd[16];
                    memcpy(hd, L.header, 16);
                    uint64_t n = sB+16;
                    if(L.codec >= 0){
                        n = 16+4*L.nblocks;
                        for(uint64_t t = 0; t < per; t++){
                            const uint64_t c = csize[i*per+t];
                            kept[t] = c < L.sLen[t] ? c : L.sLen[t];
                            n += 4+kept[t];
                        }
                    }
                    if(L.codec < 0 || n > sB+16){
                        // (as it is, after its header: blosc's memcpyed chunk)
                        hd[2] |= 0x2;
                        wr32(hd+12, sB+16);
                        add(tab.size(), total, 16, 2, 0);
                        tab.insert(tab.end(), hd, hd+16);
                        if(L.codec < 0) add(u, total+16, sB, 1, 0);
                        else again.push_back(i);
                        p.size[i] = sB+16;
                    }
                    else{
                        wr32(hd+12, n);
                        const size_t h = tab.size();
                        tab.insert(tab.end(), hd, hd+16);
                        tab.resize(h+16+4*L.nblocks, 0);
                        uint64_t o = 16+4*L.nblocks;
                        for(uint64_t t = 0; t < per; t++){
                            if(t == 0 || L.sBlock[t] != L.sBlock[t-1]) wr32(&tab[h+16+4*L.sBlock[t]], o);
                            if(kept[t] == L.sLen[t]) add(u+L.sOff[t], total+o+4, kept[t], 1 | 4, (uint32_t)kept[t]);
                            else add((i*per+t)*outSlot, total+o+4, kept[t], 0 | 4, (uint32_t)kept[t]);
                            o += 4+kept[t];
                        }
                        add(h, total, 16+4*L.nblocks, 2, 0);
                        p.size[i] = n;
                    }
                }
                total = al16(total+p.size[i]);
            }
            p.stored = total;
            stats.outBytes += total;
            stats.again += again.size();
            // the pieces' tables, the headers, and the tables of the chunks put together again
            const uint64_t np = psrc.size(), na = again.size();
            const uint64_t srcAt = 0, dstAt = srcAt+al16(8*np), nAt = dstAt+al16(8*np), preAt = nAt+al16(4*np), kindAt = preAt+al16(4*np);
            const uint64_t tabAt = kindAt+al16(np), corgAt = tabAt+al16(tab.size()), coutAt = corgAt+al16(8*na*nd1);
            const uint64_t cbaseAt = coutAt+al16(8*na), nzAt = cbaseAt+al16(8*na), opsBytes = nzAt+al16(4*na);
            growPinnedLater(a, sl.hops, sl.hopsBytes, opsBytes, 0, laterHost);
            uint8_t* h = sl.hops;
            memcpy(h+srcAt, psrc.data(), 8*np);
            memcpy(h+dstAt, pdst.data(), 8*np);
            memcpy(h+nAt, pn.data(), 4*np);
            memcpy(h+preAt, ppre.data(), 4*np);
            memcpy(h+kindAt, pkind.data(), np);
            if(!tab.empty()) memcpy(h+tabAt, tab.data(), tab.size());
            for(size_t k = 0; k < na; k++){
                const size_t i = again[k];
                const uint64_t* idx = &grid[(size_t)p.chunks[i]*nd1];
                for(uint64_t d = 0; d < nDims; d++) reinterpret_cast<int64_t*>(h+corgAt)[k*nDims+d] = (int64_t)(idx[d]*chunkDims[d]);
                reinterpret_cast<uint64_t*>(h+coutAt)[k] = p.at[i]+16;
                reinterpret_cast<int64_t*>(h+cbaseAt)[k] = p.cbase[i];
            }
            // (both made in stage A for as much as they can come to: nothing grows here)
            {
                PartBufs &v = p.bufs;
                const size_t si = &sl == slots[0] ? 0 : 1;
                CUdeviceptr* const ptr[2] = {&sl.dops, &sl.packed};
                size_t* const have[2] = {&sl.dopsBytes, &sl.packedBytes};
                const size_t want[2] = {(size_t)std::max<uint64_t>(opsBytes, 16), (size_t)std::max<uint64_t>(total, 16)};
                for(int j = 0; j < 2; j++){
                    const int k = j ? 5 : 6;
                    if(want[j] <= v.b[k]) continue;
                    // (a buffer laid out in lent memory too small for it: one of the write's own instead, freed at its end;
                    // the slot's own in a context marked "cannot tell", which frees nothing)
                    const bool own = v.from == 0 || cx->cannotTell.load();
                    CUdeviceptr &q = own ? *ptr[j] : mine[si].p[k];
                    size_t &h = own ? *have[j] : mine[si].b[k];
                    growDeviceLater(a, q, h, want[j], laterDev, tight, cx);
                    v.p[k] = q;
                    v.b[k] = h;
                }
            }
            const CUdeviceptr din = p.bufs.p[0], dops = p.bufs.p[6], packed = p.bufs.p[5];
            NvStartGuard guard;
            const GrowPlan grow{nullptr, -1, s, timeout, timeoutDflt, turn.waits, guard, nullptr, nullptr};
            growPinnedLater(a, sl.hout, sl.houtBytes, std::max<uint64_t>(total, 16), 0, laterHost);
            ck(a, a->cuMemcpyHtoDAsync(dops, sl.hops, opsBytes, s), "cuMemcpyHtoDAsync");
            if(np){
                CUdeviceptr ps = dops+srcAt, pd = dops+dstAt, pnn = dops+nAt, pp = dops+preAt, pk = dops+kindAt;
                CUdeviceptr comp = p.bufs.p[3], unc = p.bufs.p[1], ptab = dops+tabAt, out = packed;
                void* args[] = {&ps, &pd, &pnn, &pp, &pk, &comp, &unc, &ptab, &out};
                if(np > 0x7fffffffULL) throw Fail(CPPZARR_GPU_ERROR_PREFIX "Too many chunks in one part of a GPU write: set CPPZARR_GPU_WRITE_PART_MB lower");
                launchKernel(a, *cx, grow, cx->pack, (unsigned)np, args, "cuLaunchKernel (pack)");
            }
            if(na){
                // (blosc stores these unshuffled: put together again in order, into their place)
                const CUdeviceptr geoAt = din;
                gather(geoAt, dops+corgAt, dops+coutAt, dops+cbaseAt, din+p.baseAt, packed, dops+nzAt, na, celems, celems,
                       1, 0, 0, 0, 0, sharded ? 0 : 1, grow);
            }
            if(prof) a->cuEventRecord(p.ev[5], s);
            if(total) ck(a, a->cuMemcpyDtoHAsync(sl.hout, packed, total, s), "cuMemcpyDtoHAsync");
            if(!p.ev[1]) ck(a, a->cuEventCreate(&p.ev[1], 0x1 | 0x2 /* CU_EVENT_BLOCKING_SYNC, CU_EVENT_DISABLE_TIMING */), "cuEventCreate");
            ck(a, a->cuEventRecord(p.ev[1], s), "cuEventRecord");
            stats.layout += now()-h0;
        };

        // ---- the shards a write stores whole (sharded arrays, not crop writes): each one's touched
        // inner chunks, counted down as parts append them
        const std::string uuid = sharded && !crop ? generateUUID() : std::string();
        std::map<int64_t, ShardFile> shardFiles;
        if(sharded && !crop){
            for(int64_t f = 0; f < numChunks; f++){
                if(touched[(size_t)f] != 1) continue;
                ShardFile &sf = shardFiles[f/perShard];
                if(sf.left++ == 0){
                    const std::string &name = Zarr.get_chunkNames(f);
                    const std::vector<uint64_t> sAV = Zarr.chunkToShard(Zarr.get_chunkAxisVals(name));
                    sf.path = fileName+"/"+Zarr.get_subfoldersString(sAV)+"/"+Zarr.chunkKey(Zarr.chunkNameToShardName(name));
                    sf.writePath = useUuid ? sf.path+uuid : sf.path;
                    sf.index.assign(2*(size_t)perShard, emptyEntry);
                }
            }
        }
        // (after an error, the shards not finished are closed, and their temporary files removed)
        struct ShardCleanup {
            std::map<int64_t, ShardFile> &files;
            const bool tmp;
            ~ShardCleanup(){ for(auto &kv : files) if(!kv.second.done) kv.second.abandon(tmp); }
        } shardCleanup{shardFiles, useUuid};
        const uint64_t indexBytes = 16*(uint64_t)perShard+(indexChecksum ? 4 : 0);
        // A part's inner chunks appended to their shards (a shard's run of them at once, the shards on
        // the call's threads), and the shards whose last inner chunks they are finished
        auto appendShards = [&](Part &p){
            const uint8_t* out = p.slot->hout;
            std::vector<std::pair<size_t, size_t>> runs;
            for(size_t i = 0; i < p.chunks.size(); i++){
                if(runs.empty() || p.chunks[i]/perShard != p.chunks[runs.back().first]/perShard) runs.push_back({i, i+1});
                else runs.back().second = i+1;
            }
            std::vector<std::string> errs(runs.size());
            #pragma omp parallel num_threads(team)
            {
                std::vector<std::pair<const uint8_t*, uint64_t>> pieces;
                std::vector<uint32_t> crcs;
                const int w = omp_get_thread_num(), nt = omp_get_num_threads();
                for(size_t r = (size_t)w; r < runs.size(); r += (size_t)nt){
                    ShardFile &sf = shardFiles.at(p.chunks[runs[r].first]/perShard);
                    if(!sf.opened && !sf.open(indexAtStart ? indexBytes : 0)){
                        errs[r] = "Check permissions or filepath. Cannot write to path: "+sf.writePath;
                        continue;
                    }
                    pieces.clear();
                    crcs.assign(runs[r].second-runs[r].first, 0);
                    for(size_t i = runs[r].first; i < runs[r].second; i++){
                        sf.left--;
                        if(p.zero[i]) continue;
                        const uint64_t n = p.size[i]+(chunkChecksum ? 4 : 0);
                        const int64_t pos = p.chunks[i]%perShard;
                        sf.index[2*pos] = sf.bytes;
                        sf.index[2*pos+1] = n;
                        sf.bytes += n;
                        pieces.push_back({out+p.at[i], p.size[i]});
                        if(chunkChecksum){
                            uint32_t &c = crcs[i-runs[r].first];
                            c = crc32c(out+p.at[i], (size_t)p.size[i]);
                            pieces.push_back({reinterpret_cast<const uint8_t*>(&c), 4});
                        }
                    }
                    if(!sf.append(pieces)){
                        errs[r] = "Could not write all of "+sf.writePath+" (is the disk full?)";
                        continue;
                    }
                    if(sf.left == 0){
                        if(!sf.finish(indexAtStart, indexChecksum)){
                            errs[r] = "Could not write all of "+sf.writePath+" (is the disk full?)";
                            continue;
                        }
                        if(useUuid && !renameReplace(sf.writePath, sf.path)){
                            removePath(sf.writePath);
                            errs[r] = "Cannot move the temporary file into place: "+sf.path;
                            continue;
                        }
                        sf.done = true;
                    }
                }
            }
            for(const auto &e : errs) if(!e.empty()) throw Fail(e);
        };

        // ---- C: once a part's stored chunks are in host memory, its files written as
        // parallelWriteZarr writes them (with its chunks' checksums, when the array has them)
        auto stageC = [&](Part &p){
            const double w0 = now();
            wait(p.ev[1]);
            // (its GPU work done: its place in lent memory free for the parts after it)
            lent.give(p.slot == slots[0] ? 1 : 2);
            const double c0 = now();
            stats.wait += c0-w0;
            if(prof){
                float g = 0;
                if(!a->cuEventElapsedTime(&g, p.ev[2], p.ev[3])) stats.gpu[0] += g;
                if(!a->cuEventElapsedTime(&g, p.ev[3], p.ev[4])) stats.gpu[1] += g;
                if(!a->cuEventElapsedTime(&g, p.ev[0], p.ev[5])) stats.gpu[2] += g;
                if(!a->cuEventElapsedTime(&g, p.ev[5], p.ev[1])) stats.gpu[3] += g;
            }
            if(sharded && !crop) appendShards(p);
            else{
                const uint8_t* out = p.slot->hout;
                PreparedChunks prepared;
                prepared.first = p.f0;
                prepared.last = p.f1;
                prepared.get = [&](const int64_t f, StoredChunk &c, std::string &why2) -> bool {
                    const int64_t i = f >= p.f0 && f < p.f1 ? p.local[(size_t)(f-p.f0)] : -1;
                    if(i < 0){
                        why2 = "Write error: the GPU did not prepare chunk "+Zarr.get_chunkNames(f);
                        return false;
                    }
                    if(p.zero[(size_t)i]){
                        c.zero = true;
                        return true;
                    }
                    c.empty = false;
                    c.data = out+p.at[(size_t)i];
                    c.n = p.size[(size_t)i];
                    if(chunkChecksum){
                        c.hasCrc = true;
                        c.crc = crc32c(c.data, (size_t)c.n);
                    }
                    return true;
                };
                if(parallelWriteZarrPrepared(Zarr, startCoords, endCoords, writeShape, bits, useUuid, crop, sparse, prepared)){
                    std::string e = Zarr.get_errString();
                    while(!e.empty() && e.back() == '\n') e.pop_back();
                    throw Fail(e);
                }
            }
            stats.files += now()-c0;
            p.filed = true;
            // (its lists, no longer needed)
            std::vector<int64_t>().swap(p.chunks);
            std::vector<int64_t>().swap(p.local);
            std::vector<int64_t>().swap(p.cbase);
            std::vector<uint8_t>().swap(p.zero);
            std::vector<uint64_t>().swap(p.at);
            std::vector<uint64_t>().swap(p.size);
        };

        // ---- the parts, two at a time: the GPU puts the next one together while this one's files
        // are written.
        // A part whose GPU buffers the GPU lacks the memory for (NoGpuMemory, thrown by stage A before any of the
        // part's GPU work is queued; its host work is then done again): the write goes on tight. One part in flight,
        // not two: the part before it is finished first (its files written), and its slot, whose buffers fit a part of
        // that size, takes every part from then on. The buffers of the context's
        // idle slots freed first, when no other call is under way (reserveDevice). If that is not enough the part is
        // cut to what the free memory holds, going by what the try needed, and at least halved each time, down to
        // minPart of chunk bytes (8 MB, or a quarter of CPPZARR_GPU_WRITE_PART_MB when that is less) or one chunk (in
        // a crop write of a sharded array, one shard); the parts after it are
        // cut to the size that fit (partCap). A write whose smallest part still lacks the memory waits for the
        // other calls under way to end (RoomTurn: their buffers are then freed for it), once at a part, and again at a
        // later one, as a read (RoomTurn's mayWait). After that the whole write goes through host memory (hostWrite; said once
        // on stderr), or fails with what it needs: with CPPZARR_GPU_STRICT, and one given a GpuZarrScratch, whose caller can
        // lend it more, or call again without one. The files are the same whatever the parts (nvCOMP compresses each chunk's streams on their own).
        const uint64_t minPart = std::min<uint64_t>(8000000, std::max<uint64_t>(1, maxBytes/4));
        size_t one = 0;                  // (tight: the slot every part uses)
        auto partBytesOf = [&](const Part &p){
            uint64_t n = 0;
            for(int64_t f = p.f0; f < p.f1; f++) n += touched[(size_t)f] == 1 ? L.U : 0;
            return n;
        };
        // Cuts part k so that it puts together at most cap bytes (one chunk at least, and whole shards in a crop write
        // of a sharded array); what is left of it becomes the part after it. False, the part as it is, when it puts
        // together at most cap bytes already (as the read's), or cannot be cut.
        auto cutPart = [&](const size_t k, const uint64_t cap){
            const int64_t f0 = parts[k].f0, f1 = parts[k].f1;
            const uint64_t all = partBytesOf(parts[k]);
            if(all <= cap) return false;
            uint64_t acc = 0;
            int64_t mid = -1;
            for(int64_t f = f0; f+1 < f1; f++){
                acc += touched[(size_t)f] == 1 ? L.U : 0;
                if(!acc || (wholeShards && (f+1) % perShard != 0)) continue;
                if(acc >= all || (mid >= 0 && acc > cap)) break;
                mid = f+1;
                if(acc > cap) break;
            }
            if(mid < 0) return false;
            parts[k].f1 = mid;
            Part rest;
            rest.f0 = mid;
            rest.f1 = f1;
            parts.insert(parts.begin()+(std::ptrdiff_t)k+1, std::move(rest));
            return true;
        };
        // The parts from k on planned again at their planned size, as above (after a wait that got its turn: the parts
        // cut down before it would keep the write slow; see RoomTurn). None of them is begun.
        auto replan = [&](const size_t k){
            const int64_t f0 = parts[k].f0;
            // (the events stage A made for the parts let go, none of whose work is queued: made again as they begin)
            for(size_t i = k; i < parts.size(); i++) for(CUevent &e : parts[i].ev) if(e){ a->cuEventDestroy(e); e = nullptr; }
            parts.erase(parts.begin()+(std::ptrdiff_t)k, parts.end());
            int64_t s0 = f0;
            uint64_t acc = 0;
            for(int64_t f = f0; f < numChunks; f++){
                acc += touched[(size_t)f] == 1 ? L.U : 0;
                if(acc >= partBytes && (!wholeShards || (f+1) % perShard == 0)){
                    parts.emplace_back();
                    parts.back().f0 = s0;
                    parts.back().f1 = f+1;
                    s0 = f+1;
                    acc = 0;
                }
            }
            if(s0 < numChunks){
                parts.emplace_back();
                parts.back().f0 = s0;
                parts.back().f1 = numChunks;
            }
        };
        // Stage A of part k, in its slot (tight: the one slot), begun again as above while the GPU lacks the memory
        auto beginPart = [&](const size_t k){
            for(;;){
                if(tight && partCap) cutPart(k, partCap);
                try{
                    stageA(parts[k], *slots[tight ? one : k%2]);
                    // (after a wait for its turn: its frees made and its part begun again, the gate let down)
                    turn.lowerGate();
                    return;
                }
                catch(const NoGpuMemory &e){
                    // (the kernels' own memory lost with some of the part's work queued: not begun again, the write fails)
                    if(parts[k].begun) throw;
                    // (its count in lent memory given back: it counts again as it is tried again)
                    lent.give((tight ? one : k%2)+1);
                    kernelDone(tight ? one : k%2);
                    const bool first = !tight;
                    tight = true;
                    // (the write's GPU work so far ends first, each wait with the write's time limit: the part before
                    // it, whose files are written now; nothing of the write's is queued after that, so that frees wait
                    // for none of it)
                    if(k > 0 && !parts[k-1].filed){
                        stageC(parts[k-1]);
                        if(first){
                            // (in the slot of the part before it: its buffers fit; the other slot's are let go, but in a
                            // context marked "cannot tell", see keepsBuffers)
                            one = parts[k-1].slot == slots[0] ? 0 : 1;
                            if(!keepsBuffers(*cx)) dropDevice(*slots[1-one], laterDev);
                            dropMine(1-one);
                            continue;
                        }
                    }
                    uint64_t need = e.need, freeB = e.freeB;
                    // (only nvCOMP's start lacks room, the part's buffers being there: smaller parts and lent memory do not
                    // help it, see Ctx's nvComp)
                    const bool startOnly = e.extra && e.need <= e.extra;
                    if(first){
                        // (room made now, when no other call is under way: its slots' buffers and the idle slots'. While
                        // others are, its slots keep their buffers: they could only wait in the context's list, and the
                        // part tried again uses those that fit)
                        one = k%2;
                        // (the other slot's buffers are let go in any case: tight, no part uses them again; but in a
                        // context marked "cannot tell", where they would stay in its list, see keepsBuffers)
                        if(!keepsBuffers(*cx)) dropDevice(*slots[1-one], laterDev);
                        dropMine(1-one);
                        if(freesNow(a, *cx)){
                            dropDevice(*slots[one], laterDev);
                            dropMine(one);
                            droppedOwn = true;
                        }
                        freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        freeB = freeGpuMemory(a);
                        if(!freeB || need <= freeB) continue;
                        // (lent memory, with the part before it done: the part tried again may fit it now)
                        if(!startOnly && parts[k].lentNeed && parts[k].lentNeed <= lent.room()) continue;
                    }
                    else if(!droppedOwn && freesNow(a, *cx)){
                        // (a later shortfall, the first having come beside another call: the buffers of the slot it goes on
                        // in let go now that none is under way. The ones big enough for the part stayed, however big, and
                        // the write would fail holding them)
                        droppedOwn = true;
                        dropDevice(*slots[one], laterDev);
                        dropMine(one);
                        freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        freeB = freeGpuMemory(a);
                        if(!freeB || need <= freeB) continue;
                    }
                    // (a smaller part: what the free memory holds of it, at most half; lent memory counts as room, as the
                    // part goes in it whole when it fits, else in buffers of its own)
                    const uint64_t all = partBytesOf(parts[k]);
                    uint64_t cap = all/2, room = freeB, want = need;
                    if(lent.room() > room && parts[k].lentNeed){ room = lent.room(); want = parts[k].lentNeed; }
                    if(want > 0 && room > 0 && room < want) cap = std::min<uint64_t>(cap, (uint64_t)((double)all*(double)room/(double)want*0.9));
                    cap = std::max<uint64_t>(cap, minPart);
                    // (not for its setup, nor the kernels' own memory, nor nvCOMP's start alone: a smaller part does not help them)
                    if(!e.setup && !e.area && !startOnly && all > minPart && cutPart(k, cap)){
                        partCap = cap;
                        continue;
                    }
                    // (whether it is nvCOMP's start that lacks room, the part's buffers alone fitting the free memory: then the
                    // write does without it, below; a write whose buffers alone do not fit is short of memory as before)
                    const bool strictW = envOn("CPPZARR_GPU_STRICT");
                    uint64_t nowFree = 0;
                    bool startShortOnly = false;
                    auto judge = [&](){
                        nowFree = e.extra ? freeGpuMemory(a) : 0;
                        startShortOnly = e.extra && nowFree && need-std::min(need, e.extra) <= nowFree;
                    };
                    judge();
                    // (its smallest part: once a part, the other calls under way end first, and their buffers are freed for it; also when
                    // its last try could not free them, as the calls then under way may have ended since: the wait then ends at
                    // once). True: its turn had, and the write planned again from this part on
                    auto waitTurn = [&](){
                        if(!turn.mayWait(waited, parts[k].f0) || (freedIdle && cx->inFlight.load()-cx->waiting.load() <= 1)) return false;
                        waited = true;
                        turn.waitedAt = parts[k].f0;
                        // (its slots' GPU buffers let go: into the context's list while others are under way; kept in a
                        // context marked "cannot tell", see keepsBuffers)
                        if(!keepsBuffers(*cx)){
                            droppedOwn = true;
                            dropDevice(*slots[0], laterDev);
                            dropDevice(*slots[1], laterDev);
                        }
                        dropMine(0);
                        dropMine(1);
                        freedIdle = freeOrKeep(a, *cx, laterDev, laterHost, nullptr, nullptr, true);
                        if(!turn.wait(*cx, timeout)) return false;
                        // (its turn: the rest of the write in parts of their planned size again, one in flight)
                        replan(k);
                        partCap = 0;
                        return true;
                    };
                    // (for nvCOMP's start alone a write that is not strict does not wait: it goes through host memory, below,
                    // unless the memory for its buffers has gone meanwhile)
                    const bool skipped = startShortOnly && !strictW;
                    if(!skipped && waitTurn()) continue;
                    // Only nvCOMP's start in this context still has no room (see Ctx's nvComp; its start is the compressor's
                    // first compression for lz4, and for zstd with nvCOMP 5, after the part's buffers): before any part is
                    // filed the whole write goes through host memory, as the route chosen above sends it (said once on
                    // stderr; with CPPZARR_GPU_STRICT it fails). A caller that lends memory, with the start's room on the
                    // device and not its buffers' beside it, gets the sized error, as a read does
                    judge();
                    // (the memory came back meanwhile: the part again, a few times at most)
                    if(e.extra && nowFree >= need && startTries++ < 3) continue;
                    if(startShortOnly && !(lending && asked && nowFree >= e.extra)){
                        // (b) as the route check above: a caller that passed lent memory asked first, once a compressor and
                        // context, the second not started
                        const std::string kinds = giveBackKinds(a, *cx, asked, nullptr, L.codec);
                        if(!kinds.empty()){
                            noMemory = true;
                            throw Fail(noMemoryText(a, cx, "write", NoGpuMemory(need, e.setup ? freeGpuMemory(a) : freeB, e.setup, e.host, e.extra),
                                                    freedIdle, !e.setup && !startOnly, false, lending, lent.room(), asked)+
                                       giveBackWords(kinds));
                        }
                        const std::string why = nvStartShortWhy(need, e.extra, nowFree);
                        // (the second without making room again only when the start alone has no room)
                        if(nowFree < e.extra) nvShortFor(*cx, 1.0);
                        if(strictW){
                            noMemory = true;
                            throw Fail(CPPZARR_GPU_ERROR_PREFIX "CPPZARR_GPU_STRICT is set, and the chunks of "+Zarr.get_fileName()+" would be "
                                       "compressed on the CPU: nvCOMP is not available ("+why+")");
                        }
                        if(k == 0 && !parts[0].begun){
                            a->noteNoNvcomp(why);
                            // (what the write reports as needed is the host route's from here on, not what its first part
                            // wanted on the GPU's: as a read's turn to the CPU, GpuZarrScratch's item 10)
                            lent.restart();
                            startShortCpu = true;
                            throw ToHost{why, false};
                        }
                    }
                    // (the start alone lacked room when first asked, and now its buffers do too, taken by another call between
                    // the two questions: the wait passed over above, still once a part)
                    if(skipped && !startShortOnly && waitTurn()) continue;
                    // (its slots keep no GPU buffer either way: GPU memory is what lacks)
                    noMemory = true;
                    if(!scratch && !strictW && hostHasRoom()){
                        const auto mib = [](const uint64_t b){ return std::to_string((b+(1 << 20)-1) >> 20); };
                        const std::string w = "GPU memory is too short for "+(e.setup || e.area || !need ? std::string("this write") :
                                              "this write's smallest part ("+std::to_string(freeB >> 20)+" MiB free of the "+mib(need)+" MiB more that it needs)");
                        noteShortWrite(w);
                        throw ToHost{w, true};
                    }
                    throw Fail(noMemoryText(a, cx, "write", NoGpuMemory(need, e.setup ? freeGpuMemory(a) : freeB, e.setup, e.host, e.extra, e.area), freedIdle,
                                            !e.setup && !e.area && !startOnly, false, lending, lent.room(), asked));
                }
            }
        };
        try{
            if(!parts.empty()){
                beginPart(0);
                stageB(parts[0]);
            }
            for(size_t k = 0; k < parts.size(); k++){
                // (tight: the next part begins once this one's files are written)
                if(!tight && k+1 < parts.size()) beginPart(k+1);
                if(!parts[k].filed) stageC(parts[k]);
                if(k+1 < parts.size()){
                    if(!parts[k+1].begun) beginPart(k+1);
                    stageB(parts[k+1]);
                }
            }
        }
        catch(const ToHost &h){
            // (nvCOMP's compressor cannot start for this write, with nothing of its parts queued; or its smallest part has no
            // room, with the parts before it filed: all of it through host memory, their chunks written once more, the shards
            // begun closed first)
            onGpu = false;
            notOnGpu = (h.smallest ? "" : "nvCOMP is not available: ")+h.why;
            direct = h.smallest;
            for(auto &kv : shardFiles) if(!kv.second.done) kv.second.abandon(useUuid);
            shardFiles.clear();
            turn.onCpuNow(true);
            droppedOwn = false;
            // (growBegin's kernel may be: see kernelDone)
            kernelDone(0);
            return hostWrite();
        }
        stats.parts = parts.size();
        for(const auto &kv : shardFiles) if(!kv.second.done) throw Fail("Write error: the shard "+kv.second.path+" was not finished");
        // (each part's last event waited for: its GPU work done)
        allDone = true;
        if(prof){
            fprintf(stderr, "cppzarr GPU write: %s: %llu chunks (%llu stored as they are) in %zu parts, %.1f MB in, %.1f MB stored | "
                    "listing %.1f ms, setting up %.1f ms, laying out %.1f ms, writing files %.1f ms, waiting for the GPU %.1f ms | on "
                    "the GPU: put together %.1f, compress %.1f, stored chunks %.1f, copy to the host %.1f ms | done at %.1f ms\n",
                    fileName.c_str(), (unsigned long long)stats.chunks, (unsigned long long)stats.again, stats.parts, stats.inBytes/1e6,
                    stats.outBytes/1e6, stats.plan, stats.prep, stats.layout, stats.files, stats.wait, stats.gpu[0], stats.gpu[1],
                    stats.gpu[2], stats.gpu[3], now());
            // (the GPU buffers the write's two slots hold after it: the chunks put together, compressed and stored,
            // with the tables; nvCOMP's own)
            double held[4] = {0, 0, 0, 0};
            for(const WriteSlot* sl : slots){
                held[0] += (double)(sl->uncBytes+sl->dinBytes+sl->workBytes+sl->dopsBytes);
                held[1] += (double)sl->compBytes;
                held[2] += (double)sl->packedBytes;
                held[3] += (double)sl->tempBytes;
            }
            fprintf(stderr, "cppzarr GPU write: GPU buffers kept: %.0f MiB (chunks put together and tables %.0f, compressed %.0f, stored "
                    "%.0f, nvCOMP's %.0f)%s", (held[0]+held[1]+held[2]+held[3])/1048576.0, held[0]/1048576.0, held[1]/1048576.0,
                    held[2]/1048576.0, held[3]/1048576.0, tight ? " | short of GPU memory: one part at a time, in smaller parts where needed" : "");
            // (with lent memory: its bytes, the most of it used, what the write needed, and its own buffers now)
            if(scratch){
                uint64_t own = 0;
                for(const PartBufs &m : mine) for(int k = 0; k < 7; k++) own += m.b[k];
                fprintf(stderr, " | lent %.0f MiB%s: used %.0f, needed %.0f, made its own %.0f MiB", (double)lent.room()/1048576.0,
                        scratch->keep ? " (keep)" : "", (double)lent.used/1048576.0, (double)lent.needed/1048576.0, (double)own/1048576.0);
            }
            if(gateWaited > 0) fprintf(stderr, " | waited %.3f s at entry for a call short of GPU memory", gateWaited);
            if(turn.waits.turn > 0) fprintf(stderr, " | short of GPU memory, waited %.3f s for other calls (%lld such waits on this GPU so far)",
                                            turn.waits.turn, (long long)cx->turnWaits.load());
            fprintf(stderr, "\n");
        }
    }
    catch(const NoGpuMemory &e){
        // (GPU memory for something other than a part's buffers, which smaller parts do not help; or the kernels' own memory,
        // lost while the write's work was being queued: release waits for what is queued, and the write keeps no GPU buffer)
        noMemory = true;
        std::string err = noMemoryText(a, cx, "write", e, freedIdle, false, false, lending, lent.room(), asked);
        release();
        err = gpuCallError(err, lostWhy);
        if(!lostWhy.empty()) err += " (writing \""+Zarr.get_fileName()+"\"; "+std::to_string(setAsideCount)+" of its 2 sets of GPU buffers set aside)";
        Zarr.set_errString(err+"\n");
        return 1;
    }
    catch(const std::exception &e){
        std::string err = e.what();
        release();
        // (the write's GPU work may still run: said first, with how many of its sets of buffers were set aside)
        err = gpuCallError(err, lostWhy);
        if(!lostWhy.empty()) err += " (writing \""+Zarr.get_fileName()+"\"; "+std::to_string(setAsideCount)+" of its 2 sets of GPU buffers set aside)";
        Zarr.set_errString(err+"\n");
        return 1;
    }
    catch(const std::string &e){
        std::string err = e;
        release();
        err = gpuCallError(err, lostWhy);
        if(!lostWhy.empty()) err += " (writing \""+Zarr.get_fileName()+"\"; "+std::to_string(setAsideCount)+" of its 2 sets of GPU buffers set aside)";
        Zarr.set_errString(err+"\n");
        return 1;
    }
#if defined(__GLIBCXX__)
    // (a thread cancelled (pthread_cancel) while in the call unwinds with this; swallowed, the process would abort)
    catch(abi::__forced_unwind &){
        throw;
    }
#endif
    catch(...){
        // (any other exception from the library's own code once work may be queued comes back as the write's error, saying
        // so if its work may still run; one raised inside this error handling itself would still escape)
        std::string err = "The GPU write failed with an unexpected error";
        release();
        err = gpuCallError(err, lostWhy);
        if(!lostWhy.empty()) err += " (writing \""+Zarr.get_fileName()+"\"; "+std::to_string(setAsideCount)+" of its 2 sets of GPU buffers set aside)";
        Zarr.set_errString(err+"\n");
        return 1;
    }
    release();
    if(!lostWhy.empty()){
        Zarr.set_errString(gpuText(lostWhy)+" (writing \""+Zarr.get_fileName()+"\"; "+std::to_string(setAsideCount)+" of its 2 sets of GPU buffers set aside)\n");
        return 1;
    }
    return 0;
}
