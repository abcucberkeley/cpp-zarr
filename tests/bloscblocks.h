#ifndef BLOSCBLOCKS_H
#define BLOSCBLOCKS_H
// Blosc chunks with their blocks in other places (blosc with several threads writes them in the order they are ready), and how
// many streams the GPU read gives nvCOMP: for gputest.cpp (values and streams) and gpuslots.cpp (the stand-in driver, streams)
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include "gpu/cudaapi.h"

namespace bloscblocks {
typedef std::vector<uint8_t> Bytes;
inline uint32_t rd(const Bytes &c, const size_t at){ uint32_t v; std::memcpy(&v, &c[at], 4); return v; }
inline void wr(Bytes &c, const size_t at, const uint32_t v){ std::memcpy(&c[at], &v, 4); }
inline size_t header(const Bytes &c){ return c[0] >= 4 && (c[2] & 5) == 5 ? 32 : 16; }
inline size_t count(const Bytes &c){ return ((size_t)rd(c, 4)+rd(c, 8)-1)/rd(c, 8); }

// a chunk's compressed streams, those of block b only or of all: a whole block has one for each byte of the item unless the header
// says not, a shorter last one is always a single stream; one stored as it is counts not. end: where the last one looked at ends
inline size_t streams(const Bytes &c, const long only = -1, size_t* end = nullptr){
    const size_t bytes = rd(c, 4), size = rd(c, 8), n = count(c);
    size_t found = 0;
    for(size_t b = 0; b < n; b++){
        if(only >= 0 && b != (size_t)only) continue;
        const size_t bs = std::min(size, bytes-b*size), k = !(c[2] & 0x10) && bs == size ? c[3] : 1;
        size_t p = rd(c, header(c)+4*b);
        for(size_t s = 0; s < k; s++){ const size_t cs = rd(c, p); found += cs < bs/k; p += 4+cs; }
        if(end) *end = p;
    }
    return found;
}

// the chunk with its blocks in the file in this order, `gap` bytes free between two
inline Bytes moved(const Bytes &c, const std::vector<size_t> &order, const size_t gap = 0){
    const size_t h = header(c), n = count(c);
    Bytes m(c.begin(), c.begin()+h+4*n);
    for(const size_t b : order){
        size_t end = 0;
        streams(c, (long)b, &end);
        wr(m, h+4*b, (uint32_t)m.size());
        m.insert(m.end(), c.begin()+rd(c, h+4*b), c.begin()+end);
        if(b != order.back()) m.insert(m.end(), gap, 0xEE);
    }
    wr(m, 12, (uint32_t)m.size());
    return m;
}

// orders of n blocks: the last first; each second one after the others; the first at the end
inline std::vector<std::pair<const char*, std::vector<size_t>>> orders(const size_t n){
    std::vector<size_t> back, two, first;
    for(size_t b = 0; b < n; b++){ back.push_back(n-1-b); if(b) first.push_back(b); if(b % 2) two.push_back(b); }
    for(size_t b = 0; b < n; b += 2) two.push_back(b);
    first.push_back(0);
    return {{"backwards", back}, {"the odd ones first", two}, {"the first at the end", first}};
}

// chunks whose blocks' starts are damaged, in a file with its blocks in order or not
inline std::vector<std::pair<std::string, Bytes>> damaged(const Bytes &c){
    const size_t h = header(c), n = count(c);
    std::vector<std::pair<std::string, Bytes>> d;
    for(const bool back : {false, true}){
        const Bytes m = back ? moved(c, orders(n)[0].second) : c;
        const std::string in = back ? "backwards, " : "in order, ";
        auto put = [&](const char* what, const size_t b, const uint32_t v){ Bytes x = m; wr(x, h+4*b, v); d.push_back({in+what, x}); };
        put("two blocks with one start", 1, rd(m, h+4*2));
        put("a start inside another block", 1, rd(m, h+4*2)+4);
        put("a start at the chunk's end", 1, (uint32_t)m.size());
        put("a start past the end", 1, (uint32_t)m.size()+1000);
        put("a start below 0", 1, 0x80000010u);
        put("a start in the header", 1, 8);
        // (the last block's bytes, all sound, inside the first block's, which is stored as it is)
        const size_t bs = rd(m, 8), k = m[2] & 0x10 ? 1 : m[3], from = rd(m, h+4*(n-1));
        size_t end = 0;
        streams(m, (long)n-1, &end);
        if(end-from <= bs/k){
            Bytes y = m;
            wr(y, h, (uint32_t)y.size());
            wr(y, h+4*(n-1), (uint32_t)y.size()+4);
            for(size_t s = 0; s < k; s++){
                y.resize(y.size()+4);
                wr(y, y.size()-4, (uint32_t)(bs/k));
                if(!s) y.insert(y.end(), m.begin()+from, m.begin()+end);
                y.resize(y.size()+bs/k-(s ? 0 : end-from), 7);
            }
            wr(y, 12, (uint32_t)y.size());
            d.push_back({in+"a sound block inside another", y});
        }
        Bytes x = m;
        x.resize(x.size()-5);   // (the block that ends last is cut, and the header says so)
        wr(x, 12, (uint32_t)x.size());
        d.push_back({in+"the last bytes missing", x});
    }
    return d;
}

// where each of a zstd frame's Huffman trees of coded weights is described (its first byte is the number of bytes after it)
inline std::vector<size_t> treesOf(const uint8_t* const f){
    const int fcs = f[4] >> 6, single = (f[4] >> 5) & 1;
    std::vector<size_t> at;
    for(size_t q = 5+!single+(fcs ? (size_t)1 << fcs : (size_t)single);; ){
        const size_t h = f[q] | (size_t)f[q+1] << 8 | (size_t)f[q+2] << 16, type = (h >> 1) & 3;
        q += 3;
        if(type == 2 && (f[q] & 3) == 2){
            const int sf = (f[q] >> 2) & 3;
            const size_t t = q+(sf <= 1 ? 3 : sf == 2 ? 4 : 5);
            if(f[t] && f[t] < 128) at.push_back(t);
        }
        if(h & 1) return at;
        q += type == 1 ? 1 : h >> 3;
    }
}

// where a zstd frame's first Huffman tree of coded weights is described (its first byte is the number of bytes after it), if its first block
// has one; else 0
inline size_t treeOf(const uint8_t* const f){
    const int fcs = f[4] >> 6, single = (f[4] >> 5) & 1;
    // (the frame's header, its first block's, and the literals' of 3 to 5 bytes)
    const size_t q = 5+!single+(fcs ? (size_t)1 << fcs : (size_t)single);
    if(((f[q] >> 1) & 3) != 2 || (f[q+3] & 3) != 2) return 0;
    const int sf = (f[q+3] >> 2) & 3;
    const size_t t = q+3+(sf <= 1 ? 3 : sf == 2 ? 4 : 5);
    return f[t] && f[t] < 128 ? t : 0;
}

// a chunk of zstd's in which the weights of a frame's first Huffman tree have no end mark (the last byte of their description is 0): of the
// first stream that has such a tree. trees: 1, or 0 if none has
inline Bytes noEndMark(Bytes c, size_t &trees){
    const size_t bytes = rd(c, 4), size = rd(c, 8);
    trees = 0;
    for(size_t b = 0; b < count(c) && !trees; b++){
        const size_t bs = std::min(size, bytes-b*size), k = !(c[2] & 0x10) && bs == size ? c[3] : 1;
        size_t p = rd(c, header(c)+4*b);
        for(size_t s = 0; s < k && !trees; s++, p += 4+rd(c, p)){
            if(rd(c, p) >= bs/k) continue;
            const size_t t = treeOf(&c[p+4]);
            if(!t) continue;
            c[p+4+t+c[p+4+t]] = 0;
            trees = 1;
            break;
        }
    }
    return c;
}

// counts the streams given to nvCOMP's decompressors while it lives (none without nvCOMP). For a program that reads in one thread
typedef int (*Decompress)(const void* const*, const size_t*, const size_t*, size_t*, size_t, void*, size_t, void* const*, czcuda::NvcompOpts, int*, void*);
template<int K> struct Counted {
    static inline Decompress real = nullptr;
    static inline size_t n = 0;
    static int call(const void* const* in, const size_t* bytes, const size_t* cap, size_t* got, size_t streams, void* temp, size_t tempBytes,
                    void* const* out, czcuda::NvcompOpts o, int* status, void* s){
        n += streams;
        return real(in, bytes, cap, got, streams, temp, tempBytes, out, o, status, s);
    }
};
class Counter {
    czcuda::NvcompApi &nv;
    template<int K> void put(){ if(nv.decompressAsync[K]){ Counted<K>::real = nv.decompressAsync[K]; nv.decompressAsync[K] = Counted<K>::call; } }
    template<int K> void back(){ if(Counted<K>::real) nv.decompressAsync[K] = Counted<K>::real; }
public:
    // (the table of nvCOMP's functions is the library's own, filled at the first read that needs it)
    explicit Counter(const czcuda::Api* a) : nv(const_cast<czcuda::Api*>(a)->nv){ put<czcuda::Zstd>(); put<czcuda::LZ4>(); put<czcuda::Deflate>(); put<czcuda::Gzip>(); put<czcuda::Snappy>(); }
    ~Counter(){ back<czcuda::Zstd>(); back<czcuda::LZ4>(); back<czcuda::Deflate>(); back<czcuda::Gzip>(); back<czcuda::Snappy>(); }
    bool there(const int codec) const { return nv.decompressAsync[codec] != nullptr; }
    size_t n() const { return Counted<czcuda::Zstd>::n+Counted<czcuda::LZ4>::n+Counted<czcuda::Deflate>::n+Counted<czcuda::Gzip>::n+Counted<czcuda::Snappy>::n; }
};
}  // namespace bloscblocks
#endif
