// zstdcheck.h: the rules that zstd's own decoder has for a Huffman tree of coded weights, so that a frame that breaks them is left to the
// CPU, which reports it. The same file in cpp-tiff and cpp-zarr. C++11 of GCC and clang on a little-endian machine, no allocation, no exception, nothing of CUDA; reads only the
// bytes it is given.
// Define ZSTDCHECK_NAMESPACE, a name of the library's own, before including it (inside #pragma GCC visibility push(hidden), with
// <cstdint> and <cstring> included before that).
#ifndef ZSTDCHECK_H
#define ZSTDCHECK_H
#ifndef ZSTDCHECK_NAMESPACE
#error "define ZSTDCHECK_NAMESPACE, a name of the library's own, before including zstdcheck.h"
#endif
#include <cstdint>
#include <cstring>

namespace ZSTDCHECK_NAMESPACE {

// Whether the n bytes p (those after a tree description's first byte, which is their number, under 128) hold FSE-coded weights that
// zstd's decoder accepts (RFC 8878 4.2.1, as its HUF_readStats reads them): a table of at most 64 states that adds up, a bitstream
// with its end mark, at most 255 weights, that leave a power of two for the last symbol, no code over 12 bits, and an even number of
// codes of the longest length; and no count for a weight over 11, which zstd never writes, and for which its decoder has no room beside a
// table of 64 states (beside one of 32 it has, and takes some of them).
inline bool fseWeightsOk(const uint8_t* p, const uint64_t n){
    if(!n || (p[0] & 15) > 1 || !p[n-1]) return false;
    // (the table's description: its bits from the start on, lowest first; past the end they read as 0)
    const int log = (p[0] & 15) + 5, size = 1 << log;
    uint64_t at = 4;
    auto peek = [&]() -> uint32_t {
        uint32_t v = 0;
        if((at >> 3) + 4 <= n) std::memcpy(&v, p + (at >> 3), 4);
        else for(uint64_t i = 0; (at >> 3) + i < n; i++) v |= (uint32_t)p[(at >> 3) + i] << (8*i);
        return v >> (at & 7);
    };
    // (of each state: its weight's share of the total, with 1 << 20 more for a weight of 1, and what follows it: bits to read, 6 less these << 8, first state << 16)
    uint32_t share[64];
    uint32_t next[64];
    uint8_t sym[64];
    int count[256], nSym = 0, left = size, high = size - 1;
    while(left > 0){
        const int k = 32 - __builtin_clz((uint32_t)left + 1);
        const uint32_t low = (1u << (k - 1)) - 1, few = (1u << k) - 2 - (uint32_t)left;
        uint32_t v = peek() & ((1u << k) - 1);
        if((v & low) < few){ v &= low; at += (uint64_t)k - 1; }
        else{ at += (uint64_t)k; if(v > low) v -= few; }
        const int c = (int)v - 1;
        if(nSym > 255 || c > left) return false;
        if(c && nSym > 11) return false;
        count[nSym] = c;
        if(c < 0) sym[high--] = (uint8_t)nSym;
        nSym++;
        left -= c < 0 ? 1 : c;
        // (after a count of 0: how many more of 0 follow, 2 bits at a time, 3: and more)
        for(int r = c ? 0 : 3; r == 3; ){
            r = (int)(peek() & 3);
            at += 2;
            if(nSym + r > 256) return false;
            for(int i = 0; i < r; i++) count[nSym++] = 0;
        }
    }
    const uint64_t used = (at + 7)/8;
    if(used >= n) return false;
    // (its states)
    int pos = 0;
    const int step = (size >> 1) + (size >> 3) + 3;
    for(int s = 0; s < nSym; s++) for(int i = 0; i < count[s]; i++){
        sym[pos] = (uint8_t)s;
        do pos = (pos + step) & (size - 1); while(pos > high);
    }
    for(int s = 0; s < nSym; s++) if(count[s] < 0) count[s] = 1;
    for(int i = 0; i < size; i++){
        const int s = sym[i], x = count[s]++, b = log + __builtin_clz((uint32_t)x) - 31;
        next[i] = (uint32_t)(b | (6 - b) << 8 | ((x << b) - size) << 16);
        share[i] = (1u << s) >> 1 | (uint32_t)(s == 1) << 20;
    }
    // (the weights: from the last bit on, by two states in turn, until the bits run out. bits: the ones that are left, at the top of a word
    // of 64, have of them)
    const uint8_t* const q = p + used;
    int64_t left64 = (int64_t)(n - used)*8 - 1 - (__builtin_clz((uint32_t)p[n-1]) - 24);
    // (the 64 bits that end at bit `end` of q; bits before its first read as 0)
    auto word = [&](const int64_t end) -> uint64_t {
        uint64_t v = 0;
        if(end >= 64){
            const int64_t from = end - 64;
            std::memcpy(&v, q + (from >> 3), 8);
            if(from & 7) v = v >> (from & 7) | (uint64_t)q[(from >> 3) + 8] << (64 - (from & 7));
            return v;
        }
        if(end <= 0) return 0;
        for(int64_t i = 0; i <= (end - 1) >> 3; i++) v |= (uint64_t)q[i] << (8*i);
        return v << (64 - end);
    };
    uint64_t w = word(left64);
    uint32_t a = (uint32_t)(w >> (64 - log)), b = (uint32_t)(w << log >> (64 - log)), total = 0;
    left64 -= 2*log;
    if(left64 < 0) return false;
    int k = 0;
    // (the state after x, by the first bits of w)
    auto after = [](const uint32_t x, const uint64_t v) -> uint32_t { return (x >> 16) + ((uint32_t)(v >> 58) >> (x >> 8 & 255)); };
    // (8 weights take 48 bits at most: while so many are left, none of them is the last)
    for(; left64 >= 48 && k <= 240; k += 8){
        w = word(left64);
        uint32_t taken = 0;
        for(int i = 0; i < 4; i++){
            const uint32_t x = next[a], y = next[b];
            total += share[a] + share[b];
            a = after(x, w);
            b = after(y, w << (x & 255));
            w <<= (x + y) & 255;
            taken += (x + y) & 255;
        }
        left64 -= taken;
    }
    // (the rest one by one: where they are few, all their bits are in w at once)
    w = word(left64);
    for(bool last = false; ; k++){
        total += share[a];
        if(last) break;
        if(k > 253) return false;
        const uint32_t x = next[a], c = after(x, w);
        const bool all = left64 <= 64;
        left64 -= x & 255;
        last = left64 < 0;
        w = all ? w << (x & 255) : word(left64);
        a = b;
        b = c;
    }
    const uint32_t ones = total >> 20;
    total &= (1u << 20) - 1;
    if(!total) return false;
    const int length = 32 - __builtin_clz(total);
    const uint32_t rest = (1u << length) - total, all = ones + (rest == 1);
    return length <= 12 && !(rest & (rest - 1)) && all >= 2 && !(all & 1);
}

}
#endif
