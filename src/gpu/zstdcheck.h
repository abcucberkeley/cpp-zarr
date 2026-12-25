// zstdcheck.h: the rules that zstd's own decoder has for a Huffman tree of coded weights, so that a frame that breaks them is left to the
// CPU, which reports it; and frames whose headers or few sequences name offsets larger than the frame are decoded on the CPU, which reports
// them. The same file in cpp-tiff and cpp-zarr. C++11 of GCC and clang on a little-endian machine, no allocation, no exception, nothing of CUDA; reads only the
// bytes it is given.
// Define ZSTDCHECK_NAMESPACE, a name of the library's own, before including it (inside #pragma GCC visibility push(hidden), with
// <cstdint> and <cstring> included before that).
#ifndef ZSTDCHECK_H
#define ZSTDCHECK_H
#ifndef ZSTDCHECK_NAMESPACE
#error "define ZSTDCHECK_NAMESPACE, a name of the library's own, before including zstdcheck.h"
#endif
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ZSTDCHECK_NAMESPACE {

// The 64 bits that end at bit `end` of q; bits before its first read as 0
inline uint64_t bitsTo(const uint8_t* const q, const int64_t end){
    uint64_t v = 0;
    if(end >= 64){
        const int64_t from = end - 64;
        std::memcpy(&v, q + (from >> 3), 8);
        if(from & 7) v = v >> (from & 7) | (uint64_t)q[(from >> 3) + 8] << (64 - (from & 7));
        return v;
    }
    if(end <= 0) return 0;
    // (the 1 to 8 bytes there are: of 4 and more the first 4 and the last 4)
    const int64_t bytes = (end + 7) >> 3;
    if(bytes >= 4){
        uint32_t low = 0, high = 0;
        std::memcpy(&low, q, 4);
        std::memcpy(&high, q + bytes - 4, 4);
        v = low | (uint64_t)high << (8*(bytes - 4));
    }
    else for(int64_t i = 0; i < bytes; i++) v |= (uint64_t)q[i] << (8*i);
    return v << (64 - end);
}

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
    auto word = [&](const int64_t end) -> uint64_t { return bitsTo(q, end); };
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

// Whether an offset code names only offsets larger than a frame of `size` decoded bytes (codes 0 and 1 repeat an earlier offset)
inline bool offsetTooLarge(const int code, const uint64_t size){ return code > 1 && ((uint64_t)1 << code) - 3 > size; }

// The kinds of a block's sequence codes, in the order of their tables in its header
enum SeqKind { Literals, Offsets, Matches };

// The bits that follow a code, and the shortest length it names (for an offset: its value)
inline uint32_t codeBits(const SeqKind k, const uint32_t code){
    static const uint8_t lit[36] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    static const uint8_t match[53] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                      1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    return k == Literals ? lit[code] : k == Matches ? match[code] : code;
}
inline uint32_t codeFrom(const SeqKind k, const uint32_t code){
    static const uint32_t lit[20] = {16, 18, 20, 22, 24, 28, 32, 40, 48, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536};
    static const uint32_t match[21] = {35, 37, 39, 41, 43, 47, 51, 59, 67, 83, 99, 131, 259, 515, 1027, 2051, 4099, 8195, 16387, 32771, 65539};
    if(k == Literals) return code < 16 ? code : lit[code-16];
    if(k == Matches) return code < 32 ? code + 3 : match[code-32];
    return 1u << code;
}
// (the longest that a code names)
inline uint32_t codeTo(const SeqKind k, const uint32_t code){ return codeFrom(k, code) + (uint32_t)(((uint64_t)1 << codeBits(k, code)) - 1); }
inline uint32_t mostCode(const SeqKind k){ return k == Literals ? 35 : k == Matches ? 52 : 31; }

// A table for a kind of a block's sequence codes, as its header has it: predefined, one code (*at), or described by the n bytes at `at`
struct SeqTable {
    enum Kind { Predefined, OneCode, Described };
    const uint8_t* at;
    uint64_t n;
    Kind kind;
    int log;              // (0 to 9: `cells` are made, once for all the blocks that use the table; -1: not yet)
    uint64_t cells[512];
    // (what `names` sets, for every kind, whoever reads the table's header: its codes, a bit each, its highest one, and the longest that one names.
    // No codes: `names` has not been called for the table)
    uint64_t codes = 0;
    int highest;
    uint32_t longest;
    int widest;           // (no cell of it takes more bits)
    void set(const Kind k, const uint8_t* const p, const uint64_t bytes){ kind = k; at = p; n = bytes; log = -1; codes = 0; }
    void names(const SeqKind k, const uint64_t bits){ codes = bits; highest = bits ? 63 - __builtin_clzll(bits) : 0; longest = codeTo(k, (uint32_t)highest); }
};
// What a frame's last block with sequences leaves for one that repeats its tables
struct SeqTables { SeqTable literals, offsets, matches; };

inline const uint32_t* predefinedCells(const SeqKind k){
    // (the predefined tables' cells, as seqCells makes them of RFC 8878 3.1.1.3.2.2's counts)
    static const uint32_t litCells[64] = {
        0x40000, 0x40010, 0x150020, 0x350000, 0x450000, 0x650000, 0x750000, 0x950000, 0xa50000, 0xc50000, 0xe60000, 0x5050000, 0x5250000, 0x5350000,
        0x9550000, 0xd650000, 0x11850000, 0x19950020, 0x1da50000, 0x21b60000, 0x29d60000, 0x31f60000, 0x40020, 0x140000, 0x250000, 0x450020, 0x550000,
        0x750020, 0x850000, 0xa50020, 0xb50000, 0xd60000, 0x5050020, 0x5150000, 0x5350020, 0x9450000, 0xd650020, 0xd750000, 0x19940000, 0x19940010,
        0x1da50020, 0x25c60000, 0x2de60000, 0x40030, 0x140010, 0x250020, 0x350020, 0x550020, 0x650020, 0x850020, 0x950020, 0xb50020, 0xc50020,
        0xf60000, 0x5150020, 0x5250020, 0x9450020, 0x9550020, 0xd750020, 0x11850020, 0x42360000, 0x3e260000, 0x3a160000, 0x36060000};
    static const uint32_t matchCells[64] = {
        0x60000, 0x140000, 0x250020, 0x350000, 0x550000, 0x650000, 0x850000, 0xa60000, 0xd60000, 0x1060000, 0x1360000, 0x1660000, 0x1960000,
        0x1c60000, 0x1f60000, 0x6160000, 0x6360000, 0xa560000, 0xe760000, 0x12960000, 0x1eb60000, 0x26d60000, 0x140010, 0x240000, 0x350020, 0x450000,
        0x650020, 0x750000, 0x960000, 0xc60000, 0xf60000, 0x1260000, 0x1560000, 0x1860000, 0x1b60000, 0x1e60000, 0x6060000, 0x6260000, 0xa460000,
        0xe660000, 0x12860000, 0x16a60000, 0x22c60000, 0x140020, 0x140030, 0x240010, 0x450020, 0x550020, 0x750020, 0x850020, 0xb60000, 0xe60000,
        0x1160000, 0x1460000, 0x1760000, 0x1a60000, 0x1d60000, 0x43460000, 0x3f360000, 0x3b260000, 0x37160000, 0x33060000, 0x2ef60000, 0x2ae60000};
    static const uint32_t offsetCells[32] = {
        0x50000, 0x18640000, 0x24950000, 0x3cf50000, 0x55550000, 0xc350000, 0x1c740000, 0x30c50000, 0x49250000, 0x5d750000, 0x14550000, 0x20840000,
        0x38e50000, 0x51450000, 0x8250000, 0x1c740010, 0x2cb50000, 0x45150000, 0x59650000, 0x10450000, 0x20840010, 0x34d50000, 0x4d350000, 0x4150000,
        0x18640010, 0x28a50000, 0x41050000, 0x71c50000, 0x6db50000, 0x69a50000, 0x65950000, 0x61850000};
    return k == Literals ? litCells : k == Matches ? matchCells : offsetCells;
}
// A table's cells for the walk, 8 bytes each: the shortest length its code names (an offset: its value) | the first state after it << 32 | the bits
// to add to that << 48 | these and the bits that follow the code << 56. Three cells' bits add up without a carry
inline uint64_t walkCell(const uint64_t codes, const uint32_t next, const uint32_t bits){ return codes + ((uint64_t)next << 32 | ((uint64_t)bits << 48) * 257); }
struct WalkCells {
    uint64_t codes[3][64], predefined[3][64];      // (a code's share of its cells, and the predefined tables': made once a process)
    WalkCells() : codes(), predefined() {
        for(const SeqKind k : {Literals, Offsets, Matches}){
            for(uint32_t c = 0; c <= mostCode(k); c++) codes[k][c] = codeFrom(k, c) | (uint64_t)codeBits(k, c) << 56;
            const uint32_t* const from = predefinedCells(k);
            for(int i = 0; i < (k == Offsets ? 32 : 64); i++) predefined[k][i] = walkCell(codes[k][from[i] >> 20 & 63], from[i] & 0xffff, from[i] >> 16 & 15);
        }
    }
};
// A described table's cells, by its codes' shares of them (its log to t.log, the bytes of its description to
// *used): whether that adds up, for codes up to `most` and at most 1 << mostLog states
inline bool describedCells(SeqTable &t, const SeqKind kind, const uint64_t* const codes, const int most, const int mostLog, uint64_t* const used){
    uint64_t at = 4;
    auto peek = [&]() -> uint32_t {
        uint32_t v = 0;
        if((at >> 3) + 4 <= t.n) std::memcpy(&v, t.at + (at >> 3), 4);
        else for(uint64_t i = 0; (at >> 3) + i < t.n; i++) v |= (uint32_t)t.at[(at >> 3) + i] << (8*i);
        return v >> (at & 7);
    };
    const int log = t.n ? (t.at[0] & 15) + 5 : 99;
    if(log > mostLog) return false;
    const int size = 1 << log;
    uint8_t sym[512], in[513];
    int count[53], nSym = 0, left = size, high = size - 1;
    while(left > 0){
        const int k = 32 - __builtin_clz((uint32_t)left + 1);
        const uint32_t low = (1u << (k - 1)) - 1, few = (1u << k) - 2 - (uint32_t)left;
        uint32_t v = peek() & ((1u << k) - 1);
        if((v & low) < few){ v &= low; at += (uint64_t)k - 1; }
        else{ at += (uint64_t)k; if(v > low) v -= few; }
        const int c = (int)v - 1;
        if(nSym > most || c > left) return false;
        count[nSym] = c;
        if(c < 0) sym[high--] = (uint8_t)nSym;
        nSym++;
        left -= c < 0 ? 1 : c;
        for(int r = c ? 0 : 3; r == 3; ){
            r = (int)(peek() & 3);
            at += 2;
            if(nSym + r > most + 1) return false;
            for(int i = 0; i < r; i++) count[nSym++] = 0;
        }
    }
    if(used) *used = (at + 7) >> 3;
    // (its codes in order, each as often as it has states, then spread over the states that the rare ones at the end leave)
    int k = 0, pos = 0;
    uint64_t bits = 0;
    for(int c = 0; c < nSym; c++){
        bits |= (uint64_t)(count[c] != 0) << c;
        if(count[c] < 0) count[c] = 1;
        else{ std::memset(in + k, c, (size_t)count[c]); k += count[c]; }
    }
    in[k] = 0;
    k = 0;
    const int step = (size >> 1) + (size >> 3) + 3;
    for(int i = 0; i < size; i++){
        const bool taken = pos > high;
        sym[pos] = taken ? sym[pos] : in[k];
        k += !taken;
        pos = (pos + step) & (size - 1);
    }
    for(int i = 0; i < size; i++){
        const uint32_t x = (uint32_t)count[sym[i]]++, b = (uint32_t)(log + __builtin_clz(x) - 31);
        t.cells[i] = walkCell(codes[sym[i]], (x << b) - (uint32_t)size, b);
    }
    t.log = log;
    t.names(kind, bits);
    return true;
}

// A table's log is t.log. Made once for all the blocks that use the table; null: a table that does not add up (used: the bytes of its description)
inline const uint64_t* cellsOf(SeqTable &t, const SeqKind k, uint64_t* const used = nullptr){
    static const WalkCells all;
    if(t.kind == SeqTable::Predefined){
        t.log = k == Offsets ? 5 : 6;
        t.names(k, ((uint64_t)2 << (k == Offsets ? 28 : mostCode(k))) - 1);
        t.widest = t.log + (int)codeBits(k, (uint32_t)t.highest);
        return all.predefined[k];
    }
    if(t.log >= 0) return t.cells;
    const int most = (int)mostCode(k);
    if(t.kind == SeqTable::OneCode){
        if(*t.at > most) return nullptr;
        t.log = 0;
        t.names(k, (uint64_t)1 << *t.at);
        t.cells[0] = all.codes[k][*t.at];
    }
    else if(!describedCells(t, k, all.codes[k], most, k == Offsets ? 8 : 9, used)) return nullptr;
    t.widest = t.log + (int)codeBits(k, (uint32_t)t.highest);
    return t.cells;
}

// Where a frame that is followed stands: its decoded bytes so far, the literals its block has left, and the last three offsets
// (byLengths: the blocks walked by their lengths; byNews: those that LaneHow::News walked. `last` is known where a frame has none of either)
struct Followed { uint64_t at, literals, last[3], byLengths, byNews; };

// What a block may make
const uint64_t BlockMost = 128 << 10;

// How a block's sequences are walked. Offsets: none names an offset larger than a frame of `size` decoded bytes; codes gets a bit for each offset
// code read. Each: every length and offset is read, and no offset goes back before the frame's start. Lengths: the offsets' values are passed
// over, for a block none of whose codes can name one that goes back too far. The last two: no literals are taken that are not there, and
// the block makes BlockMost bytes at most
enum class Walk { Offsets, Each, Lengths };

// Whether the bits of a block's nSeq sequences, in the n bytes q, come out even (none is read after the last sequence), and what `how` asks holds
template<Walk how> bool walkSequences(const uint8_t* const q, const uint64_t n, const uint64_t nSeq, SeqTable &literals, SeqTable &offsets,
                                      SeqTable &matches, const uint64_t size, uint64_t &codes, Followed* const f){
    if(!n || !q[n-1] || !nSeq) return false;
    const uint64_t* const lits = cellsOf(literals, Literals);
    const uint64_t* const matchCells = cellsOf(matches, Matches);
    const uint64_t* const offs = cellsOf(offsets, Offsets);
    if(!lits || !matchCells || !offs) return false;
    // (the bits are taken from the last one on, a sequence's in one go: the ones left end at `left`, and are read from there upwards, 57 at
    // least, low bits first: the next states', the lengths', the offset's. The bytes at the end are read from a copy with 8 more behind it)
    uint8_t tail[32] = {};
    const uint64_t copied = n < 24 ? n : 24;
    std::memcpy(tail, q + n - copied, copied);
    auto load = [](const uint8_t* const from, const uint64_t place) -> uint64_t {
        uint64_t v;
        std::memcpy(&v, from + (place >> 3), 8);
        return v >> (place & 7);
    };
    auto read = [&](const uint64_t place, const bool atEnd) __attribute__((always_inline)) -> uint64_t {
        return atEnd && place + 64 > n*8 ? load(tail, place - (n - copied)*8) : load(q, place);
    };
    auto low = [](const uint64_t v, const uint64_t k) -> uint64_t { return v & (((uint64_t)1 << k) - 1); };
    int64_t left = (int64_t)n*8 - 1 - (__builtin_clz((uint32_t)q[n-1]) - 24) - (literals.log + offsets.log + matches.log);
    if(left < 0) return false;
    const uint64_t w = read((uint64_t)left, true);
    uint64_t m = low(w, (uint64_t)matches.log), o = low(w >> matches.log, (uint64_t)offsets.log),
             l = low(w >> matches.log >> offsets.log, (uint64_t)literals.log);
    // (what is wrong with a sequence is kept, and looked at after the last one: the highest bit of `bad`)
    uint64_t seen = 0, bad = 0, at = 0, taken = 0, last0 = 0, last1 = 0, last2 = 0;
    if(how != Walk::Offsets) at = f->at;
    if(how == Walk::Each){ last0 = f->last[0]; last1 = f->last[1]; last2 = f->last[2]; }
    const uint64_t start = at;
    // (a sequence: its cells, its lengths' bits in v, its offset's in u)
    auto take = [&](const uint64_t a, const uint64_t b, const uint64_t c, const uint64_t v, const uint64_t u) __attribute__((always_inline)) {
        if(how == Walk::Offsets){
            // (codes 0 and 1 name one of the last three offsets, and stay under any size + 3)
            bad |= size + 3 - ((uint32_t)c + u);
            seen |= (uint32_t)c;
            return;
        }
        // (one bit may be missing where both lengths have 16: these make more than BlockMost without it)
        const uint64_t litBits = (a >> 56) - (a >> 48 & 255), matchBits = (b >> 56) - (b >> 48 & 255);
        const uint64_t lit = (uint32_t)a + low(v, litBits), match = (uint32_t)b + low(v >> litBits, matchBits);
        taken += lit;
        at += lit;
        if(how == Walk::Each){
            // (values 1 to 3: one of the last three offsets, the next one after no literals, and the last less 1 for the one after them)
            const uint64_t value = (uint32_t)c + u, which = value + (lit == 0);
            uint64_t offset = value - 3;
            if(value > 3){ last2 = last1; last1 = last0; }
            else{
                offset = which == 1 ? last0 : which == 2 ? last1 : which == 3 ? last2 : last0 - 1;
                if(which > 2) last2 = last1;
                if(which > 1) last1 = last0;
            }
            last0 = offset;
            bad |= (at - offset) | (offset - 1);
        }
        at += match;
    };
    // (a sequence and the states after it. enough: whether its bits are known to be there)
    auto step = [&](const bool enough, const bool atEnd) __attribute__((always_inline)) -> bool {
        const uint64_t a = lits[l], b = matchCells[m], c = offs[o], sum = a + b + c;
        const uint64_t x = how == Walk::Lengths ? 0 : (c >> 56) - (c >> 48 & 255), before = (uint64_t)left - x;
        left -= (int64_t)(sum >> 56);
        if(!enough && left < 0) return false;
        uint64_t v = read((uint64_t)left, atEnd);
        const uint64_t ob = c >> 48 & 255, mb = b >> 48 & 255, lb = a >> 48 & 255;
        o = (c >> 32 & 0xffff) + low(v, ob);
        v >>= ob;
        m = (b >> 32 & 0xffff) + low(v, mb);
        v >>= mb;
        l = (a >> 32 & 0xffff) + low(v, lb);
        take(a, b, c, v >> lb, how == Walk::Lengths ? 0 : low(read(before, atEnd), x));
        return true;
    };
    uint64_t i = nSeq - 1;
    for(; i && left + 64 > (int64_t)n*8; i--) if(!step(false, true)) return false;
    const uint64_t widest = (uint64_t)std::max(1, literals.widest + offsets.widest + matches.widest);
    while(i){
        const uint64_t sure = std::min(i, (uint64_t)left/widest);
        for(uint64_t k = 0; k < sure; k++) step(true, false);
        i -= sure;
        if(i && !sure){
            if(!step(false, true)) return false;
            i--;
        }
    }
    // (the last one, with no states after it: its bits begin at the first one)
    const uint64_t a = lits[l], b = matchCells[m], c = offs[o], x = (c >> 56) - (c >> 48 & 255), sum = a + b + c;
    if(left != (int64_t)((sum >> 56) - (sum >> 48 & 255))) return false;
    take(a, b, c, read(0, true), low(read((uint64_t)left - x, true), x));
    if(bad >> 63) return false;
    codes = seen;
    if(how != Walk::Offsets){
        if(taken > f->literals || at - start > BlockMost || at > size) return false;
        f->literals -= taken;
        f->at = at;
        // (the offsets that a block walked by its lengths leaves are not known: in a sound frame `at` at most, which is what they count as)
        if(how == Walk::Lengths) last0 = last1 = last2 = at;
        f->last[0] = last0; f->last[1] = last1; f->last[2] = last2;
    }
    return true;
}

// Whether a block's sequences can name the last offset less 1 (offset code 1 after no literals), by the codes that they, or its tables, have. Such
// a block is followed with every offset read
inline bool lastLessOne(const uint64_t offsets, const uint64_t literals){ return (offsets >> 1 & 1) && (literals & 1); }

// What a frame's headers, and the offset codes read, allow. front: the bytes its offsets can go back (the offsets a frame starts with, 1, 4 and
// 8, belong to no code); most: the bytes it can make; sequences: all of its, and
// blocks: of its blocks with sequences
struct Reach {
    uint64_t front, most, sequences, blocks;
    Reach() : front(8), most(0), sequences(0), blocks(0), unknown(false) {}
    void bytes(const uint64_t n){ most = most + n < most ? ~(uint64_t)0 : most + n; }
    // (whether no offset goes back before the start, and no byte behind the end, of a buffer of `size` bytes with the frame's first at `place`.
    // Not told of a frame one of whose tables is not known: it is followed wherever it lies)
    bool staysIn(const uint64_t place, const uint64_t size) const { return !unknown && front <= place && place <= size && most <= size - place; }
    // (the bytes of its reach in front of such a buffer, and those behind its end: all there is where staysIn is not told)
    uint64_t before(const uint64_t place) const { return front > place ? front - place : 0; }
    uint64_t past(const uint64_t place, const uint64_t size) const {
        if(unknown || place + most < place) return ~(uint64_t)0;
        return place + most > size ? place + most - size : 0;
    }
    // What following the frame takes, in ns of one thread, reckoned from its headers: the same for the same frame on every machine and with any number of threads
    uint64_t followNs() const { return 8*sequences + 1300*blocks; }
    void offset(const int code){ if(code > 1){ const uint64_t to = ((uint64_t)2 << code) - 4; if(to > front) front = to; } }
    // (a compressed block's: of literals and sequences. codes: the offset codes read, 0 where its table's are taken)
    void block(const uint64_t literals, const uint64_t nSeq, const SeqTables &t, const uint64_t codes){
        uint64_t n = literals;
        if(nSeq){
            sequences += nSeq;
            blocks++;
            const uint64_t named = codes ? codes : t.offsets.codes;
            // (a table that `names` was not called for: nothing is known of the frame, which is followed wherever it lies)
            const bool none = !t.offsets.codes || !t.literals.codes || !t.matches.codes;
            if(named) offset(63 - __builtin_clzll(named));
            unknown = unknown || none;
            // (the codes can take more literals than the block has)
            if(!none) n = std::max(n, nSeq*t.literals.longest) + nSeq*t.matches.longest;
            // (a byte more a sequence where they can name the last offset less 1)
            if(lastLessOne(named, t.literals.codes)) n += nSeq;
        }
        bytes(n);
    }
private:
    bool unknown;          // (staysIn answers for it)
};

// How a lane walks its block. Lengths and Each: as in Walk. News: for a block that cannot name the last offset less 1 (lastLessOne): one of the last three
// offsets was held against the frame's start when it was named, and the bytes have only grown since, so that the new ones alone are held against it
// (the offsets a frame starts with need 8 bytes in front). What the block needs in front of its own start is looked at once those bytes are known
enum class LaneHow { Lengths, News, Each };

// Two blocks are walked at once, a sequence of the one and one of the other in turn: a sequence waits for the one before it, and the other block's
// fit into that time. A block on its way: Lane
struct Lane {
    const uint8_t* q;
    const uint64_t *lits, *offs, *matches;
    int64_t left;                        // (as in walkSequences; toGo: the sequences before the last; sure: those that read nothing in front of the frame.
                                         // A block with too few bits is refused behind its last step)
    uint64_t l, o, m, toGo, sure, widest;
    uint64_t at, taken, last0, last1, last2, bad;   // (bad: Each: its highest bit; News: the bytes needed in front of the block)
    uint64_t n, copied, start, room;     // (room: the bits in front of q in the frame)
    uint64_t early;                      // (sequences to walk as Each before News: a frame's first ones)
    int unknown;                         // (Each: a bit for each of the last three offsets that is not known, where a block before this one was not walked as
    uint64_t watched;                    // Each: the bytes so far stand for it, as no sound frame's goes back farther; and the sequences walked with one)
    bool again;                          // (one of them less 1 was asked for: only the frame's start can tell it)
    LaneHow how;
    uint8_t tail[32];
};
inline uint64_t bitsAt(const uint8_t* const from, const uint64_t place){
    uint64_t v;
    std::memcpy(&v, from + ((int64_t)place >> 3), 8);
    return v >> (place & 7);
}
// (the low k bits of v, and v without them. Only the lowest byte of k is taken, which is 63 at most)
struct PlainBits {
    __attribute__((always_inline)) static inline uint64_t low(const uint64_t v, const uint64_t k){ return v & (((uint64_t)1 << (k & 63)) - 1); }
    __attribute__((always_inline)) static inline uint64_t past(const uint64_t v, const uint64_t k){ return v >> (k & 63); }
};
#if defined(__x86_64__) && !defined(ZSTDCHECK_NO_BMI2)
#define ZSTDCHECK_BMI2 1
// (the same by the two instructions that CPUs with BMI2 have for it: one step each)
struct Bmi2Bits {
    __attribute__((always_inline)) static inline uint64_t low(const uint64_t v, const uint64_t k){
        uint64_t r;
        __asm__("bzhi{q %2, %1, %0| %0, %1, %2}" : "=r"(r) : "r"(v), "r"(k) : "cc");
        return r;
    }
    __attribute__((always_inline)) static inline uint64_t past(const uint64_t v, const uint64_t k){
        uint64_t r;
        __asm__("shrx{q %2, %1, %0| %0, %1, %2}" : "=r"(r) : "r"(v), "r"(k));
        return r;
    }
};
#endif
inline uint64_t lowBits(const uint64_t v, const uint64_t k){ return PlainBits::low(v, k); }
inline uint64_t laneRead(const Lane &w, const uint64_t place, const bool atEnd){
    return atEnd && place + 64 > w.n*8 ? bitsAt(w.tail, place - (w.n - w.copied)*8) : bitsAt(w.q, place);
}
// What a loop has of a lane in registers
template<class Bits> struct Walker {
    const uint8_t* q;
    const uint64_t *lits, *offs, *matches;
    uint64_t left, l, o, m, at, taken, last0, last1, last2, bad;
    explicit Walker(const Lane &w) : q(w.q), lits(w.lits), offs(w.offs), matches(w.matches), left((uint64_t)w.left), l(w.l), o(w.o), m(w.m), at(w.at), taken(w.taken),
                                     last0(w.last0), last1(w.last1), last2(w.last2), bad(w.bad) {}
    void to(Lane &w) const {
        w.left = (int64_t)left; w.l = l; w.o = o; w.m = m; w.at = at; w.taken = taken;
        w.last0 = last0; w.last1 = last1; w.last2 = last2; w.bad = bad;
    }
    // (a sequence: its cells, its lengths' bits in v, its offset's in u; as in walkSequences, but `at` has the matches alone by lengths)
    template<LaneHow How> __attribute__((always_inline)) inline void take(const uint64_t a, const uint64_t b, const uint64_t c, const uint64_t v, const uint64_t u){
        const uint64_t litBits = (a >> 56) - (a >> 48);
        const uint64_t lit = (uint32_t)a + Bits::low(v, litBits), match = (uint32_t)b + Bits::low(Bits::past(v, litBits), (b >> 56) - (b >> 48));
        taken += lit;
        if(How == LaneHow::News){
            at += lit;
            const int64_t back = (int64_t)((uint32_t)c + u) - 3 - (int64_t)at;
            bad = back > (int64_t)bad ? (uint64_t)back : bad;
        }
        if(How == LaneHow::Each){
            at += lit;
            const uint64_t value = (uint32_t)c + u, which = value + (lit == 0);
            uint64_t offset = value - 3;
            if(value > 3){ last2 = last1; last1 = last0; }
            else{
                offset = which == 1 ? last0 : which == 2 ? last1 : which == 3 ? last2 : last0 - 1;
                if(which > 2) last2 = last1;
                if(which > 1) last1 = last0;
            }
            last0 = offset;
            bad |= (at - offset) | (offset - 1);
        }
        at += match;
    }
    // (the states after a sequence, by the bits v: what is left of them)
    __attribute__((always_inline)) inline uint64_t after(const uint64_t a, const uint64_t b, const uint64_t c, uint64_t v){
        o = (c >> 32 & 0xffff) + Bits::low(v, c >> 48);
        v = Bits::past(v, c >> 48);
        m = (b >> 32 & 0xffff) + Bits::low(v, b >> 48);
        v = Bits::past(v, b >> 48);
        l = (a >> 32 & 0xffff) + Bits::low(v, a >> 48);
        return Bits::past(v, a >> 48);
    }
    __attribute__((always_inline)) static inline uint64_t at8(const uint8_t* const from, const uint64_t place){
        uint64_t v;
        std::memcpy(&v, from + ((int64_t)place >> 3), 8);
        return Bits::past(v, place & 7);
    }
    // (a sequence whose bits are there, 8 bytes at least from the end)
    template<LaneHow How> __attribute__((always_inline)) inline void step(){
        const uint64_t a = lits[l], b = matches[m], c = offs[o];
        const uint64_t x = How != LaneHow::Lengths ? (c >> 56) - (c >> 48 & 255) : 0, before = left - x;
        left -= (a + b + c) >> 56;
        const uint64_t v = after(a, b, c, at8(q, left));
        take<How>(a, b, c, v, How != LaneHow::Lengths ? Bits::low(at8(q, before), x) : 0);
    }
};
template<class Bits, LaneHow A> __attribute__((always_inline)) inline void walkOne(Lane &w, const uint64_t k){
    Walker<Bits> x(w);
    for(uint64_t i = 0; i < k; i++) x.template step<A>();
    x.to(w);
}
template<class Bits, LaneHow A, LaneHow B> __attribute__((always_inline)) inline void walkTwo(Lane &w, Lane &y, const uint64_t k){
    Walker<Bits> x(w), z(y);
    for(uint64_t i = 0; i < k; i++){ x.template step<A>(); z.template step<B>(); }
    x.to(w);
    z.to(y);
}
// (k sequences of each: one lane, or two)
template<class Bits, LaneHow A> void walkWith(Lane &w, Lane* const y, const uint64_t k){
    if(!y) walkOne<Bits, A>(w, k);
    else if(y->how == LaneHow::Each) walkTwo<Bits, A, LaneHow::Each>(w, *y, k);
    else if(y->how == LaneHow::News) walkTwo<Bits, A, LaneHow::News>(w, *y, k);
    else walkTwo<Bits, A, LaneHow::Lengths>(w, *y, k);
}
template<class Bits> void walkLanes(Lane* const w, Lane* const y, const uint64_t k){
    if(w->how == LaneHow::Each) walkWith<Bits, LaneHow::Each>(*w, y, k);
    else if(w->how == LaneHow::News) walkWith<Bits, LaneHow::News>(*w, y, k);
    else walkWith<Bits, LaneHow::Lengths>(*w, y, k);
}
typedef void (*WalkLanes)(Lane*, Lane*, uint64_t);
inline WalkLanes walkFor(){
#ifdef ZSTDCHECK_BMI2
    __builtin_cpu_init();
    if(__builtin_cpu_supports("bmi2")) return walkLanes<Bmi2Bits>;
#endif
    return walkLanes<PlainBits>;
}

// A block, as its header has it: its literals, and its sequences with their tables (nSeq 0: none, its literals are all it makes)
struct SeqBlock {
    const uint8_t* s;
    uint64_t bytes, nSeq, literals, front;       // (front: the bytes that its offset codes can go back)
    const SeqTable *lits, *offs, *matches;
    bool compressed, less;                       // (less: lastLessOne, by its tables)
};
// The tables of a frame that is followed: two of each kind, for a block on its way and the next one
struct FrameTables { SeqTables of[2]; };

// A frame that is followed. inFront, every: see followSome
struct FrameWalk {
    const uint8_t* p;
    uint64_t n, size, inFront, q;
    bool every, some, last, have, active;
    int unknown;                                 // (as in Lane, for `f.last`)
    int now[3];                                  // (which of a kind's two tables is the last one read)
    Followed f;
    SeqBlock next;                               // (read, not yet on its way, if `have`)
    int pending, lane[2];                        // (blocks on their way, in order, and their lanes)
    SeqBlock way[2];
    bool ended[2];
    bool begin(const uint8_t* const from, const uint64_t bytes, const uint64_t to, const uint64_t front, const bool all){
        p = from; n = bytes; size = to; inFront = front; every = all;
        some = last = have = false;
        active = true;
        now[0] = now[1] = now[2] = 0;
        pending = 0;
        f = Followed{0, 0, {1, 4, 8}, 0, 0};
        unknown = 0;
        if(n < 9) return false;
        const uint8_t head = p[4];
        const int single = head >> 5 & 1;
        if(head & 15) return false;              // (a dictionary, a checksum or a reserved bit)
        q = 5 + !single + (head >> 6 ? (uint64_t)1 << (head >> 6) : (uint64_t)single);
        return true;
    }
    // Reads the next block's headers, and makes its tables: whether they are in order
    bool read(FrameTables &tables){
        if(q + 3 > n) return false;
        const uint32_t h = (uint32_t)p[q] | (uint32_t)p[q+1] << 8 | (uint32_t)p[q+2] << 16;
        const uint64_t bytes = h >> 3;
        const int type = h >> 1 & 3;
        last = h & 1;
        q += 3;
        if(type == 3 || bytes > BlockMost || (type == 1 ? 1 : bytes) > n - q) return false;
        have = true;
        next.nSeq = 0;
        next.less = false;
        next.compressed = type == 2;
        next.literals = bytes;
        if(type < 2){
            q += type == 1 ? 1 : bytes;
            return true;
        }
        // (its literals: their header, bytes and number)
        const uint8_t* s = p + q;
        const uint8_t* const end = s + bytes;
        q += bytes;
        if(bytes < 2) return false;
        const int kind = s[0] & 3, format = s[0] >> 2 & 3;
        const uint64_t header = kind < 2 ? (format & 1 ? 1 + (uint64_t)(format + 1)/2 : 1) : format < 2 ? 3 : (uint64_t)format + 2;
        if(header > bytes) return false;
        uint64_t v = 0;
        for(uint64_t i = 0; i < header; i++) v |= (uint64_t)s[i] << (8*i);
        uint64_t stored = 0;
        if(kind < 2){
            next.literals = format & 1 ? v >> 4 : v >> 3;
            stored = kind ? 1 : next.literals;
        }
        else{
            const int bits = format < 2 ? 10 : format == 2 ? 14 : 18;
            next.literals = v >> 4 & (((uint64_t)1 << bits) - 1);
            stored = v >> (4 + bits) & (((uint64_t)1 << bits) - 1);
        }
        if(header + stored >= bytes) return false;
        s += header + stored;
        // (its sequences: their number, their tables and their bits)
        uint64_t nSeq = *s++;
        if(nSeq == 255){
            if(end - s < 2) return false;
            nSeq = s[0] + ((uint64_t)s[1] << 8) + 0x7f00;
            s += 2;
        }
        else if(nSeq > 127){
            if(end == s) return false;
            nSeq = ((nSeq - 128) << 8) + *s++;
        }
        if(!nSeq) return end == s;
        if(end == s) return false;
        const int modes = *s++;
        SeqTable* three[3];
        for(int k = 0; k < 3; k++){
            const int mode = modes >> (6 - 2*k) & 3;
            if(mode == 3 && !some) return false;
            now[k] ^= mode != 3;
            SeqTables &t2 = tables.of[now[k]];
            SeqTable &t = *(three[k] = k == 0 ? &t2.literals : k == 1 ? &t2.offsets : &t2.matches);
            if(mode == 3) continue;
            t.set(mode == 0 ? SeqTable::Predefined : mode == 1 ? SeqTable::OneCode : SeqTable::Described, s, (uint64_t)(end - s));
            if(mode == 1 && end == s) return false;
            uint64_t used = mode == 1;
            if(!cellsOf(t, (SeqKind)k, &used) || used > (uint64_t)(end - s)) return false;
            if(mode == 2) t.n = used;
            s += used;
        }
        some = true;
        next.s = s;
        next.bytes = (uint64_t)(end - s);
        next.nSeq = nSeq;
        next.lits = three[0];
        next.offs = three[1];
        next.matches = three[2];
        Reach far;
        far.offset(next.offs->highest);
        next.front = far.front;
        next.less = lastLessOne(next.offs->codes, next.lits->codes);
        return true;
    }
    // How the block that is read is to be walked, whatever the ones before it on their way make
    // (a few sequences are walked one by one: after 32, the frame has 96 bytes at least, more than the offsets it starts with)
    LaneHow how() const {
        if(every || next.less || next.nSeq < 32) return LaneHow::Each;
        // (with bytes in front that count, what a frame is held to hangs on which blocks were walked by their lengths before one that can name the last
        // offset less 1, as that begins the frame anew. With none, every way of walking says the same)
        return next.front <= inFront + f.at ? LaneHow::Lengths : inFront ? LaneHow::Each : LaneHow::News;
    }
    // Adds what a block makes
    bool add(const uint64_t made){
        f.at += made;
        return made <= BlockMost && f.at <= size;
    }
};

// A frame for followFrames: n bytes at p, of `size` decoded bytes. inFront: see followSome
struct FrameAt { const uint8_t* p; uint64_t n, size, inFront; };
struct FollowTables { FrameTables of[2]; };

// Whether frames that have passed the library's look at their headers come out at their sizes: every block's sequences
// followed, nothing written. No block makes more than 128 KiB, and each one's bits come out even. inFront: bytes in front of the frame that its offsets may name too
// (0: none, as the library asks). A block whose offset codes can name nothing farther back than the bytes before it and these is walked by its lengths
// alone. Of any other, with none in front, the new offsets are held against the bytes before them, or every offset (LaneHow); with some, every offset
// every: no block by its lengths alone. So is a frame followed, once more from its start, one of whose blocks can name the last offset less 1 behind a
// block that was walked by its lengths: such a block needs every offset before it.
// Two frames are on their way at once, or one alone, by two of its blocks where the second is walked by its lengths.
// give(frame, second): the number of the next frame, set to `frame`, or -1: none (second: another one is on its way here, and threads that share
// the frames may keep this one for themselves; once refused, it is asked for again only as the first). done(number, whether it comes out, where it ends)
template<class Give, class Done> void followSome(const Give &give, const Done &done, FollowTables &tables, const bool all = false){
    static const WalkLanes walk = walkFor();
    Lane lanes[2];
    FrameWalk frame[2];
    int of[2] = {-1, -1};                        // (the frame that a lane walks for, -1: idle)
    int64_t which[2] = {0, 0};
    bool none = false, second = true;            // (no frame left; one for the second lane may be asked for)
    frame[0].active = frame[1].active = false;
    auto over = [&](const int k, const bool ok){
        done(which[k], ok, frame[k].f);
        frame[k].active = false;
        for(int &x : of) if(x == k) x = -1;
    };
    // (lane w for frame k's block that is read. False: its bits do not begin in order)
    auto send = [&](const int k, const int w, const LaneHow how) -> bool {
        FrameWalk &r = frame[k];
        const SeqBlock &b = r.way[r.pending] = r.next;
        Lane &x = lanes[w];
        if(!b.bytes || !b.s[b.bytes-1]) return false;
        r.lane[r.pending] = w;
        r.ended[r.pending++] = false;
        r.have = false;
        of[w] = k;
        x.q = b.s;
        x.n = b.bytes;
        x.lits = b.lits->kind == SeqTable::Predefined ? cellsOf(const_cast<SeqTable&>(*b.lits), Literals) : b.lits->cells;
        x.offs = b.offs->kind == SeqTable::Predefined ? cellsOf(const_cast<SeqTable&>(*b.offs), Offsets) : b.offs->cells;
        x.matches = b.matches->kind == SeqTable::Predefined ? cellsOf(const_cast<SeqTable&>(*b.matches), Matches) : b.matches->cells;
        x.copied = x.n < 24 ? x.n : 24;
        std::memset(x.tail, 0, sizeof(x.tail));
        std::memcpy(x.tail, x.q + x.n - x.copied, x.copied);
        const int lb = b.lits->log, ob = b.offs->log, mb = b.matches->log;
        x.left = (int64_t)x.n*8 - 1 - (__builtin_clz((uint32_t)x.q[x.n-1]) - 24) - (lb + ob + mb);
        if(x.left < 0) return false;
        const uint64_t v = laneRead(x, (uint64_t)x.left, true);
        x.m = lowBits(v, (uint64_t)mb);
        x.o = lowBits(v >> mb, (uint64_t)ob);
        x.l = lowBits(v >> mb >> ob, (uint64_t)lb);
        x.toGo = b.nSeq - 1;
        x.sure = 0;
        x.room = (uint64_t)(b.s - r.p)*8;
        x.widest = (uint64_t)std::max(1, b.lits->widest + b.offs->widest + b.matches->widest);
        // (three sequences make 9 bytes at least: the offsets that a frame starts with are in it then)
        x.early = how == LaneHow::News && r.pending == 1 && r.f.at < 8 ? 3 : 0;
        x.how = x.early ? LaneHow::Each : how;
        x.bad = x.taken = 0;
        x.at = x.start = x.how == LaneHow::Each ? r.f.at : 0;
        x.unknown = x.how == LaneHow::Each ? r.unknown : 0;
        x.watched = 0;
        x.again = false;
        x.last0 = r.f.last[0]; x.last1 = r.f.last[1]; x.last2 = r.f.last[2];
        return true;
    };
    // (which of the last three offsets are not known behind a sequence of an Each lane: as Walker::take moves them)
    auto watch = [](Lane &x, const uint64_t a, const uint64_t c, const uint64_t v, const uint64_t u){
        const uint64_t value = (uint32_t)c + u, which = value + ((uint32_t)a + lowBits(v, (a >> 56) - (a >> 48 & 255)) == 0);
        const int first = x.unknown & 1, second = x.unknown >> 1 & 1, third = x.unknown >> 2;
        x.watched++;
        if(value > 3) x.unknown = first << 1 | second << 2;
        else if(which == 2) x.unknown = second | first << 1 | third << 2;
        else if(which == 3) x.unknown = third | first << 1 | second << 2;
        else if(which > 3){ x.again = x.again || first; x.unknown = first << 1 | second << 2; }
    };
    // (a sequence whose bits may be missing, or lie in the last 8 bytes)
    auto careful = [&watch](Lane &x) -> bool {
        Walker<PlainBits> y(x);
        const uint64_t a = x.lits[x.l], b = x.matches[x.m], c = x.offs[x.o], u = (c >> 56) - (c >> 48 & 255), before = (uint64_t)x.left - u;
        const int64_t left = x.left - (int64_t)((a + b + c) >> 56);
        if(left < 0) return false;
        y.left = (uint64_t)left;
        const uint64_t v = y.after(a, b, c, laneRead(x, (uint64_t)left, true));
        const uint64_t w = x.how == LaneHow::Lengths ? 0 : lowBits(laneRead(x, before, true), u);
        if(x.unknown) watch(x, a, c, v, w);
        if(x.how == LaneHow::Each) y.take<LaneHow::Each>(a, b, c, v, w);
        else if(x.how == LaneHow::News) y.take<LaneHow::News>(a, b, c, v, w);
        else y.take<LaneHow::Lengths>(a, b, c, v, 0);
        y.to(x);
        x.toGo--;
        return true;
    };
    // (the last one, with no states after it: its bits begin at the first one)
    auto finish = [&watch](Lane &x) -> bool {
        Walker<PlainBits> y(x);
        const uint64_t a = x.lits[x.l], b = x.matches[x.m], c = x.offs[x.o], u = (c >> 56) - (c >> 48 & 255), sum = a + b + c;
        if(x.left != (int64_t)((sum >> 56) - (sum >> 48 & 255))) return false;
        const uint64_t v = laneRead(x, 0, true), w = x.how == LaneHow::Lengths ? 0 : lowBits(laneRead(x, (uint64_t)x.left - u, true), u);
        if(x.unknown) watch(x, a, c, v, w);
        if(x.how == LaneHow::Each) y.take<LaneHow::Each>(a, b, c, v, w);
        else if(x.how == LaneHow::News) y.take<LaneHow::News>(a, b, c, v, w);
        else y.take<LaneHow::Lengths>(a, b, c, v, 0);
        y.to(x);
        if(x.how == LaneHow::Lengths) x.at += x.taken;
        return x.how != LaneHow::Each || !(x.bad >> 63);
    };
    // (sends frame k's next block to lane w, if it is the first one on its way, or goes by its lengths. False: nothing sent; the frame may be over)
    auto on = [&](const int k, const int w) -> bool {
        FrameWalk &r = frame[k];
        while(r.active){
            if(r.pending > 1) return false;
            if(!r.have){
                if(r.last){
                    if(!r.pending) over(k, r.q == r.n && r.f.at == r.size);
                    return false;
                }
                if(!r.read(tables.of[k])){ over(k, false); return false; }
            }
            SeqBlock &b = r.next;
            if(r.pending){
                const LaneHow how = r.how();
                if(!b.nSeq || how == LaneHow::Each || (how == LaneHow::News && r.f.at < 8 && r.way[0].nSeq < 3)) return false;
                if(send(k, w, how)) return true;
                over(k, false);
                return false;
            }
            if(!b.nSeq){
                if(b.compressed) r.f.literals = b.literals;
                r.have = false;
                if(!r.add(b.literals)){ over(k, false); return false; }
                continue;
            }
            // (a predefined table has every code: the ones read count)
            if(b.less && r.inFront && r.f.byLengths && b.offs->kind == SeqTable::Predefined){
                uint64_t codes = 0;
                if(!walkSequences<Walk::Offsets>(b.s, b.bytes, b.nSeq, const_cast<SeqTable&>(*b.lits), const_cast<SeqTable&>(*b.offs), const_cast<SeqTable&>(*b.matches),
                                                 r.size, codes, nullptr)){ over(k, false); return false; }
                b.less = lastLessOne(codes, b.lits->codes);
            }
            if(b.less && r.inFront && r.f.byLengths){
                r.begin(r.p, r.n, r.size, r.inFront, true);
                continue;
            }
            if(send(k, w, r.how())) return true;
            over(k, false);
        }
        return false;
    };
    // (a lane whose block has ended: the blocks at the front of its frame's, as far as they have ended)
    auto ended = [&](const int w, const bool ok){
        const int k = of[w];
        FrameWalk &r = frame[k];
        of[w] = -1;
        if(!ok){ over(k, false); return; }
        r.ended[r.lane[0] == w ? 0 : 1] = true;
        while(r.pending && r.ended[0]){
            const Lane &x = lanes[r.lane[0]];
            const uint64_t literals = r.way[0].literals;
            if(x.how == LaneHow::News && x.bad > r.f.at){ over(k, false); return; }
            if(x.taken > literals || x.at - x.start > BlockMost || !r.add(x.at - x.start)){ over(k, false); return; }
            r.f.literals = literals - x.taken;
            // (the offsets that a block leaves are known by Each alone: in a sound frame `at` at most, which is what they count as)
            r.f.last[0] = x.how == LaneHow::Each ? x.last0 : r.f.at;
            r.f.last[1] = x.how == LaneHow::Each ? x.last1 : r.f.at;
            r.f.last[2] = x.how == LaneHow::Each ? x.last2 : r.f.at;
            r.unknown = r.inFront ? 0 : x.how == LaneHow::Each ? x.unknown : 7;
            r.f.byLengths += x.how == LaneHow::Lengths;
            r.f.byNews += x.how == LaneHow::News;
            // (its literals behind the last sequence)
            if(x.at - x.start + r.f.literals > BlockMost || !r.add(r.f.literals)){ over(k, false); return; }
            if(!--r.pending) break;
            r.lane[0] = r.lane[1];
            r.way[0] = r.way[1];
            r.ended[0] = r.ended[1];
        }
    };
    for(;;){
        // (work for the idle lanes: the frame it had, a new one, or the other frame's next block)
        for(int w = 0; w < 2; w++) while(of[w] < 0){
            // (a frame is lane w's own if it's frame w)
            if(frame[w].active && !frame[w].pending){ if(on(w, w)) break; continue; }
            if(!frame[w].active && !none && (second || !frame[!w].active)){
                FrameAt a;
                which[w] = give(a, frame[!w].active);
                if(which[w] < 0){
                    (frame[!w].active ? second : none) = !frame[!w].active;
                    continue;
                }
                if(!frame[w].begin(a.p, a.n, a.size, a.inFront, all)) over(w, false);
                continue;
            }
            // (the frame's second block, of the other lane's or its own)
            const int k = frame[!w].active && !frame[!w].pending ? -1 : frame[!w].active ? !w : frame[w].active ? w : -1;
            if(k >= 0) on(k, w);
            break;
        }
        Lane* busy[2];
        int lane[2], n = 0;
        for(int w = 0; w < 2; w++) if(of[w] >= 0){ lane[n] = w; busy[n++] = &lanes[w]; }
        if(!n){
            if(!frame[0].active && !frame[1].active && none) return;
            continue;
        }
        // (until each has sequences whose bits are known to be there, or has ended)
        bool all2 = true;
        for(int i = 0; i < n; i++){
            Lane &x = *busy[i];
            bool ok = true;
            while(ok && x.early){
                ok = careful(x);
                if(--x.early) continue;
                ok = ok && !(x.bad >> 63);
                x.how = LaneHow::News;
                x.bad = 0;
                x.at -= x.start;
                x.start = 0;
            }
            // (few sequences do: three new offsets are enough. A block that has none for so long is not worth it)
            while(ok && x.unknown && x.toGo && !x.again){
                ok = careful(x);
                x.again = x.again || x.watched > 256;
            }
            while(ok && !x.again && !x.sure && x.toGo){
                if(x.left + 64 <= (int64_t)x.n*8) {
                    if(x.left < 0){ ok = false; break; }
                    x.sure = std::min(x.toGo, ((uint64_t)x.left + x.room)/x.widest);
                }
                if(!x.sure) ok = careful(x);
            }
            if(ok && x.sure) continue;
            all2 = false;
            const int w = lane[i], k = of[w];
            if(k < 0) continue;
            ok = ok && (x.again || finish(x));
            if(ok && x.again){
                // (this frame once more from its start, with every offset)
                for(int &o : of) if(o == k) o = -1;
                frame[k].begin(frame[k].p, frame[k].n, frame[k].size, frame[k].inFront, true);
                continue;
            }
            ended(w, ok);
        }
        if(!all2) continue;
        const uint64_t k = n == 2 ? std::min(busy[0]->sure, busy[1]->sure) : busy[0]->sure;
        walk(busy[0], n == 2 ? busy[1] : nullptr, k);
        for(int i = 0; i < n; i++){ busy[i]->sure -= k; busy[i]->toGo -= k; }
    }
}

// `count` frames in a list: see followSome. good: which come out; how: where these end
inline void followFrames(const FrameAt* const frames, const uint64_t count, bool* const good, FollowTables &tables, Followed* const how = nullptr, const bool every = false){
    uint64_t given = 0;
    followSome([&](FrameAt &a, bool) -> int64_t {
                   if(given == count) return -1;
                   a = frames[given];
                   return (int64_t)given++;
               },
               [&](const int64_t i, const bool ok, const Followed &f){
                   good[i] = ok;
                   if(ok && how) how[i] = f;
               }, tables, every);
}

// One frame alone: see followSome
inline bool followFrame(const uint8_t* const p, const uint64_t n, const uint64_t size, FollowTables &tables, const uint64_t inFront = 0, Followed* const how = nullptr,
                        const bool every = false){
    const FrameAt one = {p, n, size, inFront};
    bool good = false;
    followFrames(&one, 1, &good, tables, how, every);
    return good;
}

}
#endif
