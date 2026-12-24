#pragma once
// zstdwork.h, version 3: what zstd frames hold, read from their headers alone, and the GPU memory nvCOMP needs to decode them.
//
// Carried alike by cpp-tiff and cpp-zarr, by itself or through borrowforecast.h: C++11, standard library only, no CUDA, no file access, no allocation, no exception. Before the
// include each library names the namespace it lives in (borrowforecast.h does it for both): #define ZSTDWORK_NAMESPACE cpptiff_forecast
#ifndef ZSTDWORK_NAMESPACE
#error "define ZSTDWORK_NAMESPACE, a name of the library's own, before including zstdwork.h"
#endif
#define ZSTDWORK_VERSION 3
#include <cstddef>
#include <cstdint>

namespace ZSTDWORK_NAMESPACE {

// ---- What the frames hold

// The work in some of a read's zstd frames, as their headers tell. Start with an empty one and add the frames of a sample: 8 to 16, spread evenly over what the
// caller has of the read (over the whole read where it can; content that changes behind the sample is seen only by the times).
struct Work {
    bool known = true;          // false once a frame was not understood: a forecast is then none, the memory today's size
    uint64_t frames = 0, stored = 0, decoded = 0;
    uint64_t blocks = 0;
    uint64_t sequenceBlocks = 0; // blocks with sequences in them
    uint64_t literalBlocks = 0; // blocks with Huffman-coded literals (a tree of their own or the last one's)
    uint64_t copied = 0;        // bytes only copied: blocks stored unchanged, literals not Huffman-coded
    uint64_t filled = 0;        // bytes of blocks, and literals, of one byte repeated
    uint64_t literals = 0;      // Huffman-coded literals
    uint64_t sequences = 0;
    uint64_t mostLiterals = 0;  // the most Huffman-coded literals in one block
    uint64_t mostSequences = 0; // the most sequences in one frame (they add up along a frame, literals do not)
    uint64_t mostCopied = 0;    // the most bytes only copied in one block
    uint64_t mostDecoded = 0;   // the biggest frame
    uint64_t mostBlocks = 0;    // the most blocks in one frame
};

// Adds the frame of n bytes at p, which decodes to decoded bytes. Reads untrusted data: never outside p[0..n), whatever it holds. Returns false, and makes
// work.known false, for all it does not understand whole: damaged, cut off, decoding to another size. Sound for zstd, but not understood either:
// - several frames one after the other, or a skippable frame in front or behind: one frame is one chunk or strip here;
// - a frame that names a dictionary (also one of number 0), or of zstd's formats before 0.8;
// - a frame without its content size, of stored blocks and blocks of one letter only, that make another number of bytes than decoded.
// - a frame that needs more than 16 times its decoded size plus 64 KiB of work memory (workBytes below). The most seen of a writer's ordinary output is 6.4 times (zstd's levels 18 to 22,
//   frames of 4 to 8 MiB); libzstd flushed after every 8 to 256 bytes can go above the limit, and such a frame goes to the CPU.
// Understood though zstd may refuse it: damage inside the compressed bytes, a wrong checksum, compressed blocks that make another number of bytes in a frame without its content size.
inline bool addFrame(Work &work, const uint8_t* p, size_t n, uint64_t decoded);

// The same for a frame that is not in memory: at(from, k, buf) returns k <= 16 bytes of it from byte from on (or puts them in buf, 16 bytes), nullptr where it cannot. It is
// called with from + k <= n only, at most twice a block. mostBlocks: for a caller to whom each call is a read of a file: a frame of more blocks is then not understood (zstd makes one or two
// per 128 KiB at low levels, up to about 200 at high ones; other writers may make more).
template <class At> inline bool addFrameAt(Work &work, At &&at, uint64_t n, uint64_t decoded, uint64_t mostBlocks = ~(uint64_t)0);

// The GPU memory nvCOMP's zstd decompressor works in for the frames counted in work, in bytes, as nvCOMP itself says it when given the compressed bytes (its size call without
// them, "today's size", says up to 3.2 times the decoded bytes for most data, and too little for some). version: as nvcompGetProperties reports it, major*1000 + minor*100 +
// patch (6000; the build number is not reported). today: that size call's answer for the same batch.
// - A version of the table: the exact size, if work holds ALL frames of the batch and nothing else: give each batch a Work of its own in the walk over its frames. From a sample it
//   is an estimate, good for planning (times the batch's decoded bytes over the sample's), never for the memory given to nvCOMP.
// - Another version, and 0 (a build that was not tried, see versionTried): today, or 1.5 times what the newest line of the table says, whichever is more.
// - A frame not understood (work.known false), or none at all: 0. NOT today's size then: that can be too little for such a batch. The caller must not give the batch to nvCOMP, but
//   decode it on the CPU.
inline uint64_t workBytes(const Work &work, uint32_t version, uint64_t today);

// A line of the table: bytes a call, a frame, a block, a block with sequences, a block with Huffman-coded literals, such a literal, a sequence; the versions it was compared with, and
// the builds: the first 8 bytes of the GNU build id of each library file (.note.gnu.build-id) read as one big-endian number, 0 for none
struct WorkBytesOf {
    uint32_t version, call, frame, block, sequenceBlock, literalBlock, literal, sequence;
    const char* tried;
    uint64_t builds[4];
};

// The version to give to workBytes for the nvCOMP that was loaded: version itself if this very build was compared with the table, 0 if not. A build is not told by its version, so a number
// that is in the table is not enough. build: the first 8 bytes of the GNU build id of the library's file, as in the table (finding it is the caller's part); 0 where none was found.
// In this order:
// 1. When nvCOMP is loaded: use = versionTried(version, build). With 0, workBytes gives the careful size (the larger of today's and 1.5 times the newest line's), from the first batch on.
// 2. While use is 0: after a start of nvCOMP that worked, within its room, on a stream of the library's own in the relaxed capture mode, ask nvCOMP's size call that takes the compressed bytes
//    (nvcompBatchedZstdDecompressGetTempSizeSync; its first call in a process takes some ms) for probe()'s first frame alone, the second alone and both, and compare with
//    probeBytes(version, 0), (.., 1), (.., 2). All three the same, and not 0: use = version from then on. One differs: 0 for good.
// 3. The call is missing or fails, or could not be made: not passed. use stays 0, and a later read tries again.
inline uint32_t versionTried(uint32_t version, uint64_t build);

// The two frames for that, made by zstd (make_probe.cpp). The first holds every kind of block (stored, one letter, a Huffman tree of its own, the last one's, sequences with stored
// literals), the second one block of Huffman literals.
struct ProbeFrame {
    const uint8_t* bytes;
    uint32_t size, decoded;
};
inline const ProbeFrame* probe();                          // [0] and [1]
inline uint64_t probeBytes(uint32_t version, int which);   // which: 0 the first alone, 1 the second alone, 2 both. 0 for a version not in the table

// ==== The body ====

inline const WorkBytesOf* workBytesTable(size_t &lines){
    // (by version, the newest last. A new nvCOMP, or another build: add it once its size call was compared with it, on frames of every kind. The builds: nvidia-libnvcomp-cu12, then
    // -cu13, Linux x86-64. Known, not compared yet, those of -cu13 of 5.1.0.21, 02923c2c0a26f386, and of 5.2.0.10 and .13, fd7d03a673799774)
    static const WorkBytesOf table[] = {
        {5100, 48, 8, 192, 3043, 299, 1, 12, "5.1.0.21", {0x970ecb529e62cb37u, 0, 0, 0}},
        {5200, 48, 8, 192, 3043, 299, 1, 12, "5.2.0.10, 5.2.0.13", {0x2cc5c4f24aa0cd2eu, 0, 0, 0}},
        {5300, 48, 8, 192, 3043, 299, 1, 12, "5.3.0.16", {0x3692c98defedc010u, 0xe1a05d5dd1cb6424u, 0, 0}},
        {6000, 48, 8, 192, 3043, 299, 1, 12, "6.0.0.12", {0xa1bdce9583047149u, 0x98893e48cbc2e895u, 0, 0}},
        {6100, 55, 8, 192, 3043, 299, 1, 12, "6.1.0.15", {0x40581269dad28d47u, 0xded412d35917ac22u, 0, 0}},
    };
    lines = sizeof(table)/sizeof(table[0]);
    return table;
}

inline uint64_t needOf(const WorkBytesOf &t, const Work &w){
    return t.call + t.frame*w.frames + t.block*w.blocks + t.sequenceBlock*w.sequenceBlocks + t.literalBlock*w.literalBlocks + t.literal*w.literals + t.sequence*w.sequences;
}

// (the reader)

template <class At> inline bool addFrameAt(Work &work, At &&at, const uint64_t n, const uint64_t decoded, const uint64_t mostBlocks){
    // (RFC 8878, 3.1.1. Counted apart and added at the end, so that a frame not understood leaves nothing but known = false)
    Work w;
    const bool whole = [&]() -> bool {
        uint8_t buf[16];
        if(n < 9) return false;
        const uint64_t headBytes = n < 16 ? n : 16;
        const uint8_t* p = at((uint64_t)0, (size_t)headBytes, buf);
        if(!p || p[0] != 0x28 || p[1] != 0xB5 || p[2] != 0x2F || p[3] != 0xFD) return false;
        const uint8_t fhd = p[4];
        const unsigned sizeFlag = fhd >> 6, single = (fhd >> 5) & 1;
        if(fhd & 0x0B) return false;                             // (a reserved bit, a dictionary)
        uint64_t q = 5 + (single ? 0 : 1);
        const unsigned sizeBytes = sizeFlag == 0 ? single : 1u << sizeFlag;
        if(q + sizeBytes > headBytes) return false;
        if(sizeBytes){
            uint64_t size = sizeBytes == 2 ? 256 : 0;
            for(unsigned k = 0; k < sizeBytes; k++) size += (uint64_t)p[q + k] << (8*k);
            if(size != decoded) return false;
        }
        q += sizeBytes;
        const uint64_t blockMost = (uint64_t)1 << 17;
        uint64_t made = 0;                                       // (bytes known to be made; compressed blocks do not say)
        bool anyCompressed = false;
        size_t lines = 0;
        const WorkBytesOf &newest = workBytesTable(lines)[lines - 1];
        for(uint64_t block = 0; ; block++){                      // (each takes 3 bytes at least: it ends)
            if(block >= mostBlocks || n - q < 3) return false;
            const uint64_t have = n - q < 16 ? n - q : 16;
            p = at(q, (size_t)have, buf);
            if(!p) return false;
            const uint32_t head = p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16;
            const bool last = head & 1;
            const unsigned type = (head >> 1) & 3;
            const uint64_t size = head >> 3;
            if(type == 3 || size > blockMost) return false;
            const uint64_t stored = type == 1 ? 1 : size;
            if(n - q - 3 < stored) return false;
            w.blocks++;
            if(type == 0){ w.copied += size; made += size; if(size > w.mostCopied) w.mostCopied = size; }
            else if(type == 1){ w.filled += size; made += size; }
            else{
                anyCompressed = true;
                if(size < 2) return false;
                const uint8_t* const b = p + 3;                  // (13 bytes of it at most; the literals' header takes 5)
                const uint64_t in = have - 3;
                const unsigned litType = b[0] & 3, form = (b[0] >> 2) & 3;
                uint64_t lit = 0, litStored = 0, litHead = 0;
                if(litType < 2){                                 // (stored, or one byte repeated)
                    litHead = form == 1 ? 2 : form == 3 ? 3 : 1;
                    if(litHead > in || litHead > size) return false;
                    lit = form == 1 ? (uint64_t)b[0] >> 4 | (uint64_t)b[1] << 4 : form == 3 ? (uint64_t)b[0] >> 4 | (uint64_t)b[1] << 4 | (uint64_t)b[2] << 12 : (uint64_t)b[0] >> 3;
                    litStored = litType == 0 ? lit : 1;
                }
                else{
                    litHead = form < 2 ? 3 : form == 2 ? 4 : 5;
                    if(litHead > in || litHead > size) return false;
                    uint64_t bits = 0;
                    for(uint64_t k = 0; k < litHead; k++) bits |= (uint64_t)b[k] << (8*k);
                    const unsigned width = form < 2 ? 10 : form == 2 ? 14 : 18;
                    lit = (bits >> 4) & (((uint64_t)1 << width) - 1);
                    litStored = (bits >> (4 + width)) & (((uint64_t)1 << width) - 1);
                }
                if(lit > blockMost || litHead + litStored >= size) return false;    // (the sequences' header takes a byte at least)
                if(litType == 0){ w.copied += lit; if(lit > w.mostCopied) w.mostCopied = lit; }
                else if(litType == 1) w.filled += lit;
                else{ w.literals += lit; if(lit > w.mostLiterals) w.mostLiterals = lit; w.literalBlocks++; }
                const uint64_t s = q + 3 + litHead + litStored, left = size - litHead - litStored, get = left < 3 ? left : 3;
                uint8_t buf2[16];
                const uint8_t* const sp = at(s, (size_t)get, buf2);
                if(!sp) return false;
                uint64_t seqs = sp[0];
                if(sp[0] >= 128){
                    if(get < (sp[0] == 255 ? 3u : 2u)) return false;
                    seqs = sp[0] == 255 ? (uint64_t)sp[1] + ((uint64_t)sp[2] << 8) + 0x7F00 : ((uint64_t)(sp[0] - 128) << 8) + sp[1];
                }
                w.sequences += seqs;
                if(seqs) w.sequenceBlocks++;
            }
            if(made > decoded) return false;
            const uint64_t need = needOf(newest, w);             // (too much for what it holds: see addFrame)
            if(need > 65536 && (need - 65536)/16 > decoded) return false;
            q += 3 + stored;
            if(last) break;
        }
        if(!anyCompressed && made != decoded) return false;
        if(n - q != (fhd & 4 ? 4u : 0u)) return false;           // (its checksum, or nothing, after the last block)
        return w.literals + w.copied + w.filled <= decoded;
    }();
    if(!whole){ work.known = false; return false; }
    work.frames++; work.stored += n; work.decoded += decoded;
    work.blocks += w.blocks; work.sequenceBlocks += w.sequenceBlocks; work.literalBlocks += w.literalBlocks; work.copied += w.copied; work.filled += w.filled; work.literals += w.literals; work.sequences += w.sequences;
    if(w.mostLiterals > work.mostLiterals) work.mostLiterals = w.mostLiterals;
    if(w.mostCopied > work.mostCopied) work.mostCopied = w.mostCopied;
    if(w.sequences > work.mostSequences) work.mostSequences = w.sequences;
    if(decoded > work.mostDecoded) work.mostDecoded = decoded;
    if(w.blocks > work.mostBlocks) work.mostBlocks = w.blocks;
    return true;
}

inline bool addFrame(Work &work, const uint8_t* p, const size_t n, const uint64_t decoded){
    if(!p){ work.known = false; return false; }
    return addFrameAt(work, [p](const uint64_t from, size_t, uint8_t*){ return p + from; }, n, decoded);
}

inline uint32_t versionTried(const uint32_t version, const uint64_t build){
    size_t lines = 0;
    const WorkBytesOf* const table = workBytesTable(lines);
    for(size_t i = 0; build && i < lines; i++) if(table[i].version == version) for(const uint64_t b : table[i].builds) if(b == build) return version;
    return 0;
}

inline uint64_t workBytes(const Work &w, const uint32_t version, const uint64_t today){
    if(!w.known || !w.frames) return 0;
    size_t lines = 0, at = 0;
    const WorkBytesOf* const table = workBytesTable(lines);
    while(at < lines && table[at].version != version) at++;
    const WorkBytesOf &t = table[at < lines ? at : lines - 1];
    const uint64_t bytes = needOf(t, w);
    if(at < lines) return bytes;
    const uint64_t careful = bytes + (bytes + 1)/2;
    return today > careful ? today : careful;
}

inline const ProbeFrame* probe(){
        // 332 bytes, decodes to 852
    static const uint8_t several[] = {
        40,181,47,253,96,84,2,64,1,0,46,53,48,72,187,156,251,170,23,101,188,254,202,133,116,30,78,151,26,167,94,32,5,215,142,19,168,183,29,149,130,124,8,3,85,40,96,49,
        152,117,66,6,0,97,84,4,0,50,135,12,11,208,165,3,164,17,60,15,1,0,28,4,23,5,8,0,94,8,162,247,136,171,8,103,211,176,47,201,165,20,224,252,50,208,177,12,
        38,163,11,200,185,160,194,152,198,50,115,221,214,1,37,32,32,2,162,144,179,15,206,5,176,44,170,216,200,180,64,234,53,149,192,158,56,103,196,168,187,139,205,24,246,163,175,117,
        23,138,49,212,24,228,48,224,170,49,182,193,110,161,3,193,140,48,52,65,183,119,67,99,100,43,40,72,166,223,66,178,231,90,10,195,24,38,116,118,178,133,128,157,209,198,152,54,
        164,45,75,36,3,0,195,132,6,201,54,35,6,122,148,224,58,184,56,166,251,66,85,126,195,36,35,132,199,35,134,128,57,14,97,28,0,225,27,2,49,113,121,132,143,13,61,223,
        8,52,46,88,178,5,68,187,80,188,22,28,221,105,220,5,69,219,51,221,61,153,173,152,66,64,216,132,41,13,192,176,57,170,69,224,67,20,87,36,130,29,62,140,5,164,54,194,
        102,67,101,230,231,48,84,183,134,13,253,0,0,192,56,22,45,68,223,105,67,100,22,123,28,36,76,75,193,35,111,2,223,227,135,119,124,242,1,0,180,209,28,3,
    };
        // 112 bytes, decodes to 260
    static const uint8_t one[] = {
        40,181,47,253,96,4,0,53,3,0,70,144,24,11,208,165,3,164,17,60,15,1,0,28,4,19,0,20,0,19,0,239,198,161,109,86,180,46,22,150,216,25,94,208,116,238,157,249,
        218,12,113,42,91,117,121,109,149,22,19,219,11,133,146,247,136,83,191,5,204,3,89,181,121,132,110,218,73,42,154,216,87,102,73,47,237,132,235,210,3,233,69,168,208,69,110,12,
        41,12,225,139,97,224,213,89,105,162,24,132,166,75,13,0,
    };
    static const ProbeFrame frames[2] = {{several, (uint32_t)sizeof(several), 852}, {one, (uint32_t)sizeof(one), 260}};
    return frames;
}

inline uint64_t probeBytes(const uint32_t version, const int which){
    size_t lines = 0, at = 0;
    const WorkBytesOf* const table = workBytesTable(lines);
    while(at < lines && table[at].version != version) at++;
    if(at == lines || which < 0 || which > 2) return 0;
    Work w;
    for(int i = 0; i < 2; i++) if(which == 2 || which == i) addFrame(w, probe()[i].bytes, probe()[i].size, probe()[i].decoded);
    return workBytes(w, version, 0);
}

}  // namespace
