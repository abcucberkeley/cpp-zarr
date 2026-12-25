#ifndef OFFSETFRAMES_H
#define OFFSETFRAMES_H
// zstd frames whose headers or few sequences name offsets larger than the frame are decoded on the CPU, which reports them: made-up frames, sound
// and with one byte changed at random, read with the stand-in driver, beside a plain reader of the format (RFC 8878), slow and
// written apart from the library's
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <zstd.h>
#include "bloscblocks.h"
#include "gpureadzarr.h"
#include "zarr.h"

namespace offsetframes {
struct Cut : std::runtime_error { Cut() : std::runtime_error("cannot be read") {} };
struct Cell { int code, bits, base; };
typedef std::vector<Cell> Table;

// A table's cells from its codes' shares (-1: less than one)
inline Table table(std::vector<int> share, const int log){
    const int size = 1 << log;
    std::vector<int> code((size_t)size, -1);
    int end = size, at = 0;
    for(size_t s = 0; s < share.size(); s++) if(share[s] < 0) code.at((size_t)--end) = (int)s;
    for(size_t s = 0; s < share.size(); s++) for(int i = 0; i < share[s]; i++){
        code.at((size_t)at) = (int)s;
        do at = (at+size/2+size/8+3)%size; while(at >= end);
    }
    Table t;
    for(const int c : code){
        if(c < 0) throw Cut();
        int &next = share[(size_t)c];
        if(next < 0) next = 1;
        int bits = 0;
        while((next << bits) < size) bits++;
        t.push_back({c, bits, (next << bits)-size});
        next++;
    }
    return t;
}

// What the offsets of a frame that decodes to `size` bytes ask for. 0: the GPU may have it, 1: a header names an offset larger than the
// frame, 2: a sequence does, 3: a block's sequences do not end where it does, -1: the frame's layout cannot be read
// whole: every sequence is followed instead, and it says what they come to. 0: the frame makes `size` bytes of its own, 3: it does not
// (most: what the lengths its tables have could come to, up to where it is followed)
// (lengths: its blocks of 32 sequences or more with offset tables of their own behind the last one that can name the last offset less 1, which offset
// code 1 is after no literals; again: whether there are any before such a one)
struct Whole { uint64_t most = 0, made = 0, front = 0, sequences = 0, last[3] = {1, 4, 8}, lengths = 0; bool again = false; };
// (inFront: bytes in front of the frame that an offset may name all the same)
inline int far(const std::vector<uint8_t> &f, const uint64_t size, Whole* const whole = nullptr, const uint64_t inFront = 0){
    size_t p = 0;
    auto byte = [&](const size_t i) -> uint64_t { if(i >= f.size()) throw Cut(); return f[i]; };
    auto little = [&](const size_t i, const int n){ uint64_t v = 0; for(int k = 0; k < n; k++) v |= byte(i+(size_t)k) << (8*k); return v; };
    try{
        const int fhd = (int)byte(4), fcs = fhd >> 6, single = fhd >> 5 & 1;
        if(little(0, 4) != 0xFD2FB528u || (fhd & 0xf)) return -1;
        p = 5+(size_t)!single+(fcs ? (size_t)1 << fcs : (size_t)single);
        Table lit, off, match;
        bool predefined = false, any = false;
        for(bool end1 = false; !end1; ){
            const uint64_t h = little(p, 3), n = h >> 3;
            end1 = h & 1;
            p += 3;
            if((h >> 1 & 3) == 3) return -1;
            const uint64_t before = whole ? whole->made : 0, block = 128 << 10;
            if(whole && n > block) return 3;
            if(whole && (h >> 1 & 3) < 2){ whole->made += n; whole->most += n; }
            if((h >> 1 & 3) < 2){ p += (h >> 1 & 3) ? 1 : (size_t)n; continue; }
            const size_t end = p+(size_t)n;
            if(end > f.size() || !n) return -1;
            // (the literals are passed over)
            const int type = (int)(byte(p) & 3), form = (int)(byte(p) >> 2 & 3);
            uint64_t literals = 0;
            if(type < 2){
                const int hdr = form == 1 ? 2 : form == 3 ? 3 : 1;
                literals = little(p, hdr) >> (hdr == 1 ? 3 : 4);
                p += (size_t)hdr+(type ? 1 : (size_t)(little(p, hdr) >> (hdr == 1 ? 3 : 4)));
            }
            else{
                const int hdr = form < 2 ? 3 : form+2, bits = form < 2 ? 10 : form == 2 ? 14 : 18;
                literals = little(p, hdr) >> 4 & ((1u << bits)-1);
                p += (size_t)hdr+(size_t)(little(p, hdr) >> (4+bits) & ((1u << bits)-1));
            }
            uint64_t many = byte(p++);
            if(many == 255){ many = little(p, 2)+0x7f00; p += 2; }
            else if(many > 127) many = ((many-128) << 8)+byte(p++);
            if(whole && !many){
                whole->made += literals;
                whole->most += literals;
                if(p != end || whole->made-before > block) return 3;
            }
            if(!many){ p = end; continue; }
            const int modes = (int)byte(p++);
            for(int k = 0; k < 3; k++){
                const int mode = modes >> (6-2*k) & 3;
                Table &t = k == 0 ? lit : k == 1 ? off : match;
                if(k == 1 && mode != 3) predefined = mode == 0;
                if(mode == 3){ if(!any) return -1; continue; }
                if(mode == 1){ t.assign(1, {(int)byte(p++), 0, 0}); continue; }
                std::vector<int> share;
                int log = k == 1 ? 5 : 6;
                if(mode == 0){
                    if(k == 0) share = {4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1, -1, -1, -1, -1};
                    if(k == 1) share = {1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1};
                    if(k == 2){ share = {1, 4, 3, 2, 2, 2, 2, 2, 2}; share.resize(46, 1); share.resize(53, -1); }
                }
                else{
                    // (the description: bits from the lowest on, those after the frame's last byte are 0)
                    size_t at = 8*p;
                    auto bits = [&](const int c){ int v = 0; for(int i = 0; i < c; i++, at++) v |= (at/8 < f.size() ? f[at/8] >> at%8 & 1 : 0) << i; return v; };
                    log = bits(4)+5;
                    if(log > 9) return -1;
                    for(int left = 1 << log; left > 0; ){
                        int wide = 0;
                        while((1 << wide) < left+2) wide++;            // (values of 0 to left+1; the lower ones take a bit less)
                        const int fewer = (1 << wide)-(left+2);
                        int v = bits(wide-1);
                        if(v >= fewer && bits(1)) v += (1 << (wide-1))-fewer;
                        share.push_back(v-1);
                        left -= v ? v-1 : 1;
                        if(left < 0 || share.size() > 53) return -1;
                        if(v == 1) for(int more = 3; more == 3 && share.size() < 60; ){ more = bits(2); share.resize(share.size()+(size_t)more, 0); }
                    }
                    p = (at+7)/8;
                }
                t = table(share, log);
            }
            any = true;
            if(!whole && ((modes >> 4 & 3) || !predefined)){
                int most = 0;
                if(predefined) most = 28;
                else for(const Cell &c : off) most = std::max(most, c.code);
                if(most > 31) return -1;                                   // (more than the format has)
                if(most > 1 && ((uint64_t)1 << most) > size+3) return 1;
            }
            else{
                // (the sequences: bits from the highest of the block's last byte on, after its first 1)
                if(end <= p || !f[end-1]) return -1;
                int64_t at = 8*(int64_t)(end-p);
                bool out = false;
                auto bits = [&](const int c){ uint64_t v = 0; for(int i = 0; i < c; i++){ if(--at < 0) out = true; v = v << 1 | (uint64_t)(out ? 0 : f[p+(size_t)at/8] >> at%8 & 1); } return v; };
                while(!bits(1)){}
                auto log = [](const Table &t){ int b = 0; while(((size_t)1 << b) < t.size()) b++; return b; };
                uint64_t l = bits(log(lit)), o = bits(log(off)), m = bits(log(match));
                static const int litBits[] = {1, 1, 1, 1, 2, 2, 3, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, matchBits[] = {1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
                if(whole){
                    int most[2] = {0, 0};
                    for(const Cell &c : lit) most[0] = std::max(most[0], c.code);
                    for(const Cell &c : match) most[1] = std::max(most[1], c.code);
                    uint64_t longest = 3+std::min(most[1], 32), lits = (uint64_t)std::min(most[0], 16);
                    for(int k = 32; k <= std::min(most[1], 52); k++) longest += ((uint64_t)1 << matchBits[k-32])-(k == most[1]);
                    for(int k = 16; k <= std::min(most[0], 35); k++) lits += ((uint64_t)1 << litBits[k-16])-(k == most[0]);
                    whole->most += std::max(literals, many*lits)+many*longest;
                }
                uint64_t codes = 0;
                for(uint64_t i = 0; i < many; i++){
                    const Cell a = lit.at(l), b = match.at(m), c = off.at(o);
                    if(a.code > 35 || b.code > 52 || c.code > 31) return -1;
                    codes |= (uint64_t)1 << c.code;
                    const uint64_t v = ((uint64_t)1 << c.code)+bits(c.code);
                    // (the lengths: a code's first one is the end of the code's before it)
                    uint64_t match = 3+std::min(b.code, 32), lit = (uint64_t)std::min(a.code, 16);
                    for(int k = 32; k < b.code; k++) match += (uint64_t)1 << matchBits[k-32];
                    for(int k = 16; k < a.code; k++) lit += (uint64_t)1 << litBits[k-16];
                    match += bits(b.code > 31 ? matchBits[b.code-32] : 0);
                    lit += bits(a.code > 15 ? litBits[a.code-16] : 0);
                    if(out) return 3;
                    if(!whole && v > 3 && v-3 > size) return 2;
                    if(whole){
                        if(lit > literals) return 3;
                        literals -= lit;
                        whole->made += lit;
                        // (the offsets the last sequences had, the newest first: v is 1, 2 or 3 for one of them)
                        std::vector<uint64_t> kept(whole->last, whole->last+3);
                        uint64_t back = v-3;
                        if(v < 4 && lit) back = kept[(size_t)v-1];
                        else if(v < 4) back = v < 3 ? kept[(size_t)v] : kept[0]-1;
                        const size_t drop = v > 3 || (v == 3 && !lit) ? 2 : (size_t)v-(lit ? 1 : 0);
                        kept.erase(kept.begin()+(long)drop);
                        kept.insert(kept.begin(), back);
                        std::copy(kept.begin(), kept.end(), whole->last);
                        if(!back || back > whole->made+inFront) return 3;
                        whole->front = std::max(whole->front, back);
                        whole->made += match;
                        whole->sequences++;
                        if(whole->made > size) return 3;
                    }
                    if(i+1 == many) break;
                    l = (uint64_t)a.base+bits(a.bits);
                    m = (uint64_t)b.base+bits(b.bits);
                    o = (uint64_t)c.base+bits(c.bits);
                }
                if(at != 0) return 3;
                if(whole){
                    whole->made += literals;
                    bool none = false;
                    for(const Cell &c : lit) none = none || !c.code;
                    if(!predefined) for(const Cell &c : off) codes |= (uint64_t)1 << c.code;
                    if(none && (codes & 2)){ whole->again = whole->again || whole->lengths; whole->lengths = 0; }
                    else whole->lengths += !predefined && many >= 32;
                }
                if(whole && whole->made-before > block) return 3;
            }
            p = end;
        }
        return p != f.size() ? -1 : whole && whole->made != size ? 3 : 0;
    }
    catch(const Cut&){ return -1; }
}

// Bytes of a kind: 0 ramps, 1 text of 30 words, 2 a little noise, 3 pieces that come again, 4 runs of 5000 bytes, 5 pieces of 24 bytes that come again, 8 new ones before each
template<class Next> void fill(std::vector<uint8_t> &v, const int kind, Next &next){
    const size_t bytes = v.size();
    const uint64_t from = next()%50000, step = 3+next()%30;
    for(size_t k = 0; k < bytes; ){
        if(kind == 0){ v[k] = (uint8_t)((from+k/2)/step >> 8*(k & 1)); k++; }                                  // ramps
        else if(kind == 1){ uint64_t w = 28+(1+next()%30)*from; do v[k++] = (uint8_t)(w%27 ? 96+w%27 : 32); while((w /= 27) && k < bytes); }  // text of 30 words
        else if(kind == 4){ v[k] = !k || (k+from)%5000 == 0 ? (uint8_t)next() : v[k-1]; k++; }              // runs of 5000 bytes
        else if(kind == 5){ for(int i = 0; i < 8 && k < bytes; i++) v[k++] = (uint8_t)next(); for(size_t back = 1+next()%k, m = 24; m && k < bytes; m--, k++) v[k] = v[k-back]; }
        else if(kind == 2) v[k++] = next()%100 ? 0 : (uint8_t)next();                                        // a little noise
        else if(k < 60 || !(next()%40)) v[k++] = (uint8_t)(next()%200);                                      // pieces that come again
        else for(size_t back = 1+next()%k, m = 4+next()%300; m && k < bytes; m--, k++) v[k] = v[k-back];
    }
}

// Chunks of 1536 and 3000 bytes, a frame each: ramps, text, a little noise and repeated pieces at levels 1, 3, 9 and 19; and four sound ones of 512 KiB,
// whose later blocks repeat tables of the first. Sound ones all go to nvCOMP, and of
// those with a byte changed (n of each frame) none that far() is against; each read gives zstd's own values or names the chunk.
// seen: how many were sound, went to nvCOMP and came right; then how many were changed, and how many of these far() gave each answer for
struct Seen { int sound = 0, right = 0, changed = 0, answers[5] = {0, 0, 0, 0, 0}, values = 0; };
inline std::string check(const czcuda::Api* a, const std::string &path, const int n, Seen &seen){
    std::string bad;
    uint64_t x = 88172645463325252ull;
    auto next = [&](){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x >> 16; };
    czcuda::CUdeviceptr d = 0;
    if(a->cuMemAlloc(&d, 1 << 19)) return " no memory for the output;";
    bloscblocks::Counter counter(a);
    if(!counter.there(czcuda::Zstd)){ a->cuMemFree(d); return " no nvCOMP;"; }
    for(const uint64_t side : {(uint64_t)8, (uint64_t)10, (uint64_t)64}){
        // (1536 and 3000 bytes: no powers of 2, or an offset too large nearly always means other bits after it, which do not end right either)
        // (512 KiB: several blocks, whose later ones repeat tables of the first)
        const bool blocks = side == 64;
        const uint64_t deep = blocks ? side : side+side/2;
        const size_t bytes = 2*side*side*deep;
        const std::string s = std::to_string(side), box = "["+s+", "+s+", "+std::to_string(deep)+"]";
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": "+box+", \"chunks\": "+box+", \"dtype\": \"<u2\", \"order\": \"F\", \"fill_value\": 0, \"filters\": null, "
                                          "\"dimension_separator\": \".\", \"compressor\": {\"id\": \"zstd\", \"level\": 1}}";
        for(const int kind : {0, 1, 2, 3, 4}) for(const int level : {1, 3, 9, 19}) for(int frame = 0; frame < 4; frame++){
            if(blocks ? kind != 4 || level != 9 : kind == 4) continue;
            std::vector<uint8_t> v(bytes), whole(ZSTD_compressBound(bytes)), want(bytes), got(bytes);
            fill(v, kind, next);
            whole.resize(ZSTD_compress(whole.data(), whole.size(), v.data(), v.size(), level));
            for(int i = 0; i <= (blocks ? 0 : n); i++){
                // (the frame itself first, then with one byte after the magic number changed)
                std::vector<uint8_t> f = whole;
                const bool sound = i == 0;
                const size_t at = 4+next()%(f.size()-4);
                if(!sound) f[at] ^= (uint8_t)(1+next()%255);
                const size_t z = ZSTD_decompress(want.data(), bytes, f.data(), f.size());
                const bool good = !ZSTD_isError(z) && z == bytes;
                const int answer = far(f, bytes);
                { std::ofstream o(path+"/0.0.0", std::ios::binary); o.write((const char*)f.data(), (std::streamsize)f.size()); }
                zarr y(path);
                std::vector<GpuRegion> g(1);
                g[0].array = &y;
                g[0].end = {side, side, deep};
                g[0].start = {0, 0, 0};
                g[0].out = (void*)(uintptr_t)d;
                std::string err;
                const size_t n0 = counter.n();
                const bool read = !gpuReadZarr(g, false, nullptr, 2, err);
                const size_t given = counter.n()-n0;
                a->cuMemcpyDtoHAsync(got.data(), d, bytes, nullptr);
                a->cuStreamSynchronize(nullptr);
                const bool right = good ? read && got == want : !read && err.find("0.0.0") != std::string::npos;
                const std::string what = " kind "+std::to_string(kind)+", level "+std::to_string(level)+", "+std::to_string(bytes)+" bytes, "+(sound ? "sound" : "byte "+std::to_string(at)+" changed")+": ";
                if(sound){ seen.sound++; seen.right += right && given == 1 && answer == 0; }
                else{ seen.changed++; seen.answers[answer+1]++; seen.values += good; }
                if(bad.size() > 600) continue;
                if(!right) bad += what+(read ? "other values;" : err+";");
                if(sound ? given != 1 || answer : answer > 0 && given) bad += what+"far() says "+std::to_string(answer)+", and nvCOMP was given "+std::to_string(given)+";";
            }
        }
    }
    a->cuMemFree(d);
    std::filesystem::remove_all(path);
    return bad;
}

// Frames near the end of a part whose headers allow more than their place holds are followed first: made-up chunks of 3000 bytes with a byte changed
// at random, between two sound ones, that do not come out at their size by far(), whatever is in front, and whose tables' lengths could come to 8 MiB or more. n of them
// that zstd has values for all the same (every value right), and n that it has none for (the error names the chunk): the CPU decodes them, and
// nvCOMP the other two
// And n with an offset back before their own start (within): the same
struct Near { int values = 0, errors = 0, within = 0; };
inline std::string followed(const czcuda::Api* a, const std::string &path, const int n, Near &seen){
    std::string bad;
    uint64_t x = 3935559000370003845ull;
    auto next = [&](){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x >> 16; };
    const uint64_t deep = 15;
    const size_t bytes = 200*deep;
    czcuda::CUdeviceptr d = 0;
    if(a->cuMemAlloc(&d, 3*bytes)) return " no memory for the output;";
    bloscblocks::Counter counter(a);
    if(!counter.there(czcuda::Zstd)){ a->cuMemFree(d); return " no nvCOMP;"; }
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": [10, 10, 45], \"chunks\": [10, 10, 15], \"dtype\": \"<u2\", \"order\": \"F\", \"fill_value\": 0, "
                                      "\"filters\": null, \"dimension_separator\": \".\", \"compressor\": {\"id\": \"zstd\", \"level\": 1}}";
    for(long tries = 0; tries < 3000000 && (seen.errors < n || seen.within < n) && bad.size() < 600; ){
        std::vector<uint8_t> want(3*bytes), got(3*bytes), f[3];
        for(int i = 0; i < 3; i++){
            std::vector<uint8_t> v(bytes);
            fill(v, 3, next);
            std::copy(v.begin(), v.end(), want.begin()+i*(long)bytes);
            f[i].resize(ZSTD_compressBound(bytes));
            f[i].resize(ZSTD_compress(f[i].data(), f[i].size(), v.data(), bytes, 3));
        }
        const std::vector<uint8_t> sound = f[1];
        for(int k = 0; k < 2000; k++, tries++){
            f[1] = sound;
            f[1][4+next()%(sound.size()-4)] ^= (uint8_t)(1+next()%255);
            Whole w;
            if(far(f[1], bytes) != 0) continue;
            const bool within = far(f[1], bytes, &w, bytes) == 0;
            if(within){ if(far(f[1], bytes, &(w = Whole())) != 3) continue; }
            else if(far(f[1], bytes, &(w = Whole()), 1 << 30) != 3) continue;
            if(w.most < (8 << 20)) continue;
            const size_t z = ZSTD_decompress(want.data()+bytes, bytes, f[1].data(), f[1].size());
            const bool good = !ZSTD_isError(z) && z == bytes;
            int &count = within ? seen.within : good ? seen.values : seen.errors;
            if(count >= n) continue;
            for(int i = 0; i < 3; i++){ std::ofstream o(path+"/0.0."+std::to_string(i), std::ios::binary); o.write((const char*)f[i].data(), (std::streamsize)f[i].size()); }
            zarr y(path);
            std::vector<GpuRegion> g(1);
            g[0].array = &y;
            g[0].end = {10, 10, 3*deep};
            g[0].start = {0, 0, 0};
            g[0].out = (void*)(uintptr_t)d;
            std::string err;
            const size_t n0 = counter.n();
            const bool read = !gpuReadZarr(g, false, nullptr, 2, err);
            a->cuMemcpyDtoHAsync(got.data(), d, 3*bytes, nullptr);
            a->cuStreamSynchronize(nullptr);
            const size_t given = counter.n()-n0;
            const bool right = good ? read && got == want && given == 2 : !read && err.find("0.0.1") != std::string::npos && given == 0;
            if(!right) bad += std::string(within ? " back before its own start" : "")+(good ? " zstd has values" : " zstd has none")+", nvCOMP was given "+std::to_string(given)+(read ? got == want ? ", right" : ", OTHER VALUES" : ", "+err)+";";
            count++;
        }
    }
    a->cuMemFree(d);
    std::filesystem::remove_all(path);
    return bad;
}
}  // namespace offsetframes
#endif
