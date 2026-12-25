// A check that follows the sequences of zstd frames, beside zstd's own decoder: frames made here, each sound and with one byte of its sequences changed at
// random (a fixed seed). What the check passes the decoder takes, at the size told, with as many bytes counted. The other way round is counted and never asked for.
// C++11. Needs zstd's static library (the setting that stores literals as they are).
#ifndef ZSTDAGREE_H
#define ZSTDAGREE_H
#ifndef ZSTD_STATIC_LINKING_ONLY
#define ZSTD_STATIC_LINKING_ONLY
#endif
#include <zstd.h>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
namespace zstdagree {
struct Result {
    int sound = 0, right = 0;                               // (the sound frames, and those that come out at their size and at no other)
    int changed = 0, taken = 0, passed = 0, refused = 0;    // (with a byte changed: all, those the decoder takes, those the check passes, those the decoder takes and the check does not)
    int differ = 0;                                         // (passed by the check, and not taken, or with another count of bytes)
    std::string first;                                      // (the first few of these: the frame's number and the two answers)
    bool ok() const { return sound && right == sound && !differ && taken > 1500 && passed > 1500 && changed - taken > 15000; }
    std::string text() const {
        return std::to_string(right) + " of " + std::to_string(sound) + " sound zstd frames come out at their size and at no other; of " + std::to_string(changed) + " with a byte changed zstd " + ZSTD_versionString() +
               " takes " + std::to_string(taken) + ", the check passes " + std::to_string(passed) + ", " + std::to_string(differ) + " of them not as zstd says (" + std::to_string(refused) + " that zstd takes are refused)" + first;
    }
};
// A byte to change in a sound frame, and the bits of it to change. All lie in the blocks' sequences: of their number only the last byte, so that it takes as
// many bytes as before, of the byte behind it, which says how the tables are given, the upper six bits, and every byte after that
struct Place { size_t at; uint8_t bits; };
inline std::vector<Place> places(const std::vector<uint8_t> &f){
    std::vector<Place> all;
    for(size_t at = ZSTD_frameHeaderSize(f.data(), f.size()); at + 3 <= f.size(); ){
        const uint32_t h = (uint32_t)f[at] | (uint32_t)f[at+1] << 8 | (uint32_t)f[at+2] << 16;
        const size_t in = at + 3, end = (h >> 1 & 3) == 1 ? in + 1 : in + (h >> 3);
        if((h >> 1 & 3) == 2 && in + 3 < end && end <= f.size()){
            // (behind the literals: stored, or one byte repeated)
            const int form = f[in] >> 2 & 3;
            const size_t head = form == 1 ? 2 : form == 3 ? 3 : 1;
            const size_t literals = head == 1 ? (size_t)(f[in] >> 3) : (size_t)(f[in] >> 4) + ((size_t)f[in+1] << 4) + (head == 3 ? (size_t)f[in+2] << 12 : 0);
            const size_t first = in + head + ((f[in] & 3) == 1 ? 1 : literals);
            if(first < end && f[first]){
                const size_t tables = first + (f[first] == 255 ? 3 : f[first] > 127 ? 2 : 1);
                if(tables < end){
                    all.push_back(Place{tables - 1, (uint8_t)(tables - 1 == first ? 127 : 255)});
                    all.push_back(Place{tables, 252});
                    for(size_t i = tables + 1; i < end; i++) all.push_back(Place{i, 255});
                }
            }
        }
        at = end;
        if(h & 1) break;
    }
    return all;
}
// follow(p, n, size, made): whether the frame of n bytes at p comes out at `size`, and how many bytes it makes. changes: of each sound frame
template<class Follow> Result compare(const Follow &follow, const int changes){
    Result a;
    std::mt19937 r(11);
    ZSTD_CCtx* const c = ZSTD_createCCtx();
    const size_t sizes[] = {200, 3000, 70001, 400000};
    const int levels[] = {1, 3, 9, 19};
    for(const size_t bytes : sizes) for(int kind = 0; kind < 5; kind++) for(const int level : levels){
        // (few values; far copies; short runs with noise; rows that change slowly; near copies)
        std::vector<uint8_t> v(bytes), f(ZSTD_compressBound(bytes)), out(bytes);
        for(size_t i = 0; i < bytes; i++){
            const uint32_t x = (uint32_t)r(), y = (uint32_t)r();
            v[i] = (uint8_t)(kind == 0 ? x & 3 : kind == 1 ? (i > 400 && x%40 ? v[i - 300 - (i/5000)%7] : y) : kind == 2 ? (i%24 < 20 ? i%24*7 : x & 15) :
                             kind == 3 ? (i & 1 ? 0 : i/600 + (x%50 == 0)) : (i > 8 && x%9 ? v[i - 4 + (y%30 == 0)] : y & 31));
        }
        ZSTD_CCtx_reset(c, ZSTD_reset_session_and_parameters);
        const bool set = !ZSTD_isError(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, level)) && !ZSTD_isError(ZSTD_CCtx_setParameter(c, ZSTD_c_literalCompressionMode, ZSTD_ps_disable));
        const size_t n = ZSTD_compress2(c, f.data(), f.size(), v.data(), bytes);
        a.sound++;
        if(!set || ZSTD_isError(n)) continue;
        f.resize(n);
        uint64_t made = 0, other = 0;
        a.right += follow(f.data(), n, (uint64_t)bytes, made) && made == bytes && !follow(f.data(), n, (uint64_t)bytes - 1, other) && !follow(f.data(), n, (uint64_t)bytes + 1, other);
        const std::vector<Place> all = places(f);
        for(int i = 0; i < changes && !all.empty(); i++){
            const Place q = all[r()%all.size()];
            const uint8_t was = f[q.at];
            // (any other value that these bits can have)
            f[q.at] = (uint8_t)(was ^ (q.bits == 252 ? (1 + r()%63)*4 : 1 + r()%q.bits));
            const size_t z = ZSTD_decompress(out.data(), bytes, f.data(), n);
            const bool takes = !ZSTD_isError(z) && z == bytes;
            made = 0;
            const bool passes = follow(f.data(), n, (uint64_t)bytes, made);
            a.changed++;
            a.taken += takes;
            a.passed += passes;
            a.refused += takes && !passes;
            if(passes && (!takes || made != z)){
                if(a.differ++ < 5) a.first += "; frame " + std::to_string(a.changed) + ": the check " + std::to_string(made) + " bytes, zstd " + (ZSTD_isError(z) ? std::string("an error") : std::to_string(z) + " bytes");
            }
            f[q.at] = was;
        }
    }
    ZSTD_freeCCtx(c);
    return a;
}
}
#endif
