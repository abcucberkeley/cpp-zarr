#pragma once
#include <cstdint>
#include <cstddef>
// Whether an lz4 block's n bytes decode to exactly cap bytes, by its lengths and distances alone (nothing is copied): the
// rules of lz4's own decoder for a whole block, the ones of its end among them. (A distance of 0, which no writer makes and lz4's
// decoder takes, does not pass.)
static inline bool lz4Fits(const uint8_t* const p, const uint64_t n, const uint64_t cap){
    uint64_t i = 0, o = 0;
    while(i < n){
        const uint8_t token = p[i++];
        uint64_t ll = token >> 4;
        if(ll == 15){
            uint8_t b;
            do{ if(i >= n) return false; b = p[i++]; ll += b; }while(b == 255);
        }
        if(ll > n-i || ll > cap-o) return false;
        i += ll;
        o += ll;
        // (the last sequence: literals only, to the end of both. A sequence that begins its match in the last 12 decoded bytes, or whose
        // literals end in the last 7 stored ones, must be the last)
        if(o+12 > cap || i+8 > n) return i == n && o == cap;
        const uint64_t d = (uint64_t)p[i] | (uint64_t)p[i+1] << 8;
        i += 2;
        if(d == 0 || d > o) return false;
        uint64_t ml = token & 15;
        if(ml == 15){
            uint8_t b;
            do{ if(i >= n) return false; b = p[i++]; ml += b; }while(b == 255);
        }
        ml += 4;
        if(ml+5 > cap-o) return false;
        o += ml;
    }
    return false;
}
