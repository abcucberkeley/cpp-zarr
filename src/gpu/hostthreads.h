#ifndef HOSTTHREADS_H
#define HOSTTHREADS_H
// How many threads decompress a GPU read's chunks on the CPU: the one place that says so, for the read and for what tells
// beforehand how long it takes. Nothing else here
#include <algorithm>
#include <cstdint>

namespace czcuda {

// Threads share the blocks of blosc's zlib and zstd chunks only. The quick codecs (lz4, lz4hc, blosclz, snappy) decompress
// hardly slower than memory is written: with every CPU busy, by other processes too, sharing lz4's chunks took up to 1.18 times
// as long as a thread a chunk.
// The work of decompressing such a chunk: its bytes, up to HostSlow times, by how many stored bytes they are made of (those
// that are mostly zeros are quick too). A run of blocks that one thread decompresses is HostRunLeast or more, 0.3 to 0.5 ms
constexpr uint64_t HostRunLeast = 4 << 20, HostSlow = 8;
inline uint64_t hostWork(const uint64_t bytes, const uint64_t stored){
    return bytes ? bytes*std::min<uint64_t>(HostSlow, 1+20*stored/bytes) : 0;
}

// The threads at work with `threads` to use: on `whole` chunks that one thread decompresses as a whole, and `chunks` whose
// `blocks` blosc blocks, `work` in all (the sum of hostWork), several can share. More than whole+chunks: they share them, one
// thread for each of the whole ones. Else each chunk is one thread's. They share where that makes two runs or more for each
// chunk: the read waits for its last run, and with fewer (3 chunks and 4 threads) a CPU that other work shares made it 1.4
// times as long as a thread a chunk
inline uint64_t hostThreads(const uint64_t threads, const uint64_t whole, const uint64_t chunks, const uint64_t blocks, const uint64_t work,
                            const uint64_t least = HostRunLeast){
    const uint64_t n = whole+chunks, each = std::max<uint64_t>(1, std::min(threads, n));
    if(!chunks || threads <= n) return each;
    const uint64_t runs = std::min(std::min(threads-whole, blocks), work/std::max<uint64_t>(1, least));
    return runs >= 2*chunks ? whole+runs : each;
}

}  // namespace czcuda
#endif
