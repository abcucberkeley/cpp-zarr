#ifndef FRAMESIZES_H
#define FRAMESIZES_H
// GPU reads of chunks of another size than the array's (zstd frames, plain and in Blosc's chunks, with and without the size in the
// frame's header): the CPU's error. For gputest.cpp and gpuagain.cpp (the stand-in driver)
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <zstd.h>
#include "bloscblocks.h"
#include "gpureadzarr.h"
#include "parallelreadzarr.h"
#include "zarr.h"

namespace framesizes {
typedef std::vector<uint8_t> Bytes;
// (bytes. What decides where a frame that doesn't tell its size is decoded: its number of blocks times the most a block holds, against
// the chunk or Blosc's block. Here a whole one's frame is one block)
const size_t chunk = 131072, block = 65536;
// The most bytes a frame of zstd's without a size can hold by its blocks' headers
inline size_t most(const Bytes &f){
    const size_t window = (size_t)1 << (10+(f[5] >> 3)), whole = std::min<size_t>(window+window/8*(f[5] & 7), 131072);
    size_t q = 6, n = 0;
    for(bool last = false; !last; ){
        const uint32_t h = f[q] | f[q+1] << 8 | f[q+2] << 16;
        last = h & 1;
        const uint32_t type = (h >> 1) & 3, size = h >> 3;
        n += type < 2 ? size : whole;
        q += 3+(type == 1 ? 1 : size);
    }
    return n;
}
// An array of two chunks is read, or not, in the CPU's words, without the advice to start a new process (but for Blosc's where nvCOMP
// was given the streams); a frame whose size isn't told goes to nvCOMP only if its blocks can hold its chunk and no more than 4 (in Blosc's, no more than its block). others: by how
// many bytes such a frame differs. reads: how many; unsized: those of frames without a size that nvCOMP was given. Returns what is wrong
inline std::string check(const czcuda::Api* a, const std::string &path, const std::vector<long> &others, int &reads, int &wrong, size_t &unsized){
    std::string bad;
    Bytes data(3*chunk);
    for(uint32_t i = 0; i < data.size()/2; i++){ const uint16_t v = (uint16_t)((i/7)%3000+(i*2654435761u >> 24)%16); std::memcpy(&data[2*i], &v, 2); }
    auto frame = [](const uint8_t* p, const size_t n, const bool sized){
        Bytes b(ZSTD_compressBound(n));
        ZSTD_CCtx* c = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 1);
        ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, sized);
        b.resize(ZSTD_compress2(c, b.data(), b.size(), p, n));
        ZSTD_freeCCtx(c);
        return b;
    };
    // (Blosc's chunk of two blocks, each one stream of zstd's; the second block's data ends `more` bytes late)
    bool fits = true;
    auto blosc = [&](const uint8_t* p, const long more, const bool sized){
        const Bytes f[2] = {frame(p, block, sized), frame(p+block, (size_t)((long)block+more), sized)};
        for(const Bytes &g : f) fits = fits && (sized || most(g) == block);
        const uint32_t at = 24, next = at+4+(uint32_t)f[0].size(), end = next+4+(uint32_t)f[1].size();
        Bytes b{2, 1, 4 << 5 | 0x10, 2};
        auto put = [&](const uint32_t x){ b.insert(b.end(), (const uint8_t*)&x, (const uint8_t*)&x+4); };
        for(const uint32_t x : {(uint32_t)chunk, (uint32_t)block, end, at, next}) put(x);
        for(const Bytes &g : f){ put((uint32_t)g.size()); b.insert(b.end(), g.begin(), g.end()); }
        return b;
    };
    czcuda::CUdeviceptr d = 0;
    if(a->cuMemAlloc(&d, 2*chunk)) return " no memory for the output;";
    bloscblocks::Counter counter(a);
    for(const bool inBlosc : {false, true}) for(const bool sized : {true, false}) for(const long more : sized ? std::vector<long>{0, 2, -2, (long)block, -(long)block/2} : others) for(const bool both : {false, true}){
        // (the second chunk of the two differs, or both)
        if(both && !more) continue;
        const std::string name = std::string(inBlosc ? "in Blosc" : "plain")+(sized ? "" : ", no size in the frame")+", "+std::to_string(more)+" bytes"+(both ? ", both chunks" : "");
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        std::ofstream(path+"/.zarray") << R"({"zarr_format": 2, "shape": [32, 32, 128], "chunks": [32, 32, 64], "dtype": "<u2", "order": "F", "fill_value": 0, "filters": null, "dimension_separator": ".", "compressor": )"
                                       << (inBlosc ? R"({"id": "blosc", "cname": "zstd", "clevel": 3, "shuffle": 0, "blocksize": 0})" : R"({"id": "zstd", "level": 3})") << "}";
        fits = true;
        for(const int c : {0, 1}){
            const Bytes b = inBlosc ? blosc(&data[c*chunk], c || both ? more : 0, sized) : frame(&data[c*chunk], (size_t)((long)chunk+(c || both ? more : 0)), sized);
            if(!inBlosc && !sized) fits = fits && most(b) >= chunk && most(b) <= 4*chunk;
            std::ofstream(path+"/0.0."+std::to_string(c), std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size());
        }
        zarr z(path);
        const std::vector<uint64_t> shape{32, 32, 128};
        z.set_chunkInfo({0, 0, 0}, shape);
        Bytes cpu(2*chunk), gpu(2*chunk);
        const bool cpuReads = !parallelReadZarr(z, cpu.data(), {0, 0, 0}, shape, shape, 16, true, false, false);
        zarr y(path);
        std::vector<GpuRegion> g(1);
        g[0].array = &y;
        g[0].out = (void*)(uintptr_t)d;
        std::string err;
        const size_t n0 = counter.n(), streams = inBlosc ? 4 : 2;
        const bool gpuReads = !gpuReadZarr(g, false, nullptr, 2, err);
        const size_t given = counter.n()-n0;
        a->cuMemcpyDtoHAsync(gpu.data(), d, gpu.size(), nullptr);
        a->cuStreamSynchronize(nullptr);
        const bool advice = err.find("start a new process") != std::string::npos, sound = !more;
        reads++;
        if(!sized && more && given == streams) unsized++;
        std::string is;
        if(cpuReads != sound) is += sound ? " the CPU does not read it" : " the CPU reads it";
        if(gpuReads != sound) is += gpuReads ? " the GPU reads it" : " the GPU does not read it: "+err;
        if(sound && gpuReads && std::memcmp(gpu.data(), data.data(), gpu.size())) is += " other values";
        if(!gpuReads && (err.rfind("GPU: ", 0) == 0 || err.find(both ? "/0.0." : "/0.0.1") == std::string::npos)) is += " not the CPU's error: "+err;
        // (frames that are whole chunks are decoded by themselves, and found sound; in Blosc's the damage could be anywhere)
        if(!gpuReads && advice != (inBlosc && given == streams)) is += std::string(advice ? " with" : " without")+" the advice, and "+std::to_string(given)+" of "+std::to_string(streams)+" streams went to nvCOMP: "+err;
        // (every stream, or fewer where the CPU has a part of them)
        const bool all = fits && !(sized && more);
        if(!all && given == streams) is += " nvCOMP was given it";
        if(counter.there(czcuda::Zstd) && all && given != streams) is += " only "+std::to_string(given)+" of "+std::to_string(streams)+" streams for nvCOMP";
        if(!is.empty()){ bad += " "+name+":"+is+";"; wrong++; }
    }
    a->cuMemFree(d);
    std::filesystem::remove_all(path);
    return bad;
}
}  // namespace framesizes
#endif
