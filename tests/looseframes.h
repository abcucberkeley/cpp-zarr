#ifndef LOOSEFRAMES_H
#define LOOSEFRAMES_H
// zstd frames that do not tell their size, as some writers' frames are, whose blocks could hold more than they do. For gputest.cpp and
// the tests with the stand-in driver
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>
#include <zstd.h>
#include "bloscblocks.h"
#include "gpureadzarr.h"
#include "zarr.h"

namespace looseframes {
// A frame with a block for every `each` bytes; window: the log2 of its window (0: zstd's own), which no block can hold more than
inline std::vector<char> frame(const void* const p, const size_t n, const size_t each, const int window = 0){
    std::vector<char> z(ZSTD_compressBound(n)+16*(n/each+1));
    ZSTD_CCtx* const c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 1);
    ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 0);
    if(window) ZSTD_CCtx_setParameter(c, ZSTD_c_windowLog, window);
    ZSTD_outBuffer o{z.data(), z.size(), 0};
    for(size_t at = 0; at < n; at += each){
        ZSTD_inBuffer i{(const char*)p+at, std::min(each, n-at), 0};
        while(ZSTD_compressStream2(c, &o, &i, at+each < n ? ZSTD_e_flush : ZSTD_e_end)){}
    }
    ZSTD_freeCCtx(c);
    z.resize(o.pos);
    return z;
}
// chunks of 64^3 uint16 (512 KiB): up to 12 blocks of 128 KiB, 3 times as much, or 27, more than the 4 times that get room
constexpr size_t Room = 43700, NoRoom = 20000;
// blocks of at most 2 KiB, a bit over 2 times as much: they need more of nvCOMP's work memory than its size call says (see zstdwork.h)
constexpr size_t Small = 900;
constexpr int SmallWindow = 11;

// An array of 2 x 2 x 2 chunks of side^3 uint16 at path, the first `loose` of them such frames, with a block for every `each` bytes; with crc: Zarr v3 in C order,
// that checksum behind each chunk. Returns its values
inline std::vector<uint16_t> cube(const std::string &path, const uint64_t side, const int loose, const size_t each, uint32_t (*crc)(const std::vector<uint8_t>&) = nullptr){
    const uint64_t n = 2*side;
    std::vector<uint16_t> v(n*n*n), one(side*side*side);
    uint32_t x = 7;
    for(size_t i = 0; i < v.size(); i++){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; v[i] = (uint16_t)(100+(i >> 9)%200+(x & 7)); }
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    const auto three = [](const uint64_t k){ return "["+std::to_string(k)+", "+std::to_string(k)+", "+std::to_string(k)+"]"; };
    std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": "+three(n)+", \"chunks\": "+three(side)+R"(, "dtype": "<u2", "order": "F", "fill_value": 0, "filters": null, "dimension_separator": ".", "compressor": {"id": "zstd", "level": 1}})";
    if(crc){
        std::filesystem::remove(path+"/.zarray");
        std::ofstream(path+"/zarr.json") << "{\"zarr_format\": 3, \"node_type\": \"array\", \"shape\": "+three(n)+R"(, "data_type": "uint16", "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": )"+three(side)+
            R"(}}, "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}}, "fill_value": 0, "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, )"
            R"({"name": "zstd", "configuration": {"level": 1, "checksum": false}}, {"name": "crc32c"}]})";
    }
    const size_t bytes = 2*one.size();
    for(int c = 0; c < 8; c++){
        const uint64_t at = side*((c & 1)+n*((c >> 1 & 1)+n*(c >> 2)));
        for(uint64_t k = 0; k < side; k++) for(uint64_t j = 0; j < side; j++) std::memcpy(&one[side*(j+side*k)], &v[at+n*(j+n*k)], 2*side);
        std::vector<char> z(ZSTD_compressBound(bytes));
        if(c < loose) z = frame(one.data(), bytes, each);
        else z.resize(ZSTD_compress(z.data(), z.size(), one.data(), bytes, 1));
        const std::string x = std::to_string(c & 1), y = std::to_string(c >> 1 & 1), w = std::to_string(c >> 2);
        if(crc){
            const uint32_t sum = crc(std::vector<uint8_t>(z.begin(), z.end()));
            z.insert(z.end(), (const char*)&sum, (const char*)&sum+4);
            std::filesystem::create_directories(path+"/c/"+w+"/"+y);
        }
        std::ofstream(path+(crc ? "/c/"+w+"/"+y+"/"+x : "/"+x+"."+y+"."+w), std::ios::binary).write(z.data(), (std::streamsize)z.size());
    }
    return v;
}

// Arrays of 4 chunks, all or one of them such frames: read right, nvCOMP given those with room and the ones that tell their size, the CPU the others.
// reads: how many; also: another look at the first array; onGpu: how many of the 4 chunks of each read were nvCOMP's. Returns what is wrong
inline std::string check(const czcuda::Api* a, const std::string &path, int &reads, int &wrong, const std::function<std::string(const zarr&)> &also = {}, size_t* const onGpu = nullptr){
    std::string bad;
    const std::vector<uint64_t> shape{64, 64, 256};
    std::vector<uint16_t> want(64*64*256), gpu(want.size());
    uint32_t x = 7;
    for(size_t i = 0; i < want.size(); i++){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; want[i] = (uint16_t)(100+(i >> 9)%200+(x & 7)); }
    const size_t bytes = 2*want.size(), chunk = bytes/4;
    czcuda::CUdeviceptr d = 0;
    if(a->cuMemAlloc(&d, bytes)) return " no memory for the output;";
    bloscblocks::Counter counter(a);
    for(const size_t each : {Room, NoRoom, Small}) for(const int loose : {4, 1}){
        reads++;
        std::filesystem::remove_all(path);
        std::filesystem::create_directories(path);
        std::ofstream(path+"/.zarray") << R"({"zarr_format": 2, "shape": [64, 64, 256], "chunks": [64, 64, 64], "dtype": "<u2", "order": "F", "fill_value": 0, "filters": null, "dimension_separator": ".", "compressor": {"id": "zstd", "level": 1}})";
        for(int c = 0; c < 4; c++){
            const char* const p = (const char*)want.data()+(size_t)c*chunk;
            std::vector<char> z(ZSTD_compressBound(chunk));
            if(c < loose) z = frame(p, chunk, each, each == Small ? SmallWindow : 0);
            else z.resize(ZSTD_compress(z.data(), z.size(), p, chunk, 1));
            std::ofstream(path+"/0.0."+std::to_string(c), std::ios::binary).write(z.data(), (std::streamsize)z.size());
        }
        zarr y(path);
        y.set_chunkInfo({0, 0, 0}, shape);
        std::vector<GpuRegion> g(1);
        g[0].array = &y;
        g[0].out = (void*)(uintptr_t)d;
        std::string err;
        const size_t n0 = counter.n();
        const bool read = !gpuReadZarr(g, false, nullptr, 2, err);
        const size_t given = counter.n()-n0, toGpu = !counter.there(czcuda::Zstd) ? 0 : each != NoRoom ? 4 : 4-loose;
        if(onGpu) *onGpu += given;
        std::fill(gpu.begin(), gpu.end(), (uint16_t)0);
        a->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr);
        a->cuStreamSynchronize(nullptr);
        const std::string more = also && reads == 1 ? also(y) : "";
        if(!more.empty()) bad += " "+more+";";
        if(read && gpu == want && given == toGpu) continue;
        wrong++;
        bad += " "+std::to_string(loose)+" of 4, a block for "+std::to_string(each)+" bytes: "+std::to_string(given)+" streams to nvCOMP, not "+std::to_string(toGpu)+", "+(!read ? err : gpu == want ? "read right" : "other values")+";";
    }
    a->cuMemFree(d);
    std::filesystem::remove_all(path);
    return bad;
}
}  // namespace looseframes
#endif
