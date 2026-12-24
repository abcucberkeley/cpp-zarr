#ifndef CHECKEDFRAMES_H
#define CHECKEDFRAMES_H
// Arrays of plain zstd chunks whose frames end with a checksum of their data (zstd's own option; Zarr v3's zstd codec: "checksum": true),
// for gputest.cpp and gpuslots.cpp
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <zstd.h>

namespace checkedframes {
const uint64_t side = 32;
inline std::vector<uint64_t> shape(){ return {2*side, side, side}; }
// the array's values, F order
inline std::vector<uint16_t> values(){
    std::vector<uint16_t> v(2*side*side*side);
    for(size_t i = 0; i < v.size(); i++) v[i] = (uint16_t)((i/7)%3000+((uint32_t)i*2654435761u >> 24)%16);
    return v;
}
inline std::vector<uint8_t> frame(const std::vector<uint16_t> &v, const bool checksum){
    std::vector<uint8_t> b(ZSTD_compressBound(2*v.size()));
    ZSTD_CCtx* c = ZSTD_createCCtx();
    ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, 3);
    ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, checksum);
    b.resize(ZSTD_compress2(c, b.data(), b.size(), v.data(), 2*v.size()));
    ZSTD_freeCCtx(c);
    return b;
}
// kind 0: Zarr v2; 1: v3; 2: v3, both chunks in one shard. spoiled: the last byte of the second chunk's frame is another
inline void write(const std::string &path, const int kind, const bool checksum, const bool spoiled){
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    const std::vector<uint16_t> v = values();
    std::vector<uint8_t> f[2];
    for(uint64_t c = 0; c < 2; c++){
        std::vector<uint16_t> part;
        for(uint64_t z = 0; z < side; z++) for(uint64_t y = 0; y < side; y++) for(uint64_t x = 0; x < side; x++) part.push_back(v[c*side+x+2*side*(y+side*z)]);
        f[c] = frame(part, checksum);
    }
    if(spoiled) f[1].back() ^= 0x5a;
    auto put = [&](const std::string &name, const std::vector<uint8_t> &b){ std::ofstream(path+"/"+name, std::ios::binary).write((const char*)b.data(), (std::streamsize)b.size()); };
    const std::string on = checksum ? "true" : "false";
    if(kind == 0){
        std::ofstream(path+"/.zarray") << R"({"zarr_format": 2, "shape": [64, 32, 32], "chunks": [32, 32, 32], "dtype": "<u2", "order": "F", "fill_value": 0, )"
            R"("filters": null, "dimension_separator": ".", "compressor": {"id": "zstd", "level": 3, "checksum": )" << on << "}}";
        put("0.0.0", f[0]);
        put("1.0.0", f[1]);
        return;
    }
    const std::string codecs = R"([{"name": "transpose", "configuration": {"order": [2, 1, 0]}}, {"name": "bytes", "configuration": {"endian": "little"}}, )"
        R"({"name": "zstd", "configuration": {"level": 3, "checksum": )"+on+"}}]";
    std::ofstream(path+"/zarr.json") << R"({"zarr_format": 3, "node_type": "array", "shape": [64, 32, 32], "data_type": "uint16", "fill_value": 0, "attributes": {}, )"
        R"("chunk_key_encoding": {"name": "default", "configuration": {"separator": "."}}, "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [)"
        << (kind == 2 ? 64 : 32) << R"(, 32, 32]}}, "codecs": )"
        << (kind == 2 ? R"([{"name": "sharding_indexed", "configuration": {"chunk_shape": [32, 32, 32], "codecs": )"+codecs+
                        R"(, "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}], "index_location": "end"}}])" : codecs) << "}";
    if(kind == 1){
        put("c.0.0.0", f[0]);
        put("c.1.0.0", f[1]);
        return;
    }
    std::vector<uint8_t> s(f[0]);
    s.insert(s.end(), f[1].begin(), f[1].end());
    const uint64_t index[4] = {0, f[0].size(), f[0].size(), f[1].size()};
    s.insert(s.end(), (const uint8_t*)index, (const uint8_t*)(index+4));
    put("c.0.0.0", s);
}
}  // namespace checkedframes
#endif
