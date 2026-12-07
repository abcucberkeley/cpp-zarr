// For tests/parent_project: a program of a project with its own zlib (stock zlib 1.4) and its own zstd
// (1.5.7), both linked statically, that also uses cpp-zarr. Its own zlib calls must be zlib 1.4's and its
// own zstd calls zstd 1.5.7's, at compile time and at run time (not the zlib-ng and the zstd 1.6.0 inside
// libcppZarr), and cpp-zarr must write and read a gzip array, a blosc zlib one, a blosc zstd one and one of
// the zstd codec beside them. usage: parentProgram <folder to write in>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <zlib.h>
#include <zstd.h>
#include "zarr.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"

static int failures = 0;
static void check(const bool ok, const std::string &what){
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    failures += !ok;
}

int main(int argc, char** argv){
    if(argc < 2){
        std::fprintf(stderr, "usage: parentProgram <folder>\n");
        return 2;
    }
    // the project's zlib
    check(std::strcmp(ZLIB_VERSION, "1.4") == 0, std::string("compiled against the project's zlib.h (") + ZLIB_VERSION + ")");
    check(std::strcmp(zlibVersion(), "1.4") == 0, std::string("calls the project's zlib (zlibVersion: ") + zlibVersion() + ")");
    std::vector<uint8_t> in(100000), packed(compressBound(100000)), out(100000);
    for(size_t i = 0; i < in.size(); i++) in[i] = (uint8_t)((i*i) >> 7);
    uLongf packedSize = (uLongf)packed.size(), outSize = (uLongf)out.size();
    check(compress2(packed.data(), &packedSize, in.data(), (uLong)in.size(), 6) == Z_OK &&
          uncompress(out.data(), &outSize, packed.data(), packedSize) == Z_OK && outSize == in.size() && out == in,
          "the project's zlib compresses and decompresses");
    // the project's zstd
    check(std::strcmp(ZSTD_VERSION_STRING, "1.5.7") == 0, std::string("compiled against the project's zstd.h (") + ZSTD_VERSION_STRING + ")");
    check(std::strcmp(ZSTD_versionString(), "1.5.7") == 0, std::string("calls the project's zstd (ZSTD_versionString: ") + ZSTD_versionString() + ")");
    std::vector<uint8_t> zpacked(ZSTD_compressBound(in.size())), zout(in.size());
    const size_t zpackedSize = ZSTD_compress(zpacked.data(), zpacked.size(), in.data(), in.size(), 3);
    check(!ZSTD_isError(zpackedSize) && ZSTD_decompress(zout.data(), zout.size(), zpacked.data(), zpackedSize) == in.size() && zout == in,
          "the project's zstd compresses and decompresses");
    // cpp-zarr's (the compressor "zstd" is blosc's zstd; "zstd codec" is a v2 array of the zstd codec itself,
    // numcodecs' Zstd, whose metadata is written here by hand: the library writes such arrays, and makes none)
    const std::vector<uint64_t> shape = {40, 30, 20}, chunks = {16, 16, 16}, zeros = {0, 0, 0};
    std::vector<uint16_t> data(40*30*20), back(40*30*20);
    for(size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)(i%977);
    for(const std::string compressor : {"gzip", "zlib", "zstd", "zstd codec"}){
        const bool codec = compressor == "zstd codec";
        const std::string path = std::string(argv[1]) + "/parent_" + (codec ? std::string("zstd_codec") : compressor) + ".zarr";
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(path), ec);
        std::string error;
        try{
            if(codec){
                std::filesystem::create_directories(std::filesystem::u8path(path), ec);
                std::ofstream(std::filesystem::u8path(path + "/.zarray"), std::ios::binary) <<
                    R"({"zarr_format": 2, "shape": [40, 30, 20], "chunks": [16, 16, 16], "dtype": "<u2", "order": "F", "fill_value": 0,)"
                    R"( "filters": null, "dimension_separator": ".", "compressor": {"id": "zstd", "level": 3, "checksum": false}})" << "\n";
            }
            else{
                zarr Z;
                Z.set_fileName(path);
                Z.set_cname(compressor); Z.set_dtype("<u2"); Z.set_order("F"); Z.set_shape(shape); Z.set_chunks(chunks);
                Z.write_zarray();
            }
            zarr W(path);
            if(codec && W.get_compressor() != "zstd") error = "the array's compressor is read as " + W.get_compressor();
            W.set_chunkInfo(zeros, shape);
            if(error.empty() && parallelWriteZarr(W, data.data(), zeros, shape, shape, 16, true, false, false)) error = "write: " + W.get_errString();
            zarr R(path);
            R.set_chunkInfo(zeros, shape);
            std::fill(back.begin(), back.end(), (uint16_t)0);
            if(error.empty() && parallelReadZarr(R, back.data(), zeros, shape, shape, 16)) error = "read: " + R.get_errString();
        }
        catch(const std::string &e){ error = e; }
        catch(const std::exception &e){ error = e.what(); }
        check(error.empty() && back == data, "cpp-zarr writes and reads a " + std::string(compressor == "zlib" || compressor == "zstd" ? "blosc " : "") +
                                             compressor + " array " + error);
        std::filesystem::remove_all(std::filesystem::u8path(path), ec);
    }
    std::printf("%s\n", failures ? "parentProgram: FAILED" : "parentProgram: passed");
    return failures ? 1 : 0;
}
