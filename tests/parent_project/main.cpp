// For tests/parent_project: a program of a project with its own zlib (stock zlib 1.4, linked statically)
// that also uses cpp-zarr. Its own zlib calls must be zlib 1.4's, at compile time and at run time (not the
// zlib-ng inside libcppZarr), and cpp-zarr must write and read a gzip array, and a blosc zlib one, beside
// it. usage: parentProgram <folder to write in>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <zlib.h>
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
    // cpp-zarr's
    const std::vector<uint64_t> shape = {40, 30, 20}, chunks = {16, 16, 16}, zeros = {0, 0, 0};
    std::vector<uint16_t> data(40*30*20), back(40*30*20);
    for(size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)(i%977);
    for(const char* compressor : {"gzip", "zlib"}){
        const std::string path = std::string(argv[1]) + "/parent_" + compressor + ".zarr";
        std::error_code ec;
        std::filesystem::remove_all(std::filesystem::u8path(path), ec);
        std::string error;
        try{
            zarr Z;
            Z.set_fileName(path);
            Z.set_cname(compressor); Z.set_dtype("<u2"); Z.set_order("F"); Z.set_shape(shape); Z.set_chunks(chunks);
            Z.write_zarray();
            zarr W(path);
            W.set_chunkInfo(zeros, shape);
            if(parallelWriteZarr(W, data.data(), zeros, shape, shape, 16, true, false, false)) error = "write: " + W.get_errString();
            zarr R(path);
            R.set_chunkInfo(zeros, shape);
            std::fill(back.begin(), back.end(), (uint16_t)0);
            if(error.empty() && parallelReadZarr(R, back.data(), zeros, shape, shape, 16)) error = "read: " + R.get_errString();
        }
        catch(const std::string &e){ error = e; }
        catch(const std::exception &e){ error = e.what(); }
        check(error.empty() && back == data, std::string("cpp-zarr writes and reads a ") + compressor + " array " + error);
        std::filesystem::remove_all(std::filesystem::u8path(path), ec);
    }
    std::printf("%s\n", failures ? "parentProgram: FAILED" : "parentProgram: passed");
    return failures ? 1 : 0;
}
