// Minimal smoke test for the cpp-zarr library: write small random volumes, read
// them back, and check the bytes survive the round trip. Covers every supported
// dtype (signed/unsigned 8-64 bit ints, f4/f8), each compressor, and both storage
// orders (F and C), using shapes that do not divide the chunk size so partial edge
// chunks are exercised, plus chunks large enough for the full-tile F<->C paths,
// 1D/2D/4D/5D arrays (region reads, crop writes, sharding, subfolders, and C-order
// input and output), and sharded and sparse writes (see that section).
//
// Exits 0 if every case passes, 1 otherwise, so CTest reports pass/fail.
// Usage: roundtripTest [output_dir]   (defaults to the current directory)
//
// Progress is written (flushed) to stderr before each operation so that if a
// build segfaults, the CTest log shows exactly which step/dtype/compressor died.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>
#ifdef __linux__
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysmacros.h>
#include <sys/utsname.h>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <pwd.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#ifdef _WIN32
#include <codecvt>
#include <locale>
// (declared here rather than with windows.h, whose macros the test keeps out)
extern "C" __declspec(dllimport) unsigned int __stdcall GetACP(void);
#endif
#include "zarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"

struct Case { const char* name; const char* dtype; uint64_t bits; };

// The test's own path for a UTF-8 path, independent of the library's conversion of it: on Windows its UTF-16
// name, so that a file the library wrote in a folder named in another script is found only where that name says
static std::filesystem::path utf8Path(const std::string &p){
#ifdef _WIN32
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> utf16;
    return std::filesystem::path(utf16.from_bytes(p));
#pragma GCC diagnostic pop
#else
    return std::filesystem::path(p);
#endif
}

// Two elements of a data type are the same: equal bytes, or NaN in both (each part
// of a complex number on its own)
static bool sameElement(const uint8_t* a, const uint8_t* b, const DtypeInfo &t){
    if (!std::memcmp(a, b, t.bytes)) return true;
    if (t.kind != 'f' && t.kind != 'c') return false;
    const uint64_t part = t.swapBytes();
    for (uint64_t p = 0; p < t.bytes; p += part){
        if (!std::memcmp(a + p, b + p, part)) continue;
        bool na = false, nb = false;
        if (part == 2){
            uint16_t x, y;
            std::memcpy(&x, a + p, 2); std::memcpy(&y, b + p, 2);
            na = std::isnan(t.bfloat16 ? bfloat16ToFloat(x) : halfToFloat(x));
            nb = std::isnan(t.bfloat16 ? bfloat16ToFloat(y) : halfToFloat(y));
        }
        else if (part == 4){ float x, y; std::memcpy(&x, a + p, 4); std::memcpy(&y, b + p, 4); na = std::isnan(x); nb = std::isnan(y); }
        else { double x, y; std::memcpy(&x, a + p, 8); std::memcpy(&y, b + p, 8); na = std::isnan(x); nb = std::isnan(y); }
        if (!(na && nb)) return false;
    }
    return true;
}

// Whether the reader takes dir to be on network storage: a file system of no device of its own
// (NFS, FUSE, ...) other than one in memory, overlay, btrfs or ZFS
static bool onNetworkStorage(const std::string& dir){
#ifdef __linux__
    struct stat st;
    struct statfs fs;
    if (stat(dir.c_str(), &st) != 0 || statfs(dir.c_str(), &fs) != 0 || major(st.st_dev) != 0) return false;
    for (const long local : {0x01021994L, 0x858458f6L, 0x958458f6L, 0x794c7630L, 0x73717368L, 0x9123683eL, 0x2fc12fc1L})
        if ((long)fs.f_type == local) return false;
    return true;
#else
    (void)dir;
    return false;
#endif
}

// The process's memory given back lazily (MADV_FREE) and not yet taken back, in bytes, from
// /proc/self/smaps_rollup (Linux 4.14); -1 where that cannot be found
static int64_t lazyFreeBytes(){
#ifdef __linux__
    std::ifstream f("/proc/self/smaps_rollup");
    std::string key;
    int64_t kb = 0;
    while (f >> key){
        if (key == "LazyFree:" && (f >> kb)) return kb * 1024;
        f.ignore(1 << 20, '\n');
    }
#endif
    return -1;
}

// Whether the mapping that holds addr carries the huge-page hint (MADV_HUGEPAGE: hg among its
// VmFlags in /proc/self/smaps, Linux 3.8); -1 where that cannot be found
static int hugePageHint(const void* addr){
#ifdef __linux__
    std::ifstream f("/proc/self/smaps");
    std::string line;
    const uintptr_t a = (uintptr_t)addr;
    bool in = false;
    while (std::getline(f, line)){
        unsigned long long lo = 0, hi = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx", &lo, &hi) == 2) in = lo <= a && a < hi;
        else if (in && line.rfind("VmFlags:", 0) == 0){
            std::istringstream flags(line.substr(8));
            std::string flag;
            while (flags >> flag) if (flag == "hg") return 1;
            return 0;
        }
    }
#else
    (void)addr;
#endif
    return -1;
}

// Whether the library asks for huge pages for the outputs it makes (its rule, restated):
// CPPZARR_MADVISE_HUGEPAGE=0 no, another number yes, unset yes on Linux 4.6 and later where the
// kernel gives transparent huge pages only to memory that asks for them (enabled "madvise"), where
// the kernel has transparent huge pages. (On a system whose setting is "always", the suite is also run
// with CPPZARR_MADVISE_HUGEPAGE=1, so that the hint is checked there too.)
static bool hugePagesWanted(){
#ifdef __linux__
    if (!std::filesystem::exists("/sys/kernel/mm/transparent_hugepage")) return false;
    const char* v = std::getenv("CPPZARR_MADVISE_HUGEPAGE");
    if (v && *v) return std::atoi(v) != 0;
    struct utsname u;
    int major = 0, minor = 0;
    if (uname(&u) != 0 || std::sscanf(u.release, "%d.%d", &major, &minor) != 2) return false;
    if (major < 4 || (major == 4 && minor < 6)) return false;
    std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
    std::string mode;
    return std::getline(f, mode) && mode.find("[madvise]") != std::string::npos;
#else
    return false;
#endif
}

static void step(const char* name, const char* comp, const char* order, const char* what){
    std::fprintf(stderr, "  [%s/%s/%s] %s\n", name, comp, order, what);
    std::fflush(stderr);
}

int main(int argc, char** argv){
    const std::string dir = (argc > 1) ? argv[1] : ".";

    struct Config { const char* tag; std::vector<uint64_t> shape, chunks; std::vector<const char*> comps; };
    const Config configs[] = {
        // Non-chunk-aligned shape so read/write hit partial edge chunks; every compressor.
        {"", {40, 24, 18}, {16, 16, 16}, {"lz4", "blosclz", "lz4hc", "zlib", "zstd", "gzip", "none"}},
        // Chunks >= 128 along x and z so C-order reads/writes take the full-tile
        // (vectorized) transpose path for every element size, plus partial edges.
        {"big", {300, 9, 270}, {128, 4, 128}, {"lz4"}},
    };

    const Case cases[]  = {
        {"uint8",  "<u1", 8},  {"int8",   "<i1", 8},
        {"uint16", "<u2", 16}, {"int16",  "<i2", 16},
        {"uint32", "<u4", 32}, {"int32",  "<i4", 32},
        {"uint64", "<u8", 64}, {"int64",  "<i8", 64},
        {"float",  "<f4", 32}, {"double", "<f8", 64},
        {"bool",   "|b1", 8},  {"half",   "<f2", 16}, {"bf16", "bfloat16", 16},
        {"cplx64", "<c8", 64}, {"cplx128", "<c16", 128},
    };
    const char* orders[] = {"F", "C"};

    std::mt19937 rng(1234567u);
    std::uniform_int_distribution<int> byteDist(0, 255);

    int total = 0, failures = 0;
    for (const Config& cfg : configs){
    const std::vector<uint64_t>& shape = cfg.shape;
    const std::vector<uint64_t>& chunks = cfg.chunks;
    const uint64_t n = shape[0] * shape[1] * shape[2];
    for (const Case& c : cases){
        const uint64_t nbytes = n * (c.bits / 8);
        std::vector<uint8_t> orig(nbytes);
        for (uint64_t i = 0; i < nbytes; i++) orig[i] = static_cast<uint8_t>(byteDist(rng));

        for (const char* comp : cfg.comps){
            for (const char* order : orders){
            for (const int fmt : {2, 3}){
                total++;
                const char* vtag = fmt == 3 ? " v3" : "";
                const std::string path = dir + "/rt_" + c.name + "_" + comp + "_" + order + cfg.tag + (fmt == 3 ? "_v3" : "") + ".zarr";
                std::error_code ec; std::filesystem::remove_all(path, ec);

                bool metaOK = false, dataOK = false;
                try {
                    step(c.name, comp, order, "write");
                    zarr Zw;
                    Zw.set_fileName(path);
                    // (Zarr v3 with its default chunk keys, c/0/0/0)
                    if (fmt == 3) Zw.set_zarr_format(3);
                    Zw.set_cname(comp);
                    Zw.set_clevel(5);
                    Zw.set_order(order);
                    Zw.set_chunks(chunks);
                    Zw.set_dimension_separator(fmt == 3 ? "/" : ".");
                    Zw.set_dtype(c.dtype);
                    Zw.set_shape(shape);
                    Zw.write_zarray();
                    Zw.set_chunkInfo({0,0,0}, shape);
                    uint8_t werr = parallelWriteZarr(Zw, orig.data(), {0,0,0}, shape, shape,
                                                     c.bits, /*useUuid*/false, /*crop*/false, /*sparse*/false);
                    if (werr) throw std::string("write error: ") + Zw.get_errString();

                    // Metadata (.zarray, or zarr.json) must round trip.
                    step(c.name, comp, order, "read metadata");
                    zarr Zr(path);
                    // (1-byte types have no byte order: "|u1", as NumPy names them)
                    const std::string wantType = c.bits == 8 ? std::string("|") + (c.dtype+1) : c.dtype;
                    metaOK = Zr.get_dtype() == wantType && Zr.get_cname() == comp &&
                             Zr.get_shape(0) == shape[0] && Zr.get_shape(1) == shape[1] &&
                             Zr.get_shape(2) == shape[2] && Zr.get_order() == order &&
                             Zr.get_zarr_format() == (uint64_t)fmt &&
                             fileExists(path + (fmt == 3 ? "/zarr.json" : "/.zarray")) &&
                             !fileExists(path + (fmt == 3 ? "/.zarray" : "/zarr.json")) &&
                             (fmt == 2 || fileExists(path + "/c/0/0/0"));

                    // Data must be byte-identical to what we wrote.
                    step(c.name, comp, order, "read data");
                    Zr.set_chunkInfo({0,0,0}, shape);
                    std::vector<uint8_t> rbuf(nbytes, 0);
                    uint8_t rerr = parallelReadZarr(Zr, rbuf.data(), {0,0,0}, shape, shape,
                                                    c.bits, /*useCtx*/true, /*sparse*/false);
                    dataOK = !rerr && std::memcmp(rbuf.data(), orig.data(), nbytes) == 0;
                } catch (const std::string& e) {
                    std::fprintf(stderr, "    exception: %s\n", e.c_str());
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "    exception: %s\n", e.what());
                }

                std::filesystem::remove_all(path, ec);

                if (metaOK && dataOK){
                    std::printf("PASS  %-6s %-8s %s %s%s\n", c.name, comp, order, cfg.tag, vtag);
                } else {
                    std::printf("FAIL  %-6s %-8s %s %s%s  (meta=%d data=%d)\n",
                                c.name, comp, order, cfg.tag, vtag, (int)metaOK, (int)dataOK);
                    failures++;
                }
            }
            }
        }
    }
    }

    // float16 and bfloat16 conversions: every float16 and bfloat16 value back to the
    // same bits through float, the rounding of edge cases (ties to even, overflow,
    // subnormals, NaN), and doubles converted directly (no rounding to float first)
    {
        total++;
        bool ok = true;
        for (uint32_t h = 0; h < 65536 && ok; h++){
            // (float to double quiets signaling NaNs: the double path keeps NaNs NaNs)
            const bool nan = (h & 0x7c00u) == 0x7c00u && (h & 0x03ffu);
            const uint16_t viaDouble = doubleToHalf((double)halfToFloat((uint16_t)h));
            ok = floatToHalf(halfToFloat((uint16_t)h)) == h &&
                 (nan ? (viaDouble & 0xfc00u) == (h & 0xfc00u) && (viaDouble & 0x03ffu) : viaDouble == h);
            const float b = bfloat16ToFloat((uint16_t)h);
            if (!std::isnan(b)) ok = ok && floatToBfloat16(b) == h;
            else ok = ok && (floatToBfloat16(b) & 0x7fffu) == 0x7fc0u;
        }
        struct H { double v; uint16_t bits; };
        const H halves[] = {{1.0, 0x3c00}, {-2.0, 0xc000}, {65504.0, 0x7bff}, {65519.99, 0x7bff}, {65520.0, 0x7c00},
                            {1e10, 0x7c00}, {-1e10, 0xfc00}, {std::ldexp(1.0, -24), 0x0001}, {std::ldexp(1.0, -25), 0x0000},
                            {std::ldexp(1.5, -25), 0x0001}, {std::ldexp(1.0, -14), 0x0400}, {-0.0, 0x8000},
                            {1.0+std::ldexp(1.0, -11), 0x3c00}, {1.0+std::ldexp(3.0, -11), 0x3c02},
                            // (a double just above a tie: rounding it to float first would land on the tie and round to even)
                            {1.0+std::ldexp(1.0, -11)+std::ldexp(1.0, -40), 0x3c01},
                            {std::numeric_limits<double>::infinity(), 0x7c00}};
        for (const H& c : halves) ok = ok && doubleToHalf(c.v) == c.bits;
        ok = ok && (doubleToHalf(std::nan("")) & 0x7c00) == 0x7c00 && (doubleToHalf(std::nan("")) & 0x03ff);
        ok = ok && floatToBfloat16(1.5f) == 0x3fc0 && floatToBfloat16(-2.0f) == 0xc000 && floatToBfloat16(3e38f) == 0x7f62 &&
             floatToBfloat16(1.0f+std::ldexp(1.0f, -8)) == 0x3f80 && floatToBfloat16(1.0f+std::ldexp(3.0f, -8)) == 0x3f82;
        std::printf("%s  float16 and bfloat16 conversions\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // Fill values in every data type, Zarr v2 and v3, F and C order: a region written
    // into a new array leaves the rest of its chunks (and the chunks it does not touch)
    // reading as the fill value, which the metadata keeps in the form the format uses
    {
        struct F { const char* name; const char* dtype; const char* fill; const char* v2json; const char* v3json; };
        const F fills[] = {
            {"uint16", "<u2", "5", "5", "5"},
            {"int32", "<i4", "-7", "-7", "-7"},
            {"uint64", "<u8", "18446744073709551615", "18446744073709551615", "18446744073709551615"},
            {"float32", "<f4", "NaN", "\"NaN\"", "\"NaN\""},
            {"float64", "<f8", "-2.5", "-2.5", "-2.5"},
            {"float16", "<f2", "1.5", "1.5", "1.5"},
            {"float16", "<f2", "-Infinity", "\"-Infinity\"", "\"-Infinity\""},
            {"float16", "<f2", "0x7e00", "\"NaN\"", "\"0x7e00\""},
            {"bfloat16", "bfloat16", "-2", "-2", "-2.0"},
            {"complex64", "<c8", "[1.5,\"NaN\"]", "[1.5,\"NaN\"]", "[1.5,\"NaN\"]"},
            {"complex128", "<c16", "[0,-2.25]", "[0,-2.25]", "[0.0,-2.25]"},
            {"bool", "|b1", "1", "true", "true"},
        };
        const std::vector<uint64_t> shape = {13, 9, 7}, chunks = {8, 4, 4};
        const std::vector<uint64_t> s = {3, 2, 1}, e = {10, 6, 3};   // partly covers chunks; others untouched
        for (const F& f : fills){
            for (const int fmt : {2, 3}){
                for (const char* order : {"F", "C"}){
                    total++;
                    const std::string path = dir + "/rt_fill_" + f.name + "_" + std::to_string(fmt) + order + ".zarr";
                    std::error_code ec; std::filesystem::remove_all(path, ec);
                    bool ok = false;
                    std::string why;
                    try{
                        const DtypeInfo info = dtypeInfo(f.dtype);
                        const uint64_t es = info.bytes;
                        zarr Zw;
                        Zw.set_fileName(path);
                        if (fmt == 3) Zw.set_zarr_format(3);
                        Zw.set_order(order); Zw.set_cname("zstd"); Zw.set_chunks(chunks);
                        Zw.set_dtype(f.dtype); Zw.set_fill_value(f.fill); Zw.set_shape(shape);
                        Zw.write_zarray();
                        // the region: element i holds bytes i*es+1.. (never the fill value)
                        uint64_t rn = 1;
                        std::vector<uint64_t> rshape(3);
                        for (int d = 0; d < 3; d++){ rshape[d] = e[d] - s[d]; rn *= rshape[d]; }
                        std::vector<uint8_t> region(rn * es);
                        for (uint64_t i = 0; i < rn; i++){
                            for (uint64_t b = 0; b < es; b++) region[i*es+b] = (uint8_t)(0x11 + i + 3*b);
                            if (info.kind == 'b') region[i*es] = i % 2 == 0 ? 0 : 1;   // (bools: 0 or 1)
                            if (info.kind == 'b' && region[i*es] == 1) region[i*es] = 0;   // (never the fill, true)
                            if (info.kind == 'f' || info.kind == 'c') region[i*es+es-1] &= 0x3f; // (no NaNs)
                        }
                        zarr Zc(path);
                        Zc.set_chunkInfo(s, e);
                        if (parallelWriteZarr(Zc, region.data(), s, e, rshape, es*8, false, true, false))
                            throw std::string("write: ") + Zc.get_errString();
                        // read the whole array back (missing chunks are the fill value too)
                        zarr Zr(path);
                        void* all = parallelReadZarrWriteWrapper(Zr, false, {0,0,0}, shape, false);
                        if (!all) throw std::string("read failed");
                        uint8_t fe[16];
                        fillValueElement(f.fill, f.dtype, fe);
                        ok = true;
                        for (uint64_t z = 0; z < shape[2] && ok; z++)
                            for (uint64_t y = 0; y < shape[1] && ok; y++)
                                for (uint64_t x = 0; x < shape[0] && ok; x++){
                                    const uint8_t* got = (const uint8_t*)all + (x + shape[0]*(y + shape[1]*z))*es;
                                    const bool in = x >= s[0] && x < e[0] && y >= s[1] && y < e[1] && z >= s[2] && z < e[2];
                                    const uint8_t* want = fe;
                                    if (in) want = &region[((x-s[0]) + rshape[0]*((y-s[1]) + rshape[1]*(z-s[2])))*es];
                                    ok = !std::memcmp(got, want, es);
                                    if (!ok) why = std::string("element ") + std::to_string(x) + "," + std::to_string(y) + "," +
                                                   std::to_string(z) + (in ? " (written)" : " (fill)");
                                }
                        free(all);
                        // the metadata's fill value
                        std::ifstream mf(path + (fmt == 3 ? "/zarr.json" : "/.zarray"));
                        const json meta = json::parse(mf);
                        const json want = json::parse(fmt == 3 ? f.v3json : f.v2json);
                        if (meta.at("fill_value") != want){
                            ok = false;
                            why = "fill_value " + meta.at("fill_value").dump() + ", expected " + want.dump();
                        }
                    }
                    catch (const std::string& x){ why = x; }
                    catch (const std::exception& x){ why = x.what(); }
                    std::printf("%s  fill value %s %s v%d %s%s%s\n", ok ? "PASS" : "FAIL", f.name, f.fill, fmt, order,
                                ok ? "" : ": ", why.c_str());
                    if (!ok) failures++;
                    std::filesystem::remove_all(path, ec);
                }
            }
        }
    }

    // Reading into memory that does not hold the fill value (fillMissing): chunks that are
    // missing, shards that are missing, and inner chunks missing from their shards get
    // the fill value, and the rest their data, in both orders and on channel-last arrays
    // (the fill of a missing chunk runs along several axes at once)
    {
        struct M { const char* name; std::vector<uint64_t> shape, chunks, inner; const char* order; const char* dtype; const char* fill; };
        const M ms[] = {
            {"v2_F", {70, 45, 33}, {16, 16, 8}, {}, "F", "<u2", "7"},
            {"v3_C", {70, 45, 33}, {16, 16, 8}, {}, "C", "<f4", "NaN"},
            {"v3_shards_C", {64, 48, 30, 2}, {32, 16, 10, 2}, {8, 8, 5, 2}, "C", "<u2", "3"},
            {"v3_shards_F", {64, 48, 30, 2}, {32, 16, 10, 2}, {8, 8, 5, 2}, "F", "<c8", "[1.5,\"NaN\"]"},
        };
        for (const M& c : ms){
            total++;
            bool ok = false;
            std::string why;
            const std::string path = dir + "/rt_fillmissing_" + c.name + ".zarr";
            std::error_code ec; std::filesystem::remove_all(path, ec);
            try{
                const DtypeInfo info = dtypeInfo(c.dtype);
                const uint64_t es = info.bytes, nd = c.shape.size();
                uint64_t count = 1;
                for (uint64_t v : c.shape) count *= v;
                std::vector<uint8_t> data(count * es);
                for (uint64_t i = 0; i < data.size(); i++) data[i] = (uint8_t)(i * 7 + 3);
                if (info.kind == 'f' || info.kind == 'c') for (uint64_t i = 0; i < count * es; i += info.swapBytes()) data[i + info.swapBytes() - 1] &= 0x3f;
                zarr Zw;
                Zw.set_fileName(path);
                if (std::string(c.name).rfind("v3", 0) == 0) Zw.set_zarr_format(3);
                Zw.set_order(c.order); Zw.set_cname("zstd"); Zw.set_dtype(c.dtype); Zw.set_fill_value(c.fill);
                Zw.set_chunks(c.chunks); Zw.set_shape(c.shape);
                if (!c.inner.empty()){ Zw.set_shard(true); Zw.set_chunk_shape(c.inner); }
                Zw.write_zarray();
                const std::vector<uint64_t> zeros(nd, 0);
                Zw.set_chunkInfo(zeros, c.shape);
                if (parallelWriteZarr(Zw, data.data(), zeros, c.shape, c.shape, es * 8, false, false, false))
                    throw std::string("write: ") + Zw.get_errString();
                // remove every third chunk or shard file
                std::vector<std::string> files;
                for (const auto& f : std::filesystem::recursive_directory_iterator(path))
                    if (f.is_regular_file() && f.path().filename() != ".zarray" && f.path().filename() != "zarr.json") files.push_back(f.path().string());
                std::sort(files.begin(), files.end());
                for (uint64_t i = 0; i < files.size(); i += 3) std::filesystem::remove(files[i]);
                // and, in the sharded arrays, mark some of the remaining shards' inner chunks missing
                if (!c.inner.empty()){
                    uint64_t nInner = 1;
                    for (uint64_t d = 0; d < nd; d++) nInner *= c.chunks[d] / c.inner[d];
                    for (uint64_t i = 1; i < files.size(); i += 3){
                        std::fstream f(files[i], std::ios::in | std::ios::out | std::ios::binary);
                        f.seekg(0, std::ios::end);
                        const uint64_t len = (uint64_t)f.tellg(), indexBytes = 16 * nInner;
                        std::vector<uint64_t> index(2 * nInner);
                        f.seekg(len - indexBytes - 4);
                        f.read((char*)index.data(), indexBytes);
                        for (uint64_t k = 0; k < nInner; k += 2) index[2 * k] = index[2 * k + 1] = std::numeric_limits<uint64_t>::max();
                        f.seekp(len - indexBytes - 4);
                        f.write((const char*)index.data(), indexBytes);
                        const uint32_t crc = crc32c((const uint8_t*)index.data(), indexBytes);
                        f.write((const char*)&crc, 4);
                    }
                }
                for (bool cOrder : {false, true}){
                    for (int region = 0; region < 2; region++){
                        std::vector<uint64_t> s(nd), e(nd), rshape(nd);
                        uint64_t rn = 1;
                        for (uint64_t d = 0; d < nd; d++){
                            s[d] = region ? c.shape[d] / 5 : 0;
                            e[d] = region ? c.shape[d] - c.shape[d] / 7 : c.shape[d];
                            rshape[d] = e[d] - s[d];
                            rn *= rshape[d];
                        }
                        zarr Zr(path);
                        void* want = parallelReadZarrWriteWrapper(Zr, region != 0, s, e, cOrder);
                        if (!want) throw std::string("read failed");
                        std::vector<uint8_t> got(rn * es, 0xA5);
                        uint8_t fe[16];
                        fillValueElement(Zr.get_fill_value(), Zr.get_dtype(), fe);
                        zarr Zm(path);
                        Zm.set_chunkInfo(s, e);
                        const uint8_t err = parallelReadZarr(Zm, got.data(), s, e, rshape, es * 8, true, false, cOrder, fe);
                        ok = !err && !std::memcmp(got.data(), want, rn * es);
                        free(want);
                        if (!ok){ why = std::string(cOrder ? "C" : "F") + (region ? " region" : " whole") + " read differs"; break; }
                    }
                    if (!ok) break;
                }
            }
            catch (const std::string& x){ why = x; }
            std::printf("%s  reading into memory not holding the fill value, %s%s%s\n", ok ? "PASS" : "FAIL", c.name,
                        ok ? "" : ": ", why.c_str());
            if (!ok) failures++;
            std::filesystem::remove_all(path, ec);
        }
    }

    // Oversize-chunk guard: a blosc chunk >= ~2 GB uncompressed must be rejected
    // (not silently written as empty chunks). Uses a tiny shape with huge chunks
    // so the guard fires before any large allocation.
    {
        total++;
        const std::vector<uint64_t> tinyShape = {2, 2, 2};
        const std::vector<uint64_t> hugeChunks = {1024, 1024, 1024}; // 1024^3 * 2B = 2 GiB > limit
        const std::string path = dir + "/rt_oversize.zarr";
        std::error_code ec; std::filesystem::remove_all(path, ec);
        std::vector<uint16_t> tiny(2 * 2 * 2, 0);
        uint8_t werr = 1;
        try {
            zarr Zw;
            Zw.set_fileName(path); Zw.set_cname("zstd"); Zw.set_order("F");
            Zw.set_chunks(hugeChunks); Zw.set_dtype("<u2"); Zw.set_shape(tinyShape);
            Zw.write_zarray();
            Zw.set_chunkInfo({0,0,0}, tinyShape);
            werr = parallelWriteZarr(Zw, tiny.data(), {0,0,0}, tinyShape, tinyShape,
                                     16, /*useUuid*/false, /*crop*/false, /*sparse*/false);
        } catch (...) { werr = 1; }
        std::filesystem::remove_all(path, ec);
        if (werr) {
            std::printf("PASS  oversize-chunk rejected\n");
        } else {
            std::printf("FAIL  oversize-chunk not rejected (would silently lose data)\n");
            failures++;
        }
    }

    // Chunks no array can have (a size of 0, more bytes than 63 bits count) are refused when an array is made, by
    // set_chunkInfo alone, and in metadata: dividing by a size of 0 ended the process.
    {
        total++;
        const std::string path = dir + "/rt_nochunks.zarr";
        const uint64_t big = (uint64_t)1 << 32;
        std::string why;
        // what a call throws ("" when it throws nothing)
        const auto thrown = [](const std::function<void()> &f) -> std::string {
            try { f(); } catch (const std::string &e) { return e; } catch (...) { return "another exception"; }
            return "";
        };
        const auto want = [&](const std::string &what, const std::string &e, const std::string &start, const std::string &has) {
            if (e.rfind(start, 0) != 0 || e.find(has) == std::string::npos) why += "    " + what + ": \"" + e + "\"\n";
        };
        const auto clean = [&]() { std::error_code ec; std::filesystem::remove_all(path, ec); };
        struct Bad { std::vector<uint64_t> chunks, inner; const char* has; };
        const std::vector<Bad> bads = {{{16, 0}, {}, "16x0 has a size of 0"}, {{0, 16}, {}, "0x16 has a size of 0"}, {{big, big}, {}, "is too large"},
                                       {{0, 32}, {16, 16}, "0x32 has a size of 0"}, {{0, 32}, {7, 16}, "0x32 has a size of 0"}, {{32, 32}, {16, 0}, "16x0 has a size of 0"},
                                       {{big, big}, {big, big}, "is too large"}};
        for (const uint64_t format : {2, 3}) for (const Bad &b : bads) {
            const std::string what = "v" + std::to_string(format) + (b.inner.empty() ? "" : " shards") + ", " + b.has;
            clean();
            const auto make = [&](const bool write) {
                zarr Z;
                Z.set_fileName(path); Z.set_zarr_format(format); Z.set_shape({40, 24}); Z.set_chunks(b.chunks);
                if (!b.inner.empty()) { Z.set_shard(true); Z.set_chunk_shape(b.inner); }
                if (write) Z.write_zarray();
                else Z.set_chunkInfo({0, 0}, {40, 24});
            };
            want(what + ", made", thrown([&]() { make(true); }), "chunksInvalid:", b.has);
            if (std::filesystem::exists(path)) why += "    " + what + ": something was written\n";
            want(what + ", set_chunkInfo", thrown([&]() { make(false); }), "chunksInvalid:", b.has);
        }
        // (set_chunk_shape divides by them itself, whether set_shard came before it or not)
        for (const Bad &b : bads) if (!b.inner.empty() && b.chunks[0] < big) {
            want(std::string("set_chunk_shape, ") + b.has, thrown([&]() { zarr Z; Z.set_chunks(b.chunks); Z.set_chunk_shape(b.inner); }), "chunksInvalid:", b.has);
        }
        want("set_chunk_shape, 2^64-1", thrown([&]() { zarr Z; Z.set_chunks({~(uint64_t)0, 16}); Z.set_chunk_shape({16, 16}); }), "chunksInvalid:", "is too large");
        // (an axis that the default shape does not have yet when the inner chunks are set)
        for (const uint64_t format : {2, 3}) {
            clean();
            want("v" + std::to_string(format) + ", inner chunks set before the shape", thrown([&]() {
                zarr Z; Z.set_fileName(path); Z.set_zarr_format(format); Z.set_chunks({32, 32, 32, 32});
                Z.set_shard(true); Z.set_chunk_shape({16, 16, 16, 0}); Z.set_shape({40, 24, 8, 8}); Z.write_zarray();
            }), "chunksInvalid:", "inner chunk shape 16x16x16x0 has a size of 0");
            if (std::filesystem::exists(path)) why += "    inner chunks set before the shape: something was written\n";
        }
        // an array that is there stays as it was when a new one in its place is refused
        const auto textOf = [](const std::string &file) { std::ifstream f(file, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); };
        for (const uint64_t format : {2, 3}) for (const uint64_t over : {2, 3}) {
            if (format == 3 && over == 2) continue;
            clean();
            const std::string file = path + (format == 3 ? "/zarr.json" : "/.zarray");
            { zarr Z; Z.set_fileName(path); Z.set_zarr_format(format); Z.set_shape({40, 24}); Z.set_chunks({17, 19}); Z.write_zarray(); }
            const std::string was = textOf(file);
            want("over an array that is there", thrown([&]() { zarr Z; Z.set_fileName(path); Z.set_zarr_format(over); Z.set_shape({40, 24}); Z.set_chunks({16, 0}); Z.write_zarray(); }),
                 "chunksInvalid:", "16x0 has a size of 0");
            size_t files = 0;
            for (const auto &e : std::filesystem::recursive_directory_iterator(path)) { (void)e; files++; }
            if (was.empty() || textOf(file) != was || files != 1) why += "    a refused write changed the array that was there\n";
        }
        // v2 metadata with fewer chunk sizes than axes (the others are 256, then 1), and, as zarr-python stores an empty
        // array, with a chunk size of 0 along an axis of size 0
        struct V2 { const char *shape, *chunks, *has; std::vector<uint64_t> opens; };
        for (const V2 &m : {V2{"[40,24,8]", "[1152921504606846976]", "its chunk shape 1152921504606846976x256x256 is too large", {}}, V2{"[40,24,8,2]", "[16]", "", {16, 256, 256, 1}},
                            V2{"[0,10]", "[0,10]", "", {1, 10}}, V2{"[10,0]", "[0,0]", "its chunk shape 0x1 has a size of 0", {}}}) {
            clean();
            std::filesystem::create_directories(path);
            { std::ofstream f(path + "/.zarray"); f << "{\"chunks\":" << m.chunks << ",\"compressor\":null,\"dtype\":\"<u2\",\"fill_value\":0,\"filters\":null,\"order\":\"C\",\"shape\":" << m.shape << ",\"zarr_format\":2}"; }
            const std::string what = std::string("v2 metadata, shape ") + m.shape + ", chunks " + m.chunks;
            const std::string e = thrown([&]() {
                zarr Z(path);
                for (uint64_t d = 0; d < m.opens.size(); d++) if (Z.get_chunks(d) != m.opens[d]) throw std::string("chunks ") + std::to_string(Z.get_chunks(d));
                Z.convert_to_v3();
                zarr Z3(path);
                for (uint64_t d = 0; d < m.opens.size(); d++) if (Z3.get_chunks(d) != m.opens[d]) throw std::string("v3 chunks ") + std::to_string(Z3.get_chunks(d));
            });
            if (!m.opens.empty()) { if (!e.empty()) why += "    " + what + ": " + e + "\n"; }
            else {
                want(what, e, "metadataUnsupported:", m.has);
                if (!std::filesystem::exists(path + "/.zarray")) why += "    " + what + ": its .zarray is gone\n";
            }
        }
        // metadata: a good array's with its chunks changed
        for (const uint64_t format : {2, 3}) for (const std::string to : {"[16,0]", "[4294967296,4294967296]"}) {
            clean();
            { zarr Z; Z.set_fileName(path); Z.set_zarr_format(format); Z.set_shape({40, 24}); Z.set_chunks({17, 19}); Z.write_zarray(); }
            const std::string file = path + (format == 3 ? "/zarr.json" : "/.zarray");
            std::string text;
            { std::ifstream f(file); std::stringstream s; s << f.rdbuf(); for (const char c : s.str()) if (c != ' ' && c != '\n') text += c; }
            const size_t at = text.find("[17,19]");
            if (at == std::string::npos) { why += "    no chunks in " + file + "\n"; continue; }
            { std::ofstream f(file); f << text.replace(at, 7, to); }
            const bool zero = to == "[16,0]";
            want("v" + std::to_string(format) + " metadata, chunks " + to, thrown([&]() { zarr Z(path); }),
                 zero && format == 3 ? "metadataIncomplete" : "metadataUnsupported:", zero ? format == 3 ? "" : "16x0 has a size of 0" : "is too large");
        }
        // (an array with an axis of size 0 is an empty one, as before, and a 0 in subfolders is an axis without folders)
        clean();
        // (its subfolders were made without end; with these the count that wrapped around is small, 32 and 512 folders,
        // so that this test ends should the fault come back)
        for (const std::vector<uint64_t> &subfolders : {std::vector<uint64_t>{0, 5}, std::vector<uint64_t>{(uint64_t)1 << 56, 1}}) for (const bool sharded : {false, true}) {
            clean();
            const std::string empty = thrown([&]() {
                zarr Z; Z.set_fileName(path); Z.set_shape({0, 24}); Z.set_chunks({16, 16}); Z.set_subfolders(subfolders);
                if (sharded) { Z.set_shard(true); Z.set_chunk_shape({8, 8}); }
                Z.write_zarray();
                for (const auto &e : std::filesystem::directory_iterator(path)) if (e.is_directory()) throw std::string("it has folders");
                zarr Zr(path); Zr.set_chunkInfo({0, 0}, {0, 24});
                if (Zr.get_numChunks()) throw std::string("it has chunks");
            });
            if (!empty.empty()) why += "    an empty array: " + empty + "\n";
        }
        clean();
        if (why.empty()) std::printf("PASS  chunks with a size of 0 or too large to count are refused, made or in metadata\n");
        else { std::printf("FAIL  chunks with a size of 0 or too large to count are refused, made or in metadata\n%s", why.c_str()); failures++; }
    }

    // fill_value robustness: zarr metadata legally contains "Infinity"/"NaN"
    // fill values (zarr-python writes them for float arrays). Infinity used to
    // funnel into std::stoi and throw out_of_range on every read of the store.
    {
        total++;
        const std::string path = dir + "/rt_fillinf.zarr";
        std::error_code ec; std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
        {
            std::ofstream z(path + "/.zarray");
            z << "{\"chunks\":[16,16,16],\"compressor\":{\"blocksize\":0,\"clevel\":5,"
                 "\"cname\":\"lz4\",\"id\":\"blosc\",\"shuffle\":1},\"dtype\":\"<f4\","
                 "\"fill_value\":\"Infinity\",\"filters\":null,\"order\":\"F\","
                 "\"shape\":[8,8,8],\"zarr_format\":2}";
        }
        bool ok = false;
        try {
            zarr Zr(path);
            void* buf = parallelReadZarrWriteWrapper(Zr, false, {0,0,0}, {0,0,0});
            ok = buf != NULL;
            free(buf);
        } catch (...) { ok = false; }
        std::filesystem::remove_all(path, ec);
        if (ok) std::printf("PASS  Infinity fill_value read\n");
        else  { std::printf("FAIL  Infinity fill_value read (threw or returned NULL)\n"); failures++; }
    }

    // readZarrParallelHelper (ImageJ path): a windowed read must transpose using
    // the window's dimensions (it used to index with the full array shape), and
    // an unsupported dtype must return NULL instead of crashing.
    {
        total++;
        const uint64_t sx = 24, sy = 20, sz = 12;
        const std::string path = dir + "/rt_imagej.zarr";
        std::error_code ec; std::filesystem::remove_all(path, ec);
        std::vector<uint16_t> src(sx*sy*sz);
        for (uint64_t v = 0; v < src.size(); v++) src[v] = (uint16_t)v;
        bool ok = false;
        try {
            zarr Zw;
            Zw.set_fileName(path); Zw.set_cname("lz4"); Zw.set_order("F");
            Zw.set_chunks({16,16,16}); Zw.set_dtype("<u2"); Zw.set_shape({sx,sy,sz});
            Zw.write_zarray();
            Zw.set_chunkInfo({0,0,0}, {sx,sy,sz});
            if (parallelWriteZarr(Zw, src.data(), {0,0,0}, {sx,sy,sz}, {sx,sy,sz},
                                  16, false, false, false)) throw std::string("write failed");

            const uint64_t x0 = 4, y0 = 2, z0 = 1, x1 = 20, y1 = 18, z1 = 9;
            const uint64_t rx = x1-x0, ry = y1-y0, rz = z1-z0;
            uint16_t* out = (uint16_t*)readZarrParallelHelper(path.c_str(), x0, y0, z0, x1, y1, z1, 1);
            if (!out) throw std::string("helper returned NULL");
            ok = true;
            for (uint64_t k = 0; k < rz && ok; k++)
                for (uint64_t j = 0; j < ry && ok; j++)
                    for (uint64_t i = 0; i < rx && ok; i++)
                        ok = out[j + i*ry + k*ry*rx] == src[(x0+i) + (y0+j)*sx + (z0+k)*sx*sy];
            free(out);

            // Unsupported dtype (raw 2-byte values) must yield NULL, not a crash.
            const std::string cpath = dir + "/rt_imagej_v2.zarr";
            std::filesystem::remove_all(cpath, ec);
            std::filesystem::create_directories(cpath);
            {
                std::ofstream z(cpath + "/.zarray");
                z << "{\"chunks\":[8,8,8],\"compressor\":{\"blocksize\":0,\"clevel\":5,"
                     "\"cname\":\"lz4\",\"id\":\"blosc\",\"shuffle\":1},\"dtype\":\"<V2\","
                     "\"fill_value\":0,\"filters\":null,\"order\":\"F\","
                     "\"shape\":[8,8,8],\"zarr_format\":2}";
            }
            ok = ok && readZarrParallelHelper(cpath.c_str(), 0, 0, 0, 8, 8, 8, 1) == NULL;
            std::filesystem::remove_all(cpath, ec);
        } catch (const std::string& e) {
            std::fprintf(stderr, "    imagej exception: %s\n", e.c_str()); ok = false;
        } catch (...) { ok = false; }
        std::filesystem::remove_all(path, ec);
        if (ok) std::printf("PASS  ImageJ windowed read + NULL guard\n");
        else  { std::printf("FAIL  ImageJ windowed read + NULL guard\n"); failures++; }
    }

    // Bbox (crop) writes into an existing array must keep the existing data around
    // the box in partially covered chunks, in both orders:
    //   partial  : chunk-aligned start, box ends mid-chunk
    //   unaligned: start not on a chunk boundary
    //   edge     : box ends inside the array's last, partial chunk (y and z)
    // and a missing chunk file must read back as the fill value in both orders.
    {
        typedef std::vector<uint64_t> V;
        const V shape = {40, 24, 18};
        const uint64_t n = shape[0]*shape[1]*shape[2];
        std::mt19937 srng(99);
        std::vector<uint16_t> A(n);
        for (auto& v : A) v = 1 + srng() % 60000;   // never 0, so lost data is visible

        auto writeBox = [&](const std::string& path, const char* order, const std::vector<uint16_t>& data,
                            const V& s, const V& e, bool create) {
            zarr Z;
            if (create) {
                Z.set_fileName(path); Z.set_cname("lz4"); Z.set_order(order); Z.set_chunks({16,16,16});
                Z.set_dimension_separator("."); Z.set_dtype("<u2"); Z.set_shape(shape); Z.write_zarray();
            } else {
                Z = zarr(path);   // crop into the existing array, as the bbox writers do
            }
            Z.set_chunkInfo(s, e);
            // uuid temp files + rename, as the MEX writer does by default: rewriting
            // existing chunks must replace them (Windows' rename() cannot)
            return parallelWriteZarr(Z, (void*)data.data(), s, e, {e[0]-s[0], e[1]-s[1], e[2]-s[2]},
                                     16, /*useUuid*/true, /*crop*/!create, false) == 0;
        };

        struct Box { const char* name; V s, e; };
        const Box boxes[] = { {"partial", {16,0,0}, {29,13,11}}, {"unaligned", {5,3,2}, {29,13,11}},
                              {"edge", {0,0,0}, {40,20,17}} };
        for (const char* order : {"F", "C"}) {
            for (const Box& b : boxes) {
                total++;
                const std::string path = dir + "/rt_crop_" + b.name + "_" + order + ".zarr";
                std::error_code ec; std::filesystem::remove_all(path, ec);
                const V ws = {b.e[0]-b.s[0], b.e[1]-b.s[1], b.e[2]-b.s[2]};
                std::vector<uint16_t> B(ws[0]*ws[1]*ws[2]);
                for (auto& v : B) v = 60001 + srng() % 5000;
                std::vector<uint16_t> expect = A;
                for (uint64_t z = 0; z < ws[2]; z++) for (uint64_t y = 0; y < ws[1]; y++) for (uint64_t x = 0; x < ws[0]; x++)
                    expect[(b.s[0]+x) + (b.s[1]+y)*shape[0] + (b.s[2]+z)*shape[0]*shape[1]] = B[x + y*ws[0] + z*ws[0]*ws[1]];
                bool ok = false;
                try {
                    if (writeBox(path, order, A, {0,0,0}, shape, true) && writeBox(path, order, B, b.s, b.e, false)) {
                        zarr Zr(path);
                        std::vector<uint16_t> got(n, 0);
                        Zr.set_chunkInfo({0,0,0}, shape);
                        ok = parallelReadZarr(Zr, got.data(), {0,0,0}, shape, shape, 16, true, false) == 0 && got == expect;
                    }
                } catch (...) { ok = false; }
                std::filesystem::remove_all(path, ec);
                std::printf("%s  crop write (%s) %s\n", ok ? "PASS" : "FAIL", b.name, order);
                if (!ok) failures++;
            }

            total++;
            const std::string path = dir + std::string("/rt_missing_") + order + ".zarr";
            std::error_code ec; std::filesystem::remove_all(path, ec);
            bool ok = false;
            try {
                writeBox(path, order, A, {0,0,0}, shape, true);
                std::string meta;
                { std::ifstream f(path + "/.zarray"); meta.assign(std::istreambuf_iterator<char>(f), {}); }
                const size_t p = meta.find("\"fill_value\"");
                meta = meta.substr(0, p) + "\"fill_value\": 7" + meta.substr(meta.find_first_of(",}", p));
                { std::ofstream f(path + "/.zarray"); f << meta; }
                std::filesystem::remove(path + "/1.0.0");
                zarr Zr(path);
                uint16_t* got = (uint16_t*)parallelReadZarrWriteWrapper(Zr, false, {0,0,0}, shape);
                ok = got != nullptr;
                for (uint64_t z = 0; ok && z < shape[2]; z++) for (uint64_t y = 0; ok && y < shape[1]; y++)
                    for (uint64_t x = 0; ok && x < shape[0]; x++) {
                        const size_t i = x + y*shape[0] + z*shape[0]*shape[1];
                        const bool missing = x >= 16 && x < 32 && y < 16 && z < 16;
                        ok = got[i] == (missing ? 7 : A[i]);   // the fill value, as zarr-python reads it
                    }
                free(got);
            } catch (...) { ok = false; }
            std::filesystem::remove_all(path, ec);
            std::printf("%s  missing chunk reads as fill_value %s\n", ok ? "PASS" : "FAIL", order);
            if (!ok) failures++;
        }
    }

    // A chunk or shard file that is not there reads as the fill value, but one that is there and cannot
    // be opened (no permission, too many open files) fails the read with an error that names it, as
    // zarr-python reads them: chunk files and shards, read with 1 and 4 threads (on network storage 4
    // threads take the read-ahead of chunk files, whose pool opens the files); a crop write into such an
    // array fails too and leaves the file as it was; and (Linux) in a child process with no descriptor
    // to spare, a read fails with an error rather than give fill values, and with a few or some to spare
    // it reads right or fails with an error.
#ifndef _WIN32
    {
        typedef std::vector<uint64_t> V;
        const V shape = {64, 64, 64}, zeros = {0, 0, 0};
        const uint64_t n = shape[0]*shape[1]*shape[2];
        std::mt19937 orng(4242);
        std::vector<uint16_t> A(n);
        for (auto& v : A) v = 1 + orng() % 60000;   // never 7, the fill value
        const int threadsWere = omp_get_max_threads();
        auto make = [&](const std::string& path, bool sharded){
            std::error_code ec; std::filesystem::remove_all(path, ec);
            zarr Zw;
            Zw.set_fileName(path);
            if (sharded){ Zw.set_zarr_format(3); Zw.set_shard(true); }
            Zw.set_order("F"); Zw.set_cname("lz4"); Zw.set_dtype("<u2"); Zw.set_fill_value("7");
            Zw.set_shape(shape);
            if (sharded){ Zw.set_chunks({32, 32, 32}); Zw.set_chunk_shape({16, 16, 16}); }
            else { Zw.set_dimension_separator("."); Zw.set_chunks({16, 16, 16}); }
            Zw.write_zarray();
            Zw.set_chunkInfo(zeros, shape);
            if (parallelWriteZarr(Zw, A.data(), zeros, shape, shape, 16, false, false, false))
                throw std::string("write: ") + Zw.get_errString();
            // (the file of chunk 1,0,0: x 16-31, y and z 0-15; or of shard 1,0,0: x 32-63, y and z 0-31)
            return path + (sharded ? "/c/1/0/0" : "/1.0.0");
        };
        const uint16_t fill = 7;
        // whether an error names the file (the array's folder and the file's key) as one that could not be opened
        auto namesIt = [&](const std::string& why, const std::string& path, bool sharded){
            return why.find("could not be opened") != std::string::npos && why.find(std::filesystem::path(path).filename().string()) != std::string::npos &&
                   why.find(sharded ? "c/1/0/0" : "1.0.0") != std::string::npos;
        };
        // the whole array read with the given threads: the read's return code and error, and the data
        auto readAll = [&](const std::string& path, int threads, std::vector<uint16_t>& got, std::string& why){
            omp_set_num_threads(threads);
            zarr Zr(path);
            Zr.set_chunkInfo(zeros, shape);
            got.assign(n, 0);
            // (missing chunks given the fill value, as into memory that does not hold it)
            const uint8_t rc = parallelReadZarr(Zr, got.data(), zeros, shape, shape, 16, true, false, false, &fill);
            why = Zr.get_errString();
            omp_set_num_threads(threadsWere);
            return rc;
        };
        auto inFile = [&](bool sharded, uint64_t x, uint64_t y, uint64_t z){
            return sharded ? x >= 32 && y < 32 && z < 32 : x >= 16 && x < 32 && y < 16 && z < 16;
        };
        for (bool sharded : {false, true}){
            const char* kind = sharded ? "shard" : "chunk file";
            const std::string path = dir + std::string("/rt_openfail_") + (sharded ? "shards" : "files") + ".zarr";
            std::string file;
            try { file = make(path, sharded); }
            catch (const std::string& e) { std::fprintf(stderr, "    %s\n", e.c_str()); }
            if (file.empty() || !std::filesystem::exists(file)){
                total++; failures++;
                std::printf("FAIL  an array to test %ss that cannot be opened (no file %s)\n", kind, file.c_str());
                continue;
            }
            // not there: the fill value
            for (int threads : {1, 4}){
                total++;
                const std::string moved = file + ".away";
                std::filesystem::rename(file, moved);
                std::vector<uint16_t> got;
                std::string why;
                bool ok = readAll(path, threads, got, why) == 0;
                for (uint64_t z = 0; ok && z < shape[2]; z++) for (uint64_t y = 0; ok && y < shape[1]; y++)
                    for (uint64_t x = 0; ok && x < shape[0]; x++){
                        const uint64_t i = x + y*shape[0] + z*shape[0]*shape[1];
                        ok = got[i] == (inFile(sharded, x, y, z) ? 7 : A[i]);
                    }
                std::filesystem::rename(moved, file);
                std::printf("%s  a %s that is not there reads as the fill value (%d thread%s)\n", ok ? "PASS" : "FAIL", kind,
                            threads, threads > 1 ? "s" : "");
                if (!ok) failures++;
            }
            // there but not readable (mode 000; root may open it anyway)
            if (geteuid() != 0){
                const auto perms = std::filesystem::status(file).permissions();
                auto bytesOf = [](const std::string& f){
                    std::ifstream in(f, std::ios::binary);
                    return std::string(std::istreambuf_iterator<char>(in), {});
                };
                const std::string before = bytesOf(file);
                std::filesystem::permissions(file, std::filesystem::perms::none);
                for (int threads : {1, 4}){
                    total++;
                    std::vector<uint16_t> got;
                    std::string why;
                    const uint8_t rc = readAll(path, threads, got, why);
                    const bool ok = rc != 0 && namesIt(why, path, sharded);
                    std::printf("%s  a %s that cannot be opened fails the read (%d thread%s)%s%s\n", ok ? "PASS" : "FAIL", kind, threads,
                                threads > 1 ? "s" : "", ok ? "" : ": ", ok ? "" : (rc ? why.c_str() : "read with no error"));
                    if (!ok) failures++;
                }
                total++;
                bool ok = false;
                try {
                    // (a region that covers part of the file's chunk or shard, which the writer reads first; the
                    // other chunks it covers may be written before the write fails)
                    const V s = {20, 4, 4}, e = {40, 20, 20};
                    std::vector<uint16_t> B((e[0]-s[0])*(e[1]-s[1])*(e[2]-s[2]), 9);
                    zarr Zc(path);
                    Zc.set_chunkInfo(s, e);
                    const uint8_t rc = parallelWriteZarr(Zc, B.data(), s, e, {e[0]-s[0], e[1]-s[1], e[2]-s[2]}, 16, true, true, false);
                    std::filesystem::permissions(file, perms);
                    ok = rc != 0 && namesIt(Zc.get_errString(), path, sharded) && bytesOf(file) == before;
                    if (!ok) std::fprintf(stderr, "    crop write: rc %d, %s\n", (int)rc, Zc.get_errString().c_str());
                } catch (...) { ok = false; }
                std::filesystem::permissions(file, perms);
                std::printf("%s  a crop write into a %s that cannot be opened fails and leaves it\n", ok ? "PASS" : "FAIL", kind);
                if (!ok) failures++;
            }
#ifdef __linux__
            // A chunk file that opens and has a size but cannot be read: the read fails with an error that
            // names it. (Here a link to a file of sysfs whose size is a page and whose read fails: the loopback
            // interface's phys_port_id or speed. A folder in a chunk file's place on storage that gives a
            // folder a small size is another such file, and so is a file whose read the storage fails.)
            // Through 1.8.3 the reader's own read of a chunk file was not checked: what its buffer held
            // before, the stored bytes of the chunk the thread read last, went to the decoder, and where the
            // size covered them the chunk read as that other chunk, with no error. So: an array of four
            // chunks along x, each of its own elements and of fewer stored bytes than a page, read by one
            // thread.
            if (!sharded){
                const char* unreadable = nullptr;
                for (const char* f : {"/sys/class/net/lo/phys_port_id", "/sys/class/net/lo/speed"}){
                    const int fd = ::open(f, O_RDONLY);
                    if (fd < 0) continue;
                    struct stat st;
                    char one;
                    const bool fits = fstat(fd, &st) == 0 && st.st_size == 4096 && ::read(fd, &one, 1) < 0;
                    close(fd);
                    if (fits){ unreadable = f; break; }
                }
                // (and a link to it can be made in the test's folder)
                if (unreadable){
                    const std::string probe = dir + std::string("/rt_unreadable_link");
                    std::error_code lec;
                    std::filesystem::remove(probe, lec);
                    std::filesystem::create_symlink(unreadable, probe, lec);
                    if (lec) unreadable = nullptr;
                    std::filesystem::remove(probe, lec);
                }
                if (!unreadable)
                    std::printf("    (no file of sysfs here that has a size and cannot be read, or no link to one can be made in the test's folder: "
                                "the check of such a chunk file is left out)\n");
                else {
                    total++;
                    const V sshape = {64, 16, 16};
                    const uint64_t sn = sshape[0]*sshape[1]*sshape[2];
                    const std::string spath = dir + std::string("/rt_unreadable.zarr");
                    bool ok = false;
                    std::string note;
                    try {
                        std::error_code ec; std::filesystem::remove_all(spath, ec);
                        std::vector<uint16_t> S(sn);
                        for (uint64_t i = 0; i < sn; i++) S[i] = (uint16_t)(1000*(1 + (i % 64)/16) + (i/64) % 97);
                        zarr Zw;
                        Zw.set_fileName(spath);
                        Zw.set_order("F"); Zw.set_cname("lz4"); Zw.set_dtype("<u2"); Zw.set_fill_value("7");
                        Zw.set_shape(sshape);
                        Zw.set_dimension_separator("."); Zw.set_chunks({16, 16, 16});
                        Zw.write_zarray();
                        Zw.set_chunkInfo(zeros, sshape);
                        if (parallelWriteZarr(Zw, S.data(), zeros, sshape, sshape, 16, false, false, false))
                            throw std::string("write: ") + Zw.get_errString();
                        std::vector<uint16_t> got;
                        std::string why;
                        auto readS = [&]{
                            omp_set_num_threads(1);
                            zarr Zr(spath);
                            Zr.set_chunkInfo(zeros, sshape);
                            got.assign(sn, 0);
                            const uint8_t rc = parallelReadZarr(Zr, got.data(), zeros, sshape, sshape, 16, true, false, false, &fill);
                            why = Zr.get_errString();
                            omp_set_num_threads(threadsWere);
                            return rc;
                        };
                        bool small = true;
                        for (int c = 0; c < 4; c++) small = std::filesystem::file_size(spath + "/" + std::to_string(c) + ".0.0") < 4096 && small;
                        ok = small && readS() == 0 && got == S;
                        if (!ok) note = small ? "the array did not read as written" : "its chunk files are not smaller than a page";
                        for (int c = 0; c < 4 && ok; c++){
                            const std::string key = std::to_string(c) + ".0.0", f = spath + "/" + key;
                            std::filesystem::rename(f, f + ".kept");
                            std::filesystem::create_symlink(unreadable, f);
                            const uint8_t rc = readS();
                            ok = rc != 0 && why.find("rt_unreadable.zarr") != std::string::npos && why.find(key) != std::string::npos;
                            if (!ok) note = "chunk " + key + ": " + (rc ? why : std::string("read with no error, ") +
                                                                         (got == S ? "as written" : "and other elements than were written"));
                            std::filesystem::remove(f);
                            std::filesystem::rename(f + ".kept", f);
                        }
                        if (ok){
                            ok = readS() == 0 && got == S;
                            if (!ok) note = "the array did not read as written afterwards";
                        }
                        std::filesystem::remove_all(spath, ec);
                    }
                    catch (const std::string& e) { ok = false; note = e; }
                    catch (const std::exception& e) { ok = false; note = e.what(); }
                    std::printf("%s  a chunk file that has a size and cannot be read fails the read with an error that names it%s%s\n",
                                ok ? "PASS" : "FAIL", ok ? "" : ": ", note.c_str());
                    if (!ok) failures++;
                }
            }
#endif
            // A folder in its place, which Linux and macOS open for reading (Windows refuses): a read fails with
            // an error that names the file, and the reads after it read right. Through 1.8.3 a read of a chunk
            // file's folder failed with "Read error: std::bad_alloc" where the folder has no size to read
            // (tmpfs, NFS) or a huge one (ext4), and left the buffer of the thread that read it with room and
            // no memory: the next read that got that buffer wrote a chunk file's bytes through a null
            // pointer. So the array is read first (the threads then have their buffers), and after the
            // folder is gone again with as many threads as before, so that every buffer is used again.
            // (the array written again: the failed crop write may have written some of its other chunks)
            try { make(path, sharded); }
            catch (const std::string& e) { std::fprintf(stderr, "    %s\n", e.c_str()); }
            {
                std::vector<uint16_t> got;
                std::string why;
                bool before = true;
                for (int threads : {4, 1}) before = readAll(path, threads, got, why) == 0 && got == A && before;
                std::error_code ec;
                std::filesystem::rename(file, file + ".kept", ec);
                std::filesystem::create_directories(file + "/in", ec);
                for (int threads : {1, 4}){
                    total++;
                    // (twice: the second read of a thread is the one that found the first one's leftovers)
                    bool ok = before && !ec;
                    for (int again = 0; again < 2; again++){
                        const uint8_t rc = readAll(path, threads, got, why);
                        const bool named = rc != 0 && why.find(std::filesystem::path(path).filename().string()) != std::string::npos &&
                                           why.find(sharded ? "c/1/0/0" : "1.0.0") != std::string::npos;
                        if (!named) std::fprintf(stderr, "    a folder in the %s's place: rc %d, %s\n", kind, (int)rc, rc ? why.c_str() : "read with no error");
                        ok = ok && named;
                    }
                    std::printf("%s  a folder in a %s's place fails the read with an error that names it (%d thread%s)\n", ok ? "PASS" : "FAIL", kind,
                                threads, threads > 1 ? "s" : "");
                    if (!ok) failures++;
                }
                std::filesystem::remove_all(file, ec);
                std::filesystem::rename(file + ".kept", file, ec);
                total++;
                bool ok = !ec;
                for (int threads : {4, 1, 4}) ok = readAll(path, threads, got, why) == 0 && got == A && ok;
                std::printf("%s  and with the folder gone the %ss read as before\n", ok ? "PASS" : "FAIL", kind);
                if (!ok) failures++;
            }
#ifdef __linux__
            // too many open files, in a child process (the limit lowered to the lowest free descriptor, then
            // with 3 and 64 to spare): an error, or with descriptors to spare the right data; never fill values
            // (the array written again: the failed crop write may have written some of its other chunks)
            try { make(path, sharded); }
            catch (const std::string& e) { std::fprintf(stderr, "    %s\n", e.c_str()); }
            for (int spare : {0, 3, 64}){
                total++;
                std::fflush(stdout);
                const pid_t pid = fork();
                if (pid == 0){
                    int code = 9;
                    try {
                        alarm(120);
                        zarr Zr(path);
                        Zr.set_chunkInfo(zeros, shape);
                        std::vector<uint16_t> got(n, 0);
                        omp_set_num_threads(4);
                        const int lowest = ::open("/dev/null", O_RDONLY);
                        if (lowest >= 0) close(lowest);
                        struct rlimit rl;
                        getrlimit(RLIMIT_NOFILE, &rl);
                        rl.rlim_cur = (rlim_t)(lowest + spare);
                        if (lowest < 0 || setrlimit(RLIMIT_NOFILE, &rl) != 0) _exit(8);
                        const uint8_t rc = parallelReadZarr(Zr, got.data(), zeros, shape, shape, 16, true, false, false, &fill);
                        const std::string why = Zr.get_errString();
                        if (rc != 0) code = why.find("could not be opened") != std::string::npos ? 0 : 2;
                        else code = got == A ? (spare == 0 ? 3 : 0) : 1;
                        if (code) std::fprintf(stderr, "    child (%d to spare): rc %d, %s\n", spare, (int)rc, why.c_str());
                    } catch (...) { code = 7; }
                    std::fflush(stderr);
                    _exit(code);
                }
                int status = 0;
                const bool ok = pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
                std::printf("%s  with %d descriptors to spare, a read of %ss fails with an error or reads right%s\n", ok ? "PASS" : "FAIL",
                            spare, kind, ok ? "" : (" (child's status " + std::to_string(status) + ")").c_str());
                if (!ok) failures++;
            }
            // and a one-thread read with 8 descriptors to spare reads right: on network storage the read pool's
            // opens run out of them, and the files are left to the reading thread, which opens one at a time
            // (with 2 to spare, reads from a local disk, which take no pool, ran out of them too)
            {
                total++;
                std::fflush(stdout);
                const pid_t pid = fork();
                if (pid == 0){
                    int code = 9;
                    try {
                        alarm(120);
                        zarr Zr(path);
                        Zr.set_chunkInfo(zeros, shape);
                        std::vector<uint16_t> got(n, 0);
                        omp_set_num_threads(1);
                        // (the limit just above the 8 lowest free descriptors, whatever holes there are)
                        int fds[8], highest = -1;
                        for (int& d : fds){ d = ::open("/dev/null", O_RDONLY); highest = std::max(highest, d); }
                        for (int d : fds) if (d >= 0) close(d);
                        struct rlimit rl;
                        getrlimit(RLIMIT_NOFILE, &rl);
                        rl.rlim_cur = (rlim_t)(highest + 1);
                        if (highest < 0 || setrlimit(RLIMIT_NOFILE, &rl) != 0) _exit(8);
                        code = 0;
                        for (int i = 0; i < 3 && code == 0; i++){
                            const uint8_t rc = parallelReadZarr(Zr, got.data(), zeros, shape, shape, 16, true, false, false, &fill);
                            if (rc != 0 || got != A){
                                code = rc ? 2 : 1;
                                std::fprintf(stderr, "    child (one thread, 8 to spare), read %d: rc %d, %s\n", i, (int)rc, Zr.get_errString().c_str());
                            }
                        }
                    } catch (...) { code = 7; }
                    std::fflush(stderr);
                    _exit(code);
                }
                int status = 0;
                const bool ok = pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
                std::printf("%s  with 8 descriptors to spare, one-thread reads of %ss read right%s\n", ok ? "PASS" : "FAIL", kind,
                            ok ? "" : (" (child's status " + std::to_string(status) + ")").c_str());
                if (!ok) failures++;
            }
            // A child made by fork() reads and writes, on the thread that forked, with the threads set for
            // that thread (omp_set_num_threads, as the bindings' num_threads does), not with the process's
            // default: the library runs that thread's parallel regions of more than one thread on a thread
            // of the child's there (GCC's OpenMP keeps the forking thread's team, whose threads the child
            // does not have), and that thread takes the caller's setting on. Counted as the child's threads
            // after a read and after a write: the forking thread, the child's thread for regions, and the
            // other threads of that thread's team, so 3 and 4 for 2 and 3 threads (two settings, so that
            // neither is the process's default in both). This thread reads with 4 threads first, so that it
            // has a team at the fork (the case that hung). Shards only: their reads start no thread of the
            // read pool.
            if (sharded){
                try { make(path, sharded); }
                catch (const std::string& e) { std::fprintf(stderr, "    %s\n", e.c_str()); }
                {
                    std::vector<uint16_t> got;
                    std::string why;
                    readAll(path, 4, got, why);
                }
                auto threadsNow = []{
                    int k = 0;
                    std::error_code ec;
                    for (std::filesystem::directory_iterator it("/proc/self/task", ec), end; !ec && it != end; it.increment(ec)) k++;
                    return k;
                };
                for (int threads : {2, 3}){
                    total++;
                    std::fflush(stdout);
                    const pid_t pid = fork();
                    if (pid == 0){
                        int code = 9;
                        try {
                            alarm(120);
                            const int atStart = threadsNow();
                            omp_set_num_threads(threads);
                            zarr Zr(path);
                            Zr.set_chunkInfo(zeros, shape);
                            std::vector<uint16_t> got(n, 0);
                            const uint8_t rc = parallelReadZarr(Zr, got.data(), zeros, shape, shape, 16, true, false, false, &fill);
                            const int afterRead = threadsNow();
                            zarr Zw(path);
                            Zw.set_chunkInfo(zeros, shape);
                            const uint8_t wc = parallelWriteZarr(Zw, got.data(), zeros, shape, shape, 16, false, false, false);
                            const int afterWrite = threadsNow();
                            code = rc != 0 || got != A ? 1 : wc != 0 ? 2 : atStart != 1 ? 5 : afterRead != threads+1 ? 3 : afterWrite != threads+1 ? 4 : 0;
                            if (code) std::fprintf(stderr, "    child (%d threads set): read rc %d, write rc %d; %d threads at its start, %d after the read, %d after the write (1, %d and %d expected)\n",
                                                   threads, (int)rc, (int)wc, atStart, afterRead, afterWrite, threads+1, threads+1);
                        } catch (...) { code = 7; }
                        std::fflush(stderr);
                        _exit(code);
                    }
                    int status = 0;
                    const bool ok = pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
                    std::printf("%s  a forked child reads and writes %ss with the %d threads set for its thread%s\n", ok ? "PASS" : "FAIL", kind,
                                threads, ok ? "" : (" (child's status " + std::to_string(status) + ")").c_str());
                    if (!ok) failures++;
                }
            }
#endif
            std::error_code ec; std::filesystem::remove_all(path, ec);
        }
    }
#endif

    // Arrays of other numbers of dimensions: 1D, 2D, 4D and 5D, both orders, with
    // partial edge chunks; sub-region reads; an unaligned crop write; and the
    // sharded, "/" separator and subfolder layouts
    {
        typedef std::vector<uint64_t> V;
        // Region [s, e) of an F-order array with the given shape
        auto extract = [](const std::vector<uint8_t>& full, const V& shape, const V& s, const V& e, uint64_t bytes){
            const uint64_t n = shape.size();
            uint64_t count = 1; for (uint64_t d = 0; d < n; d++) count *= e[d]-s[d];
            std::vector<uint8_t> out(count*bytes);
            for (uint64_t i = 0; i < count; i++){
                uint64_t r = i, off = 0, stride = 1;
                for (uint64_t d = 0; d < n; d++){
                    const uint64_t ext = e[d]-s[d];
                    off += (s[d] + r%ext)*stride;
                    r /= ext; stride *= shape[d];
                }
                std::memcpy(&out[i*bytes], &full[off*bytes], bytes);
            }
            return out;
        };
        struct NdCase { const char* name; V shape, chunks, inner, sub; const char* sep; };
        V shape70(70, 1), chunks70(70, 1);
        shape70[2] = 5;  shape70[35] = 3; shape70[66] = 4; shape70[69] = 6;
        chunks70[2] = 2; chunks70[35] = 2; chunks70[66] = 3; chunks70[69] = 4;
        const NdCase ndCases[] = {
            {"0d", {}, {}, {}, {}, "."},
            {"1d", {1000}, {128}, {}, {}, "."},
            {"2d", {300, 170}, {128, 64}, {}, {}, "."},
            {"4d", {5, 30, 40, 50}, {2, 16, 16, 32}, {}, {}, "."},
            {"5d", {2, 3, 20, 30, 40}, {1, 2, 16, 16, 32}, {}, {}, "."},
            {"4d_slash", {5, 30, 40, 50}, {2, 16, 16, 32}, {}, {}, "/"},
            {"4d_subf", {5, 30, 40, 50}, {2, 16, 16, 32}, {}, {2, 1, 1, 2}, "."},
            {"4d_shard", {5, 30, 40, 50}, {4, 32, 32, 64}, {2, 16, 16, 32}, {}, "."},
            {"2d_shard", {300, 170}, {256, 128}, {128, 64}, {}, "."},
            {"70d", shape70, chunks70, {}, {}, "."},
        };
        std::mt19937 nrng(4242);
        for (const NdCase& c : ndCases){
            for (const char* dtype : {"<u2", "<f8", "<f2", "<c16"}){
                for (const char* order : {"F", "C"}){
                for (const int fmt : {2, 3}){
                    if (fmt == 3 && !c.sub.empty()) continue;
                    total++;
                    const uint64_t bytes = dtypeInfo(dtype).bytes, n = c.shape.size();
                    uint64_t count = 1; for (uint64_t v : c.shape) count *= v;
                    std::vector<uint8_t> orig(count*bytes);
                    for (auto& b : orig) b = (uint8_t)byteDist(rng);
                    const std::string path = dir + "/rt_" + c.name + "_" + (dtype+1) + "_" + order + (fmt == 3 ? "_v3" : "") + ".zarr";
                    std::error_code ec; std::filesystem::remove_all(path, ec);
                    bool ok = false;
                    try {
                        zarr Zw;
                        Zw.set_fileName(path);
                        if (fmt == 3) Zw.set_zarr_format(3);
                        Zw.set_cname("lz4"); Zw.set_order(order); Zw.set_chunks(c.chunks);
                        Zw.set_dimension_separator(c.sep); Zw.set_dtype(dtype); Zw.set_shape(c.shape);
                        if (!c.sub.empty()) Zw.set_subfolders(c.sub);
                        if (!c.inner.empty()){ Zw.set_shard(true); Zw.set_chunk_shape(c.inner); }
                        Zw.write_zarray();
                        const V zeros(n, 0);
                        Zw.set_chunkInfo(zeros, c.shape);
                        if (parallelWriteZarr(Zw, orig.data(), zeros, c.shape, c.shape, bytes*8, true, false, false))
                            throw std::string("write error: ") + Zw.get_errString();
                        zarr Zr(path);
                        ok = Zr.get_ndims() == n;
                        Zr.set_chunkInfo(zeros, c.shape);
                        std::vector<uint8_t> back(count*bytes, 0);
                        ok = ok && parallelReadZarr(Zr, back.data(), zeros, c.shape, c.shape, bytes*8, true, false) == 0 && back == orig;
                        // random sub-regions
                        for (int t = 0; ok && t < 3; t++){
                            V s(n), e(n), rs(n);
                            for (uint64_t d = 0; d < n; d++){
                                s[d] = nrng() % c.shape[d];
                                e[d] = s[d] + 1 + nrng() % (c.shape[d]-s[d]);
                                rs[d] = e[d]-s[d];
                            }
                            const std::vector<uint8_t> exp = extract(orig, c.shape, s, e, bytes);
                            std::vector<uint8_t> got(exp.size(), 0);
                            zarr Zs(path);
                            Zs.set_chunkInfo(s, e);
                            ok = parallelReadZarr(Zs, got.data(), s, e, rs, bytes*8, true, false) == 0 && got == exp;
                        }
                        // The same array given in C order (read through its strides) must store
                        // the same data, and a C-order read must return that buffer exactly
                        if (ok){
                            V cs(n);
                            { uint64_t acc = 1; for (int64_t d = (int64_t)n-1; d >= 0; d--){ cs[d] = acc; acc *= c.shape[d]; } }
                            std::vector<uint8_t> corig(count*bytes);
                            for (uint64_t i = 0; i < count; i++){
                                uint64_t r = i, coff = 0;
                                for (uint64_t d = 0; d < n; d++){ coff += (r%c.shape[d])*cs[d]; r /= c.shape[d]; }
                                std::memcpy(&corig[coff*bytes], &orig[i*bytes], bytes);
                            }
                            const std::string cpath = path + "_cin";
                            std::filesystem::remove_all(cpath, ec);
                            zarr Zc;
                            Zc.set_fileName(cpath);
                            if (fmt == 3) Zc.set_zarr_format(3);
                            Zc.set_cname("lz4"); Zc.set_order(order); Zc.set_chunks(c.chunks);
                            Zc.set_dimension_separator(c.sep); Zc.set_dtype(dtype); Zc.set_shape(c.shape);
                            if (!c.sub.empty()) Zc.set_subfolders(c.sub);
                            if (!c.inner.empty()){ Zc.set_shard(true); Zc.set_chunk_shape(c.inner); }
                            Zc.write_zarray();
                            Zc.set_chunkInfo(zeros, c.shape);
                            if (parallelWriteZarr(Zc, corig.data(), zeros, c.shape, c.shape, cs, bytes*8, true, false, false))
                                throw std::string("C-order input write error: ") + Zc.get_errString();
                            zarr Zcr(cpath);
                            Zcr.set_chunkInfo(zeros, c.shape);
                            std::fill(back.begin(), back.end(), 0);
                            ok = parallelReadZarr(Zcr, back.data(), zeros, c.shape, c.shape, bytes*8, true, false) == 0 && back == orig;
                            zarr Zco(cpath);
                            void* cback = parallelReadZarrWriteWrapper(Zco, false, zeros, c.shape, true);
                            ok = ok && cback && std::memcmp(cback, corig.data(), count*bytes) == 0;
                            free(cback);
                            std::filesystem::remove_all(cpath, ec);
                        }
                        // unaligned crop write into the existing array (non-sharded layouts)
                        if (ok && c.inner.empty() && n > 1){
                            V s(n), e(n), rs(n);
                            uint64_t pc = 1;
                            for (uint64_t d = 0; d < n; d++){
                                s[d] = std::min<uint64_t>(3, c.shape[d]-1);
                                e[d] = c.shape[d] > 3 ? std::max<uint64_t>(s[d]+1, c.shape[d]-2) : c.shape[d];
                                rs[d] = e[d]-s[d]; pc *= rs[d];
                            }
                            std::vector<uint8_t> patch(pc*bytes);
                            for (auto& b : patch) b = (uint8_t)byteDist(rng);
                            zarr Zc(path);
                            Zc.set_chunkInfo(s, e);
                            if (parallelWriteZarr(Zc, patch.data(), s, e, rs, bytes*8, true, true, false))
                                throw std::string("crop error: ") + Zc.get_errString();
                            std::vector<uint8_t> exp = orig;
                            for (uint64_t i = 0; i < pc; i++){
                                uint64_t r = i, off = 0, stride = 1;
                                for (uint64_t d = 0; d < n; d++){ off += (s[d] + r%rs[d])*stride; r /= rs[d]; stride *= c.shape[d]; }
                                std::memcpy(&exp[off*bytes], &patch[i*bytes], bytes);
                            }
                            zarr Zr2(path);
                            Zr2.set_chunkInfo(zeros, c.shape);
                            std::fill(back.begin(), back.end(), 0);
                            ok = parallelReadZarr(Zr2, back.data(), zeros, c.shape, c.shape, bytes*8, true, false) == 0 && back == exp;
                            // the same region again, from a C-order patch
                            if (ok){
                                V pcs(n);
                                { uint64_t acc = 1; for (int64_t d = (int64_t)n-1; d >= 0; d--){ pcs[d] = acc; acc *= rs[d]; } }
                                std::vector<uint8_t> patch2(pc*bytes), patch2C(pc*bytes);
                                for (auto& b : patch2) b = (uint8_t)byteDist(rng);
                                for (uint64_t i = 0; i < pc; i++){
                                    uint64_t r = i, coff = 0, off = 0, stride = 1;
                                    for (uint64_t d = 0; d < n; d++){
                                        coff += (r%rs[d])*pcs[d];
                                        off += (s[d] + r%rs[d])*stride;
                                        r /= rs[d]; stride *= c.shape[d];
                                    }
                                    std::memcpy(&patch2C[coff*bytes], &patch2[i*bytes], bytes);
                                    std::memcpy(&exp[off*bytes], &patch2[i*bytes], bytes);
                                }
                                zarr Zc2(path);
                                Zc2.set_chunkInfo(s, e);
                                if (parallelWriteZarr(Zc2, patch2C.data(), s, e, rs, pcs, bytes*8, true, true, false))
                                    throw std::string("C-order crop error: ") + Zc2.get_errString();
                                zarr Zr3(path);
                                Zr3.set_chunkInfo(zeros, c.shape);
                                std::fill(back.begin(), back.end(), 0);
                                ok = parallelReadZarr(Zr3, back.data(), zeros, c.shape, c.shape, bytes*8, true, false) == 0 && back == exp;
                            }
                        }
                    } catch (const std::string& e) {
                        std::fprintf(stderr, "    exception: %s\n", e.c_str()); ok = false;
                    } catch (...) { ok = false; }
                    std::filesystem::remove_all(path, ec);
                    std::printf("%s  %-9s %s %s%s\n", ok ? "PASS" : "FAIL", c.name, dtype+1, order, fmt == 3 ? " v3" : "");
                    if (!ok) failures++;
                }
                }
            }
        }
    }

    // Sharding and sparse writes: crop writes into sharded arrays, empty inner chunks
    // (including the first one of a shard, and whole empty shards), rewrites without
    // temporary files, sharding with subfolders, shard shapes that are not a multiple of
    // the inner chunk shape, writes into arrays whose folders are missing, shard indexes
    // at the start of the file and without a checksum (read and written), damaged shards
    // (an error, not a crash), and rewrites in which chunks become all zero (fill value
    // 0, and 7). In Zarr v2 and v3 arrays (v3 has no subfolders, and needs shard shapes
    // that are a multiple of the inner chunk shape).
    {
        typedef std::vector<uint64_t> V;
        std::mt19937 srng(5150);
        // the format of the arrays being tested, their metadata file, and the name of
        // the shard file at shard indices i, j, k
        int fmt = 2;
        auto metaName = [&](){ return std::string(fmt == 3 ? "zarr.json" : ".zarray"); };
        auto shardKey = [&](int i, int j, int k){
            const std::string sep = fmt == 3 ? "/" : ".";
            return (fmt == 3 ? "c/" : "") + std::to_string(i) + sep + std::to_string(j) + sep + std::to_string(k);
        };
        // F-order uint16 data; zero marks inner chunks (of size `inner`) to leave empty
        auto makeData = [&](const V& shape, const V& inner, std::function<bool(const V&)> zero){
            std::vector<uint16_t> d(shape[0]*shape[1]*shape[2]);
            for (uint64_t z = 0; z < shape[2]; z++) for (uint64_t y = 0; y < shape[1]; y++) for (uint64_t x = 0; x < shape[0]; x++)
                d[x + y*shape[0] + z*shape[0]*shape[1]] = zero({x/inner[0], y/inner[1], z/inner[2]}) ? 0 : (uint16_t)(1 + srng() % 60000);
            return d;
        };
        // (sep: "." in v2 and "/" in v3 when not given)
        auto create = [&](const std::string& path, const V& shape, const V& chunks, const V& inner, const V& sub,
                          const char* order, const std::string& fill, const char* sep = nullptr){
            std::error_code ec; std::filesystem::remove_all(path, ec);
            zarr Z;
            Z.set_fileName(path);
            if (fmt == 3) Z.set_zarr_format(3);
            Z.set_cname("zstd"); Z.set_clevel(1); Z.set_order(order); Z.set_chunks(chunks);
            Z.set_dtype("<u2"); Z.set_shape(shape); Z.set_fill_value(fill);
            Z.set_dimension_separator(sep ? sep : fmt == 3 ? "/" : ".");
            if (!inner.empty()){ Z.set_shard(true); Z.set_chunk_shape(inner); }
            if (!sub.empty()) Z.set_subfolders(sub);
            Z.write_zarray();
        };
        auto write = [&](const std::string& path, std::vector<uint16_t>& d, const V& s, const V& e, bool crop, bool uuid){
            zarr Z(path);
            Z.set_chunkInfo(s, e);
            const V ws = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
            if (parallelWriteZarr(Z, d.data(), s, e, ws, 16, uuid, crop, true)) throw std::string("write: ") + Z.get_errString();
        };
        // read the whole array; empty if the read fails (the error goes in errOut)
        auto read = [&](const std::string& path, std::string* errOut = nullptr){
            zarr Z(path);
            const V shape = {Z.get_shape(0), Z.get_shape(1), Z.get_shape(2)};
            std::vector<uint16_t> d(shape[0]*shape[1]*shape[2], 0);
            Z.set_chunkInfo({0, 0, 0}, shape);
            if (parallelReadZarr(Z, d.data(), {0, 0, 0}, shape, shape, 16, true, false)){
                if (errOut) *errOut = Z.get_errString();
                d.clear();
            }
            return d;
        };
        // read the region [s, e); empty if the read fails
        auto readRegion = [&](const std::string& path, const V& s, const V& e){
            zarr Z(path);
            const V ws = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
            std::vector<uint16_t> d(ws[0]*ws[1]*ws[2], 0);
            Z.set_chunkInfo(s, e);
            if (parallelReadZarr(Z, d.data(), s, e, ws, 16, true, false)) d.clear();
            return d;
        };
        auto cut = [](const std::vector<uint16_t>& full, const V& shape, const V& s, const V& e){
            const V ws = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
            std::vector<uint16_t> out(ws[0]*ws[1]*ws[2]);
            for (uint64_t z = 0; z < ws[2]; z++) for (uint64_t y = 0; y < ws[1]; y++) for (uint64_t x = 0; x < ws[0]; x++)
                out[x + y*ws[0] + z*ws[0]*ws[1]] = full[(s[0]+x) + (s[1]+y)*shape[0] + (s[2]+z)*shape[0]*shape[1]];
            return out;
        };
        auto paste = [](std::vector<uint16_t>& full, const V& shape, const std::vector<uint16_t>& patch, const V& s, const V& e){
            const V ws = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
            for (uint64_t z = 0; z < ws[2]; z++) for (uint64_t y = 0; y < ws[1]; y++) for (uint64_t x = 0; x < ws[0]; x++)
                full[(s[0]+x) + (s[1]+y)*shape[0] + (s[2]+z)*shape[0]*shape[1]] = patch[x + y*ws[0] + z*ws[0]*ws[1]];
        };
        // shard files of an array (every file but the metadata)
        auto shardFiles = [](const std::string& path){
            std::vector<std::string> out;
            for (const auto& p : std::filesystem::recursive_directory_iterator(path))
                if (p.is_regular_file() && p.path().filename() != ".zarray" && p.path().filename() != "zarr.json")
                    out.push_back(p.path().string());
            return out;
        };
        auto readFile = [](const std::string& p){
            std::ifstream f(p, std::ios::binary);
            return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        };
        auto writeFile = [](const std::string& p, const std::vector<uint8_t>& b){
            std::ofstream(p, std::ios::binary | std::ios::trunc).write((const char*)b.data(), b.size());
        };
        // set a key of the sharding codec's configuration in the metadata
        auto setShardConfig = [&](const std::string& path, const std::string& key, const json& value){
            json meta;
            { std::ifstream f(path + "/" + metaName()); f >> meta; }
            meta["codecs"][0]["configuration"][key] = value;
            std::ofstream(path + "/" + metaName()) << meta.dump();
        };
        auto check = [&](const char* name, std::function<bool()> test){
            total++;
            bool ok = false;
            try { ok = test(); }
            catch (const std::string& e) { std::fprintf(stderr, "    exception: %s\n", e.c_str()); }
            catch (...) {}
            std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
            if (!ok) failures++;
        };
        const V shape = {70, 45, 33}, zero3 = {0, 0, 0};
        auto none = [](const V&){ return false; };

        for (const int f : {2, 3}) for (const char* order : {"F", "C"}){
            fmt = f;
            const std::string base = dir + "/rt_shard_" + order + (fmt == 3 ? "_v3" : "");
            const std::string tag = std::string(" (") + order + " order" + (fmt == 3 ? ", v3)" : ")");

            check(("shard crop writes: unaligned, across shards, at the edge, with and without temporary files" + tag).c_str(), [&](){
                bool ok = true;
                for (bool uuid : {true, false}){
                    const std::string p = base + "_crop.zarr";
                    create(p, shape, {32, 32, 20}, {16, 16, 10}, {}, order, "0");
                    std::vector<uint16_t> exp = makeData(shape, {16, 16, 10}, none);
                    write(p, exp, zero3, shape, false, uuid);
                    ok = ok && read(p) == exp;
                    // (the first region covers several inner chunks of a shard partly)
                    for (const auto& region : std::vector<std::pair<V, V>>{{{5, 7, 3}, {61, 40, 29}}, {{64, 32, 30}, {70, 45, 33}}, {{0, 0, 0}, {16, 16, 10}}}){
                        const V s = region.first, e = region.second;
                        std::vector<uint16_t> patch = makeData({e[0]-s[0], e[1]-s[1], e[2]-s[2]}, {1, 1, 1}, none);
                        write(p, patch, s, e, true, uuid);
                        paste(exp, shape, patch, s, e);
                        ok = ok && read(p) == exp;
                    }
                    // and no temporary files are left behind: only the metadata and the 3x2x2 shards
                    std::set<std::string> names, want = {metaName()};
                    for (const auto& f : std::filesystem::recursive_directory_iterator(p)){
                        if (!f.is_regular_file()) continue;
                        std::string name = f.path().string().substr(p.size() + 1);
                        std::replace(name.begin(), name.end(), '\\', '/');
                        names.insert(name);
                    }
                    for (int i = 0; i < 3; i++) for (int j = 0; j < 2; j++) for (int k = 0; k < 2; k++)
                        want.insert(shardKey(i, j, k));
                    ok = ok && names == want;
                }
                return ok;
            });

            check(("shard empty inner chunks: first of each shard, a whole shard" + tag).c_str(), [&](){
                const std::string p = base + "_sparse.zarr";
                create(p, shape, {32, 32, 20}, {16, 16, 10}, {}, order, "0");
                // inner chunk grid is 5x3x4: zero the first inner chunk of every shard,
                // every other chunk of the second shard row, and the whole shard (0, 1, 0)
                std::vector<uint16_t> exp = makeData(shape, {16, 16, 10}, [](const V& c){
                    return (c[0] % 2 == 0 && c[1] % 2 == 0 && c[2] % 2 == 0) || (c[1] == 1 && (c[0] + c[2]) % 2 == 1) ||
                           (c[0] < 2 && c[1] >= 2 && c[2] < 2);
                });
                write(p, exp, zero3, shape, false, true);
                return read(p) == exp;
            });

            check(("shard rewrite without temporary files, first inner chunks emptied" + tag).c_str(), [&](){
                const std::string p = base + "_rewrite.zarr";
                create(p, shape, {32, 32, 20}, {16, 16, 10}, {}, order, "0");
                std::vector<uint16_t> a = makeData(shape, {16, 16, 10}, none);
                write(p, a, zero3, shape, false, false);
                std::vector<uint16_t> b = makeData(shape, {16, 16, 10}, [](const V& c){ return c[0] % 2 == 0 && c[1] % 2 == 0 && c[2] % 2 == 0; });
                write(p, b, zero3, shape, false, false);
                return read(p) == b;
            });

            check(("shards in subfolders" + tag).c_str(), [&](){
                const std::string p = base + "_subf.zarr";
                // (Zarr v3 cannot describe subfolders)
                if (fmt == 3){
                    try { create(p, shape, {16, 16, 16}, {8, 8, 8}, {2, 2, 1}, order, "0"); return false; }
                    catch (const std::string& e){ return e.rfind("v3Unsupported:", 0) == 0 && !fileExists(p + "/zarr.json"); }
                }
                create(p, shape, {16, 16, 16}, {8, 8, 8}, {2, 2, 1}, order, "0");
                std::vector<uint16_t> exp = makeData(shape, {8, 8, 8}, none);
                write(p, exp, zero3, shape, false, true);
                std::vector<uint16_t> patch = makeData({30, 20, 10}, {1, 1, 1}, none);
                write(p, patch, {20, 10, 5}, {50, 30, 15}, true, true);
                paste(exp, shape, patch, {20, 10, 5}, {50, 30, 15});
                return read(p) == exp;
            });

            check(("shard shapes that are not a multiple of the inner chunk shape" + tag).c_str(), [&](){
                // a 24x20x15 shard of 16x16x10 inner chunks holds 2x2x2 whole inner chunks,
                // so it spans 32x32x20; these regions start in a different shard than
                // their coordinates divided by the shard shape would say
                const std::string p = base + "_nondiv.zarr";
                // (Zarr v3 needs whole inner chunks in a shard)
                if (fmt == 3){
                    try { create(p, shape, {24, 20, 15}, {16, 16, 10}, {}, order, "0"); return false; }
                    catch (const std::string& e){ return e.rfind("v3Unsupported:", 0) == 0 && !fileExists(p + "/zarr.json"); }
                }
                create(p, shape, {24, 20, 15}, {16, 16, 10}, {}, order, "0");
                std::vector<uint16_t> exp = makeData(shape, {16, 16, 10}, none);
                write(p, exp, zero3, shape, false, true);
                bool ok = read(p) == exp;
                for (const auto& region : std::vector<std::pair<V, V>>{{{50, 21, 16}, {60, 30, 19}}, {{40, 30, 25}, {70, 45, 33}}}){
                    const V s = region.first, e = region.second;
                    ok = ok && readRegion(p, s, e) == cut(exp, shape, s, e);
                    std::vector<uint16_t> patch = makeData({e[0]-s[0], e[1]-s[1], e[2]-s[2]}, {1, 1, 1}, none);
                    write(p, patch, s, e, true, true);
                    paste(exp, shape, patch, s, e);
                    ok = ok && read(p) == exp && readRegion(p, s, e) == patch;
                }
                return ok;
            });

            check(("writes into arrays whose folders are missing ('/' separator, subfolders)" + tag).c_str(), [&](){
                struct Layout { V chunks, inner, sub; const char* sep; };
                bool ok = true;
                for (const Layout& l : {Layout{{16, 16, 10}, {}, {}, "/"}, Layout{{32, 32, 20}, {16, 16, 10}, {}, "/"},
                                        Layout{{16, 16, 10}, {}, {2, 2, 1}, "."}, Layout{{32, 32, 20}, {16, 16, 10}, {2, 1, 2}, "/"}}){
                    if (fmt == 3 && !l.sub.empty()) continue;
                    const std::string p = base + "_nofolders.zarr";
                    // remove the folders write_zarray made, as if another program had made the array
                    auto removeFolders = [&](){
                        std::vector<std::filesystem::path> folders;
                        for (const auto& e : std::filesystem::directory_iterator(p)) if (e.is_directory()) folders.push_back(e.path());
                        for (const auto& f : folders) std::filesystem::remove_all(f);
                    };
                    create(p, shape, l.chunks, l.inner, l.sub, order, "0", l.sep);
                    removeFolders();
                    std::vector<uint16_t> exp = makeData(shape, {16, 16, 10}, none);
                    write(p, exp, zero3, shape, false, true);
                    ok = ok && read(p) == exp;
                    // and a crop write into an empty one
                    create(p, shape, l.chunks, l.inner, l.sub, order, "0", l.sep);
                    removeFolders();
                    std::vector<uint16_t> patch = makeData({30, 20, 10}, {1, 1, 1}, none);
                    write(p, patch, {20, 10, 5}, {50, 30, 15}, true, true);
                    exp.assign(exp.size(), 0);
                    paste(exp, shape, patch, {20, 10, 5}, {50, 30, 15});
                    ok = ok && read(p) == exp;
                }
                return ok;
            });

            check(("shard index at the start, and without a checksum" + tag).c_str(), [&](){
                const std::string p = base + "_sparse.zarr";   // written above, some inner chunks empty
                const std::vector<uint16_t> exp = read(p);
                const uint64_t n = 2*2*2, ib = n*16;            // 2x2x2 inner chunks per shard
                // move each index to the front of its shard (offsets shift by the index size)
                for (const std::string& f : shardFiles(p)){
                    const std::vector<uint8_t> b = readFile(f);
                    std::vector<uint64_t> idx(2*n);
                    std::memcpy(idx.data(), &b[b.size()-ib-4], ib);
                    for (uint64_t i = 0; i < n; i++) if (idx[2*i] != UINT64_MAX) idx[2*i] += ib + 4;
                    const uint32_t crc = crc32c((const uint8_t*)idx.data(), ib);
                    std::vector<uint8_t> out(ib + 4);
                    std::memcpy(out.data(), idx.data(), ib);
                    std::memcpy(&out[ib], &crc, 4);
                    out.insert(out.end(), b.begin(), b.end()-ib-4);
                    writeFile(f, out);
                }
                setShardConfig(p, "index_location", "start");
                bool ok = !exp.empty() && read(p) == exp;
                // and with no checksum after the index
                for (const std::string& f : shardFiles(p)){
                    std::vector<uint8_t> b = readFile(f);
                    std::vector<uint64_t> idx(2*n);
                    std::memcpy(idx.data(), b.data(), ib);
                    for (uint64_t i = 0; i < n; i++) if (idx[2*i] != UINT64_MAX) idx[2*i] -= 4;
                    std::memcpy(b.data(), idx.data(), ib);
                    b.erase(b.begin()+ib, b.begin()+ib+4);
                    writeFile(f, b);
                }
                setShardConfig(p, "index_codecs", json::array({{{"name", "bytes"}, {"configuration", {{"endian", "little"}}}}}));
                return ok && read(p) == exp;
            });

            check(("writes keep the array's index settings: at the start, without a checksum" + tag).c_str(), [&](){
                bool ok = true;
                for (int config = 0; config < 3; config++){
                    const bool atStart = config < 2, checksum = config != 1;
                    const std::string p = base + "_index.zarr";
                    create(p, shape, {32, 32, 20}, {16, 16, 10}, {}, order, "0");
                    if (atStart) setShardConfig(p, "index_location", "start");
                    json codecs = json::array({{{"name", "bytes"}, {"configuration", {{"endian", "little"}}}}});
                    if (checksum) codecs.push_back({{"name", "crc32c"}});
                    setShardConfig(p, "index_codecs", codecs);
                    // some empty inner chunks, then a crop write without temporary files
                    std::vector<uint16_t> exp = makeData(shape, {16, 16, 10}, [](const V& c){ return (c[0] + c[1] + c[2]) % 3 == 0; });
                    write(p, exp, zero3, shape, false, true);
                    ok = ok && read(p) == exp;
                    std::vector<uint16_t> patch = makeData({30, 20, 10}, {1, 1, 1}, none);
                    write(p, patch, {20, 10, 5}, {50, 30, 15}, true, false);
                    paste(exp, shape, patch, {20, 10, 5}, {50, 30, 15});
                    ok = ok && read(p) == exp;
                    // each shard has its index where the metadata says, with or without a
                    // checksum, and its inner chunks fill the rest of the file
                    const uint64_t n = 2*2*2, ib = n*16, total = ib + (checksum ? 4 : 0);
                    for (const std::string& f : shardFiles(p)){
                        const std::vector<uint8_t> b = readFile(f);
                        if (b.size() < total){ ok = false; continue; }
                        const uint64_t at = atStart ? 0 : b.size() - total;
                        std::vector<uint64_t> idx(2*n);
                        std::memcpy(idx.data(), &b[at], ib);
                        if (checksum){
                            uint32_t crc;
                            std::memcpy(&crc, &b[at + ib], 4);
                            ok = ok && crc == crc32c((const uint8_t*)idx.data(), ib);
                        }
                        uint64_t data = 0;
                        for (uint64_t i = 0; i < n; i++){
                            if (idx[2*i] == UINT64_MAX && idx[2*i+1] == UINT64_MAX) continue;
                            ok = ok && idx[2*i] >= (atStart ? total : 0) && idx[2*i] + idx[2*i+1] <= (atStart ? b.size() : b.size() - total);
                            data += idx[2*i+1];
                        }
                        ok = ok && data + total == b.size();
                    }
                }
                return ok;
            });

            check(("damaged shards are reported, not read" + tag).c_str(), [&](){
                const std::string p = base + "_damaged.zarr";
                create(p, shape, {32, 32, 20}, {16, 16, 10}, {}, order, "0");
                std::vector<uint16_t> d = makeData(shape, {16, 16, 10}, none);
                write(p, d, zero3, shape, false, true);
                const std::string f = p + "/" + shardKey(1, 0, 0);
                const std::vector<uint8_t> good = readFile(f);
                const uint64_t ib = 8*16;
                std::string e1, e2, e3;
                std::vector<uint8_t> b = good;
                b[b.size()-ib-4+3] ^= 0x40;                     // a flipped bit in the index
                writeFile(f, b);
                bool ok = read(p, &e1).empty() && e1.find("checksum") != std::string::npos;
                b = good;                                        // an entry past the end, with a valid checksum
                std::vector<uint64_t> idx(16);
                std::memcpy(idx.data(), &b[b.size()-ib-4], ib);
                idx[1] = 1ULL << 40;
                const uint32_t crc = crc32c((const uint8_t*)idx.data(), ib);
                std::memcpy(&b[b.size()-ib-4], idx.data(), ib);
                std::memcpy(&b[b.size()-4], &crc, 4);
                writeFile(f, b);
                ok = ok && read(p, &e2).empty() && e2.find("outside the file") != std::string::npos;
                writeFile(f, std::vector<uint8_t>(good.begin(), good.begin()+10));   // truncated
                ok = ok && read(p, &e3).empty() && e3.find("smaller than its index") != std::string::npos;
                writeFile(f, good);
                return ok && read(p) == d;
            });

            check(("chunks rewritten as all zeros read back as zeros, sharded or not" + tag).c_str(), [&](){
                bool ok = true;
                for (bool sharded : {false, true}){
                    const std::string p = base + (sharded ? "_zeros_shard.zarr" : "_zeros.zarr");
                    create(p, shape, sharded ? V{32, 32, 20} : V{16, 16, 10}, sharded ? V{16, 16, 10} : V{}, {}, order, "0");
                    std::vector<uint16_t> a = makeData(shape, {16, 16, 10}, none), z(a.size(), 0);
                    write(p, a, zero3, shape, false, true);
                    write(p, z, zero3, shape, false, true);
                    ok = ok && read(p) == z;
                    // and a crop that zeroes a region spanning whole chunks
                    write(p, a, zero3, shape, false, true);
                    std::vector<uint16_t> zp(48*32*20, 0);
                    write(p, zp, {0, 0, 0}, {48, 32, 20}, true, true);
                    paste(a, shape, zp, {0, 0, 0}, {48, 32, 20});
                    ok = ok && read(p) == a;
                }
                return ok;
            });

            check(("all-zero data in an array with fill_value 7 reads back as zeros" + tag).c_str(), [&](){
                const std::string p = base + "_fill7.zarr";
                create(p, shape, {16, 16, 10}, {}, {}, order, "7");
                std::vector<uint16_t> z(shape[0]*shape[1]*shape[2], 0);
                write(p, z, zero3, shape, false, true);
                return read(p) == z;
            });
        }
        std::error_code ec;
        for (const auto& p : std::filesystem::directory_iterator(dir))
            if (p.path().filename().string().rfind("rt_shard_", 0) == 0) std::filesystem::remove_all(p.path(), ec);
    }

    // Sharding does not apply to a 0-dimensional array: the write must fail cleanly
    {
        total++;
        const std::string path = dir + "/rt_0d_shard.zarr";
        std::error_code ec; std::filesystem::remove_all(path, ec);
        bool ok = false;
        try {
            zarr Zw;
            Zw.set_fileName(path); Zw.set_shape({}); Zw.set_chunks({}); Zw.set_dtype("<u2");
            Zw.set_shard(true); Zw.set_chunk_shape({});
            Zw.write_zarray();
            Zw.set_chunkInfo({}, {});
            uint16_t v = 7;
            ok = parallelWriteZarr(Zw, &v, {}, {}, {}, 16, false, false, false) != 0 &&
                 Zw.get_errString().find("0-dimensional") != std::string::npos;
        } catch (...) { ok = false; }
        std::filesystem::remove_all(path, ec);
        std::printf("%s  0-D sharded write rejected\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // Zarr v3 metadata and conversion: the zarr.json of new arrays; v2 arrays cpp-zarr
    // wrote, converted to v3 (only the metadata changes, and the attributes move into
    // zarr.json) and written again; what cannot be converted or written as v3; a v2 write
    // over a v3 array is refused, and a v3 one over a v2 array replaces its metadata
    {
        typedef std::vector<uint64_t> V;
        auto check = [&](const char* name, std::function<bool()> test){
            total++;
            bool ok = false;
            try { ok = test(); }
            catch (const std::string& e) { std::fprintf(stderr, "    exception: %s\n", e.c_str()); }
            catch (const std::exception& e) { std::fprintf(stderr, "    exception: %s\n", e.what()); }
            std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
            if (!ok) failures++;
        };
        auto readJson = [](const std::string& p){ std::ifstream f(p); return json::parse(f); };
        // every file of an array but its metadata, with its contents
        auto chunkFiles = [](const std::string& p){
            std::vector<std::pair<std::string, std::string>> files;
            for (const auto& f : std::filesystem::recursive_directory_iterator(p)){
                const std::string name = f.path().filename().string();
                if (!f.is_regular_file() || name == ".zarray" || name == "zarr.json" || name == ".zattrs") continue;
                std::ifstream in(f.path().string(), std::ios::binary);
                files.push_back({f.path().string(), std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())});
            }
            std::sort(files.begin(), files.end());
            return files;
        };
        struct Made { std::string path; V shape; std::vector<uint8_t> data; uint64_t bytes; };
        // an array with random data (F order); sharded when inner is given. Over what is
        // at its path, unless fresh.
        auto make = [&](const std::string& name, int fmt, const V& shape, const V& chunks, const V& inner, const char* order,
                        const char* comp, const char* sep, const char* dtype, const std::string& fill = "0", bool fresh = true){
            Made m{dir + "/rt_v3_" + name + ".zarr", shape, {}, dtypeInfo(dtype).bytes};
            std::error_code ec;
            if (fresh) std::filesystem::remove_all(m.path, ec);
            zarr Z;
            Z.set_fileName(m.path);
            if (fmt == 3) Z.set_zarr_format(3);
            Z.set_cname(comp); Z.set_order(order); Z.set_chunks(chunks); Z.set_dimension_separator(sep);
            Z.set_dtype(dtype); Z.set_shape(shape); Z.set_fill_value(fill);
            if (!inner.empty()){ Z.set_shard(true); Z.set_chunk_shape(inner); }
            Z.write_zarray();
            uint64_t count = 1;
            for (uint64_t v : shape) count *= v;
            m.data.resize(count * m.bytes);
            for (auto& b : m.data) b = (uint8_t)byteDist(rng);
            const V zeros(shape.size(), 0);
            Z.set_chunkInfo(zeros, shape);
            if (parallelWriteZarr(Z, m.data.data(), zeros, shape, shape, m.bytes * 8, true, false, false))
                throw std::string("write: ") + Z.get_errString();
            return m;
        };
        auto readsBack = [&](const Made& m){
            zarr Z(m.path);
            const V zeros(m.shape.size(), 0);
            void* d = parallelReadZarrWriteWrapper(Z, false, zeros, m.shape);
            const bool same = d && !std::memcmp(d, m.data.data(), m.data.size());
            free(d);
            return same;
        };

        check("Zarr v3 metadata of new arrays (C order, '/' keys by default; F order, shards, gzip, fill values)", [&](){
            zarr D;
            D.set_zarr_format(3);
            bool ok = D.get_order() == "C" && D.get_dimension_separator() == "/" && D.get_zarr_format() == 3;
            // (an array set to v3 but not written yet has v2-style metadata in memory)
            ok = ok && D.chunkKey("0.0.0") == "0.0.0" && !D.get_chunkChecksum() && D.get_chunkAxisOrder().size() == 3;
            try { D.set_zarr_format(4); ok = false; } catch (const std::string& e){ ok = ok && e.rfind("zarrFormatUnsupported:", 0) == 0; }

            Made a = make("meta_default", 3, {20, 10, 6}, {8, 8, 6}, {}, "C", "zstd", "/", "<u2");
            json m = readJson(a.path + "/zarr.json");
            ok = ok && m.at("zarr_format") == 3 && m.at("node_type") == "array" && m.at("shape") == json({20, 10, 6}) &&
                 m.at("data_type") == "uint16" && m.at("chunk_grid") == json({{"name", "regular"}, {"configuration", {{"chunk_shape", {8, 8, 6}}}}}) &&
                 m.at("chunk_key_encoding") == json({{"name", "default"}, {"configuration", {{"separator", "/"}}}}) &&
                 m.at("fill_value") == 0 && m.at("attributes") == json::object() &&
                 m.at("codecs") == json::parse(R"([{"name": "bytes", "configuration": {"endian": "little"}},
                    {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 5, "shuffle": "shuffle", "typesize": 2, "blocksize": 0}}])") &&
                 fileExists(a.path + "/c/2/1/0") && !fileExists(a.path + "/.zarray") && readsBack(a);

            Made b = make("meta_sharded_f", 3, {20, 10, 6}, {16, 8, 6}, {8, 4, 3}, "F", "gzip", ".", "<f4", "NaN");
            m = readJson(b.path + "/zarr.json");
            ok = ok && m.at("data_type") == "float32" && m.at("fill_value") == "NaN" &&
                 m.at("chunk_key_encoding") == json({{"name", "default"}, {"configuration", {{"separator", "."}}}}) &&
                 m.at("codecs") == json::parse(R"([{"name": "sharding_indexed", "configuration": {"chunk_shape": [8, 4, 3],
                    "codecs": [{"name": "transpose", "configuration": {"order": [2, 1, 0]}}, {"name": "bytes", "configuration": {"endian": "little"}},
                               {"name": "gzip", "configuration": {"level": 5}}],
                    "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                    "index_location": "end"}}])") &&
                 fileExists(b.path + "/c.1.1.0") && readsBack(b);

            // 1-byte types have no byte order, uncompressed chunks no compressor; a 0-D
            // array's one chunk is "c"
            Made c = make("meta_int8", 3, {5, 4}, {4, 4}, {}, "C", "none", "/", "<i1", "-3");
            m = readJson(c.path + "/zarr.json");
            ok = ok && m.at("data_type") == "int8" && m.at("fill_value") == -3 && m.at("codecs") == json::parse(R"([{"name": "bytes"}])") && readsBack(c);
            Made d = make("meta_0d", 3, {}, {}, {}, "C", "lz4", "/", "<f8", "1.5");
            m = readJson(d.path + "/zarr.json");
            ok = ok && m.at("shape") == json::array() && m.at("fill_value") == 1.5 && fileExists(d.path + "/c") && readsBack(d);
            for (const Made* x : {&a, &b, &c, &d}){ std::error_code ec; std::filesystem::remove_all(x->path, ec); }
            return ok;
        });

        check("metadata files end their lines with LF alone on every platform (.zarray, zarr.json, a converted array's zarr.json)", [&](){
            // (written in text mode, Windows would end them with CRLF; read here as bytes)
            auto lfOnly = [](const std::string& p){
                std::ifstream f(p, std::ios::binary);
                const std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                const bool ok = !s.empty() && s.find('\r') == std::string::npos && s.back() == '\n';
                if (!ok) std::fprintf(stderr, "    %s: %zu bytes, %s\n", p.c_str(), s.size(), s.find('\r') == std::string::npos ? "no CR" : "a CR");
                return ok;
            };
            Made a = make("lf_v2", 2, {20, 10, 6}, {8, 8, 6}, {}, "F", "zstd", ".", "<u2");
            Made b = make("lf_v3", 3, {20, 10, 6}, {16, 8, 6}, {8, 4, 3}, "C", "zstd", "/", "<f4");
            bool ok = lfOnly(a.path + "/.zarray") && lfOnly(b.path + "/zarr.json");
            zarr(a.path).convert_to_v3();
            ok = ok && lfOnly(a.path + "/zarr.json") && !fileExists(a.path + "/.zarray") && readsBack(a);
            for (const Made* x : {&a, &b}){ std::error_code ec; std::filesystem::remove_all(x->path, ec); }
            return ok;
        });

        check("blosc's shuffle and block size as a Zarr v3 array's codec gives them, byte shuffle and blosc's own blocks in v2 arrays", [&](){
            // (each case: the format, compressor settings, data type, chunk or shard shape and inner
            // chunk shape, and what every chunk's blosc header must say: its shuffle flags and block size)
            struct Case { const char* name; int fmt; uint64_t clevel, shuffle, blocksize; const char* dtype; V chunks, inner;
                          uint8_t flags; uint32_t expect; };
            const Case cases[] = {
                // a block size asked for, used as it is
                {"zstd_4k", 3, 1, 1, 4096, "<u2", {64, 32, 16}, {}, 0x1, 4096},
                // bit shuffle and blocks of 2 KiB, in a shard's inner chunks
                {"bit_2k_sh", 3, 5, 2, 2048, "<u2", {32, 32, 16}, {16, 16, 16}, 0x4, 2048},
                // no shuffle, and a block size blosc rounds down to whole 4-byte values
                {"none_1001", 3, 1, 0, 1001, "<f4", {16, 16, 16}, {}, 0x0, 1000},
                // a block bigger than the chunk: the chunk
                {"zstd_1m", 3, 1, 1, 1 << 20, "<u2", {64, 32, 16}, {}, 0x1, 65536},
                // none asked for: blosc's own (32 KiB for zstd at level 1)
                {"zstd_auto", 3, 1, 1, 0, "<u2", {64, 32, 16}, {}, 0x1, 32768},
                // v2: the .zarray's shuffle and block size are not used
                {"v2", 2, 1, 0, 4096, "<u2", {64, 32, 16}, {}, 0x1, 32768},
            };
            bool ok = true;
            for (const Case& c : cases){
                const bool sharded = !c.inner.empty();
                const V shape = {100, 70, 40}, zeros(3, 0);
                const std::string p = dir + "/rt_blosc_" + c.name + ".zarr";
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
                {
                    zarr Z(p, c.chunks, c.blocksize, c.clevel, "zstd", "blosc", c.shuffle, c.fmt == 3 ? "/" : ".", c.dtype, "0", {}, "C",
                           shape, 2, zeros, sharded, sharded ? c.inner : V(3, 1));
                    if (c.fmt == 3) Z.set_zarr_format(3);
                    Z.set_order("C");
                    Z.write_zarray();
                }
                // data that compresses (blosc would store noise as it is), with no all-zero chunk
                const uint64_t bytes = dtypeInfo(c.dtype).bytes, count = shape[0]*shape[1]*shape[2];
                Made m{p, shape, std::vector<uint8_t>(count*bytes), bytes};
                for (uint64_t i = 0; i < count; i++){
                    if (bytes == 2){ const uint16_t v = (uint16_t)(1 + (i/5) % 997); std::memcpy(&m.data[2*i], &v, 2); }
                    else{ const float v = 0.25f*(float)(1 + i % 1000); std::memcpy(&m.data[4*i], &v, 4); }
                }
                // (written through the metadata on disk, as every writer reads it)
                zarr W(p);
                W.set_chunkInfo(zeros, shape);
                if (parallelWriteZarr(W, m.data.data(), zeros, shape, shape, bytes*8, true, false, false))
                    throw std::string("write: ") + W.get_errString();
                uint64_t seen = 0;
                for (const auto& f : chunkFiles(p)){
                    std::vector<uint64_t> starts;
                    if (sharded){
                        // (inner chunks through the shard's index at its end: offset, size, then a CRC32C)
                        uint64_t per = 1;
                        for (uint64_t d = 0; d < 3; d++) per *= c.chunks[d]/c.inner[d];
                        const std::string& s = f.second;
                        if (s.size() < 16*per + 4) return false;
                        for (uint64_t i = 0; i < per; i++){
                            uint64_t off;
                            std::memcpy(&off, s.data() + s.size() - (16*per + 4) + 16*i, 8);
                            if (off != ~uint64_t(0)) starts.push_back(off);
                        }
                    }
                    else starts.push_back(0);
                    for (const uint64_t at : starts){
                        if (f.second.size() < at + 16) return false;
                        const uint8_t* h = reinterpret_cast<const uint8_t*>(f.second.data()) + at;
                        uint32_t bs;
                        std::memcpy(&bs, h + 8, 4);
                        const bool good = h[3] == bytes && (h[2] & 0x5) == c.flags && !(h[2] & 0x2) && bs == c.expect;
                        if (!good) std::fprintf(stderr, "    %s %s: flags 0x%02x, type size %u, block size %u\n", c.name, f.first.c_str(), h[2], h[3], bs);
                        ok = ok && good;
                        seen++;
                    }
                }
                ok = ok && seen > 0 && readsBack(m);
                std::filesystem::remove_all(p, ec);
            }
            return ok;
        });

        check("shard and inner chunk shapes set before the shape (as the MATLAB and Python writers do) keep every axis", [&](){
            bool ok = true;
            for (const int fmt : {2, 3}) for (const V& shape : {V{8, 12, 16, 20}, V{6, 8, 10, 12, 14}}){
                const uint64_t n = shape.size();
                V shards(n), inner(n);
                for (uint64_t d = 0; d < n; d++){ inner[d] = 2 + d; shards[d] = 2*inner[d]; }
                const std::string p = dir + "/rt_v3_axes.zarr";
                std::error_code ec; std::filesystem::remove_all(p, ec);
                zarr Z;
                Z.set_fileName(p);
                if (fmt == 3) Z.set_zarr_format(3);
                Z.set_chunks(shards); Z.set_shard(true); Z.set_chunk_shape(inner);
                Z.set_shape(shape); Z.set_dtype("<u2");
                Z.write_zarray();
                const json m = readJson(p + (fmt == 3 ? "/zarr.json" : "/.zarray"));
                const json gotShards = fmt == 3 ? m.at("chunk_grid").at("configuration").at("chunk_shape") : m.at("chunks");
                ok = ok && gotShards == json(shards) && m.at("codecs").at(0).at("configuration").at("chunk_shape") == json(inner);
                // and the data round trips
                uint64_t count = 1;
                for (uint64_t v : shape) count *= v;
                Made a{p, shape, std::vector<uint8_t>(count*2), 2};
                for (auto& b : a.data) b = (uint8_t)byteDist(rng);
                const V zeros(n, 0);
                Z.set_chunkInfo(zeros, shape);
                ok = ok && parallelWriteZarr(Z, a.data.data(), zeros, shape, shape, 16, true, false, false) == 0 && readsBack(a);
                std::filesystem::remove_all(p, ec);
            }
            return ok;
        });

        check("v2 arrays converted to Zarr v3 keep their chunk files, read the same and can be written", [&](){
            struct Conv { const char* name; V shape, chunks, inner; const char* order; const char* comp; const char* sep; const char* dtype; const char* fill; };
            const Conv convs[] = {
                {"f_dot_lz4", {30, 20, 7}, {16, 8, 4}, {}, "F", "lz4", ".", "<u2", "0"},
                {"c_slash_zstd", {30, 20, 7}, {16, 8, 4}, {}, "C", "zstd", "/", "<i4", "7"},
                {"f_gzip", {30, 20, 7}, {16, 8, 4}, {}, "F", "gzip", ".", "<f8", "0"},
                {"c_none", {30, 20, 7}, {16, 8, 4}, {}, "C", "none", ".", "<u1", "0"},
                {"sharded_f", {30, 20, 7}, {16, 8, 4}, {8, 4, 2}, "F", "zstd", ".", "<u2", "0"},
                {"sharded_c_slash", {30, 20, 7}, {32, 16, 8}, {16, 8, 4}, "C", "lz4", "/", "<f4", "0"},
                {"1d", {1000}, {128}, {}, "F", "zstd", ".", "<u8", "0"},
                {"4d", {5, 6, 7, 8}, {2, 4, 4, 3}, {}, "F", "zlib", ".", "<i2", "0"},
                {"0d", {}, {}, {}, "F", "lz4", ".", "<f4", "0"},
            };
            bool ok = true;
            for (const Conv& c : convs){
                Made m = make(std::string("conv_") + c.name, 2, c.shape, c.chunks, c.inner, c.order, c.comp, c.sep, c.dtype, c.fill);
                std::ofstream(m.path + "/.zattrs") << R"({"units": "um", "n": 3})";
                const auto before = chunkFiles(m.path);
                zarr Z(m.path);
                Z.convert_to_v3();
                const json meta = readJson(m.path + "/zarr.json");
                bool good = Z.get_zarr_format() == 3 && !fileExists(m.path + "/.zarray") && !fileExists(m.path + "/.zattrs") &&
                            meta.at("attributes") == json({{"units", "um"}, {"n", 3}}) && meta.at("chunk_key_encoding").at("name") == "v2" &&
                            chunkFiles(m.path) == before && zarr(m.path).get_zarr_format() == 3 && readsBack(m);
                // and written again (a region, in its v2-named chunk files)
                const uint64_t n = c.shape.size();
                if (good && n){
                    V s(n), e(n), ws(n);
                    uint64_t pc = 1;
                    for (uint64_t d = 0; d < n; d++){ s[d] = c.shape[d] / 3; e[d] = c.shape[d] - c.shape[d] / 4; ws[d] = e[d] - s[d]; pc *= ws[d]; }
                    std::vector<uint8_t> patch(pc * m.bytes);
                    for (auto& b : patch) b = (uint8_t)byteDist(rng);
                    for (uint64_t i = 0; i < pc; i++){
                        uint64_t r = i, off = 0, stride = 1;
                        for (uint64_t d = 0; d < n; d++){ off += (s[d] + r % ws[d]) * stride; r /= ws[d]; stride *= c.shape[d]; }
                        std::memcpy(&m.data[off * m.bytes], &patch[i * m.bytes], m.bytes);
                    }
                    zarr W(m.path);
                    W.set_chunkInfo(s, e);
                    good = parallelWriteZarr(W, patch.data(), s, e, ws, m.bytes * 8, true, true, false) == 0 && readsBack(m) &&
                           chunkFiles(m.path).size() == before.size();
                }
                if (!good) std::fprintf(stderr, "    conversion %s failed\n", c.name);
                ok = ok && good;
                std::error_code ec; std::filesystem::remove_all(m.path, ec);
            }
            return ok;
        });

        check("conversion keeps negative zstd levels and removes an empty .zattrs; rewritten metadata takes a new order", [&](){
            // a v2 array with numcodecs Zstd at level -3 (as zarr-python writes it)
            const std::string p = dir + "/rt_v3_zstd_negative.zarr";
            std::error_code ec; std::filesystem::remove_all(p, ec);
            std::filesystem::create_directories(p);
            std::ofstream(p + "/.zarray") << R"({"chunks": [8, 8, 8], "compressor": {"id": "zstd", "level": -3, "checksum": false},
                "dimension_separator": ".", "dtype": "<u2", "fill_value": 0, "filters": null, "order": "C", "shape": [20, 10, 6],
                "zarr_format": 2})";
            std::ofstream(p + "/.zattrs") << "{}";
            Made m{p, {20, 10, 6}, std::vector<uint8_t>(20*10*6*2), 2};
            for (auto& b : m.data) b = (uint8_t)byteDist(rng);
            zarr W(p);
            W.set_chunkInfo({0, 0, 0}, m.shape);
            bool ok = parallelWriteZarr(W, m.data.data(), {0, 0, 0}, m.shape, m.shape, 16, true, false, false) == 0;
            zarr(p).convert_to_v3();
            json meta = readJson(p + "/zarr.json");
            ok = ok && meta.at("codecs").back() == json({{"name", "zstd"}, {"configuration", {{"level", -3}, {"checksum", false}}}}) &&
                 !fileExists(p + "/.zattrs") && !fileExists(p + "/.zarray") && readsBack(m);
            std::filesystem::remove_all(p, ec);
            // an F-order v3 array whose metadata is rewritten in C order (as a full
            // rewrite from MATLAB with 'order', 'C' does): no transpose
            Made f = make("rewrite_order", 3, {20, 10, 6}, {8, 8, 6}, {}, "F", "lz4", "/", "<u2");
            ok = ok && readJson(f.path + "/zarr.json").dump().find("transpose") != std::string::npos;
            zarr R(f.path);
            R.set_order("C");
            R.write_zarray();
            ok = ok && readJson(f.path + "/zarr.json").dump().find("transpose") == std::string::npos && R.get_chunkAxisOrder() == V({0, 1, 2});
            std::filesystem::remove_all(f.path, ec);
            return ok;
        });

        check("what Zarr v3 cannot describe is refused, and changes nothing", [&](){
            bool ok = true;
            // conversion: subfolders, shard shapes that are not a multiple of the inner
            // chunk shape, and an array that is already v3
            for (int k = 0; k < 2; k++){
                const std::string p = dir + "/rt_v3_refused.zarr";
                std::error_code ec; std::filesystem::remove_all(p, ec);
                zarr Z;
                Z.set_fileName(p); Z.set_shape({30, 20, 7}); Z.set_chunks({16, 8, 4});
                if (k == 0) Z.set_subfolders({2, 1, 1});
                else { Z.set_shard(true); Z.set_chunk_shape({6, 8, 4}); }
                Z.write_zarray();
                const std::string meta = readJson(p + "/.zarray").dump();
                zarr R(p);
                try { R.convert_to_v3(); ok = false; }
                catch (const std::string& e){ ok = ok && e.rfind("v3Unsupported:", 0) == 0; }
                ok = ok && readJson(p + "/.zarray").dump() == meta && !fileExists(p + "/zarr.json");
                // nor written as v3 from the start
                std::filesystem::remove_all(p, ec);
                Z.set_zarr_format(3);
                try { Z.write_zarray(); ok = false; }
                catch (const std::string& e){ ok = ok && e.rfind("v3Unsupported:", 0) == 0; }
                ok = ok && !fileExists(p + "/zarr.json");
                std::filesystem::remove_all(p, ec);
            }
            Made v3 = make("refused_v3", 3, {10, 7, 5}, {4, 4, 5}, {}, "C", "lz4", "/", "<u2");
            zarr Z3(v3.path);
            try { Z3.convert_to_v3(); ok = false; }
            catch (const std::string& e){ ok = ok && e.rfind("v3Unsupported:", 0) == 0; }
            // an unknown compressor
            zarr B;
            B.set_fileName(dir + "/rt_v3_badcname.zarr"); B.set_zarr_format(3); B.set_cname("snappy"); B.set_shape({4, 4, 4});
            try { B.write_zarray(); ok = false; }
            catch (const std::string& e){ ok = ok && e == "unsupportedCompressor"; }
            // a v2 write over a v3 array is refused before anything changes
            const auto before = chunkFiles(v3.path);
            const std::string meta = readJson(v3.path + "/zarr.json").dump();
            zarr N;
            N.set_fileName(v3.path); N.set_shape({10, 7, 5});
            try { N.write_zarray(); ok = false; }
            catch (const std::string& e){ ok = ok && e.rfind("zarrV3NotWritable:", 0) == 0; }
            ok = ok && chunkFiles(v3.path) == before && readJson(v3.path + "/zarr.json").dump() == meta && !fileExists(v3.path + "/.zarray") &&
                 readsBack(v3);
            std::error_code ec; std::filesystem::remove_all(v3.path, ec);
            return ok;
        });

#ifndef _WIN32
        // Metadata that cannot be written whole is an error and leaves the array's metadata as it was: in a
        // child process whose files may not grow past 64 bytes (the temporary file opens, and its write
        // fails, as on a full disk), write_zarray throws, the .zarray or zarr.json still holds what it
        // held, and no temporary file is left. (1.8.1 moved the cut-off temporary file onto a .zarray.)
        check("metadata that cannot be written whole is an error and leaves the metadata as it was", [&](){
            bool ok = true;
            for (int fmt : {2, 3}){
                const std::string p = dir + "/rt_meta_full_v" + std::to_string(fmt) + ".zarr";
                const std::string file = p + (fmt == 2 ? "/.zarray" : "/zarr.json");
                std::error_code ec; std::filesystem::remove_all(p, ec);
                zarr Z;
                Z.set_fileName(p);
                if (fmt == 3) Z.set_zarr_format(3);
                Z.set_shape({30, 20, 7}); Z.set_chunks({16, 8, 4});
                Z.write_zarray();
                const std::string before = readJson(file).dump();
                std::fflush(stdout);
                std::fflush(stderr);
                const pid_t pid = fork();
                if (pid == 0){
                    int code = 9;
                    try {
                        alarm(60);
                        signal(SIGXFSZ, SIG_IGN);
                        struct rlimit rl;
                        getrlimit(RLIMIT_FSIZE, &rl);
                        rl.rlim_cur = 64;
                        if (setrlimit(RLIMIT_FSIZE, &rl) != 0) _exit(8);
                        zarr W(p);
                        W.set_shape({60, 20, 7});
                        try { W.write_zarray(); code = 3; }
                        catch (const std::string& e){ code = e.rfind("cannotOpenZarray:", 0) == 0 ? 0 : 4; }
                    } catch (...) { code = 7; }
                    _exit(code);
                }
                int status = 0;
                const bool child = pid > 0 && waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
                size_t files = 0;
                for (const auto& e : std::filesystem::directory_iterator(p, ec)) files += e.is_regular_file();
                std::string after;
                try { after = readJson(file).dump(); } catch (...) { after = "(not JSON)"; }
                const bool good = child && after == before && files == 1;
                if (!good) std::fprintf(stderr, "    v%d: child's status %d, %zu files, metadata %s\n", fmt, status, files,
                                        after == before ? "as before" : "changed");
                ok = ok && good;
                std::filesystem::remove_all(p, ec);
            }
            return ok;
        });
#endif

        // An all-zero chunk of a sparse write is stored as no file, and the file its chunk has is removed. A
        // file that cannot be removed is an error (through 1.8.2 the write returned with none, and the array
        // went on reading as its old elements where zeros had been written). Two such files: a folder that is
        // not empty in the chunk file's place, which no platform's remove takes away, and which fails a write
        // of other elements too (its file cannot be moved into place); and, where a folder's permissions
        // decide it (not on Windows, and not for root, whom they do not stop), a chunk file in a folder that
        // may not be written to. The writes are of whole chunks, so that nothing of a chunk is read first: the
        // remove is the one call that fails. A chunk that has no file is no error, as before.
        check("an all-zero chunk whose file cannot be removed is an error, and the file is left as it was", [&](){
            bool ok = true;
            const V shape = {32, 16, 16}, chunks = {16, 16, 16}, zeros = {0, 0, 0};
            const std::vector<uint16_t> none(32*16*16, 0);
            auto writeAll = [&](const std::string& p, const void* d, bool uuid, bool sparse, std::string& err){
                zarr W(p);
                W.set_chunkInfo(zeros, shape);
                const bool failed = parallelWriteZarr(W, const_cast<void*>(d), zeros, shape, shape, 16, uuid, false, sparse) != 0;
                err = failed ? W.get_errString() : std::string();
                return !failed;
            };
            auto readAll = [&](const std::string& p){
                zarr R(p);
                uint16_t* d = (uint16_t*)parallelReadZarrWriteWrapper(R, false, zeros, shape);
                std::vector<uint16_t> got(d ? d : none.data(), (d ? d : none.data()) + none.size());
                if (!d) got.assign(none.size(), 0xFFFF);
                free(d);
                return got;
            };
            for (int fmt : {2, 3}){
                std::string err;
                std::error_code ec;
                // (v2 with '.' keys: the chunk files 0.0.0 and 1.0.0 in the array's folder; v3 with '/': c/0/0/0 and c/1/0/0)
                Made a = make(std::string("zero_in_the_way_v") + std::to_string(fmt), fmt, shape, chunks, {}, "F", "lz4", fmt == 2 ? "." : "/", "<u2");
                auto files = chunkFiles(a.path);
                bool good = files.size() == 2;
                if (good){
                    // a folder that is not empty where the first chunk's file goes
                    const std::string first = files[0].first;
                    std::filesystem::remove(first, ec);
                    std::filesystem::create_directories(first + "/kept", ec);
                    good = !writeAll(a.path, none.data(), true, true, err) && err.find("Cannot remove the chunk file") != std::string::npos &&
                           std::filesystem::is_directory(first + "/kept");
                    if (!good) std::fprintf(stderr, "    v%d, a folder in the way: the write of zeros %s\n", fmt,
                                            err.empty() ? "returned no error" : err.c_str());
                    // (a write of other elements fails there too, with or without a temporary file)
                    for (bool uuid : {true, false}){
                        const bool failed = !writeAll(a.path, a.data.data(), uuid, false, err);
                        if (!failed) std::fprintf(stderr, "    v%d, a folder in the way: a write of other elements (temporary file %d) returned no error\n", fmt, (int)uuid);
                        good = good && failed;
                    }
                    // with the folder gone the zeros are written: no chunk file is left, and none is no error
                    std::filesystem::remove_all(first, ec);
                    err.clear();
                    good = good && writeAll(a.path, none.data(), true, true, err) && chunkFiles(a.path).empty() &&
                           writeAll(a.path, none.data(), true, true, err) && readAll(a.path) == none;
                    if (!err.empty()) std::fprintf(stderr, "    v%d, the folder gone: %s\n", fmt, err.c_str());
                }
                ok = ok && good;
                std::filesystem::remove_all(a.path, ec);
#ifndef _WIN32
                if (geteuid() != 0){
                    // the chunk files in a folder that may not be written to ('.' keys: both in the array's folder)
                    Made b = make(std::string("zero_kept_v") + std::to_string(fmt), fmt, shape, chunks, {}, "F", "lz4", ".", "<u2");
                    files = chunkFiles(b.path);
                    const auto perms = std::filesystem::status(b.path).permissions();
                    std::filesystem::permissions(b.path, std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec);
                    // (where permissions are not kept, as on some network storage, there is nothing to check)
                    const bool kept = !std::ofstream(b.path + "/probe").is_open();
                    if (kept){
                        good = files.size() == 2 && !writeAll(b.path, none.data(), true, true, err) &&
                               err.find("Cannot remove the chunk file") != std::string::npos;
                        if (!good) std::fprintf(stderr, "    v%d, a folder that may not be written to: the write of zeros %s\n", fmt,
                                                err.empty() ? "returned no error" : err.c_str());
                    }
                    std::filesystem::permissions(b.path, perms);
                    std::filesystem::remove(b.path + "/probe", ec);
                    if (kept){
                        // the files are as they were, and the array reads as it did
                        const bool same = chunkFiles(b.path) == files && readsBack(b);
                        if (!same) std::fprintf(stderr, "    v%d, a folder that may not be written to: the chunk files changed\n", fmt);
                        good = good && same && writeAll(b.path, none.data(), true, true, err) && chunkFiles(b.path).empty();
                    }
                    else std::printf("    (v%d: this storage does not keep a folder's permissions: that part is left out)\n", fmt);
                    ok = ok && good;
                    std::filesystem::remove_all(b.path, ec);
                }
#endif
            }
            return ok;
        });

        check("a Zarr v3 array written over a v2 one replaces its .zarray, keeping its attributes", [&](){
            Made v2 = make("over_v2", 2, {10, 7, 5}, {4, 4, 5}, {}, "F", "lz4", ".", "<u2");
            std::ofstream(v2.path + "/.zattrs") << R"({"a": [1, 2]})";
            Made v3 = make("over_v2", 3, {10, 7, 5}, {4, 4, 5}, {}, "C", "zstd", "/", "<u2", "0", false);
            (void)v2;
            const json m = readJson(v3.path + "/zarr.json");
            bool ok = !fileExists(v3.path + "/.zarray") && !fileExists(v3.path + "/.zattrs") && m.at("attributes") == json({{"a", {1, 2}}}) &&
                      readsBack(v3);
            // and rewritten as v3 again, it keeps them
            Made again = make("over_v2", 3, {10, 7, 5}, {4, 4, 5}, {}, "F", "gzip", ".", "<u2", "0", false);
            ok = ok && readJson(again.path + "/zarr.json").at("attributes") == json({{"a", {1, 2}}}) && readsBack(again);
            std::error_code ec; std::filesystem::remove_all(v3.path, ec);
            return ok;
        });

        // A v2 array's .zarray that cannot be removed once a v3 zarr.json is written beside it is an error
        // (cannotOpenZarray:), and is left as it was, with the zarr.json just written removed again: through
        // 1.8.2 it stayed with no error beside the zarr.json, and as the file read first the array went on being
        // opened as the v2 array it was. Here a folder that is not empty is in the .zarray's place, which no
        // remove takes away (for root either), and which counts as there, as anything at that path does. (On
        // Windows also tests/winhandles.cpp: a read-only .zarray, and one held open by a handle that shares
        // nothing.)
        check("a .zarray that cannot be removed when a v3 zarr.json replaces it is an error, and is left as it was", [&](){
            const std::string p = dir + "/rt_zarray_kept.zarr";
            std::error_code ec; std::filesystem::remove_all(p, ec);
            std::filesystem::create_directories(p + "/.zarray/kept", ec);
            zarr Z;
            Z.set_fileName(p);
            Z.set_zarr_format(3);
            Z.set_shape({30, 20, 7}); Z.set_chunks({16, 8, 4});
            std::string err;
            try { Z.write_zarray(); }
            catch (const std::string& e){ err = e; }
            const bool left = std::filesystem::exists(p + "/zarr.json", ec);
            const bool ok = err.rfind("cannotOpenZarray:", 0) == 0 && err.find(".zarray") != std::string::npos &&
                            std::filesystem::is_directory(p + "/.zarray/kept") && !left;
            if (!ok) std::fprintf(stderr, "    write_zarray: %s%s\n", err.empty() ? "returned no error" : err.c_str(),
                                  left ? "; a zarr.json is left beside the .zarray" : "");
            std::filesystem::remove_all(p, ec);
            return ok;
        });

#ifndef _WIN32
        // A v3 array written over a v2 one beside a zarr.json that cannot be opened (mode 000; not for root, whom
        // modes do not stop): its attributes are taken from the .zattrs, which is then removed with the .zarray, as
        // when there is no zarr.json, and none is left behind beside the new zarr.json
        if (geteuid() != 0) check("a v3 array written over a v2 one beside a zarr.json that cannot be opened takes and removes its .zattrs", [&](){
            Made v2 = make("over_v2_locked", 2, {10, 7, 5}, {4, 4, 5}, {}, "F", "lz4", ".", "<u2");
            std::ofstream(v2.path + "/.zattrs") << R"({"a": [1, 2]})";
            { std::ofstream(v2.path + "/zarr.json") << "{}"; }
            std::filesystem::permissions(v2.path + "/zarr.json", std::filesystem::perms::none);
            const bool locked = !std::ifstream(v2.path + "/zarr.json").is_open();
            std::string err;
            bool ok = true;
            if (locked){
                try{
                    zarr Z;
                    Z.set_fileName(v2.path);
                    Z.set_zarr_format(3);
                    Z.set_shape({10, 7, 5}); Z.set_chunks({4, 4, 5});
                    Z.write_zarray();
                }
                catch (const std::string& e){ err = e; }
                ok = err.empty() && !std::filesystem::exists(v2.path + "/.zattrs") && !std::filesystem::exists(v2.path + "/.zarray") &&
                     readJson(v2.path + "/zarr.json").at("attributes") == json({{"a", {1, 2}}});
                if (!ok) std::fprintf(stderr, "    %s; .zattrs %s\n", err.empty() ? "no error" : err.c_str(),
                                      std::filesystem::exists(v2.path + "/.zattrs") ? "left" : "removed");
            }
            else std::printf("    (this storage lets a file of mode 000 be opened: left out)\n");
            std::error_code ec;
            std::filesystem::permissions(v2.path + "/zarr.json", std::filesystem::perms::owner_read | std::filesystem::perms::owner_write, ec);
            std::filesystem::remove_all(v2.path, ec);
            return ok;
        });
#endif

        check("new v2 arrays put chunk files in nested folders ('/') by default, made as chunks are written; '.' arrays keep '.'", [&](){
            const std::string p = dir + "/rt_v2_default_sep.zarr";
            std::error_code ec; std::filesystem::remove_all(p, ec);
            const V shape = {40, 24, 18};
            auto folders = [](const std::string& path){
                uint64_t n = 0;
                for (const auto& f : std::filesystem::recursive_directory_iterator(path)) n += f.is_directory();
                return n;
            };
            zarr D;
            bool ok = D.get_dimension_separator() == "/";
            D.set_fileName(p); D.set_cname("lz4"); D.set_chunks({16, 16, 16}); D.set_dtype("<u2"); D.set_shape(shape);
            D.write_zarray();
            // '/' in the metadata, and no chunk folders until chunks are written
            ok = ok && readJson(p + "/.zarray").value("dimension_separator", "") == "/" && folders(p) == 0;
            // a region of one chunk makes only that chunk's folders
            std::vector<uint16_t> data(16*16*16, 3);
            zarr W(p);
            W.set_chunkInfo({16, 0, 0}, {32, 16, 16});
            ok = ok && parallelWriteZarr(W, data.data(), {16, 0, 0}, {32, 16, 16}, {16, 16, 16}, 16, true, true, false) == 0;
            ok = ok && fileExists(p + "/1/0/0") && !fileExists(p + "/1.0.0") && folders(p) == 2;
            zarr R(p);
            uint16_t* got = (uint16_t*)parallelReadZarrWriteWrapper(R, false, {0, 0, 0}, shape);
            ok = ok && got != nullptr;
            for (uint64_t z = 0; ok && z < shape[2]; z++) for (uint64_t y = 0; ok && y < shape[1]; y++)
                for (uint64_t x = 0; ok && x < shape[0]; x++)
                    ok = got[x + y*shape[0] + z*shape[0]*shape[1]] == ((x >= 16 && x < 32 && y < 16 && z < 16) ? 3 : 0);
            free(got);
            std::filesystem::remove_all(p, ec);
            // an existing array whose .zarray has no separator ('.' by the Zarr v2 spec) keeps
            // '.' when written into
            Made dot = make("v2_dot_kept", 2, {20, 10, 6}, {8, 8, 6}, {}, "F", "lz4", ".", "<u2");
            ok = ok && !readJson(dot.path + "/.zarray").contains("dimension_separator") && fileExists(dot.path + "/0.0.0");
            zarr Z2(dot.path);
            ok = ok && Z2.get_dimension_separator() == ".";
            std::vector<uint16_t> patch(8*8*6, 9);
            Z2.set_chunkInfo({8, 0, 0}, {16, 8, 6});
            ok = ok && parallelWriteZarr(Z2, patch.data(), {8, 0, 0}, {16, 8, 6}, {8, 8, 6}, 16, true, true, false) == 0;
            ok = ok && fileExists(dot.path + "/1.0.0") && !fileExists(dot.path + "/1/0/0") && folders(dot.path) == 0;
            std::filesystem::remove_all(dot.path, ec);
            // An array's folder is made several missing levels deep, one that exists is left as it is, and a name
            // that ends in / is made too (mkdirRecursive, which the library does not export, through write_zarray,
            // which calls it when the array has no .zarray: removed before the second write)
            const std::string deep = dir + "/rt_mkdir_p/a/b/c";
            std::filesystem::remove_all(dir + "/rt_mkdir_p", ec);
            auto writeMeta = [&](const std::string& name){
                zarr M;
                M.set_fileName(name); M.set_shape({8, 8}); M.set_chunks({4, 4}); M.set_dtype("<u2");
                M.write_zarray();
            };
            writeMeta(deep);
            ok = ok && std::filesystem::is_directory(deep) && fileExists(deep + "/.zarray");
            std::filesystem::remove(deep + "/.zarray", ec);
            writeMeta(deep);
            ok = ok && std::filesystem::is_directory(deep) && fileExists(deep + "/.zarray");
            const std::string slashed = dir + "/rt_mkdir_p/d/e";
            writeMeta(slashed + "/");
            ok = ok && std::filesystem::is_directory(slashed) && fileExists(slashed + "/.zarray");
            std::filesystem::remove_all(dir + "/rt_mkdir_p", ec);
            return ok;
        });

        check("the buffers kept between calls: writes keep those of chunks over 1 MB, up to CPPZARR_KEEP_MB with the reads' (by default 1 GiB or an eighth of the memory the process may use), and releaseBuffers frees them and the readers', reads and writes after it giving the same data; the process's share of its node's CPUs is more than 0 and at most 1", [&](){
            const char* e = std::getenv("CPPZARR_KEEP_MB");
            const uint64_t want = e && *e ? envBytes(std::atof(e), 1 << 20)
                                          : std::min<uint64_t>(uint64_t(1024) << 20, processMemoryBudget()/8);
            const double share = processCpuShare();
            bool ok = keptBufferCap() == want && processMemoryBudget() > (uint64_t(64) << 20) && share > 0 && share <= 1;
            // (sizes in environment variables: "inf" and 1e20 MB capped at 1e18 bytes, not converted out of range;
            // a negative number, NaN and atof's 0 for "abc" give 0)
            const uint64_t cap = (uint64_t)1e18;
            const bool sizes = envBytes(std::atof("inf"), 1 << 20) == cap && envBytes(1e20, 1 << 20) == cap && envBytes(1e20, 1e6) == cap &&
                               envBytes(std::atof("nan"), 1 << 20) == 0 && envBytes(-3, 1 << 20) == 0 && envBytes(std::atof("abc"), 1 << 20) == 0 &&
                               envBytes(2, 1 << 20) == (uint64_t(2) << 20) && envBytes(0.5, 1e6) == 500000;
            if (!sizes) std::fprintf(stderr, "    envBytes: sizes from the environment not as expected\n");
            ok = ok && sizes;
            std::printf("    (reads and writes keep up to %.0f MB; the process may use %.0f MB and %.3f of its node's CPUs)\n",
                        keptBufferCap()/1048576.0, processMemoryBudget()/1048576.0, share);
            if (!ok) std::fprintf(stderr, "    cap %llu (wanted %llu), budget %llu, CPU share %g\n", (unsigned long long)keptBufferCap(),
                                  (unsigned long long)want, (unsigned long long)processMemoryBudget(), share);
            // (two chunks of 8 MB: their buffers are kept, as the cap allows)
            const bool keeps = want >= (uint64_t(64) << 20);
            Made a = make("kept_release", 3, {1024, 1024, 8}, {1024, 1024, 4}, {}, "F", "zstd", "/", "<u2");
            const uint64_t kept = keptBufferBytes();
            // (idle, they are given back lazily, on Linux: 8 MB or more of their 16 MB a chunk,
            // unless the system has taken them back already)
            const int64_t lazy = lazyFreeBytes();
            std::printf("    (writes kept %.1f MB, %s)\n", kept/1048576.0,
                        lazy < 0 ? "lazily freed memory not known" : (std::to_string(lazy >> 20) + " MB of the process's memory lazily freed").c_str());
            ok = ok && (!keeps || lazy < 0 || lazy >= (int64_t(8) << 20));
            ok = ok && (!keeps || kept > 0) && kept <= want && readsBack(a);
            releaseBuffers();
            const uint64_t after = keptBufferBytes();
            ok = ok && after == 0 && readsBack(a);
            Made b = make("kept_release", 3, {1024, 1024, 8}, {1024, 1024, 4}, {}, "C", "lz4", "/", "<u2");
            const uint64_t again = keptBufferBytes();
            ok = ok && (!keeps || again > 0) && readsBack(b);
            releaseBuffers();
            if (!ok) std::fprintf(stderr, "    kept %llu, after releaseBuffers %llu, written again %llu\n", (unsigned long long)kept,
                                  (unsigned long long)after, (unsigned long long)again);
            std::error_code ec;
            std::filesystem::remove_all(b.path, ec);
            return ok;
        });

        check("outputs a read makes of 32 MiB or more, filled with zeros or with another fill value, are asked to be backed by huge pages on Linux (MADV_HUGEPAGE, as NumPy asks for its arrays) where transparent huge pages are given only to memory that asks (enabled \"madvise\"), or with CPPZARR_MADVISE_HUGEPAGE=1, and not with 0, smaller ones never, and they read the same values; the same of memory a caller makes, given to adviseOutputHugePages", [&](){
            const bool want = hugePagesWanted();
            bool ok = true;
            for (const char* fill : {"0", "7"}){
                // (40 MiB, in chunks of 10 MiB; and a region of 16 MiB of it)
                Made a = make(std::string("hugepages_") + fill, 3, {1024, 1024, 20}, {1024, 1024, 5}, {}, "F", "zstd", "/", "<u2", fill);
                zarr Z(a.path);
                void* d = parallelReadZarrWriteWrapper(Z, false, V(3, 0), a.shape);
                const int hint = d ? hugePageHint((const uint8_t*)d + a.data.size()/2) : -1;
                bool same = d && !std::memcmp(d, a.data.data(), a.data.size());
                free(d);
                zarr R(a.path);
                const V part{1024, 1024, 8};
                void* r = parallelReadZarrWriteWrapper(R, true, V(3, 0), part);
                const int small = r ? hugePageHint((const uint8_t*)r + (uint64_t(16) << 19)) : -1;
                same = same && r && !std::memcmp(r, a.data.data(), uint64_t(16) << 20);
                free(r);
                std::printf("    (fill value %s: the output's mapping %s the hint, which is %s; the 16 MiB region's %s)\n", fill,
                            hint < 0 ? "not found: not known whether it carries" : hint ? "carries" : "does not carry",
                            want ? "wanted" : "not wanted", small < 0 ? "not known" : small ? "carries it" : "does not");
                ok = ok && same && (hint < 0 || (hint == 1) == want) && small <= 0;
                std::error_code ec;
                std::filesystem::remove_all(a.path, ec);
            }
            // The same of memory a caller makes for a read's output, as the MATLAB read's mex file asks it
            // (adviseOutputHugePages): 40 MiB asked, 16 MiB not
            const uint64_t big = uint64_t(40) << 20, smallBytes = uint64_t(16) << 20;
            void* p = std::malloc(big);
            void* q = std::malloc(smallBytes);
            adviseOutputHugePages(p, big);
            adviseOutputHugePages(q, smallBytes);
            const int hint = p ? hugePageHint((const uint8_t*)p + big/2) : -1, small = q ? hugePageHint((const uint8_t*)q + smallBytes/2) : -1;
            std::printf("    (memory of 40 MiB given to adviseOutputHugePages: its mapping %s the hint; of 16 MiB: %s)\n",
                        hint < 0 ? "not found: not known whether it carries" : hint ? "carries" : "does not carry",
                        small < 0 ? "not known" : small ? "carries it" : "does not");
            ok = ok && p && q && (hint < 0 || (hint == 1) == want) && small <= 0;
            std::free(p);
            std::free(q);
            return ok;
        });

        check("reads keep the read-ahead's buffers for chunk files over 1 MB between calls (network storage, calls of 2 threads), within the cap they share with writes, whose buffers come first: a write that needs the room frees them; reads of another array between give the same data", [&](){
            releaseBuffers();
            const int threadsWere = omp_get_max_threads();
            omp_set_num_threads(2);
            bool ok = true;
            uint64_t r1 = 0, r2 = 0, r3 = 0, all2 = 0, all3 = 0, wrote = 0;
            const uint64_t cap = keptBufferCap(), mb = uint64_t(1) << 20;
            std::vector<std::string> paths;
            try{
                // 64 chunk files of 1 MiB (zstd), then 32 of 2 MiB (lz4), read ahead by reads of 2
                // threads on network storage; then the first again
                Made a = make("kept_reads_a", 2, {512, 1024, 64}, {512, 1024, 1}, {}, "F", "zstd", "/", "<u2");
                Made b = make("kept_reads_b", 3, {1024, 1024, 32}, {1024, 1024, 1}, {}, "C", "lz4", "/", "<u2");
                paths = {a.path, b.path};
                ok = readsBack(a);
                r1 = keptReadBufferBytes();
                ok = ok && r1 <= keptBufferBytes() && keptBufferBytes() <= cap && readsBack(b) && readsBack(a);
                r2 = keptReadBufferBytes();
                all2 = keptBufferBytes();
                ok = ok && r2 <= all2 && all2 <= cap;
                // a write of one chunk of 12 MiB, whose buffers (24 MiB and a little) are kept if they
                // fit with the writes' kept before: the reads' are freed when that makes room
                Made w = make("kept_reads_w", 3, {2048, 3072, 1}, {2048, 3072, 1}, {}, "C", "zstd", "/", "<u2");
                paths.push_back(w.path);
                r3 = keptReadBufferBytes();
                all3 = keptBufferBytes();
                wrote = all3 - std::min(all3, r3);
                ok = ok && r3 <= all3 && all3 <= cap && readsBack(w);
                if (24*mb + (all2 - r2) <= cap) ok = ok && wrote >= 24*mb;
                if (r2 > 0 && r2 + wrote > cap) ok = ok && r3 == 0;
                // (reads ahead: on network storage, read-ahead on, and room for them)
                auto unsetOr = [](const char* v, double least){ const char* x = std::getenv(v); return !x || !*x || std::atof(x) >= least; };
                const bool ahead = onNetworkStorage(dir) && unsetOr("CPPZARR_READ_AHEAD_MB", 0.01) && unsetOr("CPPZARR_READ_AHEAD_THREADS", 2) &&
                                   unsetOr("CPPZARR_READS", 1);
                if (ahead && cap >= 64*mb) ok = ok && r1 > 0 && r2 > 0;
                std::printf("    (%s: reads kept %.1f MB, then %.1f MB of %.1f; a write then kept %.1f MB with reads' %.1f; the cap %.0f MB)\n",
                            ahead ? "read ahead" : "not read ahead", r1/(double)mb, r2/(double)mb, all2/(double)mb, wrote/(double)mb,
                            r3/(double)mb, cap/(double)mb);
            }
            catch (const std::string& m){
                std::fprintf(stderr, "    %s\n", m.c_str());
                ok = false;
            }
            releaseBuffers();
            ok = ok && keptBufferBytes() == 0 && keptReadBufferBytes() == 0;
            omp_set_num_threads(threadsWere);
            std::error_code ec;
            for (const std::string& p : paths) std::filesystem::remove_all(p, ec);
            return ok;
        });

        check("arrays whose chunks keep their last axis apart (Zarr v3's transpose codec moving it before the others, as TZYXC images "
              "stored as TCZYX): written from and read into C and F order, whole and in regions, every element size, 1 to 5 channels, "
              "plain and sharded, and their chunks the bytes of the same data in that axis order", [&](){
            bool ok = true;
            std::mt19937 trng(77);
            for (const char* dtype : {"<u1", "<u2", "<u4", "<u8", "<c16"}){
                const uint64_t bytes = dtypeInfo(dtype).bytes;
                for (uint64_t nc = 1; nc <= 5; nc++){
                    for (const bool sharded : {false, true}){
                        // (T, Z, Y, X, C, with partial chunks along Z, Y and X)
                        const V shape = {3, 20, 18, 22, nc}, inner = {1, 8, 8, 8, nc}, chunk = sharded ? V{2, 16, 16, 16, nc} : inner;
                        const V tshape = {3, nc, 20, 18, 22}, tinner = {1, nc, 8, 8, 8}, tchunk = sharded ? V{2, nc, 16, 16, 16} : tinner;
                        const std::string name = std::string(dtype+1) + "_c" + std::to_string(nc) + (sharded ? "_sh" : "");
                        const std::string p = dir + "/rt_tr_" + name + ".zarr", q = dir + "/rt_tr_ref_" + name + ".zarr";
                        std::error_code ec;
                        std::filesystem::remove_all(p, ec);
                        std::filesystem::remove_all(q, ec);
                        // (both arrays' metadata as cpp-zarr writes it, then the transposed one's codecs given the transpose)
                        auto meta = [&](const std::string& path, const V& s, const V& c, const V& in){
                            zarr Z;
                            Z.set_fileName(path); Z.set_zarr_format(3); Z.set_cname("zstd"); Z.set_clevel(1); Z.set_order("C");
                            Z.set_chunks(c); Z.set_dtype(dtype); Z.set_shape(s);
                            if (sharded){ Z.set_shard(true); Z.set_chunk_shape(in); }
                            Z.write_zarray();
                        };
                        meta(q, tshape, tchunk, tinner);
                        // the data in C order (TZYXC), the same in F order, and in TCZYX (C order) for the reference
                        const uint64_t n = 3*20*18*22*nc;
                        std::vector<uint8_t> data(n*bytes), fdata(n*bytes), tdata(n*bytes);
                        for (auto& v : data) v = (uint8_t)(trng() % 7);   // (compressible)
                        for (uint64_t t = 0; t < 3; t++) for (uint64_t z = 0; z < 20; z++) for (uint64_t y = 0; y < 18; y++)
                            for (uint64_t x = 0; x < 22; x++) for (uint64_t c = 0; c < nc; c++){
                                const uint8_t* v = &data[((((t*20 + z)*18 + y)*22 + x)*nc + c)*bytes];
                                memcpy(&tdata[((((t*nc + c)*20 + z)*18 + y)*22 + x)*bytes], v, bytes);
                                memcpy(&fdata[(t + 3*(z + 20*(y + 18*(x + 22*c))))*bytes], v, bytes);
                            }
                        auto cStrides = [](const V& s){ V st(s.size()); uint64_t a = 1; for (size_t d = s.size(); d-- > 0;){ st[d] = a; a *= s[d]; } return st; };
                        auto fStrides = [](const V& s){ V st(s.size()); uint64_t a = 1; for (size_t d = 0; d < s.size(); d++){ st[d] = a; a *= s[d]; } return st; };
                        const V zeros(5, 0);
                        zarr R(q);
                        R.set_chunkInfo(zeros, tshape);
                        if (parallelWriteZarr(R, tdata.data(), zeros, tshape, tshape, cStrides(tshape), bytes*8, false, false, false))
                            throw std::string("write: ") + R.get_errString();
                        const auto b = chunkFiles(q);
                        for (const bool fIn : {false, true}){
                            std::filesystem::remove_all(p, ec);
                            meta(p, shape, chunk, inner);
                            json m = readJson(p + "/zarr.json");
                            const json tr = {{"name", "transpose"}, {"configuration", {{"order", {0, 4, 1, 2, 3}}}}};
                            json& codecs = sharded ? m["codecs"][0]["configuration"]["codecs"] : m["codecs"];
                            codecs.insert(codecs.begin(), tr);
                            std::ofstream(p + "/zarr.json") << m.dump();
                            zarr W(p);
                            W.set_chunkInfo(zeros, shape);
                            ok = ok && W.get_chunkAxisOrder() == V({0, 4, 1, 2, 3});
                            if (parallelWriteZarr(W, fIn ? fdata.data() : data.data(), zeros, shape, shape, fIn ? fStrides(shape) : cStrides(shape),
                                                  bytes*8, false, false, false))
                                throw std::string("write: ") + W.get_errString();
                            // (the same chunk files: TZYXC keys c/t/z/y/x/0, TCZYX ones c/t/0/z/y/x; the keys' parts taken
                            // as the file system names them, whose separator is \ on Windows)
                            const auto a = chunkFiles(p);
                            bool same = a.size() == b.size() && !a.empty();
                            for (size_t i = 0; same && i < a.size(); i++){
                                std::vector<std::string> parts;
                                for (const auto& c : std::filesystem::path(a[i].first).lexically_relative(p)) parts.push_back(c.string());
                                same = parts.size() == 6;
                                if (!same) break;
                                const std::filesystem::path kb = std::filesystem::path(q) / parts[0] / parts[1] / "0" / parts[2] / parts[3] / parts[4];
                                const auto it = std::find_if(b.begin(), b.end(), [&](const std::pair<std::string, std::string>& f){
                                    return std::filesystem::path(f.first) == kb; });
                                same = it != b.end() && it->second == a[i].second;
                            }
                            if (!same) std::fprintf(stderr, "    %s: chunk files written from %s order differ from the TCZYX array's\n", name.c_str(), fIn ? "F" : "C");
                            ok = ok && same;
                            // read back whole and in regions, in C and in F order
                            for (int k = 0; k < 6 && ok; k++){
                                V s(5, 0), e = shape;
                                if (k >= 2) for (int d = 0; d < 5; d++){ s[d] = trng() % shape[d]; e[d] = s[d] + 1 + trng() % (shape[d] - s[d]); }
                                const bool cOrder = k % 2 == 0;
                                V rs(5);
                                for (int d = 0; d < 5; d++) rs[d] = e[d] - s[d];
                                uint64_t rn = 1;
                                for (uint64_t v : rs) rn *= v;
                                std::vector<uint8_t> got(rn*bytes, 0xEE);
                                zarr Z(p);
                                Z.set_chunkInfo(s, e);
                                if (parallelReadZarr(Z, got.data(), s, e, rs, bytes*8, true, false, cOrder)){ ok = false; break; }
                                for (uint64_t t = 0; t < rs[0] && ok; t++) for (uint64_t z = 0; z < rs[1] && ok; z++) for (uint64_t y = 0; y < rs[2] && ok; y++)
                                    for (uint64_t x = 0; x < rs[3] && ok; x++) for (uint64_t c = 0; c < rs[4] && ok; c++){
                                        const uint64_t g = cOrder ? (((t*rs[1] + z)*rs[2] + y)*rs[3] + x)*rs[4] + c
                                                                  : t + rs[0]*(z + rs[1]*(y + rs[2]*(x + rs[3]*c)));
                                        const uint64_t w = (((((s[0]+t)*20 + s[1]+z)*18 + s[2]+y)*22 + s[3]+x)*nc + s[4]+c);
                                        ok = memcmp(&got[g*bytes], &data[w*bytes], bytes) == 0;
                                    }
                                if (!ok) std::fprintf(stderr, "    %s: read %d (%s order) of the array written from %s order wrong\n",
                                                      name.c_str(), k, cOrder ? "C" : "F", fIn ? "F" : "C");
                            }
                        }
                        std::filesystem::remove_all(p, ec);
                        std::filesystem::remove_all(q, ec);
                    }
                }
            }
            return ok;
        });

        check("reads into outputs of any layout (outStrides): TZYXC data with each channel in a plane of its own (padded), and "
              "with its axes permuted, from chunks that keep the channels apart (the transpose codec), from chunks of one channel "
              "and from chunks of all of them, plain and sharded, whole and in regions, every element size, missing chunks given "
              "the fill value, nothing outside the output written, invalid strides refused; and chunks of one channel each into "
              "channels-last (C-order) output", [&](){
            bool ok = true;
            std::mt19937 vrng(91);
            for (const char* dtype : {"<u1", "<u2", "<u8", "<c16"}){
                const uint64_t bytes = dtypeInfo(dtype).bytes;
                for (uint64_t nc = 1; nc <= 3; nc++){
                    for (int layout = 0; layout < 3; layout++){
                        for (const bool sharded : {false, true}){
                            // (0: the channels apart in each chunk, 1: one channel a chunk, 2: all channels in each chunk)
                            const V shape = {3, 20, 18, 22, nc};
                            const V inner = {1, 8, 8, 8, layout == 1 ? 1 : nc};
                            const V chunk = sharded ? V{2, 16, 16, 16, inner[4]} : inner;
                            const std::string name = std::string(dtype+1) + "_c" + std::to_string(nc) + "_l" + std::to_string(layout) + (sharded ? "_sh" : "");
                            const std::string p = dir + "/rt_os_" + name + ".zarr";
                            std::error_code ec;
                            std::filesystem::remove_all(p, ec);
                            {
                                zarr Z;
                                Z.set_fileName(p); Z.set_zarr_format(3); Z.set_cname("zstd"); Z.set_clevel(1); Z.set_order("C");
                                Z.set_chunks(chunk); Z.set_dtype(dtype); Z.set_shape(shape);
                                if (sharded){ Z.set_shard(true); Z.set_chunk_shape(inner); }
                                Z.write_zarray();
                            }
                            if (layout == 0){
                                json m = readJson(p + "/zarr.json");
                                json& codecs = sharded ? m["codecs"][0]["configuration"]["codecs"] : m["codecs"];
                                codecs.insert(codecs.begin(), json{{"name", "transpose"}, {"configuration", {{"order", {0, 4, 1, 2, 3}}}}});
                                std::ofstream(p + "/zarr.json") << m.dump();
                            }
                            // (C-order data with values, and its first chunks all zero: missing, as sparse writes leave them)
                            const uint64_t n = 3*20*18*22*nc;
                            std::vector<uint8_t> data(n*bytes);
                            for (auto& v : data) v = (uint8_t)(1 + vrng() % 200);
                            for (uint64_t z = 0; z < 8; z++) for (uint64_t y = 0; y < 8; y++) for (uint64_t x = 0; x < 8; x++)
                                for (uint64_t c = 0; c < nc; c++) memset(&data[(((z*18 + y)*22 + x)*nc + c)*bytes], 0, bytes);
                            V cst(5);
                            for (uint64_t a = 1, d = 5; d-- > 0;){ cst[d] = a; a *= shape[d]; }
                            const V zeros(5, 0);
                            {
                                zarr W(p);
                                W.set_chunkInfo(zeros, shape);
                                if (parallelWriteZarr(W, data.data(), zeros, shape, shape, cst, bytes*8, false, false, true))
                                    throw std::string("write: ") + W.get_errString();
                            }
                            const uint8_t fillElem[16] = {0};
                            for (int k = 0; k < 4 && ok; k++){
                                V s(5, 0), e = shape;
                                if (k >= 2) for (int d = 0; d < 5; d++){ s[d] = vrng() % shape[d]; e[d] = s[d] + 1 + vrng() % (shape[d] - s[d]); }
                                V rs(5);
                                for (int d = 0; d < 5; d++) rs[d] = e[d] - s[d];
                                // (k even: channel planes, rows and planes padded; k odd: the axes permuted (c, x, t, z, y), padded)
                                V st(5);
                                if (k % 2 == 0){
                                    st[3] = 1; st[2] = rs[3] + 3; st[1] = st[2]*(rs[2] + 1); st[4] = st[1]*(rs[1] + 1); st[0] = st[4]*rs[4] + 7;
                                }
                                else{
                                    st[2] = 1; st[1] = rs[2]; st[0] = st[1]*rs[1] + 2; st[3] = st[0]*rs[0]; st[4] = st[3]*rs[3] + 5;
                                }
                                uint64_t span = 1;
                                for (int d = 0; d < 5; d++) span += (rs[d] - 1)*st[d];
                                std::vector<uint8_t> out((span + 16)*bytes, 0xEE);
                                zarr R(p);
                                R.set_chunkInfo(s, e);
                                if (parallelReadZarr(R, out.data() + 8*bytes, s, e, rs, bytes*8, true, false, st, fillElem)){
                                    std::fprintf(stderr, "    %s: read %d: %s", name.c_str(), k, R.get_errString().c_str());
                                    ok = false;
                                    break;
                                }
                                uint64_t written = 0;
                                for (uint64_t t = 0; t < rs[0] && ok; t++) for (uint64_t z = 0; z < rs[1] && ok; z++) for (uint64_t y = 0; y < rs[2] && ok; y++)
                                    for (uint64_t x = 0; x < rs[3] && ok; x++) for (uint64_t c = 0; c < rs[4] && ok; c++){
                                        const uint64_t g = 8 + t*st[0] + z*st[1] + y*st[2] + x*st[3] + c*st[4];
                                        const uint64_t w = (((((s[0]+t)*20 + s[1]+z)*18 + s[2]+y)*22 + s[3]+x)*nc + s[4]+c);
                                        ok = memcmp(&out[g*bytes], &data[w*bytes], bytes) == 0;
                                        written++;
                                    }
                                // (every byte outside the output's elements kept its 0xEE)
                                uint64_t kept = 0;
                                for (const uint8_t b : out) kept += b == 0xEE;
                                uint64_t eeInside = 0;
                                for (uint64_t t = 0; t < rs[0]; t++) for (uint64_t z = 0; z < rs[1]; z++) for (uint64_t y = 0; y < rs[2]; y++)
                                    for (uint64_t x = 0; x < rs[3]; x++) for (uint64_t c = 0; c < rs[4]; c++){
                                        const uint64_t g = 8 + t*st[0] + z*st[1] + y*st[2] + x*st[3] + c*st[4];
                                        for (uint64_t b = 0; b < bytes; b++) eeInside += out[g*bytes + b] == 0xEE;
                                    }
                                if (ok && kept - eeInside != out.size() - written*bytes){
                                    std::fprintf(stderr, "    %s: read %d wrote outside the output\n", name.c_str(), k);
                                    ok = false;
                                }
                                if (!ok) std::fprintf(stderr, "    %s: read %d wrong\n", name.c_str(), k);
                            }
                            // channels-last (C-order) output, whole and a region
                            for (int k = 0; k < 2 && ok; k++){
                                V s(5, 0), e = shape;
                                if (k) { s = {1, 3, 2, 5, 0}; e = {3, 17, 15, 20, nc}; }
                                V rs(5);
                                uint64_t rn = 1;
                                for (int d = 0; d < 5; d++){ rs[d] = e[d] - s[d]; rn *= rs[d]; }
                                std::vector<uint8_t> got(rn*bytes, 0xEE);
                                zarr R(p);
                                R.set_chunkInfo(s, e);
                                if (parallelReadZarr(R, got.data(), s, e, rs, bytes*8, true, false, true, fillElem)){ ok = false; break; }
                                for (uint64_t t = 0; t < rs[0] && ok; t++) for (uint64_t z = 0; z < rs[1] && ok; z++) for (uint64_t y = 0; y < rs[2] && ok; y++)
                                    for (uint64_t x = 0; x < rs[3] && ok; x++) for (uint64_t c = 0; c < rs[4] && ok; c++){
                                        const uint64_t g = (((t*rs[1] + z)*rs[2] + y)*rs[3] + x)*rs[4] + c;
                                        const uint64_t w = (((((s[0]+t)*20 + s[1]+z)*18 + s[2]+y)*22 + s[3]+x)*nc + s[4]+c);
                                        ok = memcmp(&got[g*bytes], &data[w*bytes], bytes) == 0;
                                    }
                                if (!ok) std::fprintf(stderr, "    %s: channels-last read %d wrong\n", name.c_str(), k);
                            }
                            std::filesystem::remove_all(p, ec);
                        }
                    }
                }
            }
            // invalid strides: two elements in one place, a zero stride, too few strides
            {
                const std::string p = dir + "/rt_os_bad.zarr";
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
                zarr Z;
                Z.set_fileName(p); Z.set_zarr_format(3); Z.set_chunks({8, 8}); Z.set_dtype("<u2"); Z.set_shape({16, 16});
                Z.write_zarray();
                std::vector<uint16_t> buf(1024);
                const uint8_t fillElem[16] = {0};
                const std::vector<V> bads = {{8, 1}, {16, 0}, {1}};
                const std::vector<std::string> why = {"two of the output", "positive", "outStrides has"};
                for (size_t b = 0; b < bads.size(); b++){
                    zarr R(p);
                    R.set_chunkInfo({0, 0}, {16, 16});
                    const bool refused = parallelReadZarr(R, buf.data(), {0, 0}, {16, 16}, {16, 16}, 16, true, false, bads[b], fillElem) != 0;
                    ok = ok && refused && R.get_errString().find(why[b]) != std::string::npos;
                }
                std::filesystem::remove_all(p, ec);
            }
            return ok;
        });

        // Chunks of one channel each read into channels-last output: a thread takes the chunks side by side along
        // the channel axis at once and copies a row of each in turn (copyBoxGroup)
        check("chunks of one channel each read into channels-last output a group at a time: 2, 3 and 8 channels and regions "
              "of some of them (and 9, a chunk at a time), every element size, plain and sharded (shards of every channel, "
              "and of one channel each, read a chunk at a time), chunks of 1 MB (a part of each at a time, and whole) and "
              "small ones, missing chunks (a group's others a chunk at a time) and all-zero ones in sparse reads, regions "
              "that cut chunks, padded output rows and C order, 1, 4 and 16 threads; nothing outside the output written", [&](){
            bool ok = true;
            std::mt19937 grng(57);
            const int threadsWere = omp_get_max_threads();
            struct G { const char* dtype; V shape, inner, shard; };
            std::vector<G> cases;
            for (const char* dt : {"<u1", "<u2", "<u4", "<u8", "<c16"})
                for (uint64_t nc : {2, 3, 8, 9}) cases.push_back({dt, {2, 9, 10, 40, nc}, {1, 4, 4, 16, 1}, {}});
            for (uint64_t nc : {2, 3}){
                cases.push_back({"<u2", {2, 9, 10, 40, nc}, {1, 4, 4, 16, 1}, {2, 8, 8, 32, nc}});
                cases.push_back({"<u2", {2, 9, 10, 40, nc}, {1, 4, 4, 16, 1}, {2, 8, 8, 32, 1}});
            }
            // (chunks of 1 MB, z 8 by y 32 by x 2048 of uint16: those of a time point decoded a part at a time,
            // those of both time points whole)
            cases.push_back({"<u2", {2, 16, 64, 2048, 2}, {1, 8, 32, 2048, 1}, {}});
            cases.push_back({"<u2", {2, 16, 64, 2048, 3}, {1, 8, 32, 2048, 1}, {1, 16, 64, 2048, 3}});
            for (const G& c : cases){
                const uint64_t bytes = dtypeInfo(c.dtype).bytes, nc = c.shape[4];
                const std::string name = std::string(c.dtype+1) + "_c" + std::to_string(nc) +
                                         (c.shard.empty() ? "" : "_sh" + std::to_string(c.shard[4])) + (c.inner[3] > 16 ? "_big" : "");
                const std::string p = dir + "/rt_grp_" + name + ".zarr";
                std::error_code ec;
                std::filesystem::remove_all(p, ec);
                {
                    zarr Z;
                    Z.set_fileName(p); Z.set_zarr_format(3); Z.set_cname("lz4"); Z.set_clevel(1); Z.set_order("C");
                    Z.set_dtype(c.dtype); Z.set_shape(c.shape);
                    if (c.shard.empty()) Z.set_chunks(c.inner);
                    else { Z.set_chunks(c.shard); Z.set_shard(true); Z.set_chunk_shape(c.inner); }
                    Z.write_zarray();
                }
                // C-order data, and a chunk's worth of zeros: of channel 0 alone at time 0 (a group with one chunk
                // missing, or all zeros) and of every channel at time 1 (a group of them)
                uint64_t n = 1;
                for (const uint64_t v : c.shape) n *= v;
                std::vector<uint8_t> data(n*bytes);
                for (auto& v : data) v = (uint8_t)(1 + grng() % 250);
                V cst(5);
                for (uint64_t a = 1, d = 5; d-- > 0;){ cst[d] = a; a *= c.shape[d]; }
                auto at = [&](uint64_t t, uint64_t z, uint64_t y, uint64_t x, uint64_t ch){
                    return (t*cst[0] + z*cst[1] + y*cst[2] + x*cst[3] + ch*cst[4])*bytes;
                };
                for (uint64_t z = 0; z < c.inner[1]; z++) for (uint64_t y = 0; y < c.inner[2]; y++) for (uint64_t x = 0; x < c.inner[3]; x++){
                    memset(&data[at(0, z, y, x, 0)], 0, bytes);
                    for (uint64_t ch = 0; ch < nc; ch++) memset(&data[at(1, z, y, x, ch)], 0, bytes);
                }
                const V zeros(5, 0);
                const uint8_t fillElem[16] = {0};
                // (written sparse: the all-zero chunks missing; and not: stored, and read sparse)
                for (const bool sparseWrite : {true, false}){
                    {
                        zarr W(p);
                        W.set_chunkInfo(zeros, c.shape);
                        if (parallelWriteZarr(W, data.data(), zeros, c.shape, c.shape, cst, bytes*8, false, false, sparseWrite))
                            throw std::string("write: ") + W.get_errString();
                    }
                    for (const int threads : {1, 4, 16}){
                        omp_set_num_threads(threads);
                        for (int k = 0; k < 6 && ok; k++){
                            // (whole; a time point; a region that cuts chunks; channels 1 and 2; a random box; and
                            // whole in C order, into an output that holds the fill value)
                            V s(5, 0), e = c.shape;
                            if (k == 1) e[0] = 1;
                            if (k == 2){ s = {0, 1, 3, 5, 0}; e = {2, c.shape[1]-1, c.shape[2]-2, c.shape[3]-3, nc}; }
                            if (k == 3){ s[4] = 1; e[4] = std::min<uint64_t>(nc, 3); }
                            if (k == 4) for (int d = 0; d < 4; d++){ s[d] = grng() % c.shape[d]; e[d] = s[d] + 1 + grng() % (c.shape[d] - s[d]); }
                            V rs(5);
                            uint64_t rn = 1;
                            for (int d = 0; d < 5; d++){ rs[d] = e[d] - s[d]; rn *= rs[d]; }
                            // channels-last: x and c together, 5 elements more between rows (but in C order)
                            V st(5);
                            st[4] = 1; st[3] = rs[4]; st[2] = rs[3]*rs[4] + (k == 5 ? 0 : 5); st[1] = st[2]*rs[2]; st[0] = st[1]*rs[1];
                            const uint64_t span = st[0]*rs[0];
                            std::vector<uint8_t> out((span + 16)*bytes, 0xEE);
                            uint8_t* o = out.data() + 8*bytes;
                            auto place = [&](uint64_t t, uint64_t z, uint64_t y, uint64_t x, uint64_t ch){
                                return (t*st[0] + z*st[1] + y*st[2] + x*st[3] + ch*st[4])*bytes;
                            };
                            if (k == 5) memset(o, 0, rn*bytes);
                            zarr R(p);
                            R.set_chunkInfo(s, e);
                            const uint8_t got = k == 5 ? parallelReadZarr(R, o, s, e, rs, bytes*8, true, !sparseWrite, true, nullptr)
                                                       : parallelReadZarr(R, o, s, e, rs, bytes*8, true, false, st, fillElem);
                            if (got){
                                std::fprintf(stderr, "    %s: read %d: %s", name.c_str(), k, R.get_errString().c_str());
                                ok = false;
                                break;
                            }
                            std::vector<uint8_t> mine(out.size(), 0);
                            for (uint64_t t = 0; t < rs[0] && ok; t++) for (uint64_t z = 0; z < rs[1] && ok; z++)
                                for (uint64_t y = 0; y < rs[2] && ok; y++) for (uint64_t x = 0; x < rs[3] && ok; x++)
                                    for (uint64_t ch = 0; ch < rs[4] && ok; ch++){
                                        const uint64_t g = place(t, z, y, x, ch);
                                        ok = memcmp(o + g, &data[at(s[0]+t, s[1]+z, s[2]+y, s[3]+x, s[4]+ch)], bytes) == 0;
                                        memset(&mine[8*bytes + g], 1, bytes);
                                    }
                            for (size_t b = 0; b < out.size() && ok; b++) ok = mine[b] || out[b] == 0xEE;
                            if (!ok) std::fprintf(stderr, "    %s: read %d with %d threads (sparse write %d) wrong\n", name.c_str(), k,
                                                  threads, (int)sparseWrite);
                        }
                    }
                }
                std::filesystem::remove_all(p, ec);
            }
            omp_set_num_threads(threadsWere);
            return ok;
        });

        check("values converted between data types as MATLAB converts between classes (convertValues, for data written into "
              "an array of another type): integers rounded to the nearest, halves away from zero, saturated, NaN to 0; any "
              "nonzero value true; float16 directly from double and bfloat16 through float; only MATLAB's types as sources", [&](){
            bool ok = true;
            const double d[] = {2.5, -1, 70000, NAN, 65535.6, 0.5, -0.5, 1.5, -2.5, 0.49999999999999994, INFINITY, -INFINITY};
            const uint16_t u16[] = {3, 0, 65535, 0, 65535, 1, 0, 2, 0, 0, 65535, 0};
            const int8_t i8[] = {3, -1, 127, 0, 127, 1, -1, 2, -3, 0, 127, -128};
            uint16_t ou[12];
            int8_t oi[12];
            ok = ok && convertValues(d, "<f8", ou, "<u2", 12) && memcmp(ou, u16, sizeof u16) == 0;
            ok = ok && convertValues(d, "<f8", oi, "<i1", 12) && memcmp(oi, i8, sizeof i8) == 0;
            // (the 64-bit limits)
            const double big[] = {9.3e18, -9.3e18, 4611686018427387904.0, NAN};
            const int64_t i64[] = {INT64_MAX, INT64_MIN, 4611686018427387904LL, 0};
            int64_t o64[4];
            ok = ok && convertValues(big, "<f8", o64, "<i8", 4) && memcmp(o64, i64, sizeof i64) == 0;
            // (rounding exact at every magnitude, whatever the C runtime's round does: the release's MinGW-w64,
            // GCC 12.2, gave 1 for 0.49999999999999994; odd integers above 2^52, and halves just below it)
            const double edge[] = {0.49999999999999994, -0.49999999999999994, 4503599627370497.0, 4503599627370495.5,
                                   -4503599627370495.5, 9007199254740993.0, -2.5000000000000004};
            const int64_t edgeExp[] = {0, 0, 4503599627370497LL, 4503599627370496LL, -4503599627370496LL, 9007199254740992LL, -3};
            int64_t oe[7];
            ok = ok && convertValues(edge, "<f8", oe, "<i8", 7) && memcmp(oe, edgeExp, sizeof edgeExp) == 0;
            const uint64_t u64in[] = {UINT64_MAX, 9223372036854775808ULL, 5};
            const int64_t u64to64[] = {INT64_MAX, INT64_MAX, 5};
            ok = ok && convertValues(u64in, "<u8", o64, "<i8", 3) && memcmp(o64, u64to64, sizeof u64to64) == 0;
            const int64_t i64in[] = {INT64_MIN, -1, 0, INT64_MAX};
            const uint32_t to32[] = {0, 0, 0, UINT32_MAX};
            uint32_t o32[4];
            ok = ok && convertValues(i64in, "<i8", o32, "<u4", 4) && memcmp(o32, to32, sizeof to32) == 0;
            // (bool, from floats, NaN being nonzero, and into floats)
            const double bd[] = {0.0, -0.0, 0.1, NAN, -3};
            const uint8_t bexp[] = {0, 0, 1, 1, 1};
            uint8_t ob[5];
            ok = ok && convertValues(bd, "<f8", ob, "|b1", 5) && memcmp(ob, bexp, 5) == 0;
            const uint8_t bin[] = {1, 0};
            float of[2];
            ok = ok && convertValues(bin, "|b1", of, "<f4", 2) && of[0] == 1.0f && of[1] == 0.0f;
            // (float16 from double directly: 65520 rounds to infinity; bfloat16 through float)
            const double h[] = {1.0/3, 65520.0, -2.5};
            uint16_t oh[3];
            ok = ok && convertValues(h, "<f8", oh, "<f2", 3) && oh[0] == doubleToHalf(1.0/3) && oh[1] == 0x7c00 && oh[2] == 0xc100;
            ok = ok && convertValues(h, "<f8", oh, "bfloat16", 3) && oh[0] == floatToBfloat16((float)(1.0/3)) && oh[2] == floatToBfloat16(-2.5f);
            // (float16, bfloat16 and complex values are no sources: MATLAB has no class for them)
            ok = ok && !convertValues(oh, "<f2", ou, "<u2", 3) && !convertValues(oh, "bfloat16", ou, "<u2", 3) && !convertValues(d, "<c8", ou, "<u2", 1);
            return ok;
        });

        check("values held as real and imaginary parts converted as convertValues converts (convertValueParts, which converts "
              "the MATLAB writer's data: parts kept apart and interleaved, real values, every second value, complex values "
              "only into complex types), and float16 and bfloat16 values widened exactly to float32 and complex numbers split "
              "into their parts, as the MATLAB reader returns them (widenToFloat, splitComplex), alike with 1 and 4 threads", [&](){
            bool ok = true;
            const int threadsWere = omp_get_max_threads();
            for (const int threads : {1, 4}) {
                omp_set_num_threads(threads);
                // (parts kept apart: double parts into complex64, each rounded to float)
                const double re[] = {1.0/3, -2.5, 1e30, 0};
                const double im[] = {0.1, NAN, -3e38, -0.0};
                float c8[8];
                ok = ok && convertValueParts(re, im, 1, "<f8", c8, "<c8", 4);
                for (int i = 0; i < 4 && ok; i++)
                    ok = c8[2*i] == (float)re[i] && (std::isnan(im[i]) ? std::isnan(c8[2*i+1]) : c8[2*i+1] == (float)im[i]);
                ok = ok && std::signbit(c8[7]);
                // (interleaved: complex64 into complex128, the parts one after the other)
                const float il[] = {1.5f, -2.0f, 3.25f, 0.5f};
                double c16[4];
                ok = ok && convertValueParts(il, il+1, 2, "<f4", c16, "<c16", 2) && c16[0] == 1.5 && c16[1] == -2.0 && c16[2] == 3.25 && c16[3] == 0.5;
                // (real values into a complex type: imaginary parts 0)
                const int16_t ints[] = {-3, 7};
                ok = ok && convertValueParts(ints, nullptr, 1, "<i2", c8, "<c8", 2) && c8[0] == -3.0f && c8[1] == 0.0f && c8[2] == 7.0f && c8[3] == 0.0f;
                // (every second value, converted as convertValues converts each)
                const double every[] = {2.5, 99, -1, 99, 70000, 99, NAN, 99};
                uint16_t o4[4];
                ok = ok && convertValueParts(every, nullptr, 2, "<f8", o4, "<u2", 4) && o4[0] == 3 && o4[1] == 0 && o4[2] == 65535 && o4[3] == 0;
                // (complex values only into complex types, no complex part type, and stride 0: false)
                uint16_t ou[4];
                uint8_t ob[4];
                ok = ok && !convertValueParts(re, im, 1, "<f8", ou, "<u2", 4) && !convertValueParts(re, im, 1, "<f8", ob, "|b1", 4)
                        && !convertValueParts(il, nullptr, 1, "<c8", c16, "<c16", 1) && !convertValueParts(re, nullptr, 0, "<f8", ou, "<u2", 4);
                // (every float16 and bfloat16 value: bfloat16 is a float's upper half; float16 against halfToFloat, and
                // some values exactly: 1, the largest, the smallest subnormal, -0 and infinity)
                std::vector<uint16_t> bits(65536);
                for (uint32_t b = 0; b < 65536; b++) bits[b] = (uint16_t)b;
                std::vector<float> wide(65536);
                widenToFloat(bits.data(), true, wide.data(), 65536);
                for (uint32_t b = 0; b < 65536 && ok; b++){
                    const uint32_t f = b << 16;
                    ok = memcmp(&wide[b], &f, 4) == 0;
                }
                widenToFloat(bits.data(), false, wide.data(), 65536);
                for (uint32_t b = 0; b < 65536 && ok; b++){
                    const float w = halfToFloat((uint16_t)b);
                    ok = memcmp(&wide[b], &w, 4) == 0;
                }
                ok = ok && wide[0x3c00] == 1.0f && wide[0x7bff] == 65504.0f && wide[0x0001] == std::ldexp(1.0f, -24)
                        && wide[0x8000] == 0.0f && std::signbit(wide[0x8000]) && std::isinf(wide[0x7c00]) && std::isnan(wide[0x7e00]);
                // (complex numbers split into their parts)
                const float cf[] = {1, 2, 3, 4, 5, 6};
                float rf[3], imf[3];
                splitComplex(cf, rf, imf, 3);
                ok = ok && rf[0] == 1 && imf[0] == 2 && rf[1] == 3 && imf[1] == 4 && rf[2] == 5 && imf[2] == 6;
                const double cd[] = {-1, -2, -3, -4};
                double rd[2], imd[2];
                splitComplex(cd, rd, imd, 2);
                ok = ok && rd[0] == -1 && imd[0] == -2 && rd[1] == -3 && imd[1] == -4;
            }
            omp_set_num_threads(threadsWere);
            return ok;
        });

#ifndef _WIN32
        check("a leading ~ or ~name expanded to that home folder and any other path kept as it is (cppzarrExpandTilde: a ~ "
              "elsewhere, spaces, parentheses, $ and backquotes left alone, nothing run), and arrays written and read "
              "in folders of such names and under ~", [&](){
            bool ok = true;
            // (HOME set back as it was, however the check ends)
            const char* h0 = getenv("HOME");
            struct HomeBack { bool had; std::string value; ~HomeBack(){ if (had) setenv("HOME", value.c_str(), 1); else unsetenv("HOME"); } }
                homeBack{h0 != nullptr, h0 ? h0 : ""};
            auto expect = [&](const std::string &in, const std::string &want){
                const std::string got = cppzarrExpandTilde(in);
                if (got != want){
                    std::fprintf(stderr, "    cppzarrExpandTilde(\"%s\") gave \"%s\", not \"%s\"\n", in.c_str(), got.c_str(), want.c_str());
                    ok = false;
                }
            };
            // (a user's home folder from the user database, the current user's for nullptr, without trailing slashes)
            auto userHome = [](const char* name, std::string &home, std::string &user){
                std::vector<char> buf(1 << 16);
                struct passwd pw, *found = nullptr;
                const int err = name ? getpwnam_r(name, &pw, buf.data(), buf.size(), &found)
                                     : getpwuid_r(getuid(), &pw, buf.data(), buf.size(), &found);
                if (err || !found || !found->pw_dir) return false;
                home = found->pw_dir;
                user = found->pw_name ? found->pw_name : "";
                while (!home.empty() && home.back() == '/') home.pop_back();
                return true;
            };
            const std::string t = dir + "/rt_tilde", ran = t + "/ran";
            std::error_code ec;
            std::filesystem::remove_all(t, ec);
            std::filesystem::create_directories(t + "/home", ec);
            setenv("HOME", "/h/one", 1);
            expect("~", "/h/one");
            expect("~/", "/h/one/");
            expect("~/a b (c)/x~y $HOME `id`.zarr", "/h/one/a b (c)/x~y $HOME `id`.zarr");
            const std::vector<std::string> kept = {"/data/run~2 (copy)/a.zarr", "til~de (x)/a.zarr", "a/~/b", "x~y", "", "$HOME/~",
                "~nosuchuser_cppzarr_rt/x", "~ /x", "a~b/$(touch " + ran + ")", "a~b/`touch " + ran + "`", "~$(touch " + ran + ")"};
            for (const std::string &p : kept) expect(p, p);
            setenv("HOME", "/h/two//", 1);
            expect("~/x", "/h/two/x");
            expect("~", "/h/two");
            setenv("HOME", "/", 1);
            expect("~", "/");
            expect("~/x", "/x");
            // (~name is that user's home folder whatever HOME is; without HOME, ~ is the current user's)
            std::string h, u;
            if (userHome("root", h, u)){
                expect("~root", h.empty() ? std::string("/") : h);
                expect("~root/x y", h + "/x y");
            }
            unsetenv("HOME");
            if (userHome(nullptr, h, u)){
                expect("~/x", h + "/x");
                if (!u.empty()) expect("~" + u + "/x", h + "/x");
            }
            else expect("~/x", "~/x");
            // arrays in folders whose names hold a ~ (not first), spaces, parentheses, $ and backquotes, and under ~
            // (a write into "run~2 copy" went to "run~2" before)
            setenv("HOME", (t + "/home").c_str(), 1);
            const V shp = {6, 5, 4};
            std::vector<uint16_t> data(6*5*4);
            for (size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)(i*37 + 11);
            const std::vector<std::pair<std::string, std::string>> places = {
                {t + "/til~de (x)/a.zarr", t + "/til~de (x)/a.zarr"}, {t + "/run~2 copy/a.zarr", t + "/run~2 copy/a.zarr"},
                {t + "/a~b $HOME `id`/a.zarr", t + "/a~b $HOME `id`/a.zarr"}, {t + "/~c/a.zarr", t + "/~c/a.zarr"},
                {"~/b.zarr", t + "/home/b.zarr"}, {"~/d (1)/e~f g.zarr", t + "/home/d (1)/e~f g.zarr"}};
            for (const auto &pl : places){
                std::filesystem::create_directories(std::filesystem::path(pl.second).parent_path(), ec);
                zarr W;
                W.set_fileName(pl.first);
                W.set_zarr_format(3); W.set_dtype("<u2"); W.set_chunks({4, 4, 4}); W.set_shape(shp);
                W.write_zarray();
                W.set_chunkInfo({0, 0, 0}, shp);
                bool good = parallelWriteZarr(W, data.data(), {0, 0, 0}, shp, shp, 16, true, false) == 0;
                if (good){
                    std::vector<uint16_t> back(data.size(), 0);
                    zarr R(pl.first);
                    R.set_chunkInfo({0, 0, 0}, shp);
                    good = parallelReadZarr(R, back.data(), {0, 0, 0}, shp, shp, 16) == 0 && back == data;
                }
                good = good && std::filesystem::exists(pl.second + "/zarr.json");
                if (!good) std::fprintf(stderr, "    the array at %s (%s) was not written and read there\n", pl.first.c_str(), pl.second.c_str());
                ok = ok && good;
            }
            ok = ok && !std::filesystem::exists(t + "/run~2") && !std::filesystem::exists(ran);
            std::filesystem::remove_all(t, ec);
            return ok;
        });
#endif

        // Paths are UTF-8 on every platform: on Windows the library opens them with the wide-character API (its
        // narrow functions read a path's bytes in the ANSI code page, so that an array in a folder named with an
        // accented or a CJK letter could not be read or written from Python, Java or C++, which pass UTF-8)
        check("arrays in folders named \"caf\xc3\xa9 \xc2\xb5m\" and \"\xe6\x97\xa5\xe6\x9c\xac\" (paths are UTF-8): v2, v3 and "
              "sharded ones written and found where named (no other folder made), read, written into by region, "
              "converted to v3, and created; on Windows a path whose bytes are not valid UTF-8 read in the ANSI code page", [&](){
            bool ok = true;
            auto fail = [&](const std::string &what, const std::string &where){
                std::fprintf(stderr, "    %s: %s\n", where.c_str(), what.c_str());
                ok = false;
            };
            const std::string t = dir + "/rt_utf8";
            std::error_code ec;
            std::filesystem::remove_all(utf8Path(t), ec);
            const V shp = {6, 5, 4};
            std::vector<uint16_t> data(6*5*4);
            for (size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)(i*29 + 7);
            // a region written into the array, and the array as it is then
            const V s0 = {1, 1, 1}, e0 = {5, 4, 3}, rs = {4, 3, 2};
            std::vector<uint16_t> part(4*3*2), after = data;
            for (size_t i = 0; i < part.size(); i++) part[i] = (uint16_t)(60000 - i);
            for (uint64_t z = 0; z < 2; z++) for (uint64_t y = 0; y < 3; y++) for (uint64_t x = 0; x < 4; x++)
                after[(x+1) + (y+1)*6 + (z+1)*30] = part[x + y*4 + z*12];
            auto readsAs = [&](const std::string &a, const std::vector<uint16_t> &want){
                std::vector<uint16_t> back(want.size(), 0);
                zarr R(a);
                R.set_chunkInfo({0, 0, 0}, shp);
                return parallelReadZarr(R, back.data(), {0, 0, 0}, shp, shp, 16) == 0 && back == want;
            };
            const std::vector<std::string> names = {"caf\xc3\xa9 \xc2\xb5m", "\xe6\x97\xa5\xe6\x9c\xac"};
            for (const std::string &nm : names){
                for (int kind = 0; kind < 3; kind++){
                    // v2, v3, and v3 sharded (whose shards go through temporary files)
                    const std::string a = t + "/" + nm + "/a" + std::to_string(kind) + ".zarr";
                    try {
                        zarr W;
                        W.set_fileName(a);
                        if (kind) W.set_zarr_format(3);
                        W.set_dtype("<u2"); W.set_chunks({4, 4, 4}); W.set_shape(shp);
                        if (kind == 2){ W.set_shard(true); W.set_chunk_shape({2, 2, 2}); }
                        W.write_zarray();
                        W.set_chunkInfo({0, 0, 0}, shp);
                        if (parallelWriteZarr(W, data.data(), {0, 0, 0}, shp, shp, 16, true, false)){ fail("not written", a); continue; }
                        if (!std::filesystem::exists(utf8Path(a + (kind ? "/zarr.json" : "/.zarray")))){ fail("not where named", a); continue; }
                        if (!readsAs(a, data)){ fail("not read back", a); continue; }
                        zarr P(a);
                        P.set_chunkInfo(s0, e0);
                        if (parallelWriteZarr(P, part.data(), s0, e0, rs, 16, true, true, false) || !readsAs(a, after)){
                            fail("not written into by region", a);
                            continue;
                        }
                        if (!kind){
                            zarr(a).convert_to_v3();
                            if (!std::filesystem::exists(utf8Path(a + "/zarr.json")) || std::filesystem::exists(utf8Path(a + "/.zarray")) ||
                                !readsAs(a, after)) fail("not converted to v3", a);
                        }
                    }
                    catch (const std::string &e){ fail("threw " + e, a); }
                }
                // created (metadata only, as createZarrFile does), then written
                const std::string c = t + "/" + nm + "/created.zarr";
                try {
                    zarr Z;
                    Z.set_fileName(c); Z.set_dtype("<u2"); Z.set_chunks({4, 4, 4}); Z.set_shape(shp);
                    Z.write_zarray();
                    zarr W(c);
                    W.set_chunkInfo({0, 0, 0}, shp);
                    if (!std::filesystem::exists(utf8Path(c + "/.zarray")) || parallelWriteZarr(W, data.data(), {0, 0, 0}, shp, shp, 16, true, false) ||
                        !readsAs(c, data)) fail("not created where named", c);
                }
                catch (const std::string &e){ fail("threw " + e, c); }
            }
#ifdef _WIN32
            // a path whose bytes are not valid UTF-8 is read in the ANSI code page, as the library read every path
            // before: "caf\xe9 \xb5m" is "caf\xc3\xa9 \xc2\xb5m" in Windows-1252
            if (GetACP() == 1252){
                const std::string ansi = t + "/caf\xe9 \xb5m/ansi.zarr", same = t + "/" + names[0] + "/ansi.zarr";
                try {
                    zarr W;
                    W.set_fileName(ansi); W.set_dtype("<u2"); W.set_chunks({4, 4, 4}); W.set_shape(shp);
                    W.write_zarray();
                    W.set_chunkInfo({0, 0, 0}, shp);
                    if (parallelWriteZarr(W, data.data(), {0, 0, 0}, shp, shp, 16, true, false) ||
                        !std::filesystem::exists(utf8Path(same + "/.zarray")) || !readsAs(same, data) || !readsAs(ansi, data))
                        fail("not written and read in the ANSI code page", ansi);
                }
                catch (const std::string &e){ fail("threw " + e, ansi); }
            }
            else std::fprintf(stderr, "    (ANSI code page %u, not Windows-1252: its paths not checked)\n", GetACP());
#endif
            // and no folder of any other name made (the narrow functions made "caf\xc3\x83\xc2\xa9 \xc3\x82\xc2\xb5m")
            std::set<std::filesystem::path> want, got;
            for (const std::string &nm : names) want.insert(utf8Path(t + "/" + nm).filename());
            for (const auto &e : std::filesystem::directory_iterator(utf8Path(t), ec)) got.insert(e.path().filename());
            if (got != want) fail(std::to_string(got.size()) + " folders, not the " + std::to_string(want.size()) + " named", t);
            std::filesystem::remove_all(utf8Path(t), ec);
            return ok;
        });
    }

    // How the reader hands out and decodes chunks, and how the writer adds inner chunks
    // to shards. Every thin slab of an array is read with one thread (a chunk at a time)
    // and with eight (fewer chunks than threads take three steps, every thread decoding
    // pieces of the chunks); a blosc chunk is decoded only for the blocks that hold the
    // slices the region needs. A crop write into a shard keeps the bytes of the inner
    // chunks it does not touch. Reads and writes from several threads at once share
    // buffers and decoders kept between calls.
    {
        typedef std::vector<uint64_t> V;
        auto check = [&](const char* name, std::function<bool()> test){
            total++;
            bool ok = false;
            try { ok = test(); }
            catch (const std::string& e) { std::fprintf(stderr, "    exception: %s\n", e.c_str()); }
            catch (const std::exception& e) { std::fprintf(stderr, "    exception: %s\n", e.what()); }
            std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
            if (!ok) failures++;
        };
        struct Arr { std::string path; V shape; std::vector<uint16_t> data; };
        // A uint16 array with smooth data (so its blosc chunks hold several blocks)
        auto makeArr = [&](const std::string& name, int fmt, const V& shape, const V& chunks, const V& inner,
                           const char* order, const char* comp){
            Arr a{dir + "/rt_dec_" + name + ".zarr", shape, {}};
            std::error_code ec;
            std::filesystem::remove_all(a.path, ec);
            zarr Z;
            Z.set_fileName(a.path);
            if (fmt == 3) Z.set_zarr_format(3);
            const bool zstdCodec = std::string(comp) == "zstd-codec";
            Z.set_cname(zstdCodec ? "zstd" : comp); Z.set_clevel(1); Z.set_order(order); Z.set_chunks(chunks);
            Z.set_dtype("<u2"); Z.set_shape(shape);
            if (!inner.empty()){ Z.set_shard(true); Z.set_chunk_shape(inner); }
            Z.write_zarray();
            // "zstd-codec": a v2 array of the zstd codec itself (numcodecs' Zstd, as zarr-python
            // writes it) instead of blosc
            if (zstdCodec){
                json m;
                { std::ifstream f(a.path + "/.zarray"); m = json::parse(f); }
                m["compressor"] = {{"id", "zstd"}, {"level", 1}};
                std::ofstream(a.path + "/.zarray") << m.dump();
            }
            a.data.resize(shape[0]*shape[1]*shape[2]);
            for (uint64_t z = 0; z < shape[2]; z++) for (uint64_t y = 0; y < shape[1]; y++) for (uint64_t x = 0; x < shape[0]; x++)
                a.data[x + y*shape[0] + z*shape[0]*shape[1]] = (uint16_t)((x + 3*y + 7*z) % 997 + (x*y*z) % 3);
            zarr W(a.path);
            W.set_chunkInfo({0, 0, 0}, shape);
            if (parallelWriteZarr(W, a.data.data(), {0, 0, 0}, shape, shape, 16, true, false, false))
                throw std::string("write: ") + W.get_errString();
            return a;
        };
        // Region [s, e) of a read back, in F or C order, against the data
        auto regionOk = [&](const Arr& a, const V& s, const V& e, bool cOrder){
            const V rs = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
            std::vector<uint16_t> got(rs[0]*rs[1]*rs[2], 0);
            zarr Z(a.path);
            Z.set_chunkInfo(s, e);
            if (parallelReadZarr(Z, got.data(), s, e, rs, 16, true, false, cOrder)) return false;
            for (uint64_t z = 0; z < rs[2]; z++) for (uint64_t y = 0; y < rs[1]; y++) for (uint64_t x = 0; x < rs[0]; x++){
                const uint64_t i = cOrder ? z + rs[2]*(y + rs[1]*x) : x + rs[0]*(y + rs[1]*z);
                if (got[i] != a.data[(s[0]+x) + (s[1]+y)*a.shape[0] + (s[2]+z)*a.shape[0]*a.shape[1]]) return false;
            }
            return true;
        };
        const std::vector<Arr> arrs = {
            makeArr("zstd_C", 2, {70, 40, 36}, {32, 32, 32}, {}, "C", "zstd"),
            makeArr("lz4_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "lz4"),
            makeArr("shard_C", 3, {70, 40, 36}, {64, 64, 64}, {32, 32, 32}, "C", "zstd"),
            makeArr("gzip_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "gzip"),
        };
        const int maxThreads = omp_get_max_threads();

        check("region reads: every slab 1 to 20 elements thick near a chunk along each axis, F and C order, 1 and 8 threads", [&](){
            bool ok = true;
            for (int threads : {1, 8}){
                omp_set_num_threads(threads);
                for (const Arr& a : arrs) for (uint64_t d = 0; d < 3; d++){
                    const uint64_t lim = std::min<uint64_t>(a.shape[d], 36);
                    for (uint64_t lo = 0; lo < lim && ok; lo++) for (uint64_t hi = lo+1; hi <= std::min(lim, lo+20) && ok; hi++){
                        V s = {0, 0, 0}, e = a.shape;
                        s[d] = lo; e[d] = hi;
                        ok = regionOk(a, s, e, false) && regionOk(a, s, e, true);
                        if (!ok) std::fprintf(stderr, "    %s: axis %d [%d, %d) with %d threads\n", a.path.c_str(), (int)d, (int)lo, (int)hi, threads);
                    }
                }
                // and whole arrays, and boxes of one to eight chunks
                for (const Arr& a : arrs){
                    ok = ok && regionOk(a, {0, 0, 0}, a.shape, false) && regionOk(a, {0, 0, 0}, a.shape, true) &&
                         regionOk(a, {5, 3, 1}, {37, 35, 33}, false) && regionOk(a, {30, 30, 30}, {34, 34, 34}, true) &&
                         regionOk(a, {1, 0, 0}, {64, 40, 36}, false);
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        check("reads of chunks of 1 MB or more that do not spread evenly over the threads (decoded in pieces, copied in slabs), F and C order, 1, 8 and 16 threads", [&](){
            // 2 MB chunks: with 8 or 16 threads most regions below take the three steps (the
            // whole array, 18 chunks, in 3 or 2 groups), with one thread a chunk at a time.
            // Slices of 150x130 elements (39,000 bytes) are not held whole by blosc's
            // blocks: those chunks are decoded in pieces by the copies that need them
            const std::vector<Arr> big = {
                makeArr("big_zstd_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd"),
                makeArr("big_shard_C", 3, {300, 260, 70}, {256, 256, 64}, {128, 128, 64}, "C", "lz4"),
                makeArr("big_gzip_C", 2, {300, 260, 70}, {128, 128, 64}, {}, "C", "gzip"),
                makeArr("big_odd_lz4_F", 2, {300, 260, 70}, {150, 130, 64}, {}, "F", "lz4"),
                makeArr("big_odd_zstd_F", 2, {300, 260, 70}, {150, 130, 64}, {}, "F", "zstd"),
                makeArr("big_odd_shard_F", 3, {300, 260, 70}, {300, 260, 64}, {150, 130, 64}, "F", "zstd"),
            };
            const std::vector<std::pair<V, V>> regions = {
                {{0, 0, 0}, {300, 260, 70}}, {{0, 0, 0}, {128, 128, 64}}, {{5, 3, 1}, {250, 200, 69}},
                {{0, 0, 30}, {300, 260, 34}}, {{100, 0, 0}, {101, 260, 70}}, {{0, 127, 0}, {300, 129, 70}},
                {{120, 120, 60}, {136, 136, 70}}, {{299, 259, 69}, {300, 260, 70}}, {{64, 0, 0}, {192, 260, 70}},
            };
            bool ok = true;
            for (int threads : {1, 8, 16}){
                omp_set_num_threads(threads);
                for (const Arr& a : big) for (const auto& r : regions){
                    ok = ok && regionOk(a, r.first, r.second, false) && regionOk(a, r.first, r.second, true);
                    if (!ok){
                        std::fprintf(stderr, "    %s: [%d %d %d]-[%d %d %d] with %d threads\n", a.path.c_str(), (int)r.first[0], (int)r.first[1],
                                     (int)r.first[2], (int)r.second[0], (int)r.second[1], (int)r.second[2], threads);
                        break;
                    }
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        check("writes store the same bytes with 1, 8 and 16 threads (blosc's threads, given to calls of fewer chunks than threads, finish a chunk's blocks in any order)", [&](){
            // Every file of an array (its chunks or shards; the metadata is the same anyway)
            auto files = [&](const std::string& path){
                std::vector<std::pair<std::string, std::string>> out;
                for (const auto& e : std::filesystem::recursive_directory_iterator(path)){
                    if (!e.is_regular_file()) continue;
                    std::ifstream f(e.path(), std::ios::binary);
                    out.push_back({std::filesystem::relative(e.path(), path).string(), std::string(std::istreambuf_iterator<char>(f), {})});
                }
                std::sort(out.begin(), out.end());
                return out;
            };
            bool ok = true;
            // (one chunk of 160 blocks; 4 inner chunks of a shard; 2 chunks in C order; and
            // a Zarr v3 array whose chunks end in a crc32c checksum, as other writers can
            // make them, rewritten after its metadata says so)
            for (const auto& c : std::vector<std::pair<std::string, int>>{{"same_lz4", 1}, {"same_shard", 2}, {"same_zstd", 3}, {"same_crc", 4}}){
                std::vector<std::pair<std::string, std::string>> first;
                for (int threads : {1, 8, 16, 8, 16}){
                    omp_set_num_threads(threads);
                    const Arr a = c.second == 1 ? makeArr(c.first, 2, {150, 130, 64}, {150, 130, 64}, {}, "F", "lz4") :
                                  c.second == 2 ? makeArr(c.first, 3, {300, 260, 64}, {300, 260, 64}, {150, 130, 64}, "F", "lz4") :
                                  c.second == 3 ? makeArr(c.first, 2, {300, 130, 64}, {150, 130, 64}, {}, "C", "zstd") :
                                                  makeArr(c.first, 3, {150, 130, 64}, {150, 130, 64}, {}, "F", "lz4");
                    if (c.second == 4){
                        json m;
                        { std::ifstream f(a.path + "/zarr.json"); m = json::parse(f); }
                        m["codecs"].push_back({{"name", "crc32c"}});
                        std::ofstream(a.path + "/zarr.json") << m.dump();
                        zarr W(a.path);
                        W.set_chunkInfo({0, 0, 0}, a.shape);
                        if (!W.get_chunkChecksum() || parallelWriteZarr(W, const_cast<uint16_t*>(a.data.data()), {0, 0, 0}, a.shape, a.shape, 16, true, false, false)){
                            std::fprintf(stderr, "    %s: could not write with a crc32c codec\n", a.path.c_str());
                            ok = false;
                            break;
                        }
                    }
                    const auto got = files(a.path);
                    if (first.empty()) first = got;
                    else if (got != first){
                        std::fprintf(stderr, "    %s: other bytes with %d threads\n", a.path.c_str(), threads);
                        ok = false;
                    }
                    ok = ok && regionOk(a, {0, 0, 0}, a.shape, false);
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        check("writes of fewer chunks of 4 MB or more than threads (each put together by several threads): the same bytes and data with 1, 3, 8 and 16 threads, C and F order, v2 and v3, 1, 2 and 8 bytes an element, edge chunks, crop writes into them, all-zero chunks left out, a fill value of 7, written again with their buffers kept", [&](){
            auto files = [&](const std::string& path){
                std::vector<std::pair<std::string, std::string>> out;
                for (const auto& e : std::filesystem::recursive_directory_iterator(path)){
                    if (!e.is_regular_file()) continue;
                    std::ifstream f(e.path(), std::ios::binary);
                    out.push_back({std::filesystem::relative(e.path(), path).string(), std::string(std::istreambuf_iterator<char>(f), {})});
                }
                std::sort(out.begin(), out.end());
                return out;
            };
            struct Spec { const char* name; int fmt; const char* order; const char* dtype; uint64_t bytes; const char* comp; const char* fill; V shape, chunks; };
            // (chunks of 4.6 to 5.2 MB; the arrays' edges cut the last ones)
            const std::vector<Spec> specs = {
                {"help_u2_F", 2, "F", "<u2", 2, "zstd", "0", {300, 260, 70}, {256, 128, 70}},
                {"help_u2_C", 2, "C", "<u2", 2, "lz4", "0", {300, 260, 70}, {256, 128, 70}},
                {"help_u1_v3", 3, "C", "|u1", 1, "zstd", "0", {300, 260, 70}, {256, 260, 70}},
                {"help_f8_F", 2, "F", "<f8", 8, "gzip", "0", {200, 130, 40}, {128, 128, 40}},
                {"help_fill7", 2, "F", "<u2", 2, "zstd", "7", {300, 260, 70}, {256, 128, 70}},
            };
            // Bytes of n elements of b bytes: smooth values, all zero in the first chunk, and
            // in the chunk at the far corner zero but for its last element (in its last part)
            auto makeData = [&](const Spec& sp, int seed){
                const V& s = sp.shape;
                std::vector<uint8_t> d(s[0]*s[1]*s[2]*sp.bytes);
                // (the far corner's chunk starts at f)
                V f(3);
                for (int k = 0; k < 3; k++) f[k] = ((s[k]-1)/sp.chunks[k])*sp.chunks[k];
                for (uint64_t z = 0; z < s[2]; z++) for (uint64_t y = 0; y < s[1]; y++) for (uint64_t x = 0; x < s[0]; x++){
                    const uint64_t i = x + s[0]*(y + s[1]*z);
                    bool zero = x < sp.chunks[0] && y < sp.chunks[1] && z < sp.chunks[2];
                    zero = zero || (x >= f[0] && y >= f[1] && z >= f[2] && !(x == s[0]-1 && y == s[1]-1 && z == s[2]-1));
                    for (uint64_t b = 0; b < sp.bytes; b++)
                        d[i*sp.bytes+b] = zero ? 0 : (uint8_t)((x + 3*y + 7*z + 11*b + seed) % 251 + 1);
                }
                return d;
            };
            auto newArr = [&](const Spec& sp, const std::string& path){
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
                zarr Z;
                Z.set_fileName(path);
                if (sp.fmt == 3) Z.set_zarr_format(3);
                Z.set_cname(sp.comp); Z.set_clevel(1); Z.set_order(sp.order); Z.set_chunks(sp.chunks);
                Z.set_dtype(sp.dtype); Z.set_shape(sp.shape); Z.set_fill_value(sp.fill);
                Z.write_zarray();
            };
            auto writeBox = [&](const Spec& sp, const std::string& path, const std::vector<uint8_t>& d, const V& s, const V& e, bool crop){
                zarr W(path);
                W.set_chunkInfo(s, e);
                const V ws = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
                if (parallelWriteZarr(W, const_cast<uint8_t*>(d.data()), s, e, ws, 8*sp.bytes, true, crop))
                    throw std::string("write: ") + W.get_errString();
            };
            bool ok = true;
            for (const Spec& sp : specs){
                const std::string path = dir + "/rt_" + sp.name + ".zarr";
                const std::vector<uint8_t> d1 = makeData(sp, 0);
                // (a crop write's box, cutting every chunk, and its data)
                const V cs = {10, 20, 5}, ce = {sp.shape[0]-10, sp.shape[1]-10, sp.shape[2]-5};
                Spec box = sp;
                box.shape = {ce[0]-cs[0], ce[1]-cs[1], ce[2]-cs[2]};
                const std::vector<uint8_t> d2 = makeData(box, 5);
                std::vector<uint8_t> want = d1;
                for (uint64_t z = cs[2]; z < ce[2]; z++) for (uint64_t y = cs[1]; y < ce[1]; y++) for (uint64_t x = cs[0]; x < ce[0]; x++)
                    memcpy(&want[(x + sp.shape[0]*(y + sp.shape[1]*z))*sp.bytes],
                           &d2[((x-cs[0]) + box.shape[0]*((y-cs[1]) + box.shape[1]*(z-cs[2])))*sp.bytes], sp.bytes);
                auto readOk = [&](const std::vector<uint8_t>& expect){
                    std::vector<uint8_t> got(expect.size());
                    zarr Z(path);
                    Z.set_chunkInfo({0, 0, 0}, sp.shape);
                    return !parallelReadZarr(Z, got.data(), {0, 0, 0}, sp.shape, sp.shape, 8*sp.bytes, true, false, false) && got == expect;
                };
                std::vector<std::pair<std::string, std::string>> firstWhole, firstCrop;
                for (int threads : {1, 3, 8, 16}){
                    omp_set_num_threads(threads);
                    newArr(sp, path);
                    writeBox(sp, path, d1, {0, 0, 0}, sp.shape, false);
                    const auto whole = files(path);
                    if (firstWhole.empty()) firstWhole = whole;
                    const bool sameWhole = whole == firstWhole && readOk(d1);
                    // (again, with the buffers the pool kept from the write before)
                    writeBox(sp, path, d1, {0, 0, 0}, sp.shape, false);
                    const bool sameAgain = files(path) == firstWhole && readOk(d1);
                    writeBox(sp, path, d2, cs, ce, true);
                    const auto cropped = files(path);
                    if (firstCrop.empty()) firstCrop = cropped;
                    const bool sameCrop = cropped == firstCrop && readOk(want);
                    // (the metadata and every chunk file but the all-zero first chunk's where the
                    // fill value is zero; the far corner's chunk, zero but for its last element, is
                    // written)
                    uint64_t nChunks = 1;
                    for (int d = 0; d < 3; d++) nChunks *= (sp.shape[d]+sp.chunks[d]-1)/sp.chunks[d];
                    const bool zeroOut = whole.size() == (std::string(sp.fill) == "0" ? nChunks : nChunks+1);
                    if (!(sameWhole && sameAgain && sameCrop && zeroOut)){
                        std::fprintf(stderr, "    %s with %d threads:%s%s%s%s (%d files of %d chunks)\n", sp.name, threads, sameWhole ? "" : " whole write",
                                     sameAgain ? "" : " written again", sameCrop ? "" : " crop write", zeroOut ? "" : " all-zero chunk",
                                     (int)whole.size(), (int)nChunks);
                        for (const auto& f : whole) std::fprintf(stderr, "      %s\n", f.first.c_str());
                        ok = false;
                    }
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        check("reads of big chunks of the zstd codec itself (decoded a part at a time), regions in F and C order, 1, 8 and 16 threads", [&](){
            // A chunk's zstd frame rewritten: without its content size in its header (with a
            // window as big as its data instead, which a single-segment frame does not state),
            // or saying it has a checksum, with a wrong one after it
            auto rewriteFrame = [](const std::string& path, bool dropSize, bool badChecksum){
                std::string f;
                { std::ifstream in(path, std::ios::binary); f.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }
                static const size_t didBytes[4] = {0, 1, 2, 4};
                const uint8_t d = (uint8_t)f[4];
                const bool single = d & 0x20;
                const size_t fcsBytes = (d >> 6) == 0 ? (single ? 1 : 0) : (size_t)1 << (d >> 6);
                const size_t didAt = single ? 5 : 6, fcsAt = didAt + didBytes[d & 3];
                uint64_t size = 0;
                for (size_t i = 0; i < fcsBytes; i++) size |= (uint64_t)(uint8_t)f[fcsAt + i] << (8 * i);
                if (fcsBytes == 2) size += 256;
                std::string out = f.substr(0, 4);
                if (dropSize){
                    int log = 10;
                    while ((1ull << log) < size) log++;
                    out += (char)((d & 0x0f) | (badChecksum ? 0x04 : 0));
                    out += single ? std::string(1, (char)((log - 10) << 3)) : f.substr(5, 1);
                    out += f.substr(didAt, didBytes[d & 3]) + f.substr(fcsAt + fcsBytes);
                }
                else out += (char)(d | (badChecksum ? 0x04 : 0)) + f.substr(5);
                if (badChecksum) out += std::string(4, '\0');
                std::ofstream(path, std::ios::binary | std::ios::trunc) << out;
            };
            auto chunkFiles = [](const std::string& path){
                std::vector<std::string> files;
                for (const auto& f : std::filesystem::recursive_directory_iterator(path))
                    if (f.is_regular_file() && f.path().filename().string()[0] != '.') files.push_back(f.path().string());
                return files;
            };
            // 2 MB chunks; an F-order array read in F order and a C-order one in C order take
            // the streaming decoder (up to the region's last slice, or to the end of chunks
            // without their size in their headers), the other orders not
            std::vector<Arr> big = {
                makeArr("big_zstdcodec_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd-codec"),
                makeArr("big_zstdcodec_C", 2, {300, 260, 70}, {128, 128, 64}, {}, "C", "zstd-codec"),
                makeArr("big_zstdcodec_nosize_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd-codec"),
                makeArr("big_zstdcodec_nosize_C", 2, {300, 260, 70}, {128, 128, 64}, {}, "C", "zstd-codec"),
            };
            for (size_t i = 2; i < big.size(); i++) for (const std::string& f : chunkFiles(big[i].path)) rewriteFrame(f, true, false);
            const std::vector<std::pair<V, V>> regions = {
                {{0, 0, 0}, {300, 260, 70}}, {{0, 0, 0}, {128, 128, 64}}, {{5, 3, 1}, {250, 200, 69}},
                {{0, 0, 30}, {300, 260, 34}}, {{100, 0, 0}, {101, 260, 70}}, {{0, 127, 0}, {300, 129, 70}},
                {{120, 120, 60}, {136, 136, 70}}, {{299, 259, 69}, {300, 260, 70}}, {{64, 0, 0}, {192, 260, 70}},
                {{0, 0, 0}, {300, 260, 1}}, {{0, 0, 63}, {300, 260, 65}},
            };
            bool ok = true;
            for (int threads : {1, 8, 16}){
                omp_set_num_threads(threads);
                for (const Arr& a : big) for (const auto& r : regions){
                    ok = ok && regionOk(a, r.first, r.second, false) && regionOk(a, r.first, r.second, true);
                    if (!ok){
                        std::fprintf(stderr, "    %s: [%d %d %d]-[%d %d %d] with %d threads\n", a.path.c_str(), (int)r.first[0], (int)r.first[1],
                                     (int)r.first[2], (int)r.second[0], (int)r.second[1], (int)r.second[2], threads);
                        break;
                    }
                }
            }
            // A chunk is reported that is cut short, has junk for its frame header, or decodes
            // to more or fewer bytes than a chunk (from arrays of other chunk sizes, with its
            // size in its header or not), in reads of all of it or of a region that ends inside
            // it; and one whose checksum does not match, in a read to its end
            const Arr more = makeArr("big_zstdcodec_65", 2, {300, 260, 70}, {128, 128, 65}, {}, "F", "zstd-codec");
            const Arr fewer = makeArr("big_zstdcodec_63", 2, {300, 260, 70}, {128, 128, 63}, {}, "F", "zstd-codec");
            for (const std::string how : {"cut", "junk", "more", "fewer", "more_nosize", "fewer_nosize", "checksum"}){
                Arr a = makeArr("big_zstdcodec_" + how, 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd-codec");
                const std::string chunk = a.path + "/1/1/0";
                if (how == "cut") std::filesystem::resize_file(chunk, std::filesystem::file_size(chunk)/2);
                else if (how == "junk"){
                    // (its frame header)
                    std::fstream f(chunk, std::ios::binary | std::ios::in | std::ios::out);
                    const std::string junk(16, '\x5a');
                    f.write(junk.data(), (std::streamsize)junk.size());
                    ok = ok && f.good();
                }
                else if (how == "checksum") rewriteFrame(chunk, false, true);
                else{
                    // (with streams: std::filesystem::copy aborts in this program on macOS)
                    {
                        std::ifstream in((how[0] == 'm' ? more : fewer).path + "/1/1/0", std::ios::binary);
                        std::ofstream out(chunk, std::ios::binary | std::ios::trunc);
                        out << in.rdbuf();
                    }
                    if (how.find("nosize") != std::string::npos) rewriteFrame(chunk, true, false);
                }
                for (int threads : {1, 8, 16}) for (bool whole : {true, false}){
                    if (!whole && how == "checksum") continue;
                    omp_set_num_threads(threads);
                    const V e = whole ? a.shape : V{300, 260, 30};
                    std::vector<uint16_t> got(e[0]*e[1]*e[2]);
                    zarr Z(a.path);
                    Z.set_chunkInfo({0, 0, 0}, e);
                    const bool failed = parallelReadZarr(Z, got.data(), {0, 0, 0}, e, e, 16, true, false, false) != 0;
                    if (!failed) std::fprintf(stderr, "    zstd chunk %s: %s read did not fail with %d threads\n", how.c_str(),
                                              whole ? "whole" : "region", threads);
                    ok = ok && failed && Z.get_errString().find("Decompression error") != std::string::npos;
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        // zstd 1.6.0 (CVE-2026-124851): a frame decoded a part at a time, whose matches reach farther back
        // than the window its header declares, is reported. Such a frame is not one a conforming encoder
        // writes: older versions decoded it from the bytes the decoder still held in its buffer from earlier
        // in the frame, and a frame made for it could so copy bytes the decoder had held before, of earlier
        // chunks or never written, into the read's output with no error. Here the chunk (16 MiB of random
        // values repeating every 192 KiB, so that its matches reach 192 KiB back) is rewritten to declare a
        // window of 128 KiB: once the decoder's buffer has turned round, its matches reach beyond the window,
        // and the read fails. (The buffer is the size the biggest frame its thread decoded before needed, up
        // to 4.5 MB in this program, and turns round only in a frame bigger than it: hence 16 MiB. And three
        // chunks: fewer chunks than a quarter of the threads are decoded whole, each in one call, which reads
        // only what that call wrote.) The same chunks declaring a window of 256 KiB, which holds their
        // matches, read right.
        check("a chunk of the zstd codec itself whose matches reach beyond the window its frame declares is reported (zstd 1.6.0), 1 and 8 threads", [&](){
            const V shape = {256, 256, 384}, chunks = {256, 256, 128};
            auto make = [&](const std::string& name, int windowLog){
                Arr a{dir + "/rt_dec_" + name + ".zarr", shape, {}};
                std::error_code ec;
                std::filesystem::remove_all(a.path, ec);
                zarr Z;
                Z.set_fileName(a.path);
                Z.set_cname("zstd"); Z.set_clevel(1); Z.set_order("F"); Z.set_chunks(chunks);
                Z.set_dtype("<u2"); Z.set_shape(shape);
                Z.write_zarray();
                json m;
                { std::ifstream f(a.path + "/.zarray"); m = json::parse(f); }
                m["compressor"] = {{"id", "zstd"}, {"level", 3}};
                std::ofstream(a.path + "/.zarray") << m.dump();
                // random values, each the one 192 KiB before it after the first 192 KiB
                const uint64_t period = 98304;
                a.data.resize(shape[0]*shape[1]*shape[2]);
                std::mt19937 gen(20261201);
                for (uint64_t i = 0; i < period; i++) a.data[i] = (uint16_t)(gen() >> 16);
                for (uint64_t i = period; i < a.data.size(); i++) a.data[i] = a.data[i - period];
                zarr W(a.path);
                W.set_chunkInfo({0, 0, 0}, shape);
                if (parallelWriteZarr(W, a.data.data(), {0, 0, 0}, shape, shape, 16, true, false, false))
                    throw std::string("write: ") + W.get_errString();
                // Each frame (zstd's, not blosc's) rewritten without its content size, with a window
                // descriptor of 2^windowLog bytes instead of the single-segment flag
                for (const char* name : {"/0/0/0", "/0/0/1", "/0/0/2"}){
                const std::string chunk = a.path + name;
                std::string f;
                { std::ifstream in(chunk, std::ios::binary); f.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }
                if (f.size() < 8 || f.compare(0, 4, std::string("\x28\xb5\x2f\xfd", 4)) != 0)
                    throw std::string("the chunk is not a zstd frame");
                static const size_t didBytes[4] = {0, 1, 2, 4};
                const uint8_t d = (uint8_t)f[4];
                const bool single = d & 0x20;
                const size_t fcsBytes = (d >> 6) == 0 ? (single ? 1 : 0) : (size_t)1 << (d >> 6);
                const size_t didAt = single ? 5 : 6, fcsAt = didAt + didBytes[d & 3];
                std::string out = f.substr(0, 4);
                out += (char)(d & 0x07);
                out += (char)((windowLog - 10) << 3);
                out += f.substr(didAt, didBytes[d & 3]) + f.substr(fcsAt + fcsBytes);
                std::ofstream(chunk, std::ios::binary | std::ios::trunc) << out;
                }
                return a;
            };
            const Arr narrow = make("zstd_window_128k", 17), wide = make("zstd_window_256k", 18);
            bool ok = true;
            for (int threads : {1, 8}) for (const V& e : {shape, V{256, 256, 296}}){
                omp_set_num_threads(threads);
                std::vector<uint16_t> got(e[0]*e[1]*e[2]);
                zarr Z(narrow.path);
                Z.set_chunkInfo({0, 0, 0}, e);
                const bool failed = parallelReadZarr(Z, got.data(), {0, 0, 0}, e, e, 16, true, false, false) != 0;
                if (!failed) std::fprintf(stderr, "    matches beyond the frame's window: the read of [0 0 0]-[%d %d %d] did not fail with %d threads%s\n",
                                          (int)e[0], (int)e[1], (int)e[2], threads,
                                          std::equal(got.begin(), got.end(), narrow.data.begin()) ? " (it returned the data)" : "");
                ok = ok && failed && Z.get_errString().find("Decompression error") != std::string::npos;
                // (a window that holds its matches: reads right)
                if (!regionOk(wide, {0, 0, 0}, e, false)){
                    std::fprintf(stderr, "    a window of 256 KiB: the read of [0 0 0]-[%d %d %d] with %d threads failed or read wrong\n",
                                 (int)e[0], (int)e[1], (int)e[2], threads);
                    ok = false;
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        check("a damaged chunk in a read that decodes in pieces is reported, in any group of chunks, 1, 8 and 16 threads", [&](){
            bool ok = true;
            // (18 chunks: with 8 threads in 3 groups of 6, with 16 in 2 groups of 9.) An
            // uncompressed chunk cut short fails as it is read, while threads with nothing
            // to read wait to decode it.
            for (const char* name : {"0/0/0", "2/2/1"}){
                Arr a = makeArr("big_cut", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "none");
                std::filesystem::resize_file(a.path + "/" + name, 1000);
                for (int threads : {1, 8, 16}){
                    omp_set_num_threads(threads);
                    std::vector<uint16_t> got(a.data.size());
                    zarr Z(a.path);
                    Z.set_chunkInfo({0, 0, 0}, a.shape);
                    const bool failed = parallelReadZarr(Z, got.data(), {0, 0, 0}, a.shape, a.shape, 16, true, false, false) != 0;
                    if (!failed) std::fprintf(stderr, "    chunk %s cut short: read did not fail with %d threads\n", name, threads);
                    ok = ok && failed && Z.get_errString().find("Uncompressed chunk is 1000 bytes") != std::string::npos;
                }
            }
            for (const char* name : {"0/0/0", "1/1/0", "2/2/1"}){
                Arr a = makeArr("big_damaged", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd");
                {
                    // (its blosc header)
                    std::fstream f(a.path + "/" + name, std::ios::binary | std::ios::in | std::ios::out);
                    const std::string junk(16, '\x5a');
                    f.write(junk.data(), (std::streamsize)junk.size());
                    ok = ok && f.good();
                }
                for (int threads : {1, 8, 16}){
                    omp_set_num_threads(threads);
                    std::vector<uint16_t> got(a.data.size());
                    zarr Z(a.path);
                    Z.set_chunkInfo({0, 0, 0}, a.shape);
                    const bool failed = parallelReadZarr(Z, got.data(), {0, 0, 0}, a.shape, a.shape, 16, true, false, false) != 0;
                    if (!failed) std::fprintf(stderr, "    chunk %s damaged: read did not fail with %d threads\n", name, threads);
                    ok = ok && failed && Z.get_errString().find("Decompression error") != std::string::npos;
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        // A chunk whose stored bytes are not a whole chunk's is an error that names it, however it is decoded:
        // the rest of the chunk was read as what the thread's buffer held before (another chunk's elements)
        // where a blosc or gzip chunk decompressed to fewer bytes than a chunk. The arrays take each way a chunk
        // is decoded: whole and by blocks, big chunks in parts as they are copied and in pieces, chunks side by
        // side together (3 channels), inner chunks of shards; the regions are the whole array and the
        // first and last quarter of the chunk, and a region is written into it, which reads it first. The
        // chunk is the array's first; its first half and its second, as chunks of their own, are what an array
        // of its shape and of chunks half as long holds.
        struct Bad { const char* name; int fmt; V shape, chunks, inner; const char* order; const char* comp; };
        const std::vector<Bad> badArrs = {
            {"bad_lz4_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "lz4"},
            {"bad_zstd_C", 3, {70, 40, 36}, {32, 32, 32}, {}, "C", "zstd"},
            {"bad_zlib_C", 2, {70, 40, 36}, {32, 32, 32}, {}, "C", "zlib"},
            {"bad_gzip_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "gzip"},
            {"bad_gzip_C", 3, {70, 40, 36}, {32, 32, 32}, {}, "C", "gzip"},
            {"bad_codec_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "zstd-codec"},
            {"bad_none_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "none"},
            {"bad_shard_zstd_C", 3, {70, 40, 36}, {64, 64, 64}, {32, 32, 32}, "C", "zstd"},
            {"bad_shard_gzip_F", 2, {70, 40, 36}, {64, 64, 64}, {32, 32, 32}, "F", "gzip"},
            {"bad_big_zstd_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd"},
            {"bad_big_lz4_C", 3, {300, 260, 70}, {128, 128, 64}, {}, "C", "lz4"},
            {"bad_big_odd_F", 2, {300, 260, 70}, {150, 130, 64}, {}, "F", "lz4"},
            {"bad_big_gzip_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "gzip"},
            {"bad_big_codec_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "zstd-codec"},
            {"bad_big_none_F", 2, {300, 260, 70}, {128, 128, 64}, {}, "F", "none"},
            {"bad_big_shard_F", 3, {300, 260, 70}, {256, 256, 64}, {128, 128, 64}, "F", "lz4"},
            {"bad_side_lz4_F", 2, {3, 130, 70}, {1, 64, 64}, {}, "F", "lz4"},
            {"bad_side_gzip_F", 2, {3, 130, 70}, {1, 64, 64}, {}, "F", "gzip"},
            {"bad_side_big_F", 2, {3, 1024, 600}, {1, 1024, 512}, {}, "F", "zstd"},
        };
        typedef std::vector<uint8_t> Bytes;
        auto bytesOf = [](const std::string& f){
            std::ifstream in(f, std::ios::binary);
            return Bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        };
        auto toFile = [](const std::string& f, const Bytes& b){
            std::ofstream(f, std::ios::binary | std::ios::trunc).write((const char*)b.data(), (std::streamsize)b.size());
        };
        auto firstFile = [](const Bad& c, const Arr& a){ return a.path + (c.fmt == 3 ? "/c/0/0/0" : "/0/0/0"); };
        // The first chunk's file with b as the chunk's stored bytes (good: the file as written): the file itself, or
        // the shard with b after its chunks and in its index
        auto fileWith = [](const Bad& c, const Bytes& good, const Bytes& b){
            if (c.inner.empty()) return b;
            const uint64_t entries = 16*(c.chunks[0]/c.inner[0])*(c.chunks[1]/c.inner[1])*(c.chunks[2]/c.inner[2]);
            const uint64_t at = good.size() - entries - 4, first[2] = {at, b.size()};
            Bytes out(good.begin(), good.begin() + at), index(good.begin() + at, good.end() - 4);
            std::memcpy(index.data(), first, 16);
            const uint32_t crc = crc32c(index.data(), index.size());
            out.insert(out.end(), b.begin(), b.end());
            out.insert(out.end(), index.begin(), index.end());
            out.insert(out.end(), (const uint8_t*)&crc, (const uint8_t*)&crc + 4);
            return out;
        };
        // The stored bytes of the first chunk's halves (parts 2), or quarters (4)
        auto partsOf = [&](const Bad& c, uint64_t parts){
            Bad d = c;
            d.shape = d.chunks = c.inner.empty() ? c.chunks : c.inner;
            d.inner.clear();
            const int slow = c.order[0] == 'F' ? 2 : 0;
            d.chunks[slow] /= parts;
            const Arr a = makeArr("bad_parts", 2, d.shape, d.chunks, {}, d.order, d.comp);
            std::vector<Bytes> out;
            for (uint64_t k = 0; k < parts; k++) out.push_back(bytesOf(a.path + (slow ? "/0/0/" + std::to_string(k) : "/" + std::to_string(k) + "/0/0")));
            return out;
        };
        // Whether every read that takes in the first chunk fails with an error that names it and holds text, a write
        // of a region of it too, with the array's files as they were, and the array's last chunk still reads
        auto refused = [&](const Bad& c, const Arr& a, const std::string& what, const char* text){
            bool ok = true;
            auto named = [&](const std::string& e){
                return (e.find("0.0.0") != std::string::npos || e.find("0/0/0") != std::string::npos) && e.find(a.path) != std::string::npos;
            };
            const V& ch = c.inner.empty() ? c.chunks : c.inner;
            const int slow = c.order[0] == 'F' ? 2 : 0;
            V lo = {0, 0, 0}, hi = ch, from = {0, 0, 0}, to = ch;
            if (ch[0] == 1) hi[0] = to[0] = a.shape[0];   // (chunks side by side: all of them)
            hi[slow] = ch[slow]/4;
            from[slow] = ch[slow] - ch[slow]/4;
            for (int threads : {1, 8, 16}) for (bool ctx : {true, false}) for (bool cOrder : {false, true})
            for (const auto& r : std::vector<std::pair<V, V>>{{{0, 0, 0}, a.shape}, {lo, hi}, {from, to}}){
                omp_set_num_threads(threads);
                const V &s = r.first, &e = r.second, rs = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
                std::vector<uint16_t> got(rs[0]*rs[1]*rs[2]);
                zarr Z(a.path);
                Z.set_chunkInfo(s, e);
                const bool failed = parallelReadZarr(Z, got.data(), s, e, rs, 16, ctx, false, cOrder) != 0;
                const std::string why = failed ? Z.get_errString() : "no error";
                if (failed && named(why) && why.find(text) != std::string::npos) continue;
                std::fprintf(stderr, "    %s, %s: read of [%d %d %d]-[%d %d %d], %s order, %d threads%s: %s\n", c.name, what.c_str(), (int)s[0],
                             (int)s[1], (int)s[2], (int)e[0], (int)e[1], (int)e[2], cOrder ? "C" : "F", threads, ctx ? "" : ", no contexts", why.c_str());
                ok = false;
            }
            omp_set_num_threads(maxThreads);
            auto files = [&]{
                std::set<std::pair<std::string, Bytes>> out;
                for (const auto& f : std::filesystem::recursive_directory_iterator(a.path))
                    out.insert({f.path().string(), f.is_regular_file() ? bytesOf(f.path().string()) : Bytes()});
                return out;
            };
            const auto before = files();
            for (bool uuid : {true, false}){
                const V s = {0, 1, 1}, e = {1, 3, 4};
                std::vector<uint16_t> B(6, 9);
                zarr Z(a.path);
                Z.set_chunkInfo(s, e);
                const bool failed = parallelWriteZarr(Z, B.data(), s, e, {1, 2, 3}, 16, uuid, true, false) != 0;
                const std::string why = failed ? Z.get_errString() : "no error";
                // (a write names the chunk, or its shard)
                if (failed && (why.find("0.0.0") != std::string::npos || why.find("0/0/0") != std::string::npos) && files() == before) continue;
                std::fprintf(stderr, "    %s, %s: a region write%s: %s\n", c.name, what.c_str(), files() == before ? "" : " changed the array's files", why.c_str());
                ok = false;
            }
            V last = {0, 0, 0};
            for (int d = 0; d < 3; d++) last[d] = (a.shape[d]-1)/ch[d]*ch[d];
            if (!regionOk(a, last, a.shape, false)){
                std::fprintf(stderr, "    %s, %s: the array's last chunk did not read right\n", c.name, what.c_str());
                ok = false;
            }
            return ok;
        };

        check("a blosc, gzip or zstd chunk that decompresses to fewer bytes than a chunk is reported, with the bytes it gave, not read; one of two gzip members that make a whole chunk reads", [&](){
            // (no bytes at all: what blosc makes of them is a header alone)
            const Bytes noBlosc = {2, 1, 0x33, 1, 0, 0, 0, 0, 1, 0, 0, 0, 16, 0, 0, 0};
            const Bytes noGzip = {0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            bool ok = true;
            for (const Bad& c : badArrs){
                const std::string comp = c.comp;
                if (comp == "none") continue;
                Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                const V& ch = c.inner.empty() ? c.chunks : c.inner;
                const uint64_t sB = 2*ch[0]*ch[1]*ch[2];
                const Bytes good = bytesOf(firstFile(c, a));
                const std::vector<Bytes> half = partsOf(c, 2), quarter = partsOf(c, 4);
                auto gives = [&](uint64_t n){ return std::to_string(n) + " bytes instead of " + std::to_string(sB); };
                toFile(firstFile(c, a), fileWith(c, good, half[0]));
                ok = refused(c, a, "half a chunk", gives(sB/2).c_str()) && ok;
                if (comp != "zstd-codec"){
                    toFile(firstFile(c, a), fileWith(c, good, comp == "gzip" ? noGzip : noBlosc));
                    ok = refused(c, a, "a chunk of no bytes", gives(0).c_str()) && ok;
                }
                if (comp != "gzip") continue;
                Bytes two = quarter[0];
                two.insert(two.end(), quarter[1].begin(), quarter[1].end());
                toFile(firstFile(c, a), fileWith(c, good, two));
                ok = refused(c, a, "two gzip members of a quarter each", gives(sB/2).c_str()) && ok;
                two = half[0];
                two.insert(two.end(), half[1].begin(), half[1].end());
                toFile(firstFile(c, a), fileWith(c, good, two));
                for (int threads : {1, 8, 16}){
                    omp_set_num_threads(threads);
                    if (regionOk(a, {0, 0, 0}, a.shape, false) && regionOk(a, {0, 1, 1}, {1, 30, 31}, true)) continue;
                    std::fprintf(stderr, "    %s: two gzip members that make a whole chunk did not read right with %d threads\n", c.name, threads);
                    ok = false;
                }
                omp_set_num_threads(maxThreads);
                // (and written into)
                std::vector<uint16_t> B(6, 9);
                zarr Z(a.path);
                Z.set_chunkInfo({0, 1, 1}, {1, 3, 4});
                if (parallelWriteZarr(Z, B.data(), {0, 1, 1}, {1, 3, 4}, {1, 2, 3}, 16, true, true, false)) throw std::string("write: ") + Z.get_errString();
                for (uint64_t z = 1; z < 4; z++) for (uint64_t y = 1; y < 3; y++) a.data[y*a.shape[0] + z*a.shape[0]*a.shape[1]] = 9;
                if (!regionOk(a, {0, 0, 0}, a.shape, false)){
                    std::fprintf(stderr, "    %s: a region written into a chunk of two gzip members did not read right\n", c.name);
                    ok = false;
                }
            }
            return ok;
        });

        check("a chunk of no stored bytes, or cut short after a few, in its middle or by its last byte, is reported, not read, and so is a folder in a chunk file's place", [&](){
            bool ok = true;
            for (const Bad& c : badArrs){
                const Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                const Bytes good = bytesOf(firstFile(c, a));
                Bytes chunk = good;
                if (!c.inner.empty()){
                    uint64_t e[2];
                    const uint64_t entries = 16*(c.chunks[0]/c.inner[0])*(c.chunks[1]/c.inner[1])*(c.chunks[2]/c.inner[2]);
                    std::memcpy(e, good.data() + good.size() - entries - 4, 16);
                    chunk.assign(good.begin() + e[0], good.begin() + e[0] + e[1]);
                }
                for (uint64_t n : {(uint64_t)0, (uint64_t)5, (uint64_t)14, (uint64_t)chunk.size()/2, (uint64_t)chunk.size()-1}){
                    toFile(firstFile(c, a), fileWith(c, good, Bytes(chunk.begin(), chunk.begin() + n)));
                    ok = refused(c, a, "cut to " + std::to_string(n) + " of " + std::to_string(chunk.size()) + " bytes", "") && ok;
                }
                std::filesystem::remove(firstFile(c, a));
                std::filesystem::create_directory(firstFile(c, a));
                ok = refused(c, a, "a folder", "") && ok;
            }
            return ok;
        });

        // Chunks with blosc2's own 32-byte header (cpp-zarr and c-blosc do not write them), made here byte by byte: a
        // special one (1 all zeros, 2 NaNs, 3 one repeated value, 4 no values), or the array's data d in blocks of bs
        // bytes stored as they are after the filters: delta, then a shuffle of items of group bytes (0: the item size);
        // with header 16, those with the 16-byte header, which has a bit for delta too
        auto blosc2Chunk = [](const Bytes& d, uint32_t bs, uint8_t ts, int special, bool delta, bool shuffle, uint8_t group, uint32_t header = 32){
            Bytes c(header, 0);
            auto put = [&](size_t at, uint32_t v){ std::memcpy(c.data() + at, &v, 4); };
            c[0] = 5; c[1] = 1; c[2] = 0x5; c[3] = ts;
            put(4, (uint32_t)d.size()); put(8, bs);
            if (special){
                c[31] = (uint8_t)(special << 4);
                if (special == 3) c.insert(c.end(), d.begin(), d.begin() + ts);
                put(12, (uint32_t)c.size());
                return c;
            }
            c[2] |= 0x10 | (1 << 5);   // (one stream a block; lz4)
            if (header == 16) c[2] = 0x10 | (1 << 5) | (delta ? 0x8 : 0) | (shuffle ? 0x1 : 0);
            else {
                if (delta) c[16+4] = 3;
                if (shuffle){ c[16+5] = 1; c[24+5] = group; }
            }
            const uint32_t n = (uint32_t)(d.size()/bs), g = group ? group : ts;
            c.resize(header + 4*n);
            for (uint32_t b = 0; b < n; b++){
                put(header + 4*b, (uint32_t)c.size());
                Bytes x(d.begin() + (size_t)b*bs, d.begin() + (size_t)(b+1)*bs);
                if (delta) for (uint32_t i = b ? 0 : ts; i < bs; i++) x[i] ^= b ? d[i] : d[i - ts];
                Bytes y = x;
                if (shuffle) for (uint32_t i = 0; i < bs/g; i++) for (uint32_t k = 0; k < g; k++) y[k*(bs/g) + i] = x[i*g + k];
                c.insert(c.end(), (const uint8_t*)&bs, (const uint8_t*)&bs + 4);
                c.insert(c.end(), y.begin(), y.end());
            }
            put(12, (uint32_t)c.size());
            return c;
        };
        const std::vector<Bad> goodArrs = {
            {"b2_lz4_F", 2, {70, 40, 36}, {32, 32, 32}, {}, "F", "lz4"},
            {"b2_zstd_C", 3, {70, 40, 36}, {32, 32, 32}, {}, "C", "zstd"},
            {"b2_big_lz4_F", 2, {130, 250, 70}, {128, 128, 64}, {}, "F", "lz4"},
            {"b2_big_zlib_C", 3, {130, 250, 70}, {128, 128, 64}, {}, "C", "zlib"},
            {"b2_big_shard_F", 3, {130, 250, 70}, {256, 256, 64}, {128, 128, 64}, "F", "zstd"},
            {"b2_side_big_F", 2, {2, 1024, 600}, {1, 1024, 512}, {}, "F", "blosclz"},
        };
        // Reads of all of an array and of a part of each of its chunks, with and without contexts, in both orders:
        // whether they fail (fails), or give its data
        auto readsAre = [&](const Bad& c, const Arr& a, bool fails, const std::string& what, const std::vector<bool>& contexts = {true, false}){
            const V& ch = c.inner.empty() ? c.chunks : c.inner;
            const int slow = c.order[0] == 'F' ? 2 : 0;
            V s = {0, 0, 0}, e = a.shape;
            s[slow] = ch[slow]/3;
            e[slow] = ch[slow]/2;
            bool ok = true;
            for (int threads : {1, 8}) for (bool ctx : contexts) for (bool cOrder : {false, true}) for (bool part : {false, true}){
                omp_set_num_threads(threads);
                const V from = part ? s : V{0, 0, 0}, to = part ? e : a.shape, rs = {to[0]-from[0], to[1]-from[1], to[2]-from[2]};
                std::vector<uint16_t> got(rs[0]*rs[1]*rs[2], 0xABCD);
                zarr Z(a.path);
                Z.set_chunkInfo(from, to);
                const bool failed = parallelReadZarr(Z, got.data(), from, to, rs, 16, ctx, false, cOrder) != 0;
                uint64_t wrong = 0;
                if (!failed) for (uint64_t z = 0; z < rs[2]; z++) for (uint64_t y = 0; y < rs[1]; y++) for (uint64_t x = 0; x < rs[0]; x++)
                    wrong += got[cOrder ? z + rs[2]*(y + rs[1]*x) : x + rs[0]*(y + rs[1]*z)] !=
                             a.data[(from[0]+x) + (from[1]+y)*a.shape[0] + (from[2]+z)*a.shape[0]*a.shape[1]];
                if (failed == fails && !wrong) continue;
                std::fprintf(stderr, "    %s, %s: %s read, %s order, %d threads%s: %s, %llu elements wrong\n", c.name, what.c_str(), part ? "part" : "whole",
                             cOrder ? "C" : "F", threads, ctx ? "" : ", no contexts", failed ? Z.get_errString().c_str() : "no error", (unsigned long long)wrong);
                ok = false;
            }
            omp_set_num_threads(maxThreads);
            return ok;
        };
        // The first chunk's bytes as its codec gets them, from or into the array's data
        auto chunkBytes = [](const Bad& c, Arr& a, Bytes& d, bool into){
            const V& ch = c.inner.empty() ? c.chunks : c.inner;
            d.resize(2*ch[0]*ch[1]*ch[2]);
            for (uint64_t z = 0; z < ch[2]; z++) for (uint64_t y = 0; y < ch[1]; y++) for (uint64_t x = 0; x < ch[0]; x++){
                uint8_t* const p = d.data() + 2*(c.order[0] == 'F' ? x + ch[0]*(y + ch[1]*z) : z + ch[2]*(y + ch[1]*x));
                uint16_t& v = a.data[x + y*a.shape[0] + z*a.shape[0]*a.shape[1]];
                if (into) std::memcpy(&v, p, 2); else std::memcpy(p, &v, 2);
            }
        };
        std::vector<Arr> goods;
        // (goodArrs' first four)
        for (const Bad& c : goodArrs) if (c.inner.empty() && c.chunks[0] > 1) goods.push_back(makeArr(std::string(c.name) + "_good", c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp));
        auto goodsRead = [&](const std::string& after){
            bool ok = true;
            for (size_t i = 0; i < goods.size(); i++) ok = readsAre(goodArrs[i], goods[i], false, "after " + after, {true}) && ok;
            return ok;
        };

        check("chunks with blosc2's own header (special values, filters with settings, delta) read right, and so do the chunks read after them, in the same array and in others; one marked as holding no values is an error", [&](){
            struct Kind { const char* name; uint8_t ts; int special; bool delta, shuffle; uint8_t group; uint32_t header; };
            const std::vector<Kind> kinds = {
                {"all zeros", 2, 1, false, false, 0, 32}, {"NaNs", 4, 2, false, false, 0, 32}, {"one repeated value", 2, 3, false, false, 0, 32},
                {"no values", 2, 4, false, false, 0, 32}, {"a shuffle", 2, 0, false, true, 0, 32}, {"a shuffle by 4 bytes", 2, 0, false, true, 4, 32},
                {"delta", 2, 0, true, false, 0, 32}, {"delta and a shuffle", 2, 0, true, true, 0, 32},
                {"delta, 16-byte header", 2, 0, true, false, 0, 16}, {"delta and a shuffle, 16-byte header", 2, 0, true, true, 0, 16},
            };
            bool ok = true;
            for (const Bad& c : goodArrs) for (const Kind& k : kinds){
                Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                Bytes d;
                chunkBytes(c, a, d, false);
                const uint8_t nan[4] = {0, 0, 0xc0, 0x7f};
                if (k.special) for (size_t i = 0; i < d.size(); i++) d[i] = k.special == 1 ? 0 : k.special == 2 ? nan[i%4] : (uint8_t)(7 + i%2);
                toFile(firstFile(c, a), fileWith(c, bytesOf(firstFile(c, a)), blosc2Chunk(d, d.size() > (1 << 20) ? 32768 : 16384, k.ts, k.special, k.delta, k.shuffle, k.group, k.header)));
                chunkBytes(c, a, d, true);
                ok = readsAre(c, a, k.special == 4, k.name) && ok;
                ok = goodsRead(std::string(c.name) + ", " + k.name) && ok;
                if (k.special != 4) continue;
                // (a write into part of it reads it first)
                zarr Z(a.path);
                Z.set_chunkInfo({0, 1, 1}, {1, 3, 4});
                std::vector<uint16_t> B(6, 9);
                if (parallelWriteZarr(Z, B.data(), {0, 1, 1}, {1, 3, 4}, {1, 2, 3}, 16, true, true, false)) continue;
                std::fprintf(stderr, "    %s: a region write into a chunk of no values gave no error\n", c.name);
                ok = false;
            }
            return ok;
        });

        check("the arrays read after a small blosc chunk with a flipped bit read right, whether that chunk gave an error or other values", [&](){
            // (the bit makes the header blosc2's, whose byte 31, a value's low byte here, says whether the chunk is a
            // special one; such a chunk of these reads as zeros or as one value, without an error)
            std::mt19937 rng(5);
            int wrong = 0, special = 0, quiet = 0, k = 0;
            omp_set_num_threads(1);
            for (const V& s : {V{32, 32, 32}, V{64, 64, 32}, V{64, 64, 64}}) for (int i = 0; i < 16; i++, k++){
                const Bad c = {"b2_small", 2, s, s, {}, "F", "lz4"};
                Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                for (uint16_t& v : a.data) v = (uint16_t)(1000 + rng()%256);
                zarr Z(a.path);
                Z.set_chunkInfo({0, 0, 0}, s);
                if (parallelWriteZarr(Z, a.data.data(), {0, 0, 0}, s, s, 16, true, false, false)) throw std::string("write: ") + Z.get_errString();
                Bytes chunk = bytesOf(firstFile(c, a));
                chunk[2] ^= 0x04;
                special += (chunk[2] & 0x5) == 0x5 && ((chunk[31] >> 4) & 7) >= 1 && ((chunk[31] >> 4) & 7) <= 3;
                toFile(firstFile(c, a), chunk);
                std::vector<uint16_t> got(a.data.size());
                zarr R(a.path);
                R.set_chunkInfo({0, 0, 0}, s);
                quiet += !parallelReadZarr(R, got.data(), {0, 0, 0}, s, s, 16, true, false, false);
                const Arr& g = goods[k%goods.size()];
                if (!regionOk(g, {0, 0, 0}, {32, 32, g.shape[2]}, false)) wrong++;
            }
            omp_set_num_threads(maxThreads);
            if (!wrong && special) return true;
            std::fprintf(stderr, "    %d of %d good reads were wrong; %d of the damaged chunks were special ones, %d gave no error\n", wrong, k, special, quiet);
            return false;
        });

        check("good arrays read again and again in two threads read right while a third reads a damaged chunk and chunks in blosc2's own format", [&](){
            // (each read takes a context from the pool, which can be one that another thread's read has just given back;
            // a read that began after that one can get it too, from the third thread's read; and after the third thread
            // has ended, reads in this thread and in a new one)
            const Bad c = goodArrs[2];
            std::vector<Arr> odd;
            for (int k = 0; k < 3; k++){
                Arr a = makeArr("b2_beside" + std::to_string(k), c.fmt, c.chunks, c.chunks, c.inner, c.order, c.comp);
                Bytes chunk = bytesOf(firstFile(c, a)), d;
                chunkBytes(c, a, d, false);
                if (k == 0) chunk[2] ^= 0x04;
                if (k == 1) std::fill(d.begin(), d.end(), (uint8_t)0);
                if (k) chunk = blosc2Chunk(d, 32768, 2, k == 1 ? 1 : 0, false, true, k == 1 ? 0 : 4);
                chunkBytes(c, a, d, true);
                toFile(firstFile(c, a), chunk);
                odd.push_back(a);
            }
            std::atomic<bool> done{false};
            std::atomic<int> wrongGood{0}, wrongOdd{0}, others{0}, goodReads{0};
            std::thread other([&]{
                omp_set_num_threads(1);
                while (!done) for (int k = 0; k < 3; k++){
                    if (regionOk(odd[k], {0, 0, 0}, odd[k].shape, false) != (k > 0)) wrongOdd++;
                    others++;
                }
            });
            auto good = [&](int thread){
                omp_set_num_threads(1);
                // (at least 200, and until the third thread has read each of its arrays twice, which a busy machine may start late)
                for (int k = 0; k < 200 || (others < 6 && k < 100000); k++){
                    const Arr& a = goods[(k + thread)%2 ? 0 : 2];
                    if (!regionOk(a, {0, 0, 0}, {32, 32, a.shape[2]}, false)) wrongGood++;
                    goodReads++;
                }
            };
            std::thread good0(good, 0), good1(good, 1);
            good0.join();
            good1.join();
            done = true;
            other.join();
            const int beside = wrongGood;
            auto after = [&]{
                omp_set_num_threads(1);
                for (int g : {0, 2}) if (!regionOk(goods[g], {0, 0, 0}, {32, 32, goods[g].shape[2]}, false)) wrongGood++;
            };
            after();
            omp_set_num_threads(maxThreads);
            std::thread(after).join();
            if (!wrongGood && !wrongOdd && others >= 6) return true;
            std::fprintf(stderr, "    %d of %d good reads were wrong beside %d others (%d of them not as they should be), and %d of 4 after them\n", beside, goodReads.load(), others.load(), wrongOdd.load(), wrongGood - beside);
            return false;
        });

#ifdef __linux__
        check("a read without contexts of chunks with blosc2's own header starts no threads for each of them", [&](){
            // (each of the 8 reading threads started 8 more for its chunk, up to 64 at a time)
            const Bad c = {"b2_threads", 2, {256, 256, 128}, {64, 64, 64}, {}, "F", "lz4"};
            Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
            Bytes d;
            chunkBytes(c, a, d, false);
            const Bytes chunk = blosc2Chunk(d, 32768, 2, 0, false, true, 0);
            for (int z = 0; z < 2; z++) for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++)
                toFile(a.path + "/" + std::to_string(x) + "/" + std::to_string(y) + "/" + std::to_string(z), chunk);
            for (uint64_t z = 0; z < 128; z++) for (uint64_t y = 0; y < 256; y++) for (uint64_t x = 0; x < 256; x++)
                a.data[x + 256*(y + 256*z)] = a.data[x%64 + 256*(y%64 + 256*(z%64))];
            auto threads = []{
                int k = 0;
                std::error_code ec;
                for (std::filesystem::directory_iterator it("/proc/self/task", ec), end; !ec && it != end; it.increment(ec)) k++;
                return k;
            };
            omp_set_num_threads(8);
            std::vector<uint16_t> got(a.data.size());
            auto read = [&]{
                zarr Z(a.path);
                Z.set_chunkInfo({0, 0, 0}, a.shape);
                return !parallelReadZarr(Z, got.data(), {0, 0, 0}, a.shape, a.shape, 16, false, false, false) && got == a.data;
            };
            bool ok = read();
            const int before = threads();
            std::atomic<bool> done{false};
            std::atomic<int> most{0}, counts{0};
            std::thread counter([&]{
                while (!done){
                    most = std::max(most.load(), threads());
                    counts++;
                }
            });
            for (int k = 0; k < 20 || (k < 2000 && counts < 200); k++) ok = read() && ok;
            done = true;
            counter.join();
            omp_set_num_threads(maxThreads);
            // (the counter, the team where it was not there before, and blosc's own 8)
            if (ok && most <= before + 1 + 8 + 8) return true;
            std::fprintf(stderr, "    %s; at most %d threads in %d counts, %d before\n", ok ? "read right" : "read wrong", most.load(), counts.load(), before);
            return false;
        });
#endif

        check("a blosc chunk with a flipped bit in its header's flags (blosc2's header; stored as it is), or too short for its number of blocks, is an error, and the chunks read after it read right", [&](){
            bool ok = true;
            {
                // (a chunk of one value, a few KB, whose block size says 64 bytes: 32768 blocks)
                const Bad c = {"b2_blocks", 2, {128, 128, 64}, {128, 128, 64}, {}, "F", "lz4"};
                Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                std::fill(a.data.begin(), a.data.end(), (uint16_t)7);
                zarr Z(a.path);
                Z.set_chunkInfo({0, 0, 0}, a.shape);
                if (parallelWriteZarr(Z, a.data.data(), {0, 0, 0}, a.shape, a.shape, 16, true, false, false)) throw std::string("write: ") + Z.get_errString();
                Bytes chunk = bytesOf(firstFile(c, a));
                const uint32_t bs = 64;
                std::memcpy(chunk.data() + 8, &bs, 4);
                toFile(firstFile(c, a), chunk);
                ok = chunk.size() < 4*32768 && readsAre(c, a, true, "a block size of 64 bytes") && goodsRead("a block size of 64 bytes");
            }
            for (const char* comp : {"lz4", "zstd", "blosclz", "zlib"}) for (Bad c : goodArrs) for (uint8_t bit : {0x04, 0x02}){
                c.comp = comp;
                const Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                const Bytes good = bytesOf(firstFile(c, a));
                Bytes chunk = good;
                if (!c.inner.empty()){
                    uint64_t e[2];
                    std::memcpy(e, good.data() + good.size() - 16*(c.chunks[0]/c.inner[0])*(c.chunks[1]/c.inner[1])*(c.chunks[2]/c.inner[2]) - 4, 16);
                    chunk.assign(good.begin() + e[0], good.begin() + e[0] + e[1]);
                }
                if ((chunk[2] & 0x7) != 1){
                    std::fprintf(stderr, "    %s, %s: the chunk is not shuffled and compressed\n", c.name, comp);
                    ok = false;
                    continue;
                }
                chunk[2] ^= bit;
                toFile(firstFile(c, a), fileWith(c, good, chunk));
                const std::string what = std::string(comp) + ", bit " + std::to_string(bit) + " flipped";
                ok = readsAre(c, a, true, what) && ok;
                ok = goodsRead(std::string(c.name) + ", " + what) && ok;
            }
            return ok;
        });

        check("a blosc chunk whose header does not fit its bytes (a decoded size below zero and a dictionary; a repeated value past its end), or whose codec is not one of the library's, is an error, and the chunks read after it read right", [&](){
            // (with blosc2's own header. The first kind is refused from the header alone: the place its dictionary's size
            // would be read at, 4 bytes for each of its blocks, lies up to 1 GB before the chunk. The second is marked
            // as left on disk, which keeps blosc2 from comparing its size with the bytes there are. The third is sound, in
            // a codec that blosc2 has beside blosc's five and that trusts what the chunk says: blocks of rows of 128 bytes
            // in cells of 4 x 4, each cell one repeated value)
            struct Fault { std::string what; int32_t nbytes, blocksize; uint8_t codec; };
            std::vector<Fault> faults;
            for (int32_t mb : {1, 16, 256, 1024}) faults.push_back({"a dictionary " + std::to_string(mb) + " MB before the chunk", -(mb << 18)*4, 4, 0});
            faults.push_back({"a repeated value past the end", 0, 0, 0});
            faults.push_back({"another codec", 0, 0, 6});
            faults.push_back({"snappy, which is not built in", 0, 0, 2});
            bool ok = true;
            for (const Bad& c : goodArrs) for (const Fault& f : faults){
                Arr a = makeArr(c.name, c.fmt, c.shape, c.chunks, c.inner, c.order, c.comp);
                Bytes d;
                chunkBytes(c, a, d, false);
                const uint32_t bs = d.size() > (1 << 20) ? 32768 : 16384;
                Bytes chunk = blosc2Chunk(d, bs, 2, f.nbytes || f.codec ? 0 : 3, false, false, 0);
                if (f.nbytes){
                    std::memcpy(chunk.data() + 4, &f.nbytes, 4);
                    std::memcpy(chunk.data() + 8, &f.blocksize, 4);
                    chunk[31] |= 0x1;
                }
                else if (f.codec){
                    const uint32_t n = (uint32_t)(d.size()/bs), dims[2] = {bs/128, 128}, len = 9 + 2*(bs/16);
                    chunk.resize(32 + 4*n);
                    chunk[2] = (uint8_t)(0x5 | 0x10 | (f.codec << 5));
                    chunk[22] = 32;
                    chunk[23] = 4;
                    for (uint32_t b = 0; b < n; b++){
                        const uint32_t at = (uint32_t)chunk.size();
                        std::memcpy(chunk.data() + 32 + 4*b, &at, 4);
                        chunk.insert(chunk.end(), (const uint8_t*)&len, (const uint8_t*)&len + 4);
                        chunk.push_back(2);
                        chunk.insert(chunk.end(), (const uint8_t*)dims, (const uint8_t*)dims + 8);
                        for (uint32_t i = 0; i < bs/16; i++){ chunk.push_back(0x40); chunk.push_back(7); }
                    }
                    const uint32_t size = (uint32_t)chunk.size();
                    std::memcpy(chunk.data() + 12, &size, 4);
                }
                else {
                    chunk[31] |= 0x8;
                    chunk.resize(32);
                }
                toFile(firstFile(c, a), fileWith(c, bytesOf(firstFile(c, a)), chunk));
                ok = readsAre(c, a, true, f.what) && ok;
                ok = goodsRead(std::string(c.name) + ", " + f.what) && ok;
                // (a write into part of it reads it first)
                zarr Z(a.path);
                Z.set_chunkInfo({0, 1, 1}, {1, 3, 4});
                std::vector<uint16_t> B(6, 9);
                if (parallelWriteZarr(Z, B.data(), {0, 1, 1}, {1, 3, 4}, {1, 2, 3}, 16, true, true, false)) continue;
                std::fprintf(stderr, "    %s, %s: a region write into the chunk gave no error\n", c.name, f.what.c_str());
                ok = false;
            }
            return ok;
        });

        check("sparse reads leave out chunks that are all zeros in the region, also when decoded in pieces, 1, 8 and 16 threads", [&](){
            // Chunks (x, y, z) with x+y even hold zeros; a sparse read leaves their part of the
            // output as it was (marked here), and copies the rest
            Arr a = makeArr("big_sparse", 2, {300, 260, 70}, {128, 128, 64}, {}, "C", "lz4");
            for (uint64_t z = 0; z < 70; z++) for (uint64_t y = 0; y < 260; y++) for (uint64_t x = 0; x < 300; x++)
                if ((x/128 + y/128) % 2 == 0) a.data[x + y*300 + z*300*260] = 0;
            {
                zarr W(a.path);
                W.set_chunkInfo({0, 0, 0}, a.shape);
                if (parallelWriteZarr(W, a.data.data(), {0, 0, 0}, a.shape, a.shape, 16, true, false, false)) return false;
            }
            const uint16_t mark = 0xabcd;
            bool ok = true;
            for (int threads : {1, 8, 16}){
                omp_set_num_threads(threads);
                for (const auto& r : std::vector<std::pair<V, V>>{{{0, 0, 0}, {300, 260, 70}}, {{5, 100, 3}, {250, 200, 69}}}){
                    const V& s = r.first;
                    const V& e = r.second;
                    const V rs = {e[0]-s[0], e[1]-s[1], e[2]-s[2]};
                    std::vector<uint16_t> got(rs[0]*rs[1]*rs[2], mark);
                    zarr Z(a.path);
                    Z.set_chunkInfo(s, e);
                    ok = ok && parallelReadZarr(Z, got.data(), s, e, rs, 16, true, true, false) == 0;
                    for (uint64_t z = 0; z < rs[2] && ok; z++) for (uint64_t y = 0; y < rs[1] && ok; y++) for (uint64_t x = 0; x < rs[0] && ok; x++){
                        const uint64_t X = s[0]+x, Y = s[1]+y, Z3 = s[2]+z;
                        const uint16_t want = (X/128 + Y/128) % 2 == 0 ? mark : a.data[X + Y*300 + Z3*300*260];
                        ok = got[x + rs[0]*(y + rs[1]*z)] == want;
                    }
                    if (!ok) std::fprintf(stderr, "    sparse read wrong with %d threads\n", threads);
                }
            }
            omp_set_num_threads(maxThreads);
            return ok;
        });

        check("a crop write into a shard keeps the bytes of the inner chunks it does not touch", [&](){
            // one shard of 4x4x4 inner chunks, some never written
            Arr a = makeArr("shard_keep", 3, {64, 64, 64}, {64, 64, 64}, {16, 16, 16}, "F", "lz4");
            const std::string shard = a.path + "/c/0/0/0";
            auto entries = [&](){
                std::ifstream f(shard, std::ios::binary);
                f.seekg(0, std::ios::end);
                const uint64_t len = (uint64_t)f.tellg();
                std::vector<uint64_t> index(2*64);
                f.seekg((std::streamoff)(len - index.size()*8 - 4), std::ios::beg);
                f.read(reinterpret_cast<char*>(index.data()), index.size()*8);
                std::vector<std::string> inner(64);
                for (int i = 0; i < 64; i++){
                    if (index[2*i] == ~0ULL) { inner[i] = "missing"; continue; }
                    inner[i].resize(index[2*i+1]);
                    f.seekg((std::streamoff)index[2*i], std::ios::beg);
                    f.read(&inner[i][0], (std::streamsize)inner[i].size());
                }
                return inner;
            };
            // a sparse write of zeros over two inner chunks leaves them out of the shard
            std::vector<uint16_t> zero(16*16*16, 0);
            zarr Zs(a.path);
            Zs.set_chunkInfo({0, 16, 48}, {16, 32, 64});
            bool ok = parallelWriteZarr(Zs, zero.data(), {0, 16, 48}, {16, 32, 64}, {16, 16, 16}, 16, true, true, true) == 0;
            Zs.set_chunkInfo({48, 48, 0}, {64, 64, 16});
            ok = ok && parallelWriteZarr(Zs, zero.data(), {48, 48, 0}, {64, 64, 16}, {16, 16, 16}, 16, true, true, true) == 0;
            for (uint64_t z = 0; z < 16; z++) for (uint64_t y = 0; y < 16; y++) for (uint64_t x = 0; x < 16; x++){
                a.data[x + (16+y)*64 + (48+z)*4096] = 0;
                a.data[(48+x) + (48+y)*64 + z*4096] = 0;
            }
            const std::vector<std::string> before = entries();
            int missing = 0;
            for (const auto& s : before) missing += s == "missing";
            ok = ok && missing == 2;
            // a region that covers some inner chunks whole and some in part
            const V s = {10, 16, 20}, e = {40, 48, 33};
            std::vector<uint16_t> patch((e[0]-s[0])*(e[1]-s[1])*(e[2]-s[2]));
            for (uint64_t i = 0; i < patch.size(); i++) patch[i] = (uint16_t)(5000 + i % 101);
            zarr Zc(a.path);
            Zc.set_chunkInfo(s, e);
            ok = ok && parallelWriteZarr(Zc, patch.data(), s, e, {e[0]-s[0], e[1]-s[1], e[2]-s[2]}, 16, true, true, false) == 0;
            uint64_t k = 0;
            for (uint64_t z = s[2]; z < e[2]; z++) for (uint64_t y = s[1]; y < e[1]; y++) for (uint64_t x = s[0]; x < e[0]; x++)
                a.data[x + y*64 + z*4096] = patch[k++];
            const std::vector<std::string> after = entries();
            for (int i = 0; i < 64 && ok; i++){
                // (the index runs over the inner chunks last axis fastest)
                const uint64_t cx = i/16, cy = (i/4)%4, cz = i%4;
                const bool touched = cx*16 < e[0] && cx*16+16 > s[0] && cy*16 < e[1] && cy*16+16 > s[1] && cz*16 < e[2] && cz*16+16 > s[2];
                if (!touched) ok = after[i] == before[i];
            }
            return ok && regionOk(a, {0, 0, 0}, a.shape, false);
        });

        check("reads and writes from 3 threads at once", [&](){
            std::atomic<int> bad{0};
            std::vector<std::thread> threads;
            omp_set_num_threads(3);
            for (int t = 0; t < 3; t++){
                threads.emplace_back([&, t](){
                    try {
                        Arr mine = makeArr("concurrent" + std::to_string(t), t == 1 ? 3 : 2, {50, 40, 30}, t == 1 ? V{32, 32, 32} : V{16, 16, 16},
                                           t == 1 ? V{16, 16, 16} : V{}, t == 2 ? "C" : "F", t == 0 ? "zstd" : "lz4");
                        for (int k = 0; k < 6; k++){
                            const Arr& a = arrs[(t + k) % arrs.size()];
                            if (!regionOk(a, {0, 0, 0}, a.shape, k % 2 == 1) || !regionOk(a, {3, 5, 7}, {40, 33, 30}, false) ||
                                !regionOk(mine, {0, 0, 0}, mine.shape, false)) bad++;
                        }
                    } catch (...) { bad++; }
                });
            }
            for (auto& th : threads) th.join();
            omp_set_num_threads(maxThreads);
            return bad == 0;
        });

        std::error_code ec;
        for (const auto& p : std::filesystem::directory_iterator(dir))
            if (p.path().filename().string().rfind("rt_dec_", 0) == 0) std::filesystem::remove_all(p.path(), ec);
    }

    // Test arrays written by zarr-python 3 and TensorStore (tests/test_arrays, made by
    // tests/make_test_arrays.py): Zarr v3 arrays, and v2 arrays with codecs and fill
    // values cpp-zarr does not write itself. Full reads in C and F order and a region read
    // must match the values zarr-python reads, and the arrays cpp-zarr cannot read must
    // be rejected with an error that names the reason. Then writes into copies of them.
    {
#ifdef CPPZARR_TEST_ARRAYS
        const std::string v3dir = CPPZARR_TEST_ARRAYS;
#else
        const std::string v3dir = "tests/test_arrays";
#endif
        std::ifstream mf(v3dir + "/arrays.json");
        if (!mf){
            // made by tests/make_test_arrays.py; CI makes them and requires them
            const bool required = std::getenv("CPPZARR_REQUIRE_TEST_ARRAYS") != nullptr;
            if (required){ total++; failures++; }
            std::printf("%s  test arrays not found in %s (make them with tests/make_test_arrays.py)\n",
                        required ? "FAIL" : "SKIP", v3dir.c_str());
        }
        else{
            const json manifest = json::parse(mf);
            for (const json& fx : manifest.at("arrays")){
                total++;
                const std::string name = fx.at("name"), path = v3dir + "/" + name + ".zarr";
                bool ok = false;
                std::string detail;
                if (fx.contains("error")){
                    const std::string want = fx.at("error");
                    try { zarr Z(path); detail = "was not rejected"; }
                    catch (const std::string& e){ ok = e.find(want) != std::string::npos; detail = e; }
                    catch (...){ detail = "threw something other than an error message"; }
                    std::printf("%s  test array %s rejected%s%s\n", ok ? "PASS" : "FAIL", name.c_str(),
                                ok ? "" : ": ", ok ? "" : detail.c_str());
                    if (!ok) failures++;
                    continue;
                }
                try{
                    const std::string dt = fx.at("dtype");
                    const std::vector<uint64_t> shape = fx.at("shape").get<std::vector<uint64_t>>();
                    const DtypeInfo info = dtypeInfo(dt);
                    const uint64_t nd = shape.size(), bytes = info.bytes;
                    uint64_t count = 1;
                    for (uint64_t v : shape) count *= v;
                    std::ifstream bf(v3dir + "/" + name + ".bin", std::ios::binary);
                    const std::vector<uint8_t> want((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
                    // equal elements, NaN equal to NaN
                    auto same = [&](const uint8_t* a, const uint8_t* b){ return sameElement(a, b, info); };
                    // the expected element at C-order coordinates idx
                    auto at = [&](const std::vector<uint64_t>& idx){
                        uint64_t off = 0;
                        for (uint64_t d = 0; d < nd; d++) off = off * shape[d] + idx[d];
                        return &want[off * bytes];
                    };
                    // compare a read of [s, e) in C or F order
                    auto check = [&](const uint8_t* got, const std::vector<uint64_t>& s, const std::vector<uint64_t>& e, bool cOrder){
                        std::vector<uint64_t> ext(nd), idx(nd);
                        uint64_t n = 1;
                        for (uint64_t d = 0; d < nd; d++){ ext[d] = e[d] - s[d]; n *= ext[d]; }
                        for (uint64_t i = 0; i < n; i++){
                            uint64_t r = i;
                            if (cOrder) for (int64_t d = (int64_t)nd - 1; d >= 0; d--){ idx[d] = s[d] + r % ext[d]; r /= ext[d]; }
                            else for (uint64_t d = 0; d < nd; d++){ idx[d] = s[d] + r % ext[d]; r /= ext[d]; }
                            if (!same(got + i * bytes, at(idx))) return false;
                        }
                        return true;
                    };
                    zarr Z(path);
                    const std::vector<uint64_t> zeros(nd, 0);
                    const uint64_t format = name.rfind("v3_", 0) == 0 ? 3 : 2;
                    ok = want.size() == count * bytes && Z.get_ndims() == nd && Z.get_zarr_format() == format;
                    for (bool cOrder : {true, false}){
                        void* d = parallelReadZarrWriteWrapper(Z, false, zeros, shape, cOrder);
                        ok = ok && d && check((const uint8_t*)d, zeros, shape, cOrder);
                        if (!d) detail = "read failed";
                        free(d);
                    }
                    // a region inside the array
                    std::vector<uint64_t> s(nd), e(nd);
                    for (uint64_t d = 0; d < nd; d++){ s[d] = shape[d] > 2 ? 1 : 0; e[d] = shape[d] > 2 ? shape[d] - 1 : shape[d]; }
                    void* r = parallelReadZarrWriteWrapper(Z, true, s, e, true);
                    ok = ok && r && check((const uint8_t*)r, s, e, true);
                    free(r);
                }
                catch (const std::string& e){ ok = false; detail = e; }
                catch (const std::exception& e){ ok = false; detail = e.what(); }
                std::printf("%s  test array %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), ok ? "" : ": ", detail.c_str());
                if (!ok) failures++;
            }

            // Writes into copies of the test arrays, which cpp-zarr did not make: a region
            // (partly covering chunks, and shards in the sharded arrays), then the whole
            // array, read back by cpp-zarr; every codec, chunk key encoding, axis order and
            // shard layout above. Arrays in the opposite byte order are refused before
            // anything is written. Then the v2 arrays are converted to Zarr v3 (numcodecs
            // zlib cannot be) and read and written again, and rewriting a v3 array's
            // metadata keeps its chunk key encoding, checksums, axis order and attributes.
            // (Arrays are copied file by file with streams: on macOS, std::filesystem::copy
            // aborts in this program, which has Homebrew's libstdc++ next to the copy
            // libcppZarr exports.)
            auto copyArray = [](const std::string& src, const std::string& to){
                std::error_code ec;
                std::filesystem::remove_all(to, ec);
                std::filesystem::create_directories(to);
                for (const auto& f : std::filesystem::recursive_directory_iterator(src)){
                    const std::string t = to + f.path().string().substr(src.size());
                    if (f.is_directory()){ std::filesystem::create_directories(t); continue; }
                    std::ifstream in(f.path().string(), std::ios::binary);
                    std::ofstream out(t, std::ios::binary);
                    out << in.rdbuf();
                }
            };
            // every file of an array, with its contents
            auto snapshot = [](const std::string& p){
                std::vector<std::pair<std::string, std::string>> files;
                for (const auto& f : std::filesystem::recursive_directory_iterator(p)){
                    if (!f.is_regular_file()) continue;
                    std::ifstream in(f.path().string(), std::ios::binary);
                    files.push_back({f.path().string(), std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>())});
                }
                std::sort(files.begin(), files.end());
                return files;
            };
            auto readText = [](const std::string& p){
                std::ifstream in(p, std::ios::binary);
                return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            };
            std::mt19937 wrng(20261002u);
            for (const json& fx : manifest.at("arrays")){
                if (fx.contains("error")) continue;
                total++;
                const std::string name = fx.at("name"), path = dir + "/rt_ta_" + name + ".zarr";
                const std::string dt = fx.at("dtype");
                const std::vector<uint64_t> shape = fx.at("shape").get<std::vector<uint64_t>>();
                const DtypeInfo info = dtypeInfo(dt);
                const uint64_t nd = shape.size(), bytes = info.bytes;
                uint64_t count = 1;
                for (uint64_t v : shape) count *= v;
                std::ifstream bf(v3dir + "/" + name + ".bin", std::ios::binary);
                std::vector<uint8_t> exp((std::istreambuf_iterator<char>(bf)), std::istreambuf_iterator<char>());
                bool ok = exp.size() == count * bytes;
                std::string detail;
                // new values, F order (booleans 0 or 1)
                auto values = [&](uint64_t n){
                    std::vector<uint8_t> v(n * bytes);
                    for (auto& b : v) b = info.kind == 'b' ? (uint8_t)(wrng() & 1) : (uint8_t)wrng();
                    return v;
                };
                // put an F-order region [s, e) into exp (C order)
                auto paste = [&](const std::vector<uint8_t>& f, const std::vector<uint64_t>& s, const std::vector<uint64_t>& e){
                    uint64_t n = 1;
                    for (uint64_t d = 0; d < nd; d++) n *= e[d] - s[d];
                    for (uint64_t i = 0; i < n; i++){
                        uint64_t r = i, off = 0;
                        std::vector<uint64_t> idx(nd);
                        for (uint64_t d = 0; d < nd; d++){ idx[d] = s[d] + r % (e[d] - s[d]); r /= e[d] - s[d]; }
                        for (uint64_t d = 0; d < nd; d++) off = off * shape[d] + idx[d];
                        std::memcpy(&exp[off * bytes], &f[i * bytes], bytes);
                    }
                };
                // the whole array read by cpp-zarr matches exp (NaN equal to NaN)
                auto matches = [&](const std::string& p){
                    zarr Z(p);
                    const std::vector<uint64_t> zeros(nd, 0);
                    uint8_t* got = (uint8_t*)parallelReadZarrWriteWrapper(Z, false, zeros, shape, true);
                    bool same = got != nullptr;
                    for (uint64_t i = 0; same && i < count; i++) same = sameElement(got + i * bytes, &exp[i * bytes], info);
                    free(got);
                    return same;
                };
                // write F-order data into the region [s, e) (the whole array when not crop)
                auto writeRegion = [&](const std::string& p, const std::vector<uint8_t>& f, const std::vector<uint64_t>& s,
                                       const std::vector<uint64_t>& e, bool crop, std::string* err){
                    zarr Z(p);
                    std::vector<uint64_t> ws(nd);
                    for (uint64_t d = 0; d < nd; d++) ws[d] = e[d] - s[d];
                    Z.set_chunkInfo(s, e);
                    const bool failed = parallelWriteZarr(Z, (void*)f.data(), s, e, ws, bytes * 8, true, crop, true) != 0;
                    if (failed && err) *err = Z.get_errString();
                    return !failed;
                };
                try{
                    copyArray(v3dir + "/" + name + ".zarr", path);
                    const std::string metaFile = path + (name.rfind("v3_", 0) == 0 ? "/zarr.json" : "/.zarray");
                    const std::string meta = readText(metaFile);
                    std::vector<uint64_t> s(nd), e(nd), zeros(nd, 0);
                    uint64_t n = 1;
                    for (uint64_t d = 0; d < nd; d++){
                        s[d] = shape[d] > 2 ? 1 : 0; e[d] = shape[d] > 2 ? shape[d] - 1 : shape[d];
                        n *= e[d] - s[d];
                    }
                    const std::vector<uint8_t> patch = values(n);
                    if (oppositeEndianness(zarr(path).get_dtype())){
                        // refused, and nothing changes
                        const auto before = snapshot(path);
                        std::string err;
                        ok = ok && !writeRegion(path, patch, s, e, nd > 0, &err) && err.find("byte order") != std::string::npos &&
                             snapshot(path) == before;
                        if (!ok) detail = "write into an array in the opposite byte order: " + err;
                    }
                    else{
                        std::string err;
                        ok = ok && writeRegion(path, patch, s, e, nd > 0, &err);
                        paste(patch, s, e);
                        ok = ok && matches(path) && readText(metaFile) == meta;
                        if (!ok && detail.empty()) detail = "region write: " + err;
                        const std::vector<uint8_t> all = values(count);
                        ok = ok && writeRegion(path, all, zeros, shape, false, &err);
                        paste(all, zeros, shape);
                        ok = ok && matches(path) && readText(metaFile) == meta;
                        if (!ok && detail.empty()) detail = "whole array write: " + err;
                        // a v2 array converted to Zarr v3 reads the same and can be written
                        if (ok && name.rfind("v2_", 0) == 0){
                            zarr Z(path);
                            bool converted = false;
                            try { Z.convert_to_v3(); converted = true; }
                            catch (const std::string& x){
                                // (numcodecs zlib streams have no Zarr v3 codec)
                                ok = name.find("zlib") != std::string::npos && x.rfind("v3Unsupported:", 0) == 0 &&
                                     readText(metaFile) == meta && !fileExists(path + "/zarr.json");
                                if (!ok) detail = "conversion: " + x;
                            }
                            if (converted){
                                ok = name.find("zlib") == std::string::npos && !fileExists(metaFile) &&
                                     zarr(path).get_zarr_format() == 3 && matches(path);
                                const std::vector<uint8_t> patch2 = values(n);
                                ok = ok && writeRegion(path, patch2, s, e, nd > 0, &err);
                                paste(patch2, s, e);
                                ok = ok && matches(path);
                                if (!ok && detail.empty()) detail = "converted array: " + err;
                            }
                        }
                        // rewriting a v3 array's metadata (with attributes and dimension names
                        // added) keeps what describes its chunks, and its attributes
                        if (ok && name.rfind("v3_", 0) == 0){
                            json m = json::parse(meta);
                            m["attributes"] = {{"note", "kept"}};
                            if (nd) m["dimension_names"] = std::vector<std::string>(nd, "axis");
                            std::ofstream(path + "/zarr.json") << m.dump();
                            zarr(path).write_zarray();
                            const json r = json::parse(readText(path + "/zarr.json"));
                            ok = r.at("attributes") == m.at("attributes") && r.value("dimension_names", json()) == m.value("dimension_names", json()) &&
                                 r.at("chunk_key_encoding").at("name") == m.at("chunk_key_encoding").at("name") &&
                                 r.at("shape") == m.at("shape") && r.at("data_type") == m.at("data_type") && matches(path);
                            if (!ok) detail = "rewritten metadata: " + r.dump();
                        }
                    }
                }
                catch (const std::string& x){ ok = false; detail = x; }
                catch (const std::exception& x){ ok = false; detail = x.what(); }
                std::printf("%s  writes into test array %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), ok ? "" : ": ", detail.c_str());
                if (!ok) failures++;
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
        }
    }

    std::printf("\n%d/%d round trips passed\n", total - failures, total);
    return failures ? 1 : 0;
}
