// GPU reads (gpureadzarr.h) against the CPU reader, byte for byte: every data type, codec
// (blosc's, with and without shuffle, bitshuffle and memcpyed chunks; gzip; none), order,
// format, sharding, regions that cut chunks, missing chunks and fill values, batches of regions
// from several arrays in one call, and the arrays other Zarr writers made (tests/test_arrays);
// float16 and bfloat16 also read as float32s; reads after the buffers kept between calls are freed
// and after the context is reset; and a damaged chunk, which must be reported. Exits 0 with a message when this machine has no
// NVIDIA GPU or driver (after checking that gpuZarrNvcompVersion then gives the same reason). nvCOMP is loaded by
// the first read that needs it; without it (CPPZARR_NVCOMP=0, or none installed) every read here goes through
// the host's decoders and must still match. At its end the test says which nvCOMP the reads used, and fails if
// that is not what CPPZARR_TEST_NVCOMP_VERSION expects ("none", or the start of a version such as 6.1), so
// that a run meant to test nvCOMP cannot pass without it. Usage: gpuTest <scratch folder>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"

namespace fs = std::filesystem;
using namespace czcuda;

static const Api* A = nullptr;
static int total = 0, failures = 0;

// (an environment variable set, or removed with an empty value)
static void setEnv(const char* name, const char* value){
#ifdef _WIN32
    _putenv_s(name, value);
#else
    if(*value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

static void ck(CUresult r, const char* what){
    if(r){ fprintf(stderr, "%s: %s\n", what, errorText(A, r).c_str()); exit(2); }
}

// The region read on the CPU (the reference) and on the GPU, compared; prints a FAIL line
static bool compare(zarr &Z, const std::vector<uint64_t> &start, const std::vector<uint64_t> &end, const bool cOrder,
                    const std::string &label){
    total++;
    const DtypeInfo t = dtypeInfo(Z.get_dtype());
    uint64_t n = 1;
    std::vector<uint64_t> shape;
    for(size_t d = 0; d < start.size(); d++){ shape.push_back(end[d]-start[d]); n *= end[d]-start[d]; }
    const uint64_t bytes = n*t.bytes;
    std::vector<uint8_t> cpu(bytes), gpu(bytes, 0);
    uint8_t fill[16];
    fillValueElement(Z.get_fill_value(), Z.get_dtype(), fill);
    Z.set_chunkInfo(start, end);
    if(parallelReadZarr(Z, cpu.data(), start, end, shape, t.bytes*8, true, false, cOrder, fill)){
        printf("FAIL  %s: the CPU read failed: %s\n", label.c_str(), Z.get_errString().c_str());
        failures++;
        return false;
    }
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, std::max<uint64_t>(bytes, 1)), "cuMemAlloc");
    ck(A->cuMemsetD8Async(d, 0xab, bytes, nullptr), "cuMemsetD8Async");   // (not the fill value: missing chunks must be filled)
    std::vector<GpuRegion> regions{{&Z, start, end, (void*)(uintptr_t)d}};
    std::string err;
    const uint8_t r = gpuReadZarr(regions, cOrder, nullptr, 4, err);
    if(!r){
        ck(A->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    }
    A->cuMemFree(d);
    if(r){
        printf("FAIL  %s: %s\n", label.c_str(), err.c_str());
        failures++;
        return false;
    }
    if(memcmp(cpu.data(), gpu.data(), bytes)){
        uint64_t i = 0;
        while(cpu[i] == gpu[i]) i++;
        printf("FAIL  %s: differs from the CPU read (first at byte %llu: %u vs %u)\n", label.c_str(), (unsigned long long)i, cpu[i], gpu[i]);
        failures++;
        return false;
    }
    return true;
}

// After the device's primary context is reset (as MATLAB's reset(gpuDevice) and cudaDeviceReset
// reset it): the context retained and made current again, and GPU memory filled with 0x5a (n
// allocations of each bytes, 1 GB), which takes the addresses the freed buffers had. unchanged:
// whether every byte of it is still 0x5a (and frees it).
static std::vector<CUdeviceptr> resetAndFill(CUdevice dev, CUcontext &ctx, uint64_t each, int n){
    ck(A->cuDevicePrimaryCtxReset(dev), "cuDevicePrimaryCtxReset");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    std::vector<CUdeviceptr> bufs;
    for(int i = 0; i < n; i++){
        CUdeviceptr p = 0;
        if(A->cuMemAlloc(&p, each)) break;
        ck(A->cuMemsetD8Async(p, 0x5a, each, nullptr), "cuMemsetD8Async");
        bufs.push_back(p);
    }
    ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    return bufs;
}
static bool unchanged(std::vector<CUdeviceptr> &bufs, uint64_t each){
    bool same = true;
    std::vector<uint8_t> h(each);
    for(CUdeviceptr p : bufs){
        ck(A->cuMemcpyDtoHAsync(h.data(), p, each, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
        for(uint8_t b : h) if(b != 0x5a){ same = false; break; }
        A->cuMemFree(p);
    }
    bufs.clear();
    return same;
}

// A float16 or bfloat16 region read as float32s (float16AsFloat32), against the CPU read's values
// widened on the host
static bool compareWidened(zarr &Z, const std::vector<uint64_t> &start, const std::vector<uint64_t> &end, const bool cOrder,
                           const std::string &label){
    total++;
    const DtypeInfo t = dtypeInfo(Z.get_dtype());
    uint64_t n = 1;
    std::vector<uint64_t> shape;
    for(size_t d = 0; d < start.size(); d++){ shape.push_back(end[d]-start[d]); n *= end[d]-start[d]; }
    std::vector<uint16_t> cpu(n);
    uint8_t fill[16];
    fillValueElement(Z.get_fill_value(), Z.get_dtype(), fill);
    Z.set_chunkInfo(start, end);
    if(parallelReadZarr(Z, cpu.data(), start, end, shape, 16, true, false, cOrder, fill)){
        printf("FAIL  %s: the CPU read failed: %s\n", label.c_str(), Z.get_errString().c_str());
        failures++;
        return false;
    }
    std::vector<float> want(n), got(n);
    for(uint64_t i = 0; i < n; i++) want[i] = t.bfloat16 ? bfloat16ToFloat(cpu[i]) : halfToFloat(cpu[i]);
    CUdeviceptr d = 0;
    ck(A->cuMemAlloc(&d, std::max<uint64_t>(4*n, 1)), "cuMemAlloc");
    ck(A->cuMemsetD8Async(d, 0xab, 4*n, nullptr), "cuMemsetD8Async");
    std::vector<GpuRegion> regions{{&Z, start, end, (void*)(uintptr_t)d}};
    std::string err;
    const uint8_t r = gpuReadZarr(regions, cOrder, nullptr, 4, err, true);
    if(!r){
        ck(A->cuMemcpyDtoHAsync(got.data(), d, 4*n, nullptr), "cuMemcpyDtoHAsync");
        ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
    }
    A->cuMemFree(d);
    if(r){
        printf("FAIL  %s (as float32): %s\n", label.c_str(), err.c_str());
        failures++;
        return false;
    }
    if(memcmp(want.data(), got.data(), 4*n)){
        uint64_t i = 0;
        while(!memcmp(&want[i], &got[i], 4)) i++;
        printf("FAIL  %s (as float32): differs from the CPU read (first at element %llu)\n", label.c_str(), (unsigned long long)i);
        failures++;
        return false;
    }
    return true;
}

// Regions of an array: all of it, one inside a chunk, ones that cut chunks, a random one
static std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>> regionsOf(zarr &Z, std::mt19937 &rng){
    const uint64_t n = Z.get_ndims();
    std::vector<std::pair<std::vector<uint64_t>, std::vector<uint64_t>>> out;
    std::vector<uint64_t> zero(n, 0), shape(n), a(n), b(n), c(n), e(n);
    for(uint64_t d = 0; d < n; d++) shape[d] = Z.get_shape(d);
    out.push_back({zero, shape});
    if(n == 0) return out;
    for(uint64_t d = 0; d < n; d++){
        a[d] = std::min<uint64_t>(1, shape[d]-1);
        b[d] = std::max<uint64_t>(a[d]+1, std::min<uint64_t>(shape[d], a[d]+2));
        c[d] = shape[d]/3;
        e[d] = std::max<uint64_t>(c[d]+1, shape[d]-shape[d]/4);
    }
    out.push_back({a, b});
    out.push_back({c, e});
    std::vector<uint64_t> s(n), t(n);
    for(uint64_t d = 0; d < n; d++){
        s[d] = std::uniform_int_distribution<uint64_t>(0, shape[d]-1)(rng);
        t[d] = std::uniform_int_distribution<uint64_t>(s[d]+1, shape[d])(rng);
    }
    out.push_back({s, t});
    return out;
}

static void testArray(const std::string &path, const std::string &label, std::mt19937 &rng){
    zarr Z;
    try{ Z = zarr(path); }
    catch(const std::string &){ return; }   // (arrays cpp-zarr does not read)
    const auto regions = regionsOf(Z, rng);
    const DtypeInfo t = dtypeInfo(Z.get_dtype());
    const bool half = t.kind == 'f' && t.bytes == 2;
    for(size_t i = 0; i < regions.size(); i++)
        for(const bool cOrder : {false, true}){
            const std::string l = label+(cOrder ? " C" : " F")+" region "+std::to_string(i);
            compare(Z, regions[i].first, regions[i].second, cOrder, l);
            if(half) compareWidened(Z, regions[i].first, regions[i].second, cOrder, l);
        }
}

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::string why;
    if(!gpuReadAvailable(why)){
        // (without a GPU, gpuZarrNvcompVersion gives the same reason)
        std::string version, nvWhy;
        if(gpuZarrNvcompVersion(version, nvWhy) || !version.empty() || nvWhy != why){
            printf("FAIL  gpuZarrNvcompVersion without a GPU: \"%s\" (\"%s\"), where gpuReadAvailable said: %s\n", version.c_str(), nvWhy.c_str(), why.c_str());
            return 1;
        }
        // (and a read fails as a GPU error: CPPZARR_GPU_ERROR_PREFIX)
        {
            zarr Z;
            std::vector<GpuRegion> regions{{&Z, {0}, {1}, (void*)(uintptr_t)0x1000}};
            std::string err;
            if(!gpuReadZarr(regions, true, nullptr, 1, err) || err.rfind(CPPZARR_GPU_ERROR_PREFIX "GPU reads are not available: "+why, 0) != 0){
                printf("FAIL  a GPU read without a GPU: \"%s\", where gpuReadAvailable said: %s\n", err.c_str(), why.c_str());
                return 1;
            }
        }
        printf("GPU tests skipped: %s\n", why.c_str());
        return 0;
    }
    A = api(&why);
    CUdevice dev = 0;
    CUcontext ctx = nullptr;
    ck(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ck(A->cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    ck(A->cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    std::mt19937 rng(77);
    std::uniform_int_distribution<int> byte(0, 255);

    struct Case { const char* name; const char* dtype; uint64_t bits; };
    const Case cases[] = {
        {"uint8", "<u1", 8}, {"int8", "<i1", 8}, {"uint16", "<u2", 16}, {"int16", "<i2", 16},
        {"uint32", "<u4", 32}, {"int32", "<i4", 32}, {"uint64", "<u8", 64}, {"int64", "<i8", 64},
        {"float", "<f4", 32}, {"double", "<f8", 64}, {"bool", "|b1", 8}, {"half", "<f2", 16},
        {"bf16", "bfloat16", 16}, {"cplx64", "<c8", 64}, {"cplx128", "<c16", 128},
    };
    // (shuffle 1: byte shuffle, the default; 0: none; 2: bitshuffle, decoded on the host)
    struct Codec { const char* cname; int shuffle; int clevel; };
    const Codec codecs[] = {{"zstd", 1, 1}, {"zstd", 0, 5}, {"lz4", 1, 5}, {"lz4hc", 1, 5}, {"blosclz", 1, 5},
                            {"zlib", 1, 5}, {"zstd", 2, 1}, {"zstd", 1, 0}, {"gzip", 0, 5}, {"none", 0, 0}};
    const std::vector<uint64_t> shape = {40, 24, 18}, chunks = {16, 16, 16};
    std::vector<std::string> written;
    for(const Case &c : cases){
        std::vector<uint8_t> data(shape[0]*shape[1]*shape[2]*(c.bits/8));
        // (smooth data that compresses, with noise in the low bytes)
        for(size_t i = 0; i < data.size(); i++) data[i] = (i % (c.bits/8)) ? (uint8_t)((i/97) & 0xff) : (uint8_t)byte(rng);
        for(const Codec &k : codecs){
            for(const char* order : {"F", "C"}){
                for(const int fmt : {2, 3}){
                    for(const bool sharded : {false, true}){
                        if(sharded && fmt == 2) continue;
                        const std::string path = dir+"/gpu_"+c.name+"_"+k.cname+std::to_string(k.shuffle)+"_"+std::to_string(k.clevel)+"_"+order+
                                                 (fmt == 3 ? "_v3" : "")+(sharded ? "_sh" : "")+".zarr";
                        std::error_code ec;
                        fs::remove_all(path, ec);
                        try{
                            // (the full constructor: it takes blosc's shuffle)
                            zarr Zw(path, sharded ? std::vector<uint64_t>{32, 16, 18} : chunks, 0, (uint64_t)k.clevel, k.cname, "blosc",
                                    (uint64_t)k.shuffle, ".", c.dtype, "0", {}, order, shape, 2, {0, 0, 0}, sharded,
                                    sharded ? std::vector<uint64_t>{16, 8, 9} : std::vector<uint64_t>{1, 1, 1});
                            if(fmt == 3) Zw.set_zarr_format(3);
                            Zw.set_order(order);
                            Zw.set_dimension_separator(fmt == 3 ? "/" : ".");
                            if(std::string(c.dtype) == "<u2") Zw.set_fill_value(7);
                            Zw.write_zarray();
                            Zw.set_chunkInfo({0, 0, 0}, shape);
                            if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, shape, shape, c.bits, false, false, false))
                                throw std::string("write: ")+Zw.get_errString();
                        }
                        catch(const std::string &e){
                            printf("FAIL  %s: %s\n", path.c_str(), e.c_str());
                            failures++;
                            continue;
                        }
                        written.push_back(path);
                    }
                }
            }
        }
    }
    printf("%zu arrays written\n", written.size());
    for(const auto &p : written){
        const std::string label = fs::path(p).filename().string();
        testArray(p, label, rng);
    }
    printf("%d of %d written-array regions read the same on the GPU\n", total-failures, total);
    // shards whose chunks of noise blosc stored as they were, between chunks it compressed: the
    // stored chunks (and the compressed streams) start at any byte of the shard
    int before = total, failedBefore = failures;
    for(const Case &c : cases){
        if(c.bits < 16) continue;
        const uint64_t ts = c.bits/8;
        std::vector<uint8_t> data(shape[0]*shape[1]*shape[2]*ts);
        for(uint64_t z = 0; z < shape[2]; z++)
            for(uint64_t y = 0; y < shape[1]; y++)
                for(uint64_t x = 0; x < shape[0]; x++){
                    const uint64_t i = (x+shape[0]*(y+shape[1]*z))*ts;
                    const bool noise = (x/16+y/8+z/9) % 2 == 0;
                    for(uint64_t j = 0; j < ts; j++) data[i+j] = (noise || !j) ? (uint8_t)byte(rng) : (uint8_t)((i/97) & 0xff);
                }
        for(const Codec &k : {Codec{"lz4", 1, 5}, Codec{"lz4", 0, 5}, Codec{"zstd", 0, 5}, Codec{"zlib", 1, 5}}){
            for(const char* order : {"F", "C"}){
                const std::string path = dir+"/gpu_mixed_"+c.name+"_"+k.cname+std::to_string(k.shuffle)+"_"+order+".zarr";
                std::error_code ec;
                fs::remove_all(path, ec);
                try{
                    zarr Zw(path, {32, 16, 18}, 0, (uint64_t)k.clevel, k.cname, "blosc", (uint64_t)k.shuffle, "/", c.dtype, "0", {},
                            order, shape, 3, {0, 0, 0}, true, {16, 8, 9});
                    Zw.write_zarray();
                    Zw.set_chunkInfo({0, 0, 0}, shape);
                    if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, shape, shape, c.bits, false, false, false))
                        throw std::string("write: ")+Zw.get_errString();
                }
                catch(const std::string &e){
                    printf("FAIL  %s: %s\n", path.c_str(), e.c_str());
                    failures++;
                    continue;
                }
                testArray(path, fs::path(path).filename().string(), rng);
            }
        }
    }
    printf("%d of %d regions of shards with stored chunks at any byte read the same on the GPU\n",
           (total-before)-(failures-failedBefore), total-before);
    // missing chunks (some chunk files removed), with fill values 7 (uint16) and 0
    before = total;
    failedBefore = failures;
    for(const auto &p : written){
        if(p.find("_uint16_zstd1_1") == std::string::npos && p.find("_float_lz41_5") == std::string::npos) continue;
        std::vector<fs::path> files;
        for(const auto &e : fs::recursive_directory_iterator(p)){
            const std::string f = e.path().filename().string();
            if(e.is_regular_file() && f != ".zarray" && f != "zarr.json" && f != ".zattrs") files.push_back(e.path());
        }
        std::sort(files.begin(), files.end());
        for(size_t i = 0; i < files.size(); i += 3) fs::remove(files[i]);
        testArray(p, fs::path(p).filename().string()+" (missing chunks)", rng);
    }
    printf("%d of %d regions with missing chunks read the same on the GPU\n", (total-before)-(failures-failedBefore), total-before);
    // a batch: regions of several arrays (different data types and codecs) in one call
    {
        before = total;
        std::vector<zarr> Zs;
        std::vector<std::string> picks;
        for(const auto &p : written) if(p.find("_C_v3") != std::string::npos && p.find("zstd1_1") != std::string::npos) picks.push_back(p);
        Zs.reserve(picks.size());
        for(const auto &p : picks) Zs.emplace_back(p);
        std::vector<GpuRegion> regions;
        std::vector<CUdeviceptr> outs;
        std::vector<std::vector<uint8_t>> refs;
        for(auto &Z : Zs){
            const std::vector<uint64_t> s = {3, 2, 1}, e = {37, 23, 17};
            const DtypeInfo t = dtypeInfo(Z.get_dtype());
            const uint64_t bytes = 34*21*16*t.bytes;
            refs.emplace_back(bytes);
            uint8_t fill[16];
            fillValueElement(Z.get_fill_value(), Z.get_dtype(), fill);
            Z.set_chunkInfo(s, e);
            parallelReadZarr(Z, refs.back().data(), s, e, {34, 21, 16}, t.bytes*8, true, false, true, fill);
            CUdeviceptr d;
            ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
            outs.push_back(d);
            regions.push_back({&Z, s, e, (void*)(uintptr_t)d});
        }
        std::string err;
        total++;
        if(gpuReadZarr(regions, true, nullptr, 8, err)){
            printf("FAIL  batch of %zu arrays: %s\n", regions.size(), err.c_str());
            failures++;
        }
        else{
            for(size_t i = 0; i < outs.size(); i++){
                std::vector<uint8_t> got(refs[i].size());
                ck(A->cuMemcpyDtoHAsync(got.data(), outs[i], got.size(), nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
                if(got != refs[i]){ printf("FAIL  batch: %s differs\n", picks[i].c_str()); failures++; break; }
            }
        }
        for(auto d : outs) A->cuMemFree(d);
        printf("batch of %zu regions from %zu arrays in one call\n", regions.size(), picks.size());
    }
    // The buffers kept between reads freed (gpuReleaseBuffers), and the context reset (as MATLAB's
    // reset(gpuDevice) resets it): the reads after make new kernels and buffers, and write nothing
    // into memory allocated after the reset
    {
        before = total;
        failedBefore = failures;
        const std::string big = dir+"/gpu_reset_big.zarr";
        const std::vector<uint64_t> bs = {256, 256, 128};
        std::error_code ec;
        fs::remove_all(big, ec);
        try{
            zarr Zw(big, {128, 128, 64}, 0, 1, "zstd", "blosc", 1, "/", "<u2", "0", {}, "C", bs, 3, {0, 0, 0}, true, {32, 32, 32});
            Zw.write_zarray();
            std::vector<uint16_t> data(bs[0]*bs[1]*bs[2]);
            for(size_t i = 0; i < data.size(); i++) data[i] = (uint16_t)((i/7) % 3000+(uint16_t)byte(rng) % 4);
            Zw.set_chunkInfo({0, 0, 0}, bs);
            if(parallelWriteZarr(Zw, data.data(), {0, 0, 0}, bs, bs, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
        }
        catch(const std::string &e){ printf("FAIL  %s: %s\n", big.c_str(), e.c_str()); failures++; }
        auto reads = [&](const std::string &label){
            for(const std::string name : {"gpu_uint16_zstd1_1_C_v3_sh.zarr", "gpu_double_lz41_5_F.zarr", "gpu_int32_gzip0_5_C_v3.zarr"}){
                zarr Z(dir+"/"+name);
                compare(Z, {0, 0, 0}, {40, 24, 18}, true, label+" "+name);
                compare(Z, {3, 2, 1}, {37, 23, 17}, false, label+" "+name+" region");
            }
            zarr Zb(big);
            compare(Zb, {0, 0, 0}, bs, true, label+" big");
            compare(Zb, {10, 20, 5}, {250, 200, 120}, false, label+" big region");
        };
        reads("before freeing the buffers:");
        gpuReleaseBuffers();
        gpuReleaseBuffers();
        reads("after freeing the buffers:");
        if(A->cuDevicePrimaryCtxReset){
            const uint64_t each = (uint64_t)64 << 20;
            std::vector<CUdeviceptr> fill = resetAndFill(dev, ctx, each, 16);
            if(fill.size() < 16) printf("(only %zu of 16 allocations of 64 MiB after the reset)\n", fill.size());
            reads("after a reset:");
            total++;
            if(!unchanged(fill, each)){ printf("FAIL  after a reset: a read wrote into memory allocated after it\n"); failures++; }
            gpuReleaseBuffers();
            reads("after a reset and freeing the buffers:");
            // and a second reset, the first one's new kernels and buffers found stale in turn
            fill = resetAndFill(dev, ctx, each, 16);
            reads("after a second reset:");
            total++;
            if(!unchanged(fill, each)){ printf("FAIL  after a second reset: a read wrote into memory allocated after it\n"); failures++; }
        }
        else printf("(no cuDevicePrimaryCtxReset: the reset case is left out)\n");
        fs::remove_all(big, ec);
        printf("%d of %d reads around freeing the buffers and resets matched\n", (total-before)-(failures-failedBefore), total-before);
    }
    // damaged chunks: the GPU read fails where the CPU read does (a compressed stream that
    // cannot be decoded), and reads what the CPU does where neither can tell (a chunk blosc
    // stored as it was, with no checksum to check)
    {
        int errors = 0;
        for(const char* pick : {"gpu_uint16_zstd1_1_C_v3.zarr", "gpu_float_lz41_5_F.zarr", "gpu_uint16_zstd0_5_C_v3.zarr", "gpu_int32_zlib1_5_C_v3_sh.zarr"}){
            total++;
            std::string p;
            for(const auto &w : written) if(fs::path(w).filename() == pick) p = w;
            if(p.empty()){ printf("FAIL  no array %s to damage\n", pick); failures++; continue; }
            std::vector<fs::path> files;
            for(const auto &e : fs::recursive_directory_iterator(p))
                if(e.is_regular_file() && e.path().filename() != "zarr.json" && e.path().filename() != ".zarray") files.push_back(e.path());
            std::sort(files.begin(), files.end());
            {
                // (the bytes after the blosc header and block starts overwritten)
                const uint64_t size = fs::file_size(files[0]);
                std::fstream f(files[0], std::ios::in | std::ios::out | std::ios::binary);
                f.seekp(48);
                const std::vector<char> junk(size > 64 ? size-64 : 0, (char)0xff);
                f.write(junk.data(), (std::streamsize)junk.size());
            }
            zarr Z(p);
            const DtypeInfo dt = dtypeInfo(Z.get_dtype());
            std::vector<uint64_t> s = {0, 0, 0}, e = {40, 24, 18};
            const uint64_t bytes = 40*24*18*dt.bytes;
            std::vector<uint8_t> cpu(bytes), gpu(bytes);
            Z.set_chunkInfo(s, e);
            const bool cpuFailed = parallelReadZarr(Z, cpu.data(), s, e, e, dt.bytes*8, true, false, true) != 0;
            CUdeviceptr d;
            ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
            std::vector<GpuRegion> regions{{&Z, s, e, (void*)(uintptr_t)d}};
            std::string err;
            const bool gpuFailed = gpuReadZarr(regions, true, nullptr, 4, err) != 0;
            if(!gpuFailed){
                ck(A->cuMemcpyDtoHAsync(gpu.data(), d, bytes, nullptr), "cuMemcpyDtoHAsync");
                ck(A->cuStreamSynchronize(nullptr), "cuStreamSynchronize");
            }
            A->cuMemFree(d);
            if(cpuFailed != gpuFailed || (!cpuFailed && cpu != gpu)){
                printf("FAIL  damaged %s: the CPU read %s, the GPU read %s\n", pick, cpuFailed ? "failed" : "worked",
                       gpuFailed ? ("failed: "+err).c_str() : (cpu == gpu ? "worked, the same" : "worked, differently"));
                failures++;
            }
            if(gpuFailed){ errors++; printf("damaged %s: %s\n", pick, err.c_str()); }
            // (damaged data is no failure of the GPU path: its error does not start with CPPZARR_GPU_ERROR_PREFIX)
            if(gpuFailed && isGpuText(err)){ printf("FAIL  damaged %s: reported as a GPU error: %s\n", pick, err.c_str()); failures++; }
        }
        total++;
        if(!errors){ printf("FAIL  no damaged chunk gave an error\n"); failures++; }
    }
    // arrays other Zarr writers made
#ifdef CPPZARR_TEST_ARRAYS
    before = total;
    failedBefore = failures;
    if(fs::exists(CPPZARR_TEST_ARRAYS)){
        for(const auto &e : fs::directory_iterator(CPPZARR_TEST_ARRAYS))
            if(e.is_directory() && e.path().extension() == ".zarr") testArray(e.path().string(), e.path().filename().string(), rng);
    }
    printf("%d of %d regions of test arrays from other writers read the same on the GPU\n", (total-before)-(failures-failedBefore), total-before);
#endif
    // CPPZARR_GPU_TIMEOUT times the read's own GPU work only: a read on a stream where a kernel spins for 4 s
    // first, with a limit of 1 s, reads the array; a read with a limit of 1 us fails saying that its work may still
    // write into out (its buffers set aside), and the next read is right
    {
        const int before = total, failedBefore = failures;
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry cz_test_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        CUstream st = nullptr;
        ck(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx (spin)");
        ck(A->cuModuleGetFunction(&spin, mod, "cz_test_spin"), "cuModuleGetFunction (spin)");
        ck(A->cuStreamCreate(&st, 1 /* CU_STREAM_NON_BLOCKING */), "cuStreamCreate");
        // (a zstd array of 64 MiB: uint16 256 x 256 x 512, 64^3 chunks, smooth with noise in the low bits)
        const std::vector<uint64_t> shape = {256, 256, 512}, zero = {0, 0, 0};
        const uint64_t elems = 256*256*512, bytes = elems*2;
        std::vector<uint16_t> data(elems);
        for(uint64_t i = 0; i < elems; i++) data[i] = (uint16_t)((i/7) % 3000+((i*2654435761u) >> 28));
        const std::string path = dir+"/gpu_timeout.zarr";
        std::error_code ec;
        fs::remove_all(path, ec);
        try{
            zarr Zw(path, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            Zw.set_chunkInfo(zero, shape);
            if(parallelWriteZarr(Zw, data.data(), zero, shape, shape, 16, false, false, false)) throw std::string("write: ")+Zw.get_errString();
        }
        catch(const std::string &e){ printf("FAIL  the timeout test's array: %s\n", e.c_str()); failures++; }
        auto readInto = [&](CUdeviceptr d, CUstream onStream, std::string &err){
            zarr Z(path);
            Z.set_chunkInfo(zero, shape);
            std::vector<GpuRegion> regions{{&Z, zero, shape, (void*)(uintptr_t)d}};
            return gpuReadZarr(regions, false, onStream, 4, err);
        };
        auto right = [&](CUdeviceptr d, CUstream onStream){
            std::vector<uint16_t> back(elems);
            ck(A->cuMemcpyDtoHAsync(back.data(), d, bytes, onStream), "cuMemcpyDtoHAsync");
            ck(A->cuStreamSynchronize(onStream), "cuStreamSynchronize");
            return back == data;
        };
        const char* old = std::getenv("CPPZARR_GPU_TIMEOUT");
        const std::string saved = old ? old : "";
        CUdeviceptr d = 0, kept = 0;
        ck(A->cuMemAlloc(&d, bytes), "cuMemAlloc");
        // (after a kernel that spins 4 s on the stream: the clock starts once it is done)
        setEnv("CPPZARR_GPU_TIMEOUT", "1");
        {
            total++;
            ck(A->cuMemsetD8Async(d, 0xab, bytes, st), "cuMemsetD8Async");
            unsigned long long ns = 4000000000ull;
            void* args[] = {&ns};
            ck(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, st, args, nullptr), "cuLaunchKernel (spin)");
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            const uint8_t r = readInto(d, st, err);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
            const bool ok = !r && right(d, st);
            if(!ok){ printf("FAIL  read after a 4 s kernel on its stream, timeout 1 s: %s\n", r ? err.c_str() : "different data"); failures++; }
            else printf("ok    read after a 4 s kernel on its stream, timeout 1 s: %.2f s, the data\n", sec);
        }
        // (a limit of 1 us: the read's own work takes longer)
        setEnv("CPPZARR_GPU_TIMEOUT", "0.000001");
        {
            total++;
            ck(A->cuMemAlloc(&kept, bytes), "cuMemAlloc");
            std::string err;
            const uint8_t r = readInto(kept, st, err);
            const bool said = r && saysWorkMayRun(err) && err.find("GPU: the GPU did not finish this read within CPPZARR_GPU_TIMEOUT (1e-06 s); "
                                                                   "its work may still write into out") == 0;
            if(!said){ printf("FAIL  read with a timeout of 1 us: %s\n", r ? err.c_str() : "it did not fail"); failures++; }
            else printf("ok    read with a timeout of 1 us: %s\n", err.substr(0, 120).c_str());
            // (kept until its work is done: only then is it freed)
            ck(A->cuStreamSynchronize(st), "cuStreamSynchronize");
            A->cuMemFree(kept);
        }
        // (the next read, with the default limit, is right)
        setEnv("CPPZARR_GPU_TIMEOUT", saved.c_str());
        {
            total++;
            std::string err;
            ck(A->cuMemsetD8Async(d, 0xab, bytes, st), "cuMemsetD8Async");
            const uint8_t r = readInto(d, st, err);
            if(r || !right(d, st)){ printf("FAIL  the read after the timeout: %s\n", r ? err.c_str() : "different data"); failures++; }
        }
        // Work set aside after a timeout that is still running holds back no call for ever: a kernel that holds
        // every SM for 10 s (2 blocks of 1024 threads a multiprocessor) keeps the reads' kernels from starting;
        // a read on stream A with a limit of 1 s times out, and the next read on A fails at once (its work would wait
        // behind the first's), while a read on another non-blocking stream B runs on its own clock (and times out
        // too, the GPU being full); the same on the legacy default stream; once the kernel has ended, a read on A
        // works and the context has no slot set aside
        {
            int sms = 1;
            CUdevice dv = 0;
            ck(A->cuCtxGetDevice(&dv), "cuCtxGetDevice");
            A->cuDeviceGetAttribute(&sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dv);
            CUstream hog = nullptr, sa = nullptr, sb = nullptr;
            ck(A->cuStreamCreate(&hog, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&sa, 1), "cuStreamCreate");
            ck(A->cuStreamCreate(&sb, 1), "cuStreamCreate");
            auto hogFor = [&](double seconds){
                unsigned long long ns = (unsigned long long)(seconds*1e9);
                void* args[] = {&ns};
                ck(A->cuLaunchKernel(spin, 2*(unsigned)sms, 1, 1, 1024, 1, 1, 0, hog, args, nullptr), "cuLaunchKernel (hog)");
            };
            auto timed = [&](CUdeviceptr into, CUstream on, std::string &err, double &sec){
                const auto t0 = std::chrono::steady_clock::now();
                const uint8_t r = readInto(into, on, err);
                sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                return r;
            };
            std::vector<CUdeviceptr> keptOuts;
            auto newOut = [&](){ CUdeviceptr p = 0; ck(A->cuMemAlloc(&p, bytes), "cuMemAlloc"); keptOuts.push_back(p); return p; };
            setEnv("CPPZARR_GPU_TIMEOUT", "1");
            for(const bool legacy : {false, true}){
                const CUstream first = legacy ? nullptr : sa;
                const std::string on = legacy ? "the legacy default stream" : "stream A";
                hogFor(10);
                std::string err;
                double sec = 0;
                total++;
                uint8_t r = timed(newOut(), first, err, sec);
                if(!r || !saysWorkMayRun(err)){ printf("FAIL  read on %s behind a full GPU, timeout 1 s: %s\n", on.c_str(), r ? err.c_str() : "it worked"); failures++; }
                else printf("ok    read on %s behind a full GPU, timeout 1 s: timed out after %.2f s\n", on.c_str(), sec);
                total++;
                r = timed(newOut(), first, err, sec);
                if(!r || err.find("has not finished") == std::string::npos || saysWorkMayRun(err) || sec > 0.5){
                    printf("FAIL  the next read on %s: %.2f s, %s\n", on.c_str(), sec, r ? err.c_str() : "it worked"); failures++;
                }
                else printf("ok    the next read on %s fails at once (%.3f s): %s\n", on.c_str(), sec, err.substr(0, 110).c_str());
                // (and a write on it)
                {
                    total++;
                    const std::string wp = dir+"/gpu_timeout_w.zarr";
                    fs::remove_all(wp, ec);
                    uint8_t w = 1;
                    std::string werr;
                    const auto t0 = std::chrono::steady_clock::now();
                    try{
                        zarr Zw(wp, {64, 64, 64}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", shape, 2, {0, 0, 0}, false, {1, 1, 1});
                        Zw.write_zarray();
                        zarr Z(wp);
                        Z.set_chunkInfo(zero, shape);
                        w = gpuWriteZarr(Z, (const void*)(uintptr_t)d, zero, shape, shape, {1, 256, 65536}, 16, false, false, true, first);
                        werr = Z.get_errString();
                    }
                    catch(const std::string &e){ werr = e; }
                    const double wsec = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                    if(!w || werr.find("has not finished") == std::string::npos || saysWorkMayRun(werr) || wsec > 0.5){
                        printf("FAIL  a write on %s: %.2f s, %s\n", on.c_str(), wsec, w ? werr.c_str() : "it worked"); failures++;
                    }
                    else printf("ok    a write on %s fails at once too (%.3f s)\n", on.c_str(), wsec);
                }
                if(!legacy){
                    total++;
                    r = timed(newOut(), sb, err, sec);
                    if(r && err.find("has not finished") != std::string::npos){ printf("FAIL  a read on stream B was held back: %s\n", err.c_str()); failures++; }
                    else printf("ok    a read on stream B runs on its own clock: %s after %.2f s\n", r ? "timed out" : "worked", sec);
                }
                for(CUstream st2 : {hog, sa, sb, (CUstream)nullptr}) ck(A->cuStreamSynchronize(st2), "cuStreamSynchronize");
            }
            setEnv("CPPZARR_GPU_TIMEOUT", saved.c_str());
            // (the kernel ended: a read on A works, and gives every slot back)
            {
                total++;
                std::string err;
                ck(A->cuMemsetD8Async(d, 0xab, bytes, sa), "cuMemsetD8Async");
                const uint8_t r = readInto(d, sa, err);
                CUcontext cur = nullptr;
                ck(A->cuCtxGetCurrent(&cur), "cuCtxGetCurrent");
                int lost = 0;
                {
                    Ctx &cx = context(A, cur);
                    std::lock_guard<std::mutex> g(cx.m);
                    for(auto &sl : cx.slots) lost += sl->lost;
                }
                if(r || !right(d, sa) || lost){ printf("FAIL  the read after the kernel ended: %s, %d slots still aside\n", r ? err.c_str() : "", lost); failures++; }
                else printf("ok    the read after the kernel ended works, and no slot is set aside\n");
            }
            for(CUdeviceptr p : keptOuts) A->cuMemFree(p);
        }
        A->cuMemFree(d);
        fs::remove_all(path, ec);
        printf("%d of %d timeout checks passed\n", (total-before)-(failures-failedBefore), total-before);
    }

    // The nvCOMP the reads above used (loaded by the first of them that needed it), and what the run expected
    {
        total++;
        std::string version, nvWhy, v2, w2;
        const bool nv = gpuZarrNvcompVersion(version, nvWhy);
        const char* expect = std::getenv("CPPZARR_TEST_NVCOMP_VERSION");
        bool good = nv ? (!version.empty() && nvWhy.empty() && version == A->nv.version) : (version.empty() && !nvWhy.empty());
        good = good && gpuZarrNvcompVersion(v2, w2) == nv && v2 == version && w2 == nvWhy;
        if(expect && *expect) good = good && (std::string(expect) == "none" ? !nv : nv && version.rfind(expect, 0) == 0);
        if(!good){
            printf("FAIL  gpuZarrNvcompVersion: \"%s\" (\"%s\")%s%s\n", version.c_str(), nvWhy.c_str(), expect ? ", expected " : "", expect ? expect : "");
            failures++;
        }
        printf("GPU reads %s\n", nv ? ("with nvCOMP "+version+" ("+A->nvcompPath+")").c_str() : ("without nvCOMP: "+nvWhy).c_str());
    }
    printf("\n%d/%d GPU reads matched\n", total-failures, total);
    return failures ? 1 : 0;
}
