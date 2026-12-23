// The zstd context that blosc's blocks are compressed with (src/blosczctx.h): c-blosc's calls of ZSTD_compress go to a
// function of cpp-zarr's that uses the context a writer thread keeps. Checked with blosc and zstd linked into the test:
// - blosc's chunks are the same bytes with a context given, one for all of them, as without: levels 1 to 9, 1, 2, 4 and
//   8 bytes an element, no shuffle, byte and bit shuffle, smooth, repeating and random data (whose blocks do not fit),
//   the same context compressing plain zstd frames between them, and with parameters of its own set;
// - the context given is used by the thread it was given to alone, and until it is taken back;
// and of the library's writes, on every system:
// - each chunk holds those bytes: v2, v3 and shards, 1 and 4 threads, and more threads than chunks; read back equal;
// - writes of blosc's zstd and of the zstd codec, one after another, and after a write that failed, too.
// On Linux (glibc) the test counts the big allocations: writes make one a thread and keep it; every block made one before.
//
// Usage: bloscZctxTest [output_dir]   (defaults to the current directory)
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include <omp.h>
#include "blosc.h"
#include "blosczctx.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"

typedef std::vector<uint64_t> V;
typedef std::vector<uint8_t> Bytes;

static std::atomic<int64_t> bigAllocations{0};
#if defined(__linux__) && defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define COUNTS_ALLOCATIONS
// (the program's malloc, which the library calls too: glibc's, with those of 1 MiB or more counted)
extern "C" void* __libc_malloc(size_t n);
extern "C" void* malloc(size_t n){
    if (n >= (1 << 20)) bigAllocations.fetch_add(1, std::memory_order_relaxed);
    return __libc_malloc(n);
}
#endif

// n bytes of elements of ts bytes: smooth with a little noise (0), repeating (1) or random (2)
static Bytes makeData(const size_t n, const size_t ts, const int kind, uint64_t seed){
    Bytes out(n);
    uint64_t r = seed*0x9e3779b97f4a7c15ull+1;
    for (size_t i = 0; i < n/ts; i++){
        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
        const uint64_t v = kind == 0 ? 100+(i/3+seed)%1021+(r >> 61) : kind == 1 ? (i%37)*(seed+3) : r;
        std::memcpy(out.data()+i*ts, &v, ts);
    }
    return out;
}

// blosc's chunk of data, with zctx given to it (nullptr: none, as c-blosc is by itself)
static Bytes bloscChunk(const Bytes& data, const size_t ts, const int level, const int shuffle, ZSTD_CCtx* zctx, const int threads = 1){
    Bytes out(data.size()+BLOSC_MAX_OVERHEAD);
    const BloscZctx given(zctx);
    const int n = blosc_compress_ctx(level, shuffle, ts, data.size(), data.data(), out.data(), out.size(), "zstd", 0, threads);
    if (n <= 0) throw std::string("blosc_compress_ctx returned ")+std::to_string(n);
    out.resize((size_t)n);
    return out;
}

static Bytes readFile(const std::string& path){
    std::ifstream f(path, std::ios::binary);
    if (!f) throw "no file "+path;
    return Bytes(std::istreambuf_iterator<char>(f), {});
}

int main(int argc, char** argv){
    const std::string dir = argc > 1 ? argv[1] : ".";
    const int maxThreads = omp_get_max_threads();
    int total = 0, failures = 0;
    auto check = [&](const char* name, const std::function<bool()>& test){
        total++;
        bool ok = false;
        try { ok = test(); }
        catch (const std::string& e){ std::fprintf(stderr, "    exception: %s\n", e.c_str()); }
        catch (const std::exception& e){ std::fprintf(stderr, "    exception: %s\n", e.what()); }
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", name);
        std::fflush(stdout);
        if (!ok) failures++;
    };

    check("blosc's chunks are the same bytes with one context for all of them, which compresses plain zstd frames between them, as without", [&](){
        ZSTD_CCtx* zctx = ZSTD_createCCtx();
        // (parameters that would change the bytes: neither blosc's blocks nor the writer's frames take them)
        ZSTD_CCtx_setParameter(zctx, ZSTD_c_checksumFlag, 1);
        ZSTD_CCtx_setParameter(zctx, ZSTD_c_compressionLevel, 7);
        ZSTD_CCtx_setParameter(zctx, ZSTD_c_windowLog, 12);
        bool ok = true;
        int chunks = 0;
        for (int level = 1; level <= 9; level++) for (const size_t ts : {1, 2, 4, 8}) for (const int shuffle : {0, 1, 2}) for (int kind = 0; kind < 3; kind++){
            // (the two slowest levels on fewer)
            if (level >= 8 && (shuffle != 1 || ts > 2)) continue;
            const Bytes data = makeData(300000, ts, kind, (uint64_t)++chunks);
            if (bloscChunk(data, ts, level, shuffle, zctx) != bloscChunk(data, ts, level, shuffle, nullptr)){
                std::fprintf(stderr, "    level %d, %d bytes an element, shuffle %d, data %d: other bytes\n", level, (int)ts, shuffle, kind);
                ok = false;
            }
            const int plain = (chunks*5)%22-3;
            Bytes a(ZSTD_compressBound(data.size())), b(a.size());
            a.resize(ZSTD_compressCCtx(zctx, a.data(), a.size(), data.data(), data.size(), plain));
            b.resize(ZSTD_compress(b.data(), b.size(), data.data(), data.size(), plain));
            if (a != b){
                std::fprintf(stderr, "    a zstd frame of level %d after a blosc chunk of level %d: other bytes\n", plain, level);
                ok = false;
            }
        }
        ZSTD_freeCCtx(zctx);
        return ok;
    });

    check("the context is used by the thread it was given to, until it is taken back, and by no other thread, blosc's own among them", [&](){
        const Bytes data = makeData(1 << 21, 2, 0, 1);
        const Bytes want = bloscChunk(data, 2, 5, 1, nullptr);
        ZSTD_CCtx* zctx = ZSTD_createCCtx();
        const size_t unused = ZSTD_sizeof_CCtx(zctx);
        // (what blosc's 4 threads make decodes to the data; they finish its blocks in any order)
        Bytes back(data.size());
        const Bytes four = bloscChunk(data, 2, 5, 1, zctx, 4);
        bool ok = blosc_decompress_ctx(four.data(), back.data(), back.size(), 1) == (int)data.size() && back == data;
        {
            const BloscZctx given(zctx);
            Bytes other;
            std::thread([&](){
                Bytes out(data.size()+BLOSC_MAX_OVERHEAD);
                const int n = blosc_compress_ctx(5, 1, 2, data.size(), data.data(), out.data(), out.size(), "zstd", 0, 1);
                out.resize((size_t)std::max(n, 0));
                other.swap(out);
            }).join();
            ok = ok && other == want;
        }
        try {
            const BloscZctx given(zctx);
            throw 1;
        }
        catch (int){}
        Bytes out(data.size()+BLOSC_MAX_OVERHEAD);
        ok = ok && blosc_compress_ctx(5, 1, 2, data.size(), data.data(), out.data(), out.size(), "zstd", 0, 1) == (int)want.size();
        if (ZSTD_sizeof_CCtx(zctx) != unused){
            std::fprintf(stderr, "    a context was used that was not given, or not to that thread\n");
            ok = false;
        }
        ok = ok && bloscChunk(data, 2, 5, 1, zctx) == want;
        if (ZSTD_sizeof_CCtx(zctx) < (1 << 20)){
            std::fprintf(stderr, "    the context given was not used\n");
            ok = false;
        }
        ZSTD_freeCCtx(zctx);
        return ok;
    });

    // An array of n chunks of cx x cy x cz elements side by side along its last axis (in the shards of a v3 array,
    // perShard chunks each), in F order, so that a chunk's bytes are a piece of the data's
    struct Arr {
        std::string path, dtype;
        int fmt = 2, level = 1;
        uint64_t ts = 2, n = 4, cx = 128, cy = 64, cz = 32, perShard = 0;
        bool codec = false;     // (the zstd codec itself, v3 arrays: blosc's zstd otherwise)
        Bytes data;
        std::vector<Bytes> files;   // (what its files should hold: see fill)
    };
    auto create = [&](Arr& a){
        std::error_code ec;
        std::filesystem::remove_all(a.path, ec);
        zarr Z;
        Z.set_fileName(a.path);
        if (a.fmt == 3) Z.set_zarr_format(3);
        Z.set_cname("zstd"); Z.set_clevel(a.level); Z.set_order("F");
        Z.set_chunks({a.cx, a.cy, a.cz*std::max<uint64_t>(1, a.perShard)});
        Z.set_dtype(a.dtype); Z.set_shape({a.cx, a.cy, a.cz*a.n});
        if (a.perShard){ Z.set_shard(true); Z.set_chunk_shape({a.cx, a.cy, a.cz}); }
        Z.write_zarray();
        if (a.codec){
            json m;
            { std::ifstream f(a.path+"/.zarray"); m = json::parse(f); }
            m["compressor"] = {{"id", "zstd"}, {"level", a.level}};
            std::ofstream(a.path+"/.zarray") << m.dump();
        }
    };
    // (whether the write failed)
    auto write = [&](Arr& a, std::string& why){
        zarr W(a.path);
        const V shape = {a.cx, a.cy, a.cz*a.n};
        W.set_chunkInfo({0, 0, 0}, shape);
        const bool failed = parallelWriteZarr(W, a.data.data(), {0, 0, 0}, shape, shape, a.ts*8, true, false, false) != 0;
        why = W.get_errString();
        return failed;
    };
    auto chunkPath = [&](const Arr& a, const uint64_t c){
        zarr Z(a.path);
        const std::string sep = Z.get_dimension_separator();
        return a.path+"/"+(a.fmt == 3 ? "c"+sep : std::string())+"0"+sep+"0"+sep+std::to_string(c);
    };
    // Its data, and what its files should hold at its level: what blosc (or zstd) makes of each chunk with no context kept
    auto fill = [&](Arr& a, const int kind, const uint64_t seed){
        const uint64_t sB = a.cx*a.cy*a.cz*a.ts, perFile = std::max<uint64_t>(1, a.perShard);
        a.data = makeData(sB*a.n, a.ts, kind, seed);
        a.files.assign(a.n/perFile, {});
        for (uint64_t c = 0; c < a.n; c++){
            const Bytes chunk(a.data.begin()+c*sB, a.data.begin()+(c+1)*sB);
            Bytes b;
            if (a.codec){
                b.resize(ZSTD_compressBound(sB));
                b.resize(ZSTD_compress(b.data(), b.size(), chunk.data(), sB, a.level));
            }
            else b = bloscChunk(chunk, a.ts, a.level, BLOSC_SHUFFLE, nullptr);
            a.files[c/perFile].insert(a.files[c/perFile].end(), b.begin(), b.end());
        }
    };
    // Its files hold that, and it reads back equal
    auto right = [&](const Arr& a){
        for (uint64_t f = 0; f < a.files.size(); f++){
            Bytes got = readFile(chunkPath(a, f));
            // (a shard's index, 16 bytes a chunk and a checksum, follows its chunks)
            if (a.perShard && got.size() == a.files[f].size()+16*a.perShard+4) got.resize(a.files[f].size());
            if (got != a.files[f]){
                std::fprintf(stderr, "    %s, level %d, %d threads: file %d has other bytes\n", a.path.c_str(), a.level, omp_get_max_threads(), (int)f);
                return false;
            }
        }
        Bytes back(a.data.size());
        zarr R(a.path);
        const V shape = {a.cx, a.cy, a.cz*a.n};
        R.set_chunkInfo({0, 0, 0}, shape);
        if (parallelReadZarr(R, back.data(), {0, 0, 0}, shape, shape, a.ts*8, true, false, false) || back != a.data){
            std::fprintf(stderr, "    %s, level %d: read back wrong %s\n", a.path.c_str(), a.level, R.get_errString().c_str());
            return false;
        }
        return true;
    };
    const std::vector<std::pair<std::string, uint64_t>> dtypes = {{"|u1", 1}, {"<u2", 2}, {"<f4", 4}, {"<u8", 8}};

    check("writes store the bytes c-blosc makes by itself: levels 1 to 9, 1 to 8 bytes an element, v2, v3 and shards, 1 and 4 threads and more than chunks", [&](){
        bool ok = true;
        std::string why;
        int k = 0;
        for (int level = 1; level <= 9; level++) for (const auto& t : dtypes) for (int layout = 0; layout < 3; layout++){
            k++;
            if (level >= 8 && layout != k%3) continue;
            Arr a;
            a.path = dir+"/bz_same.zarr";
            a.level = level; a.dtype = t.first; a.ts = t.second;
            a.fmt = layout ? 3 : 2;
            a.perShard = layout == 2 ? 2 : 0;
            a.cz = 64/a.ts;     // (chunks of 512 KiB)
            fill(a, k%3, (uint64_t)k);
            for (const int threads : {1, 4, 9}){
                omp_set_num_threads(threads);
                create(a);
                if (write(a, why)){
                    std::fprintf(stderr, "    write failed: %s\n", why.c_str());
                    ok = false;
                }
                else ok = right(a) && ok;
            }
        }
        omp_set_num_threads(maxThreads);
        return ok;
    });

    check("writes of blosc's zstd and of the zstd codec one after another on one thread, after a failed write and after releaseBuffers", [&](){
        bool ok = true;
        std::string why;
        Arr blosc, frames;
        blosc.path = dir+"/bz_blosc.zarr";
        frames.path = dir+"/bz_frames.zarr";
        blosc.dtype = frames.dtype = "<u2";
        frames.codec = true;
        omp_set_num_threads(1);
        auto both = [&](){
            for (const int level : {5, 1, 9, 3}){
                blosc.level = frames.level = level;
                fill(blosc, 0, 5);
                fill(frames, 0, 6);
                for (Arr* a : {&blosc, &frames, &blosc}){
                    create(*a);
                    if (write(*a, why)) throw "write failed: "+why;
                    ok = right(*a) && ok;
                }
            }
        };
        both();
        // (a folder in a chunk file's place: the write fails once the chunk is compressed)
        blosc.level = 5;
        fill(blosc, 0, 5);
        for (const int threads : {1, 4}){
            omp_set_num_threads(threads);
            create(blosc);
            const std::string in = chunkPath(blosc, 1);
            std::filesystem::create_directories(in+"/x");
            if (!write(blosc, why)){
                std::fprintf(stderr, "    a write over a folder did not fail\n");
                ok = false;
            }
            std::filesystem::remove_all(in);
            if (write(blosc, why)) throw "write after a failed one failed: "+why;
            ok = right(blosc) && ok;
        }
        omp_set_num_threads(1);
        releaseBuffers();
        both();
        omp_set_num_threads(maxThreads);
        return ok;
    });

#ifdef COUNTS_ALLOCATIONS
    check("writes keep their threads' contexts: two of them make at most one allocation of 1 MiB or more a thread (c-blosc by itself: one a block)", [&](){
        bool ok = true;
        std::string why;
        Arr a;
        a.path = dir+"/bz_count.zarr";
        a.dtype = "<u2"; a.level = 5; a.n = 8;
        fill(a, 0, 7);
        // (what c-blosc by itself allocates for one of its chunks of 512 KiB)
        const Bytes chunk(a.data.begin(), a.data.begin()+(1 << 19));
        int64_t before = bigAllocations;
        bloscChunk(chunk, 2, 5, 1, nullptr);
        const int64_t alone = bigAllocations-before;
        for (const int threads : {1, 4}){
            omp_set_num_threads(threads);
            int64_t made[2];
            for (int64_t &m : made){
                create(a);
                before = bigAllocations;
                if (write(a, why)) throw "write failed: "+why;
                m = bigAllocations-before;
            }
            ok = right(a) && ok;
            std::printf("    %d threads, 8 chunks: %d big allocations, then %d; c-blosc by itself %d a chunk\n", threads, (int)made[0], (int)made[1], (int)alone);
            // (of 4 threads one may get its first chunk in the second write)
            ok = ok && alone >= 1 && made[0]+made[1] <= threads && (threads > 1 || made[1] == 0);
        }
        omp_set_num_threads(maxThreads);
        return ok;
    });
#endif

    std::error_code ec;
    for (const char* n : {"/bz_same.zarr", "/bz_blosc.zarr", "/bz_frames.zarr", "/bz_count.zarr"}) std::filesystem::remove_all(dir+n, ec);
    std::printf("%d of %d checks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
