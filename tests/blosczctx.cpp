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
// Then, as blosc is at hand: the chunks that GPU reads decompress on the CPU (decodeOnHost, src/gpu/gpucommon.h), by fewer and
// by more threads than chunks: how threads share the blocks, the values, and the errors of damaged chunks. (No GPU.)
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

#include <chrono>
#include <system_error>
#include <omp.h>
#include "blosc.h"
#include "blosczctx.h"
#include "gpu/gpucommon.h"
#include "gpu/gpucrew.h"
#include "helperfunctions.h"
#ifdef __linux__
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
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

    // A chunk of n bytes in blocks of bs, and its blocks stored last first
    auto made = [&](const char* codec, const Bytes& data, const size_t ts, const int level, const int shuffle, const size_t bs){
        Bytes out(data.size()+BLOSC_MAX_OVERHEAD);
        const int n = blosc_compress_ctx(level, shuffle, ts, data.size(), data.data(), out.data(), out.size(), codec, bs, 1);
        if (n <= 0) throw std::string("blosc_compress_ctx returned ")+std::to_string(n);
        out.resize((size_t)n);
        return out;
    };
    auto int32At = [](const Bytes& b, const size_t at){ int32_t v; std::memcpy(&v, b.data()+at, 4); return v; };
    auto blocksOf = [&](const Bytes& c){ return (int32At(c, 4)+int32At(c, 8)-1)/int32At(c, 8); };
    auto backwards = [&](const Bytes& c){
        if (c[2] & 2) return c;     // (stored as it is: no list of its blocks)
        const int n = blocksOf(c);
        Bytes out(c.begin(), c.begin()+16+4*n);
        for (int k = n-1; k >= 0; k--){
            const int32_t from = int32At(c, 16+4*k), to = k+1 < n ? int32At(c, 16+4*(k+1)) : (int32_t)c.size(), at = (int32_t)out.size();
            out.insert(out.end(), c.begin()+from, c.begin()+to);
            std::memcpy(out.data()+16+4*k, &at, 4);
        }
        return out;
    };
    struct Stored { std::string codec; Bytes bytes, data; };
    const std::string bloscName = "blosc", chunkName = "a/0.0.0";
    // Decodes them, in runs of `least` or more (small ones: every codec's chunks are shared); the values right and nothing written outside each chunk's place, or the error given
    auto decodes = [&](const std::vector<const Stored*>& in, const int threads, const int cpus, const std::string& want, const char* what, const uint64_t least = 1 << 18){
        std::vector<Bytes> out(in.size());
        std::vector<czcuda::HostChunk> todo;
        for (size_t i = 0; i < in.size(); i++){
            out[i].assign(in[i]->data.size()+128, 0xEE);
            todo.push_back({&in[i]->codec, &chunkName, in[i]->bytes.data(), in[i]->bytes.size(), out[i].data()+64, in[i]->data.size(), nullptr});
        }
        const std::string got = czcuda::decodeOnHost(todo, threads, cpus, least);
        bool ok = got == want && czcuda::HostThreads::inUse() == 0;
        if (!ok) std::fprintf(stderr, "    %s, %d chunks, %d threads: \"%s\" instead of \"%s\"\n", what, (int)in.size(), threads, got.c_str(), want.c_str());
        for (size_t i = 0; i < in.size(); i++){
            bool same = !want.empty() || std::equal(in[i]->data.begin(), in[i]->data.end(), out[i].begin()+64);
            for (size_t k = 0; k < 64; k++) same = same && out[i][k] == 0xEE && out[i][out[i].size()-1-k] == 0xEE;
            if (!same) std::fprintf(stderr, "    %s, %d chunks, %d threads: chunk %d is wrong\n", what, (int)in.size(), threads, (int)i);
            ok = ok && same;
        }
        return ok;
    };
    // (what decodeChunk says of it)
    auto errorOf = [&](const Stored& s){
        Bytes out(s.data.size());
        std::string why;
        return decodeChunk(s.codec, false, s.bytes.data(), s.bytes.size(), out.data(), out.size(), why) ? "The chunk "+chunkName+" "+why : std::string();
    };

#ifdef __linux__
    check("chunks decompressed for the GPU: no more threads than CPUs, nor than the call has, nor than other calls leave", [&](){
        auto running = [](){
            int n = 0;
            for (const auto& t : std::filesystem::directory_iterator("/proc/self/task")){ (void)t; n++; }
            return n;
        };
        Stored s{bloscName, {}, makeData(4 << 20, 2, 0, 3)};
        s.bytes = made("zstd", s.data, 2, 1, 1, 1 << 16);
        // (the pool's threads start when they are first needed, and stay)
        const int before = running();
        // (a thread that was joined can still be listed for some ms: up to 28 were seen)
        auto back = [&](){
            for (int ms = 0; running() != before && ms < 10000; ms++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return running() == before;
        };
        // (a process that may start no more threads: the calling one does it all. root has no such limit)
        bool alone = true;
        rlimit was;
        if (!getrlimit(RLIMIT_NPROC, &was)){
            rlimit one = was;
            one.rlim_cur = 1;
            setrlimit(RLIMIT_NPROC, &one);
            bool refused = false;
            try{ std::thread([](){}).join(); }
            catch (const std::system_error&){ refused = true; }
            if (refused){
                try{ alone = decodes({&s}, 16, 16, "", "no more threads") && running() == before; }
                catch (const std::exception& e){ std::fprintf(stderr, "    no more threads: %s\n", e.what()); alone = false; }
            }
            setrlimit(RLIMIT_NPROC, &was);
            alone = back() && alone;
            std::printf("    a process that may start no more threads: %s\n", refused ? "tried" : "NOT TRIED, this user has no such limit");
        }
        bool ok = decodes({&s}, 1, 16, "", "one thread") && running() == before && alone;
        // (c-blosc2 starts threads of its own then)
        setenv("BLOSC_NTHREADS", "4", 1);
        ok = decodes({&s}, 16, 16, "", "BLOSC_NTHREADS of 4") && back() && chunkBlockBytes(bloscName, s.bytes.data(), s.bytes.size(), s.data.size()) == 0 && ok;
        setenv("BLOSC_NTHREADS", "1", 1);
        ok = chunkBlockBytes(bloscName, s.bytes.data(), s.bytes.size(), s.data.size()) == (uint64_t)int32At(s.bytes, 8) && ok;
        unsetenv("BLOSC_NTHREADS");
        ok = decodes({&s}, 16, 1, "", "one CPU") && running() == before && ok;
        // (the quick codecs' chunks, and one stored as it is: a thread a chunk, however many there are)
        for (const char* codec : {"blosclz", "lz4", "lz4hc", "zstd"}){
            const Stored q{bloscName, made(codec, s.data, 2, codec[0] == 'z' ? 0 : 5, 1, 1 << 16), s.data};
            ok = decodes({&q}, 16, 16, "", codec) && running() == before && ok;
        }
        // (other calls use 14 of 16 CPUs; then more than all, and this one still has a thread)
        std::vector<uint8_t> out(s.data.size());
        const std::vector<czcuda::HostChunk> todo{{&s.codec, &chunkName, s.bytes.data(), s.bytes.size(), out.data(), out.size(), nullptr}};
        {
            const czcuda::HostThreads others(1, 14, 16);
            ok = others.count() == 14 && czcuda::HostThreads::inUse() == 14 && ok;
            {
                const czcuda::HostThreads more(3, 8, 16), none(1, 8, 16);
                ok = more.count() == 3 && none.count() == 1 && czcuda::HostThreads::inUse() == 18 && ok;
                ok = czcuda::decodeOnHost(todo, 16, 16, 1 << 18).empty() && running() == before && ok;
            }
            ok = czcuda::decodeOnHost(todo, 16, 16, 1 << 18).empty() && running() == before+1 && out == s.data && ok;
            const pid_t child = fork();
            if (child == 0) _exit(czcuda::HostThreads::inUse() == 0 ? 0 : 1);
            int status = 1;
            ok = child > 0 && waitpid(child, &status, 0) == child && status == 0 && ok;
        }
        ok = czcuda::HostThreads::inUse() == 0 && ok;
        // (each call that shares chunks has at most its even part of the CPUs, or what is left of them; one with a thread a chunk
        // is not counted among them; once the others ended, a call has all CPUs again)
        {
            const czcuda::HostThreads first(1, 4, 16);
            const czcuda::HostThreads second(1, 16, 16);
            const czcuda::HostThreads third(1, 16, 16);
            if (first.count() != 4 || second.count() != 8 || third.count() != 4){
                std::fprintf(stderr, "    %d, %d and %d threads for three calls that share\n", first.count(), second.count(), third.count());
                ok = false;
            }
        }
        {
            const czcuda::HostThreads plain(4, 4, 16);
            const czcuda::HostThreads only(1, 16, 16);
            if (only.count() != 12){ std::fprintf(stderr, "    %d threads beside a call with a thread a chunk\n", only.count()); ok = false; }
        }
        {
            const czcuda::HostThreads last(1, 16, 16);
            if (last.count() != 16){ std::fprintf(stderr, "    %d threads once the others ended\n", last.count()); ok = false; }
        }
        ok = czcuda::HostThreads::inUse() == 0 && ok;
        ok = decodes({&s}, 16, 3, "", "three CPUs") && running() == before+2 && ok;
        ok = decodes({&s}, 5, 16, "", "five threads") && running() == before+4 && ok;
        if (!ok) std::fprintf(stderr, "    %d threads before, %d after\n", before, running());
        const int cpus = processCpus(), may = omp_get_num_procs();
        const double share = processCpuShare()*(double)sysconf(_SC_NPROCESSORS_ONLN);
        if (cpus < 1 || cpus > may || cpus < std::min((double)may, share)-0.01){
            std::fprintf(stderr, "    %d CPUs, with %d to run on and a share of %.2f\n", cpus, may, share);
            ok = false;
        }
        return ok;
    });
#endif

    check("chunks decompressed for the GPU: two threads a chunk or more share the chunks, each block once, evenly; else a chunk is one thread's", [&](){
        const Bytes data = makeData(3000000, 2, 0, 1), small = makeData(100000, 2, 0, 1);
        const Stored blocks{bloscName, made("zlib", data, 2, 1, 1, 1 << 15), data}, big{bloscName, made("zstd", data, 2, 1, 1, 1 << 17), data},
                     tiny{bloscName, made("zstd", small, 2, 1, 1, 1 << 12), small}, flat{bloscName, made("zstd", data, 2, 0, 1, 1 << 17), data},
                     quick{bloscName, made("lz4", data, 2, 5, 1, 1 << 15), data}, whole{"gzip", Bytes(100), data};
        const Bytes none(6 << 20, 0);
        const Stored zeros{bloscName, made("zstd", none, 2, 1, 1, 1 << 17), none};
        std::vector<uint8_t> place(1);
        bool ok = true;
        auto shared = [&](const std::vector<const Stored*>& in, const int threads){
            std::vector<czcuda::HostChunk> todo;
            for (const Stored* s : in) todo.push_back({&s->codec, &chunkName, s->bytes.data(), s->bytes.size(), place.data(), s->data.size(), nullptr});
            return czcuda::shareChunks(todo, threads);
        };
        // (a chunk's bytes count up to 8 times, those of one that is mostly zeros once; lz4's chunk and one stored as it is are one thread's)
        auto slow = [&](const Stored* s){ return std::min<uint64_t>(8, 1+20*s->bytes.size()/s->data.size()); };
        auto alone = [&](const Stored* s){ return s == &whole || s == &quick || s == &flat; };
        for (const int threads : {1, 2, 3, 4, 7, 8, 16}) for (int n = 1; n <= 17; n++) for (int kinds = 0; kinds < 4; kinds++){
            std::vector<const Stored*> in;
            uint64_t total = 0, most = 0;
            int wholes = 0;
            for (int i = 0; i < n; i++){
                in.push_back(kinds == 2 && i%3 == 1 ? &whole : kinds == 3 ? (i%4 == 1 ? &flat : i%4 == 2 ? &quick : &big) : kinds && i%2 ? &big : &blocks);
                if (alone(in.back())){ wholes++; continue; }
                total += in.back()->data.size()*slow(in.back());
                most = std::max(most, (uint64_t)int32At(in.back()->bytes, 8)*slow(in.back()));
            }
            const auto share = shared(in, threads);
            const int others = n-wholes, runs_most = std::min<int>(threads-wholes, (int)(total >> 22));
            bool right = share.empty() == (n >= threads || others == 0 || runs_most < 2*others) && (int)share.size() <= threads;
            std::vector<uint64_t> next(n, 0);
            const uint64_t runs = share.size()-std::min<size_t>(share.size(), wholes);
            for (const auto& run : share){
                uint64_t work = 0;
                for (const auto& p : run){
                    if (alone(in[p.chunk])){ right = right && !p.to && run.size() == 1; next[p.chunk]++; continue; }
                    const uint64_t bs = (uint64_t)int32At(in[p.chunk]->bytes, 8);
                    right = right && p.from == next[p.chunk] && p.to > p.from;
                    next[p.chunk] = p.to;
                    work += (p.to-p.from)*bs*slow(in[p.chunk]);
                }
                right = right && work <= total/std::max<uint64_t>(1, runs)+2*most;
            }
            for (int i = 0; i < n && !share.empty(); i++) right = right && next[i] == (alone(in[i]) ? 1u : (uint64_t)blocksOf(in[i]->bytes));
            if (!right) std::fprintf(stderr, "    %d chunks (%d), %d threads: %d runs, not as they should be\n", n, kinds, threads, (int)share.size());
            ok = ok && right;
        }
        // (a header that says blocks of 64 bytes: such a chunk is one thread's)
        Bytes header = blocks.bytes;
        const int32_t few = 64;
        std::memcpy(header.data()+8, &few, 4);
        ok = ok && chunkBlockBytes(bloscName, blocks.bytes.data(), blocks.bytes.size(), data.size()) == (uint64_t)int32At(blocks.bytes, 8) &&
             chunkBlockBytes(bloscName, header.data(), header.size(), data.size()) == 0;
        // (stored in a twelfth of its size, and in a byte less: one thread's then)
        Bytes little(none.size()/12);
        std::copy(zeros.bytes.begin(), zeros.bytes.end(), little.begin());
        const uint64_t zeroBlocks = (uint64_t)int32At(zeros.bytes, 8);
        ok = ok && zeroBlocks < none.size() && chunkBlockBytes(bloscName, little.data(), little.size(), none.size()) == zeroBlocks &&
             chunkBlockBytes(bloscName, little.data(), little.size()-1, none.size()) == 0;
        // (its bytes count twice: 12 MiB of work are three runs)
        const Stored twelfth{bloscName, little, none};
        ok = ok && slow(&twelfth) == 2 && shared({&twelfth}, 8).size() == 3;
        // (too little for a second thread to be a gain)
        return shared({&tiny}, 8).empty() && shared({&tiny, &tiny}, 8).empty() && shared({&quick}, 8).empty() && shared({&flat}, 8).empty() && shared({&zeros}, 8).empty() &&
               shared({&big}, 8).size() == std::min<uint64_t>(std::min(8, blocksOf(big.bytes)), data.size()*slow(&big) >> 22) && slow(&big) >= 4 && ok;
    });

    check("chunks decompressed for the GPU: a forecast counts as many threads at work as the reader has, whichever chunks they can share", [&](){
        const Bytes data = makeData(3000000, 2, 0, 1), small = makeData(100000, 2, 0, 1), none(6 << 20, 0);
        const Bytes empty = made("zstd", none, 2, 1, 1, 1 << 17);
        Bytes little(none.size()/12), less(none.size()/12-1);
        std::copy(empty.begin(), empty.end(), little.begin());
        std::copy(empty.begin(), empty.end(), less.begin());
        // (3,000,000 bytes: the last block is a short one. Shared: zstd, zlib, and a chunk stored in a twelfth of its size. One thread's: the
        // quick codecs', one stored as it is, a byte less than a twelfth, a small one, and another codec's)
        const std::vector<Stored> kinds{{bloscName, made("zstd", data, 2, 1, 1, 1 << 17), data}, {bloscName, made("zlib", data, 2, 1, 1, 1 << 15), data}, {bloscName, little, none},
                                        {bloscName, made("lz4", data, 2, 5, 1, 1 << 15), data}, {bloscName, made("blosclz", data, 2, 5, 1, 1 << 15), data}, {bloscName, made("zstd", data, 2, 0, 1, 1 << 17), data},
                                        {bloscName, less, none}, {bloscName, made("zstd", small, 2, 1, 1, 1 << 12), small}, {"gzip", Bytes(100), data}};
        std::vector<uint8_t> place(1);
        auto chunksOf = [&](const std::vector<int>& which){
            std::vector<czcuda::HostChunk> todo;
            for (const int k : which) todo.push_back({&kinds[k].codec, &chunkName, kinds[k].bytes.data(), kinds[k].bytes.size(), place.data(), kinds[k].data.size(), nullptr});
            return todo;
        };
        bool ok = true;
        int shares = 0, wrong = 0;
        for (const int threads : {1, 2, 3, 4, 7, 8, 16, 24}) for (const int cpus : {2, 5, 64}) for (int a = 0; a < (int)kinds.size(); a++) for (int b = -1; b < (int)kinds.size(); b++) for (const int n : {1, 2, 5}){
            if (b >= 0 && n == 1) continue;
            std::vector<int> which;
            for (int i = 0; i < n; i++) which.push_back(b >= 0 && i%2 ? b : a);
            const auto todo = chunksOf(which);
            const auto share = czcuda::shareChunks(todo, std::min(threads, cpus));
            // (a thread a chunk is what a read has always had, whatever the CPUs)
            const int reader = share.empty() ? std::min(threads, n) : (int)share.size();
            const czcuda::HostCrew h = czcuda::hostPieces(todo, threads, cpus);
            const gpuask::Crew crew = gpuask::threadsFor(h.threads, (uint64_t)n, h.pieces);
            ok = h.threads == (share.empty() ? threads : reader) && share.empty() == !h.pieces && ok;
            const double told = std::min((double)crew.cpus, crew.units);
            shares += !share.empty();
            if (told != reader && wrong++ < 5) std::fprintf(stderr, "    %d chunks of kinds %d and %d, %d threads, %d CPUs: %g threads told, the reader has %d\n", n, a, b, threads, cpus, told, reader);
        }
        // (each block is a piece, the short last one too. The size of the blocks is in the chunk's header: blosc need not take the one asked for)
        auto blocksIn = [&](const int k){
            const int64_t size = int32At(kinds[k].bytes, 8), n = (int64_t)kinds[k].data.size();
            ok = size > 0 && n%size != 0 && ok;
            return (int)(n/size)+1;
        };
        const int one = (int)czcuda::hostPieces(chunksOf({0}), 4, 64).pieces, two = (int)czcuda::hostPieces(chunksOf({1, 3}), 4, 64).pieces, zstd = blocksIn(0), zlib = blocksIn(1);
        ok = one == zstd && two == zlib+1 && ok;
        if (!ok) std::fprintf(stderr, "    %d and %d pieces, %d and %d blocks\n", one, two, zstd, zlib);
        return ok && !wrong && shares > 100;
    });

    check("chunks decompressed for the GPU: every codec, shuffle and item size, a shorter last block, blocks in any order, 1 to 16 threads, more and fewer than chunks", [&](){
        bool ok = true;
        int k = 0;
        for (const char* codec : {"blosclz", "lz4", "lz4hc", "zlib", "zstd"}) for (const int shuffle : {0, 1, 2}) for (const size_t ts : {1, 2, 4, 8, 16}){
            std::vector<Stored> all;
            for (int i = 0; i < 5; i++){
                k++;
                // (whole blocks, and a last one of a few items; every 7th chunk's data does not compress; level 0: stored as it is)
                const size_t bytes = (i%2 ? 1 << 20 : 1100000/ts*ts)*(i < 2 ? 3 : 1);
                Stored s{bloscName, {}, makeData(bytes, std::min<size_t>(ts, 8), k%7 == 0 ? 2 : k%2, (uint64_t)k)};
                s.bytes = made(codec, s.data, ts, i == 3 ? 0 : 1+k%5, shuffle, (size_t)1 << (13+k%5));
                if (i == 1 || i == 4) s.bytes = backwards(s.bytes);
                all.push_back(std::move(s));
            }
            const std::string what = std::string(codec)+", shuffle "+std::to_string(shuffle)+", "+std::to_string(ts)+" bytes an item";
            for (const int threads : {1, 2, 3, 4, 8, 16}) for (const int n : {1, 2, 5}){
                std::vector<const Stored*> in;
                for (int i = 0; i < n; i++) in.push_back(&all[(i+threads)%5]);
                ok = decodes(in, threads, 16, "", what.c_str()) && ok;
            }
        }
        return ok;
    });

    check("chunks decompressed for the GPU: a damaged chunk's error is decodeChunk's, that of its first bad block; other codecs' chunks beside", [&](){
        bool ok = true;
        const Bytes data = makeData(4400000, 2, 0, 9);
        Stored good{bloscName, made("zlib", data, 2, 1, 1, 1 << 14), data}, plain{"zstd", Bytes(ZSTD_compressBound(data.size())), data}, stored{"none", data, data};
        plain.bytes.resize(ZSTD_compress(plain.bytes.data(), plain.bytes.size(), data.data(), data.size(), 1));
        for (const int threads : {1, 2, 4, 8, 16}) ok = decodes({&good, &plain, &stored}, threads, 16, "", "codecs side by side") && ok;
        for (const char* codec : {"blosclz", "lz4", "zlib", "zstd"}) for (int how = 0; how < 8; how++){
            Stored s{bloscName, made(codec, data, 2, 5, 1, 1 << 14), data};
            const int last = blocksOf(s.bytes)-1;
            auto put = [&](const size_t at, const int32_t v){ std::memcpy(s.bytes.data()+at, &v, 4); };
            if (how == 0) put(int32At(s.bytes, 16+4*last), INT32_MAX);                  // (the last block: the size of its stream)
            if (how == 1) put(16+4*last, INT32_MAX);                                    // (its place)
            if (how == 2){ put(int32At(s.bytes, 16+4*5), INT32_MAX); put(16+4*last, -1); }  // (two bad blocks, with other errors)
            if (how == 3){ put(16+4*5, -1); put(int32At(s.bytes, 16+4*last), INT32_MAX); }
            if (how == 4) s.bytes.resize(16+4*last);                                    // (cut short: in the list of the blocks)
            if (how == 5) put(8, 1);                                                    // (blocks of a byte)
            if (how == 6) put(4, (int32_t)data.size()-2);                               // (another size)
            if (how == 7) s.bytes[2] |= 2;                                              // (said to be stored as it is)
            const std::string want = errorOf(s);
            if (want.empty()){ std::fprintf(stderr, "    %s, damage %d: no error\n", codec, how); ok = false; }
            for (const int threads : {1, 2, 4, 8, 16}){
                const std::string what = std::string(codec)+", damage "+std::to_string(how);
                ok = decodes({&s}, threads, 16, want, what.c_str()) && ok;
                ok = decodes({&good, &s, &plain}, threads, 16, want, what.c_str()) && ok;
            }
        }
        return ok;
    });

    std::error_code ec;
    for (const char* n : {"/bz_same.zarr", "/bz_blosc.zarr", "/bz_frames.zarr", "/bz_count.zarr"}) std::filesystem::remove_all(dir+n, ec);
    std::printf("%d of %d checks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
