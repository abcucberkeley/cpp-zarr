#include "gpucommon.h"
#include "../atend.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <system_error>
#include "kernels_ptx.h"
#include "start_ptx.h"
#include "../helperfunctions.h"
#include "../parallelreadzarr.h"
#ifndef _WIN32
#include <pthread.h>
#endif
#ifdef __linux__
#include <fcntl.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#endif

namespace czcuda {

// ---------------------------------------------------------------- host threads
// Whether the calling thread waited on the storage since at, which is set to now: it slept, and did nothing, though it had
// a CPU, for longer than it computed and than 50 us. Not any sleep: reads of files in memory sleep too, 15 to 20 us where
// two threads read one page of a tmpfs. And not the time it waited for a CPU, milliseconds with many more threads than CPUs:
// without that taken off, runs of files in memory went back to every thread now and then. It is asked only of an item that
// seems to have waited, as the asking takes longer than a small file's copy, and so counts from when the thread last asked:
// after a time of files in memory each thread's first item from the storage may be missed (not where take asked as the item
// began). Where the kernel does not say, 0.
// An item that took 50 us or less cannot have waited longer: the wall clock alone, which is read without a system call, says so, and
// the rest is asked of longer items only (all of it after each item took 3 us, on 512 files of a few hundred bytes a tenth of the read). It then
// counts from the last item it was asked of, so what the thread waited since is taken for this item's as far as it is no longer than the item,
// less 50 us for each of the items between that may have slept: a wait behind many of those may be missed, once, as the next item counts from this one
// Not Linux: always, so that no run has few threads.
namespace {
struct ThreadTimes { int64_t wall = 0, cpu = 0, sleeps = 0, began = 0, brief = 0; };   // (began: the item; brief: the items of 50 us or less since; the others: as last asked)
#ifdef __linux__
// The time the calling thread waited for a CPU so far, in ns
int64_t queuedNs(){
    char t[96];
    const int fd = open("/proc/thread-self/schedstat", O_RDONLY | O_CLOEXEC);
    if(fd < 0) return 0;
    const ssize_t n = read(fd, t, sizeof(t)-1);
    close(fd);
    t[n > 0 ? n : 0] = 0;
    long long ran = 0, queued = 0;
    return std::sscanf(t, "%lld %lld", &ran, &queued) == 2 ? queued : 0;
}
thread_local int64_t queuedBefore = 0;   // (as last asked)
int64_t wallNs(){
    timespec w{};
    clock_gettime(CLOCK_MONOTONIC, &w);
    return (int64_t)w.tv_sec*1000000000+w.tv_nsec;
}
#endif
void take(ThreadTimes &t, const bool queued = false){
#ifdef __linux__
    if(queued) queuedBefore = queuedNs();
    timespec c{};
    rusage u{};
    t.wall = t.began = wallNs();
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c);
    getrusage(RUSAGE_THREAD, &u);
    t.cpu = (int64_t)c.tv_sec*1000000000+c.tv_nsec;
    t.sleeps = u.ru_nvcsw;
    t.brief = 0;
#else
    (void)t;
    (void)queued;
#endif
}
bool storageWait(ThreadTimes &at){
#ifdef __linux__
    const int64_t now = wallNs(), took = now-at.began;
    at.began = now;
    if(took <= 50000){
        at.brief++;
        return false;
    }
    const ThreadTimes was = at;
    take(at);
    // (each of the short items may have slept for as long as it took, and those sleeps are not this item's)
    const int64_t idle = at.wall-was.wall-(at.cpu-was.cpu)-50000*std::min(was.brief, at.sleeps-was.sleeps), waited = std::min(took, idle), least = std::max<int64_t>(took-waited, 50000);
    if(at.sleeps == was.sleeps || waited <= least) return false;
    const int64_t queued = queuedNs(), since = queued-queuedBefore;
    queuedBefore = queued;
    return std::min(took, idle-since) > least;
#else
    (void)at;
    return true;
#endif
}
}  // namespace

// The first job that takes one more of the pool's threads, or the end (under m)
std::deque<std::shared_ptr<Pool::Job>>::iterator Pool::joinable(){
    return std::find_if(jobs.begin(), jobs.end(), [&](const std::shared_ptr<Job> &j){ return j->wide.load() || (fewIn < few && j->next.load() < j->n); });
}

// All the threads a job asked for, from now on
void Pool::widen(Job &j){
    std::lock_guard<std::mutex> g(m);
    if(j.wide.exchange(true)) return;
    // (those in it no longer count, which leaves room in others)
    for(int k = j.want-j.joined+j.counted; k > 0; k--) cv.notify_one();
    fewIn -= j.counted;
    j.counted = 0;
}

void Pool::work(Job &j){
    const bool reads = few > 0 && j.files != NoFiles;
    ThreadTimes at;
    if(reads && !j.wide.load()) take(at);
    while(true){
        const int64_t i = j.next.fetch_add(1);
        if(i >= j.n) return;
        // (how many items the look at this one counts for: with few threads each is looked at, to find the first that waits;
        // with all of them one in 16, as asking after every item took reads from the storage 3 to 4% longer)
        const int counts = !reads ? 0 : !j.wide.load() ? 1 : looks(i, j.turn) ? 16 : 0;
        if(counts > 1) take(at, true);
        try{
            (*j.fn)(i);
        }
        catch(const std::exception &e){
            std::lock_guard<std::mutex> g(j.dm);
            if(j.error.empty()) j.error = e.what();
        }
        catch(const std::string &e){
            std::lock_guard<std::mutex> g(j.dm);
            if(j.error.empty()) j.error = e;
        }
        if(counts){
            // (kept without a lock: an update lost to another thread's at the same moment makes a later run begin with few threads,
            // or with all, that need not)
            std::atomic<int> &w = waits[j.files];
            const int recent = w.load(std::memory_order_relaxed);
            if(storageWait(at)){
                w.store(std::min(512, recent+32*counts), std::memory_order_relaxed);
                if(!j.wide.load()) widen(j);
            }
            else if(recent > 0) w.store(recent-counts, std::memory_order_relaxed);
        }
        if(j.done.fetch_add(1)+1 == j.n){
            std::lock_guard<std::mutex> g(j.dm);
            j.dcv.notify_all();
        }
    }
}

void Pool::worker(){
    std::unique_lock<std::mutex> lk(m);
    while(true){
        auto it = jobs.end();
        cv.wait(lk, [&]{ return (it = joinable()) != jobs.end(); });
        const std::shared_ptr<Job> j = *it;
        if(++j->joined >= j->want) jobs.erase(it);
        if(!j->wide.load()){ j->counted++; fewIn++; }
        lk.unlock();
        work(*j);
        lk.lock();
        if(j->counted > 0){ j->counted--; fewIn--; }
    }
}

std::string Pool::run(const int64_t n, int width, const std::function<void(int64_t)> &fn, const Files files){
    if(n <= 0) return "";
    width = (int)std::max<int64_t>(1, std::min<int64_t>(width, n));
    auto j = std::make_shared<Job>();
    j->fn = &fn;
    j->n = n;
    j->want = width-1;
    j->files = j->want > 0 ? files : NoFiles;
    j->wide.store(j->files == NoFiles || !narrow(files));
    if(width > 1){
        std::lock_guard<std::mutex> g(m);
        // (where the process may start no more of them, the run goes on with those there are, or this one alone)
        try{ while((int)threads.size() < std::min(width-1, 512)) threads.emplace_back([this]{ worker(); }); }
        catch(const std::system_error&){}
        if(j->files != NoFiles) j->turn = turns[j->files]++;
        jobs.push_back(j);
        // (as many threads as join it: woken all for every job, the threads of a wide pool
        // cost small reads more than they gave)
        for(int k = j->wide.load() ? j->want : std::min(j->want, few-fewIn); k > 0; k--) cv.notify_one();
    }
    work(*j);
    {
        std::unique_lock<std::mutex> lk(j->dm);
        j->dcv.wait(lk, [&]{ return j->done.load() >= j->n; });
    }
    if(width > 1){
        // (a job not every thread took yet leaves the queue: its items are all done)
        std::lock_guard<std::mutex> g(m);
        auto it = std::find(jobs.begin(), jobs.end(), j);
        if(it != jobs.end()) jobs.erase(it);
    }
    return j->error;
}

Pool& pool(){
    // (few: 7, with the calling thread 8, which read arrays in memory as fast as 128 on an A100, 1 to 8 reads at once: zstd ones
    // with 4, 8, 32 and 128 CPUs, lz4 and uncompressed ones with 32; with 16 a training step beside them was slower. Never
    // destroyed: its threads may outlive static destruction)
#ifdef __linux__
    static Pool* p = new Pool(7);
#else
    static Pool* p = new Pool;
#endif
    return *p;
}

std::vector<std::vector<HostPiece>> shareChunks(const std::vector<HostChunk> &chunks, const int threads, const uint64_t least){
    const size_t n = chunks.size();
    if(n >= (size_t)std::max(1, threads)) return {};
    // (the work of a chunk's blocks and of all of it, 0 for one decoded whole: their bytes, as hostWork counts them)
    std::vector<uint64_t> block(n, 0), work(n, 0);
    uint64_t total = 0, blocks = 0;
    size_t whole = 0;
    for(size_t i = 0; i < n; i++){
        const HostChunk &c = chunks[i];
        const uint64_t bs = chunkBlockBytes(*c.compressor, c.src, c.srcLen, c.dstLen);
        if(!bs){ whole++; continue; }
        work[i] = hostWork(c.dstLen, c.srcLen);
        block[i] = work[i]/c.dstLen*bs;
        total += work[i];
        blocks += (c.dstLen+bs-1)/bs;
    }
    const uint64_t at = hostThreads((uint64_t)threads, whole, n-whole, blocks, total, least);
    if(at <= n) return {};
    const uint64_t runs = at-whole;
    std::vector<std::vector<HostPiece>> share;
    for(size_t i = 0; i < n; i++) if(!block[i]) share.push_back({{(uint32_t)i, 0, 0}});
    // (a block is of the run its first byte is in)
    for(uint64_t r = 0; r < runs; r++){
        const uint64_t a = total*r/runs, b = total*(r+1)/runs;
        std::vector<HostPiece> run;
        uint64_t at = 0;
        for(size_t i = 0; i < n; i++){
            if(!block[i]) continue;
            const auto firstFrom = [&](const uint64_t p){ return p <= at ? 0 : (std::min(p-at, work[i])+block[i]-1)/block[i]; };
            const uint64_t from = firstFrom(a), to = firstFrom(b);
            if(to > from) run.push_back({(uint32_t)i, from, to});
            at += work[i];
        }
        if(!run.empty()) share.push_back(std::move(run));
    }
    return share;
}

HostCrew hostPieces(const std::vector<HostChunk> &chunks, const int threads, const int cpus, const uint64_t least){
    const uint64_t n = chunks.size();
    if(threads <= 1 || n >= (uint64_t)threads) return {threads, 0};
    uint64_t whole = 0, blocks = 0, work = 0;
    for(const HostChunk &c : chunks){
        const uint64_t bs = chunkBlockBytes(*c.compressor, c.src, c.srcLen, c.dstLen);
        if(!bs){ whole++; continue; }
        blocks += (c.dstLen+bs-1)/bs;
        work += hostWork(c.dstLen, c.srcLen);
    }
    const uint64_t at = hostThreads((uint64_t)std::min(threads, cpus > 0 ? cpus : processCpus()), whole, n-whole, blocks, work, least);
    if(at <= n) return {threads, 0};
    return {(int)at, whole+blocks};
}

namespace {
// (the threads in the lower half, the calls that share chunks in the upper one: read and changed together)
constexpr uint64_t OneSharer = (uint64_t)1 << 32;
std::atomic<uint64_t> hostInUse{0};
#ifndef _WIN32
// (a child made by fork() has none of the parent's threads)
struct HostInUseForkReset {
    HostInUseForkReset(){ pthread_atfork(nullptr, nullptr, [](){ hostInUse.store(0, std::memory_order_relaxed); }); }
} hostInUseForkReset;
#endif
}  // namespace

HostThreads::HostThreads(const int least, const int most, const int cpus):sharer(most > least ? OneSharer : 0){
    uint64_t others = hostInUse.load(std::memory_order_relaxed);
    do {
        const int sharers = (int)((others+sharer)/OneSharer), left = cpus-(int)(others%OneSharer);
        n = std::max(least, std::min(most, std::min(left, cpus/std::max(1, sharers))));
    } while(!hostInUse.compare_exchange_weak(others, others+sharer+(uint64_t)n, std::memory_order_relaxed));
}
HostThreads::~HostThreads(){ hostInUse.fetch_sub(sharer+(uint64_t)n, std::memory_order_relaxed); }
void HostThreads::keep(const int fewer){
    if(fewer >= n) return;
    hostInUse.fetch_sub((uint64_t)(n-fewer), std::memory_order_relaxed);
    n = fewer;
}
int HostThreads::inUse(){ return (int)(hostInUse.load(std::memory_order_relaxed)%OneSharer); }

std::string decodeOnHost(const std::vector<HostChunk> &chunks, int threads, const int cpus, const uint64_t least){
    const int n = (int)chunks.size();
    const auto whole = [&](const int64_t i){
        const HostChunk &c = chunks[i];
        std::string why;
        if(decodeChunk(*c.compressor, false, c.src, c.srcLen, c.dst, c.dstLen, why)) throw Fail("The chunk "+*c.path+" "+why+(c.more ? c.more : ""));
    };
    // (whether threads could share any, before this call counts as one that uses more threads than chunks)
    uint64_t blocked = 0, total = 0;
    if(threads > n) for(const HostChunk &c : chunks){
        if(!chunkBlockBytes(*c.compressor, c.src, c.srcLen, c.dstLen)) continue;
        blocked++;
        total += hostWork(c.dstLen, c.srcLen);
    }
    const bool many = hostThreads((uint64_t)std::max(1, threads), (uint64_t)n-blocked, blocked, total, total, least) > (uint64_t)n;
    const int each = std::max(1, std::min(threads, n));
    HostThreads held(each, many ? threads : each, !many ? 0 : cpus > 0 ? cpus : processCpus());
    const auto share = many ? shareChunks(chunks, held.count(), least) : std::vector<std::vector<HostPiece>>();
    held.keep(share.empty() ? each : (int)share.size());
    threads = held.count();
    if(share.empty()) return pool().run(n, threads, whole);
    std::vector<std::atomic<bool>> failed(n);
    for(auto &f : failed) f.store(false);
    const std::string err = pool().run((int64_t)share.size(), threads, [&](int64_t k){
        for(const HostPiece &p : share[k]){
            const HostChunk &c = chunks[p.chunk];
            if(!p.to) whole(p.chunk);
            else if(!failed[p.chunk].load() && !decodeChunkBlocks(c.src, c.srcLen, c.dst, c.dstLen, p.from, p.to)) failed[p.chunk].store(true);
        }
    });
    if(!err.empty()) return err;
    if(std::none_of(failed.begin(), failed.end(), [](const std::atomic<bool> &f){ return f.load(); })) return "";
    // (a chunk some of whose blocks could not be decoded, once more as a whole: the error is that of its first bad block,
    // whichever thread met one first)
    return pool().run(n, threads, [&](int64_t i){ if(failed[i].load()) whole(i); });
}

// ---------------------------------------------------------------- GPU state
namespace {
// (the driver table, once a context was set up: setAsideOnDevice's first look, a table with a context or none; null again in a
// child made by fork(), where the parent's table, contexts and counts are not the child's: a child forked after its
// parent used CUDA cannot use it, and one forked before sets up its own contexts)
std::atomic<const Api*> queryApi{nullptr};
#ifndef _WIN32
struct QueryApiForkReset {
    QueryApiForkReset(){ pthread_atfork(nullptr, nullptr, [](){ queryApi.store(nullptr, std::memory_order_relaxed); }); }
} queryApiForkReset;
#endif
// (under Api's ctxMutex; never destroyed: see atend.h. No AtEnd: it holds little of the process's own memory, and the GPU's
// goes with the process)
Room<std::vector<std::unique_ptr<Ctx>>> ctxsRoom;
std::vector<std::unique_ptr<Ctx>> &ctxs = *new (ctxsRoom.bytes) std::vector<std::unique_ptr<Ctx>>();
}  // namespace

cppzarr_gpuroom::Rooms& rooms(){
    static Room<cppzarr_gpuroom::Rooms> bytes;
    static cppzarr_gpuroom::Rooms &all = *new (bytes.bytes) cppzarr_gpuroom::Rooms();
    return all;
}

// (Rooms::fit's waits for its own small work, one after another, within one limit: roomTaken's. waitTook: how long they have taken so far, in seconds)
static std::atomic<const Api*> waitApi{nullptr};
static thread_local double waitSeconds = 0, waitTook = 0;
static thread_local CUevent waitAfter = nullptr;
static int waitCheck(void* const s){
    const Api* const a = waitApi.load();
    const double most = waitSeconds, before = waitTook;
    auto t0 = std::chrono::steady_clock::now();
    bool started = waitAfter == nullptr;
    while(true){
        const CUresult r = a->cuStreamQuery(s);
        // (as in waitFor: the clock starts once the caller's work before the call is done)
        if(!started && a->cuEventQuery(waitAfter) != 600){ started = true; t0 = std::chrono::steady_clock::now(); }
        if(started) waitTook = before+std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        if(r != 600 /* CUDA_ERROR_NOT_READY */ || (most > 0 && waitTook > most)) return r;
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}
template <class Call> static void as(Call &f, void* const p){ f = reinterpret_cast<Call>(p); }
cppzarr_gpuroom::Calls roomCalls(const Api* a){
    waitApi = a;
    cppzarr_gpuroom::Calls c;
    void* const* const from = a->roomCalls;
    as(c.reserve, from[0]);
    as(c.unreserve, from[1]);
    as(c.create, from[2]);
    as(c.release, from[3]);
    as(c.map, from[4]);
    as(c.unmap, from[5]);
    as(c.access, from[6]);
    as(c.granularity, from[7]);
    c.set = a->cuMemsetD8Async;
    c.back = a->cuMemcpyDtoHAsync;
    c.attribute = a->cuDeviceGetAttribute;
    c.pointer = a->cuPointerGetAttribute;
    c.wait = waitCheck;
    return c;
}
bool roomTaken(const Api* a, const Ctx &c, const uint64_t p, CUstream s, const double seconds, CUevent after, double* const took){
    waitSeconds = CheckShare*seconds;
    waitTook = 0;
    waitAfter = after;
    const bool fits = rooms().fit(roomCalls(a), c.device, &c, p, s);
    if(took) *took += waitTook;
    return fits;
}

// Whether the context's kernels and buffers are still its own: not after it was reset or
// destroyed (its handle can come back for a new one), when its sentinel allocation is gone or
// belongs to another allocation (buffer IDs are never reused in a process)
static bool stillValid(const Api* a, const Ctx &x){
    if(!x.sentinel) return true;
    unsigned long long id = 0;
    return !a->cuPointerGetAttribute(&id, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x.sentinel) && id == x.sentinelId;
}

// Whether x was reset or destroyed for certain: its sentinel allocation is not there any more, or another's (stillValid is false also where the
// driver cannot say)
static bool surelyGone(const Api* a, const Ctx &x){
    if(!x.sentinel) return false;
    unsigned long long id = 0;
    const CUresult r = a->cuPointerGetAttribute(&id, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x.sentinel);
    return r == 1 /* CUDA_ERROR_INVALID_VALUE */ || (!r && id != x.sentinelId);
}

// Whether all GPU work of c's slots has ended, those set aside included: it only looks, for 2 ms at the most (a stream can say for a moment that its work
// goes on when that work's event has come), and waits for nothing. Under c's lock, with c current. No where the driver cannot say
static bool streamsEnded(const Api* a, const Ctx &c){
    if(c.stale) return c.gone;
    if(!stillValid(a, c)) return surelyGone(a, c);
    const auto t0 = std::chrono::steady_clock::now();
    const auto ended = [&](const CUstream s){
        CUresult r;
        while((r = a->cuStreamQuery(s)) == 600 /* CUDA_ERROR_NOT_READY */ && std::chrono::steady_clock::now()-t0 < std::chrono::milliseconds(2))
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        return !r;
    };
    for(const auto &s : c.slots) if(s->stream && !ended(s->stream)) return false;
    for(const auto &s : c.writeSlots) if(s->stream && !ended(s->stream)) return false;
    return true;
}

// Those of list, buffers of c's, with room around them let go, when they may and where ended() says that their work has ended; those that stay do so in it, the others go from it
template <class Ended>
static bool letGoOne(const Api* a, const Ctx &c, const uint64_t p, const RoomGoes goes, const Ended &ended){ return goes != RoomGoes::No && rooms().letGo(roomCalls(a), p, &c, ended) != cppzarr_gpuroom::Let::Kept; }
template <class Ended>
static void letGoRooms(const Api* a, const Ctx &c, std::vector<uint64_t> &list, const RoomGoes goes, const Ended &ended){
    if(list.empty()) return;
    list.erase(std::remove_if(list.begin(), list.end(), [&](const uint64_t p){ return letGoOne(a, c, p, goes, ended); }), list.end());
}

void roomShort(Ctx &c, const std::vector<uint64_t> &list){
    if(!c.roomMade || !rooms().buffers()) return;
    for(const uint64_t d : list) if(rooms().of(d, &c).behind){
        if(c.roomMade.exchange(false)) roomAsked(c, false);
        return;
    }
}

bool freeAll(const Api* a, Ctx &c, std::vector<uint64_t> &list, const RoomGoes goes){
    if(goes == RoomGoes::Short) roomShort(c, list);
    size_t n = 0;
    if(rooms().buffers()) for(uint64_t &d : list) if(rooms().of(d, &c).behind) std::swap(d, list[n++]);
    // (before any is freed: nothing may throw after that)
    if(n) c.laterRooms.reserve(c.laterRooms.size()+n);
    for(size_t i = n; i < list.size(); i++) a->cuMemFree((CUdeviceptr)list[i]);
    c.laterRooms.insert(c.laterRooms.end(), list.begin(), list.begin()+(std::ptrdiff_t)n);
    list.clear();
    int all = -1;
    letGoRooms(a, c, c.laterRooms, goes, [&]{ if(all < 0) all = streamsEnded(a, c); return all > 0; });
    // (the one whose check was not seen to end: only once its stream, of a context that is there for certain, says that it has)
    if(goes != RoomGoes::No && c.unseen && rooms().letGo(roomCalls(a), c.unseen, &rooms(), [&]{ return !c.stale && stillValid(a, c) && !a->cuStreamQuery(c.copyStream); }) != cppzarr_gpuroom::Let::Kept)
        c.unseen = 0;
    return c.laterRooms.empty();
}

// The buffers with room of a context that is gone, in its lists and in the slots that no call holds: their memory is the device's and
// outlives the context. Only those whose work was seen to end: a slot that was set aside (dead by now) keeps its own until the process ends, and so do
// all of a context that was marked "cannot tell", and one whose check was not seen to end (Ctx's unseen). One that the driver does not let go stays, for the next time. Under its lock
static void letRoomsGo(const Api* a, Ctx &x){
    if(x.roomsStay || !rooms().buffers()) return;
    const auto ended = []{ return true; };
    letGoRooms(a, x, x.laterRooms, RoomGoes::AtEnd, ended);
    letGoRooms(a, x, x.laterDev, RoomGoes::AtEnd, ended);
    for(auto &s : x.slots) if(!s->busy && !s->lost && !s->dead && s->dec && rooms().of(s->dec, &x).behind && letGoOne(a, x, s->dec, RoomGoes::AtEnd, ended)){ s->dec = 0; s->decBytes = 0; }
}

void ck(const Api* a, CUresult r, const char* what){
    if(r) throw Fail(gpuText(std::string(what)+": "+errorText(a, r)+endedText(r)));
}

// A context found reset: kept, not freed, in case a call still holds it (its kernels and buffers
// went with the reset, and are never used again); the stored-bytes buffers its slots registered
// with cuFile are deregistered, since new buffers can take their addresses; its set-aside slots'
// work went with the reset, and holds nothing up. (Marked under ctxMutex and the context's lock, which setAside
// holds when it looks.)
static void markStale(const Api* a, Ctx &x){
    const Cufile* cf = nullptr;
    std::lock_guard<std::mutex> g(x.m);
    x.stale = true;
    for(auto &s : x.slots) if(s->lost){ s->lost = false; s->dead = true; x.lostCount--; a->setAsideSlots--; }
    for(auto &s : x.writeSlots) if(s->lost){ s->lost = false; s->dead = true; x.lostCount--; a->setAsideSlots--; }
    // (a "cannot tell" mark goes with the reset too: the context's work went with it)
    // (but not its buffers with room: letRoomsGo)
    if(x.cannotTell.exchange(false)){ a->cannotTellCtxs--; x.roomsStay = true; }
    x.gone = surelyGone(a, x);
    if(x.gone) letRoomsGo(a, x);
    x.laterDev.erase(std::remove_if(x.laterDev.begin(), x.laterDev.end(), [&](const uint64_t p){ return !rooms().of(p, &x).behind; }), x.laterDev.end());
    x.laterHost.clear();
    for(auto &s : x.slots){
        if(s->busy || !s->compRegistered) continue;
        if(!cf) cf = cufile(nullptr);
        if(cf) cf->bufDeregister((const void*)(uintptr_t)s->comp);
        s->compRegistered = false;
    }
}

// (under ctxMutex, x current and found valid) Whether a slot set aside in x may still be running
// (lostWorkPendingLocked). Only x is asked: work set aside in other contexts holds up nothing in x. A context with no
// slot set aside (its lostCount, read without its lock) is neither asked nor locked: the lock of a context whose frees
// wait for its GPU work is held through them (freeOrKeep), and such a context has none set aside, as setting a slot
// aside needs that lock.
static bool lostWorkIn(const Api* a, Ctx &x){
    if(x.lostCount.load() <= 0) return false;
    std::lock_guard<std::mutex> gs(x.m);
    return lostWorkPendingLocked(a, x);
}

Ctx& context(const Api* a, CUcontext c){
    std::lock_guard<std::mutex> g(a->ctxMutex);
    for(auto &x : ctxs){
        if(x->ctx != c || x->stale) continue;
        // (a reset context: its set-aside slots' work went with the reset)
        if(!stillValid(a, *x)){
            markStale(a, *x);
            continue;
        }
        // (first: a call fails at once, touching no GPU memory, while the work of an earlier call that timed out may
        // still run in its own context, since a free there, which waits for that context's GPU work whichever context is
        // current, could wait with no limit; work set aside in other contexts, on this GPU or another, is not asked
        // about: nothing this call does waits for it. c is current: the caller made it so)
        if(lostWorkIn(a, *x)) throw Fail(gpuText(lostWorkText()));
        return *x;
    }
    auto x = std::unique_ptr<Ctx>(new Ctx());
    x->ctx = c;
    // (without a sentinel, as when the query fails, a reset goes unseen, as before)
    if(!a->cuMemAlloc(&x->sentinel, 256) &&
       a->cuPointerGetAttribute(&x->sentinelId, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x->sentinel)){
        a->cuMemFree(x->sentinel);
        x->sentinel = 0;
    }
    // (the device's compute capability: below 7.0 the kernels cannot load, and the read or write fails saying so)
    {
        CUdevice d = 0;
        int ccMajor = 0, ccMinor = 0;
        if(!a->cuCtxGetDevice(&d) && !a->cuDeviceGetAttribute(&ccMajor, 75 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR */, d) &&
           !a->cuDeviceGetAttribute(&ccMinor, 76 /* CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR */, d)) x->cc = ccMajor*10+ccMinor;
        if(x->cc > 0 && x->cc < 70){
            if(x->sentinel) a->cuMemFree(x->sentinel);
            throw Fail(gpuText(oldGpuText(x->cc)));
        }
    }
    std::string ptx;
    for(const char* p : cppzarrKernelsPtx) ptx += p;
    char log[4096] = {0};
    int opts[2] = {5 /* CU_JIT_ERROR_LOG_BUFFER */, 6 /* CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES */};
    void* vals[2] = {log, (void*)(uintptr_t)sizeof(log)};
    const CUresult r = a->cuModuleLoadDataEx(&x->mod, ptx.c_str(), 2, opts, vals);
    if(r) throw Fail(CPPZARR_GPU_ERROR_PREFIX "The GPU kernels could not be loaded ("+errorText(a, r)+endedText(r)+(log[0] ? ": "+std::string(log) : "")+
                     "): the NVIDIA driver may be too old");
    ck(a, a->cuModuleGetFunction(&x->scatter32, x->mod, "cz_scatter32"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->scatter64, x->mod, "cz_scatter64"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->resolve, x->mod, "cz_resolve"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->fill, x->mod, "cz_fill"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->check, x->mod, "cz_check"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->gather32, x->mod, "cz_gather32"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->gather64, x->mod, "cz_gather64"), "cuModuleGetFunction");
    ck(a, a->cuModuleGetFunction(&x->pack, x->mod, "cz_pack"), "cuModuleGetFunction");
    CUdevice dev = 0;
    ck(a, a->cuCtxGetDevice(&dev), "cuCtxGetDevice");
    a->cuDeviceGetAttribute(&x->sms, 16 /* CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT */, dev);
    // (the clock it names, in kHz, asked for here alone: any question to the driver can take long beside other programs' work)
    int khz = 0;
    if(!a->cuDeviceGetAttribute(&khz, 13 /* CU_DEVICE_ATTRIBUTE_CLOCK_RATE */, dev)) x->ghz = khz/1e6;
    x->device = dev;
    // (how the driver loads modules, for nvCOMP's start: see nvStartNeed. One that cannot say: as eager)
    int mode = 0;
    x->eager = !a->cuModuleGetLoadingMode || a->cuModuleGetLoadingMode(&mode) || mode != 2 /* CU_MODULE_LAZY_LOADING */;
    // (the table setAsideOnDevice reads first: set once, by the first context)
    const Api* none = nullptr;
    queryApi.compare_exchange_strong(none, a);
    ctxs.push_back(std::move(x));
    return *ctxs.back();
}

bool &insideQuestion(){
    static thread_local bool in = false;
    return in;
}

bool growForStart(const Api* a, Ctx &c, CUstream s){
    const uint64_t before = freeGpuMemory(a);
    const CUresult r = a->cuModuleLoadDataEx(&c.startModule, cppzarrStartPtx, 0, nullptr, nullptr);
    if(r){
        // (out of memory, the driver dropped the kernels' memory for it; after another error it may have: taken back at once,
        // before other code takes that room. Not had, the call is short of memory after either error: nothing of nvCOMP may
        // start without it. Whether it came back is asked anew by the call's next try, and by every launch)
        c.startModule = nullptr;
        if(r != 2 /* CUDA_ERROR_OUT_OF_MEMORY */) c.startMod = StartModNone;
        return kernelArea(a, c, s) && r != 2;
    }
    const uint64_t after = freeGpuMemory(a), least = (uint64_t)std::max(c.sms, 1)*(uint64_t(256) << 10);
    c.startMod = before && after && before >= after+least ? StartModLoaded : StartModNoGrowth;
    return true;
}

void releaseGpuBuffers(const Api* a){
    // (back at once while another GPU read or write is under way, before taking any lock: it may hold the lock of a
    // context whose frees wait for its GPU work)
    if(a->callsInFlight.load() > 0) return;
    std::lock_guard<std::mutex> g(a->ctxMutex);
    // (nothing freed, and back at once, when a GPU read or write has started meanwhile in another thread: a free waits
    // for the GPU work of its context, that call's too. A call that starts meanwhile waits for ctxMutex in context();
    // every context's lock is held to the end, so that no call takes or sets aside a slot in between: a call takes one
    // context's lock at a time, and never ctxMutex under it.)
    if(a->callsInFlight.load() > 0) return;
    struct AllLocked {
        AllLocked(){ for(auto &x : ctxs) x->m.lock(); }
        ~AllLocked(){ for(auto &x : ctxs) x->m.unlock(); }
    } locked;
    for(auto &x : ctxs){
        if(x->stale || !stillValid(a, *x)){
            x->gone = x->gone || surelyGone(a, *x);
            if(x->gone) letRoomsGo(a, *x);
            continue;
        }
        const CtxFor current(a, x->ctx);
        // (a context whose set-aside work may still run keeps everything: a free there would wait for that work, which
        // may never end. Its slots whose work has ended go back to use first, and once none is left running its buffers
        // are freed like any other's. The other contexts are freed all the same: their frees wait for no work of this
        // one.)
        if(setAsideIn(*x) && lostWorkPendingLocked(a, *x)) continue;
        // (nor is a context marked "cannot tell" freed: work may run there that no slot can be asked about, and a free
        // would wait for it; see Ctx's cannotTell)
        if(x->cannotTell.load()) continue;
        x->pastSmallest = 0;
        std::vector<uint64_t> dev;
        dev.reserve(x->laterDev.size()+x->slots.size());
        moveAll(x->laterDev, dev);
        for(const uint64_t h : x->laterHost) a->cuMemFreeHost(reinterpret_cast<void*>((uintptr_t)h));
        x->laterHost.clear();
        // (a slot no call holds has finished its GPU work: slots are given back once it has, or
        // set aside)
        for(auto &s : x->slots){
            if(s->busy || s->lost || s->dead) continue;
            if(s->compRegistered){
                if(const Cufile* cf = cufile(nullptr)) cf->bufDeregister((const void*)(uintptr_t)s->comp);
                s->compRegistered = false;
            }
            if(s->dec){ dev.push_back((uint64_t)s->dec); s->dec = 0; }
            for(CUdeviceptr* p : {&s->comp, &s->work, &s->temp}) if(*p){ a->cuMemFree(*p); *p = 0; }
            for(uint8_t** p : {&s->pinned, &s->small}) if(*p){ a->cuMemFreeHost(*p); *p = nullptr; }
            s->hostBytes = s->compBytes = s->decBytes = s->workBytes = s->tempBytes = 0;
            s->waits = 0;
            for(uint64_t &v : s->asIf) v = 0;
            s->single = s->large = false;
        }
        x->largeParts = Ctx::Undecided;
        x->largeSince = 0;
        for(auto &s : x->writeSlots){
            if(s->busy || s->lost || s->dead) continue;
            for(CUdeviceptr* p : {&s->din, &s->unc, &s->comp, &s->work, &s->temp, &s->dops, &s->packed}) if(*p){ a->cuMemFree(*p); *p = 0; }
            for(uint8_t** p : {&s->hin, &s->hres, &s->hops, &s->hout}) if(*p){ a->cuMemFreeHost(*p); *p = nullptr; }
            s->hinBytes = s->hresBytes = s->hopsBytes = s->houtBytes = 0;
            s->dinBytes = s->uncBytes = s->compBytes = s->workBytes = s->tempBytes = s->dopsBytes = s->packedBytes = 0;
        }
        freeAll(a, *x, dev, RoomGoes::AtEnd);
    }
}

const char* endedText(const Api* a, const CUresult r, const std::string &text){
    if(r >= 0) return endedText(r);
    if(!a) a = api(nullptr);
    if(!a || !a->cuGetErrorString) return "";
    for(int e = 1; e < 1000; e++){
        const char* s = nullptr;
        if(endsContext(e) && !a->cuGetErrorString(e, &s) && s && *s && text.find(s) != std::string::npos) return endedText(e);
    }
    return "";
}

int setAsideOnDevice(const Api* given, const int ordinal){
    // (the table of the first context set up; null before any: nothing was ever set aside)
    const Api* q = given ? given : queryApi.load(std::memory_order_acquire);
    if(!q || (q->setAsideSlots.load() <= 0 && q->cannotTellCtxs.load() <= 0)) return 0;
    // (any device, the counts alone: never a lock)
    if(ordinal < 0) return 1;
    try{
        // (the loaded table: null in a child made by fork() after its parent used CUDA, whose work is not the child's;
        // apiIfLoaded makes no driver call)
        const Api* a = given ? given : apiIfLoaded();
        if(!a) return 0;
        // (the thread's capture mode relaxed before any driver call, cuDeviceGet's included, as every call of the library
        // does: in the default mode a call the driver holds unsafe beside another thread's CUDA graph capture fails that
        // capture, and a stream query answering with the capture's error would read as work still running)
        const CaptureRelaxed relaxed(a);
        CUdevice dev = 0;
        if(a->cuDeviceGet(&dev, ordinal)) return -1;
        std::lock_guard<std::mutex> g(a->ctxMutex);
        int answer = 0;
        for(auto &x : ctxs){
            if(x->device != dev) continue;
            // (a mark made on a context after it was found stale: its work went with the reset)
            if(x->stale){
                if(x->cannotTell.exchange(false)) a->cannotTellCtxs--;
                continue;
            }
            // (the mark read without the context's lock, which another call's frees may hold while they wait for its GPU
            // work; the lock taken below only for a context with a slot set aside, which has no such frees)
            const bool marked = x->cannotTell.load(), aside = setAsideIn(*x);
            if(!marked && !aside) continue;
            // (a context found reset or destroyed: its work went with it, and its marks)
            if(!stillValid(a, *x)){
                if(aside) markStale(a, *x);
                else if(x->cannotTell.exchange(false)) a->cannotTellCtxs--;
                continue;
            }
            if(marked){
                answer = -1;
                continue;
            }
            const CtxFor current(a, x->ctx);
            std::lock_guard<std::mutex> gs(x->m);
            if(lostWorkPendingLocked(a, *x) && answer == 0) answer = 1;
        }
        return answer;
    }
    catch(...){
        return -1;
    }
}

int setAsideWhere(const Api* a, const Ctx* own){
    // (as context() asks for its own: each context with a slot set aside, found valid, made current and asked whether that
    // work has ended (lostWorkPendingLocked, which puts slots whose work has ended back to use); contexts found reset or
    // destroyed are passed over, their work gone. Only on the out-of-memory error path: never with ctxMutex or a context's
    // lock held, and never on a warm call)
    std::lock_guard<std::mutex> g(a->ctxMutex);
    int where = 0;
    for(auto &x : ctxs){
        if(x->stale || !setAsideIn(*x) || !stillValid(a, *x)) continue;
        const CtxFor current(a, x->ctx);
        std::lock_guard<std::mutex> gs(x->m);
        if(!lostWorkPendingLocked(a, *x)) continue;
        if(x.get() == own) return 2;
        where = 1;
    }
    return where;
}

Slot& takeSlot(Ctx &c){
    std::lock_guard<std::mutex> g(c.m);
    for(auto &s : c.slots) if(!s->busy && !s->lost && !s->dead){ s->busy = true; return *s; }
    c.slots.emplace_back(new Slot());
    c.slots.back()->busy = true;
    return *c.slots.back();
}

WriteSlot& takeWriteSlot(Ctx &c){
    std::lock_guard<std::mutex> g(c.m);
    for(auto &s : c.writeSlots) if(!s->busy && !s->lost && !s->dead){ s->busy = true; return *s; }
    c.writeSlots.emplace_back(new WriteSlot());
    c.writeSlots.back()->busy = true;
    return *c.writeSlots.back();
}

// (growDevice and growPinned have no caller since buffers are freed at a call's end, see growDeviceLater; kept, as
// the library exports them on every platform)
void growDevice(const Api* a, CUdeviceptr &p, size_t &have, const size_t need){
    if(need <= have) return;
    if(p) a->cuMemFree(p);
    p = 0;
    have = 0;
    const size_t n = std::max<size_t>(need+need/4, 1 << 20);
    ck(a, a->cuMemAlloc(&p, n), "Could not allocate GPU memory (cuMemAlloc)");
    have = n;
}

void growPinned(const Api* a, uint8_t* &p, size_t &have, const size_t need, const size_t keep){
    if(need <= have) return;
    const size_t n = std::max<size_t>(need+need/4, 1 << 20);
    void* q = nullptr;
    ck(a, a->cuMemHostAlloc(&q, n, 0), "Could not allocate pinned host memory (cuMemHostAlloc)");
    if(keep && p) memcpy(q, p, keep);
    if(p) a->cuMemFreeHost(p);
    p = static_cast<uint8_t*>(q);
    have = n;
}

namespace {
struct Primary : Known<std::map<int, CUcontext>> {};
Primary &primary = lasting<Primary>();
}

CUcontext memoryContext(const Api* a, const void* p){
    CUcontext c = nullptr;
    ck(a, a->cuPointerGetAttribute(&c, 1 /* CU_POINTER_ATTRIBUTE_CONTEXT */, (CUdeviceptr)(uintptr_t)p), "cuPointerGetAttribute");
    if(c) return c;
    int ordinal = -1;
    ck(a, a->cuPointerGetAttribute(&ordinal, 9 /* CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL */, (CUdeviceptr)(uintptr_t)p),
       "cuPointerGetAttribute (device)");
    // (each device's primary context retained once: the runtime keeps it anyway)
    std::lock_guard<std::mutex> g(primary.m);
    auto it = primary.known.find(ordinal);
    if(it != primary.known.end()) return it->second;
    CUdevice dev = 0;
    ck(a, a->cuDeviceGet(&dev, ordinal), "cuDeviceGet");
    ck(a, a->cuDevicePrimaryCtxRetain(&c, dev), "cuDevicePrimaryCtxRetain");
    primary.known[ordinal] = c;
    return c;
}

bool isGpuMemory(const Api* a, const void* p){
    unsigned int mt = 0;
    const CUresult r = a->cuPointerGetAttribute(&mt, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (CUdeviceptr)(uintptr_t)p);
    // (after an error that ended the CUDA context every call fails: that says nothing about p)
    if(endsContext(r)) ck(a, r, "cuPointerGetAttribute");
    return !r && (mt == 2 /* DEVICE */ || mt == 4 /* UNIFIED */);
}

}  // namespace czcuda
