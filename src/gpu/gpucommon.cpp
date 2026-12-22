#include "gpucommon.h"
#include <algorithm>
#include <cstring>
#include <map>
#include "kernels_ptx.h"
#include "start_ptx.h"
#ifndef _WIN32
#include <pthread.h>
#endif

namespace czcuda {

// ---------------------------------------------------------------- host threads
void Pool::work(Job &j){
    while(true){
        const int64_t i = j.next.fetch_add(1);
        if(i >= j.n) return;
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
        if(j.done.fetch_add(1)+1 == j.n){
            std::lock_guard<std::mutex> g(j.dm);
            j.dcv.notify_all();
        }
    }
}

void Pool::worker(){
    while(true){
        std::shared_ptr<Job> j;
        {
            std::unique_lock<std::mutex> lk(m);
            cv.wait(lk, [&]{ return !jobs.empty(); });
            j = jobs.front();
            if(++j->joined >= j->want) jobs.pop_front();
        }
        work(*j);
    }
}

std::string Pool::run(const int64_t n, int width, const std::function<void(int64_t)> &fn){
    if(n <= 0) return "";
    width = (int)std::max<int64_t>(1, std::min<int64_t>(width, n));
    auto j = std::make_shared<Job>();
    j->fn = &fn;
    j->n = n;
    j->want = width-1;
    if(width > 1){
        std::lock_guard<std::mutex> g(m);
        while((int)threads.size() < std::min(width-1, 512)) threads.emplace_back([this]{ worker(); });
        jobs.push_back(j);
        // (as many threads as join it: woken all for every job, the threads of a wide pool
        // cost small reads more than they gave)
        for(int k = 0; k < j->want; k++) cv.notify_one();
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
    static Pool* p = new Pool();   // (never destroyed: its threads may outlive static destruction)
    return *p;
}

// ---------------------------------------------------------------- GPU state
namespace {
// (under Api's ctxMutex)
std::vector<std::unique_ptr<Ctx>> ctxs;
// (the driver table, once a context was set up: setAsideOnDevice's first look, a table with a context or none; null again in a
// child made by fork(), where the parent's table, contexts and counts are not the child's: a child forked after its
// parent used CUDA cannot use it, and one forked before sets up its own contexts)
std::atomic<const Api*> queryApi{nullptr};
#ifndef _WIN32
struct QueryApiForkReset {
    QueryApiForkReset(){ pthread_atfork(nullptr, nullptr, [](){ queryApi.store(nullptr, std::memory_order_relaxed); }); }
} queryApiForkReset;
#endif
}  // namespace

void ck(const Api* a, CUresult r, const char* what){
    if(r) throw Fail(gpuText(std::string(what)+": "+errorText(a, r)));
}

// Whether the context's kernels and buffers are still its own: not after it was reset or
// destroyed (its handle can come back for a new one), when its sentinel allocation is gone or
// belongs to another allocation (buffer IDs are never reused in a process)
static bool stillValid(const Api* a, const Ctx &x){
    if(!x.sentinel) return true;
    unsigned long long id = 0;
    return !a->cuPointerGetAttribute(&id, 7 /* CU_POINTER_ATTRIBUTE_BUFFER_ID */, x.sentinel) && id == x.sentinelId;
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
    if(x.cannotTell.exchange(false)) a->cannotTellCtxs--;
    x.laterDev.clear();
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
    if(r) throw Fail(CPPZARR_GPU_ERROR_PREFIX "The GPU kernels could not be loaded ("+errorText(a, r)+(log[0] ? ": "+std::string(log) : "")+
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
        if(x->stale || !stillValid(a, *x)) continue;
        const CtxFor current(a, x->ctx);
        // (a context whose set-aside work may still run keeps everything: a free there would wait for that work, which
        // may never end. Its slots whose work has ended go back to use first, and once none is left running its buffers
        // are freed like any other's. The other contexts are freed all the same: their frees wait for no work of this
        // one.)
        if(setAsideIn(*x) && lostWorkPendingLocked(a, *x)) continue;
        // (nor is a context marked "cannot tell" freed: work may run there that no slot can be asked about, and a free
        // would wait for it; see Ctx's cannotTell)
        if(x->cannotTell.load()) continue;
        for(const uint64_t d : x->laterDev) a->cuMemFree((CUdeviceptr)d);
        for(const uint64_t h : x->laterHost) a->cuMemFreeHost(reinterpret_cast<void*>((uintptr_t)h));
        x->laterDev.clear();
        x->laterHost.clear();
        // (a slot no call holds has finished its GPU work: slots are given back once it has, or
        // set aside)
        for(auto &s : x->slots){
            if(s->busy || s->lost || s->dead) continue;
            if(s->compRegistered){
                if(const Cufile* cf = cufile(nullptr)) cf->bufDeregister((const void*)(uintptr_t)s->comp);
                s->compRegistered = false;
            }
            for(CUdeviceptr* p : {&s->comp, &s->dec, &s->work, &s->temp}) if(*p){ a->cuMemFree(*p); *p = 0; }
            for(uint8_t** p : {&s->host, &s->small}) if(*p){ a->cuMemFreeHost(*p); *p = nullptr; }
            s->hostBytes = s->compBytes = s->decBytes = s->workBytes = s->tempBytes = 0;
        }
        for(auto &s : x->writeSlots){
            if(s->busy || s->lost || s->dead) continue;
            for(CUdeviceptr* p : {&s->din, &s->unc, &s->comp, &s->work, &s->temp, &s->dops, &s->packed}) if(*p){ a->cuMemFree(*p); *p = 0; }
            for(uint8_t** p : {&s->hin, &s->hres, &s->hops, &s->hout}) if(*p){ a->cuMemFreeHost(*p); *p = nullptr; }
            s->hinBytes = s->hresBytes = s->hopsBytes = s->houtBytes = 0;
            s->dinBytes = s->uncBytes = s->compBytes = s->workBytes = s->tempBytes = s->dopsBytes = s->packedBytes = 0;
        }
    }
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

CUcontext memoryContext(const Api* a, const void* p){
    CUcontext c = nullptr;
    ck(a, a->cuPointerGetAttribute(&c, 1 /* CU_POINTER_ATTRIBUTE_CONTEXT */, (CUdeviceptr)(uintptr_t)p), "cuPointerGetAttribute");
    if(c) return c;
    int ordinal = -1;
    ck(a, a->cuPointerGetAttribute(&ordinal, 9 /* CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL */, (CUdeviceptr)(uintptr_t)p),
       "cuPointerGetAttribute (device)");
    // (each device's primary context retained once: the runtime keeps it anyway)
    static std::mutex m;
    static std::map<int, CUcontext> primary;
    std::lock_guard<std::mutex> g(m);
    auto it = primary.find(ordinal);
    if(it != primary.end()) return it->second;
    CUdevice dev = 0;
    ck(a, a->cuDeviceGet(&dev, ordinal), "cuDeviceGet");
    ck(a, a->cuDevicePrimaryCtxRetain(&c, dev), "cuDevicePrimaryCtxRetain");
    primary[ordinal] = c;
    return c;
}

bool isGpuMemory(const Api* a, const void* p){
    unsigned int mt = 0;
    return !a->cuPointerGetAttribute(&mt, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (CUdeviceptr)(uintptr_t)p) &&
           (mt == 2 /* DEVICE */ || mt == 4 /* UNIFIED */);
}

}  // namespace czcuda
