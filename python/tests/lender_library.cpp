// A stand-in for gpuReadZarr that asks its caller for memory as the library does, through the library's own LenderThread
// (src/gpu/lender_form.h), with no GPU: for gpu_lender.py, which compiles it and loads it before the cppzarr module, whose binding then
// calls it in place of the library's. plan: what the next reads do; seen: what they saw
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include <mutex>
#include <unistd.h>
#include <cerrno>
#include <dlfcn.h>
#include <pthread.h>
#include "gpureadzarr.h"
#include "gpu/lender_form.h"

typedef GpuZarrScratch S;
static bool &inside(){ static thread_local bool in = false; return in; }
extern "C" {
struct Plan {
    int64_t room;          // 1: the read has room, and asks nothing
    int64_t count;         // the offers: pieces[i] of bytes[i]
    int64_t bytes[16], pieces[16];
    int64_t end;           // how the read in the pieces ends: a State (Unused .. MayRun), or -1: an exception escapes it
    int64_t reason;
    int64_t interrupt;     // SIGINT to the process: 1 before lend, 2 between lend and the read, 3 in the read, 4 before back, 5 after it
    int64_t noThread;      // 1: as where no thread can be started
    int64_t fails;         // 1: the read fails with an error about its data
    int64_t callerContext, stream;
    int64_t nap;           // microseconds of each of the read's two pauses (0: 20 ms)
    int64_t restReads, onlyLook;
    int64_t callback;      // a function that the read waits for: of Python's, which takes the GIL
    int64_t late;          // 1: the read takes the pieces for itself (claim) only after its first pause and the callback; 2: never; 3: as 1, but it has begun to write into them before, which it must not
    double zeroMs;         // what the read takes without borrowing
    double firstMs;        // the first offer's (0: 1)
    int64_t again;         // 1: after an answer to onlyLook, or a no, the read asks once more, for the block itself; 2: it asks on its own thread first
    int64_t hold;          // milliseconds for which a wait of 1 s or more that ran out is held up before it returns (loaded with LD_PRELOAD). The read goes on as that has begun: gives
                           // the pieces back unused and asks again, or, with end -1, throws. Then claim is looked at after heldOver
    double beforeMs;       // what the read does before it asks
    int64_t stays;         // 1: the call never returns, so that its thread asks for the GIL no more
    int64_t turn;          // the read has a turn, one at a time, as the library's reads of a GPU do: how long it waits for that in milliseconds, -1: without a limit; 0: it needs none
    int64_t putOff;        // the read is short, but its question is put off: the reason that is said beside NotAsked
    int64_t batches;       // the parts it ran, of 2 of its own plan (0: says nothing of them)
} plan;
struct Seen { int64_t reads, asked, answer, backs, state, reason, kind, when, first, claimed, second, after, overAtBack; uint64_t base[8], got[8]; } seen;
// An allocator in C, so that a request of it runs no line of Python: one block. How often the program's other threads had run, by their own count, as it
// was taken and as it came back; and whether a finalizer of the program's was at work as it was taken
int64_t ran[16], ranAtTake, ranAtBack, taken, givenBack, inFinalizer, takenInFinalizer, held, heldOver, claimNow;
// (claimNow: claim as the read ends)
// (what is in its block: 7, the read's; 9, the program's, whose it is from the moment that it is back)
uint8_t memory[4096];
static int64_t sum(){ int64_t n = 0; for(const int64_t r : ran) n += r; return n; }
uint64_t poolTake(uint64_t address){ ranAtTake = sum(); taken++; takenInFinalizer += inFinalizer; return address; }
int64_t poolOut(){ return taken-givenBack; }
int64_t poolGive(uint64_t){ ranAtBack = sum(); givenBack++; std::memset(memory, 9, sizeof memory); return 0; }
// (the driver's, as CuPy before 13.5 needs it: the kind of its block. It takes 20 ms, in which other threads would run if they could)
uint32_t kindSays; int32_t kindFails; int64_t ranInKind;
int32_t cuPointerGetAttribute(uint32_t *kind, int32_t what, uint64_t p){
    const int64_t before = sum();
    usleep(20000);
    ranInKind += sum()-before;
    *kind = kindSays;
    return what == 8 && p == uint64_t(1) << 40 ? kindFails : 1;
}
// (the process takes a while to end, once Python has)
void lingers(int64_t us){ static int64_t for_; for_ = us; std::atexit([]{ usleep((useconds_t)for_); }); }
// (a thread of a C library that computes, for a while)
void spinInC(int64_t ms){
    std::thread([ms]{ const auto end = std::chrono::steady_clock::now()+std::chrono::milliseconds(ms); while(std::chrono::steady_clock::now() < end); }).detach();
}
// (a call that is given a function, which it does not call, and waits: ctypes lets the GIL go)
void besides(void*, double s){ usleep((useconds_t)(s*1e6)); }
// (a finalizer in C that lets the GIL go: a capsule's)
void* PyEval_SaveThread(); void PyEval_RestoreThread(void*); void* PyList_New(intptr_t); void Py_DecRef(void*);
void finalizerInC(void*){ inFinalizer = 1; void* s = PyEval_SaveThread(); usleep(20000); PyEval_RestoreThread(s); inFinalizer = 0; }
// (a thread of a C library that keeps a Python state, works for ms and then wants the GIL for a moment, so many times)
int PyGILState_Ensure(); void PyGILState_Release(int);
int64_t callsOver;
// (one that keeps the GIL for ms, from in a while on)
void keepsGil(int64_t in, int64_t ms){ std::thread([in, ms]{ usleep((useconds_t)in*1000); const int s = PyGILState_Ensure(); usleep((useconds_t)ms*1000); PyGILState_Release(s); }).detach(); }
void callsInC(int64_t ms, int64_t times){
    std::thread([ms, times]{
        const int s = PyGILState_Ensure();
        void *t = PyEval_SaveThread();
        for(int64_t i = 0; i < times; i++){
            const auto end = std::chrono::steady_clock::now()+std::chrono::milliseconds(ms);
            while(std::chrono::steady_clock::now() < end);
            PyEval_RestoreThread(t);
            t = PyEval_SaveThread();
        }
        PyEval_RestoreThread(t);
        PyGILState_Release(s);
        __atomic_fetch_add(&callsOver, 1, __ATOMIC_SEQ_CST);
    }).detach();
}
// (a call that waits, and makes containers as it returns: enough of them that a collection which is due starts in it)
int64_t waitsOver;
// (what a thread leaves behind for its end: something of thread_local that takes a while to go)
int64_t slowEnds;
struct SlowEnd { bool made = false; ~SlowEnd(){ if(made){ usleep(50000); __atomic_fetch_add(&slowEnds, 1, __ATOMIC_SEQ_CST); } } };
void endsSlowly(){ static thread_local SlowEnd s; s.made = true; }
// A thread of C's that computes for ms and goes on, in place of the last one, which ends: as a pool of a C library's does whose size changes. Back once it has computed; ms 0: none any more
std::thread was;
// (in a forked child, which does not have it)
void forgetC(){ if(was.joinable()) was.detach(); }
void turnInC(int64_t ms){
    static std::atomic<int64_t> now{0};
    const int64_t mine = ++now;
    if(was.joinable()) was.join();
    if(!ms) return;
    static std::atomic<bool> done;
    done = false;
    was = std::thread([ms, mine]{
        timespec a, b;
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &a);
        do clock_gettime(CLOCK_THREAD_CPUTIME_ID, &b); while((b.tv_sec-a.tv_sec)*1e3+(b.tv_nsec-a.tv_nsec)/1e6 < (double)ms);
        done = true;
        while(now == mine) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    });
    while(!done) std::this_thread::sleep_for(std::chrono::microseconds(200));
}
void* waitAndLitter(){
    void* s = PyEval_SaveThread();
    while(!__atomic_exchange_n(&waitsOver, 0, __ATOMIC_ACQ_REL)) usleep(100);
    PyEval_RestoreThread(s);
    void* made[1500];
    for(void* &m : made) m = PyList_New(0);
    for(void* m : made) Py_DecRef(m);
    return PyList_New(0);
}
}

// Only in the copy that a process starts with (HELD): in another one its own calls of these would be bound without a version, to glibc's
// functions of before 2.3.2, which take a condition variable of today for something else
#ifdef HELD
static int heldUp(const char* name, const double seconds, const std::function<int(void*)> &wait){
    // (not dlsym first: it can answer with the function of the condition variables of before glibc 2.3.2)
    void* const f = dlvsym(RTLD_NEXT, name, "GLIBC_2.3.2");
    const int r = wait(f ? f : dlsym(RTLD_NEXT, name));
    if(r == ETIMEDOUT && plan.hold && seconds >= 1){ held++; usleep((useconds_t)plan.hold*1000); heldOver++; }
    return r;
}
static double until(const clockid_t clock, const timespec* t){ timespec now; clock_gettime(clock, &now); return (double)(t->tv_sec-now.tv_sec)+(t->tv_nsec-now.tv_nsec)/1e9; }
extern "C" int pthread_cond_timedwait(pthread_cond_t* c, pthread_mutex_t* m, const timespec* t){
    return heldUp("pthread_cond_timedwait", until(CLOCK_REALTIME, t), [&](void* f){ return ((int (*)(pthread_cond_t*, pthread_mutex_t*, const timespec*))f)(c, m, t); });
}
extern "C" int pthread_cond_clockwait(pthread_cond_t* c, pthread_mutex_t* m, clockid_t clock, const timespec* t){
    return heldUp("pthread_cond_clockwait", until(clock, t), [&](void* f){ return ((int (*)(pthread_cond_t*, pthread_mutex_t*, clockid_t, const timespec*))f)(c, m, clock, t); });
}
#endif

static void interruptAt(const int64_t at){ if(plan.interrupt == at) kill(getpid(), SIGINT); }

uint8_t gpuReadZarr(std::vector<GpuRegion> &regions, const bool, void*, const int, std::string &err, const bool, S* scratch){
    static std::timed_mutex turns;
    std::unique_lock<std::timed_mutex> turn(turns, std::defer_lock);
    if(plan.turn < 0) turn.lock();
    else if(plan.turn && !turn.try_lock_for(std::chrono::milliseconds(plan.turn))){ err = "waited too long for its turn"; return 1; }
    seen.reads++;
    S::Lender* const l = scratch ? scratch->lender : nullptr;
    const Plan now = plan;
    const auto done = [&]{
        if(l) claimNow = (int64_t)l->claim.load();
        for(auto &r : regions){ size_t n = 1; for(size_t d = 0; d < r.start.size(); d++) n *= r.end[d]-r.start[d]; std::memset(r.out, 7, n); }
        if(now.fails) err = "GPU read: chunk 3 is damaged";
        return (uint8_t)(now.fails != 0);
    };
    if(l){ l->state = S::NotAsked; l->reason = S::NoReason; }
    if(l && (now.room || now.putOff)){
        if(now.beforeMs > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(now.beforeMs));
        if(!now.room) l->reason = (uint64_t)now.putOff;
        return done();
    }
    if(!l) return done();
    if(now.batches){ l->ownBatches = 2; l->batches = (uint64_t)now.batches; }
    if(now.beforeMs > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(now.beforeMs));
    S::Offer offers[16]; S::Piece pieces[8] = {};
    for(int i = 0; i < now.count; i++) offers[i] = {(uint64_t)now.bytes[i], (uint64_t)now.pieces[i], (now.firstMs ? now.firstMs : 1.0)+i};
    S::Need need{sizeof(S::Need), (void*)now.stream, (void*)16, (void*)now.callerContext, offers, (uint64_t)now.count, 0, (uint64_t)now.restReads, (uint64_t)now.onlyLook, now.zeroMs};
    const auto nap = std::chrono::microseconds(now.nap ? now.nap : 20000);
    interruptAt(1);
    seen.asked++; seen.kind = (int64_t)l->kind; seen.when = (int64_t)l->when;
    if(now.noThread){ l->state = S::Nothing; l->reason = S::NoThread; return done(); }
    const auto ms = [t = std::chrono::steady_clock::now()]{ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-t).count(); };
    if(now.again == 2) seen.first = (int64_t)l->lend(l->arg, &need, pieces);
    else if(now.again){
        LenderThread<S, inside> first(*l, []{});
        seen.first = (int64_t)first.lend(need, pieces);
        need.onlyLook = 0;
    }
    LenderThread<S, inside> thread(*l, []{});
    const uint64_t k = thread.lend(need, pieces);
    l->askMs = ms();
    seen.answer = (int64_t)k;
    // (what came with a no, too)
    if(!k){ seen.base[0] = (uint64_t)pieces[0].base; seen.got[0] = pieces[0].bytes; l->state = S::Nothing; return done(); }
    for(int i = 0; i < 8; i++){ seen.base[i] = (uint64_t)pieces[i].base; seen.got[i] = pieces[i].bytes; }
    seen.claimed = -1;
    const auto claim = [&]{ seen.claimed = thread.claim(); return seen.claimed != 0; };
    interruptAt(2);
    if(now.hold){
        const auto wait = [](const int64_t &n){ for(int i = 0; i < 10000 && !__atomic_load_n(&n, __ATOMIC_ACQUIRE); i++) usleep(1000); };
        wait(held);
        if(now.end == -1) throw std::runtime_error("an exception that escapes the read");
        thread.back(S::Unused, S::NotGpuMemory);
        seen.backs++;
        seen.overAtBack = heldOver;
        LenderThread<S, inside> second(*l, []{});
        seen.second = (int64_t)second.lend(need, pieces);
        wait(heldOver);
        usleep(100000);
        seen.after = (int64_t)l->claim.load();
        if(seen.second) second.back(S::Unused, S::NotGpuMemory);
        l->state = S::Unused; l->reason = S::NotGpuMemory;
        return done();
    }
    // (what the GPU writes, late: at the end of the pause in which it was asked to)
    if(!now.late && !claim()) throw std::runtime_error("the pieces were taken back at once");
    std::this_thread::sleep_for(nap);
    if(now.late && now.callback) ((void (*)())now.callback)();
    if(!now.late || now.late == 3) std::memset(memory, 7, sizeof memory);
    if(now.end == -1) throw std::runtime_error("an exception that escapes the read");
    interruptAt(3);
    if((now.late == 1 || now.late == 3) && !claim()){
        // (as the library: on by its own plan)
        l->state = S::Unused; l->reason = thread.back(S::Unused, S::TakenBack) ? (uint64_t)S::TakenBack : (uint64_t)S::Threw;
        seen.backs++; seen.state = S::Unused; seen.reason = (int64_t)l->reason;
        return done();
    }
    if(!now.late && now.callback) ((void (*)())now.callback)();
    std::memset(memory, 7, sizeof memory);
    std::this_thread::sleep_for(nap);
    interruptAt(4);
    seen.backs++; seen.state = now.end; seen.reason = now.reason;
    const bool fine = thread.back((uint64_t)now.end, (uint64_t)now.reason);
    l->state = (uint64_t)now.end; l->reason = fine ? (uint64_t)now.reason : (uint64_t)S::Threw; l->backMs = ms()-l->askMs;
    while(now.stays) pause();
    interruptAt(5);
    if(now.end == S::MayRun){ err = "GPU: the GPU did not finish this read within 1 s: its work may still write into out"; return 1; }
    return done();
}
