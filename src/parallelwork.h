// How the parallel reader and writer share out their chunks and set up their
// threads (internal to the library, not installed)
#ifndef CPPZARR_PARALLELWORK_H
#define CPPZARR_PARALLELWORK_H
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#include <omp.h>
#include "atend.h"
#ifndef _WIN32
#include <pthread.h>
#endif
#ifdef __linux__
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/utsname.h>
#include <unistd.h>
// (Linux 4.5; older headers lack it, and an older kernel refuses it, which leaves the memory as it was)
#ifndef MADV_FREE
#define MADV_FREE 8
#endif
#endif

// (Hidden: each library has classes, pools and fork handlers of its own. Exported, two builds of cpp-zarr in one process
// shared one ForkSafety and one IoPool, whatever their layout in each)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif
// A buffer kept for later calls given back to the system lazily while it is idle (Linux's
// MADV_FREE, on the whole pages of its first n bytes): it stays the process's, and is reused
// without page faults, unless the system or the job's memory limit needs the memory, which
// then takes it instead of the job running out (its contents are lost then; a buffer kept is
// always written before it is read). Kept buffers up to the cap pushed jobs sized close to
// what they need over their limit: a 4-CPU PetaKit5D task that runs in a job of 2000 MB was
// killed in one of 2050 MB.
inline void freeLazily(void* p, const uint64_t n){
#ifdef __linux__
    const uintptr_t page = foundOnce([]() -> uintptr_t { return (uintptr_t)std::max(4096L, sysconf(_SC_PAGESIZE)); });
    const uintptr_t a = ((uintptr_t)p+page-1) & ~(page-1), b = ((uintptr_t)p+n) & ~(page-1);
    if(p && b > a) madvise(reinterpret_cast<void*>(a), b-a, MADV_FREE);
#else
    (void)p;
    (void)n;
#endif
}

// The size of the huge pages outputs the library makes are asked to be backed by (Linux's transparent
// huge pages: 2 MB on x86-64), or 0 when they are not asked: CPPZARR_MADVISE_HUGEPAGE=0 says no, any
// other number yes; unset, yes on Linux 4.6 and later (NumPy's rule for its NUMPY_MADVISE_HUGEPAGE:
// older kernels were slow to make huge pages) where transparent huge pages back only memory that asks
// for them (enabled "madvise", as on Ubuntu), and no where they back any memory (enabled "always", as
// on RHEL 8). There an output gets huge pages unasked, of the faulting thread's NUMA node while that node
// has free 2 MB blocks, and asking only moved them: on a 48-core node whose first NUMA node had about
// 120 free 2 MB blocks and the second about 2,900 (its page cache held 940 of 1,000 GB), the huge pages
// of outputs asked for them went all to the second node, also for a reader on the first, and whole
// reads of 128-880 MB took up to 1.19 times as long with 48 threads and 1.08 times with one as unasked
// (1.10-1.72 and 1.13-1.43 times in an earlier run). Where only memory that asks gets them (emulated
// on that node by outputs set MADV_NOHUGEPAGE), asking still pays: outputs in 4 KB pages took up to
// 1.25 times as long to read with 24 threads, 1.09-1.69 times with 48 and up to 1.16 times with one,
// and 5-50 ms longer to free. (Unasked, an output bigger than its node's free 2 MB blocks there gets
// 4 KB pages for the rest: an 880 MB one took 1.12 times as long to read with one thread as asked, and
// 10-35 ms longer to free.)
inline uint64_t hugePageAdvice(){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const uint64_t size = foundOnce([]() -> uint64_t {
        const char* v = std::getenv("CPPZARR_MADVISE_HUGEPAGE");
        if(v && *v){
            if(!std::atoi(v)) return 0;
        }
        else{
            struct utsname u;
            int major = 0, minor = 0;
            if(uname(&u) != 0 || std::sscanf(u.release, "%d.%d", &major, &minor) != 2) return 0;
            if(major < 4 || (major == 4 && minor < 6)) return 0;
            // (the setting in use is the one in brackets: "always [madvise] never")
            char mode[128] = {0};
            FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
            if(!f) return 0;
            const bool got = std::fgets(mode, sizeof(mode), f) != nullptr;
            std::fclose(f);
            if(!got || !std::strstr(mode, "[madvise]")) return 0;
        }
        unsigned long long huge = 0;
        if(FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r")){
            if(std::fscanf(f, "%llu", &huge) != 1) huge = 0;
            std::fclose(f);
        }
        // (a power of two of at least a page)
        return huge >= 4096 && !(huge & (huge-1)) ? (uint64_t)huge : uint64_t(2) << 20;
    });
    return size;
#else
    return 0;
#endif
}

// Memory a read is about to fill, of an output of 32 MiB or more that the library makes (not one
// the caller gives), asked to be backed by huge pages (Linux's MADV_HUGEPAGE, on the whole huge
// pages in it), as NumPy asks for its arrays, where the system gives them only to memory that asks
// (see hugePageAdvice): there an output not asked is faulted in 4 KB pages, and outputs all in 4 KB
// pages read 2-49% slower than in huge pages (5 GB ones 8-49%). Only outputs of 32 MiB or more,
// which glibc's malloc always maps on their own (its mmap threshold rises to at most 32 MiB), and only
// whole huge pages: smaller outputs come from its heaps once it has freed some, where a hint on an
// output's pages split the heap's mapping within huge pages, which then lost them (batches of 16
// reads of 8 MiB took 1.4-1.6 times the page faults and 2-3.5% longer with 4 and 12 threads). Memory
// already faulted in is left as it is.
inline void adviseHugePages(void* p, const uint64_t n){
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if(!p || n < (uint64_t(32) << 20)) return;
    const uint64_t huge = hugePageAdvice();
    if(!huge) return;
    const uintptr_t a = ((uintptr_t)p+huge-1) & ~(uintptr_t)(huge-1), b = ((uintptr_t)p+n) & ~(uintptr_t)(huge-1);
    if(b > a) madvise(reinterpret_cast<void*>(a), b-a, MADV_HUGEPAGE);
#else
    (void)p;
    (void)n;
#endif
}

// fork() and the library. A child made by fork() has only the thread that forked, and the rest
// of the library's state as it was then:
// - GCC's OpenMP (libgomp) keeps the thread's team of threads, which are not in the child: its
//   next parallel region of more than one thread waits for them forever (a training loader's
//   workers, made by fork() after the main process had read with more than one thread, hung at
//   their first read). So in such a child, the functions that run parallel regions run them on
//   a thread of the child when called on the thread that forked (onRegionThread): OpenMP makes a
//   team anew for it. Threads the child makes have teams of their own.
//   Always for calls whose regions would run with more than one thread (those of one thread stay on
//   the forking thread: see direct), also where the forking thread never ran a region of more than one
//   thread: nothing tells whether it has such a team (and the library would know of its own regions
//   only, not of those of other code that shares the OpenMP runtime, as wheels that bundle the same
//   one do).
//   The child's thread takes on, for each call, what the calling thread's own regions would run with
//   (Caller): OpenMP keeps the number of threads for each thread (omp_set_num_threads, which is how
//   num_threads and MATLAB's setting reach a call's regions: they have no clause of their own, or
//   num_threads(omp_get_max_threads())), and a thread the library starts begins with the process's
//   default, OMP_NUM_THREADS or every CPU. Without it, every read and write of a forked child on its
//   forking thread ran with that default whatever num_threads said: 24 busy threads for num_threads=1
//   and 4 on a 24-CPU node (10 whole reads of a 128x512x512 array of 64^3 chunks), where a process that
//   had not forked, and 1.7.3 in the child, ran 1 and 4; as the workers of a data loader or of a
//   multiprocessing pool, each on every CPU.
// - A lock that another thread held at the fork would be held in the child for good: the locks of
//   the library's pools of buffers are taken around fork() (guardAcrossFork), so that the child
//   gets the pools whole and unlocked.
class ForkSafety {
    // What a parallel region of the calling thread would run with, for the child's thread for regions to
    // take on (see above):
    // - the number of threads (nthreads-var, omp_get_max_threads: OMP_NUM_THREADS, omp_set_num_threads,
    //   num_threads, MATLAB's maxNumCompThreads), held to the thread limit (OMP_THREAD_LIMIT), and one
    //   inside an active region of the caller's own unless regions may nest (max-active-levels-var): a
    //   region is not nested on the child's thread, so there the caller's nesting is answered here;
    // - whether the runtime may use fewer (dyn-var, OMP_DYNAMIC or omp_set_dynamic).
    // Not taken on, as they are the process's and the same for a thread the library starts: the thread
    // limit itself, the binding policy and the places (OMP_PROC_BIND, OMP_PLACES: no thread can set them),
    // the wait policy and the stack size; nor the schedule of schedule(runtime) loops, of which the
    // library has none. The CPUs the child's thread and its team may run on are those of the forking
    // thread when the child's first call starts them, as a team of the caller's own would have them from
    // its first region (a mask the caller sets later is not followed).
    struct Caller {
        int threads, dynamic;
        // (of the calling thread)
        Caller() : threads(team()), dynamic(omp_get_dynamic()) {}
        static bool mayNest(){
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 9
            // (GCC's OpenMP before 5.0: nesting is a setting of its own, off unless asked for)
            if(!omp_get_nested()) return false;
#endif
            return omp_get_active_level() < omp_get_max_active_levels();
        }
        // The threads of a parallel region of the calling thread that has no num_threads clause
        static int team(){
            int n = omp_get_max_threads();
            const int limit = omp_get_thread_limit();
            if(limit > 0 && n > limit) n = limit;
            if(omp_in_parallel() && !mayNest()) n = 1;
            return n > 1 ? n : 1;
        }
        // (on the thread that takes it on)
        void take() const {
            omp_set_dynamic(dynamic);
            omp_set_num_threads(threads);
        }
    };
    // (a thread of a child for the parallel regions of the thread that forked)
    class RegionThread {
        std::mutex m;
        std::condition_variable cv;
        const std::function<void()>* job = nullptr;
        const Caller* caller = nullptr;
        std::exception_ptr error;
        bool busy = false;
        // (which thread it is: one started before the last end takes no more calls)
        int turn = 0;
        std::thread t;
        void work(const int mine){
            std::unique_lock<std::mutex> lk(m);
            while(true){
                cv.wait(lk, [&]{ return busy || turn != mine; });
                if(turn != mine) return;
                lk.unlock();
                std::exception_ptr e;
                try{
                    caller->take();
                    (*job)();
                }
                catch(...){
                    e = std::current_exception();
                }
                lk.lock();
                error = e;
                busy = false;
                cv.notify_all();
            }
        }
    public:
        RegionThread(){}
        RegionThread(const RegionThread&) = delete;
        RegionThread& operator=(const RegionThread&) = delete;
        // At the end (see atend.h): the thread is ended, unless it is in a call. A later call starts another
        void atEnd(){
            std::thread last;
            {
                std::lock_guard<std::mutex> g(m);
                if(busy || !t.joinable()) return;
                turn++;
                last.swap(t);
            }
            cv.notify_all();
            last.join();
        }
        void run(const std::function<void()> &f, const Caller &who){
            std::unique_lock<std::mutex> lk(m);
            if(!t.joinable()) t = std::thread(&RegionThread::work, this, turn);
            job = &f;
            caller = &who;
            busy = true;
            cv.notify_all();
            cv.wait(lk, [&]{ return !busy; });
            job = nullptr;
            if(error){
                std::exception_ptr e = error;
                error = nullptr;
                std::rethrow_exception(e);
            }
        }
    };
    std::mutex* guarded[8];
    std::atomic<int> nGuarded{0};
#ifndef _WIN32
    std::atomic<int> forked{0};
    pthread_t forker;
    std::mutex regionMutex;
    Room<RegionThread> regionRoom;
    std::atomic<RegionThread*> regions{nullptr};
    static void prepare(){
        ForkSafety &f = get();
        for(int i = 0; i < f.nGuarded.load(std::memory_order_acquire); i++) f.guarded[i]->lock();
    }
    static void parent(){
        ForkSafety &f = get();
        for(int i = f.nGuarded.load(std::memory_order_acquire)-1; i >= 0; i--) f.guarded[i]->unlock();
    }
    static void child(){
        ForkSafety &f = get();
        for(int i = f.nGuarded.load(std::memory_order_acquire)-1; i >= 0; i--) f.guarded[i]->unlock();
        // (the parent's region thread, if any, is not in the child: left alone)
        new (&f.regionMutex) std::mutex();
        f.regions.store(nullptr, std::memory_order_relaxed);
        f.forker = pthread_self();
        f.forked.fetch_add(1, std::memory_order_release);
    }
#endif
    ForkSafety(){
#ifndef _WIN32
        pthread_atfork(&ForkSafety::prepare, &ForkSafety::parent, &ForkSafety::child);
#endif
    }
public:
    // The process's (made at the library's start, by the pools of buffers; never destroyed, as a
    // child of a fork may run its handlers until it ends)
    static ForkSafety& get(){
        static Room<ForkSafety> room;
        static ForkSafety* f = new (room.bytes) ForkSafety();
        return *f;
    }
    // Hold m around fork() (m must never be held while taking another lock)
    void guardAcrossFork(std::mutex &m){
        const int i = nGuarded.load(std::memory_order_relaxed);
        if(i < 8){
            guarded[i] = &m;
            nGuarded.store(i+1, std::memory_order_release);
        }
    }
    // Whether calls whose regions would run with one thread stay on the thread that forked (unless
    // CPPZARR_FORK_DIRECT=0): a region of one thread needs none of the threads GCC's OpenMP kept for
    // that thread. In a child made by fork(), with a GCC 13 build's libgomp and with the one the wheels
    // bundle alike, a region of 1, 2, 4, 8 or 16 threads ran where the forking thread had run no region,
    // or one of 1 thread, and after regions of 2, 4 and 8 one of 1 thread ran where those of 2 to 16 hung. On
    // the child's thread such calls pay the hand-over (two thread switches for each of a call's steps):
    // 24 forked workers reading 400 single chunks of 512 KB each with one thread took 1.05 times as long
    // as 1.7.3's there, with 12% more CPU time, and 1.00 times on the thread that forked.
    static bool direct(){
        const bool d = foundOnce([](){
            const char* e = std::getenv("CPPZARR_FORK_DIRECT");
            return !(e && !std::strcmp(e, "0"));
        });
        return d;
    }
    // Whether this thread's parallel regions must run on another (see above; not those of a call of one
    // thread, see direct)
    bool needRegionThread(){
#ifndef _WIN32
        if(forked.load(std::memory_order_acquire) == 0 || !pthread_equal(pthread_self(), forker)) return false;
        return !(direct() && Caller::team() == 1);
#else
        return false;
#endif
    }
    // Run f on the child's thread for the parallel regions of the thread that forked (made on first
    // use), with what this thread's regions would run with (see Caller), and wait for it; an exception
    // f throws is thrown here
    void onRegionThread(const std::function<void()> &f){
#ifndef _WIN32
        const Caller caller;
        RegionThread* r = regions.load(std::memory_order_acquire);
        if(!r){
            std::lock_guard<std::mutex> g(regionMutex);
            r = regions.load(std::memory_order_acquire);
            if(!r){
                r = new (regionRoom.bytes) RegionThread();
                regions.store(r, std::memory_order_release);
            }
        }
        r->run(f, caller);
#else
        f();
#endif
    }
    // At the end (see atend.h): the region thread of a child, if any, is ended, as its code goes with the library
    void atEnd(){
#ifndef _WIN32
        if(RegionThread* r = regions.load(std::memory_order_acquire)) r->atEnd();
#endif
    }
};

// Contiguous blocks of work items with work stealing. Each thread starts with its
// own contiguous block of the items, so neighboring chunks stay with one thread and
// its writes to the array stay together (and on the thread's NUMA node); a thread
// that runs out takes the back half of the largest block left. Fixed blocks left up
// to a third of the threads' time idle when chunks took different times to decode or
// compress, and handing chunks out one at a time from a shared counter split
// neighboring chunks between threads, which made C-order reads up to 38% slower.
class WorkRanges {
    struct alignas(64) Range {
        std::mutex m;
        std::atomic<int64_t> begin{0}, end{0};
    };
    std::vector<Range> ranges;
public:
    WorkRanges(const int threads, const int64_t items) : ranges(threads > 0 ? threads : 1) {
        const int64_t t = (int64_t)ranges.size();
        for(int64_t i = 0; i < t; i++){
            ranges[i].begin.store(items*i/t, std::memory_order_relaxed);
            ranges[i].end.store(items*(i+1)/t, std::memory_order_relaxed);
        }
    }
    // The item thread t takes next from its own block, or -1 (another thread may still
    // take it first)
    int64_t peek(const int t) const {
        const int64_t b = ranges[t].begin.load(std::memory_order_relaxed);
        return b < ranges[t].end.load(std::memory_order_relaxed) ? b : -1;
    }
    // The end of thread t's own block (its items before it may still be taken by others)
    int64_t ownEnd(const int t) const { return ranges[t].end.load(std::memory_order_relaxed); }
    // The next item of thread t's own block, or -1 (none taken from other threads)
    int64_t nextOwn(const int t){
        std::lock_guard<std::mutex> g(ranges[t].m);
        const int64_t b = ranges[t].begin.load(std::memory_order_relaxed);
        if(b >= ranges[t].end.load(std::memory_order_relaxed)) return -1;
        ranges[t].begin.store(b+1, std::memory_order_relaxed);
        return b;
    }
    // The next item for thread t, or -1 once none is left anywhere
    int64_t next(const int t){
        {
            std::lock_guard<std::mutex> g(ranges[t].m);
            const int64_t b = ranges[t].begin.load(std::memory_order_relaxed);
            if(b < ranges[t].end.load(std::memory_order_relaxed)){
                ranges[t].begin.store(b+1, std::memory_order_relaxed);
                return b;
            }
        }
        while(true){
            int victim = -1;
            int64_t most = 0;
            for(int v = 0; v < (int)ranges.size(); v++){
                const int64_t left = ranges[v].end.load(std::memory_order_relaxed)-ranges[v].begin.load(std::memory_order_relaxed);
                if(left > most){
                    most = left;
                    victim = v;
                }
            }
            if(victim < 0) return -1;
            int64_t first, last;
            {
                std::lock_guard<std::mutex> g(ranges[victim].m);
                const int64_t b = ranges[victim].begin.load(std::memory_order_relaxed);
                last = ranges[victim].end.load(std::memory_order_relaxed);
                if(last <= b) continue;
                first = last-(last-b+1)/2;
                ranges[victim].end.store(first, std::memory_order_relaxed);
            }
            {
                std::lock_guard<std::mutex> g(ranges[t].m);
                ranges[t].begin.store(first+1, std::memory_order_relaxed);
                ranges[t].end.store(last, std::memory_order_relaxed);
            }
            return first;
        }
    }
};

// A pool of the buffers and coders a thread uses (T, with a shrink() that lets go of
// anything too big to keep), kept between calls. Allocating them in every call had
// glibc grow and trim each thread's heap in every call, and small calls spent most of
// their time faulting that memory back in and in mprotect and munmap calls, which
// stall every thread of the process. A thread gets back the ones it gave back last
// (place: its thread number) unless another call took them: handed out in any order,
// they were in other cores' caches and on the other socket's memory, which made small
// writes up to 8% slower.
template <typename T>
class ScratchPool {
    std::mutex m;
    std::vector<std::unique_ptr<T>> byPlace, idle;
public:
    ScratchPool(){ ForkSafety::get().guardAcrossFork(m); }
    ScratchPool(const ScratchPool&) = delete;
    ScratchPool& operator=(const ScratchPool&) = delete;
    // place < 0: any
    std::unique_ptr<T> take(const int place){
        {
            std::lock_guard<std::mutex> g(m);
            if(place >= 0 && place < (int)byPlace.size() && byPlace[place]) return std::move(byPlace[place]);
            if(!idle.empty()){
                std::unique_ptr<T> s = std::move(idle.back());
                idle.pop_back();
                return s;
            }
            for(auto &b : byPlace) if(b) return std::move(b);
        }
        return std::unique_ptr<T>(new T());
    }
    void give(const int place, std::unique_ptr<T> s){
        if(!s) return;
        s->shrink();
        std::lock_guard<std::mutex> g(m);
        if(place >= 0){
            if(place >= (int)byPlace.size()) byPlace.resize(place+1);
            if(!byPlace[place]){
                byPlace[place] = std::move(s);
                return;
            }
        }
        idle.push_back(std::move(s));
    }
    // f run on every scratch the pool holds (under its lock; those calls are using are not in it)
    template <typename F>
    void forEach(const F &f){
        std::lock_guard<std::mutex> g(m);
        for(auto &b : byPlace) if(b) f(*b);
        for(auto &s : idle) if(s) f(*s);
    }
    // Every scratch the pool holds freed (those calls are using are not in it, and come back)
    void clear(){
        std::vector<std::unique_ptr<T>> placed, others;
        std::lock_guard<std::mutex> g(m);
        placed.swap(byPlace);
        others.swap(idle);
    }
    // At the end (see atend.h): the same, unless another thread has the lock (on Windows one that is gone may)
    void atEnd(){
        std::vector<std::unique_ptr<T>> placed, others;
        std::unique_lock<std::mutex> g(m, std::try_to_lock);
        if(!g.owns_lock()) return;
        placed.swap(byPlace);
        others.swap(idle);
    }
};

// Wait until done() is true (and return true), or until stop() is (and return false).
// The thread yields its CPU at first, then sleeps a little longer each time up to 0.16
// ms: a long wait leaves the CPU to others (the thread being waited for among them, when
// the system has paused it), while a short one ends soon after.
template <typename Done, typename Stop>
bool waitFor(const Done &done, const Stop &stop){
    for(int i = 0; !done(); i++){
        if(stop()) return false;
        if(i < 32) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(10 << std::min(i-32, 4)));
    }
    return true;
}

// For the length of a call, a thread with the default memory policy gets an explicit
// local one: its memory still comes from its own NUMA node, but Linux's automatic NUMA
// balancing skips threads with an explicit policy. Otherwise long-running threads (as
// in MATLAB) have the kernel mark the process's pages, and writes took up to millions
// of hinting faults and page migrations a call (8-30% of their time). A thread with a
// policy of its own (numactl, say) keeps it.
class LocalMemoryPolicy {
#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_set_mempolicy)
    bool set = false;
public:
    LocalMemoryPolicy(){
        int mode = -1;
        if(syscall(SYS_get_mempolicy, &mode, nullptr, 0UL, nullptr, 0UL) == 0 && mode == 0 /* MPOL_DEFAULT */){
            set = syscall(SYS_set_mempolicy, 4 /* MPOL_LOCAL */, nullptr, 0UL) == 0;
        }
    }
    ~LocalMemoryPolicy(){
        if(set) syscall(SYS_set_mempolicy, 0 /* MPOL_DEFAULT */, nullptr, 0UL);
    }
#else
public:
    LocalMemoryPolicy(){}
#endif
    LocalMemoryPolicy(const LocalMemoryPolicy&) = delete;
    LocalMemoryPolicy& operator=(const LocalMemoryPolicy&) = delete;
};

// Threads that read files for the calls of the process, so that a call keeps more reads in
// flight than it has threads of its own (reading from network storage mostly waits on the
// server). Jobs run in the order they were given, as many at once as the pool has threads;
// threads are started as calls ask for more (up to the most any asked for) and then kept,
// blocked while there is nothing to read (not spinning, which would take the CPU from
// other threads and processes). They end when the pool does (end): when the process ends, or
// when the library is unloaded, as their code goes with it. The pool itself stays good for use:
// a read that starts after that starts threads anew.
class IoPool {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    std::vector<std::thread> threads;
    int started = 0, idle = 0;
    // (which threads are the pool's: those started before its last end take no more jobs; and how many of those are left)
    int turn = 0;
    std::atomic<int> leaving{0};
    void work(const int mine){
        const LocalMemoryPolicy policy;
        std::unique_lock<std::mutex> lk(m);
        while(turn == mine){
            idle++;
            cv.wait(lk, [&]{ return turn != mine || !jobs.empty(); });
            if(turn != mine) break;
            idle--;
            std::function<void()> j = std::move(jobs.front());
            jobs.pop_front();
            lk.unlock();
            j();
            j = nullptr;
            lk.lock();
        }
        // (a job's wake-up may have come to this thread: passed on)
        cv.notify_one();
        leaving.fetch_sub(1);
    }
public:
    IoPool(){}
    IoPool(const IoPool&) = delete;
    IoPool& operator=(const IoPool&) = delete;
    // Ends the pool's threads, unless a read is under way (reading), whose files they may be reading: with none, no job is
    // left, and they end at once. A read that starts meanwhile gets threads of its own, and is not waited for either
    template <typename Reading>
    void end(const Reading &reading){
        if(reading()) return;
        std::vector<std::thread> last;
        {
            std::lock_guard<std::mutex> g(m);
            if(reading()) return;
            last.swap(threads);
            turn++;
            // (a place without a thread: one that could not be started)
            for(const std::thread &t : last) if(t.joinable()) leaving.fetch_add(1);
            started = idle = 0;
        }
        cv.notify_all();
        const bool left = waitFor([&]{ return leaving.load() == 0; }, reading);
        for(std::thread &t : last){
            if(!t.joinable()) continue;
            if(left) t.join();
            else t.detach();
        }
    }
    // Runs job on a thread of the pool, one more started (up to most) when none is idle: as
    // many as the reads a process keeps in flight need, so that a call of a few reads does not
    // start them all (64 thread starts took about 3 ms). A job must not throw. Throws (and does
    // not run job) only when job cannot be queued.
    void run(const int most, std::function<void()> job){
        bool start = false;
        size_t slot = 0;
        int mine = 0;
        {
            std::lock_guard<std::mutex> g(m);
            jobs.push_back(std::move(job));
            mine = turn;
            if((int64_t)jobs.size() > idle && started < most){
                // (the thread's place, taken first: once started, it must be kept to be joined)
                try{
                    threads.emplace_back();
                    slot = threads.size()-1;
                    start = true;
                    started++;
                }
                catch(const std::exception&){}
            }
        }
        cv.notify_one();
        if(!start) return;
        // (started outside the lock, which the pool's threads need to take their jobs)
        try{
            std::thread t(&IoPool::work, this, mine);
            std::lock_guard<std::mutex> g(m);
            if(turn == mine) threads[slot] = std::move(t);
            else{
                // (the pool was ended meanwhile, and the place is gone)
                leaving.fetch_add(1);
                t.detach();
            }
        }
        catch(const std::exception&){
            // (no thread could be started: the caller runs the jobs waiting instead, so that
            // every job runs)
            {
                std::lock_guard<std::mutex> g(m);
                if(turn == mine) started--;
            }
            while(true){
                std::function<void()> j;
                {
                    std::lock_guard<std::mutex> g(m);
                    if(jobs.empty()) break;
                    j = std::move(jobs.front());
                    jobs.pop_front();
                }
                j();
            }
        }
    }
};

// Reads in flight that a thread waits for: each calls done() as it ends (false: it failed)
struct Pending {
    std::atomic<int> left{0};
    std::atomic<bool> ok{true};
    void add(const int n){ left.fetch_add(n, std::memory_order_relaxed); }
    void done(const bool good){
        if(!good) ok.store(false, std::memory_order_relaxed);
        left.fetch_sub(1, std::memory_order_release);
    }
    bool idle() const { return left.load(std::memory_order_acquire) == 0; }
};
#ifndef _WIN32
#pragma GCC visibility pop
#endif

#endif
