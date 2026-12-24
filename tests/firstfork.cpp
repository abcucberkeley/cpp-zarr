// A child forked while another thread of its parent makes the process's first read or write (Linux): its own first call ends
// too. Two things made it wait for ever:
// - What a first call finds out and keeps was held in functions' static objects: the child found one "being made" by a thread
//   it does not have (foundOnce in src/atend.h).
// - The child finds a lock as it was at the fork, held by a thread it does not have (lasting there; ForkSafety and the pools
//   in src/parallelwork.h).
// So the process is forked in each moment of the call that can matter, in turn: as it opens a file of /proc or /sys, which the
// slow ones of the first kind do, and as it gives a lock back, at each place in the code that does. The program has its own
// fopen, pthread_mutex_lock and pthread_mutex_unlock for it, which come before the C library's. And at other times of the call.
// Each try needs a process that has not used the library yet, so this one never calls it: it forks them. The parent's own call
// must end well too.
// usage: firstForkTest <folder> [<processes of each kind forked at other times> [all]]
// (all: each time a lock is given back, not each place, and on after a child that hung or failed)
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <omp.h>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

// What the process that forks tells the one that started it (in memory they share): how many files its call opened and how
// often it gave a lock back, the places that did, where it was at the fork, whether the fork waited for it, whether it had gone
// on by the fork, and the file that told it about the array's disk
const int most = 200;
struct Told { std::atomic<int> opened, unlocked; std::atomic<void*> place[most]; char where[200]; std::atomic<bool> waited, gone, asked; char disk[200]; };
static Told* told;
// The moment to fork in: the n-th opening or giving back, or the first giving back at a place
struct Moment { int opening = 0, unlocking = 0; void* place = nullptr; };
static Moment at;
static std::atomic<bool> noting{false}, there{false}, ready{false}, forked{false};
// (whether this thread is the one that forks, and the lock it waits for)
static thread_local bool forks = false;
static std::atomic<pthread_mutex_t*> waitsFor{nullptr};

// (lock: the one the caller gives back, or none)
static void wait(void* const caller, pthread_mutex_t* const lock){
    if(there.exchange(true)) return;
    Dl_info d;
    if(dladdr(caller, &d) && d.dli_fname){
        const char* const file = std::strrchr(d.dli_fname, '/');
        std::snprintf(told->where, sizeof(told->where), "%s+0x%lx", file ? file+1 : d.dli_fname, (unsigned long)((char*)caller-(char*)d.dli_fbase));
    }
    ready = true;
    // (until the fork is made, or has waited 10 ms for the lock this thread gives back: the library takes some itself for the fork,
    // see ForkSafety's prepare. The child then finds it free. A thread that holds one of those must not take another lock, see
    // guardAcrossFork: as it gave that other one back, the fork would wait for the first, and this for 20 s: "no fork in time")
    const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(20);
    int waiting = 0;
    while(!forked && waiting < 20 && std::chrono::steady_clock::now() < until){
        usleep(500);
        pthread_mutex_t* const w = waitsFor;
        waiting = w && (!lock || w == lock) ? waiting+1 : 0;
    }
    if(!forked) (waiting < 20 ? told->gone : told->waited) = true;
}
static void opens(const char* path, void* const caller){
    if(!noting || (std::strncmp(path, "/proc/", 6) && std::strncmp(path, "/sys/", 5))) return;
    if(std::strstr(path, "/queue/") && !told->asked.exchange(true)) std::snprintf(told->disk, sizeof(told->disk), "%s", path);
    if(++told->opened == at.opening) wait(caller, nullptr);
}
static void unlocks(void* const caller, pthread_mutex_t* const lock){
    if(!noting) return;
    const int e = errno;
    if(!at.place) for(int i = 0; i < most; i++){
        void* none = nullptr;
        if(told->place[i].compare_exchange_strong(none, caller) || none == caller) break;
    }
    if(++told->unlocked == at.unlocking || (at.place && caller == at.place)) wait(caller, lock);
    errno = e;
}
typedef FILE* (*Open)(const char*, const char*);
typedef int (*Lock)(pthread_mutex_t*);
static Open realOpen, realOpen64;
static std::atomic<Lock> realLock, realUnlock;
extern "C" __attribute__((visibility("default"))) FILE* fopen(const char* path, const char* mode){
    if(!realOpen) realOpen = (Open)dlsym(RTLD_NEXT, "fopen");
    opens(path, __builtin_return_address(0));
    return realOpen(path, mode);
}
extern "C" __attribute__((visibility("default"))) FILE* fopen64(const char* path, const char* mode){
    if(!realOpen64) realOpen64 = (Open)dlsym(RTLD_NEXT, "fopen64");
    opens(path, __builtin_return_address(0));
    return realOpen64(path, mode);
}
extern "C" __attribute__((visibility("default"))) int pthread_mutex_lock(pthread_mutex_t* m) noexcept {
    Lock real = realLock;
    if(!real) realLock = real = (Lock)dlsym(RTLD_NEXT, "pthread_mutex_lock");
    if(!forks) return real(m);
    if(!pthread_mutex_trylock(m)) return 0;
    waitsFor = m;
    const int r = real(m);
    waitsFor = nullptr;
    return r;
}
extern "C" __attribute__((visibility("default"))) int pthread_mutex_unlock(pthread_mutex_t* m) noexcept {
    Lock real = realUnlock;
    if(!real) realUnlock = real = (Lock)dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    unlocks(__builtin_return_address(0), m);
    return real(m);
}

static std::string dir;
static const std::vector<uint64_t> zero{0, 0, 0};
static bool writes(const std::string &path, const std::vector<uint64_t> &shape, const std::vector<uint64_t> &chunks){
    std::vector<uint16_t> a(shape[0]*shape[1]*shape[2], 3);
    zarr z;
    z.set_fileName(path);
    z.set_shape(shape);
    z.set_chunks(chunks);
    z.write_zarray();
    z.set_chunkInfo(zero, shape);
    return !parallelWriteZarr(z, a.data(), zero, shape, shape, 16, true, false);
}
static bool part(const uint64_t depth){
    zarr z(dir+"/firstfork.zarr");
    void* owned = nullptr;
    uint16_t* const a = (uint16_t*)parallelReadZarrWriteWrapper(z, true, zero, {512, 512, depth}, false, &owned);
    if(!a) return false;
    const bool right = std::all_of(a, a+512*512*depth, [](const uint16_t v){ return v == 3; });
    if(owned) freeReadOutput(owned);
    else free(a);
    return right;
}
// A process's first call: a write of chunks of 2 MiB, whose buffers are kept within a share of the memory; or reads: outputs of
// 8 MiB, given back to the library and used again, and one of 40 MiB, which asks for huge pages
static bool call(const bool write, const char* who){
    if(write) return writes(dir+"/firstfork_"+who+".zarr", {256, 256, 64}, {256, 256, 16});
    return part(16) && part(16) && part(80);
}

// (0: it ended well)
static int ended(const pid_t p){
    int st = 0;
    if(waitpid(p, &st, 0) != p) return -1;
    return WIFSIGNALED(st) ? 1000+WTERMSIG(st) : WEXITSTATUS(st);
}
// Run f, which ends the process it runs in, in one of its own, and then end what is left of that one's group: what it ended with.
// The library's handlers run around each fork: one that hangs in them, or a process that does, has no time limit of its own yet,
// so the test ends after 90 s
static volatile pid_t group = 0;
static void tooLong(int){
    if(group > 0) kill(-group, SIGKILL);
    const char s[] = "  a process of the test, or the fork that makes it, did not end in 90 s\nFAIL\n";
    if(::write(1, s, sizeof(s)-1)){}
    _exit(1);
}
template <typename F>
static int inProcess(const F &f){
    std::fflush(stdout);
    signal(SIGALRM, tooLong);
    alarm(90);
    const pid_t p = fork();
    if(!p){
        signal(SIGALRM, SIG_DFL);
        setpgid(0, 0);
        f();
        _exit(1);
    }
    if(p < 0){
        std::printf("  no new process: %s\n", std::strerror(errno));
        alarm(0);
        return -1;
    }
    // (here too: it may hang before it does so itself)
    setpgid(p, p);
    group = p;
    siginfo_t s;
    waitid(P_PID, p, &s, WEXITED | WNOWAIT);
    kill(-p, SIGKILL);
    group = 0;
    alarm(0);
    return ended(p);
}
enum { well = 0, failed = 4, missed = 5, wrong = 6, hung = 14, stopped = 1000+SIGALRM };
// A process that forks while another thread makes its first call: in the moment m (missed if the call never comes there), or us
// microseconds after the call began if m is none. Signal 14 ends the child after 15 s, and the process itself after 60 s
[[noreturn]] static void forkIn(const bool write, const int threads, const Moment &m, const int us){
    alarm(60);
    at = m;
    const bool one = m.opening || m.unlocking || m.place;
    std::atomic<bool> begun{false}, over{false}, right{false};
    std::thread t([&]{
        omp_set_num_threads(threads);
        noting = true;
        begun = true;
        right = call(write, "parent");
        over = true;
    });
    while(!begun){}
    const auto then = std::chrono::steady_clock::now()+std::chrono::microseconds(us);
    if(one) while(!ready && !over) usleep(20);
    else while(std::chrono::steady_clock::now() < then){}
    if(one && !ready){
        t.join();
        _exit(right ? missed : wrong);
    }
    forks = true;
    const pid_t child = fork();
    if(!child){
        forks = noting = false;
        alarm(15);
        omp_set_num_threads(threads);
        _exit(call(write, "child") ? 0 : 3);
    }
    forked = true;
    const int e = ended(child);
    t.join();
    _exit(e == stopped ? hung : e ? failed : right ? well : wrong);
}
static int tryOne(const bool write, const int threads, const Moment &m, const int us){
    std::memset((void*)told, 0, sizeof(Told));
    return inProcess([&]{ forkIn(write, threads, m, us); });
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    dir = argv[1];
    // (with the library's defaults: with some settings a first call opens no file)
    for(int i = 0; environ[i];){
        const std::string name(environ[i], std::strcspn(environ[i], "="));
        if(name.rfind("CPPZARR_", 0)) i++;
        else unsetenv(name.c_str());
    }
    const int times = argc > 2 ? std::atoi(argv[2]) : 25;
    const bool all = argc > 3 && !std::strcmp(argv[3], "all");
    const auto start = std::chrono::steady_clock::now();
    told = (Told*)mmap(nullptr, sizeof(Told), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if(told == MAP_FAILED) return 1;
    // (looked up now: the child of a fork in dlsym could wait for its lock)
    for(Open o : {(Open)fopen, (Open)fopen64}) if(FILE* f = o("/dev/null", "r")) fclose(f);
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&m);
    pthread_mutex_unlock(&m);
    if(inProcess([]{ _exit(writes(dir+"/firstfork.zarr", {512, 512, 80}, {128, 128, 16}) ? 0 : 1); })){
        std::printf("the array to read could not be written in %s\nFAIL\n", dir.c_str());
        return 1;
    }
    std::string disk;
    bool ok = true, late = false;
    // (a read of up to 8 threads finds out its share of the CPUs, and which file system the array is on)
    for(const int threads : {2, 12}) for(const bool write : {false, true}){
        if(late || (!ok && !all)) break;
        const char* const what = write ? "write" : "read";
        int stuck = 0, bad = 0, waited = 0, empty = 0;
        // (false: no more of these)
        const auto one = [&](const Moment &m, const int us, int &made) -> bool {
            if(std::chrono::steady_clock::now()-start > std::chrono::minutes(10)) late = true;
            if(late || ((stuck || bad) && !all)) return false; // (a child that hangs takes 15 s, a process that does 60 s)
            const int e = tryOne(write, threads, m, us);
            if(e == missed) return false;
            made++;
            waited += e == well && told->waited;
            empty += e == well && told->gone;
            stuck += e == hung;
            bad += e != well && e != hung;
            if(e == stopped) std::printf("  the parent, or its child in the fork itself, did not end in 60 s;");
            else if(e != well) std::printf("  %s;", e == hung ? "the child hung" : e == wrong ? "the parent's own call failed" : "the child failed");
            if(e != well) std::printf(" first %s, %d threads, forked %s%s\n", what, threads, told->where[0] ? "at " : "at another time", told->where);
            std::fflush(stdout);
            return true;
        };
        int openings = 0, unlockings = 0, others = 0, unreached = 0;
        // (what the call does: no fork before its end; a few times, as threads meet differently each time)
        Moment m;
        m.opening = 1 << 30;
        std::vector<void*> places;
        for(int k = 0; k < 5 && !bad; k++){
            const int e = tryOne(write, threads, m, 0);
            if(e != missed){
                std::printf("  the first %s with %d threads %s, without a fork\n", what, threads, e == stopped ? "did not end in 60 s" : "failed");
                bad++;
            }
            for(int i = 0; i < most && told->place[i]; i++)
                if(std::find(places.begin(), places.end(), told->place[i].load()) == places.end()) places.push_back(told->place[i]);
        }
        if(disk.empty()) disk = told->disk;
        m = Moment();
        for(m.opening = 1; m.opening <= most && one(m, 0, openings); m.opening++){}
        m = Moment();
        if(all) for(m.unlocking = 1; one(m, 0, unlockings); m.unlocking++){}
        // (a place that the call does not come to in 5 tries: the next)
        else for(void* const p : places){
            m.place = p;
            const int before = unlockings;
            for(int k = 0; k < 5 && unlockings == before && !late && ((!stuck && !bad) || all); k++) one(m, 0, unlockings);
            unreached += unlockings == before && !late && !stuck && !bad;
        }
        for(int i = 0; i < times && one(Moment(), i*20000/times, others); i++){}
        std::printf("children forked during a process's first %s with %d threads: %d as it opened a file of /proc or /sys, %d as it gave a lock back (%d places, %d not reached again), %d at other times: %d hung, %d failed\n",
                    what, threads, openings, unlockings, (int)places.size(), unreached, others, stuck, bad);
        std::printf("  in %d of these the fork waited for a lock of the call; %d tested nothing, as the call had gone on before the fork\n", waited, empty);
        if(openings >= most || (int)places.size() >= most) std::printf("  only the first %d openings and places were tried\n", most);
        // (the program's own functions are not called in place of the C library's, or the call has changed)
        const bool none = !openings || !unlockings || empty;
        if(none && !stuck && !bad && !late) std::printf("  %s, nothing tested\n", !openings ? "nothing opened" : !unlockings ? "no lock given back" : "no fork in time");
        std::fflush(stdout);
        ok = ok && !stuck && !bad && !none;
    }
    if(late) std::printf("not done within 10 minutes\n");
    // (what the library keeps of the array's disk: not a failure, as in memory and on network storage there is none)
    if(disk.empty()) std::printf("the table of disks was not tried: the reads asked about no disk (is %s in memory, or on network storage?)\n", dir.c_str());
    else std::printf("the table of disks was tried: %s\n", disk.c_str());
    ok = ok && !late;
    std::printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
