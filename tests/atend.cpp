// The library as its process ends, and as modules that use it are loaded and unloaded (src/atend.h; Linux and macOS):
// - a process whose main returns while detached threads read or write ends well (exit code 0, no signal, nothing on
//   stderr), many of them, at different times after the first calls;
// - so does a child forked beside such calls, when a thread of it calls exit() while the thread that forked goes on calling
//   (macOS: forked between the calls);
// - a call made after the library's own end (from an exit handler registered before it was loaded), in the process and in a
//   child forked there, still works: its pools are empty, not gone;
// - a module linked to it loaded, used and unloaded 100 times leaves no more threads or memory than 10 times, and fork()
//   works after each; the library itself stays loaded (CMakeLists.txt says why for Linux, helperfunctions.cpp
//   for macOS).
// Reads use the library's file threads (IoPool) only on network storage: only a folder there tries their end.
// This program is not linked to the library: tests/atenduse.cpp, a module that is, as a MEX file is, makes the calls.
// usage: atEndTest <folder> <the module atEndUse> [<processes of each kind>]
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

// (what: "read" or "write"; an array at path; threads; clear: the kept buffers freed after it; 0 if all went well)
typedef int (*Use)(const char* what, const char* path, int threads, int clear);
static std::string &self = *new std::string(), &dir = *new std::string(), &module = *new std::string();

static Use load(void* &h){
    h = dlopen(module.c_str(), RTLD_NOW | RTLD_LOCAL);
    const Use use = h ? (Use)dlsym(h, "use") : nullptr;
    if(!use) std::fprintf(stderr, "%s\n", dlerror());
    return use;
}

// (a process that ends beside its threads' calls)
static int endsBeside(const std::string &what, const int k, const bool inChild){
    void* h = nullptr;
    const Use use = load(h);
    if(!use) return 5;
    // (never destroyed either: the threads use them to the end)
    std::atomic<int> &ready = *new std::atomic<int>(0), &calling = *new std::atomic<int>(0);
    std::atomic<bool> &held = *new std::atomic<bool>(false);
    const int n = 6;
    for(int i = 0; i < n; i++) std::thread([&ready, &calling, &held, use, what, i, k]{
        const std::string path = dir+"/atend"+(what == "read" ? "" : "_"+std::to_string(k)+"_"+std::to_string(i))+".zarr";
        for(int c = 0;; c++){
            calling++;
            while(held){
                calling--;
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                calling++;
            }
            if(use(what.c_str(), path.c_str(), 2, 0)){
                std::fprintf(stderr, "a call failed\n");
                _exit(3);
            }
            calling--;
            if(!c) ready++;
        }
    }).detach();
    while(ready < n) std::this_thread::sleep_for(std::chrono::microseconds(100));
    std::this_thread::sleep_for(std::chrono::microseconds(k%40*100));
    if(!inChild) return 0;
#ifdef __APPLE__
    // (macOS's C library takes a lock of its own to open a stream and doesn't free it in a child forked meanwhile, whose first
    // fopen then waits for ever: the fork is made while no thread is in a call)
    held = true;
    while(calling) std::this_thread::sleep_for(std::chrono::microseconds(100));
#endif
    const pid_t child = fork();
    if(!child){
        alarm(60);
        // (this thread's calls go on beside another thread's exit)
        std::atomic<bool> &called = *new std::atomic<bool>(false);
        std::thread([&called, k]{
            while(!called) std::this_thread::sleep_for(std::chrono::microseconds(100));
            std::this_thread::sleep_for(std::chrono::microseconds(k%40*100));
            std::exit(0);
        }).detach();
        const std::string path = dir+"/atend"+(what == "read" ? "" : "_child_"+std::to_string(k))+".zarr";
        while(true){
            if(use(what.c_str(), path.c_str(), 2, 0)){
                std::fprintf(stderr, "a call failed in the child\n");
                _exit(3);
            }
            called = true;
        }
    }
    held = false;
    int st = 0;
    if(waitpid(child, &st, 0) != child) _exit(10);
    if(WIFSIGNALED(st)) std::fprintf(stderr, "the child ended with signal %d\n", WTERMSIG(st));
    _exit(st ? 11 : 0);
}

// (a process that uses the library after its end)
static Use lateUse;
static int both(){
    const std::string path = dir+"/atend_late.zarr";
    return lateUse("write", path.c_str(), 4, 0) || lateUse("read", path.c_str(), 4, 0);
}
static void late(){
    if(both()) _exit(6);
    const pid_t child = fork();
    if(!child) _exit(both() ? 7 : 0);
    int st = 0;
    if(waitpid(child, &st, 0) != child || st) _exit(8);
    if(both()) _exit(9);
}

// Runs this program with args; false if it did not end with 0, or wrote to stderr
static bool endsWell(const std::vector<std::string> &args, std::string &how){
    int p[2];
    if(pipe(p)) return false;
    const pid_t child = fork();
    if(!child){
        std::vector<char*> v{const_cast<char*>(self.c_str())};
        for(const std::string &a : args) v.push_back(const_cast<char*>(a.c_str()));
        v.push_back(nullptr);
        dup2(p[1], 2);
        close(p[0]);
        close(p[1]);
        // (one that hangs is ended by signal 14)
        alarm(120);
        execv(self.c_str(), v.data());
        _exit(127);
    }
    close(p[1]);
    std::string said;
    char b[512];
    for(ssize_t n; (n = read(p[0], b, sizeof(b))) > 0; ) said.append(b, (size_t)n);
    close(p[0]);
    int st = 0;
    waitpid(child, &st, 0);
    if(!st && said.empty()) return true;
    how = (WIFSIGNALED(st) ? "signal "+std::to_string(WTERMSIG(st)) : "exit code "+std::to_string(WEXITSTATUS(st)))+(said.empty() ? "" : ": "+said.substr(0, 200));
    return false;
}

// The process's threads (Linux; else 0), and whether a file whose name (Linux: whose path) holds name is loaded
static int threadsNow(){
    std::ifstream f("/proc/self/status");
    std::string l;
    while(std::getline(f, l)) if(!l.compare(0, 8, "Threads:")) return std::atoi(l.c_str()+8);
    return 0;
}
static bool isMapped(const char* name){
#ifdef __APPLE__
    for(uint32_t i = 0; i < _dyld_image_count(); i++){
        const char* path = _dyld_get_image_name(i);
        const char* slash = path ? std::strrchr(path, '/') : nullptr;
        if(path && std::strstr(slash ? slash+1 : path, name)) return true;
    }
#else
    std::ifstream f("/proc/self/maps");
    if(!f) return true;
    std::string l;
    while(std::getline(f, l)) if(l.find(name) != std::string::npos) return true;
#endif
    return false;
}
static int64_t heapInUse(){
#ifdef __GLIBC__
    #if __GLIBC_PREREQ(2, 33)
    return (int64_t)mallinfo2().uordblks;
    #else
    return (int64_t)(unsigned)mallinfo().uordblks;
    #endif
#else
    return 0;
#endif
}

int main(int argc, char** argv){
    if(argc < 3){
        std::fprintf(stderr, "usage: atEndTest <folder> <module> [<processes of each kind>]\n");
        return 2;
    }
    self = argv[0];
    module = argv[2];
    if(!std::strcmp(argv[1], "--beside") || !std::strcmp(argv[1], "--child")){
        dir = argv[3];
        return endsBeside(argv[4], std::atoi(argv[5]), !std::strcmp(argv[1], "--child"));
    }
    if(!std::strcmp(argv[1], "--late")){
        dir = argv[3];
        std::atexit(late);
        void* h = nullptr;
        lateUse = load(h);
        return !lateUse || both() ? 5 : 0;
    }
    dir = argv[1];
    const int runs = argc > 3 ? std::atoi(argv[3]) : 100;
    bool ok = true;
    int64_t first = 0, last = 0, kept = 0;
    int threadsFirst = 0, threadsLast = 0, times = 100;
    bool stays = true;
    for(int i = 1; i <= times; i++){
        void* h = nullptr;
        const Use use = load(h);
        if(!use || use("write", (dir+"/atend.zarr").c_str(), 4, 0) || use("read", (dir+"/atend.zarr").c_str(), 4, 0)) return 1;
        // (measured without the buffers that the library keeps for later calls: on few CPUs their number still grows after 10
        // loads, until each thread of a call has had one at the same time. What is kept has a limit of its own)
        if(i == 10 || i == times){
            kept = heapInUse();
            if(use("read", (dir+"/atend.zarr").c_str(), 4, 1)) return 1;
        }
        dlclose(h);
        // (said at once: if it was unloaded and its fork handlers were left, the fork crashes)
        if(stays && !isMapped("libcppZarr")){
            stays = false;
            std::fprintf(stderr, "the library was unloaded\n");
        }
        // (a fork's handlers run)
        const pid_t child = fork();
        if(!child) _exit(0);
        int st = 0;
        if(waitpid(child, &st, 0) != child || st) ok = false;
        (i == 10 ? first : last) = heapInUse();
        (i == 10 ? threadsFirst : threadsLast) = threadsNow();
    }
    const bool same = last <= first+(64 << 10) && kept <= (8 << 20) && threadsLast <= threadsFirst && ok && stays;
    std::printf("loaded, used and unloaded %d times: %s (%s; heap in use %lld KB after 10, %lld KB after all, %lld KB with the kept buffers; threads %d, %d)\n", times,
                same ? "OK" : "FAIL", stays ? "the library stays loaded" : "the library was unloaded", (long long)first/1024, (long long)last/1024, (long long)kept/1024, threadsFirst, threadsLast);
    std::string how;
    const bool lateOk = endsWell({"--late", module, dir}, how);
    std::printf("used after its end, in the process and in a child forked there: %s%s%s\n", lateOk ? "OK" : "FAIL", how.empty() ? "" : "; ", how.c_str());
    ok = same && lateOk;
    for(const char* where : {"--beside", "--child"}) for(const char* what : {"read", "write"}){
        int well = 0;
        how.clear();
        for(int k = 0; k < runs; k++) well += endsWell({where, module, dir, what, std::to_string(k)}, how);
        std::printf("a %s ends beside threads that %s: %d of %d well%s%s\n", std::strcmp(where, "--child") ? "process" : "forked child", what, well, runs, how.empty() ? "" : "; ", how.c_str());
        ok = ok && well == runs;
    }
    if(!ok) std::printf("FAIL\n");
    return ok ? 0 : 1;
}
