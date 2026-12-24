// A child forked while another thread of its parent makes the process's first read or write (Linux): its own first call ends
// too. What a first call finds out and keeps was held in functions' static objects: the child found one "being made" by a
// thread it does not have, and waited for ever (foundOnce in src/atend.h).
// The slow ones read files of /proc and /sys, so the process is forked in each of those openings in turn (fopen, counted and
// slowed here in place of the C library's), and at other times of the call.
// Each try needs a process that has not used the library yet, so this one never calls it: it forks them.
// usage: firstForkTest <folder> [<processes of each kind forked at other times>]
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include "zarr.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

static std::atomic<bool> slowly{false};
static std::atomic<int> opened{0};
typedef FILE* (*Open)(const char*, const char*);
static void noted(const char* path){
    if(!slowly || (std::strncmp(path, "/proc/", 6) && std::strncmp(path, "/sys/", 5))) return;
    opened++;
    usleep(5000);
}
extern "C" __attribute__((visibility("default"))) FILE* fopen(const char* path, const char* mode){
    static const Open real = (Open)dlsym(RTLD_NEXT, "fopen");
    noted(path);
    return real(path, mode);
}
extern "C" __attribute__((visibility("default"))) FILE* fopen64(const char* path, const char* mode){
    static const Open real = (Open)dlsym(RTLD_NEXT, "fopen64");
    noted(path);
    return real(path, mode);
}

static const std::vector<uint64_t> shape{64, 64, 20}, zero{0, 0, 0};
static std::string dir;

static bool writes(const std::string &path){
    std::vector<uint16_t> a(64*64*20, 3);
    zarr z;
    z.set_fileName(path);
    z.set_shape(shape);
    z.set_chunks({16, 16, 5});
    z.write_zarray();
    z.set_chunkInfo(zero, shape);
    return !parallelWriteZarr(z, a.data(), zero, shape, shape, 16, true, false);
}
static bool reads(){
    std::vector<uint16_t> a(64*64*20);
    zarr z(dir+"/firstfork.zarr");
    z.set_chunkInfo(zero, shape);
    return !parallelReadZarr(z, a.data(), zero, shape, shape, 16, true) && a == std::vector<uint16_t>(a.size(), 3);
}
// (0: it ended well)
static int ended(const pid_t p){
    int st = 0;
    if(waitpid(p, &st, 0) != p) return -1;
    return WIFSIGNALED(st) ? 1000+WTERMSIG(st) : WEXITSTATUS(st);
}
enum { well = 0, failed = 4, tooFew = 5, hung = 14 };
// A process that forks while another thread makes its first call: in the file-th opening of a file of /proc or /sys (tooFew if
// the call opens fewer), or us microseconds after the call began if file is 0. The child is ended by signal 14 after 15 s
static int tryOne(const bool write, const int file, const int us){
    const pid_t p = fork();
    if(p) return ended(p);
    // (dlsym now: the child of a fork in it could wait for its lock)
    if(FILE* f = fopen("/dev/null", "r")) fclose(f);
    if(FILE* f = fopen64("/dev/null", "r")) fclose(f);
    slowly = file > 0;
    std::atomic<bool> begun{false}, over{false};
    std::thread t([&]{
        begun = true;
        if(write) writes(dir+"/firstfork_parent.zarr");
        else reads();
        over = true;
    });
    while(!begun){}
    const auto at = std::chrono::steady_clock::now()+std::chrono::microseconds(us);
    if(file) while(opened < file && !over){}
    else while(std::chrono::steady_clock::now() < at){}
    if(file && opened < file) _exit(tooFew);
    const pid_t child = fork();
    if(!child){
        slowly = false;
        alarm(15);
        _exit((write ? writes(dir+"/firstfork_child.zarr") : reads()) ? 0 : 3);
    }
    const int e = ended(child);
    _exit(e == 1000+SIGALRM ? hung : e ? failed : well);
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    dir = argv[1];
    const int runs = argc > 2 ? std::atoi(argv[2]) : 100;
    const pid_t first = fork();
    if(!first) _exit(writes(dir+"/firstfork.zarr") ? 0 : 1);
    if(ended(first)) return 1;
    bool ok = true;
    for(const bool write : {false, true}){
        int files = 0, times = 0, stuck = 0, bad = 0;
        // (the first child that hangs ends the test: it takes 15 s)
        for(int e = well; files < 200 && !stuck && (e = tryOne(write, files+1, 0)) != tooFew; files++){
            stuck += e == hung;
            bad += e != well && e != hung;
        }
        for(; times < runs && !stuck; times++){
            const int e = tryOne(write, 0, times*1000/runs);
            stuck += e == hung;
            bad += e != well && e != hung;
        }
        std::printf("children forked during a process's first %s, %d as it opened a file of /proc or /sys and %d at other times: %d hung, %d failed\n",
                    write ? "write" : "read", files, times, stuck, bad);
        // (a read opens some: else fopen is not counted)
        ok = ok && !stuck && !bad && (write || files > 0);
        if(stuck) break;
    }
    std::printf("%s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
