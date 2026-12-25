// The room around GPU buffers (gpuroom.h), on a stand-in for the driver, or on the first GPU: gpuroomtest [gpu]
#define GPUROOM_NAMESPACE gpuroom
#include "gpu/gpuroom.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
using namespace gpuroom;
static const size_t M = 1 << 20, Page = 2*M;
static int failed = 0;
static void check(const bool ok, const std::string &what){ std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str()); failed += !ok; }
static double ms(){ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// The stand-in: memory files mapped at many addresses, as the driver's
namespace standin {
    std::mutex m;
    std::map<Ptr, std::pair<int, size_t>> handles;      // file, bytes
    std::map<Ptr, size_t> ranges;
    size_t bytes = 0, most = ~(size_t)0;                // (what the handles and maps hold, and may)
    struct Piece { size_t n; int file; };
    std::map<Ptr, Piece> maps;
    std::map<int, std::pair<int, size_t>> files;        // users, bytes
    Ptr next = 1;
    bool wrong = false;                                 // (planted: the room lies on the buffer's own memory)
    int own = -1;
    enum Unit { None, Unknown, There, Refuses, Unfit } unit = None;   // for decompression: none, a driver that does not know the question, there; there, but the
                                                                      // driver refuses memory for it, or makes some that the unit cannot use
    std::map<int, bool> fits;                           // (of each file: made for the unit)
    bool stuck = false;                                 // (the stream's work does not end)
    std::atomic<int> copies{0};
    void drop(const int f){ auto x = files.find(f); if(!--x->second.first){ bytes -= x->second.second; close(f); files.erase(x); } }
    int reserve(Ptr* p, size_t n, size_t, Ptr, unsigned long long){
        void* q = mmap(nullptr, n+Page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if(q == MAP_FAILED) return 2;
        const Ptr a = ((Ptr)(uintptr_t)q+Page-1)/Page*Page;
        if(a > (Ptr)(uintptr_t)q) munmap(q, a-(Ptr)(uintptr_t)q);
        munmap((void*)(uintptr_t)(a+n), (Ptr)(uintptr_t)q+Page-a);
        std::lock_guard<std::mutex> g(m);
        ranges[a] = n;
        *p = a;
        return 0;
    }
    int unreserve(Ptr p, size_t n){
        std::lock_guard<std::mutex> g(m);
        auto r = ranges.find(p);
        if(r == ranges.end() || r->second != n) return 1;
        for(const auto &x : maps) if(x.first >= p && x.first < p+n) return 1;
        ranges.erase(r);
        munmap((void*)(uintptr_t)p, n);
        return 0;
    }
    int create(Ptr* h, size_t n, const Prop* p, unsigned long long){
        if(n % Page || p->type != 1 || p->at.type != 1) return 1;
        if(p->usage && unit == Refuses) return 801;
        std::lock_guard<std::mutex> g(m);
        if(bytes+n > most) return 2;
        const int f = memfd_create("room", 0);
        if(f < 0 || ftruncate(f, (off_t)n)) return 999;
        files[f] = {1, n};
        fits[f] = p->usage == 2;
        handles[next] = {f, n};
        bytes += n;
        *h = next++;
        return 0;
    }
    int release(Ptr h){
        std::lock_guard<std::mutex> g(m);
        auto x = handles.find(h);
        if(x == handles.end()) return 1;
        const int f = x->second.first;
        handles.erase(x);
        drop(f);
        return 0;
    }
    int map(Ptr p, size_t n, size_t o, Ptr h, unsigned long long){
        std::lock_guard<std::mutex> g(m);
        auto x = handles.find(h);
        if(x == handles.end() || o || n > x->second.second || n % Page || p % Page) return 1;
        const int f = wrong && own >= 0 ? own : x->second.first;
        if(mmap((void*)(uintptr_t)p, n, PROT_NONE, MAP_SHARED | MAP_FIXED, f, 0) == MAP_FAILED) return 999;
        files[f].first++;
        maps[p] = {n, f};
        if(wrong && own < 0 && maps.size() == 2) own = f;   // (usable's try: one piece in front, then the buffer's own)
        return 0;
    }
    int unmap(Ptr p, size_t n){
        std::lock_guard<std::mutex> g(m);
        size_t at = 0;
        for(auto x = maps.find(p); x != maps.end() && at < n && x->first == p+at; at += x->second.n, ++x){}
        if(at != n) return 1;
        while(n){
            auto x = maps.find(p);
            const Piece q = x->second;
            if(mmap((void*)(uintptr_t)p, q.n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) == MAP_FAILED) return 999;
            maps.erase(x);
            drop(q.file);
            p += q.n;
            n -= q.n;
        }
        return 0;
    }
    int access(Ptr p, size_t n, const Access* a, size_t k){ return k == 1 && a->flags == 3 && !mprotect((void*)(uintptr_t)p, n, PROT_READ | PROT_WRITE) ? 0 : 1; }
    int granularity(size_t* n, const Prop*, int){ *n = Page; return 0; }
    int set(Ptr p, unsigned char v, size_t n, void*){ std::memset((void*)(uintptr_t)p, v, n); return 0; }
    int back(void* to, Ptr p, size_t n, void*){ copies++; std::memcpy(to, (void*)(uintptr_t)p, n); return 0; }
    int wait(void*){ return stuck ? 600 : 0; }
    int attribute(int* v, int what, int){
        if(what != 136 || unit == Unknown) return 1;
        *v = unit == None ? 0 : 7;
        return 0;
    }
    int pointer(void* to, int what, Ptr p){
        std::lock_guard<std::mutex> g(m);
        const auto x = maps.find(p);
        if(what != 21 || x == maps.end()) return 1;
        *(bool*)to = fits[x->second.file] && unit != Unfit;
        return 0;
    }
    bool alike(const bool f){ for(const auto &x : files) if(fits[x.first] != f) return false; return !files.empty(); }
}
// The card's
static Calls real;
static void* stream = nullptr;
static int (*memInfo)(size_t*, size_t*) = nullptr, (*setCurrent)(void*) = nullptr, (*memFree)(Ptr) = nullptr, (*range)(Ptr*, size_t*, Ptr) = nullptr;
static void* context = nullptr;

// Counted, and refused where asked: the k-th call from now, or every call of one name
static std::atomic<long> calls{0}, refuse{-1};
static std::atomic<long> made[3];                       // ranges, handles, maps there
static std::atomic<Ptr> lastRange{0};
static int one, two;                                    // (the marks of two owners)
static std::atomic<bool> noUnmap{false}, slowMap{false}, inMap{false}, goOn{false};
static bool no(){ return ++calls == refuse; }
static Calls counted(){
    Calls c = real;
    c.reserve = [](Ptr* p, size_t n, size_t a, Ptr b, unsigned long long f){ if(no()) return 801; const int r = real.reserve(p, n, a, b, f); made[0] += !r; if(!r) lastRange = *p; return r; };
    c.unreserve = [](Ptr p, size_t n){ const int r = real.unreserve(p, n); made[0] -= !r; return r; };
    c.create = [](Ptr* h, size_t n, const Prop* p, unsigned long long f){ if(no()) return 2; const int r = real.create(h, n, p, f); made[1] += !r; return r; };
    c.release = [](Ptr h){ const int r = real.release(h); made[1] -= !r; return r ? r : no() ? 1 : 0; };
    c.map = [](Ptr p, size_t n, size_t o, Ptr h, unsigned long long f){
        if(no()) return 1;
        if(slowMap){ inMap = true; while(!goOn) std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        const int r = real.map(p, n, o, h, f);
        made[2] += r ? 0 : (long)(n/Page);
        return r;
    };
    c.unmap = [](Ptr p, size_t n){ if(noUnmap) return 1; const int r = real.unmap(p, n); made[2] -= r ? 0 : (long)(n/Page); return r; };
    c.access = [](Ptr p, size_t n, const Access* a, size_t k){ return no() ? 801 : real.access(p, n, a, k); };
    c.granularity = [](size_t* n, const Prop* p, int o){ return no() ? 801 : real.granularity(n, p, o); };
    c.set = [](Ptr p, unsigned char v, size_t n, void* s){ return no() ? 1 : real.set(p, v, n, s); };
    c.back = [](void* to, Ptr p, size_t n, void* s){ return no() ? 1 : real.back(to, p, n, s); };
    c.wait = [](void* s){ const int r = real.wait(s); return r ? r : no() ? 1 : 0; };
    return c;
}
static size_t taken(){                                  // (the memory that is not free)
    if(!memInfo) return standin::bytes;
    size_t f = 0, t = 0;
    memInfo(&f, &t);
    return t-f;
}
static bool holds(const Ptr p, const size_t n, const unsigned char v){
    std::vector<unsigned char> b(n);
    if(real.back(b.data(), p, n, stream) || real.wait(stream)) return false;
    for(const unsigned char x : b) if(x != v) return false;
    return true;
}
static void put(const Ptr p, const size_t n, const unsigned char v){ if(real.set(p, v, n, stream) || real.wait(stream)) check(false, "a write"); }
static const auto ended = []{ return true; };
static bool nothing(){ return !made[0] && !made[1] && !made[2]; }

int main(int n, char**){
    // (GPUROOM_TEST_ROUNDS: of each thread; fewer where a checker makes every write slow)
    const char* const set = std::getenv("GPUROOM_TEST_ROUNDS");
    const int rounds = set ? std::atoi(set) : n > 1 ? 40 : 150;
    if(n > 1){
        void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
        if(!lib){ std::printf("no driver: skipped\n"); return 77; }
        const auto get = [&](auto &f, const char* name){ f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, name)); return f != nullptr; };
        int (*init)(unsigned), (*retain)(void**, int), (*newStream)(void**, unsigned);
        if(!get(init, "cuInit") || !get(retain, "cuDevicePrimaryCtxRetain") || !get(newStream, "cuStreamCreate") || !get(setCurrent, "cuCtxSetCurrent") || !get(memInfo, "cuMemGetInfo_v2") ||
           !get(real.reserve, "cuMemAddressReserve") || !get(real.unreserve, "cuMemAddressFree") || !get(real.create, "cuMemCreate") || !get(real.release, "cuMemRelease") || !get(real.map, "cuMemMap") ||
           !get(real.unmap, "cuMemUnmap") || !get(real.access, "cuMemSetAccess") || !get(real.granularity, "cuMemGetAllocationGranularity") || !get(real.set, "cuMemsetD8Async") ||
           !get(real.back, "cuMemcpyDtoHAsync_v2") || !get(real.wait, "cuStreamSynchronize") || !get(real.attribute, "cuDeviceGetAttribute") || !get(real.pointer, "cuPointerGetAttribute") ||
           !get(memFree, "cuMemFree_v2") || !get(range, "cuMemGetAddressRange_v2")){ std::printf("a call is missing: skipped\n"); return 77; }
        if(init(0) || retain(&context, 0) || setCurrent(context) || newStream(&stream, 1)){ std::printf("no GPU: skipped\n"); return 77; }
    }
    else real = {standin::reserve, standin::unreserve, standin::create, standin::release, standin::map, standin::unmap, standin::access, standin::granularity, standin::attribute, standin::pointer, standin::set, standin::back, standin::wait};
    const Calls c = counted();
    char t[300];

    // The try, once a process
    Rooms r;
    const size_t none = taken();
    double t0 = ms();
    const bool yes = r.usable(c, 0, stream);
    const double tried = ms()-t0;
    const long after = calls;
    t0 = ms();
    const bool again = r.usable(c, 0, stream);
    std::snprintf(t, sizeof t, "the device takes it: tried in %.2f ms, known after that without a call of the driver's; nothing left of the try", tried);
    check(yes && again && calls == after && nothing() && taken() == none && !r.held(), t);

    // One buffer, then a second that shares its block, then one that wants a longer block
    Ptr a = 0, b = 0, d = 0;
    const size_t own = 20*M+5;
    check(r.takes(c, 0, 0, 256*M, 16) == 16*M, "what the room takes beyond the buffer, told before");
    int e = r.make(c, 0, &one, own, 16*M, 256*M, 16, a);
    check(!e && r.of(a, &one).front == 16*M && r.of(a, &one).behind == 256*M && r.of(a, &one).own == 22*M && r.held() == 16*M && taken() == none+22*M+16*M, "a buffer of 20 MiB and some bytes with 16 MiB of addresses in front and 256 behind: 22 and 16 MiB taken");
    put(a, 22*M, 1);
    put(a-16*M, 16*M, 2);
    check(holds(a, 22*M, 1), "the addresses in front are there, and are none of its own bytes");
    put(a+22*M, 256*M, 3);
    check(holds(a, 22*M, 1) && holds(a+22*M+240*M, 16*M, 3) && holds(a-16*M, 16*M, 3), "so are those behind; the last of them and those in front are the same block");
    check(r.takes(c, 0, 0, 200*M, 16) == 0 && !r.make(c, 0, &one, 4*M, 0, 200*M, 16, b) && r.of(b, &one).front == 0 && r.of(b, &one).behind == 208*M && taken() == none+22*M+16*M+4*M, "a second buffer uses the same block, and takes its own bytes alone");
    put(b, 4*M+208*M, 4);
    check(holds(a, 22*M, 1) && holds(b, 4*M, 4), "the room of the second is apart from the own bytes of both");
    check(r.gives({a}, &one) == 0 && r.gives({a, b}, &one) == 16*M && !r.gives({a, b}, &two), "what comes back beyond the buffers' own, told before");
    check(!r.make(c, 0, &one, 4*M, 0, 1024*M, 16, d) && r.held() == 80*M && r.of(d, &one).behind == 1024*M, "a longer room: a longer block beside the first");
    check(r.letGo(c, a, &one, ended) == Let::Gone && taken() == none+16*M+4*M+64*M+4*M, "the first let go: its own bytes back, the block still there");
    put(b, 4*M+208*M, 5);
    check(holds(b, 4*M, 5) && r.letGo(c, b, &one, ended) == Let::Gone && r.held() == 64*M && r.letGo(c, d, &one, ended) == Let::Gone && nothing() && taken() == none, "the last let go: everything back");

    // Who lets go, and when
    check(!r.make(c, 0, &one, 4*M, 0, 64*M, 16, a), "a buffer again");
    int asked = 0;
    check(r.letGo(c, a, &one, [&]{ asked++; return false; }) == Let::Kept && asked == 1 && r.of(a, &one).behind == 64*M && r.buffers() == 1, "kept while its work has not ended");
    put(a, 68*M, 6);
    noUnmap = true;
    check(holds(a, 4*M, 6) && r.letGo(c, a, &one, ended) == Let::Kept && r.buffers() == 1, "kept where the driver refuses to unmap it");
    noUnmap = false;
    check(r.letGo(c, a+1, &one, [&]{ asked++; return true; }) == Let::NotOurs && asked == 1, "another address: not one of these, and nothing is asked of its work");
    check(r.letGo(c, a, &two, [&]{ asked++; return true; }) == Let::NotOurs && asked == 1 && r.of(a, &two).behind == 0 && r.of(a, &two).own == 0 && !r.gives({a}, &two) && r.of(a, &one).behind == 64*M,
          "asked by another owner, who has the address from a context that is gone: not one of these, still there");
    check(r.letGo(c, a, &one, ended) == Let::Gone && r.letGo(c, a, &one, ended) == Let::NotOurs && nothing() && taken() == none, "then let go, once");

    // Every call refused in turn: for the first buffer, and for a second beside it
    for(const bool second : {false, true}){
        if(second) check(!r.make(c, 0, &one, 4*M, 0, 64*M, 16, b), "a buffer beside");
        const size_t before = taken();
        const long there[3] = {made[0], made[1], made[2]};
        int tries = 0, left = 0;
        for(long k = 1; ; k++){
            a = 77;
            calls = 0;
            refuse = k;
            e = r.make(c, 0, &one, own, 4*M, 64*M, 16, a);
            refuse = -1;
            if(!e) break;
            tries++;
            left += a != 77 || taken() != before || made[0] != there[0] || made[1] != there[1] || made[2] != there[2] || r.buffers() != (size_t)second;
        }
        std::snprintf(t, sizeof t, "%s: each of %d calls refused in turn, nothing left of the try", second ? "beside another buffer" : "alone", tries);
        check(!left && tries >= 22, t);
        r.letGo(c, a, &one, ended);
        if(second){ put(b, 68*M, 7); check(holds(b, 4*M, 7) && r.letGo(c, b, &one, ended) == Let::Gone, "the other buffer is as it was"); }
        check(nothing() && taken() == none && !r.held(), "everything back");
    }
    Calls less = c;
    less.map = nullptr;
    a = 77;
    { Rooms q; check(q.make(less, 0, &one, own, 0, 64*M, 16, a) == -1 && a == 77 && !q.usable(less, 0, stream), "a call missing: not used"); }

    // The try where something is refused: no, but for want of memory asked again
    {
        int tries = 0, yesses = 0, left = 0, kept = 0;
        for(long k = 1; k < 60; k++){
            Rooms q;
            calls = 0;
            refuse = k;
            const bool ok = q.usable(c, 0, stream);
            const bool hit = calls >= k;
            refuse = -1;
            if(!hit) break;
            tries++;
            yesses += ok;
            // (one of the two waits failed: what was queued may still run, and the small buffer stays)
            if(q.buffers()){ kept++; left += ok || q.letGo(c, lastRange+Page, &q, ended) != Let::Gone; }
            left += !nothing() || taken() != none;
        }
        // (the last call gives the block back, once the answer is there)
        std::snprintf(t, sizeof t, "the try with each of its %d calls refused in turn: no, but for the last one's; nothing left but where a wait failed", tries);
        check(yesses == 1 && kept == 2 && !left && tries >= 15, t);
        // (its 3rd call makes the block: out of memory)
        Rooms q;
        calls = 0;
        refuse = 3;
        const bool first = q.usable(c, 0, stream);
        refuse = -1;
        check(!first && q.usable(c, 0, stream), "no memory for the try: no, and tried again the next time");
    }
    if(n == 1){
        standin::wrong = true;
        Rooms q;
        const bool ok = q.usable(c, 0, stream);
        standin::wrong = false;
        check(!ok && !q.usable(c, 0, stream) && nothing(), "a driver whose room lies on the buffer's own memory: not used, now and later");
        // A stream whose work does not end
        standin::stuck = true;
        standin::copies = 0;
        {
            Rooms w;
            const bool first = w.usable(c, 0, stream);
            const int copied = standin::copies;
            standin::stuck = false;
            check(!first && !copied && w.buffers() == 1 && !w.usable(c, 0, stream), "the try on a stream whose work does not end: no, for good; no copy asked for, and its memory kept");
            check(w.letGo(c, lastRange+Page, &w, ended) == Let::Gone && nothing(), "(let go here)");
        }
        // A device that decompresses with a unit of its own
        for(const auto u : {standin::None, standin::Unknown, standin::There, standin::Refuses, standin::Unfit}){
            standin::unit = u;
            Rooms w;
            const bool ok = w.usable(c, 0, stream);
            const char* const what = u == standin::None ? "no unit for decompression: used, its memory as ever" : u == standin::Unknown ? "a driver that does not know of such units: the same" :
                                     u == standin::There ? "a unit: used, its memory and the block made for it" : u == standin::Refuses ? "a unit, but the driver refuses such memory: not used" :
                                     "a unit that cannot use such memory: not used";
            if(u == standin::Refuses || u == standin::Unfit){ check(!ok && !w.usable(c, 0, stream) && nothing(), what); continue; }
            a = 0;
            const bool made1 = ok && !w.make(c, 0, &one, 4*M, 4*M, 64*M, 16, a), alike = standin::alike(u == standin::There);
            check(made1 && alike && w.letGo(c, a, &one, ended) == Let::Gone && nothing(), what);
        }
        standin::unit = standin::None;
        standin::most = 100*M;
        a = 77;
        e = r.make(c, 0, &one, 90*M, 0, 256*M, 16, a);
        check(e == 2 && a == 77 && nothing() && !r.make(c, 0, &one, 90*M, 0, 64*M, 16, a) && r.letGo(c, a, &one, ended) == Let::Gone, "memory for the buffer but not for its block: refused, and with a smaller block made");
        standin::most = ~(size_t)0;
    }

    else{
        // What the driver's other calls say of such an address
        int units = 0;
        const int asked136 = real.attribute(&units, 136, 0);
        unsigned long long fit = 0;
        check(!r.make(c, 0, &one, 4*M, 4*M, 64*M, 16, a), "a buffer for the driver's other calls");
        const int asked21 = real.pointer(&fit, 21, a);
        std::snprintf(t, sizeof t, "a unit for decompression: %s (%d), it can use the buffer: %s (%d)", units ? "yes" : "no", asked136, fit ? "yes" : "no", asked21);
        check(!units || (!asked21 && fit), t);
        Ptr base = 0;
        size_t n1 = 0;
        const int asked3 = range(&base, &n1, a+M);
        std::printf("      cuMemGetAddressRange: %d, starts %lld MiB from the buffer, %zu MiB long\n", asked3, asked3 ? 0ll : ((long long)base-(long long)a)/(long long)M, n1/M);
        put(a, 4*M, 8);
        const size_t before = taken();
        const int freed = memFree(a);
        std::snprintf(t, sizeof t, "cuMemFree of its address: refused (%d), and it is as it was", freed);
        check(freed && taken() == before && holds(a, 4*M, 8) && r.letGo(c, a, &one, ended) == Let::Gone && nothing(), t);
    }

    // Another thread's question is answered while a call of the driver's takes long
    check(!r.make(c, 0, &one, 4*M, 0, 64*M, 16, b), "a buffer once more");
    slowMap = true;
    std::thread slow([&]{ if(setCurrent) setCurrent(context); e = r.make(c, 0, &one, 4*M, 0, 64*M, 16, a); });
    while(!inMap) std::this_thread::yield();
    std::atomic<bool> told{false};
    std::thread quick([&]{ told = r.of(b, &one).behind == 64*M && r.held() == 4*M; });
    for(int i = 0; i < 2000 && !told; i++) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const bool intime = told;
    goOn = true;
    slow.join();
    quick.join();
    slowMap = false;
    check(intime && !e && r.letGo(c, a, &one, ended) == Let::Gone && r.letGo(c, b, &one, ended) == Let::Gone && nothing(), "a question is answered while another thread's map takes long");

    // Threads
    std::atomic<long> bad{0}, many{0};
    std::vector<std::thread> w;
    for(int k = 0; k < 8; k++) w.emplace_back([&, k]{
        if(setCurrent) setCurrent(context);
        for(int i = 0; i < rounds; i++){
            Ptr p = 0;
            const size_t mine = (size_t)(1+(k+i)%5)*2*M, room = (size_t)(1+(i+k)%3)*64*M;
            if(r.make(c, 0, &one, mine, i%2 ? 2*M : 0, room, 16, p)){ bad++; continue; }
            const unsigned char v = (unsigned char)(10+k);
            if(real.set(p, v, mine, stream) || real.set(p+mine, 99, r.of(p, &one).behind, stream) || real.wait(stream) || r.of(p, &one).behind < room) bad++;
            if(!holds(p, mine, v)) bad++;
            if(r.letGo(c, p, &one, ended) != Let::Gone) bad++;
            many++;
        }
    });
    for(auto &x : w) x.join();
    std::snprintf(t, sizeof t, "8 threads, %ld buffers, blocks shared: %ld wrong; everything back", many.load(), bad.load());
    check(!bad && nothing() && taken() == none && !r.held() && !r.buffers(), t);
    std::printf("%s\n", failed ? "FAILED" : "GPU room tests PASSED");
    return failed ? 1 : 0;
}
