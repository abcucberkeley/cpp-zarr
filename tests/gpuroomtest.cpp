// The room around GPU buffers (gpuroom.h), on a stand-in for the driver, or on the first GPU: gpuroomtest [gpu]
#define GPUROOM_NAMESPACE gpuroom
#include "gpuroom.h"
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
    int onBlock = -1;                                   // (planted: the buffer's first page, 0, or its last, 1, is the block's last page)
    bool wrong = false;                                 // (planted: the room and the buffer are not apart)
    int own = -1;
    enum Unit { None, Unknown, There, Refuses, Unfit } unit = None;   // for decompression: none, a driver that does not know the question, there; there, but the
                                                                      // driver refuses memory for it, or makes some that the unit cannot use
    std::map<int, bool> fits;                           // (of each file: made for the unit)
    bool stuck = false;                                 // (the stream's work does not end)
    std::atomic<int> copies{0};
    std::map<Ptr, size_t> written;                      // (what was set, by address)
    std::atomic<bool> hold{false}, waiting{false};      // (the wait for the stream's work: held up, and that somebody waits)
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
        if(onBlock >= 0 && maps.size() == 2){
            const int block = maps.begin()->first == p ? std::next(maps.begin())->second.file : maps.begin()->second.file;
            if(mmap((void*)(uintptr_t)(onBlock ? p+n-Page : p), Page, PROT_NONE, MAP_SHARED | MAP_FIXED, block, (off_t)(files[block].second-Page)) == MAP_FAILED) return 999;
        }
        if(wrong && own < 0 && maps.size() == 2) own = f;   // (the first buffer: one piece in front, then its own memory)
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
    int set(Ptr p, unsigned char v, size_t n, void*){ { std::lock_guard<std::mutex> g(m); written[p] = n; } std::memset((void*)(uintptr_t)p, v, n); return 0; }
    int back(void* to, Ptr p, size_t n, void*){ copies++; std::memcpy(to, (void*)(uintptr_t)p, n); return 0; }
    int wait(void*){ while(hold){ waiting = true; std::this_thread::sleep_for(std::chrono::milliseconds(1)); } return stuck ? 600 : 0; }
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
    // (the stand-in knows no streams, but a check without one is none)
    if(!stream) stream = &one;
    const Calls c = counted();
    char t[300];

    // The first buffer, checked once a process
    Rooms r;
    const size_t none = taken();
    Ptr a = 0, b = 0, d = 0;
    int e = 0;
    // (6 MiB, with a piece of 4 MiB in front and 16 of them behind)
    const auto makes = [&](Rooms &q, Ptr &p, const Owner who = &one){ return q.make(c, 0, who, 6*M, 4*M, 64*M, 16, p); };
    {
        double at[2];
        long took[2];
        bool fine = true;
        for(int k = 0; k < 2; k++){
            const double t0 = ms();
            fine = fine && !makes(r, a);
            calls = 0;
            const long before = calls;
            fine = fine && r.fit(c, 0, &one, a, stream) && r.of(a, &one).behind == 64*M && r.of(a, &one).own == 6*M;
            took[k] = calls-before;
            at[k] = ms()-t0;
            fine = fine && r.fit(c, 0, &one, a, stream) && calls == before+took[k] && r.letGo(c, a, &one, ended) == Let::Gone && nothing() && taken() == none && !r.held();
        }
        std::snprintf(t, sizeof t, "the first buffer made and checked in %.2f ms, the check %ld calls; the next in %.2f ms, its check %ld; nothing left of either", at[0], took[0], at[1], took[1]);
        check(fine && took[0] >= 6 && !took[1], t);
        check(!r.fit(c, 0, &one, a, stream), "a buffer that is gone does not fit");
    }

    // One buffer, then a second that shares its block, then one that wants a longer block
    const size_t own = 20*M+5;
    check(r.takes(c, 0, 0, 256*M, 16) == 16*M, "what the room takes beyond the buffer, told before");
    e = r.make(c, 0, &one, own, 16*M, 256*M, 16, a);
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
    { Rooms q; check(q.make(less, 0, &one, own, 0, 64*M, 16, a) == -1 && a == 77, "a call missing: not used"); }

    // The first buffer where something is refused, in making or checking it: none, then and later, but for want of memory asked again
    {
        int tries = 0, given = 0, later = 0, left = 0, kept = 0, short_ = 0;
        for(long k = 1; k < 80; k++){
            Rooms q;
            calls = 0;
            refuse = k;
            a = 77;
            e = makes(q, a);
            const bool ok = !e && q.fit(c, 0, &one, a, stream), hit = calls >= k;
            refuse = -1;
            if(!hit){ left += !ok || q.letGo(c, a, &one, ended) != Let::Gone; break; }
            tries++;
            given += ok || (e && a != 77);
            // (one of the two waits failed: what was queued may still run, and the buffer stays, nobody's)
            if(q.buffers()){ kept++; left += q.letGo(c, a, &one, ended) != Let::NotOurs || q.held() != 10*M || q.letGo(c, a, &q, ended) != Let::Gone; }
            left += !nothing() || taken() != none;
            short_ += e == 2;
            const long before = calls;
            Ptr x = 77;
            const int again = makes(q, x);
            later += e == 2 ? again != 0 || !q.fit(c, 0, &one, x, stream) : again != -1 || x != 77 || calls != before;
            if(!again) q.letGo(c, x, &one, ended);
        }
        std::snprintf(t, sizeof t, "the first buffer with each of its %d calls refused in turn: none to be used; later ones only after a want of memory (%d); nothing left but where a wait failed", tries, short_);
        check(!given && !later && kept == 2 && short_ == 2 && !left && tries >= 26, t);
        // No stream to check it on
        Rooms q;
        check(!makes(q, a) && !q.fit(c, 0, &one, a, nullptr) && !q.buffers() && nothing() && !makes(q, a) && q.fit(c, 0, &one, a, stream) && q.letGo(c, a, &one, ended) == Let::Gone, "no stream: none, nothing left, and the next one is checked");
        // Let go before it was checked, as by a caller that fails in between; and neither checked nor let go
        check(!makes(q, a) && q.letGo(c, a, &one, ended) == Let::Gone, "(a device that was checked)");
        Rooms w;
        check(!makes(w, a) && makes(w, b) == -1 && w.letGo(c, a, &one, []{ return false; }) == Let::Kept && makes(w, b) == -1 && w.letGo(c, a, &one, ended) == Let::Gone && !makes(w, a) && w.fit(c, 0, &one, a, stream) &&
              !makes(w, b) && w.letGo(c, a, &one, ended) == Let::Gone && w.letGo(c, b, &one, ended) == Let::Gone && nothing(), "let go before it was checked: gone, and the next one is made and checked");
        Rooms v;
        std::thread([&]{ if(setCurrent) setCurrent(context); e = makes(v, a); }).join();
        const long before = calls;
        b = 77;
        check(!e && makes(v, b) == -1 && makes(v, b, &two) == -1 && b == 77 && calls == before && v.buffers() == 1 && v.held() == 4*M, "neither checked nor let go, its thread gone: no other is made, without a call of the driver's");
        check(v.letGo(c, a, &one, ended) == Let::Gone && nothing(), "(let go here)");
    }
    if(n == 1){
        standin::wrong = true;
        standin::own = -1;
        Rooms q;
        const bool made0 = !makes(q, a), fits = q.fit(c, 0, &one, a, stream);
        standin::wrong = false;
        b = 77;
        check(made0 && !fits && !q.of(a, &one).own && !q.buffers() && !q.held() && nothing() && taken() == none && makes(q, b) == -1 && b == 77, "a buffer that is not apart from its room: not used, now and later; let go, and nothing held");
        for(const int which : {0, 1}){
            Rooms w;
            standin::onBlock = which;
            const bool made1 = !makes(w, a);
            standin::onBlock = -1;
            check(made1 && !w.fit(c, 0, &one, a, stream) && !w.buffers() && nothing() && makes(w, b) == -1, std::string("a buffer whose ") + (which ? "last" : "first") + " page alone is not apart from its room: not used, now and later");
        }
        // A stream whose work does not end
        standin::stuck = true;
        standin::copies = 0;
        {
            Rooms w;
            const bool ok = !makes(w, a) && w.fit(c, 0, &one, a, stream);
            const int copied = standin::copies;
            standin::stuck = false;
            check(!ok && !copied && w.buffers() == 1 && w.held() == 10*M && !w.of(a, &one).own && w.letGo(c, a, &one, ended) == Let::NotOurs && makes(w, b) == -1 && w.buffers() == 1 && taken() == none+10*M,
                  "a check whose work does not end: not used, for good; no copy asked for, and all its memory, its own too, stays and counts as held, nobody's");
            check(w.letGo(c, a, &w, ended) == Let::Gone && nothing(), "(let go here)");
        }
        // While the first one is checked: no other thread gets it, its block or one of its own, and its memory counts
        {
            Rooms w;
            standin::hold = true;
            standin::waiting = false;
            Ptr first = 0;
            std::atomic<bool> ok{false}, over{false};
            std::thread x([&]{ ok = !makes(w, first) && w.fit(c, 0, &one, first, stream); over = true; });
            while(!standin::waiting && !over) std::this_thread::yield();
            a = 77;
            const long before = calls;
            const bool alone = makes(w, a) == -1 && makes(w, a, &two) == -1 && a == 77 && calls == before && w.buffers() == 1 && !w.of(first, &two).own;
            bool asked = false;
            const bool kept = w.letGo(c, first, &one, [&]{ asked = true; return true; }) == Let::Kept && !asked && !w.fit(c, 0, &one, first, stream) && calls == before && w.buffers() == 1;
            const bool counts = w.held() == 4*M && taken() == none+10*M;
            standin::hold = false;
            x.join();
            check(alone && counts && ok && w.of(first, &one).own == 6*M && !makes(w, a, &two) && w.fit(c, 0, &two, a, stream) && w.held() == 4*M,
                  "while the first is checked nobody else gets a buffer, that one or its block, and its memory counts as held; then it is its caller's, and others are made");
            check(kept, "let go or asked for again while it is checked: kept, and no call of the driver's");
            check(w.letGo(c, first, &one, ended) == Let::Gone && w.letGo(c, a, &two, ended) == Let::Gone && nothing(), "(both let go)");
        }
        // What the check sets
        for(const size_t bytes : {2*M, 20*M}) for(const size_t front : {(size_t)0, 16*M}){
            Rooms w;
            standin::written.clear();
            const bool ok = !w.make(c, 0, &one, bytes, front, 256*M, 16, a) && w.fit(c, 0, &one, a, stream);
            std::map<Ptr, size_t> want{{a, 65536}, {a+bytes-65536, 65536}, {a+bytes, 16*M}};
            if(front) want[a-16*M] = 16*M;
            std::snprintf(t, sizeof t, "the check of a buffer of %zu MiB with %zu in front sets its first and last 64 KiB and a piece of the room on each side, and nothing else", bytes/M, front/M);
            check(ok && standin::written == want, t);
            w.letGo(c, a, &one, ended);
        }
        // A device that decompresses with a unit of its own
        for(const auto u : {standin::None, standin::Unknown, standin::There, standin::Refuses, standin::Unfit}){
            standin::unit = u;
            Rooms w;
            const bool ok = !w.make(c, 0, &one, 4*M, 4*M, 64*M, 16, a) && w.fit(c, 0, &one, a, stream);
            const char* const what = u == standin::None ? "no unit for decompression: used, its memory as ever" : u == standin::Unknown ? "a driver that does not know of such units: the same" :
                                     u == standin::There ? "a unit: used, its memory and the block made for it" : u == standin::Refuses ? "a unit, but the driver refuses such memory: not used" :
                                     "a unit that cannot use such memory: not used";
            if(u == standin::Refuses || u == standin::Unfit){ check(!ok && makes(w, a) == -1 && nothing(), what); continue; }
            const bool made1 = ok, alike = standin::alike(u == standin::There);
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
