// Work set aside after a timeout, per CUDA context, against a stand-in driver table (no GPU; every system): the
// library's contexts' table is the process's, so this runs in a process of its own (gpuSlotTest). Contexts A and B
// (and C, first seen later) are handles the stand-in makes current; its allocations are numbered, its frees logged with
// the context current, and a stream in its "busy" set answers CUDA_ERROR_NOT_READY.
//   C1 a slot set aside in A (its stream busy): context(A) fails with the lost-work text; context(B) returns B's, and a
//      context first seen now (C) is set up
//   C2 freesNow(B) true, freesNow(A) false; setAsideIn likewise
//   C3 freeOrKeep of a call that ends alone in B frees its buffers now; in A it keeps them in A's list for later
//   C4 releaseGpuBuffers frees B's idle slots' buffers and its list, with B current, and nothing of A's
//   C5 A's stream idle: releaseGpuBuffers frees A's too, with A current; the slot is back in use; context(A) returns
//   C6 a context found reset (its sentinel's ID gone) with a slot set aside: marked stale, its slot dead and not
//      counted, and the handle set up anew
//   C7 setupWithRoom in B, alone, beside A's set-aside slot: room is made (B's buffers freed) and the setup is done
//   C8 the out-of-memory error advises torch.cuda.empty_cache() only while no context has set-aside work that may still run,
//      which it asks of each context, as context() asks of its own (it gives back
//      every GPU's cache and would wait for that work)
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "gpu/cudaapi.h"
#include "gpu/gpucommon.h"

using namespace czcuda;

namespace {
int failures = 0, total = 0;
void check(const bool ok, const std::string &what){
    total++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if(!ok) failures++;
}
// The stand-in driver's state
CUcontext current = nullptr;
CUdeviceptr nextPtr = 0x100000;
std::map<CUdeviceptr, unsigned long long> ids;     // (an allocation's buffer ID; erased: the context was reset)
unsigned long long nextId = 1;
std::set<CUstream> busy;
struct Freed { uint64_t p; CUcontext ctx; bool host; };
std::vector<Freed> freed;
size_t freeBytes = (size_t)1 << 30;
const CUcontext A = (CUcontext)(uintptr_t)0xA000, B = (CUcontext)(uintptr_t)0xB000, C = (CUcontext)(uintptr_t)0xC000;

Api& table(){
    static Api t{};
    static bool made = false;
    if(made) return t;
    made = true;
    t.cuGetErrorString = +[](CUresult, const char** s) -> CUresult { *s = "a stand-in error"; return 0; };
    t.cuCtxGetCurrent = +[](CUcontext* c) -> CUresult { *c = current; return 0; };
    t.cuCtxSetCurrent = +[](CUcontext c) -> CUresult { current = c; return 0; };
    t.cuCtxGetDevice = +[](CUdevice* d) -> CUresult { *d = 0; return 0; };
    t.cuDeviceGetAttribute = +[](int* v, int what, CUdevice) -> CUresult {
        *v = what == 75 ? 8 : what == 76 ? 0 : what == 16 ? 108 : 0;
        return 0;
    };
    t.cuModuleLoadDataEx = +[](CUmodule* m, const void*, unsigned int, int*, void**) -> CUresult { *m = (CUmodule)(uintptr_t)0x7000; return 0; };
    t.cuModuleGetFunction = +[](CUfunction* f, CUmodule, const char*) -> CUresult { *f = (CUfunction)(uintptr_t)0x7100; return 0; };
    t.cuMemAlloc = +[](CUdeviceptr* p, size_t) -> CUresult {
        *p = nextPtr;
        nextPtr += 0x1000;
        ids[*p] = nextId++;
        return 0;
    };
    t.cuPointerGetAttribute = +[](void* out, int what, CUdeviceptr p) -> CUresult {
        if(what != 7) return 1;
        auto it = ids.find(p);
        if(it == ids.end()) return 1;
        *static_cast<unsigned long long*>(out) = it->second;
        return 0;
    };
    t.cuMemFree = +[](CUdeviceptr p) -> CUresult { freed.push_back({(uint64_t)p, current, false}); ids.erase(p); return 0; };
    t.cuMemFreeHost = +[](void* p) -> CUresult { freed.push_back({(uint64_t)(uintptr_t)p, current, true}); return 0; };
    t.cuMemGetInfo = +[](size_t* f, size_t* tot) -> CUresult { *f = freeBytes; *tot = (size_t)80 << 30; return 0; };
    t.cuStreamQuery = +[](CUstream s) -> CUresult { return busy.count(s) ? 600 : 0; };
    return t;
}
bool wasFreed(const uint64_t p, const CUcontext in){
    for(const Freed &f : freed) if(f.p == p && f.ctx == in) return true;
    return false;
}
bool freedAny(const uint64_t p){
    for(const Freed &f : freed) if(f.p == p) return true;
    return false;
}
// A slot of c with a GPU buffer and a pinned one, idle
Slot& idleSlot(Ctx &c){
    Slot &s = takeSlot(c);
    CUdeviceptr d = 0;
    table().cuMemAlloc(&d, 1 << 20);
    s.dec = d;
    s.decBytes = 1 << 20;
    s.host = reinterpret_cast<uint8_t*>((uintptr_t)(0x5000000 + nextPtr));
    s.hostBytes = 1 << 20;
    std::lock_guard<std::mutex> g(c.m);
    s.busy = false;
    return s;
}
std::string thrown(const Api* a, const CUcontext c, Ctx** got = nullptr){
    current = c;
    try{
        Ctx &x = context(a, c);
        if(got) *got = &x;
    }
    catch(const std::exception &e){ return e.what(); }
    return "";
}
}  // namespace

int main(){
    const Api* a = &table();
    const std::string lost = gpuText(lostWorkText());
    Ctx* pa = nullptr;
    Ctx* pb = nullptr;
    if(!thrown(a, A, &pa).empty() || !thrown(a, B, &pb).empty() || !pa || !pb || pa == pb){
        std::printf("FAIL  the stand-in contexts could not be set up\n");
        return 1;
    }
    Ctx &ca = *pa, &cb = *pb;
    // (A: a slot set aside, its stream busy, with buffers; an idle slot with buffers; a buffer kept for later)
    Slot &lostSlot = takeSlot(ca);
    lostSlot.stream = (CUstream)(uintptr_t)0x51;
    busy.insert(lostSlot.stream);
    {
        CUdeviceptr d = 0;
        table().cuMemAlloc(&d, 1 << 20);
        lostSlot.dec = d;
        lostSlot.decBytes = 1 << 20;
    }
    Slot &idleA = idleSlot(ca);
    {
        std::lock_guard<std::mutex> g(ca.m);
        setAside(a, ca, lostSlot);
        ca.laterDev.push_back(0xA1A1);
    }
    // (B: an idle slot with buffers, and a buffer kept for later)
    Slot &idleB = idleSlot(cb);
    {
        std::lock_guard<std::mutex> g(cb.m);
        cb.laterDev.push_back(0xB1B1);
    }
    const uint64_t idleADec = idleA.dec, idleBDec = idleB.dec, idleBHost = (uint64_t)(uintptr_t)idleB.host, lostDec = lostSlot.dec;

    // C1
    {
        const std::string ea = thrown(a, A), eb = thrown(a, B);
        Ctx* pc = nullptr;
        const std::string ec = thrown(a, C, &pc);
        check(ea == lost, "C1 a call in A, whose slot is set aside, fails with the lost-work text: \""+ea.substr(0, 70)+"\"");
        check(eb.empty() && ec.empty() && pc && pc != &ca && pc != &cb,
              "C1 a call in B goes on, and a context first seen now (C) is set up: \""+eb.substr(0, 60)+"\" \""+ec.substr(0, 60)+"\"");
    }
    // C2
    check(freesNow(a, cb) && !freesNow(a, ca) && setAsideIn(ca) && !setAsideIn(cb),
          "C2 freesNow and setAsideIn are per context: B frees now, A does not");
    // C3
    {
        freed.clear();
        current = B;
        std::vector<uint64_t> dev{0xB2B2}, host{0xB3B3};
        {
            CtxCall self;
            self.enter(cb);
            freeOrKeep(a, cb, dev, host);
        }
        const bool inB = wasFreed(0xB2B2, B) && wasFreed(0xB3B3, B) && wasFreed(0xB1B1, B) && dev.empty() && cb.laterDev.empty();
        current = A;
        std::vector<uint64_t> dev2{0xA2A2}, host2;
        {
            CtxCall self;
            self.enter(ca);
            freeOrKeep(a, ca, dev2, host2);
        }
        const bool keptA = !freedAny(0xA2A2) && std::count(ca.laterDev.begin(), ca.laterDev.end(), (uint64_t)0xA2A2) == 1;
        check(inB && keptA, "C3 a call that ends alone in B frees its buffers now (and B's kept ones), with B current; one in A keeps them for "
              "later ("+std::to_string(freed.size())+" frees)");
    }
    // C4
    {
        freed.clear();
        {
            std::lock_guard<std::mutex> g(cb.m);
            cb.laterDev.push_back(0xB4B4);
        }
        current = nullptr;
        releaseGpuBuffers(a);
        const bool bFreed = wasFreed(idleBDec, B) && wasFreed(idleBHost, B) && wasFreed(0xB4B4, B) && !idleB.dec && cb.laterDev.empty();
        const bool aKept = !freedAny(idleADec) && !freedAny(lostDec) && !freedAny(0xA2A2) && !freedAny(0xA1A1) && idleA.dec == idleADec &&
                           lostSlot.dec == lostDec && ca.laterDev.size() == 2 && lostSlot.lost;
        check(bFreed && aKept, "C4 releaseGpuBuffers frees B's buffers, with B current, and leaves A's as they are ("+std::to_string(freed.size())+
              " frees)");
    }
    // C7 (before A's work ends)
    {
        freed.clear();
        current = B;
        Slot &own = takeSlot(cb);
        CUdeviceptr d = 0;
        table().cuMemAlloc(&d, 1 << 20);
        own.dec = d;
        own.decBytes = 1 << 20;
        Slot &idle2 = idleSlot(cb);
        const uint64_t ownDec = own.dec, idle2Dec = idle2.dec;
        int tries = 0;
        bool freedIdle = false, noMemory = false;
        std::vector<uint64_t> dev, host;
        RoomTurn turn(a);
        std::string err;
        {
            CtxCall self;
            self.enter(cb);
            try{
                setupWithRoom(a, cb, [&](){ if(tries++ == 0) throw NoGpuMemory(0, 0, true); },
                              [&](std::vector<uint64_t> &d2){ dropDevice(own, d2); }, turn, 2, "read", false, dev, host, freedIdle, noMemory);
            }
            catch(const std::exception &e){ err = e.what(); }
        }
        check(err.empty() && tries == 2 && freedIdle && !noMemory && wasFreed(ownDec, B) && wasFreed(idle2Dec, B),
              "C7 a setup short of GPU memory in B, alone, beside A's set-aside slot: B's own and idle buffers freed, the setup done ("+
              (err.empty() ? std::to_string(tries)+" tries" : err.substr(0, 80))+")");
        std::lock_guard<std::mutex> g(cb.m);
        own.busy = false;
    }
    // C8
    {
        const NoGpuMemory e(64 << 20, 10 << 20);
        // (a call in B beside A's set-aside work; a call in A itself)
        const std::string beside = noMemoryText(a, &cb, "read", e, false, true, false);
        const std::string own = noMemoryText(a, &ca, "read", e, false, true, false);
        // (A's work ended: nothing asks A meanwhile, the error's advice itself finds it ended)
        busy.erase(lostSlot.stream);
        const std::string after = noMemoryText(a, &cb, "read", e, false, true, false);
        const bool backInUse = !lostSlot.lost && ca.lostCount.load() == 0;
        busy.insert(lostSlot.stream);
        {
            std::lock_guard<std::mutex> g(ca.m);
            lostSlot.busy = true;
            setAside(a, ca, lostSlot);
        }
        check(own.find("; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there waits for it)") !=
              std::string::npos && own.find("empty_cache") == std::string::npos && own.find("free_all_blocks") == std::string::npos &&
              own.find("another") == std::string::npos,
              "C8 a call in the context whose set-aside work may still run is advised no free (every free there waits for that work)");
        check(beside.find("torch.cuda.empty_cache() or") == std::string::npos &&
              beside.find("cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back (PyTorch's cache cannot be "
                          "given back while another CUDA context's work is stuck: torch.cuda.empty_cache() would wait for it)") != std::string::npos &&
              after.find("memory cached by PyTorch or CuPy counts as used until torch.cuda.empty_cache() or "
                         "cupy.get_default_memory_pool().free_all_blocks() gives it back") != std::string::npos && backInUse,
              "C8 the out-of-memory error leaves torch.cuda.empty_cache() out while a context has set-aside work, and gives it once that work "
              "has ended, asking the context itself");
    }
    // C5
    {
        freed.clear();
        busy.erase(lostSlot.stream);
        current = nullptr;
        releaseGpuBuffers(a);
        const bool aFreed = wasFreed(idleADec, A) && wasFreed(lostDec, A) && wasFreed(0xA1A1, A) && wasFreed(0xA2A2, A) && ca.laterDev.empty();
        const bool back = !lostSlot.lost && !lostSlot.dead && ca.lostCount.load() == 0;
        const std::string ea = thrown(a, A);
        check(aFreed && back && ea.empty(), "C5 once A's work has ended, releaseGpuBuffers frees A's buffers with A current, the slot is back in use "
              "and calls in A go on ("+std::to_string(freed.size())+" frees"+(ea.empty() ? "" : ", "+ea.substr(0, 60))+")");
    }
    // C6
    {
        Slot &s = takeSlot(ca);
        s.stream = (CUstream)(uintptr_t)0x52;
        busy.insert(s.stream);
        {
            std::lock_guard<std::mutex> g(ca.m);
            setAside(a, ca, s);
        }
        const bool counted = ca.lostCount.load() == 1;
        ids.erase(ca.sentinel);   // (the context was reset: its sentinel's buffer is gone)
        // (its set-aside slot no longer counts for the advice, before any call looks at it)
        const std::string advice = noMemoryText(a, &cb, "read", NoGpuMemory(64 << 20, 10 << 20), false, true, false);
        check(advice.find("torch.cuda.empty_cache() or") != std::string::npos,
              "C6 a context found reset (or destroyed) with a slot set aside does not count for the out-of-memory advice");
        Ctx* fresh = nullptr;
        const std::string e = thrown(a, A, &fresh);
        check(counted && e.empty() && fresh && fresh != &ca && ca.stale && s.dead && !s.lost && ca.lostCount.load() == 0,
              "C6 a context found reset with a slot set aside: marked stale, its slot dead and not counted, the handle set up anew"+
              (e.empty() ? std::string() : ": "+e.substr(0, 60)));
    }
    std::printf("%d of %d slot checks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
