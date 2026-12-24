// Refused GPU allocations (included by tests/gpulosttest.cpp, after its helpers; Linux, an NVIDIA GPU): the driver
// table's cuMemAlloc made to refuse (CUDA_ERROR_OUT_OF_MEMORY) on the thread under test while cuMemGetInfo goes on
// reporting the driver's figure, as a driver may when its free figure says yes and the allocation says no. The sibling
// library cpp-tiff found such a refusal retried by its write without limit, its own buffers freed each time; every
// way back into cpp-zarr's ladders (gpureadzarr.cpp's again, gpuwritezarr.cpp's beginPart and slabs) must be bounded.
// Each case a process of its own (gpuLostTest --refuse <case> <dir>), in a context X made with cuCtxCreate, warmed up by
// a read and a zstd write of a small array (nvCOMP started there) and gpuReleaseBuffers(): the slots cold before each
// hooked call (else nothing is reserved). CPPZARR_GDS=0, the part settings and CPPZARR_GPU_TIMEOUT unset. A
// reservation: the allocations of the thread between two of its free-memory queries (each begins with checkGpuMemory's
// query, and each refusal is followed by one, NoGpuMemory's figure). Every hooked call on a thread of its own: one not
// back within 60 s is a loop (its counts and threads' stacks printed, the process ends 1); within 20 s, at most 40
// refusals and 200 queries, the first plan's refused size at most 6 times (a plan is tried at most 3 times a descent, 4
// with one retry after later frees, and there is at most one descent more than the call's waits, which are at most one a
// part: two descents where, as here, the first part never gets its buffers) and no more than one rise in the refused
// sizes after it (two descents) are the bar. The plan is told by a read's first refusal and a write's second (planAt: a
// write's first try is not tight, and makes its first growing buffer of at least 1 MiB); not for writes through host
// memory (the slabs, and zstd writes without nvCOMP), whose every refusal is of the slabs' table, of one size. After
// each: the context's counts back to 0 (under way, waiting, the gate, set aside), its turn free, no slot busy; an error is
// the sized one ("MiB more needed"), with no "its work may still" and no give-back words; the same call with the hook
// off is right; unmarked, after gpuReleaseBuffers() the free memory as before (2 MiB). Run them alone on their GPU: the
// free memory is the device's, and when it moves by more than 2 MiB in 0.3 s before a case, with nothing of the case's
// running, that case's free-memory checks are skipped and said so ("note"); A3, A4 and W3 need 2.25 GiB free, and are
// skipped and said so with less.
// A read that finds no GPU memory is decompressed on the CPU (the limit). A1, A7, A8, B1, B2, C1, C4, C5 and C8 run twice for it: with
// CPPZARR_GPU_LIMIT=0, which keeps reads off that way, with the errors told below; and with it on, where the same read, as often refused and
// waiting as long, is right in place of its error: every part that the kernels place lies in the host's memory by the driver's word, and no
// allocation was granted (C4, C5: the 2 parts before the last wait from GPU memory, the 4 after it from the host's; C8: told so little that it is short of
// its buffers and the start together, right there, nvCOMP not started, and then its ten runs)
//   A1 a read of 512^3 uint16, 64 uncompressed 128^3 chunks, every reservation's first allocation refused: the sized
//      error "for its smallest part" (6 refusals: 16, 16, 8, 4, 2, 1 chunks)
//   A2 the same lent no room (a GpuZarrScratch, keep false, no block): the sized error with the lending words
//   A3 lent a block of what it needed (measured unhooked): right, nothing allocated on the thread
//   A4 lent a third of that: right, cut into the block, the block used
//   A5, A6 the first 1 and 3 reservations refused: right (the same plan once more; then cut parts)
//   A7 a zstd read of 256^3 (8 chunks), nvCOMP's (or on the host without it): the sized error, at most 12 refusals
//   A8, A8k X marked "cannot tell" (each a process: a marked context frees nothing): the sized error with the marked
//      words and no free advised (no scratch; lent no room)
//   A9 X marked after a read of the first 4 chunks: right, in parts cut to what the slots kept, the slots not grown
//   W1 a zstd write of 256^3 (8 chunks of 128^3): the sized error "for its smallest part"; with nvCOMP and 1 GiB free,
//      each tight try refused at no less than half the size of the one before (8, 4, 2, 1 chunks: cut by halves, as the
//      free figure says yes; through the commit before this test, 8, 3, 1)
//   W2 the same lent no room (the setting of the sibling library's bug): the sized error with the lending words
//   W3 lent a block of what it needed: right, nothing allocated on the thread
//   W4 the first 1, then 3 reservations refused: right both times
//   W5, W5k X marked: the sized error with the marked words, no free advised (no scratch; lent no room)
//   W6 W1 through host memory (CPPZARR_GPU_WRITE_HOST=1, the slabs): the sized error; the first 1 and 4 refused: right;
//      W6m marked: the sized error with the marked words
//   W7 a write of one 320^3 chunk (a part that cannot be cut): the sized error
//   W8 a zstd write of 512^3, the first reservation let through, every later one refused: right or the sized error
//   B1 the scene of the sibling library's symptom: A1's read beside a read held under way for 5 s (its stream behind a
//      spinning kernel) waits for its turn, the gate up; a third read started then waits at the gate: the held read
//      and the third right, the hooked read's sized error after the held read's end, the third back within 10 s of
//      the hooked read's end. B2 the same with CPPZARR_GPU_TIMEOUT=0
//   C1 another call coming and going in X at every try (X's count of calls under way raised by the test before the
//      call, lowered at each refusal and raised again at the query after the read's frees: the frees then find another
//      call under way at the next try, none in again), CPPZARR_GPU_TIMEOUT=3: the read tries its first plan at most 3
//      times, then cuts it, and fails with the sized error once its turn wait gives up (before this change the first plan
//      was tried again at every such change, 30 here, the test's limit of them); at least 3 changes made (else the
//      choreography did not run); the count put back on every path
//   C2 C1 for W1's write: its first tight plan tried once (a same-plan retry beside other calls would try it again
//      at each change), at least 3 changes made; without nvCOMP the write goes through host memory and its plan is not
//      counted
//   C3 a read of one 128^3 chunk (a part that cannot be cut), its first 3 reservations refused, the other call coming and
//      going twice: at the third try the part fits once the other has ended, but its one same-plan retry was spent at the
//      second: the read waits for its turn (alone: at once) and reads right there (with the change before this test,
//      which spent the retry and did not wait, it failed with the sized error, its free figure above its need)
//   How often and how long a call waits for its turn (CallWaits, RoomTurn's mayWait), CPPZARR_GPU_TIMEOUT=3: another call
//   under way in X (X's count raised by the test), let go some time into a wait and back once the part that waited is
//   queued. The read (skipped without nvCOMP): 6 arrays of one zstd chunk each, 96^3 to 176^3, a part each, which cannot
//   be cut and needs bigger buffers than any before it
//   C4 every allocation from the third part on refused, the other call never let go: one wait, the sized error after 3 s
//   C5 the second part refused until its wait is granted, 2 s into it, then every part: two waits, 3 s in all (a limit for
//      each wait would give 5), the sized error with the words on other calls
//   C6 every part from the second on refused until its wait is granted, 50 ms into it: right, a wait each, never two at
//      one part
//   C6b every second reservation refused, the other call coming and going as in C1: right or the sized error, no more
//      waits than parts
//   C7 a write of four 128^3 chunks, a part each, the last one half covered (its old contents are read, and its buffers must
//      grow): the first part refused until its wait is granted, 2 s into it, and the last one for good: as C5
//   C8 the free memory falls between two of a call's questions, taken by another call: a first zstd read, and a first lz4 write,
//      of one chunk beside another call under way (let go 50 ms into a wait), told that its buffers fit and not nvCOMP's
//      start beside them, but at one question, each in turn, that 1 MiB is free: right each time, with at most one wait, and
//      waiting at least once (with the ladders before this test, a call told so at its second question of the two that
//      tell the start's want from the buffers' passed over both the wait and the CPU, and failed with the sized error)
//   C9 a first zstd read and a first lz4 write short of memory beside another call: refused until that call was let go 50 ms
//      into the wait, then nvCOMP's start fails (status 1000, twice) with another call under way again, and the CPU
//      route's bigger buffers are refused until a second wait lets that one go: right, 2 waits, but 1 for the write, whose
//      data has no gaps and needs no GPU memory there. C9g the write alone, of data with gaps, which needs its slabs: right,
//      2 waits (where a call could not wait again at the part it had waited at, it failed with the sized error). In a process
//      of its own: a start that failed in a context is not tried there again
//   C10 a zstd read and an lz4 write lent no room whose start fails (status 1000, twice): right, and what each reports as
//      needed is the CPU route's, no more than the next call's, which starts on it
//   D2 A1 and W1 with each reservation's second allocation refused: right or the sized error, no memory lost; the
//      write's refused sizes are of different buffers (its second to be made, which changes as parts are cut and kept
//      buffers come to fit), not of plans: no plan or rise counted for it, the time, refusal and query limits as for all
//   (D1, run by name only: 100 reads and 100 writes, each allocation refused with chance 0.3, a third with a scratch
//   lent no room; then 30 in a marked process: every call back within 20 s, right or a GPU error that is not "its work
//   may still", the context sane after each)
#include <set>
#include <sys/prctl.h>

namespace {
struct Refuser {
    CUresult (*realAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*realInfo)(size_t*, size_t*) = nullptr;
    std::atomic<bool> on{false};
    std::thread::id thread;
    int nth = 1;
    long skip = 0, every = 1, left = -1;
    double chance = 0;
    long infos = 0, allocs = 0, reservations = 0, refused = 0;
    int inThis = 0;
    bool refusedThis = false;
    std::vector<size_t> refusedBytes;
    std::function<void(int)> onEvent;   // 0: a refusal; 1: a query (C1)
    std::function<bool()> decide;       // (C4 to C7: whether to refuse, in place of the counts above)
    std::function<size_t(long, size_t)> answer;   // (C8: the free memory told at the n-th query, given the real one)
};
Refuser R;
CUresult hookInfo(size_t* f, size_t* t){
    const CUresult r = R.realInfo(f, t);
    if(R.on.load() && std::this_thread::get_id() == R.thread){
        R.infos++;
        R.inThis = 0;
        R.refusedThis = false;
        if(R.onEvent) R.onEvent(1);
        if(R.answer) *f = R.answer(R.infos, *f);
    }
    return r;
}
CUresult hookAlloc(CUdeviceptr* p, size_t n){
    if(R.on.load() && std::this_thread::get_id() == R.thread){
        R.allocs++;
        if(R.inThis++ == 0) R.reservations++;
        const long i = R.reservations-R.skip;
        const bool pick = R.decide ? !R.refusedThis && R.decide() : R.chance > 0 ? drand48() < R.chance : i >= 1 && (i-1) % R.every == 0 && R.inThis == R.nth && !R.refusedThis;
        if(pick && R.left != 0){
            R.refusedThis = true;
            R.refused++;
            if(R.left > 0) R.left--;
            R.refusedBytes.push_back(n);
            if(R.onEvent) R.onEvent(0);
            return 2;
        }
    }
    return R.realAlloc(p, n);
}
void installRefuser(){
    Api* t = const_cast<Api*>(A);
    R.realAlloc = t->cuMemAlloc;
    R.realInfo = t->cuMemGetInfo;
    t->cuMemAlloc = &hookAlloc;
    t->cuMemGetInfo = &hookInfo;
}
// (nvCOMP's functions that start a codec, failing as a start short of memory does)
std::function<void()> onStart;
template<class... T> int failStart(T...){
    if(onStart) onStart();
    return 1000;
}
struct HookSpec { int nth = 1; long skip = 0, every = 1, left = -1; double chance = 0; };
// (armed on the calling thread)
void armHere(const HookSpec &h){
    R.on = false;
    R.nth = h.nth; R.skip = h.skip; R.every = h.every; R.left = h.left; R.chance = h.chance;
    R.infos = R.allocs = R.reservations = R.refused = 0;
    R.inThis = 0;
    R.refusedThis = false;
    R.refusedBytes.clear();
    R.thread = std::this_thread::get_id();
    R.on = true;
}
std::string sizesMiB(const std::vector<size_t> &v){
    std::string t;
    for(const size_t b : v){
        char s[32];
        if(b < ((size_t)1 << 20)) std::snprintf(s, sizeof s, "%zuB", b);
        else std::snprintf(s, sizeof s, "%.1f", (double)b/1048576.0);
        t += (t.empty() ? "" : " ")+std::string(s);
    }
    return t;
}
std::string counts(){
    return "refused "+std::to_string(R.refused)+", reservations "+std::to_string(R.reservations)+", allocations "+std::to_string(R.allocs)+
           ", queries "+std::to_string(R.infos)+"; refused MiB: "+sizesMiB(R.refusedBytes);
}
// A hooked call: f on a thread of its own, the hook armed there; 60 s to return, else a loop: its counts and the
// threads' stacks (gdb, if there), and the process ends 1
struct Run { uint8_t r = 1; std::string err; double secs = 0; long refused = 0, infos = 0, allocs = 0; std::vector<size_t> sizes; };
Run hooked(const std::string &tag, const HookSpec &h, const std::function<uint8_t(std::string&)> &f){
    Run o;
    std::atomic<bool> done{false};
    const auto t0 = std::chrono::steady_clock::now();
    std::thread t([&](){
        armHere(h);
        o.r = f(o.err);
        R.on = false;
        o.secs = since(t0);
        done = true;
    });
    while(!done.load() && since(t0) < 60) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if(!done.load()){
        std::printf("FAIL  %s: not back within 60 s, a loop: %s\n", tag.c_str(), counts().c_str());
        std::fflush(stdout);
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
        const std::string cmd = "command -v gdb > /dev/null && timeout 60 gdb -p "+std::to_string(getpid())+
                                " -batch -ex 'thread apply all bt' 2>&1 | grep -E '^Thread|^#' | head -300";
        if(std::system(cmd.c_str())){}
        std::fflush(stdout);
        _exit(1);
    }
    t.join();
    o.refused = R.refused; o.infos = R.infos; o.allocs = R.allocs; o.sizes = R.refusedBytes;
    return o;
}
// The refusal that tells a call's plan: a read's first; a write's second (its first try is not tight, and its first
// buffer that must grow, a few KiB of tables, is made of at least 1 MiB then; every tight try refuses a buffer of the
// exact size its part's chunks need)
size_t planAt(const bool write){ return write ? 1 : 0; }
// How many times the plan of the call's first try (a write's: first tight try) was refused, and how often the refused
// sizes rose after it
void planCounts(const Run &o, const size_t from, long &seen, long &rises){
    seen = rises = 0;
    for(size_t i = from; i < o.sizes.size(); i++){
        if(o.sizes[i] == o.sizes[from]) seen++;
        if(i > from && o.sizes[i] > o.sizes[i-1]) rises++;
    }
}
// The bar every hooked call meets (slabs: the first buffer refused every time is the slabs' table, of one size)
bool bar(const Run &o, const double within = 20, const bool samePlan = true, const bool write = false){
    long seen = 0, rises = 0;
    planCounts(o, planAt(write), seen, rises);
    return o.secs <= within && o.refused <= 40 && o.infos <= 200 && (!samePlan || (seen <= 6 && rises <= 1));
}
std::string runText(const Run &o){
    char b[96];
    std::snprintf(b, sizeof b, "%.2f s, ", o.secs);
    return b+std::string("refused ")+std::to_string(o.refused)+" ("+sizesMiB(o.sizes)+" MiB), queries "+std::to_string(o.infos)+
           ", allocations "+std::to_string(o.allocs);
}
// X's state after a call: nothing under way, waiting or holding the gate, nothing set aside, its turn free, no slot busy
bool sane(std::string &why){
    A->cuCtxSetCurrent(SX);
    Ctx &cx = context(A, SX);
    const bool turnFree = cx.roomTurn.try_lock();
    if(turnFree) cx.roomTurn.unlock();
    bool busy = false;
    {
        std::lock_guard<std::mutex> g(cx.m);
        for(auto &s : cx.slots) busy = busy || s->busy;
        for(auto &s : cx.writeSlots) busy = busy || s->busy;
    }
    const bool ok = !cx.inFlight.load() && !cx.waiting.load() && !cx.roomWanted.load() && !cx.lostCount.load() && turnFree && !busy &&
                    !A->setAsideSlots.load();
    if(!ok) why = "under way "+std::to_string(cx.inFlight.load())+", waiting "+std::to_string(cx.waiting.load())+", gate "+
                  std::to_string(cx.roomWanted.load())+", set aside "+std::to_string(cx.lostCount.load())+"/"+std::to_string(A->setAsideSlots.load())+
                  ", turn free "+std::to_string(turnFree)+", a slot busy "+std::to_string(busy);
    return ok;
}
bool sizedError(const Run &o, const char* what){
    return o.r && o.err.rfind(std::string("GPU: Not enough GPU memory for this ")+what+" (", 0) == 0 && o.err.find("MiB more needed") != std::string::npos &&
           o.err.find("its work may still") == std::string::npos && !anyWords(o.err);
}
bool noFreeAdvised(const std::string &e){
    for(const char* w : {"empty_cache", "free_all_blocks", "clear gpuArrays", "ask that allocator again"}) if(e.find(w) != std::string::npos) return false;
    return true;
}
const std::string lendWords = "ask that allocator again";
// A read of [0, end) of path into out (X's memory) on stream st, with scratch sc (null: none)
uint8_t rdx(const std::string &path, const std::vector<uint64_t> &end, const CUdeviceptr out, const CUstream st, GpuZarrScratch* sc, std::string &err){
    zarr Z(path);
    const std::vector<uint64_t> zero{0, 0, 0};
    Z.set_chunkInfo(zero, end);
    std::vector<GpuRegion> regions{{&Z, zero, end, (void*)(uintptr_t)out}};
    return gpuReadZarr(regions, false, st, 4, err, false, sc);
}
// A write of data (sh, F order, X's memory) to a new array at path of chunks ch and codec cname, with scratch sc (null: none)
uint8_t wrx(const std::string &path, const std::vector<uint64_t> &sh, const std::vector<uint64_t> &ch, const CUdeviceptr data, GpuZarrScratch* sc,
            std::string &err, const char* cname = "zstd", const uint64_t gap = 0){
    // (gap: the elements between two lines of the data)
    std::error_code ec;
    fs::remove_all(path, ec);
    try{
        zarr Zw(path, ch, 0, 1, cname, "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        zarr Z(path);
        const std::vector<uint64_t> zero{0, 0, 0};
        Z.set_chunkInfo(zero, sh);
        const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)data, zero, sh, sh, {1, sh[0]+gap, (sh[0]+gap)*sh[1]}, 16, false, false, true, nullptr, sc);
        err = Z.get_errString();
        return r;
    }
    catch(const std::string &e){ err = e; return 1; }
}

// (how many waits for a turn X's calls made, by the library's own count)
long turnWaitsOf(Ctx &cx){ return (long)cx.turnWaits.load(); }

// Another call under way in X that comes and goes (C4 to C7): up at first; where a wait for the turn has lasted delay
// seconds (never: below 0), let go, at most grants times, and back once the hooked call has queued the part that waited.
// (A wait is told by the gate, which every one raises (roomWanted), let down once the part has its buffers: Ctx's waiting
// counts only the calls without their turn, and a call that waits again has it. Two waits at one part with the gate up
// between them are told apart by the library's own count.)
struct Comer {
    Ctx &c;
    const double delay;
    const int grants;
    const bool perWait;
    std::mutex m;
    bool up = false;
    std::atomic<bool> granted{false}, stop{false};
    std::atomic<int> queued{0};          // (the parts the hooked call has queued)
    int given = 0;
    std::vector<int> waitedAt;           // (the parts queued as each wait began)
    std::thread t;
    Comer(Ctx &cx, const double d, const int g, const bool each = false) : c(cx), delay(d), grants(g), perWait(each) {
        set(true);
        t = std::thread([this](){
            bool in = false;
            long seen = -1, had = -2;
            auto t0 = std::chrono::steady_clock::now();
            while(!stop){
                if(c.roomWanted.load() > 0){
                    const long w = turnWaitsOf(c);
                    if(!in || w != seen){ in = true; seen = w; t0 = std::chrono::steady_clock::now(); waitedAt.push_back(queued.load()); }
                    // (perWait: one a wait, none more to a call that keeps its turn)
                    if(delay >= 0 && since(t0) >= delay && !granted.load() && given < grants && !(perWait && w == had)){ given++; had = w; granted = true; set(false); }
                }
                else in = false;
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
    }
    void set(const bool on){
        std::lock_guard<std::mutex> g(m);
        if(on != up){ c.inFlight += on ? 1 : -1; up = on; }
    }
    void part(){ queued++; if(granted.exchange(false)) set(true); }
    void end(){ stop = true; if(t.joinable()) t.join(); set(false); }
    ~Comer(){ end(); }
};
// A write under CPPZARR_GPU_STRICT=1: where the memory for its smallest part is refused it fails, and does not go through host
// memory. Without nvCOMP, whose error would come first, it is sent to its slabs, where it would go by itself
struct Strict {
    const bool slabs;
    explicit Strict(const bool nv) : slabs(!nv && !std::getenv("CPPZARR_GPU_WRITE_HOST")) {
        setenv("CPPZARR_GPU_STRICT", "1", 1);
        if(slabs) setenv("CPPZARR_GPU_WRITE_HOST", "1", 1);
    }
    ~Strict(){
        unsetenv("CPPZARR_GPU_STRICT");
        if(slabs) unsetenv("CPPZARR_GPU_WRITE_HOST");
    }
};
int refuseCase(const std::string &name, const std::string &dir){
    unsetenv("CPPZARR_GPU_STRICT");
    unsetenv("CPPZARR_GPU_TIMEOUT");
    unsetenv("CPPZARR_GPU_PART_MB");
    unsetenv("CPPZARR_GPU_PART_MAX_MB");
    unsetenv("CPPZARR_GPU_WRITE_PART_MB");
    unsetenv("CPPZARR_GPU_WRITE_HOST");
    setenv("CPPZARR_GDS", "0", 1);
    const std::string tag = name+(limitOn() ? "" : " (limit off)");
    if(!fs::exists(startPath(dir, "none")+"/.zarray") && !makeStartArrays(dir)){ std::printf("FAIL  %s: the arrays could not be written\n", tag.c_str()); return 1; }
    CUdevice dev = 0;
    ckd(A->cuDeviceGet(&dev, 0), "cuDeviceGet");
    ckd(A->cuDevicePrimaryCtxRetain(&P, dev), "cuDevicePrimaryCtxRetain");
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    auto create = lib ? (CUresult (*)(CUcontext*, unsigned, CUdevice))dlsym(lib, "cuCtxCreate_v2") : nullptr;
    if(!create){ std::printf("FAIL  %s: no cuCtxCreate_v2\n", tag.c_str()); return 1; }
    ckd(create(&SX, 0, dev), "cuCtxCreate");
    installRefuser();
    const std::vector<uint16_t> vBig = valuesOf(sBig), vSmall = valuesOf(sSmall), vNone = valuesOf(sNone), vOne = valuesOf(sOne);
    const uint64_t bBig = vBig.size()*2, bSmall = vSmall.size()*2, bNone = vNone.size()*2, bOne = vOne.size()*2;
    CUdeviceptr out = 0, outS = 0, outS2 = 0, outN = 0, src = 0, srcS = 0, srcN = 0, srcOne = 0;
    for(auto pb : {std::make_pair(&out, bBig), std::make_pair(&outS, bSmall), std::make_pair(&outS2, bSmall), std::make_pair(&outN, bNone),
                   std::make_pair(&src, bBig), std::make_pair(&srcS, bSmall), std::make_pair(&srcN, bNone), std::make_pair(&srcOne, bOne)})
        ckd(R.realAlloc(pb.first, pb.second), "cuMemAlloc");
    toDevice(SX, src, vBig.data(), bBig);
    toDevice(SX, srcS, vSmall.data(), bSmall);
    toDevice(SX, srcN, vNone.data(), bNone);
    toDevice(SX, srcOne, vOne.data(), bOne);
    ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
    std::string err;
    const std::string pNone = startPath(dir, "none"), pZstd = startPath(dir, "zstd"), pSmall = startPath(dir, "small");
    const std::string wp = dir+"/rf_"+name+".zarr", ws = dir+"/rf_"+name+"_s.zarr";
    // warm-up: the context, its slots' streams, nvCOMP's start (a read and a zstd write); then the slots cold. C8 to C10 are
    // about that start: their warm-up reads and writes uncompressed arrays, and leaves nvCOMP not started
    if(name == "C8" || name == "C9" || name == "C9g" || name == "C10"){
        std::string v, w;
        gpuZarrNvcompVersion(v, w);   // (loaded, not started)
        uint8_t r = rdx(pNone, sNone, outN, nullptr, nullptr, err);
        A->cuCtxSetCurrent(SX);
        if(r || !holdsX(outN, vNone)){ check(false, tag+": the warm-up read failed: "+err.substr(0, 160)); return 1; }
        r = wrx(ws, sNone, {128, 128, 128}, srcN, nullptr, err, "none");
        A->cuCtxSetCurrent(SX);
        if(r || !cpuReadsAs(ws, sNone, vNone)){ check(false, tag+": the warm-up write failed: "+err.substr(0, 160)); return 1; }
        gpuReleaseBuffers();
    }
    else{
        uint8_t r = rdx(pSmall, sSmall, outS, nullptr, nullptr, err);
        A->cuCtxSetCurrent(SX);
        if(r || !holdsX(outS, vSmall)){ check(false, tag+": the warm-up read failed: "+err.substr(0, 160)); return 1; }
        r = wrx(ws, sSmall, {32, 32, 32}, srcS, nullptr, err);
        A->cuCtxSetCurrent(SX);
        if(r || !cpuReadsAs(ws, sSmall, vSmall)){ check(false, tag+": the warm-up write failed: "+err.substr(0, 160)); return 1; }
        gpuReleaseBuffers();
    }
    // (the device's free memory, before the case and after each gpuReleaseBuffers, is the GPU's, not this process's: on a
    // GPU that other processes use too it moves; then the checks of it are skipped, said once)
    const uint64_t f00 = freeNow();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    uint64_t f0 = freeNow();
    const bool shared = f0 > f00+(2ull << 20) || f00 > f0+(2ull << 20);
    if(shared) std::printf("note  %s: the free-memory checks skipped: the GPU's free memory moved by %lld MiB in 0.3 s while this process ran nothing (another process on this GPU)\n",
                           tag.c_str(), ((long long)f0-(long long)f00)/(1 << 20));
    const bool nv = haveNvcomp();
    auto clearOut = [&](const CUdeviceptr o, const uint64_t b){ clearX(o, b); };
    // (the hook off: the same call right; unmarked, the free memory back after gpuReleaseBuffers)
    auto readRight = [&](const std::string &path, const std::vector<uint64_t> &sh, const CUdeviceptr o, const std::vector<uint16_t> &v,
                         GpuZarrScratch* sc, std::string &e){
        clearOut(o, v.size()*2);
        const uint8_t r = rdx(path, sh, o, nullptr, sc, e);
        A->cuCtxSetCurrent(SX);
        return !r && holdsX(o, v);
    };
    auto writeRight = [&](const std::vector<uint64_t> &sh, const std::vector<uint64_t> &ch, const CUdeviceptr d, const std::vector<uint16_t> &v,
                          GpuZarrScratch* sc, std::string &e){
        const uint8_t r = wrx(wp, sh, ch, d, sc, e);
        A->cuCtxSetCurrent(SX);
        return !r && cpuReadsAs(wp, sh, v);
    };
    auto freeBack = [&](){
        gpuReleaseBuffers();
        const uint64_t f1 = freeNow();
        return shared || (f1+(2ull << 20) >= f0 && f1 <= f0+(2ull << 20));
    };
    (void)freeBack;
    const HookSpec always;
    // (the same write not strict, every reservation of it refused too: through host memory, right, its slots left without a
    // GPU buffer)
    auto onHost = [&](const std::function<uint8_t(std::string &)> &call, const std::function<bool()> &right){
        const Run q = hooked(tag, always, call);
        A->cuCtxSetCurrent(SX);
        const uint64_t kept = slotBytes(context(A, SX));
        const bool ok = !q.r && right();
        check(ok && !kept, tag+": the same write without CPPZARR_GPU_STRICT, refused at every reservation, goes through host memory: "+
              (ok ? "right" : q.r ? "FAILED: "+q.err.substr(0, 160) : "WRONG")+", "+mib(kept)+" kept in its slots");
    };
    // (a read that finds no GPU memory: the sized error with the limit off; with it on it is decompressed on the CPU, and right. Whether the hooked
    // read, made with watch, did that alone: right, every part placed from host memory, no allocation granted)
    const bool cpu = limitOn();
    Places from;
    auto watch = [&](){
        from = Places();
        if(cpu) hookLaunch([&](CUfunction g, void** args){
            if(R.on.load() && std::this_thread::get_id() == R.thread) from.see(context(A, SX), g, args);
            return (CUresult)0;
        });
    };
    auto onCpu = [&](const Run &o, const CUdeviceptr at, const std::vector<uint16_t> &v){
        hookLaunch(nullptr);
        A->cuCtxSetCurrent(SX);
        return cpu && !o.r && from.cpuOnly() && o.allocs == o.refused && holdsX(at, v);
    };
    // (a read that has room on the GPU, once what was refused is given or its parts are smaller: no part of it placed from host memory. Not
    // told with the limit off)
    auto onGpu = [&](std::string &text){
        hookLaunch(nullptr);
        A->cuCtxSetCurrent(SX);
        const bool ok = !cpu || (from.gpu > 0 && !from.host);
        text = cpu ? std::string(ok ? ", on the GPU (" : ", NOT on the GPU alone (")+from.text()+")" : std::string();
        return ok;
    };
    auto cpuText = [&](const bool ok){ return std::string(ok ? "right, on the CPU (" : "NOT right on the CPU (")+from.text()+")"; };
    GpuZarrScratch lend0;
    lend0.keep = false;
    // (plan false: the refused sizes tell no plan, see D2; the time, refusal and query limits still hold)
    auto report = [&](const bool ok, const std::string &what, const Run &o, const bool plan = true){
        std::string why;
        const bool s = sane(why);
        // (a write's case says so in its line: "a write", "X marked, a write". Without nvCOMP a zstd write goes through host
        // memory, as the slabs do: every refusal is of the slabs' table, of one size, which tells no plan)
        const bool write = what.find("write") != std::string::npos;
        check(ok && s && bar(o, 20, plan && what.find("slabs") == std::string::npos && !(write && !nv), write), tag+": "+what+" ["+runText(o)+"]"+(s ? "" : " NOT SANE: "+why)+
              (o.r ? "; "+o.err.substr(0, 400) : std::string()));
    };
    if(name == "A1" || name == "A2"){
        const bool lentNone = name == "A2";
        const bool way = cpu && !lentNone;
        if(way){ clearOut(outN, bNone); watch(); }
        const Run o = hooked(tag, always, [&](std::string &e){ return rdx(pNone, sNone, outN, nullptr, lentNone ? &lend0 : nullptr, e); });
        const bool cpuOk = way && onCpu(o, outN, vNone);
        const bool words = lentNone ? o.err.find(lendWords) != std::string::npos : o.err.find("for its smallest part") != std::string::npos;
        std::string e2;
        const bool right = readRight(pNone, sNone, outN, vNone, lentNone ? &lend0 : nullptr, e2);
        const bool back = freeBack();
        report((way ? cpuOk : sizedError(o, "read") && words) && right && back, std::string("a read ")+(lentNone ? "lent no room " : "")+"refused at every reservation: "+
               (way ? cpuText(cpuOk) : std::string("the sized error")+(words ? "" : " (NOT the expected words)"))+"; unhooked "+(right ? "right" : "WRONG: "+e2.substr(0, 120))+
               (back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "W1" || name == "W2"){
        const bool lentNone = name == "W2";
        auto call = [&](std::string &e){ return wrx(wp, sBig, {128, 128, 128}, src, lentNone ? &lend0 : nullptr, e); };
        Run o;
        if(lentNone) o = hooked(tag, always, call);
        else{
            { const Strict strict(nv); o = hooked(tag, always, call); }
            onHost(call, [&](){ return cpuReadsAs(wp, sBig, vBig); });
        }
        const bool words = lentNone ? o.err.find(lendWords) != std::string::npos : o.err.find("for its smallest part") != std::string::npos;
        std::string e2;
        const bool right = writeRight(sBig, {128, 128, 128}, src, vBig, lentNone ? &lend0 : nullptr, e2);
        const bool back = freeBack();
        // (its tight tries, from planAt on, each refused at the part's tables, whose size grows with its chunks: with the
        // free figure saying yes each cut halves the part, so that each try's refused size is at least half the one
        // before (the tables' fixed share makes it a little more): 8, 4, 2, 1 chunks. A cut that took a part within its
        // cap a chunk further, as the write's cutPart did through the commit before this test, gave 8, 3, 1)
        // (only with the write's first part in the GPU's free memory, about 1 GiB here: with less, the first try asks
        // for the whole need and the cut goes by the free figure, not by halves; skipped and said so, as A3, A4, W3)
        const bool roomy = f0 >= (uint64_t(1) << 30);
        if(nv && !roomy) std::printf("note  %s: the halves check skipped: %s of GPU memory free, it needs 1 GiB\n", tag.c_str(), mib(f0).c_str());
        bool halves = true;
        for(size_t i = planAt(true)+1; nv && roomy && i < o.sizes.size(); i++) halves = halves && 2*o.sizes[i] >= o.sizes[i-1];
        report(sizedError(o, "write") && words && right && back && halves, std::string("a write ")+(lentNone ? "lent no room " : "")+"refused at every reservation: "
               "the sized error"+(words ? "" : " (NOT the expected words)")+(nv && roomy ? halves ? ", each tight try half the one before or more" :
               ", a tight try below half the one before (NOT so)" : "")+"; unhooked "+(right ? "right" : "WRONG: "+e2.substr(0, 120))+
               (back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "W6"){
        setenv("CPPZARR_GPU_WRITE_HOST", "1", 1);
        auto call = [&](std::string &e){ return wrx(wp, sBig, {128, 128, 128}, src, nullptr, e); };
        Run o;
        { const Strict strict(nv); o = hooked(tag, always, call); }
        onHost(call, [&](){ return cpuReadsAs(wp, sBig, vBig); });
        std::string e2;
        const bool right = writeRight(sBig, {128, 128, 128}, src, vBig, nullptr, e2);
        const bool back = freeBack();
        report(sizedError(o, "write") && right && back, std::string("a write through host memory (slabs) refused at every reservation: the sized error; "
               "unhooked ")+(right ? "right" : "WRONG: "+e2.substr(0, 120))+(back ? "" : "; free memory NOT back"), o);
        for(const long left : {1L, 4L}){
            gpuReleaseBuffers();
            HookSpec h;
            h.left = left;
            const Strict strict(nv);
            const Run q = hooked(tag, h, [&](std::string &e){ return wrx(wp, sBig, {128, 128, 128}, src, nullptr, e); });
            const bool ok = !q.r && cpuReadsAs(wp, sBig, vBig) && q.refused == left;
            report(ok, "a write through host memory (slabs), its first "+std::to_string(left)+" reservations refused: right", q);
        }
    }
    else if(name == "A3" || name == "A4" || name == "W3"){
        // (what the call needs, measured unhooked with a block of 1 GiB)
        const bool write = name == "W3";
        CUdeviceptr big = 0;
        const uint64_t bigBytes = (uint64_t)1 << 30;
        // (the measuring call's 1 GiB block, then a block of what the call needs, up to 0.8 GiB, with room beside them)
        if(freeNow() < bigBytes+(uint64_t)(1024+256)*(1 << 20)){
            std::printf("note  %s skipped: %s of GPU memory free, it needs 2.25 GiB (a 1 GiB block, then one of up to 0.8 GiB)\n", tag.c_str(),
                        mib(freeNow()).c_str());
            return 0;
        }
        ckd(R.realAlloc(&big, bigBytes), "cuMemAlloc");
        GpuZarrScratch m;
        m.base = (void*)(uintptr_t)big;
        m.bytes = bigBytes;
        m.keep = false;
        const uint8_t rm = write ? wrx(wp, sBig, {128, 128, 128}, src, &m, err) : rdx(pNone, sNone, outN, nullptr, &m, err);
        A->cuCtxSetCurrent(SX);
        A->cuMemFree(big);
        gpuReleaseBuffers();
        if(rm || !m.needed){ check(false, tag+": the measuring call failed: "+err.substr(0, 160)); return 1; }
        const uint64_t bytes = name == "A4" ? m.needed/3 : m.needed;
        CUdeviceptr blk = 0;
        ckd(R.realAlloc(&blk, bytes), "cuMemAlloc");
        GpuZarrScratch sc;
        sc.base = (void*)(uintptr_t)blk;
        sc.bytes = bytes;
        sc.keep = false;
        if(write){
            const Run o = hooked(tag, always, [&](std::string &e){ return wrx(wp, sBig, {128, 128, 128}, src, &sc, e); });
            A->cuCtxSetCurrent(SX);
            const bool ok = !o.r && cpuReadsAs(wp, sBig, vBig) && o.allocs == 0;
            report(ok, "a write lent a block of what it needed ("+mib(bytes)+"): right, nothing allocated on its thread", o);
        }
        else{
            clearOut(outN, bNone);
            const Run o = hooked(tag, always, [&](std::string &e){ return rdx(pNone, sNone, outN, nullptr, &sc, e); });
            A->cuCtxSetCurrent(SX);
            const bool right = !o.r && holdsX(outN, vNone);
            if(name == "A3") report(right && o.allocs == 0, "a read lent a block of what it needed ("+mib(bytes)+"): right, nothing allocated on its thread", o);
            else report(right && sc.used > 0, "a read lent a third of what it needed ("+mib(bytes)+" of "+mib(m.needed)+"): right, the block used ("+
                        mib(sc.used)+")", o);
        }
        A->cuMemFree(blk);
        check(freeBack(), tag+": the free memory back after gpuReleaseBuffers");
    }
    else if(name == "A5" || name == "A6"){
        HookSpec h;
        h.left = name == "A5" ? 1 : 3;
        clearOut(outN, bNone);
        watch();
        const Run o = hooked(tag, h, [&](std::string &e){ return rdx(pNone, sNone, outN, nullptr, nullptr, e); });
        std::string where;
        const bool gpu = onGpu(where), ok = gpu && !o.r && holdsX(outN, vNone) && o.refused == h.left;
        const bool back = freeBack();
        report(ok && back, "a read, its first "+std::to_string(h.left)+" reservations refused: right"+where+(back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "A7"){
        if(cpu){ clearOut(out, bBig); watch(); }
        const Run o = hooked(tag, always, [&](std::string &e){ return rdx(pZstd, sBig, out, nullptr, nullptr, e); });
        const bool cpuOk = cpu && onCpu(o, out, vBig);
        std::string e2;
        const bool right = readRight(pZstd, sBig, out, vBig, nullptr, e2);
        const bool back = freeBack();
        report((cpu ? cpuOk : sizedError(o, "read")) && o.refused <= 12 && right && back, std::string("a zstd read")+(nv ? "" : " (no nvCOMP)")+" refused at every "
               "reservation: "+(cpu ? cpuText(cpuOk) : "the sized error")+", at most 12 refusals; unhooked "+(right ? "right" : "WRONG: "+e2.substr(0, 120))+(back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "A8" || name == "A8k" || name == "W5" || name == "W5k" || name == "W6m"){
        const bool write = name[0] == 'W', lentNone = name.back() == 'k';
        if(name == "W6m") setenv("CPPZARR_GPU_WRITE_HOST", "1", 1);
        markCannotTell(A, context(A, SX));
        GpuZarrScratch* sc = lentNone ? &lend0 : nullptr;
        const bool way = cpu && !write && !lentNone;
        if(way){ clearOut(outN, bNone); watch(); }
        auto call = [&](std::string &e){
            return write ? wrx(wp, sBig, {128, 128, 128}, src, sc, e) : rdx(pNone, sNone, outN, nullptr, sc, e);
        };
        Run o;
        if(!write || lentNone) o = hooked(tag, always, call);
        else{
            { const Strict strict(nv); o = hooked(tag, always, call); }
            onHost(call, [&](){ return cpuReadsAs(wp, sBig, vBig); });
        }
        A->cuCtxSetCurrent(SX);
        const bool cpuOk = way && onCpu(o, outN, vNone);
        const bool words = o.err.find(keptWordsMarked()) != std::string::npos && noFreeAdvised(o.err);
        std::string e2;
        const bool right = write ? writeRight(sBig, {128, 128, 128}, src, vBig, sc, e2) : readRight(pNone, sNone, outN, vNone, sc, e2);
        report((way ? cpuOk : sizedError(o, write ? "write" : "read") && words) && right, std::string("X marked, a ")+(write ? "write" : "read")+
               (name == "W6m" ? " through host memory (slabs)" : "")+(lentNone ? " lent no room" : "")+" refused at every reservation: "+
               (way ? cpuText(cpuOk) : std::string("the sized error with the marked words, no free advised")+(words ? "" : " (NOT so)"))+"; unhooked "+(right ? "right" : "WRONG: "+e2.substr(0, 120)), o);
    }
    else if(name == "A9"){
        // (the slots warm for the first 4 chunks, 256 x 256 x 128, before the mark)
        const std::vector<uint64_t> four{256, 256, 128};
        uint8_t r = rdx(pNone, four, outN, nullptr, nullptr, err);
        A->cuCtxSetCurrent(SX);
        if(r){ check(false, tag+": the 4-chunk read failed: "+err.substr(0, 160)); return 1; }
        markCannotTell(A, context(A, SX));
        const uint64_t s0 = slotBytes(context(A, SX));
        clearOut(outN, bNone);
        watch();
        const Run o = hooked(tag, always, [&](std::string &e){ return rdx(pNone, sNone, outN, nullptr, nullptr, e); });
        std::string where;
        const bool gpu = onGpu(where);
        const uint64_t s1 = slotBytes(context(A, SX));
        const bool right = gpu && !o.r && holdsX(outN, vNone);
        report(right && s1 == s0, "X marked, its slots warm for 4 chunks: a read refused at every reservation is right"+where+", in parts cut to what the slots "
               "kept, the slots not grown ("+mib(s0)+", "+mib(s1)+")", o);
    }
    else if(name == "W4"){
        for(const long left : {1L, 3L}){
            gpuReleaseBuffers();
            HookSpec h;
            h.left = left;
            const Strict strict(nv);
            const Run o = hooked(tag, h, [&](std::string &e){ return wrx(wp, sBig, {128, 128, 128}, src, nullptr, e); });
            A->cuCtxSetCurrent(SX);
            report(!o.r && cpuReadsAs(wp, sBig, vBig) && o.refused == left, "a write, its first "+std::to_string(left)+" reservations refused: right", o);
        }
        check(freeBack(), tag+": the free memory back after gpuReleaseBuffers");
    }
    else if(name == "W7"){
        auto call = [&](std::string &e){ return wrx(wp, sOne, sOne, srcOne, nullptr, e); };
        Run o;
        { const Strict strict(nv); o = hooked(tag, always, call); }
        onHost(call, [&](){ return cpuReadsAs(wp, sOne, vOne); });
        std::string e2;
        const bool right = writeRight(sOne, sOne, srcOne, vOne, nullptr, e2);
        const bool back = freeBack();
        report(sizedError(o, "write") && right && back, std::string("a write of one 320^3 chunk (a part that cannot be cut) refused at every reservation: "
               "the sized error; unhooked ")+(right ? "right" : "WRONG: "+e2.substr(0, 120))+(back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "W8"){
        HookSpec h;
        h.skip = 1;
        const Strict strict(nv);
        const Run o = hooked(tag, h, [&](std::string &e){ return wrx(wp, sNone, {128, 128, 128}, srcN, nullptr, e); });
        A->cuCtxSetCurrent(SX);
        const bool right = !o.r && cpuReadsAs(wp, sNone, vNone);
        const bool back = freeBack();
        // (the sized error only after more than one try)
        report((right || (sizedError(o, "write") && o.refused > 1)) && back, std::string("a write of 512^3, its first reservation let through, every later one refused: ")+
               (right ? "right" : o.r ? "the sized error" : "WRONG")+(back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "D2"){
        HookSpec h;
        h.nth = 2;
        const Run o = hooked(tag, h, [&](std::string &e){ return rdx(pNone, sNone, outN, nullptr, nullptr, e); });
        A->cuCtxSetCurrent(SX);
        const bool rightR = !o.r && holdsX(outN, vNone);
        bool back = freeBack();
        report((rightR || sizedError(o, "read")) && back, std::string("a read, each reservation's second allocation refused: ")+(rightR ? "right" : o.r ? "the sized error" : "WRONG")+
               (back ? "" : "; free memory NOT back"), o);
        const Strict strict(nv);
        const Run q = hooked(tag, h, [&](std::string &e){ return wrx(wp, sBig, {128, 128, 128}, src, nullptr, e); });
        A->cuCtxSetCurrent(SX);
        const bool rightW = !q.r && cpuReadsAs(wp, sBig, vBig);
        back = freeBack();
        // (the write's refused sizes are of whichever buffer is its second to be made, which changes as its parts are cut
        // and its slot's kept buffers come to fit: no plan is told by them, and the rule on their rises does not apply)
        report((rightW || (sizedError(q, "write") && q.refused > 1)) && back, std::string("a write, each reservation's second allocation refused: ")+(rightW ? "right" : q.r ? "the sized error" : "WRONG")+
               (back ? "" : "; free memory NOT back"), q, false);
    }
    else if(name == "C1" || name == "C2" || name == "C3"){
        // Another call coming and going in X at every try: X's count of calls under way raised before the call, lowered at
        // each refusal, raised again at the second query after it (the query after the call's later frees), at most 30
        // times (C3: 2); put back on every path
        const bool write = name == "C2", one = name == "C3";
        const int maxFlips = one ? 2 : 30;
        setenv("CPPZARR_GPU_TIMEOUT", "3", 1);
        Ctx &cx = context(A, SX);
        struct Other {
            Ctx &c;
            bool up = false;
            int flips = 0, since = 0;
            void raise(){ if(!up){ c.inFlight++; up = true; } }
            void lower(){ if(up){ c.inFlight--; up = false; } }
            ~Other(){ lower(); }
        } other{cx};
        R.onEvent = [&](const int k){
            if(k == 0){ other.since = 0; other.lower(); }
            else if(++other.since == 2 && !other.up && other.flips < maxFlips){ other.flips++; other.raise(); }
        };
        other.raise();
        // (C3: one 128^3 chunk, a part that cannot be cut, its first 3 reservations refused)
        const std::vector<uint64_t> c128{128, 128, 128};
        HookSpec h3;
        h3.left = 3;
        const bool way = cpu && name == "C1";
        if(one || way) clearOut(outN, bNone);
        if(one || way) watch();
        auto call = [&](std::string &e){
            return write ? wrx(wp, sBig, {128, 128, 128}, src, nullptr, e) : rdx(pNone, one ? c128 : sNone, outN, nullptr, nullptr, e);
        };
        Run o;
        if(write){ const Strict strict(nv); o = hooked(tag, always, call); }
        else o = hooked(tag, one ? h3 : always, call);
        other.lower();
        R.onEvent = nullptr;
        if(write) onHost(call, [&](){ return cpuReadsAs(wp, sBig, vBig); });
        unsetenv("CPPZARR_GPU_TIMEOUT");
        A->cuCtxSetCurrent(SX);
        const bool cpuOk = way && onCpu(o, outN, vNone);
        std::string where;
        const bool gpu = !one || onGpu(where);
        long firstSeen = 0, rises = 0;
        planCounts(o, planAt(write), firstSeen, rises);
        if(one){
            // (the chunk as the read gives it: the first 128^3 of the 512^3 array, F order)
            std::vector<uint16_t> v1(128*128*128);
            for(uint64_t z = 0; z < 128; z++) for(uint64_t y = 0; y < 128; y++) for(uint64_t x = 0; x < 128; x++)
                v1[x+128*(y+128*z)] = vNone[x+512*(y+512*z)];
            A->cuCtxSetCurrent(SX);
            std::vector<uint16_t> h(v1.size());
            const CUstream st = copyStream(SX);
            const bool got = !A->cuMemcpyDtoHAsync(h.data(), outN, h.size()*2, st) && !A->cuStreamSynchronize(st);
            const bool right1 = gpu && !o.r && got && h == v1;
            const bool back = freeBack();
            report(right1 && o.refused == 3 && other.flips == 2 && back, "a read of one 128^3 chunk (a part that cannot be cut), its first 3 reservations "
                   "refused while another call comes and goes twice: "+std::string(right1 ? "right" : o.r ? "FAILED" : "WRONG")+where+
                   " (its third try's part fits once the other has ended, its retry spent: it waits for its turn, alone, and is tried there)"+
                   (back ? "" : "; free memory NOT back"), o);
            std::error_code ec;
            fs::remove_all(wp, ec);
            fs::remove_all(ws, ec);
            return failures ? 1 : 0;
        }
        const bool words = o.err.find("could not free its own kept GPU buffers while other GPU reads or writes were under way") != std::string::npos;
        std::string e2;
        const bool right = write ? writeRight(sBig, {128, 128, 128}, src, vBig, nullptr, e2) : readRight(pNone, sNone, outN, vNone, nullptr, e2);
        const bool back = freeBack();
        // (the read: its turn wait, the other call still under way, gives up after 3 s, and its error has the words on
        // other calls; the write's ladder has no such retry, and it ends at once, alone, with the words on frees made)
        // (the choreography ran: at least 3 changes; the read's first plan tried exactly 3 times, the write's first tight
        // plan once, see planAt)
        // (without nvCOMP the write goes through host memory, its slabs' table refused at each try: no plan to count)
        const bool planOk = write ? (!nv || firstSeen == 1) : firstSeen == 3;
        report((way ? cpuOk : sizedError(o, write ? "write" : "read") && (write || words)) && other.flips >= 3 && planOk && right && back,
               std::string("a ")+(write ? "write" : "read")+" refused at every reservation while another call comes and goes ("+std::to_string(other.flips)+
               " times, at least 3): "+(write && !nv ? std::string("through host memory (no nvCOMP), its plan not counted") :
               "its first "+std::string(write ? "tight " : "")+"plan tried "+std::to_string(firstSeen)+" times ("+(write ? "1" : "3")+")")+", then "+(way ? cpuText(cpuOk) : "the sized error")+
               (write || way ? std::string() : words ? " with the words on other calls" : " (NOT with the words on other calls)")+"; unhooked "+(right ? "right" : "WRONG: "+e2.substr(0, 120))+(back ? "" : "; free memory NOT back"), o);
    }
    else if(name == "C4" || name == "C5" || name == "C6" || name == "C6b" || name == "C7"){
        if(!nv){ std::printf("note  %s skipped: no nvCOMP\n", tag.c_str()); return 0; }
        const bool write = name == "C7";
        // the read's arrays, one chunk each
        const uint64_t edges[6] = {96, 112, 128, 144, 160, 176};
        const int n = 6;
        std::vector<std::string> paths;
        std::vector<std::vector<uint16_t>> vals;
        std::vector<CUdeviceptr> outs;
        // the write's array: 128 x 128 x 512, the region its first 448 planes
        const std::vector<uint64_t> wsh{128, 128, 512}, wend{128, 128, 448};
        std::vector<uint16_t> old, want;
        CUdeviceptr wsrc = 0;
        if(!write) for(int i = 0; i < n; i++){
            const std::vector<uint64_t> sh{edges[i], edges[i], edges[i]};
            vals.push_back(valuesOf(sh));
            paths.push_back(dir+"/rf_"+name+"_"+std::to_string(i)+".zarr");
            std::error_code ec;
            fs::remove_all(paths.back(), ec);
            zarr Zw(paths.back(), sh, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            const std::vector<uint64_t> zero{0, 0, 0};
            Zw.set_chunkInfo(zero, sh);
            if(parallelWriteZarr(Zw, vals.back().data(), zero, sh, sh, 16, false, false, false)){ check(false, tag+": an array could not be written"); return 1; }
            CUdeviceptr p = 0;
            ckd(R.realAlloc(&p, vals.back().size()*2), "cuMemAlloc");
            outs.push_back(p);
        }
        else{
            old = valuesOf(wsh);
            want = old;
            std::vector<uint16_t> v(128*128*448);
            for(uint64_t i = 0; i < v.size(); i++) want[i] = v[i] = (uint16_t)(old[i]+1);
            ckd(R.realAlloc(&wsrc, v.size()*2), "cuMemAlloc");
            toDevice(SX, wsrc, v.data(), v.size()*2);
        }
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        auto call = [&](std::string &e) -> uint8_t {
            const std::vector<uint64_t> zero{0, 0, 0};
            if(!write){
                std::vector<std::unique_ptr<zarr>> zs;
                std::vector<GpuRegion> regions;
                for(int i = 0; i < n; i++){
                    const std::vector<uint64_t> sh{edges[i], edges[i], edges[i]};
                    zs.emplace_back(new zarr(paths[i]));
                    zs.back()->set_chunkInfo(zero, sh);
                    regions.push_back({zs.back().get(), zero, sh, (void*)(uintptr_t)outs[i]});
                }
                return gpuReadZarr(regions, false, nullptr, 4, e, false, nullptr);
            }
            zarr Z(wp);
            Z.set_chunkInfo(zero, wend);
            const uint8_t r = gpuWriteZarr(Z, (const void*)(uintptr_t)wsrc, zero, wend, wend, {1, 128, 128*128}, 16, false, true, true, nullptr, nullptr);
            e = Z.get_errString();
            return r;
        };
        // (the write's array with its old contents, before every call)
        auto prepare = [&](){
            if(!write){ for(int i = 0; i < n; i++) clearOut(outs[i], vals[i].size()*2); return true; }
            std::error_code ec;
            fs::remove_all(wp, ec);
            zarr Zw(wp, {128, 128, 128}, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", wsh, 2, {0, 0, 0}, false, {1, 1, 1});
            Zw.write_zarray();
            const std::vector<uint64_t> zero{0, 0, 0};
            Zw.set_chunkInfo(zero, wsh);
            return !parallelWriteZarr(Zw, old.data(), zero, wsh, wsh, 16, false, false, false);
        };
        auto isRight = [&](){
            A->cuCtxSetCurrent(SX);
            if(write) return cpuReadsAs(wp, wsh, want);
            bool ok = true;
            for(int i = 0; i < n; i++) ok = ok && holdsX(outs[i], vals[i]);
            return ok;
        };
        // (parts of one chunk each)
        setenv("CPPZARR_GPU_PART_MB", "0.1", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "0.1", 1);
        setenv("CPPZARR_GPU_WRITE_PART_MB", "1", 1);
        setenv("CPPZARR_GPU_TIMEOUT", "3", 1);
        Ctx &cx = context(A, SX);
        const CUfunction f1 = write ? cx.gather32 : cx.scatter32, f2 = write ? cx.gather64 : cx.scatter64;
        bool made = prepare();
        gpuReleaseBuffers();
        const long before = turnWaitsOf(cx);
        Run o;
        int queued = 0, given = 0, refusedAfterGrant = 0, flips = 0;
        std::vector<int> waitedAt;
        {
            Comer other(cx, name == "C4" || name == "C6b" ? -1 : name == "C6" ? 0.05 : 2.0, name == "C6" ? 1000 : 1);
            hookLaunch([&](CUfunction g, void** args){
                if(!write && R.on.load() && std::this_thread::get_id() == R.thread) from.see(cx, g, args);
                if(R.on.load() && std::this_thread::get_id() == R.thread && (g == f1 || g == f2)) other.part();
                return (CUresult)0;
            });
            int sinceRefusal = 0;
            if(name == "C6b") R.onEvent = [&](const int k){
                if(k == 0){ sinceRefusal = 0; other.set(false); }
                else if(++sinceRefusal == 2 && flips < 30){ flips++; other.set(true); }
            };
            else R.decide = [&](){
                const int q = other.queued.load();
                const bool no = name == "C4" ? q >= 2 : name == "C7" ? !other.granted.load() : q >= 1 && !other.granted.load();
                if(no && other.given) refusedAfterGrant++;
                return no;
            };
            HookSpec h;
            if(name == "C6b") h.every = 2;
            if(write){ const Strict strict(nv); o = hooked(tag, h, call); }
            else o = hooked(tag, h, call);
            hookLaunch(nullptr);
            R.onEvent = nullptr;
            R.decide = nullptr;
            other.end();
            queued = other.queued;
            given = other.given;
            waitedAt = other.waitedAt;
        }
        const long waits = turnWaitsOf(cx)-before;
        const bool right = !o.r && isRight();
        unsetenv("CPPZARR_GPU_TIMEOUT");
        made = prepare() && made;
        if(write){
            onHost(call, isRight);
            made = prepare() && made;
        }
        std::string e2;
        const uint8_t r2 = call(e2);
        const bool rightAfter = !r2 && isRight();
        const bool words = o.err.find("could not free its own kept GPU buffers while other GPU reads or writes were under way") != std::string::npos;
        std::set<int> places(waitedAt.begin(), waitedAt.end());
        const bool sized = sizedError(o, write ? "write" : "read"), inTime = o.secs >= 2.9 && o.secs <= 4.5;
        bool ok = false, ran = true;
        std::string bars;
        // (with the limit on: the parts that had their buffers from GPU memory, those after the wait that gave up from the host's)
        const bool rest = right && from.gpu == 2 && from.host == n-2 && !from.back;
        const std::string restBars = "right, the parts after the last wait on the CPU ("+from.text()+"), 3 to 4.5 s";
        if(name == "C4"){
            ran = o.refused > 0 && queued == (cpu ? n : 2);
            ok = (cpu ? rest : sized) && waits == 1 && inTime;
            bars = "1 wait, "+(cpu ? restBars : "the sized error, 3 to 4.5 s");
        }
        else if(name == "C5" || name == "C7"){
            ran = given == 1 && refusedAfterGrant > 0;
            ok = (cpu && !write ? rest : sized && words) && waits == 2 && inTime;
            bars = "2 waits, "+(cpu && !write ? restBars : "the sized error with the words on other calls, 3 to 4.5 s");
        }
        else if(name == "C6"){
            ran = given >= 1 && (refusedAfterGrant > 0 || queued == n);
            ok = right && waits == n-1 && given == n-1 && (int)places.size() == (int)waitedAt.size() && o.secs < 3;
            bars = "right, 5 waits, no two at one part, under 3 s";
        }
        else{
            ran = o.refused > 0 && flips > 0;
            ok = (right || sized) && waits <= n;
            bars = "right or the sized error, at most 6 waits";
        }
        std::string at;
        for(const int q : waitedAt) at += (at.empty() ? "" : " ")+std::to_string(q);
        // (the scene's own memory, taken after the free memory was first asked)
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        for(const CUdeviceptr p : outs) A->cuMemFree(p);
        if(wsrc) A->cuMemFree(wsrc);
        const bool back = freeBack();
        report(made && ran && ok && rightAfter && back, std::string(ran ? "" : "THE SCENE DID NOT RUN: ")+(write ? "a write" : "a read")+" beside another call ("+bars+"): "+
               (right ? "right" : o.r ? sized ? "the sized error" : "another error" : "WRONG")+", "+std::to_string(waits)+" waits (parts queued as each began: "+at+"), "+
               std::to_string(given)+" granted, "+std::to_string(queued)+" parts queued; unhooked "+(rightAfter ? "right" : "WRONG: "+e2.substr(0, 120))+
               (back ? "" : "; free memory NOT back"), o, false);
        std::error_code ec;
        for(const std::string &p : paths) fs::remove_all(p, ec);
    }
    else if(name == "C8"){
        if(!nv){ std::printf("note  %s skipped: no nvCOMP\n", tag.c_str()); return 0; }
        const std::vector<uint64_t> sh{128, 128, 128}, zero{0, 0, 0};
        std::vector<uint16_t> v = valuesOf(sh);
        const uint64_t bytes = v.size()*2;
        const std::string rp = dir+"/rf_C8.zarr";
        std::error_code ec;
        fs::remove_all(rp, ec);
        zarr Zw(rp, sh, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
        Zw.write_zarray();
        Zw.set_chunkInfo(zero, sh);
        if(parallelWriteZarr(Zw, v.data(), zero, sh, sh, 16, false, false, false)){ check(false, tag+": the array could not be written"); return 1; }
        CUdeviceptr to = 0, from = 0;
        ckd(R.realAlloc(&to, bytes), "cuMemAlloc");
        ckd(R.realAlloc(&from, bytes), "cuMemAlloc");
        toDevice(SX, from, v.data(), bytes);
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        Ctx &cx = context(A, SX);
        const uint64_t mb = (uint64_t)1 << 20;
        HookSpec none;
        none.left = 0;   // (no allocation refused: only the answers)
        for(const bool write : {false, true}){
            const std::string what = write ? "an lz4 write" : "a zstd read";   // (zstd's compressor starts at its sizing, before the buffers)
            auto call = [&](std::string &e) -> uint8_t { return write ? wrx(wp, sh, sh, from, nullptr, e, "lz4") : rdx(rp, sh, to, nullptr, nullptr, e); };
            // the question from which too little makes the part short of its buffers and the start, and what it needs (MiB)
            long at = 0;
            uint64_t need = 0, start = 0;
            std::string said;
            // (told with the limit off, by the error)
            const char* const limitSet = std::getenv("CPPZARR_GPU_LIMIT");
            const std::string limitWas = limitSet ? limitSet : "";
            if(cpu) setenv("CPPZARR_GPU_LIMIT", "0", 1);
            for(long i = 1; i <= 10 && !at; i++){
                gpuReleaseBuffers();
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));   // (past the second a short start is not asked again)
                R.answer = [&](const long n, const size_t real){ return n >= i ? (size_t)mb : real; };
                Run o;
                // (a write that is not strict goes through host memory there, and does not tell what it lacked)
                if(write){ const Strict strict(nv); o = hooked(tag, none, call); }
                else o = hooked(tag, none, call);
                R.answer = nullptr;
                unsigned long long a = 0, b = 0;
                const size_t p = o.err.find("(");
                if(o.r && p != std::string::npos && std::sscanf(o.err.c_str()+p, "(%llu MiB more needed (%llu MiB of it for nvCOMP's start", &a, &b) == 2){ at = i; need = a; start = b; }
                said += " | "+std::to_string(i)+": "+(o.r ? o.err.substr(0, 90) : std::string("right"));
            }
            if(cpu && !limitWas.empty()) setenv("CPPZARR_GPU_LIMIT", limitWas.c_str(), 1);
            else if(cpu) unsetenv("CPPZARR_GPU_LIMIT");
            if(!at){ check(false, tag+": THE SCENE DID NOT RUN: "+what+" was never short of its buffers and nvCOMP's start together"+said); continue; }
            // (and the same with the limit on: right, on the CPU, nvCOMP not started)
            if(cpu && !write){
                gpuReleaseBuffers();
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                clearOut(to, bytes);
                watch();
                R.answer = [&](const long n, const size_t real){ return n >= at ? (size_t)mb : real; };
                const Run o = hooked(tag, none, call);
                R.answer = nullptr;
                const bool cpuOk = onCpu(o, to, v);
                check(cpuOk && !cx.nvDec[Zstd].load(), tag+": "+what+" told 1 MiB free from its question "+std::to_string(at)+" on: "+cpuText(cpuOk)+
                      ", nvCOMP's state "+std::to_string(cx.nvDec[Zstd].load())+(o.r ? "; "+o.err.substr(0, 200) : std::string()));
            }
            const uint64_t told = (need-start/2)*mb;
            // (a write that finds no room even for its smallest part would be right too, through host memory: it says so on
            // stderr, once in this process, and must not here. With CPPZARR_GPU_STRICT the start's want would be the error)
            const std::string said2 = dir+"/rf_C8_stderr.txt";
            std::fflush(stderr);
            const int err0 = write ? dup(2) : -1, errF = write ? open(said2.c_str(), O_CREAT|O_TRUNC|O_WRONLY, 0600) : -1;
            const bool listens = !write || (err0 >= 0 && errF >= 0 && dup2(errF, 2) == 2);
            int right = 0, wrong = 0, failed = 0, runs = 0;
            long most = 0, waitedAt = 0;
            std::string first;
            for(long n = at+1; n <= at+10; n++){
                gpuReleaseBuffers();
                std::this_thread::sleep_for(std::chrono::milliseconds(1100));
                if(!write) clearOut(to, bytes);
                const long before = turnWaitsOf(cx);
                Run o;
                bool waited = false;
                {
                    Comer other(cx, 0.05, 1);
                    R.answer = [&](const long k, const size_t real){ return k < at ? real : k == n ? (size_t)mb : (size_t)told; };
                    o = hooked(tag, none, call);
                    R.answer = nullptr;
                    other.end();
                    waited = !other.waitedAt.empty();
                }
                runs++;
                most = std::max(most, turnWaitsOf(cx)-before);
                if(waited && !waitedAt) waitedAt = n;
                A->cuCtxSetCurrent(SX);
                if(o.r){ if(!failed++) first = "question "+std::to_string(n)+": "+o.err.substr(0, 260); }
                else if(write ? cpuReadsAs(wp, sh, v) : holdsX(to, v)) right++;
                else wrong++;
            }
            bool gaveUp = false;
            if(write){
                std::fflush(stderr);
                if(err0 >= 0) dup2(err0, 2);
                for(const int f : {err0, errF}) if(f >= 0) close(f);
                std::ifstream in(said2);
                const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                std::fputs(text.c_str(), stderr);
                gaveUp = text.find("GPU memory is too short for this write") != std::string::npos;
                fs::remove(said2, ec);
            }
            const int st = write ? cx.nvComp[LZ4].load() : cx.nvDec[Zstd].load();
            std::string why;
            const bool s = sane(why);
            check(listens && !gaveUp && right == runs && waitedAt && most <= 1 && s, tag+": "+what+" told "+mib(told)+" free from its question "+std::to_string(at)+" on ("+
                  std::to_string(need)+" MiB needed, "+std::to_string(start)+" of it nvCOMP's start), and 1 MiB at one of the next "+std::to_string(runs)+": "+
                  std::to_string(right)+" right, "+std::to_string(wrong)+" wrong, "+std::to_string(failed)+" failed; at most "+std::to_string(most)+" waits, the first told at question "+
                  std::to_string(waitedAt)+(listens ? gaveUp ? "; ONE FOUND NO ROOM FOR ITS SMALLEST PART" : "" : "; stderr NOT read")+"; nvCOMP's state "+std::to_string(st)+(s ? "" : "; NOT SANE: "+why)+(failed ? "; "+first : std::string()));
        }
        A->cuMemFree(to);
        A->cuMemFree(from);
        check(freeBack(), tag+": the free memory back after gpuReleaseBuffers");
        fs::remove_all(rp, ec);
    }
    else if(name == "C9" || name == "C9g"){
        if(!nv){ std::printf("note  %s skipped: no nvCOMP\n", tag.c_str()); return 0; }
        const std::vector<uint64_t> ch{128, 128, 128}, zero{0, 0, 0};
        // (parts of one chunk; the write's slabs hold all four)
        setenv("CPPZARR_GPU_PART_MB", "0.1", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "0.1", 1);
        setenv("CPPZARR_GPU_WRITE_PART_MB", "1", 1);
        setenv("CPPZARR_GPU_TIMEOUT", "3", 1);
        Ctx &cx = context(A, SX);
        auto &nvt = const_cast<Api*>(A)->nv;
        // (the library's module, which a zstd start loads first and which stays: loaded before the free memory is noted)
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        const bool grown = growForStart(A, cx, nullptr);
        check(grown && cx.startMod != StartModNotYet, tag+": the module before zstd's start loaded (state "+std::to_string(cx.startMod.load())+")");
        f0 = freeNow();
        // (a write of data without gaps needs no GPU memory on the CPU route, and does not wait again; one with gaps needs its slabs)
        for(const int kind : name == "C9" ? std::vector<int>{0, 1} : std::vector<int>{2}){
            const bool write = kind > 0;
            const uint64_t gap = kind == 2 ? 2 : 0;
            const long waitsDue = kind == 1 ? 1 : 2;
            const std::vector<uint64_t> sh{128, 128, (uint64_t)(write ? 512 : 128)};
            std::vector<uint16_t> v = valuesOf(sh), laid;
            if(gap){
                laid.assign((sh[0]+gap)*sh[1]*sh[2], 0xABCD);
                for(uint64_t l = 0; l < sh[1]*sh[2]; l++) std::copy(v.begin()+l*sh[0], v.begin()+(l+1)*sh[0], laid.begin()+l*(sh[0]+gap));
            }
            const std::vector<uint16_t> &there = gap ? laid : v;
            const uint64_t bytes = there.size()*2;
            const std::string rp = dir+"/rf_C9.zarr";
            std::error_code ec;
            CUdeviceptr buf = 0;
            ckd(R.realAlloc(&buf, bytes), "cuMemAlloc");
            if(write) toDevice(SX, buf, there.data(), bytes);
            else{
                fs::remove_all(rp, ec);
                zarr Zw(rp, ch, 0, 1, "zstd", "blosc", 1, ".", "<u2", "0", {}, "F", sh, 2, {0, 0, 0}, false, {1, 1, 1});
                Zw.write_zarray();
                Zw.set_chunkInfo(zero, sh);
                if(parallelWriteZarr(Zw, v.data(), zero, sh, sh, 16, false, false, false)){ check(false, tag+": the array could not be written"); return 1; }
                clearOut(buf, bytes);
            }
            ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
            gpuReleaseBuffers();
            const long before = turnWaitsOf(cx);
            const auto dec = nvt.decompressAsync[Zstd];
            const auto comp = nvt.compressAsync[LZ4];
            Run o;
            int given = 0, starts = 0, refusedAfter = 0;
            {
                Comer other(cx, 0.05, 2, true);
                onStart = [&](){ starts++; other.part(); };
                nvt.decompressAsync[Zstd] = &failStart;
                nvt.compressAsync[LZ4] = &failStart;
                R.decide = [&](){
                    const bool no = !other.granted.load();
                    if(no && starts) refusedAfter++;
                    return no;
                };
                o = hooked(tag, {}, [&](std::string &e) -> uint8_t { return write ? wrx(wp, sh, ch, buf, nullptr, e, "lz4", gap) : rdx(rp, sh, buf, nullptr, nullptr, e); });
                R.decide = nullptr;
                nvt.decompressAsync[Zstd] = dec;
                nvt.compressAsync[LZ4] = comp;
                onStart = nullptr;
                other.end();
                given = other.given;
            }
            const long waits = turnWaitsOf(cx)-before;
            A->cuCtxSetCurrent(SX);
            const int st = write ? cx.nvComp[LZ4].load() : cx.nvDec[Zstd].load();
            const bool ran = starts == 2 && refusedAfter > 0, right = !o.r && (write ? cpuReadsAs(wp, sh, v) : holdsX(buf, v));
            A->cuMemFree(buf);
            const bool back = freeBack();
            report(ran && right && waits == waitsDue && st == NvCannotStart && back, std::string(ran ? "" : "THE SCENE DID NOT RUN: ")+(kind == 2 ? "an lz4 write of data with gaps" : write ? "an lz4 write" : "a zstd read")+
                   " that waited, whose start then failed ("+std::to_string(starts)+" tries) with other calls holding the memory (right, "+std::to_string(waitsDue)+(waitsDue == 1 ? " wait" : " waits")+"): "+
                   (right ? "right" : o.r ? sizedError(o, write ? "write" : "read") ? "the sized error" : "another error" : "WRONG")+", "+std::to_string(waits)+
                   " waits, "+std::to_string(given)+" granted, "+std::to_string(refusedAfter)+" refused after the start; nvCOMP's state "+std::to_string(st)+
                   (back ? "" : "; free memory NOT back"), o, false);
            fs::remove_all(rp, ec);
        }
    }
    else if(name == "C10"){
        if(!nv){ std::printf("note  %s skipped: no nvCOMP\n", tag.c_str()); return 0; }
        const std::vector<uint64_t> sh{128, 128, 128};
        std::vector<uint16_t> v = valuesOf(sh);
        CUdeviceptr buf = 0;
        ckd(R.realAlloc(&buf, v.size()*2), "cuMemAlloc");
        const std::string p = dir+"/rf_C10_r.zarr";   // (wp is rf_C10.zarr)
        std::error_code ec;
        std::string e0, e1, e2;
        toDevice(SX, buf, v.data(), v.size()*2);
        bool made = !wrx(p, sh, sh, buf, nullptr, e0, "zstd") && cpuReadsAs(p, sh, v);
        Ctx &cx = context(A, SX);
        auto &nvt = const_cast<Api*>(A)->nv;
        const auto dec = nvt.decompressAsync[Zstd];
        const auto comp = nvt.compressAsync[LZ4];
        nvt.decompressAsync[Zstd] = &failStart;
        nvt.compressAsync[LZ4] = &failStart;
        for(const bool write : {true, false}){
            uint64_t n1 = 0, n2 = 0;
            auto call = [&](std::string &e, uint64_t &n){
                GpuZarrScratch sc;
                sc.keep = false;
                sc.nothingCached = true;
                if(!write) clearOut(buf, v.size()*2);
                const uint8_t r = write ? wrx(wp, sh, sh, buf, &sc, e, "lz4") : rdx(p, sh, buf, nullptr, &sc, e);
                n = sc.needed;
                A->cuCtxSetCurrent(SX);
                return !r && (write ? cpuReadsAs(wp, sh, v) : holdsX(buf, v));
            };
            const bool r1 = call(e1, n1);
            const int st = write ? cx.nvComp[LZ4].load() : cx.nvDec[Zstd].load();
            const bool r2 = call(e2, n2);
            check(made && r1 && r2 && st == NvCannotStart && n1 && n1 <= n2, tag+": "+(write ? "an lz4 write" : "a zstd read")+" whose start failed (state "+
                  std::to_string(st)+") is "+(r1 ? "right" : "NOT right: "+e1.substr(0, 160))+", needed "+std::to_string(n1)+" bytes, the next "+
                  (r2 ? "" : "NOT right: "+e2.substr(0, 160)+" ")+std::to_string(n2));
        }
        nvt.decompressAsync[Zstd] = dec;
        nvt.compressAsync[LZ4] = comp;
        A->cuMemFree(buf);
        fs::remove_all(p, ec);
        fs::remove_all(wp, ec);
    }
    else if(name == "B1" || name == "B2"){
        // The held read: a small read on sB behind a kernel spinning 5 s; the hooked read (A1's) beside it waits for its turn
        // with the gate up; a third small read then waits at the gate
        if(name == "B2") setenv("CPPZARR_GPU_TIMEOUT", "0", 1);
        static const char* spinPtx =
            ".version 7.0\n.target sm_70\n.address_size 64\n"
            ".visible .entry cz_refuse_spin(.param .u64 ns){\n"
            " .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n"
            " ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n"
            "L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n";
        CUmodule mod = nullptr;
        CUfunction spin = nullptr;
        CUstream sB = nullptr, s3 = nullptr;
        ckd(A->cuCtxSetCurrent(SX), "cuCtxSetCurrent");
        ckd(A->cuModuleLoadDataEx(&mod, spinPtx, 0, nullptr, nullptr), "cuModuleLoadDataEx");
        ckd(A->cuModuleGetFunction(&spin, mod, "cz_refuse_spin"), "cuModuleGetFunction");
        ckd(A->cuStreamCreate(&sB, 1), "cuStreamCreate");
        ckd(A->cuStreamCreate(&s3, 1), "cuStreamCreate");
        Ctx &cx = context(A, SX);
        clearOut(outS, bSmall);
        clearOut(outS2, bSmall);
        const auto ts = std::chrono::steady_clock::now();
        unsigned long long ns = 5000000000ull;
        void* args[] = {&ns};
        ckd(A->cuLaunchKernel(spin, 1, 1, 1, 1, 1, 1, 0, sB, args, nullptr), "cuLaunchKernel (spin)");
        uint8_t rB = 1, rC = 1;
        std::string eB, eC;
        double heldEnd = -1, aEnd = -1, cStart = -1, cEnd = -1;
        std::thread held([&](){ rB = rdx(pSmall, sSmall, outS, sB, nullptr, eB); heldEnd = since(ts); });
        while(cx.inFlight.load() < 1 && since(ts) < 20) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool heldIn = cx.inFlight.load() >= 1;
        Run o;
        if(cpu){ clearOut(outN, bNone); watch(); }
        std::thread starved([&](){ o = hooked(tag, always, [&](std::string &e){ return rdx(pNone, sNone, outN, nullptr, nullptr, e); }); aEnd = since(ts); });
        const double t1 = since(ts);
        while(cx.roomWanted.load() <= 0 && since(ts) < t1+20) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool up = cx.roomWanted.load() > 0;
        const double upAt = since(ts);
        std::thread third;
        if(up) third = std::thread([&](){ cStart = since(ts); rC = rdx(pSmall, sSmall, outS2, s3, nullptr, eC); cEnd = since(ts); });
        held.join();
        starved.join();
        if(third.joinable()) third.join();
        A->cuCtxSetCurrent(SX);
        A->cuStreamSynchronize(sB);
        A->cuStreamSynchronize(s3);
        const bool cpuOk = cpu && onCpu(o, outN, vNone);
        const bool rightB = !rB && holdsX(outS, vSmall), rightC = up && !rC && holdsX(outS2, vSmall);
        const bool afterB = aEnd >= heldEnd && aEnd-heldEnd <= 20;
        const bool cOk = up && cEnd-cStart < 10 && cEnd+0.2 >= aEnd;
        char t[400];
        std::snprintf(t, sizeof t, "held read in at %s, ended %.2f s; gate up at %.2f s; hooked read ended %.2f s; the third %.2f to %.2f s",
                      heldIn ? "yes" : "NO", heldEnd, upAt, aEnd, cStart, cEnd);
        unsetenv("CPPZARR_GPU_TIMEOUT");
        report(heldIn && up && (cpu ? cpuOk : sizedError(o, "read")) && afterB && rightB && rightC && cOk,
               std::string(name == "B2" ? "with CPPZARR_GPU_TIMEOUT=0, " : "")+"a read refused at every reservation beside a read held 5 s: "+(cpu ? cpuText(cpuOk) : "the sized error")+" after "
               "the held read's end"+(afterB ? "" : " (NOT so)")+", the held read "+(rightB ? "right" : "WRONG: "+eB.substr(0, 80))+", the third read at the gate "+
               (rightC ? "right" : "WRONG: "+eC.substr(0, 80))+(cOk ? ", back within 10 s of its start, after the hooked read's end" : " (NOT within 10 s or before the hooked read's end)")+
               " ("+t+")", o);
        (void)mod;
    }
    else if(name == "D1" || name == "D1m"){
        // (fuzz, run by name only: each allocation refused with chance 0.3, a fixed seed)
        const bool marked = name == "D1m";
        if(marked) markCannotTell(A, context(A, SX));
        srand48(marked ? 4321 : 1234);
        HookSpec h;
        h.chance = 0.3;
        const int n = marked ? 30 : 200;
        int rightN = 0, failedN = 0, bad = 0, slow = 0, insane = 0;
        double worst = 0;
        long refusedAll = 0;
        std::string firstBad;
        for(int i = 0; i < n; i++){
            const bool write = i % 2 == 1;
            const bool lentNone = i % 3 == 2;
            const bool big = (i/2) % 2 == 0;
            if(!marked) gpuReleaseBuffers();
            GpuZarrScratch* sc = lentNone ? &lend0 : nullptr;
            if(!write) clearOut(big ? outN : out, big ? bNone : bBig);
            const Run o = hooked(tag, h, [&](std::string &e){
                return write ? (big ? wrx(wp, sNone, {128, 128, 128}, srcN, sc, e) : wrx(wp, sBig, {128, 128, 128}, src, sc, e))
                             : (big ? rdx(pNone, sNone, outN, nullptr, sc, e) : rdx(pZstd, sBig, out, nullptr, sc, e));
            });
            A->cuCtxSetCurrent(SX);
            worst = std::max(worst, o.secs);
            refusedAll += o.refused;
            if(o.secs > 20) slow++;
            std::string why;
            if(!sane(why)){ insane++; if(firstBad.empty()) firstBad = "call "+std::to_string(i)+" not sane: "+why; }
            if(!o.r){
                const bool right = write ? (big ? cpuReadsAs(wp, sNone, vNone) : cpuReadsAs(wp, sBig, vBig)) : (big ? holdsX(outN, vNone) : holdsX(out, vBig));
                if(right) rightN++;
                else{ bad++; if(firstBad.empty()) firstBad = "call "+std::to_string(i)+" wrong values"; }
            }
            else if(o.err.rfind("GPU: ", 0) == 0 && o.err.find("its work may still") == std::string::npos) failedN++;
            else{ bad++; if(firstBad.empty()) firstBad = "call "+std::to_string(i)+": "+o.err.substr(0, 200); }
        }
        char t[300];
        std::snprintf(t, sizeof t, "%d calls: %d right, %d a GPU error, %d wrong, %d over 20 s (slowest %.2f s), %d not sane; %ld refusals",
                      n, rightN, failedN, bad, slow, worst, insane, refusedAll);
        check(!bad && !slow && !insane, tag+(marked ? ": X marked, " : ": ")+"fuzz, each allocation refused with chance 0.3: "+t+(firstBad.empty() ? "" : "; "+firstBad));
    }
    else{ std::printf("FAIL  no refusal case %s\n", name.c_str()); return 1; }
    (void)outS2; (void)srcN; (void)srcOne;
    std::error_code ec;
    fs::remove_all(wp, ec);
    fs::remove_all(ws, ec);
    return failures ? 1 : 0;
}
std::vector<std::string> refuseNames(){
    return {"A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A8k", "A9", "W1", "W2", "W3", "W4", "W5", "W5k", "W6", "W6m", "W7", "W8",
            "B1", "B2", "C1", "C2", "C3", "C4", "C5", "C6", "C6b", "C7", "C8", "C9", "C9g", "C10", "D2"};
}
// Each refusal case in a process of its own, 300 s at most: their lines, counted
void refuseCases(const std::string &dir, const std::vector<std::string> &names){
    if(!fs::exists(startPath(dir, "none")+"/.zarray") && !makeStartArrays(dir)){ check(false, "the refusal cases' arrays could not be written"); return; }
    char self[4096] = {0};
    const ssize_t n = readlink("/proc/self/exe", self, sizeof self-1);
    if(n <= 0){ check(false, "the refusal cases: no /proc/self/exe"); return; }
    // (the cases whose read finds no GPU memory: also with reads kept off the CPU, where it gets the error)
    const std::set<std::string> both{"A1", "A7", "A8", "B1", "B2", "C1", "C4", "C5", "C8"};
    for(const std::string &name : names) for(const bool off : {false, true}){
        if(off && (!both.count(name) || !limitOn())) continue;
        const std::string cmd = std::string(off ? "CPPZARR_GPU_LIMIT=0 " : "")+"timeout 300 '"+std::string(self)+"' --refuse "+name+" '"+dir+"' 2>/dev/null";
        FILE* p = popen(cmd.c_str(), "r");
        if(!p){ check(false, "could not start refusal case "+name); continue; }
        char line[8192];
        int seen = 0;
        while(std::fgets(line, sizeof line, p)){
            std::fputs(line, stdout);
            if(!std::strncmp(line, "ok  ", 4)){ total++; seen++; }
            else if(!std::strncmp(line, "FAIL", 4)){ total++; failures++; seen++; }
            // (a case that says it is skipped whole)
            else if(std::string(line).rfind("note  "+name+" skipped", 0) == 0 || std::string(line).rfind("note  "+name+" (limit off) skipped", 0) == 0) seen++;
        }
        const int rc = pclose(p);
        std::fflush(stdout);
        if(!seen || (rc && WEXITSTATUS(rc) != 1)) check(false, "refusal case "+name+" ended with "+std::to_string(WEXITSTATUS(rc)));
    }
}
}  // namespace
