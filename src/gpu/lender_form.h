// The thread on which a GPU read asks its caller to lend it memory, and gives that back (GpuZarrScratch::Lender in
// gpureadzarr.h says what is asked and answered). The same file in cpp-zarr and in its sibling library cpp-tiff: Scratch is the
// library's struct, Inside its insideQuestion(). Internal to the library (not installed); in an unnamed namespace, so that no name
// of it is among the library's exports.
#ifndef LENDER_FORM_H
#define LENDER_FORM_H
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#if defined(__GLIBCXX__)
#include <cxxabi.h>
#endif
#if defined(__linux__) && defined(__GLIBC__)
#include <pthread.h>
#include <sched.h>
#endif
// A forced unwind (pthread_exit, a cancelled thread) is no C++ exception and has no object: libstdc++ matches it with a handler for
// abi::__forced_unwind & by a type of its own, and __cxa_begin_catch gives the handler a null pointer ("No sensible value to return",
// eh_catch.cc). The handlers below name no object and only throw on, so the null reference is never used; but it is bound, which the
// undefined-behavior sanitizer reports: not checked in the one function that has them (both names: in a template GCC 12 makes the
// check of null for either)
#if defined(__has_attribute)
#if __has_attribute(no_sanitize)
#define LENDER_FORM_FORCED_UNWIND __attribute__((no_sanitize("null", "alignment")))
#endif
#endif
#ifndef LENDER_FORM_FORCED_UNWIND
#define LENDER_FORM_FORCED_UNWIND
#endif

namespace {
// What only the thread that called the library can say: made first of all at its entry, before a call is handed to another thread
// (a forked child's), and passed on. context: goes into Need::callerContext
struct CallerFacts {
    void* context = nullptr;
    template <class Current> static CallerFacts here(Current current){ CallerFacts f; f.context = current(); return f; }
};

// A thread that is made or woken while OpenMP's threads still spin on every CPU, as they do for some ms after a parallel region, waits in
// line behind one of them, for up to 11 ms, where its caller, who waits for it, leaves a CPU free. So the caller puts it on its own CPU
// before it wakes it (bring), and the first thing the thread then does is to take back the CPUs it had (leave), those of its caller, so
// that no other thread that it starts is left with one. Both with the lock held under which the thread sees what it was woken for: whatever
// it was doing as its CPUs changed, it takes that lock before anything else, and has them all again then. Only the asking thread's CPUs
// ever change, never the caller's. A thread's set of CPUs is its own, not the process's. A failure is no error: the thread then waits in
// line as any other. If it cannot have its CPUs back it asks for all there are, of which the system gives those the process may use, and
// this is never done again in the process
#if defined(__linux__) && defined(__GLIBC__)
std::atomic<bool> callerCpuNever{false};
class CallerCpu {
public:
    // (t: running, and not yet past its last look at the lock: the call for a thread that has ended would change the caller's own CPUs in
    // some versions of glibc)
    void bring(std::thread &t){
        const int cpu = callerCpuNever.load() ? -1 : sched_getcpu();
        if(cpu < 0 || cpu >= CPU_SETSIZE || sched_getaffinity(0, sizeof all, &all) || CPU_COUNT(&all) < 2 || !CPU_ISSET(cpu, &all)) return;
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        moved = !pthread_setaffinity_np(t.native_handle(), sizeof one, &one) || moved;
    }
    void leave(){
        if(!moved) return;
        moved = false;
        if(!sched_setaffinity(0, sizeof all, &all)) return;
        callerCpuNever.store(true);
        for(int n = 0; n < CPU_SETSIZE; n++) CPU_SET(n, &all);
        sched_setaffinity(0, sizeof all, &all);
    }
private:
    cpu_set_t all;
    bool moved = false;
};
#else
struct CallerCpu { void bring(std::thread &){} void leave(){} };
#endif

// While one lives, pthread_cancel does not end the thread that made it: that takes effect afterwards, at its next cancellation point.
// (Elsewhere a cancelled thread runs no destructors: nothing to guard)
#if defined(__linux__) && defined(__GLIBC__)
class NoCancel {
public:
    NoCancel(){ pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &was); }
    ~NoCancel(){ int now; pthread_setcancelstate(was, &now); }
    NoCancel(const NoCancel&) = delete;
    NoCancel& operator=(const NoCancel&) = delete;
private:
    int was = PTHREAD_CANCEL_ENABLE;
};
#else
struct NoCancel { NoCancel(){} };
#endif

// Started at the first question, ended with the call. Never kept for the next one: a thread that lives on can hold the last trace of the
// program's objects (free-threaded Python: outputs outlived their function). Inside() is a flag of each thread, set while lend or back
// runs: a call that they make into the library must not wait for the one that waits for them. The object belongs to one thread, the
// one that made it: constructor, lend, claim, back and destructor.
// Lender::ending: lend or back may sleep for good, as a thread does that asks for Python's lock while Python ends. So while one of them
// runs, and never while first does, the caller's thread wakes every 20 ms and asks ending. Once that says yes, and no answer has come, the
// thread is left behind: the question was answered with nothing, or the pieces count as not given back, with the reason Ending; and this
// object asks nothing more. What the two threads share is freed by the later of them (Both); the Lender, and what it leads to, is the
// lender's to keep for good. Without ending a call never returns before lend or back has been left, also where their thread was ended.
// A caller's thread that is cancelled (pthread_cancel; on Linux QThread::terminate too) while in lend, back or the destructor ends only
// once it has left them. Unwound out of its wait for the other thread, it would lose pieces that were just lent, or wait for that
// thread's end for good. Pieces that are out then go back in the destructor.
// (By the system's clock, as a wait by the steady one needs a newer glibc: set back, it only makes a step longer)
template <class Scratch, bool &(*Inside)()> class LenderThread {
    typedef typename Scratch::Lender Lender;
    typedef typename Scratch::Need Need;
    typedef typename Scratch::Piece Piece;
    typedef typename Scratch::Offer Offer;
public:
    // first: the library's, on the new thread before the first question (its CUDA context and capture mode); once, and again at the next
    // question if it threw: that one's answer is 0 and its reason Threw, though the lender was not asked
    LenderThread(Lender &who, std::function<void()> first)
        : l(who), ending(who.size >= offsetof(Lender, ending) + sizeof who.ending ? who.ending : nullptr), before(std::move(first)) {}
    ~LenderThread(){
        const NoCancel whole;
        // (pieces out that nobody asked back, as after an exception between lend and back: before claim nothing of the read has touched
        // them; after it what the read did in them is not known)
        if(out){
            l.state = l.claim.load() == Scratch::InUse ? Scratch::MayRun : Scratch::Unused;
            l.reason = Scratch::Threw;
            back(l.state, Scratch::Threw);
        }
        if(!t.joinable()) return;                           // (none was started, or it was left behind)
        {
            std::lock_guard<std::mutex> g(b->m);
            if(!b->gone) b->cpu.bring(t);
            b->want = End;
        }
        b->cv.notify_all();
        t.join();
    }
    LenderThread(const LenderThread&) = delete;
    LenderThread& operator=(const LenderThread&) = delete;
    // 0: nothing; k: offer k-1, its pieces in p, which has eight places and is cleared first. As often as the library likes, one question
    // at a time: after one that only looked (Need::onlyLook: nothing is out then, whatever it answers), one answered with nothing (as
    // Unread) and one whose pieces are back. Not while pieces are out, nor once back has failed or the thread was ended: 0 and Threw then
    // (Ending once it was left behind), the lender not asked and claim left as it is, since the pieces before may still be in use
    uint64_t lend(const Need &n, Piece* p){
        const NoCancel whole;
        for(int i = 0; i < 8; i++) p[i] = Piece();
        if(out || lost){ l.reason = left ? Scratch::Ending : Scratch::Threw; return 0; }
        l.reason = Scratch::NoReason;
        l.claim.store(Scratch::Untouched);
        try{
            if(!b) b = std::make_shared<Both>(l, before);
            b->set(n);
            if(!t.joinable()){ const std::shared_ptr<Both> x = b; t = std::thread([x]{ run(*x); }); }
        }
        catch(...){ l.reason = Scratch::NoThread; return 0; }
        if(!ask(Lend)){ l.reason = left ? Scratch::Ending : Scratch::Threw; return 0; }
        const uint64_t got = b->got;
        for(int i = 0; i < 8; i++) p[i] = b->pieces[i];
        out = got != 0 && !n.onlyLook;
        if(got > n.count){                                  // (names no offer: what it took, if anything, goes back unused)
            if(out) back(Scratch::Unused, Scratch::Threw);
            l.reason = left ? Scratch::Ending : Scratch::Threw;
            return 0;
        }
        return got;
    }
    // Before the read queues anything that touches the pieces, its first copy to them and a memset too; again for each part, if it likes.
    // false: the lender has taken them back by itself (see Lender::claim): back(Unused, TakenBack), and on by the plan for a read
    // that was lent nothing. false too where nothing is out: before a question, after one that only looked, and once the pieces are back
    bool claim(){
        uint64_t was = Scratch::Untouched;
        return out && (l.claim.compare_exchange_strong(was, Scratch::InUse) || was == Scratch::InUse);
    }
    // For pieces that are out, once: with nothing out the lender is not called, and the answer is true: after a back that failed too, so
    // only the first answer says whether they are back. false: the thread was ended from outside or left behind, or back threw: the pieces
    // are not known to be back then, and this call asks no more
    bool back(const uint64_t state, const uint64_t reason){
        if(!out) return true;
        const NoCancel whole;
        out = false; b->st = state; b->why = reason;
        lost = !ask(Back);
        if(lost) l.reason = left ? Scratch::Ending : Scratch::Threw;
        return !lost;
    }
private:
    enum { Idle, Lend, Back, End };
    // What both threads touch, all of it under m but the call's own words: these are copies, as the read's are gone once it has left the
    // other thread behind, which may still look at them then. asked: lend or back runs; left: nobody waits for its answer any more
    struct Both {
        Both(Lender &who, const std::function<void()> &first) : l(who), before(first) {}
        void set(const Need &n){
            need = n;
            need.count = 0;
            for(; need.count < n.count && need.count < sizeof offers/sizeof offers[0]; need.count++) offers[need.count] = n.offers[need.count];
            need.offers = offers;
            for(Piece &p : pieces) p = Piece();
            got = 0;
        }
        Lender &l;
        const std::function<void()> before;
        std::mutex m; std::condition_variable cv; CallerCpu cpu;
        int want = Idle; bool ok = false, gone = false, asked = false, left = false;
        Need need = Need(); Offer offers[16]; Piece pieces[8];
        uint64_t got = 0, st = 0, why = 0;
    };
    bool ask(const int what){
        Both &x = *b;
        std::unique_lock<std::mutex> g(x.m);
        if(x.gone) return false;
        x.cpu.bring(t);
        x.want = what; x.ok = false;
        // (the thread, on this CPU now, would find the lock taken)
        g.unlock();
        x.cv.notify_all();
        g.lock();
        const auto answered = [&]{ return x.want == Idle || x.gone; };
        if(!ending) x.cv.wait(g, answered);
        else while(!x.cv.wait_until(g, std::chrono::system_clock::now() + std::chrono::milliseconds(20), answered)){
            if(!x.asked) continue;
            g.unlock();
            bool never = false;
            try{ never = ending(l.arg); }catch(...){}       // (as a no: thrown through here, the thread would never be told to end)
            g.lock();
            if(!never || answered()) continue;
            x.left = left = lost = true;
            t.detach();
            return false;
        }
        lost = lost || x.gone;
        return x.ok;
    }
    LENDER_FORM_FORCED_UNWIND static void run(Both &x){
        struct Gone { Both &x; ~Gone(){ { std::lock_guard<std::mutex> g(x.m); x.gone = true; } x.cv.notify_all(); } } gone_{x};
        bool begun = false;
        std::unique_lock<std::mutex> g(x.m);
        for(;;){
            x.cv.wait(g, [&]{ return x.want != Idle; });
            x.cpu.leave();
            const int w = x.want;
            if(w == End) return;
            g.unlock();
            bool fine = false;
            try{
                if(!begun){ if(x.before) x.before(); begun = true; }
                { std::lock_guard<std::mutex> a(x.m); x.asked = true; }
                struct In { ~In(){ Inside() = false; } } in;
                Inside() = true;
                if(w == Lend) x.got = x.l.lend(x.l.arg, &x.need, x.pieces); else x.l.back(x.l.arg, x.st, x.why);
                fine = true;
            }
#if defined(__GLIBCXX__)
            catch(abi::__forced_unwind &){ throw; }   // (Python before 3.13.8 ends a thread that asks for the GIL as it shuts down; from then on it sleeps for good)
#endif
            catch(...){ x.got = 0; }
            g.lock();
            x.asked = false;
            if(x.left) return;
            x.ok = fine;
            if(x.want != End) x.want = Idle;                // (End stays: nobody would say it again)
            x.cv.notify_all();
        }
    }
    Lender &l;
    bool (*const ending)(void*);
    const std::function<void()> before;
    std::shared_ptr<Both> b;
    std::thread t;
    bool out = false, lost = false, left = false;
};
}  // namespace
#endif
