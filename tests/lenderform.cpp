// The thread that asks the caller for GPU memory (src/gpu/lender_form.h), every way out of it, and its caller's thread's CUDA context;
// no GPU and no driver. The last line says what a question costs. (Where a thread that is ended from outside does not unwind, on
// macOS and Windows, those two ways are left out: GPU reads are for Linux.)
#include "gpureadzarr.h"
#include "gpu/lender_form.h"
#include <cstddef>
#include <cstdio>
#include <chrono>
#include <pthread.h>
#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <vector>
#include <new>
#include <initializer_list>
#include <string>
#if defined(__linux__) && defined(__GLIBC__)
#include <ctime>
#include <sys/wait.h>
#include <unistd.h>
#endif
// (GpuZarrScratch before it had a lender)
struct Old { void* base = nullptr; uint64_t bytes = 0; bool keep = false; uint64_t needed = 0, used = 0, least = 0; bool a = false, b = false, c = false; uint64_t reserved[8] = {}; };
static_assert(sizeof(Old) == sizeof(GpuZarrScratch), "same size");
static_assert(offsetof(GpuZarrScratch, lender) == offsetof(Old, reserved), "the first reserved place");
typedef GpuZarrScratch S;
static_assert(sizeof(S::Lender) == 112 && offsetof(S::Lender, ending) == 104 && offsetof(S::Lender, when) == 40 && offsetof(S::Lender, state) == 48 && offsetof(S::Lender, claim) == 96, "Lender's layout");
static bool &insideQuestion(){ static thread_local bool in = false; return in; }
static_assert(sizeof(S::Need) == 80 && offsetof(S::Need, restReads) == 56 && offsetof(S::Need, onlyLook) == 64 && offsetof(S::Need, zeroMs) == 72, "Need's layout");
typedef LenderThread<S, insideQuestion> Asker;
#if defined(__linux__) && defined(__GLIBC__)
static cpu_set_t cpus(){ cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0, sizeof s, &s); return s; }
static bool sameCpus(const cpu_set_t &a, const cpu_set_t &b){ return CPU_EQUAL(&a, &b); }
#else
struct cpu_set_t {}; static cpu_set_t cpus(){ return {}; } static bool sameCpus(const cpu_set_t&, const cpu_set_t&){ return true; }
#endif
// (the CPUs that the asking thread has in its caller's functions, and which thread it is)
static cpu_set_t inside; static std::thread::id asker; static std::vector<std::thread::id> askers;
#ifdef __linux__
static const bool unwinds = true;
#else
static const bool unwinds = false;
#endif
static int how = 0, backs = 0, bad = 0; static uint64_t lastState = 0; static void* seen = nullptr;
static void*& current(){ static thread_local void* c = nullptr; return c; }   // (as cuCtxGetCurrent: one for each thread)
static bool inLend = false, inBack = false; static uint64_t asks = 0, claimSeen = 0; static bool cleared = false;
static S::Lender* lent = nullptr;
static uint64_t lend(void*, const S::Need* n, S::Piece* p){
    asks++; cleared = true; for(int i = 0; i < 8; i++) cleared = cleared && !p[i].base && !p[i].bytes;
    inLend = insideQuestion(); seen = n->callerContext; inside = cpus(); asker = std::this_thread::get_id(); askers.push_back(asker);
    if(how == 1) throw 5;
    if(how == 2) pthread_exit(nullptr);
    if(how == 3) return 0;
    if(how == 9){ lent->reason = S::Unread; how = 0; return 0; }
    p[0] = {(void*)64, n->offers[0].bytes};
    return how == 8 ? 9 : 1;
}
static uint64_t lastReason = 0;
static void back(void*, uint64_t s, uint64_t why){ backs++; inBack = insideQuestion(); claimSeen = lent ? lent->claim.load() : 0; lastState = s; lastReason = why; inside = cpus(); askers.push_back(std::this_thread::get_id()); if(how == 4) throw 6; if(how == 5) pthread_exit(nullptr); }
// (a lender whose thread stays in lend (in 0) or in back (1) until go, with an ending that says yes from ends on)
struct Late { S::Lender l; int in = 0, asked = 0, backs = 0; std::atomic<bool> inside{false}, ends{false}, go{false}; std::atomic<int> never{0}; std::atomic<uint64_t> read{0}; std::atomic<char> used[4096] = {}; };
static void stay(Late &x){ x.inside = true; while(!x.go.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1)); for(auto &c : x.used) c++; }
static uint64_t lateLend(void* a, const S::Need* n, S::Piece* p){ Late &x = *(Late*)a; x.asked++; if(x.in == 0) stay(x); x.read = n->offers[0].bytes + n->count; p[0] = {(void*)64, n->offers[0].bytes}; return n->count; }
static void lateBack(void* a, uint64_t, uint64_t){ Late &x = *(Late*)a; x.backs++; if(x.in == 1) stay(x); }
static bool lateEnding(void* a){ Late &x = *(Late*)a; if(!x.ends.load()) return false; x.never++; return true; }
struct EndsWith { std::atomic<bool> &dead; ~EndsWith(){ dead = true; } };
#define CHECK(x) do{ if(!(x)){ bad++; std::printf("FAILED line %d: %s\n", __LINE__, #x); } }while(0)
#if defined(__linux__) && defined(__GLIBC__)
// The reading thread is cancelled (pthread_cancel, as QThread::terminate does) while a question or the return is out, or between them. It
// ends, and not before the lender's function has been left; pieces that were lent go back once, with the state that says what the read did
struct Cut {
    enum Where { Lends, LendsNothing, Backs, Between, BetweenClaimed, AtTheEnd, LendsAsked, BacksAsked, Off };
    // (Asked: with an ending, which says no. Off: in lend, in a program that has switched cancelling off for that thread: it stays off, and the read goes on)
    S::Lender l; Where where = Lends;
    std::atomic<bool> here{false}, sent{false};
    std::atomic<int> lends{0}, backs{0}, came{0}, noes{0}, unwound{-1}, closed{0};
    bool off = true;
    uint64_t state = 0, why = 0;
};
static void cutNap(const int ms){ timespec t{0, ms*1000000L}; nanosleep(&t, nullptr); }
// (whether the thread that asks can be cancelled now)
static bool cutOpen(){ int was, now; pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &was); pthread_setcancelstate(was, &now); return was == PTHREAD_CANCEL_ENABLE; }
// (in the lender's function until the reading thread is cancelled, and 30 ms more, in which it would end if it could; 5 s at the most)
static void cutStay(Cut &x){
    x.here = true;
    for(int i = 0; i < 5000 && !(x.sent.load() && (!x.l.ending || x.noes.load())); i++) cutNap(1);
    cutNap(30);
}
static uint64_t cutLend(void* a, const S::Need* n, S::Piece* p){
    Cut &x = *(Cut*)a; x.lends++; x.closed += !cutOpen();
    if(x.where == Cut::Lends || x.where == Cut::LendsNothing || x.where == Cut::LendsAsked || x.where == Cut::Off) cutStay(x);
    x.came++;
    if(x.where == Cut::LendsNothing) return 0;
    p[0] = {(void*)64, n->offers[0].bytes};
    return 1;
}
static void cutBack(void* a, uint64_t s, uint64_t why){
    Cut &x = *(Cut*)a; x.backs++; x.closed += !cutOpen(); x.state = s; x.why = why;
    if(x.where == Cut::Backs || x.where == Cut::AtTheEnd || x.where == Cut::BacksAsked) cutStay(x);
    x.came++;
}
static bool cutNo(void* a){ ((Cut*)a)->noes++; return false; }
static void* cutRead(void* a){
    Cut &x = *(Cut*)a;
    int was;
    if(x.where == Cut::Off) pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &was);
    {
        S::Need n{}; const S::Offer o{4096, 1, 1}; n.offers = &o; n.count = 1; S::Piece p[8];
        Asker t(x.l, []{});
        // (goes before the object: how many of the lender's functions had been left as the reading thread began to end)
        struct First { Cut &x; ~First(){ x.unwound = x.came.load(); } } first{x};
        const uint64_t got = t.lend(n, p);
        x.off = !cutOpen();
        pthread_testcancel();
        if(got && x.where != Cut::Between) t.claim();
        // (not ended in a sleep: the thread sanitizer sees none of that thread's locks after that, whoever takes them)
        if(x.where == Cut::Between || x.where == Cut::BetweenClaimed){ x.here = true; while(!x.sent.load()) std::this_thread::yield(); pthread_testcancel(); }
        if(got && x.where != Cut::AtTheEnd) t.back(S::Used, S::NoReason);
        x.off = x.off && !cutOpen();
        pthread_testcancel();
    }
    x.off = x.off && !cutOpen();
    if(x.where == Cut::Off) pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, &was);
    pthread_testcancel();
    return nullptr;
}
// (what is wrong, or nothing. A thread counts as standing after 20 s)
static std::string cutOnce(const Cut::Where where){
    Cut &x = *new Cut;                                      // (a thread that stands may still look at it)
    x.where = where; x.l.arg = &x; x.l.lend = cutLend; x.l.back = cutBack; if(where == Cut::LendsAsked || where == Cut::BacksAsked) x.l.ending = cutNo;
    pthread_t r;
    if(pthread_create(&r, nullptr, cutRead, &x)) return "no thread";
    for(int i = 0; i < 20000 && !x.here.load(); i++) cutNap(1);
    pthread_cancel(r);
    x.sent = true;
    timespec until; clock_gettime(CLOCK_REALTIME, &until); until.tv_sec += 20;
    void* end = nullptr;
    if(pthread_timedjoin_np(r, &end, &until)) return "the reading thread still stands after 20 s";
    const bool lent = where != Cut::LendsNothing, used = where == Cut::Backs || where == Cut::BacksAsked || where == Cut::Off, claimed = where == Cut::BetweenClaimed || where == Cut::AtTheEnd;
    const uint64_t state = used ? S::Used : claimed ? S::MayRun : S::Unused, why = used ? S::NoReason : S::Threw;
    std::string w;
    if(end != PTHREAD_CANCELED) w += "the cancel had no effect; ";
    if(x.lends != 1 || x.backs != (lent ? 1 : 0)) w += "asked "+std::to_string(x.lends)+" times, given back "+std::to_string(x.backs)+" times; ";
    else if(lent && (x.state != state || x.why != why)) w += "given back as "+std::to_string(x.state)+", "+std::to_string(x.why)+", not "+std::to_string(state)+", "+std::to_string(why)+"; ";
    if(x.unwound != (used ? 2 : 1)) w += "the reading thread began to end with "+std::to_string(x.unwound)+" of the lender's functions left, not "+std::to_string(used ? 2 : 1)+"; ";
    if(x.closed) w += "the lender's thread cannot be cancelled; ";
    if(where == Cut::Off && !x.off) w += "cancelling was switched on again; ";
    if(x.l.ending && !x.noes) w += "ending was not asked; ";
    delete &x;
    return w;
}
// Each in a process of its own, so that one that stands or dies is a failure here, and the others are still looked at
static int cutRows(){
    static const char* const names[] = {"in lend, which lends", "in lend, which lends nothing", "in back", "between lend and back", "between them, after claim", "in the back of the destructor", "in lend, with an ending", "in back, with an ending", "in lend, but switched off"};
    int bad = 0;
    for(int i = 0; i < 9; i++){
        std::fflush(stdout);
        const pid_t child = fork();
        if(!child){
            alarm(120);
            std::string w;
            for(int k = 0; k < 5 && w.empty(); k++) w = cutOnce((Cut::Where)i);
            if(!w.empty()) std::printf("FAILED reading thread cancelled %s: %s\n", names[i], w.c_str());
            std::fflush(stdout);
            _exit(w.empty() ? 0 : 1);
        }
        int s = 0;
        const bool ended = child > 0 && waitpid(child, &s, 0) == child;
        if(!ended || WIFSIGNALED(s)) std::printf("FAILED reading thread cancelled %s: %s %d\n", names[i], ended ? "its process was ended by signal" : "no process", ended ? WTERMSIG(s) : 0);
        bad += !ended || s != 0;
    }
    std::printf("reading thread cancelled: %d of 9 rows ok\n", 9-bad);
    return bad;
}
#else
static int cutRows(){ return 0; }
#endif
int main(){
    // (before any question: the caller's CPUs, which none may change)
    const cpu_set_t own = cpus();
    for(how = 0; how < 6; how++){
        if((how == 2 || how == 5) && !unwinds) continue;
        S::Lender l; l.lend = lend; l.back = back; backs = 0;
        S::Need n{}; const S::Offer o{4096, 1, 1}; n.size = sizeof n; n.offers = &o; n.count = 1; S::Piece p[8];
        bool returned = true; uint64_t got;
        { Asker t(l, []{}); got = t.lend(n, p); if(got) returned = t.back(S::Used, 0); }
        CHECK(inLend && !insideQuestion());
        if(how == 0) CHECK(got == 1 && backs == 1 && returned && inBack && p[0].bytes == 4096);   // (Inside() in back too)
        if(how == 1) CHECK(got == 0 && backs == 0 && l.reason == S::Threw);
        if(how == 2) CHECK(got == 0 && backs == 0 && l.reason == S::Threw);
        if(how == 3) CHECK(got == 0 && backs == 0 && l.reason == S::NoReason);
        if(how >= 4) CHECK(got == 1 && backs == 1 && !returned && l.reason == S::Threw);
        if(backs) CHECK(lastState == S::Used);
    }
    const S::Offer one{4096, 1, 1};
    {   // what runs before the question throws: nothing asked, nothing back, and the process lives
        how = 6; backs = 0; inLend = false; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; uint64_t got;
        { Asker t(l, []{ throw 7; }); got = t.lend(n, p); }
        CHECK(got == 0 && backs == 0 && !inLend && l.reason == S::Threw);
    }
    // Pieces out whose holder ends by an exception go back once: unused before claim, or if their lender has taken them back; after claim
    // as in use
    for(const int touched : {0, 1, 2}){
        how = 7; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; bool caught = false;
        try{
            Asker t(l, []{});
            if(t.lend(n, p)){
                if(touched == 1) CHECK(t.claim());
                uint64_t was = S::Untouched;
                if(touched == 2) CHECK(l.claim.compare_exchange_strong(was, S::TakenByLender) && !t.claim());
                throw std::bad_alloc();
            }
        }
        catch(const std::bad_alloc&){ caught = true; }
        CHECK(caught && backs == 1 && lastState == (touched == 1 ? S::MayRun : S::Unused) && l.state == lastState && l.reason == S::Threw);
    }
    {   // the library and the lender both want the pieces: one of them wins, whichever comes first, and for good
        how = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        Asker t(l, []{});
        for(int i = 0; i < 2000; i++){
            backs = 0;
            CHECK(t.lend(n, p) == 1 && l.claim.load() == S::Untouched);
            std::atomic<int> at{0}; bool keeper = false;
            std::thread k([&]{ at++; while(at.load() < 2){} uint64_t was = S::Untouched; keeper = l.claim.compare_exchange_strong(was, S::TakenByLender); });
            at++; while(at.load() < 2){}
            for(std::atomic<int> spin{0}; spin.load() < i % 40; spin++){}
            const bool mine = t.claim();
            k.join();
            CHECK(mine != keeper && t.claim() == mine);
            CHECK(t.back(mine ? S::Used : S::Unused, mine ? S::NoReason : S::TakenBack) && backs == 1);
        }
    }
    {   // a question that only looks leaves nothing out; one answered Unread is put again; all on one thread, which has its caller's CPUs in
        // each, and whose caller keeps its own. What the library runs before the first is run once
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; lent = &l; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; int begun = 0;
        askers.clear();
        {
            Asker t(l, [&]{ begun++; });
            n.onlyLook = 1;
            CHECK(t.lend(n, p) == 1 && backs == 0 && sameCpus(inside, own) && sameCpus(cpus(), own));
            n.onlyLook = 0; how = 9;
            CHECK(t.lend(n, p) == 0 && l.reason == S::Unread && backs == 0 && sameCpus(inside, own) && sameCpus(cpus(), own));
            CHECK(t.lend(n, p) == 1 && l.reason == S::NoReason && t.claim() && sameCpus(inside, own));
            inside = cpu_set_t();
            CHECK(t.back(S::Used, 0) && backs == 1 && sameCpus(inside, own) && sameCpus(cpus(), own));
            n.onlyLook = 1; how = 8;
            CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && backs == 1);
        }
        CHECK(backs == 1 && begun == 1 && askers.size() == 5 && std::count(askers.begin(), askers.end(), askers[0]) == 5);
        lent = nullptr;
    }
    {   // with nothing out the pieces are nobody's to claim, and giving them back once more does not reach the lender
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(l, []{});
            CHECK(!t.claim() && t.back(S::Used, 0) && backs == 0);
            n.onlyLook = 1; CHECK(t.lend(n, p) == 1 && !t.claim() && t.back(S::Used, 0) && backs == 0); n.onlyLook = 0;
            how = 3; CHECK(t.lend(n, p) == 0 && !t.claim() && t.back(S::Unused, 0) && backs == 0);
            how = 0; CHECK(t.lend(n, p) == 1 && t.claim() && t.claim() && t.back(S::Used, 0) && backs == 1);
            CHECK(!t.claim() && t.back(S::MayRun, 0) && backs == 1 && lastState == S::Used);
            CHECK(t.lend(n, p) == 1 && t.claim() && t.back(S::Used, 0) && backs == 2);
        }
        CHECK(backs == 2);
    }
    {   // what runs before the question throws once: the next question runs it again
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; int begun = 0;
        { Asker t(l, [&]{ if(!begun++) throw 7; }); CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && t.lend(n, p) == 1 && t.back(S::Used, 0)); }
        CHECK(begun == 2 && backs == 1);
    }
    for(const int h : {4, 5}){   // back throws, or its thread is ended there: the pieces may still be in use, so nothing more is asked, and claim stays
        if(h == 5 && !unwinds) continue;
        how = h; backs = 0; asks = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(l, []{});
            CHECK(t.lend(n, p) == 1 && t.claim() && !t.back(S::Used, 0) && l.reason == S::Threw);
            how = 0; l.reason = S::NoReason;
            CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && asks == 1 && l.claim.load() == S::InUse && !t.claim() && t.back(S::Used, 0));
        }
        CHECK(backs == 1);
    }
    {   // a question with pieces still out: not asked, and the pieces stay the read's; no lender can take them meanwhile
        how = 0; backs = 0; asks = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(l, []{});
            CHECK(t.lend(n, p) == 1 && t.claim() && t.lend(n, p) == 0 && l.reason == S::Threw && asks == 1);
            uint64_t was = S::Untouched;
            CHECK(!l.claim.compare_exchange_strong(was, S::TakenByLender) && was == S::InUse && t.back(S::Used, 0) && backs == 1);
            CHECK(t.lend(n, p) == 1 && asks == 2 && t.back(S::Unused, 0));
        }
        CHECK(backs == 2);
    }
    if(unwinds){   // lend's thread ended from outside: nothing more is asked in this call
        how = 2; backs = 0; asks = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(l, []{}); CHECK(t.lend(n, p) == 0 && l.reason == S::Threw); how = 0; l.reason = S::NoReason; l.claim.store(S::InUse); CHECK(t.lend(n, p) == 0 && l.reason == S::Threw && asks == 1 && l.claim.load() == S::InUse); }
        CHECK(backs == 0);
    }
    {   // the pieces' places are cleared before each question; and pieces claimed, looked at and not used go back as unused with claim InUse:
        // back must return them, since only TakenByLender says that nothing is left
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; lent = &l; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        for(S::Piece &q : p){ q.base = (void*)8; q.bytes = 9; }
        {
            Asker t(l, []{});
            CHECK(t.lend(n, p) == 1 && cleared && t.claim() && t.back(S::Unused, S::TooSmall) && claimSeen == S::InUse && lastReason == S::TooSmall);
            CHECK(t.lend(n, p) == 1 && cleared && t.back(S::Unused, S::NoRoom) && claimSeen == S::Untouched);
        }
        CHECK(backs == 2); lent = nullptr;
    }
    {   // nothing to run before the first question
        how = 0; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(l, nullptr); CHECK(t.lend(n, p) == 1 && t.back(S::Used, 0)); }
        CHECK(backs == 1);
    }
    {   // an answer that names no offer
        how = 8; backs = 0; S::Lender l; l.lend = lend; l.back = back; S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8]; uint64_t got;
        { Asker t(l, []{}); got = t.lend(n, p); }
        CHECK(got == 0 && backs == 1 && lastState == S::Unused && l.reason == S::Threw);
    }
    for(const bool handedOver : {false, true}){   // a read handed to another thread at the library's entry, as in a forked child
        how = 0; S::Lender l; l.lend = lend; l.back = back; void* const own = (void*)0x51; current() = own;
        const auto entry = [&]{
            const auto at = []{ return current(); };
            const CallerFacts facts = CallerFacts::here(at);
            const auto read = [&]{ S::Need n{}; n.offers = &one; n.count = 1; n.callerContext = facts.context; S::Piece p[8]; Asker t(l, []{}); if(t.lend(n, p)) t.back(S::Used, 0); };
            if(handedOver) std::thread(read).join(); else read();
        };
        entry();
        CHECK(seen == own);
        current() = nullptr;
    }
    // Lender::ending: a thread that never comes back from lend, or from back, is left behind, once ending says so and only while one of the
    // two runs; what it still touches lives on, and what it answers later is nobody's
    for(const int at : {0, 1, 2, 3}){                       // (in lend; in back; in lend, which comes back with pieces; in back, which comes back)
        Late* const late = new Late;                        // (kept for good, as the wrapper keeps it: freed below, once its thread is known to be gone)
        late->in = at % 2; late->l.arg = late; late->l.lend = lateLend; late->l.back = lateBack; late->l.ending = lateEnding;
        std::atomic<bool> dead{false};
        {
            S::Need n{}; S::Offer o{4096, 1, 1}; n.offers = &o; n.count = 1; S::Piece p[8];
            const std::shared_ptr<EndsWith> guard(new EndsWith{dead});   // (freed with the last copy of the library's first step: with what the threads share)
            Asker t(late->l, [guard]{});
            std::thread bell([&]{ while(!late->inside.load()) std::this_thread::yield(); std::this_thread::sleep_for(std::chrono::milliseconds(30)); late->ends = true; });
            const uint64_t got = t.lend(n, p);
            if(at % 2 == 0){ CHECK(!got && late->l.reason == S::Ending && !p[0].base && !t.claim() && t.back(S::Used, 0)); }
            else{ CHECK(got == 1 && t.claim() && !t.back(S::Used, 0) && late->l.reason == S::Ending && !t.claim()); }
            late->l.reason = S::NoReason;
            CHECK(!t.lend(n, p) && late->l.reason == S::Ending && late->asked == 1);
            bell.join();
            // (the read's own question and places are its own again)
            o.bytes = 7; n.count = 0; p[0].bytes = 5;
            if(at >= 2){ late->go = true; for(int i = 0; i < 500 && !late->read.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10)); std::this_thread::sleep_for(std::chrono::milliseconds(20)); CHECK(p[0].bytes == 5 && late->read == 4097); }
        }
        CHECK((at >= 2 || !dead.load()) && late->never.load() >= 1);     // (still in use by the thread left behind)
        late->go = true;
        for(int i = 0; i < 500 && !dead.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
        CHECK(dead.load() && late->read == 4097 && late->backs == at % 2);        // (gone with it; pieces that came too late are not given back)
        delete late;
    }
    {   // ending says yes from the start: the library's first step is waited for to its end all the same, and a lender that answers within a step is heard. Only where the reading
        // thread looks in the moment between the two is it left behind, as above. That is frequent where one tick of the system's clock wakes both threads: so steps of several
        // lengths, until one is heard. Either way nothing is half done
        int heard = 0;
        for(int k = 0; k < 20 && !heard; k++){
            Late* const late = new Late;
            late->l.arg = late; late->l.lend = lateLend; late->l.back = lateBack; late->l.ending = lateEnding; late->in = 9; late->ends = true;
            std::atomic<bool> dead{false}, step{false};
            bool lent = false;
            {
                S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
                const std::shared_ptr<EndsWith> guard(new EndsWith{dead});
                Asker t(late->l, [guard, &step, k]{ std::this_thread::sleep_for(std::chrono::milliseconds(90+7*k)); step = true; });
                lent = t.lend(n, p) == 1;
                CHECK(step.load());
                if(!lent) CHECK(late->l.reason == S::Ending && late->never.load() == 1 && !p[0].base && !t.claim() && t.back(S::Used, 0));
                else{
                    CHECK(late->l.reason == S::NoReason && p[0].base && t.claim());
                    if(t.back(S::Used, 0)) heard++;
                    else CHECK(late->l.reason == S::Ending);
                }
            }
            for(int i = 0; i < 500 && !dead.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            CHECK(dead.load() && late->asked == 1 && late->backs == (lent ? 1 : 0));
            if(dead.load()) delete late;
        }
        CHECK(heard == 1);
    }
    {   // an answer that comes while ending is asked is taken, though it says yes: the lock is free meanwhile
        Late late; late.l.arg = &late; late.l.lend = lateLend; late.l.back = lateBack; late.in = 0; late.l.ending = [](void* a){ Late &x = *(Late*)a; x.never++; x.go = true; std::this_thread::sleep_for(std::chrono::milliseconds(200)); return true; };
        S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(late.l, []{}); CHECK(t.lend(n, p) == 1 && late.l.reason == S::NoReason && p[0].base && t.claim() && t.back(S::Used, 0) && late.never.load() == 1 && late.backs == 1); }
    }
    for(const int in : {0, 1}){   // ending throws every time: the answer is waited for, in lend as in back, and the thread ends with the read
        Late late; late.l.arg = &late; late.l.lend = lateLend; late.l.back = lateBack; late.in = in; late.l.ending = [](void* a) -> bool { Late &x = *(Late*)a; if(++x.never >= 3) x.go = true; throw 7; };
        S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(late.l, []{}); CHECK(t.lend(n, p) == 1 && p[0].base && t.claim() && t.back(S::Used, 0) && late.l.reason == S::NoReason && late.never.load() >= 3 && late.backs == 1); }
    }
    {   // ending throws: as a no, it is asked again; the read is left behind once it says yes
        Late late; late.l.arg = &late; late.l.lend = lateLend; late.l.back = lateBack; late.in = 0; late.l.ending = [](void* a){ Late &x = *(Late*)a; if(++x.never < 3) throw 7; return true; };
        S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(late.l, []{}); CHECK(!t.lend(n, p) && late.l.reason == S::Ending && late.never.load() == 3); }
        late.go = true; for(int i = 0; i < 500 && !late.read.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10)); std::this_thread::sleep_for(std::chrono::milliseconds(20)); CHECK(late.read.load() == 4097);
    }
    {   // an answer that names no offer, whose back never comes back: Ending, not Threw; and the places are empty after a question that isn't put
        Late late; late.l.arg = &late; late.l.lend = [](void* a, const S::Need* n, S::Piece* p){ Late &x = *(Late*)a; x.asked++; p[0] = {(void*)64, 4096}; return n->count + 1; }; late.l.back = lateBack; late.l.ending = lateEnding; late.in = 1; late.ends = true;
        S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        { Asker t(late.l, []{}); CHECK(!t.lend(n, p) && late.l.reason == S::Ending && late.backs == 1); p[0] = {(void*)64, 4096}; CHECK(!t.lend(n, p) && !p[0].base && !p[0].bytes && late.asked == 1 && late.l.reason == S::Ending); }
        late.go = true; for(int i = 0; i < 500 && !late.used[4095]; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10)); std::this_thread::sleep_for(std::chrono::milliseconds(20)); CHECK(late.used[4095] == 1);
    }
    // Reads after one whose lender was left behind, in lend and in back, with other lenders: as in a process where none was
    for(const int in : {0, 1}){
        Late late; late.l.arg = &late; late.l.lend = lateLend; late.l.back = lateBack; late.l.ending = lateEnding; late.in = in; late.ends = true;
        const auto many = [](){
            std::vector<uint64_t> got;
            for(int i = 0; i < 100; i++){
                Late now; now.in = 9; now.l.arg = &now; now.l.lend = lateLend; now.l.back = lateBack; now.l.ending = i % 2 ? lateEnding : nullptr;
                S::Need n{}; const S::Offer o{4096+(uint64_t)i, 1, 1}; n.offers = &o; n.count = 1; S::Piece p[8];
                Asker t(now.l, []{});
                got.push_back(t.lend(n, p));
                for(const uint64_t v : {(uint64_t)p[0].base, (uint64_t)p[0].bytes, (uint64_t)t.claim()}) got.push_back(v);
                got.push_back(t.back(S::Used, 0));
                for(const uint64_t v : {(uint64_t)now.l.reason, (uint64_t)now.asked, (uint64_t)now.backs}) got.push_back(v);
            }
            return got;
        };
        const std::vector<uint64_t> before = many();
        S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        {
            Asker t(late.l, []{});
            const uint64_t got = t.lend(n, p);
            if(in) CHECK(got == 1 && t.claim() && !t.back(S::Used, 0)); else CHECK(!got);
            CHECK(late.l.reason == S::Ending && many() == before);
        }
        CHECK(many() == before);
        late.go = true; for(int i = 0; i < 500 && !late.used[4095]; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10)); std::this_thread::sleep_for(std::chrono::milliseconds(20));
        CHECK(late.used[4095] == 1 && many() == before);
    }
    {   // a lender built before ending was there: its bytes are not looked at
        Late late; late.l.size = 104; late.l.arg = &late; late.l.lend = lateLend; late.l.back = lateBack; late.l.ending = lateEnding; late.in = 0; late.ends = true;
        S::Need n{}; n.offers = &one; n.count = 1; S::Piece p[8];
        std::thread bell([&]{ std::this_thread::sleep_for(std::chrono::milliseconds(80)); late.go = true; });
        { Asker t(late.l, []{}); CHECK(t.lend(n, p) == 1 && t.back(S::Used, 0) && late.never.load() == 0); }
        bell.join();
    }
    bad += cutRows();
    how = 0;
    std::vector<double> us;
    for(int i = 0; i < 3000; i++){
        S::Lender l; l.lend = lend; l.back = back; S::Need n{}; S::Piece p[8]; const S::Offer o{1, 1, 1}; n.offers = &o; n.count = 1;
        const auto t0 = std::chrono::steady_clock::now();
        { Asker t(l, []{}); if(t.lend(n, p)) t.back(S::Used, 0); }
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-t0).count());
    }
    std::sort(us.begin(), us.end());
    std::printf("%s; thread, question and return: median %.0f us, 95 %% %.0f us\n", bad ? "FAILED" : "all ways out ok", us[1500], us[2850]);
    return bad;
}
