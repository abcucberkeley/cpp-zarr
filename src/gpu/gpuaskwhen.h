#ifndef GPUASKWHEN_H
#define GPUASKWHEN_H
// When a GPU read that is short of GPU memory asks its caller for idle memory, and why not; and what it tells the forecast afterwards
// (borrowforecast.h): the clock of the read's own time, and what is learnt for each codec in a context. When a question may be put again after one
// in vain, and whether the gain is worth what a look takes, is the lender's to know. Nothing here calls the driver,
// touches a buffer or asks anybody: the reader says how things stand (Facts, Read) and does what it is told (Decision). A question is
// about one part, so that a read may ask for each of its parts
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "gpuask.h"
#include "questioncosts.h"
// (hidden as in gpureadzarr.cpp)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif

namespace gpuaskwhen {
namespace forecast = gpuask::forecast;
typedef std::chrono::steady_clock::time_point Time;
inline double msBetween(const Time a, const Time b){ return std::chrono::duration<double, std::milli>(b-a).count(); }

// ---- The switch, CPPZARR_GPU_ASK (for the tests): never (as if nobody could lend anything), always (wherever there is a way to run in lent
// memory), forecast (where that is told to be faster). Any other word is never. Not set: forecast where the caller can lend, and never where it
// cannot, so that such a call spends no time on the question
enum class Switch { Never, Always, Forecast };
inline Switch switchOf(const char* const word, const bool lends){
    return !word ? (lends ? Switch::Forecast : Switch::Never) : !std::strcmp(word, "always") ? Switch::Always : !std::strcmp(word, "forecast") ? Switch::Forecast : Switch::Never;
}

// ---- The question

// How the read is done without lent memory (OnePart: each part whole, but one at a time, for want of room for two)
enum class Own { Whole, OnePart, Rounds, SmallerParts, Cpu, Fails };

// Why nobody is asked, in the order in which it is looked at
enum class Why {
    Asks = 0, NoLender, SwitchedOff, Inside, OtherContext, Capture, HasRoom,
    Gds, NoNvcomp, NothingToDecode, TwoCodecs, SetAside, OtherCalls, BuffersWait, Turn, Waited, StartToCome,
    NotFailing, NoPrice, NoOffer, NotFaster, InVain, OthersRan, Whys
};
inline const char* words(const Why w){
    static const char* const all[(int)Why::Whys] = {
        "asks", "nobody lends", "switched off", "inside another read's question", "the program is in another CUDA context",
        "the stream is being captured", "it has room", "GPUDirect Storage", "no nvCOMP", "nothing for nvCOMP", "two codecs in one part",
        "GPU work was set aside", "another call is under way", "buffers wait to be freed", "it holds its turn, or waits for it", "it waited for another call",
        "nvCOMP has not started", "it does not fail without", "no forecast for its chunks", "no way in lent memory",
        "not told to be faster", "the last question was in vain, too short a time ago", "the program's other threads ran at the last two questions, too short a time ago"};
    return w >= Why::Asks && w < Why::Whys ? all[(int)w] : "";
}

// How things stand at the question
struct Facts {
    bool lender = false;         // a caller that can lend
    Switch ask = Switch::Never;
    bool pauses = true;          // after questions in vain nobody is asked for a while, whichever way the lender wants to be asked (not with CPPZARR_GPU_ASK=always)
    bool onlyElseFails = false;  // (the lender's wish: only a read that would fail)
    int kind = 0;                // which of the lender's allocators is asked (0 to 3)
    bool inside = false;         // the call was made by a lender that is being asked
    bool otherContext = false;   // the thread that called the library was in another CUDA context than the outputs'
    bool capture = false;        // the caller's stream is being captured into a graph
    bool gds = false;            // the stored bytes go to the GPU by GPUDirect Storage
    bool nvcomp = true;          // nvCOMP is there and runs on this GPU
    bool setAside = false;       // GPU work was once set aside on this GPU
    bool otherCalls = false;     // another call is under way in the context
    bool buffersWait = false;    // buffers wait there to be freed
    bool turn = false;           // the read holds its turn, or wants it, for its set-up or a part: a lender must find no lock of the library's held
    bool waited = false;         // the read waited for another call: at its entry, for its turn, for the lock of the context's growth
    bool started = true;         // the part's decompressors have started in the context
};

// Batches of one call of nvCOMP each, one after another
struct Batches {
    std::vector<forecast::Batch> batch;
    int inFlight = 1;
    // (valid while this object is)
    forecast::Plan plan() const { forecast::Plan p; p.batches = batch.data(); p.count = (int)batch.size(); p.inFlight = inFlight; return p; }
};
// n batches alike that hold so much in all
inline Batches alike(const double stored, const double decoded, const double frames, const double units, const size_t n){
    const double k = (double)std::max<size_t>(n, 1);
    forecast::Batch one;
    one.stored = stored/k; one.decoded = decoded/k; one.frames = frames/k; one.units = units/k;
    one.times = (int)std::max<size_t>(n, 1);
    Batches b;
    b.batch.push_back(one);
    return b;
}
// A part of the read, as it is cut: its chunks, and what they hold stored and decoded
struct PartOf { size_t chunks = 0; double stored = 0, decoded = 0; size_t times = 0; };   // (times: its batches by the read's own way, 0: not known)
// The whole read's batches where its first part is done in n: every part in its own, one at the least. How the later ones will be cut is not known before
// their files are read, so they are told on the side that makes borrowing look slower than it is, not faster: in lent memory what their bytes, and whole
// chunks, take, rounded up, and by the read's own way one fewer than that (or than times says, where it is known what they are cut to). Files that hold much
// less than the first part's can still take fewer by its own way than told.
// decoded, frames, units: the first part's for nvCOMP, which the later ones are taken to be like, byte for byte
inline Batches byParts(const std::vector<PartOf> &parts, const double decoded, const double frames, const double units, const size_t n, const bool lent){
    const auto up = [](const double v){ return (size_t)std::ceil(v*(1-1e-9)); };
    Batches b;
    const PartOf &first = parts[0];
    const size_t mine = std::max<size_t>(1, std::min(n, first.chunks));
    for(const PartOf &p : parts){
        const double like = p.decoded/first.decoded, both = (p.stored+p.decoded)/(first.stored+first.decoded);
        size_t times = mine;
        if(&p != &first && lent && (mine > 1 || like > 1 || both > 1)){
            // (the chunks of this part that one of the first one's batches has room for)
            const double most = std::max(like, both)*(double)mine;
            const size_t holds = std::max<size_t>(1, (size_t)((double)p.chunks/most*(1+1e-9)));
            times = std::max(up(most), (p.chunks+holds-1)/holds);
        }
        else if(&p != &first && !lent){
            times = p.times ? p.times : up(std::min(like, both)*(double)mine);
            times -= times > 1;
        }
        b.batch.push_back(alike(p.stored, like*decoded, like*frames, like*units, std::min(times, p.chunks)).batch[0]);
    }
    return b;
}

// A way to run in lent memory that is sure to serve: the piece's bytes, the part's rounds in it, and the whole read's batches.
// given: the library's own forecast, for a codec that the constants know nothing of (all but zstd)
struct Offer {
    uint64_t bytes = 0;
    size_t rounds = 1;
    Batches lent;
    forecast::Given given;
    bool pair = false;           // two of the read's parts at once, each whole: the first offer, and the only one where the read goes one whole part at a time without
};
constexpr size_t MostOffers = 16;

// The whole read, as far as it is known at the question
struct Read {
    Own own = Own::Whole;
    int codec = -1;              // nvCOMP's codec of the part's chunks (-1: it has nothing to decode)
    bool twoCodecs = false;
    uint64_t chunkBytes = 0;     // a chunk's decoded bytes
    bool fitted = true;          // the constants are for such data (gpuask::fitted, or a forecast of the library's own): with other data a read goes as if
                                 // nobody could lend anything, unless the GPU has no room for it
    bool noRoom = false;         // the GPU has no room for one of its chunks, or for only one a call where smaller parts fail: without lent memory it goes to the CPU, or fails
    double stored = 0, decoded = 0, frames = 0;
    uint64_t wholeBytes = UINT64_MAX;   // what all of the read's chunks decode to, exactly, whatever its parts (UINT64_MAX: not known)
    const gpuask::Work* work = nullptr;
    int cpus = 1;
    Batches ownBatches;          // (not looked at for the CPU's way)
    std::vector<Offer> offers;   // fewest rounds first
    double before = 0;           // ms from the call's beginning to the question, by the read's clock: the same whatever the answer
    double readMs = 0;           // what that clock was stopped for reading files until then
    double afterBytes = 0;
    double cpuAheadBytes = -1;   // where own is the CPU: the decoded bytes it has done when it first waits for the program's work (forecast::Question's)
    double busyMs = 0;           // how long the program's work goes on from the call's beginning: 0 once it has ended; else the longest seen lately (lastBusy)
};

// ---- What a context remembers

constexpr int MostCodecs = 5;
// (not members of the class: std::min takes them by reference, and in C++11 a build without optimisation then wants a definition of each)
// What the wait for the program's work before the question costs a read at the most: the work goes on meanwhile, and the read would have waited for it
// later. Measured on an A100, 0 to 50 ms of work queued
constexpr double WaitCosts = 1.1;
// The longest pause, us
constexpr int64_t Longest = 5000000;

// When to ask again, for each of the lender's allocators by itself. After a question in vain (GpuZarrScratch::Need says which are), which names a block for
// each number of rounds that the forecast is sure of, reads of that size (decoded bytes, by powers of two; not the smallest block's, which changes while the
// forecast learns) ask nobody for 50 times what the read lost by asking, then for twice as long each time, 5 s at most. But for a read that could do with a much smaller
// block than the one that found none, as another array of that size may (other chunks, another codec): one below 3/4 of it, of all that would serve either read,
// told by the forecast or not. (The same read's smallest block isn't always the same: it goes by the free memory and the buffers kept, a little up and down.
// What is lent to a read that needs 3/4 of a block says little of whether that block is there) After OthersRun, from the second in a
// row on, no read of any size for 50 times that, always the same: threads that run now may rest soon. What it lost is all that it did only because it asked
// (notePause), so that a program whose questions all are in vain loses 1 part in 50 at the most. A loan ends both, for what is smaller too, but not
// the pause of a read that needed a larger block than the one lent. Looked at before
// the read waits for the program's work: a program that lends nothing would else pay for that wait at each read. (Two threads that note one at once: either's
// counts) The pause is the least time between two questions; the forecast's account can make it longer (foundNothing: what they lost, whatever the
// answer was, may be 2 % of the time spent reading, or 20 ms), but for a lender who is always asked, whom that account doesn't hold up. So after dear refusals the first loan can come
// long after the threads rest: one of 1 s, the most that is booked of a question, takes 50 s of reading
class Pauses {
public:
    using Time = std::chrono::steady_clock::time_point;
    // (least: the smallest block that serves the read)
    Why on(const int kind, const uint64_t bytes, const uint64_t least, const Time now) const {
        const int64_t t = us(now);
        const One &o = all[kind & 3][size(bytes)];
        return t < o.until.load(std::memory_order_relaxed) && least >= o.least.load(std::memory_order_relaxed)/4*3 ? Why::InVain : t < threads[kind & 3].until.load(std::memory_order_relaxed) ? Why::OthersRan : Why::Asks;
    }
    void inVain(const int kind, const uint64_t bytes, const uint64_t least, const double tookMs, const double waitMs, const Time now){
        One &o = all[kind & 3][size(bytes)];
        const int64_t is = std::min(Longest, std::max(2*o.pause.load(std::memory_order_relaxed), times(tookMs, waitMs)));
        otherAnswer(kind);
        o.pause.store(is, std::memory_order_relaxed);
        o.least.store(least, std::memory_order_relaxed);
        o.until.store(us(now)+is, std::memory_order_relaxed);
    }
    void othersRun(const int kind, const double tookMs, const double waitMs, const Time now){
        Threads &o = threads[kind & 3];
        const int row = std::min(o.row.load(std::memory_order_relaxed)+1, 2);
        o.row.store(row, std::memory_order_relaxed);
        if(row > 1) o.until.store(us(now)+std::min(Longest, times(tookMs, waitMs)), std::memory_order_relaxed);
    }
    void otherAnswer(const int kind){ threads[kind & 3].row.store(0, std::memory_order_relaxed); }
    // A read that the driver refused after all, though the look at its free memory had said that there was room without the lender: the next reads of that size ask as ones that would fail. Until one was
    // served without lent memory: a loan says nothing of that, and the comparison that was refused is still due after it
    // (So it lasts until a read of that size is served without lent memory, and with a lender that always lends as long as the program: they all borrow then, also where that is the slower way, and none is
    // compared any more, as that might be refused again. Only a read that may not go to the CPU can fail so, CPPZARR_GPU_STRICT=1, and only a program that goes on after its error reads again)
    void failed(const uint64_t bytes, const bool failed){ if(failed) refused.fetch_or(uint64_t(1) << size(bytes)); else refused.fetch_and(~(uint64_t(1) << size(bytes))); }
    bool fails(const uint64_t bytes) const { return refused.load(std::memory_order_relaxed) >> size(bytes) & 1; }
    void lent(const int kind, const uint64_t bytes, const uint64_t block){
        for(int n = size(bytes); n >= 0; n--){
            One &o = all[kind & 3][n];
            if(o.least.load(std::memory_order_relaxed) > block) continue;
            o.until.store(0, std::memory_order_relaxed);
            o.pause.store(0, std::memory_order_relaxed);
        }
        threads[kind & 3].until.store(0, std::memory_order_relaxed);
        otherAnswer(kind);
    }
private:
    // (us: until when nobody is asked, and how long that was, after questions in vain; until when after OthersRun, and how many of those in a row)
    // (least: the smallest block that would have served the read that asked in vain)
    struct One { std::atomic<int64_t> until{0}, pause{0}; std::atomic<uint64_t> least{0}; };
    struct Threads { std::atomic<int64_t> until{0}; std::atomic<int> row{0}; };
    Threads threads[4];
    std::atomic<uint64_t> refused{0};
    One all[4][64];
    static int64_t us(const Time t){ return std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count(); }
    static int64_t times(const double ms, const double waitMs){ return (int64_t)(50e3*(std::max(ms, 0.0)+std::min(std::max(waitMs, 0.0), WaitCosts))); }
    static int size(uint64_t bytes){ int n = 0; while(bytes >>= 1) n++; return n; }
};
struct Memory {
    Pauses pauses;
    Costs costs;
    forecast::State state[MostCodecs];          // (each codec learns for itself)
    forecast::Constants constants[MostCodecs];
};

// ---- The answer
struct Decision {
    Why why = Why::NoLender;
    std::vector<size_t> offers;      // which of Read::offers to ask for, in this order
    std::vector<double> ms;          // how long the pieces of each would be out
    std::vector<forecast::Answer> answers;   // the forecast's for each: what a read that ran in one is told by
    double zeroMs = 0;               // the whole read without lent memory, from its beginning, what it has waited for its files so far included (0: it fails, or is not known)
    bool fails = false;              // it fails without lent memory, or may, so far as is known: it asks during a pause too
    std::vector<forecast::Answer> all;       // the forecast's for every offer, asked for or not: what a read that went without lent memory compares for
    forecast::Answer answer;         // the first offer's; where none is asked for, the fewest rounds'
    int codec = -1;                  // (-1: the forecast was not asked)
    bool counts = false;             // the read is told to the forecast at its end
};
inline forecast::Question questionOf(const Read &r, const Offer* const o){
    forecast::Question q;
    q.work = r.work; q.cpus = r.cpus;
    q.zeroOnCpu = r.own == Own::Cpu; q.zeroFails = r.own == Own::Fails;
    if(!q.zeroOnCpu && !r.ownBatches.batch.empty()) q.own = r.ownBatches.plan();
    if(o){ q.lent = o->lent.plan(); q.given = o->given; }
    q.before = r.before; q.afterBytes = r.afterBytes; q.busyMs = r.busyMs;
    q.cpuAheadBytes = q.zeroOnCpu ? r.cpuAheadBytes : -1;
    return q;
}
// What reading the files takes where the system has them in memory, by the constants, ms: so much of the reading, and no more, is part of
// the time a read tells. The rest is the storage's, which says nothing of either way
inline double fromMemoryMs(const forecast::Constants &k, const Read &r){
    return k.readGBs > 0 ? r.stored/(1e6*k.readGBs*std::pow((double)std::max(r.cpus, 1), k.readPower)) : 0;
}
// The conditions that need no forecast, in their order
inline Why mayAsk(const Facts &f, const Read &r){
    if(!f.lender) return Why::NoLender;
    if(f.ask == Switch::Never) return Why::SwitchedOff;
    if(f.inside) return Why::Inside;
    if(f.otherContext) return Why::OtherContext;
    if(f.capture) return Why::Capture;
    if(r.own == Own::Whole) return Why::HasRoom;
    if(f.gds) return Why::Gds;
    if(!f.nvcomp) return Why::NoNvcomp;
    if(r.codec < 0 || r.codec >= MostCodecs) return Why::NothingToDecode;
    if(r.twoCodecs) return Why::TwoCodecs;
    if(f.setAside) return Why::SetAside;
    if(f.otherCalls) return Why::OtherCalls;
    if(f.buffersWait) return Why::BuffersWait;
    if(f.turn) return Why::Turn;
    if(f.waited) return Why::Waited;
    if(!f.started) return Why::StartToCome;
    if(f.onlyElseFails && r.own != Own::Fails) return Why::NotFailing;
    if(f.ask == Switch::Forecast && r.own != Own::Fails && !r.noRoom && !r.fitted) return Why::NoPrice;
    if(r.offers.empty()) return Why::NoOffer;
    return Why::Asks;
}
// Whether to ask, and for what. A read that fails without lent memory asks whatever the forecast says, and so does one that the GPU has no
// room for where there is no price to hold the CPU's way against
inline Decision decide(const Facts &f, const Read &r, const Memory &m){
    Decision d;
    d.why = mayAsk(f, r);
    if(d.why != Why::Asks) return d;
    d.codec = r.codec;
    const forecast::State &state = m.state[r.codec];
    // (Every way's upload stands behind the program's work: its stream waits for that first, slotStream. Told so where the own way is the GPU's. Where the CPU
    // decodes, on purpose not yet: there a borrowed read is told too little by its upload, but the forecast's margin of 10 or 20 % counts the wait for that
    // work too, and with the upload would turn down reads that are faster borrowed)
    forecast::Constants k = m.constants[r.codec];
    k.uploadsBeside = r.own == Own::Cpu;
    bool fails = r.own == Own::Fails, byForecast = f.ask == Switch::Forecast && !fails;
    // (asked for the fewest rounds in any case: this read, too, shows how long its own way takes)
    const size_t first = r.offers[0].pair && r.offers.size() > 1 ? 1 : 0;
    const forecast::Answer one = d.answer = forecast::ask(state, k, questionOf(r, &r.offers[first]));
    const bool priced = r.fitted && d.answer.zeroMs > 0 && d.answer.lentMs > 0;
    if(byForecast && !priced){
        if(!r.noRoom){ d.why = Why::NoPrice; d.counts = !fails; return d; }
        fails = true;
        byForecast = false;
    }
    d.counts = !fails;
    d.why = Why::NotFaster;
    for(size_t i = 0; i < r.offers.size() && d.offers.size() < MostOffers; i++){
        const forecast::Answer a = i == first ? one : forecast::ask(state, k, questionOf(r, &r.offers[i]));
        if(byForecast) d.all.push_back(a);
        if(byForecast && a.way != forecast::Borrow) continue;
        // (one part at a time in a block no smaller than for two at once: never better)
        if(i && !d.offers.empty() && r.offers[0].pair && d.offers[0] == 0 && r.offers[i].bytes >= r.offers[0].bytes) continue;
        if(d.offers.empty()) d.answer = a;
        d.offers.push_back(i);
        d.answers.push_back(a);
        // (all that a borrowing read takes but what lies before the question; for a try, made although it isn't told to be faster, what the forecast makes it for)
        d.ms.push_back(std::max(0.0, a.offerMs-r.before));
    }
    // (one that is due to compare with and told faster than all that are told to be worth it: this read is the comparison, for all of them. Else it would borrow in the slower ones, and never compare)
    double most = 1e30;
    for(const forecast::Answer &a : d.answers) most = std::min(most, a.lentMs);
    for(const forecast::Answer &a : d.all) if(!d.offers.empty() && a.due && a.lentMs < most){ d.offers.clear(); d.answers.clear(); d.ms.clear(); d.answer = a; }
    if(!d.offers.empty()) d.why = Why::Asks;
    // (not told by a time of 0: that is also what a read has whose times are not known, as its data has no prices or its own way was not planned. One that goes
    // to the CPU does not fail either way)
    d.fails = r.own == Own::Fails || (!priced && r.noRoom && r.own != Own::Cpu);
    d.zeroMs = fails ? 0 : d.answer.zeroMs+std::max(0.0, r.readMs-fromMemoryMs(k, r));
    return d;
}
// (What a pause goes by. decoded is a sum of shares, which can come out a little below the whole number)
inline uint64_t sizeOf(const Read &r){ return (uint64_t)(r.decoded+0.5); }
inline uint64_t leastOf(const Read &r){
    uint64_t least = r.offers.empty() ? 0 : UINT64_MAX;
    for(const Offer &o : r.offers) least = std::min(least, o.bytes);
    return least;
}
// Nobody is asked while the last question's pause goes on, but for a read that would fail. (The read's own way is timed and told as in any read that asks nobody)
inline void lookAtPause(Decision &d, const Facts &f, const Read &r, const Memory &m, const Pauses::Time now){
    if(d.why != Why::Asks || !f.pauses || d.fails) return;
    const Why w = m.pauses.on(f.kind, sizeOf(r), leastOf(r), now);
    if(w == Why::Asks) return;
    d.why = w;
    d.offers.clear();
    d.answers.clear();
    d.ms.clear();
}

// Before the lender is asked, the library waits until the program's earlier work on the stream has ended, busyMs after the call began. decide told both
// ways with that work as long as it was lately, all of it still to come; the lender holds them against each other from now on, and takes the time gone
// by off zeroMs itself. So both once more, with what the work really took: nothing of it is still to come for an offer, which costs what it does on an
// empty stream from r.before on, never less, however long the wait was; and the read's own way takes, from the call's beginning, what it takes beside
// work of busyMs. (Work queued on the stream since is no part of it: the pieces go back unused where there is some)
// A read that borrows does all that is forecast of it after that wait, none of it beside the work: its time is told by that, or one that took just as long
// as told would count as slower. (One that borrows nothing leaves the wait out of its time: Clock::Look.) No work, told or seen: nothing changes
inline void afterWait(Decision &d, const Read &r, const double busyMs){
    using namespace forecast::inside;
    if(!(busyMs > 0) && !(d.answer.busyMs > 0)) return;
    for(size_t i = 0; i < d.ms.size(); i++){
        const forecast::Answer &a = d.answers[i];
        const double lent = a.rawLentMs-a.toldLentMs;
        if(!(lent > 0) || !(a.offerMs > 0)) continue;
        const double busy = more(0, a.busyMs);
        // (Worked out a second time, here, because decide could not know that the work would have ended: offerMs has it in. For a try, made although the block isn't told to be faster, offerMs is cut to half of
        // the own way's time, with that work too, and can be less than the work alone: taking the work off the cut time leaves 0. So the work is taken off what was cut, and that is cut again, to half of the
        // own way's time without the work. Never more than lentMs, which has the work in it)
        const bool tries = a.offerMs < a.lentMs, cut = tries && !(a.offerMs < 0.5*(a.toldZeroMs+a.zeroMs));
        const double ms = !cut ? a.offerMs : a.second ? less(a.lentMs, lentAt(a, 1, busy)) : a.lentMs;
        // (how many times as long as the constants say, as decide told it: lentAt the other way round)
        const double free = (ms-a.toldLentMs)/lent;
        const double times = busy > 0 && lent > a.hostLentMs ? less(free, (ms-busy)/(lent-a.hostLentMs)) : free;
        const double now = lentAt(a, times, 0);
        d.ms[i] = std::max(0.0, less(a.lentMs, tries ? less(now, 0.5*(a.toldZeroMs+zeroAt(a, a.times, 0))) : now)-r.before);
    }
    if(busyMs > r.before) for(forecast::Answer &a : d.answers) a.hostLentMs = 0;
    if(d.zeroMs > 0) d.zeroMs += zeroAt(d.answer, d.answer.times, busyMs)-d.answer.zeroMs;
}

// How long an offer's pieces would be out from the question on, for the lender. d.ms counts from r.before and has the asking in it, as what loans took is learnt so; the lender takes all
// the time gone by and what a question takes off the read's own way. So both come off here too: held against each other once with them and once without, a loan that is as fast as the
// own way would look slower by both, and one refused so for good, as only loans teach what loans take.
// goneMs: what the read did between the decision and the question, by its clock with the look counted, but for the wait for the program's work (d.ms has none of that: afterWait)
inline double fromQuestion(const double ms, const double goneMs, const double costMs){ return std::max(0.0, ms-std::max(0.0, goneMs)-std::max(0.0, costMs)); }

// ---- The clock of a read's own time

// Ms since the call began, without the time it was stopped for what is no part of the way's own time: files read (what that takes out of
// memory is added at the end: ownMs), the library's own buffers made and freed, the driver asked for the device's free memory (Free: both ways
// ask as often, and what other programs do on the machine's GPUs can hold it up for 100 ms and more), and, for a read that then borrowed
// nothing, the look for memory. The wait for the program's earlier work stays in: the forecast takes that apart itself, by its length on this clock
class Clock {
public:
    enum What { Reading, Buffers, Look, Free, Whats };
private:
    struct Piece { Time from, to; What what; };
    Time began, from;
    std::vector<Piece> off;
    What what = Reading;
    int depth = 0;
public:
    explicit Clock(const Time t) : began(t), from(t) {}
    // (a stop within a stop is part of it)
    void stop(const What w, const Time t){ if(!depth++){ from = t; what = w; } }
    void go(const Time t){ if(depth && !--depth && t-from >= std::chrono::microseconds(1)) off.push_back({from, t, what}); }
    double took(const What w) const { double ms = 0; for(const Piece &p : off) if(p.what == w) ms += msBetween(p.from, p.to); return ms; }
    // (since the beginning, stopped or not)
    double whole(const Time t) const { return msBetween(began, t); }
    // (withLook: the look for memory counts, as for a read that borrowed)
    double at(const Time t, const bool withLook = false) const {
        double ms = msBetween(began, t);
        for(const Piece &p : off) if(!(withLook && p.what == Look) && p.from < t) ms -= msBetween(p.from, std::min(p.to, t));
        return std::max(0.0, ms);
    }
    // (stopped while it lives)
    struct Stop {
        Clock* const c;
        Stop(Clock &clock, const What w, const bool really = true) : c(really ? &clock : nullptr) { if(c) c->stop(w, std::chrono::steady_clock::now()); }
        ~Stop(){ if(c) c->go(std::chrono::steady_clock::now()); }
        Stop(const Stop&) = delete;
        Stop& operator=(const Stop&) = delete;
    };
};

// How long the program's earlier work on the caller's stream went on after the call began, from looks at an event recorded there at the
// beginning: seen, the last look that found it still busy (or the call's beginning), and ended, the first that did not, both on the read's
// clock. Between the two may lie long work of the host, such as reading the files: the stream was busy until seen at the least then, and what
// came after held nothing up. Within LeastBusyMs of the beginning it counts as empty: the event itself takes some time
constexpr double LeastBusyMs = 1;
struct CallerWork {
    double ms = 0;
    bool exact = false;              // (known to LeastBusyMs)
    static CallerWork of(const double seen, const double ended){
        CallerWork w;
        w.exact = ended-seen <= LeastBusyMs;
        w.ms = w.exact ? ended : seen;
        if(w.ms <= LeastBusyMs) w.ms = 0;
        return w;
    }
};
// The last three such times in a context, noted by every short read, whether it may ask or not (in one word: ms/16 and 1 more, 21 bits each)
inline void noteBusy(std::atomic<uint64_t> &last, const double ms){
    const uint64_t x = 1+(uint64_t)std::min(2e6, std::ceil(16*std::max(0.0, ms)));
    uint64_t was = last.load(std::memory_order_relaxed);
    while(!last.compare_exchange_weak(was, ((was << 21) | x) & 0x7FFFFFFFFFFFFFFFULL, std::memory_order_relaxed)){}
}
// The longest of them (below 0: none yet)
inline double lastBusy(const std::atomic<uint64_t> &last){
    const uint64_t v = last.load(std::memory_order_relaxed);
    uint64_t m = 0;
    for(int i = 0; i < 3; i++) m = std::max(m, (v >> (21*i)) & 0x1FFFFF);
    return m ? (double)(m-1)/16 : -1;
}

// ---- After the read

// What came of the question. Unused: pieces that went back without having been used; Again: the read failed in them and ran once more without
enum class Came { NotAsked, Nothing, Unused, Borrowed, Again };
struct Outcome {
    Came came = Came::NotAsked;
    bool failed = false;             // the read returns an error
    bool waited = false;             // it waited for another call
    bool otherwise = false;          // it went another way than the one asked about
    bool noLook = false;             // Nothing, but not because no idle memory was found: no look, or none that counts
    bool othersRun = false;          // so because the program's other threads run
    bool givenUp = false;            // lend or back did not come back in time, or as the program ended: it says nothing of the memory, nor of what a question or a block takes
    bool hidden = false;             // two parts at once, and so much of the read was reading the later one's files that this may have hidden the GPU's work
    double mixedShare = 0;           // of the read's time, what threads that read files and decode in turns spent reading: the clock cannot be stopped for that
                                     // (nothing sets it: every way reads a part's files first, all of them, with the clock stopped. For one that does not)
    double lookMs = 0;               // what asking and giving back took, with what was lost by the wait for the program's work before it (lostWaitMs)
    uint64_t block = 0;              // Borrowed: the bytes of the block that it asked for and got
    double lostMs = 0;               // Again: from the question to the second run
};
// As the read that asked ends. (costMs: all that the read did only because it asked, from the look at its chunks to the answer and what followed from that, but
// for waitMs, the wait for the program's work before the question)
inline void notePause(Memory &m, const Facts &f, const Read &r, const Outcome &o, const double costMs, const double waitMs, const Pauses::Time now){
    if(!f.pauses || o.came == Came::NotAsked) return;
    if(o.came == Came::Borrowed) m.pauses.lent(f.kind, sizeOf(r), o.block);
    else if(o.othersRun) m.pauses.othersRun(f.kind, costMs, waitMs, now);
    else if(o.noLook || o.came == Came::Again) m.pauses.otherAnswer(f.kind);
    else m.pauses.inVain(f.kind, sizeOf(r), leastOf(r), costMs, waitMs, now);
}
// (above this share the read teaches nothing: how much of its time is the storage's is not known)
constexpr double MostMixedShare = 0.03;
// What a read lost that waited waitMs for the program's work before it asked: the part of its own way that would have run beside that work, no more than
// the wait. A way on the GPU waits for that work itself; one on the CPU decompresses chunks meanwhile, up to where it needs the GPU
inline double lostWaitMs(const Read &r, const Decision &d, const double waitMs){
    return r.own == Own::Cpu ? std::max(0.0, std::min(waitMs, d.answer.times*d.answer.hostZeroMs)) : 0;
}
// (Outcome::hidden: above this share of the read's time)
constexpr double MostHiddenShare = 0.25;
// (laterMs: of reading the later part's files. A time that is short all the same, but not below what the read is told to take without lent memory, is
// told: it can only be longer than that, and untold such a read would be lent memory for good)
inline bool hides(const Decision &d, const double laterMs, const double ms){ return laterMs > MostHiddenShare*ms && ms < d.answer.zeroMs; }
struct Tell {
    bool compared = false;           // it went without lent memory: to forecast::compared, with its time where that is not told besides, and whether that holds more than the read's own
    bool timed = false, disturbed = false;
    bool waits = false;              // it borrowed and ended well, but its time holds more than its own: to forecast::waited, with that time
    bool elsewhere = false;          // it borrowed, did not wait, and went another way than the one asked about: told as a loan of which only the most it can take is known
    bool tells = false;              // told to the forecast, as this way:
    forecast::Way went = forecast::AsWithZero;
    double nothingMs = 0;            // above 0: told to foundNothing
};
inline Tell whatToTell(const Decision &d, const Outcome &o){
    Tell t;
    t.compared = d.counts && o.came != Came::Borrowed && o.came != Came::Again;
    const bool loan = d.counts && o.came == Came::Borrowed && !o.failed, waited = o.waited || o.hidden || o.mixedShare > MostMixedShare;
    t.waits = loan && (waited || o.givenUp);
    if(o.givenUp){ t.disturbed = t.timed = t.compared && !o.failed; return t; }
    // (every answer but a loan, whatever the reason: from the question to its answer, a wait of the lender's thread for a core included, the read lost that time. The pauses alone don't bound it: a refusal
    // with no look has none, or none before the second in a row)
    if(d.counts) t.nothingMs = o.came == Came::Nothing || o.came == Came::Unused ? o.lookMs : o.came == Came::Again ? o.lostMs : 0;
    t.tells = d.counts && !o.failed && !waited && !o.otherwise && o.came != Came::Again;
    if(o.came == Came::Borrowed) t.went = forecast::Borrow;
    t.elsewhere = loan && !waited && o.otherwise;
    // (a comparison that can teach nothing of the way asked about, or is told as another offer's, is made all the same: else each read after it would be that comparison again, and none borrow. Its time is what
    // this read takes without lent memory, whichever way it went)
    t.timed = t.compared && !t.tells && !o.failed;
    t.disturbed = t.timed && waited;
    return t;
}
// What a read tells: Clock::at its end (withLook where it borrowed), and of the readMs that clock was stopped for its files what they take out of
// memory. So the same whether they came from there or from slow storage
inline double ownMs(const Memory &m, const Read &r, const Decision &d, const double clockMs, const double readMs){
    return clockMs+(d.codec < 0 ? 0 : std::min(readMs, fromMemoryMs(m.constants[d.codec], r)));
}
// ms: ownMs; busyMs: CallerWork's (below 0: not known); wholeMs: from the call's beginning to its end, with all that ms leaves out
inline void afterRead(Memory &m, const Decision &d, const Outcome &o, const double ms, const double busyMs, const double wholeMs = 0){
    const Tell t = whatToTell(d, o);
    if(d.codec < 0) return;
    if(t.nothingMs > 0) forecast::foundNothing(m.state[d.codec], t.nothingMs);
    // (a time of nothing, more taken off than there was, is told to neither way: a comparison then has all of the read's)
    const bool tells = t.tells && ms > 0, nothing = !(ms > 0) && (t.tells || t.timed);
    if(t.compared) forecast::compared(m.state[d.codec], d.all.data(), (int)d.all.size(), nothing ? wholeMs : t.timed ? ms : -1, t.disturbed || nothing);
    if(tells) forecast::tell(m.state[d.codec], m.constants[d.codec], d.answer, t.went, ms, forecast::Busy(busyMs));
    // (each loan that ends well counts as one, once: else a program none of whose loans can be told would never compare again. One whose time is not its own, or that has none left, waited; its time is taken as
    // that of a comparison that waited is)
    else if(t.elsewhere && ms > 0) forecast::tell(m.state[d.codec], m.constants[d.codec], d.answer, forecast::Borrow, ms, forecast::Busy(-1));
    else if(t.waits || t.elsewhere || (t.tells && t.went == forecast::Borrow)) forecast::waited(m.state[d.codec], d.answer, ms > 0 ? ms : wholeMs);
}

// ---- In a lender's words (Scratch: GpuZarrScratch)
template<class Scratch> Outcome outcomeOf(const uint64_t state, const uint64_t reason){
    Outcome o;
    o.came = state == Scratch::Nothing ? Came::Nothing : state == Scratch::Unused ? Came::Unused : state == Scratch::Used ? Came::Borrowed :
             state == Scratch::Again ? Came::Again : state == Scratch::MayRun ? Came::Borrowed : Came::NotAsked;
    o.failed = state == Scratch::MayRun;
    o.givenUp = reason == Scratch::Ending;
    o.noLook = state == Scratch::Nothing && (reason == Scratch::Unread || reason == Scratch::OthersRun);
    o.othersRun = state == Scratch::Nothing && reason == Scratch::OthersRun;
    return o;
}
template<class Scratch> uint64_t reasonOf(const Why w){
    return w == Why::SwitchedOff ? Scratch::Off : w == Why::OtherContext ? Scratch::OtherContext : w == Why::Capture ? Scratch::Capture :
           w == Why::SetAside ? Scratch::SetAside : w == Why::InVain ? Scratch::NoRoom : w == Why::OthersRan ? Scratch::OthersRun : Scratch::NoReason;
}

// For the profile line
inline std::string profileWords(const Read &r, const Decision &d){
    if(d.offers.empty()) return std::string(" | asks nobody: ")+words(d.why)+(d.why == Why::NotFaster && *d.answer.why ? std::string(" (")+d.answer.why+")" : "");
    const Offer &o = r.offers[d.offers[0]];
    std::string s = " | would ask: "+std::to_string(o.rounds)+(o.rounds == 1 ? " round, " : " rounds, ")+std::to_string((o.bytes+(1 << 20)-1) >> 20)+" MiB, batches of all parts by offer:";
    for(const size_t i : d.offers){
        long long batches = 0;
        for(const forecast::Batch &b : r.offers[i].lent.batch) batches += b.times;
        s += " "+std::to_string(batches);
    }
    return s;
}
}  // namespace gpuaskwhen
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
