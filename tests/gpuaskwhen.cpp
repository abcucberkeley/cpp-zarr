// When a GPU read short of GPU memory asks its caller for idle memory, and what it tells the forecast (src/gpu/gpuaskwhen.h): a table of
// made-up reads, one for each kind that may ask or may not; the order of the conditions; the clock.
// No GPU, no driver, no file. gpuAskWhenTest
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
#include <zstd.h>
#include "gpureadzarr.h"
#include "gpu/gpuaskwhen.h"

using namespace gpuaskwhen;
using gpuask::Work;
namespace {
int failed = 0, checks = 0;
void check(const bool ok, const std::string &what){
    checks++;
    if(ok) return;
    if(failed++ < 40) std::printf("FAIL %s\n", what.c_str());
}
const uint64_t KiB = 1024, MiB = 1024*KiB;
const Time T0 = std::chrono::steady_clock::now();
Time after(const double ms){ return T0+std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double, std::milli>(ms)); }
bool near(const double a, const double b){ return std::fabs(a-b) < 1e-3; }
enum { Zstd, Lz4 };

// What so many bytes hold, in zstd frames of 32 KiB as Blosc makes them of 16-bit data: noise in the low 6 bits, a slow ramp above, bytes shuffled
Work workOf(const uint64_t bytes){
    static const Work two = [](){
        Work w;
        const size_t block = 32*KiB;
        std::vector<uint8_t> raw(2*block), z(ZSTD_compressBound(block));
        uint32_t x = 7;
        for(size_t i = 0; i < block; i++){
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            const uint16_t v = (uint16_t)(400+(i/512)%200+(x & 63));
            raw[i] = (uint8_t)v;
            raw[block+i] = (uint8_t)(v >> 8);
        }
        for(size_t half = 0; half < 2; half++) cppzarr_zstdwork::addFrame(w, z.data(), ZSTD_compress(z.data(), z.size(), raw.data()+half*block, block, 1), block);
        return w;
    }();
    Work w = two;
    const uint64_t k = bytes/two.decoded;
    for(auto* v : {&w.frames, &w.stored, &w.decoded, &w.blocks, &w.sequenceBlocks, &w.literalBlocks, &w.copied, &w.filled, &w.literals, &w.sequences}) *v *= k;
    return w;
}

// A made-up read of one part or more: its chunks, the memory it may have, and how things stand
struct Made {
    int codec = Zstd;
    uint64_t chunk = 4*MiB, chunks = 16;      // a chunk's decoded bytes, and how many a part has
    double need = 4.2;                        // the part's buffers, as so many times its decoded bytes
    double room = 60;                         // MiB: free, with all buffers that the library would let go
    double least = 16;                        // MiB: what the smallest part takes
    bool cpu = false;                         // without lent memory it decodes on the CPU
    bool strict = false;                      // and may not: it fails
    bool hostChunk = false, twoCodecs = false, nothing = false;
    size_t parts = 1;
    double laterChunk = 0;                    // MiB: the largest chunk of a later part, with its buffers
    bool blosc = true;                        // (or each chunk one zstd frame)
    bool ownForecast = false;                 // the library has a forecast of its own for the codec
    double before = 1, reading = 3, busy = 0;
    bool seen = true;                         // the same read went without lent memory before
    bool measured = true;                     // the card
    double firstMargin = 0;                   // how many times as fast a first read has to be told (0: as this library has it)
    Facts f;
    Made(){ f.lender = true; f.ask = Switch::Forecast; }
};
// The question as it was once put, at the first part: for want of room for the whole part, where not even the smallest had room, or for chunks of
// zstd alone, of 128 KiB to 4 MiB, that need twice the room or more
bool askedBefore(const Made &m){
    if(!m.f.lender || m.f.gds || !m.f.nvcomp || m.f.setAside || m.f.otherCalls || m.f.buffersWait || !m.f.started || m.f.turn) return false;
    const double needs = m.need*(double)(m.chunk*m.chunks)/(double)MiB;
    if(needs <= m.room) return false;
    return m.least > m.room || (m.codec == Zstd && !m.hostChunk && !m.twoCodecs && !m.nothing && m.chunk >= 128*KiB && m.chunk <= 4*MiB && 2*m.room <= needs);
}
struct Asked { Decision d; Read r; Work work; };
void ask(const Made &m, Memory &mem, Asked &a){
    for(auto &k : mem.constants){
        k = gpuask::pricesFor(8, 1.41);
        k.measured = k.measured && m.measured;
        if(m.firstMargin > 0) k.firstMargin = m.firstMargin;
    }
    const uint64_t n = m.chunks;
    a.work = workOf(m.chunk*n);
    Read &r = a.r;
    const double needs = m.need*(double)(m.chunk*n)/(double)MiB, k = (double)m.parts;
    const size_t rounds = (size_t)std::ceil(needs/std::max(1.0, m.room));
    r.own = needs <= m.room ? Own::Whole : m.strict ? Own::Fails : m.cpu || rounds > n ? Own::Cpu : Own::Rounds;
    r.noRoom = m.least > m.room;
    r.codec = m.nothing ? -1 : m.codec;
    r.twoCodecs = m.twoCodecs;
    r.chunkBytes = m.chunk;
    r.fitted = m.ownForecast || (m.codec == Zstd && gpuask::fitted(m.blosc, m.chunk, m.blosc ? a.work.mostDecoded : m.chunk));
    r.decoded = k*(double)a.work.decoded; r.stored = k*(double)a.work.stored; r.frames = k*(double)a.work.frames;
    r.work = m.codec == Zstd ? &a.work : nullptr;
    r.cpus = 2;
    r.ownBatches = alike(r.stored, r.decoded, r.frames, k*(double)n, m.parts*std::min<size_t>(rounds, n));
    for(const size_t b : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256}){
        if(b > n || (r.own == Own::Rounds && b >= rounds) || (m.hostChunk && b > 1)) break;
        Offer o;
        o.rounds = b;
        o.bytes = (uint64_t)(needs/(double)b*(double)MiB);
        if(m.laterChunk*(double)MiB > (double)o.bytes) continue;
        o.lent = alike(r.stored, r.decoded, r.frames, k*(double)n, m.parts*b);
        if(m.ownForecast){ o.given.zeroMs = 40; o.given.zeroHostMs = 30; o.given.lentMs = 6+(double)b; o.given.lentHostMs = 3; o.given.measured = true; }
        r.offers.push_back(o);
    }
    r.before = m.before;
    r.readMs = m.reading;
    r.afterBytes = r.decoded;
    r.busyMs = m.busy;
    a.d = decide(m.f, r, mem);
    if(m.seen && a.d.counts){
        // (once without, taking what the constants say, and then asked again)
        afterRead(mem, a.d, Outcome(), a.d.answer.rawZeroMs, 0);
        a.d = decide(m.f, r, mem);
    }
}

// A row of the table: whether such a read asked before, whether it asks now, and if not why
void row(const std::string &name, const Made &m, const bool before, const Why now){
    Memory mem;
    Asked a;
    ask(m, mem, a);
    std::printf("  %-76s %-5s %s (0: %.1f ms, lent: %.1f)\n", name.c_str(), askedBefore(m) ? "asked" : "no", profileWords(a.r, a.d).c_str()+3, a.d.answer.zeroMs, a.d.answer.lentMs);
    check(askedBefore(m) == before, name+": before: "+(before ? "expected to ask" : "expected not to ask"));
    check(a.d.why == now, name+": "+words(a.d.why)+" ("+a.d.answer.why+"), expected: "+words(now));
    check(a.d.offers.empty() == (now != Why::Asks) && a.d.ms.size() == a.d.offers.size(), name+": the offers");
    if(a.d.offers.empty()) return;
    // (fewest rounds first; how long the pieces would be out, and what the read takes without, for the lender)
    for(size_t i = 1; i < a.d.offers.size(); i++) check(a.d.offers[i] > a.d.offers[i-1], name+": the offers' order");
    check(a.d.offers[0] == 0 && (a.d.ms[0] > 0 || !a.d.counts) && (!a.d.counts ? a.d.zeroMs == 0 : a.d.zeroMs > a.d.ms[0]+m.before+m.reading-fromMemoryMs(mem.constants[Zstd], a.r)-1e-6), name+": the times");
}
void table(){
    Made m;
    std::printf("  %-76s %-5s now\n", "a read short of memory", "then");
    m = Made(); m.cpu = true; row("1 zstd, chunks of 4 MiB, needs twice the room or more, CPU otherwise", m, true, Why::Asks);
    m = Made(); m.room = 50; row("1 the same, in rounds otherwise", m, true, Why::Asks);
    m = Made(); m.chunk = 128*KiB; m.chunks = 512; m.cpu = true; row("1 zstd, chunks of 128 KiB", m, true, Why::Asks);
    m = Made(); m.room = 200; m.cpu = true; row("1 less than twice the room", m, false, Why::Asks);
    m = Made(); m.cpu = true; m.seen = false; row("2 the first read of a content", m, true, Why::Asks);
    m.firstMargin = 5; row("2 the same, told less than 5 times as fast where a first read needs that", m, true, Why::NotFaster);
    m = Made(); m.cpu = true; m.seen = false; m.busy = -1; row("2 the same beside work of the program, nobody knows how long", m, true, Why::NotFaster);
    m = Made(); m.cpu = true; m.seen = false; m.measured = false; row("2 the same on a card that was not measured", m, true, Why::NotFaster);
    m = Made(); m.chunk = 32*MiB; m.chunks = 2; m.least = 72; m.cpu = true; row("3 a Blosc chunk of 256^3 that has no room", m, true, Why::Asks);
    m.blosc = false; row("3 the same as one zstd frame, for which there are no prices", m, true, Why::Asks);
    m = Made(); m.codec = Lz4; m.least = 70; m.cpu = true; row("4 lz4, no room at all, no forecast for it", m, true, Why::Asks);
    m.least = 16; row("4 the same with room for the smallest part", m, false, Why::NoPrice);
    m.least = 70;
    m.ownForecast = true; row("4 the same with a forecast of the library's own", m, true, Why::Asks);
    m = Made(); m.hostChunk = true; m.cpu = true; m.least = 70; row("5 zstd beside chunks decoded on the host, no room at all", m, true, Why::Asks);
    m.least = 16; row("5 the same with room for the smallest part", m, false, Why::Asks);
    m = Made(); m.twoCodecs = true; m.cpu = true; m.least = 70; row("6 two of nvCOMP's codecs in one part, no room at all", m, true, Why::TwoCodecs);
    m = Made(); m.nothing = true; m.cpu = true; m.least = 70; row("7 nothing for nvCOMP, no room at all", m, true, Why::NothingToDecode);
    m = Made(); m.cpu = true; m.reading = 400; row("8 its files read from slow storage first (400 ms)", m, true, Why::Asks);
    m = Made(); m.cpu = true; m.reading = 0; row("8 its files in memory", m, true, Why::Asks);
    m = Made(); m.cpu = true; m.parts = 40; row("9 forty parts", m, true, Why::Asks);
    m = Made(); m.cpu = true; m.laterChunk = 200; row("10 a later part has a chunk that the smaller offers do not hold", m, true, Why::Asks);
    m = Made(); m.cpu = true; m.laterChunk = 400; row("10 a later part has a chunk that no offer holds", m, true, Why::NoOffer);
    m = Made(); m.cpu = true; m.f.lender = false; row("11 a pool that belongs to the asking thread: its caller lends nothing", m, false, Why::NoLender);
    m = Made(); m.cpu = true; m.f.otherCalls = true; row("12 another call under way", m, false, Why::OtherCalls);
    m.f.otherCalls = false; row("12 the same read once more, alone", m, true, Why::Asks);
    m = Made(); m.cpu = true; m.f.turn = true; row("a read that holds its turn or waits for it", m, false, Why::Turn);
    m = Made(); m.cpu = true; m.f.started = false; row("nvCOMP not started", m, false, Why::StartToCome);
    m = Made(); m.cpu = true; m.f.buffersWait = true; row("buffers that wait to be freed", m, false, Why::BuffersWait);
    m = Made(); m.cpu = true; m.f.gds = true; row("GPUDirect Storage", m, false, Why::Gds);
    m = Made(); m.cpu = true; m.f.nvcomp = false; row("no nvCOMP", m, false, Why::NoNvcomp);
    m = Made(); m.cpu = true; m.f.setAside = true; row("work set aside on the GPU", m, false, Why::SetAside);
    m = Made(); m.room = 400; row("room for the whole part", m, false, Why::HasRoom);
    m = Made(); m.cpu = true; m.strict = true; m.least = 70; m.seen = false; row("no room and CPPZARR_GPU_STRICT=1: it fails otherwise", m, true, Why::Asks);
    m = Made(); m.chunk = 64*KiB; m.chunks = 1024; m.cpu = true; row("chunks of 32^3, not in the fit", m, false, Why::NoPrice);
}

// Each condition alone, and any two of them: the earlier one is the reason, and the forecast is not asked
void order(){
    struct One { Why why; std::function<void(Facts&, Read&)> set; };
    const std::vector<One> all = {
        {Why::NoLender, [](Facts &f, Read&){ f.lender = false; }}, {Why::SwitchedOff, [](Facts &f, Read&){ f.ask = Switch::Never; }},
        {Why::Inside, [](Facts &f, Read&){ f.inside = true; }}, {Why::OtherContext, [](Facts &f, Read&){ f.otherContext = true; }},
        {Why::Capture, [](Facts &f, Read&){ f.capture = true; }}, {Why::HasRoom, [](Facts&, Read &r){ r.own = Own::Whole; }},
        {Why::Gds, [](Facts &f, Read&){ f.gds = true; }}, {Why::NoNvcomp, [](Facts &f, Read&){ f.nvcomp = false; }},
        {Why::NothingToDecode, [](Facts&, Read &r){ r.codec = -1; }}, {Why::TwoCodecs, [](Facts&, Read &r){ r.twoCodecs = true; }},
        {Why::SetAside, [](Facts &f, Read&){ f.setAside = true; }}, {Why::OtherCalls, [](Facts &f, Read&){ f.otherCalls = true; }},
        {Why::BuffersWait, [](Facts &f, Read&){ f.buffersWait = true; }}, {Why::Turn, [](Facts &f, Read&){ f.turn = true; }},
        {Why::Waited, [](Facts &f, Read&){ f.waited = true; }}, {Why::StartToCome, [](Facts &f, Read&){ f.started = false; }},
        {Why::NotFailing, [](Facts &f, Read&){ f.onlyElseFails = true; }}, {Why::NoPrice, [](Facts&, Read &r){ r.fitted = false; }},
        {Why::NoOffer, [](Facts&, Read &r){ r.offers.clear(); }}};
    Made made;
    made.cpu = true;
    Memory mem;
    Asked good;
    ask(made, mem, good);
    check(good.d.why == Why::Asks, "the read that all conditions let ask");
    for(size_t i = 0; i < all.size(); i++) for(size_t j = i; j < all.size(); j++){
        Facts f = made.f;
        Read r = good.r;
        all[i].set(f, r);
        all[j].set(f, r);
        const Decision d = decide(f, r, mem);
        check(d.why == all[i].why && d.offers.empty() && !d.counts && d.codec < 0, std::string("conditions ")+words(all[i].why)+" and "+words(all[j].why)+": "+words(d.why));
    }
    // (always: whatever the forecast says, and for data that it has no prices for)
    Facts f = made.f;
    f.ask = Switch::Always;
    Read r = good.r;
    r.fitted = false;
    for(auto &o : r.offers) for(auto &b : o.lent.batch) b.times *= 50;
    check(decide(f, r, mem).offers.size() == r.offers.size(), "always: every offer");
    f.ask = Switch::Never;
    r.own = Own::Fails;
    f.ask = Switch::Forecast;
    const Decision d = decide(f, r, mem);
    check(d.why == Why::Asks && d.offers.size() == r.offers.size() && !d.counts && d.zeroMs == 0, "a read that fails asks whatever the forecast says");
    f.ask = Switch::Never;
    check(decide(f, r, mem).why == Why::SwitchedOff, "never: a read that fails, too");
    for(const bool lends : {false, true})
        check(switchOf("", lends) == Switch::Never && switchOf("1", lends) == Switch::Never && switchOf("never", lends) == Switch::Never &&
              switchOf("always", lends) == Switch::Always && switchOf("forecast", lends) == Switch::Forecast, "the switch's words");
    check(switchOf(nullptr, true) == Switch::Forecast && switchOf(nullptr, false) == Switch::Never, "the switch not set");
}

// Who is told what
void telling(){
    struct Row { const char* name; bool counts; Came came; bool failed, waited, noLook, tells; forecast::Way went; double nothing; };
    const forecast::Way zero = forecast::AsWithZero, lent = forecast::Borrow;
    const Row rows[] = {
        {"the forecast not asked", false, Came::NotAsked, false, false, false, false, zero, 0},
        {"nobody asked", true, Came::NotAsked, false, false, false, true, zero, 0},
        {"nothing found", true, Came::Nothing, false, false, false, true, zero, 2},
        {"pieces of no use", true, Came::Unused, false, false, false, true, zero, 2},
        {"nothing, for the program's other threads", true, Came::Nothing, false, false, true, true, zero, 2},
        {"borrowed", true, Came::Borrowed, false, false, false, true, lent, 0},
        {"failed in the pieces, and read again", true, Came::Again, false, false, false, false, zero, 7},
        {"its work may still run", true, Came::Borrowed, true, false, false, false, lent, 0},
        {"failed", true, Came::NotAsked, true, false, false, false, zero, 0},
        {"waited for another call", true, Came::NotAsked, false, true, false, false, zero, 0},
        {"nothing found, and then failed", true, Came::Nothing, true, false, false, false, zero, 2},
        {"would fail otherwise, nothing found", false, Came::Nothing, true, false, false, false, zero, 0},
        {"would fail otherwise, borrowed", false, Came::Borrowed, false, false, false, false, lent, 0}};
    for(const Row &r : rows){
        Decision d;
        d.counts = r.counts;
        Outcome o;
        o.came = r.came; o.failed = r.failed; o.waited = r.waited; o.noLook = r.noLook; o.lookMs = 2; o.lostMs = 7;
        const Tell t = whatToTell(d, o);
        check(t.tells == r.tells && (!t.tells || t.went == r.went) && near(t.nothingMs, r.nothing), std::string("told: ")+r.name);
        // (a read that borrowed, all of it or part, is no comparison)
        check(t.compared == (r.counts && r.came != Came::Borrowed && r.came != Came::Again), std::string("compared: ")+r.name);
    }
    using Scratch = GpuZarrScratch;
    // (a lender that did not answer in time, or did not give back in time: nothing at all, whatever came of the read)
    for(const uint64_t state : {(uint64_t)Scratch::Nothing, (uint64_t)Scratch::Unused, (uint64_t)Scratch::Used, (uint64_t)Scratch::Again, (uint64_t)Scratch::MayRun}){
        Decision d;
        d.counts = true;
        Outcome o = outcomeOf<Scratch>(state, Scratch::Ending);
        o.lookMs = 1000; o.lostMs = 1000;
        const Tell t = whatToTell(d, o);
        check(!t.tells && !(t.nothingMs > 0), "told: a lender given up, state "+std::to_string(state));
        o = outcomeOf<Scratch>(state, Scratch::NoReason);
        o.lookMs = 2; o.lostMs = 2;
        check(whatToTell(d, o).tells == (state != Scratch::Again && state != Scratch::MayRun), "told: a lender that answered, state "+std::to_string(state));
    }
    // (it went another way than the one asked about; files read by the threads that decode, in turns, for up to 3 % of its time, and for more)
    for(const double share : {0.0, 0.029, 0.031}){
        Decision d;
        d.counts = true;
        Outcome o;
        o.mixedShare = share;
        check(whatToTell(d, o).tells == (share < 0.03), "told: files read between decoding, "+std::to_string(share)+" of its time");
        o.mixedShare = 0;
        o.otherwise = true;
        check(!whatToTell(d, o).tells, "told: another way than asked about");
    }
    Made made;
    made.cpu = true;
    made.seen = false;
    Memory mem;
    Asked a;
    ask(made, mem, a);
    const auto now = [&](){ return std::to_string(mem.state[Zstd].reads.load())+" reads, "+std::to_string(mem.state[Zstd].lostUs.load())+" us lost"; };
    Outcome o;
    afterRead(mem, a.d, o, 30, 0);
    check(mem.state[Zstd].reads.load() == 1 && !mem.state[Zstd].lostUs.load() && mem.state[Zstd].spentUs.load() == 30000, "one read told: "+now());
    o.came = Came::Again; o.lostMs = 7;
    afterRead(mem, a.d, o, 30, 0);
    check(mem.state[Zstd].reads.load() == 1 && mem.state[Zstd].lostUs.load()/100 == 70, "a second run: "+now());
    check(!mem.state[Lz4].reads.load(), "each codec for itself");
}

// A content whose borrowed reads were not worth it (they took five times as long as told) is tried again now and then: with a gain that the lender
// can hold against what a look takes, though what was measured says there is none
void again(){
    Made made;
    made.room = 50;
    Memory mem;
    Asked a;
    ask(made, mem, a);
    Outcome lent;
    lent.came = Came::Borrowed;
    const double zero = a.d.answer.rawZeroMs;
    int borrowed = 0, retried = 0;
    for(int i = 0; i < 400; i++){
        const Decision d = decide(made.f, a.r, mem);
        const bool asks = d.why == Why::Asks;
        if(asks){
            borrowed++;
            retried += d.answer.lentMs >= d.answer.zeroMs;
            check(d.zeroMs > d.ms[0]+a.r.before, "asked again: "+std::to_string(d.zeroMs)+" ms without, "+std::to_string(d.ms[0])+" in lent memory");
        }
        afterRead(mem, d, asks ? lent : Outcome(), asks ? 5*zero : zero, 0);
    }
    check(retried > 0 && borrowed < 20, "borrowed reads that were not worth it: tried "+std::to_string(borrowed)+" times in 400, "+std::to_string(retried)+" of them once more");
}

// What the lender is told once the program's work has ended: an offer costs what it does on an empty stream, whatever was forecast of the wait and
// however long it was, and the read's own way what it takes beside the work as long as that really was
void waits(){
    struct Row { const char* name; double told, real; bool fails, again; };
    for(const Row &w : {Row{"no wait", 0, 0, false, false}, Row{"as long as forecast", 40, 40, false, false}, Row{"twice as long", 40, 80, false, false}, Row{"much shorter", 40, 2, false, false},
                        Row{"not forecast", 0, 40, false, false}, Row{"a read that fails otherwise", 40, 40, true, false}, Row{"asked again by the constants alone", 40, 40, false, true}})
    for(const bool cpu : {false, true}){
        Made m;
        m.room = 50;
        m.cpu = cpu;
        m.strict = w.fails;
        m.busy = w.told;
        // (the CPU decodes beside such work, and the forecast rarely asks then: asked for all the same)
        if(cpu && !w.fails && !w.again) m.f.ask = Switch::Always;
        const std::string name = std::string("the program's work, ")+w.name+(cpu ? ", the CPU's way: " : ": ");
        Memory mem;
        Asked a;
        ask(m, mem, a);
        if(w.again){
            // (borrowed reads that took five times as long as told, until one is tried once more)
            const double own = a.d.answer.rawZeroMs;
            Outcome lent;
            lent.came = Came::Borrowed;
            for(int i = 0; i < 400 && !(a.d.why == Why::Asks && a.d.answer.lentMs >= a.d.answer.zeroMs); i++){
                afterRead(mem, a.d, a.d.why == Why::Asks ? lent : Outcome(), m.busy+(a.d.why == Why::Asks ? 5*own : own), m.busy);
                a.d = decide(m.f, a.r, mem);
            }
            check(a.d.answer.lentMs >= a.d.answer.zeroMs, name+"none tried once more");
        }
        check(a.d.why == Why::Asks && !a.d.ms.empty(), name+words(a.d.why)+" ("+a.d.answer.why+")");
        if(a.d.ms.empty()) continue;
        // (the same state, the stream empty)
        Read r = a.r;
        r.busyMs = 0;
        Facts f = m.f;
        f.ask = Switch::Always;
        const Decision empty = decide(f, r, mem), was = a.d;
        afterWait(a.d, a.r, w.real);
        std::printf("  %-60s offers %.2f, now %.2f, on an empty stream %.2f; own way %.2f, now %.2f\n", name.c_str(), was.ms[0], a.d.ms[0], empty.ms[0], was.zeroMs, a.d.zeroMs);
        for(size_t i = 0; i < a.d.ms.size(); i++){
            // (a try: by the constants alone, and half of the own way's time at most, both without the work)
            const forecast::Answer &t = a.d.answers[i];
            const double should = w.again ? std::min(forecast::inside::lentAt(t, 1, 0), 0.5*(t.toldZeroMs+forecast::inside::zeroAt(t, t.times, 0)))-a.r.before : empty.ms[a.d.offers[i]];
            check(near(a.d.ms[i], should) && should > 0 && a.d.ms[i] <= t.lentMs-a.r.before+1e-9, name+"offer "+std::to_string(i)+" costs "+std::to_string(a.d.ms[i])+" ms, on an empty stream "+std::to_string(should));
        }
        r.busyMs = w.real;
        const double own = w.fails ? 0 : decide(f, r, mem).zeroMs;
        check(near(a.d.zeroMs, own), name+"its own way takes "+std::to_string(a.d.zeroMs)+" ms, beside work as long as that was "+std::to_string(own));
        // (the same with the driver holding up a look at the free memory before the question: that is on no clock here)
        for(const double held : {50.0, 180.0}){
            Clock k(after(0));
            k.stop(Clock::Free, after(0.5)); k.go(after(0.5+held));
            Decision d = was;
            Read q = a.r;
            q.before = k.at(after(a.r.before+held));
            afterWait(d, q, CallerWork::of(k.at(after(w.real > 0 ? w.real+held : 0), true), k.at(after(w.real > 0 ? w.real+held : 0), true)).ms);
            bool same = std::fabs(q.before-a.r.before) < 1e-3 && std::fabs(d.zeroMs-a.d.zeroMs) < 1e-3;
            for(size_t i = 0; i < d.ms.size(); i++) same = same && std::fabs(d.ms[i]-a.d.ms[i]) < 1e-3;
            check(same, name+"after a look of "+std::to_string(held)+" ms: offer "+std::to_string(d.ms[0])+" ms, else "+std::to_string(a.d.ms[0])+"; the own way "+std::to_string(d.zeroMs)+", else "+std::to_string(a.d.zeroMs));
        }
        // (what a lender holds against each other: the time gone by off the own way)
        if(!w.fails && !w.again && !cpu) check(a.d.ms[0] < a.d.zeroMs-std::max(a.r.before, w.real), name+"told "+std::to_string(a.d.ms[0])+" ms, the own way "+std::to_string(a.d.zeroMs-std::max(a.r.before, w.real))+" from now on");
    }
}

// A read that took just as long as told teaches that it was told right, however long it waited for the program's work before the question: borrowed, that
// wait is in its time and all else came after it; refused, the clock leaves the wait out, and the work ended before the question on it
void teaches(){
    for(const double busy : {0.0, 10.0, 50.0}) for(const bool borrowed : {true, false}) for(const bool cpu : {false, true}){
        Made m;
        m.room = 50;
        m.cpu = cpu;
        m.busy = busy;
        m.f.ask = Switch::Always;
        const std::string name = "after work of "+std::to_string((int)busy)+" ms, "+(borrowed ? "borrowed" : "refused")+(cpu ? ", the CPU's way" : "")+": ";
        Memory mem;
        Asked a;
        ask(m, mem, a);
        Read none = a.r;
        none.busyMs = 0;
        const Decision was = decide(m.f, none, mem);
        for(int i = 0; i < 5; i++){
            Decision d = decide(m.f, a.r, mem);
            check(d.why == Why::Asks && !d.ms.empty(), name+words(d.why));
            if(d.ms.empty()) return;
            const Decision before = d;
            afterWait(d, a.r, busy);
            if(!(busy > 0)){
                bool same = d.zeroMs == before.zeroMs && d.ms == before.ms;
                for(size_t k = 0; k < d.answers.size(); k++) same = same && d.answers[k].hostLentMs == before.answers[k].hostLentMs;
                check(same, name+"something changed with an empty stream");
            }
            Outcome o;
            o.came = borrowed ? Came::Borrowed : Came::Nothing;
            if(borrowed){ d.answer = d.answers[0]; afterRead(mem, d, o, std::max(a.r.before, busy)+d.answer.rawLentMs-a.r.before, busy); }
            else afterRead(mem, d, o, d.answer.rawZeroMs, std::min(a.r.before, busy));
            const Decision now = decide(m.f, none, mem);
            const double raw = borrowed ? now.answers[0].rawLentMs-a.r.before : now.answer.rawZeroMs, times = (borrowed ? now.ms[0] : now.answer.zeroMs)/raw;
            if(i == 0 || i == 4) std::printf("  %sread %d teaches %.3f times as long as told (own way %.2f to %.2f ms, offer %.2f to %.2f)\n", name.c_str(), i+1, times, was.zeroMs, now.zeroMs, was.ms[0], now.ms[0]);
            // (what is learnt is kept in steps of 0.2 % or so)
            check(std::abs(times-1) < 0.005, name+"read "+std::to_string(i+1)+" took as long as told and teaches "+std::to_string(times)+" times that");
        }
    }
}

// Before the question a borrowed read beside the program's work is told what it takes after it but for planning and reading, which alone run beside it:
// its bytes go up once that work is over. Where the CPU would decode, the upload is left out (decide says why)
void besideWork(){
    for(const double busy : {5.0, 50.0, 100.0}) for(const bool cpu : {false, true}){
        Made m;
        m.room = 50;
        m.busy = busy;
        m.f.ask = Switch::Always;
        const std::string name = "beside work of "+std::to_string((int)busy)+" ms, the own way "+(cpu ? "the CPU's: " : "the GPU's: ");
        Memory mem;
        Asked a;
        ask(m, mem, a);
        if(cpu) a.r.own = Own::Cpu;
        const Decision told = decide(m.f, a.r, mem);
        Decision after = told;
        afterWait(after, a.r, busy);
        check(told.why == Why::Asks && !told.ms.empty(), name+words(told.why));
        if(told.ms.empty()) return;
        const double takes = busy+after.ms[0], low = takes-told.answers[0].lentMs, up = a.r.stored/(1e6*mem.constants[a.r.codec].uploadGBs);
        std::printf("  %sborrowed told %.2f ms before the question, takes %.2f; its upload %.2f\n", name.c_str(), told.answers[0].lentMs, takes, up);
        check(up > 0.3 && (cpu ? low > 0.9*up && low < 1.5*up+0.5 : low >= 0 && low < 0.5*up+0.5), name+"told "+std::to_string(low)+" ms too little, the upload takes "+std::to_string(up));
    }
}

// After a question in vain nobody is asked for 50 times what it took, then for twice as long each time, 5 s at most, until a read has borrowed; by itself for
// each size and allocator; never where the read would fail, nor for a caller that wants to be asked always
void pauses(){
    Made m;
    m.room = 50;
    m.f.ask = Switch::Forecast;
    Memory mem;
    Asked a;
    const Pauses::Time t0{};
    const auto at = [&](const double ms){ return t0+std::chrono::microseconds((int64_t)(1e3*ms)); };
    ask(m, mem, a);
    Facts always = m.f;
    always.ask = Switch::Always;
    Facts wants = always;                                               // (a lender that wants to be asked wherever there is an offer: it is not during a pause)
    always.pauses = false;
    const Decision asks = decide(always, a.r, mem);
    const uint64_t bytes = (uint64_t)a.r.decoded;
    const auto of_ = [&](const uint64_t n){ Read r = a.r; r.decoded = (double)n; return r; };
    check(asks.why == Why::Asks && bytes > 0 && asks.zeroMs > 0, "pauses: a read that asks");
    const auto why = [&](const Facts &f, const Memory &in, const double ms){ Decision d = asks; lookAtPause(d, f, a.r, in, at(ms)); return d.why; };
    const auto whyOf = [&](const uint64_t n, const double ms){ Decision d = asks; lookAtPause(d, m.f, of_(n), mem, at(ms)); return d.why; };
    Outcome vain, unread, lent, others;
    vain.came = Came::Nothing; lent.came = Came::Borrowed;
    lent.block = leastOf(a.r);
    unread = vain; unread.noLook = true;
    others = unread; others.othersRun = true;
    // (what asking cost, and of the wait before it 1.1 ms at the most)
    double now = 1000, pause = 50*(0.8+1.1);
    check(why(m.f, mem, now) == Why::Asks, "pauses: the first question");
    for(int i = 0; i < 12; i++){
        notePause(mem, m.f, a.r, vain, 0.8, 30, at(now));
        const std::string name = "pauses: after "+std::to_string(i+1)+" in vain, "+std::to_string(pause)+" ms";
        check(why(m.f, mem, now+pause-0.01) == Why::InVain && why(m.f, mem, now+pause+0.01) == Why::Asks, name);
        check(why(always, mem, now+0.01) == Why::Asks && why(wants, mem, now+0.01) == Why::InVain, name+", asked always");
        Facts kind = m.f;
        kind.kind = 1;
        check(why(kind, mem, now+0.01) == Why::Asks, name+", another allocator");
        Decision d = asks;
        d.fails = true;
        lookAtPause(d, m.f, a.r, mem, at(now+0.01));
        check(d.why == Why::Asks, name+", a read that would fail");
        // (asked always, and without prices for its data: no time is known for it, which is not to say that it fails. noRoom: not even its smallest part has room)
        for(const Own own : {Own::Rounds, Own::SmallerParts, Own::Cpu, Own::Fails}) for(const bool noRoom : {false, true}){
            Read r = a.r;
            r.own = own; r.noRoom = noRoom; r.fitted = false; r.readMs = 0;
            Decision e = decide(wants, r, mem);
            check(e.why == Why::Asks, name+", without prices: it asks");
            lookAtPause(e, wants, r, mem, at(now+0.01));
            const bool asks_ = own == Own::Fails || (noRoom && own != Own::Cpu);
            check(e.why == (asks_ ? Why::Asks : Why::InVain), name+", without prices, way "+std::to_string((int)own)+(noRoom ? ", no room" : ""));
        }
        now += pause+0.01;
        pause = std::min(5000.0, 2*pause);
    }
    // (an answer that is not in vain changes nothing of it, and a loan ends it)
    notePause(mem, m.f, a.r, vain, 0.8, 30, at(now));
    notePause(mem, m.f, a.r, unread, 0.8, 30, at(now));
    check(why(m.f, mem, now+4999) == Why::InVain && why(m.f, mem, now+5001) == Why::Asks, "pauses: 5 s, and no longer for the program's threads");
    notePause(mem, m.f, of_(4*bytes), vain, 0.8, 30, at(now+5001));
    check(why(m.f, mem, now+5002) == Why::Asks, "pauses: another size");
    notePause(mem, m.f, a.r, vain, 0.8, 30, at(now+5001));
    notePause(mem, m.f, a.r, lent, 0.8, 30, at(now+5002));
    check(why(m.f, mem, now+5002) == Why::Asks, "pauses: over after a loan");
    notePause(mem, m.f, a.r, vain, 0.8, 30, at(now+5003));
    check(why(m.f, mem, now+5003+94.9) == Why::InVain && why(m.f, mem, now+5003+95.1) == Why::Asks, "pauses: from the beginning after a loan");

    // It holds for the read, whichever blocks it asks for: the forecast is sure of more of them, and smaller ones, from one read to the next. A large read isn't held up by what a small one asked in vain
    {
        now += 20000;
        notePause(mem, m.f, a.r, vain, 0.8, 30, at(now));
        for(size_t n = 1; n <= asks.offers.size(); n++){
            Decision d = asks;
            d.offers.resize(n);
            lookAtPause(d, m.f, a.r, mem, at(now+1));
            check(asks.offers.size() > 1 && d.why == Why::InVain, "pauses: the same read, sure of "+std::to_string(n)+" offers");
        }
        check(whyOf(8*bytes, now+1) == Why::Asks, "pauses: a read eight times as large");
        notePause(mem, m.f, of_(8*bytes), lent, 0.8, 30, at(now+2));
        check(why(m.f, mem, now+3) == Why::Asks, "pauses: over after a larger read's loan");
    }

    // Two arrays of the same decoded size, read in turn: there is a block for one of them only, the other needs a larger one. Whichever comes first, that one borrows each time, and the other asks as
    // seldom as if it were alone. (Three sizes; a read takes 15 to 60 ms, a question 0.5 to 3)
    for(const uint64_t n : {bytes, 8*bytes, 64*bytes}) for(const bool largeFirst : {false, true}) for(const double readMs : {15, 30, 60}) for(const double costMs : {0.5, 1.0, 3.0}){
        int asked[3] = {0, 0, 0}, borrowed = 0;
        for(const bool alone : {true, false}){
            Memory two;
            Read r[2] = {of_(n), of_(n)};
            r[0].offers.resize(1); r[1].offers.resize(1);
            r[0].offers[0].bytes = 100*n/64; r[1].offers[0].bytes = 40*n/64;
            Outcome got = lent;
            got.block = r[1].offers[0].bytes;
            double t = 0;
            for(int i = 0; i < 4000; i++, t += readMs){
                const bool large = (i%2 == 0) == largeFirst;
                if(!large && alone) continue;
                Decision d = asks;
                lookAtPause(d, m.f, r[large ? 0 : 1], two, at(t));
                if(d.why != Why::Asks) continue;
                asked[alone ? 2 : large ? 0 : 1]++;
                borrowed += !large;
                notePause(two, m.f, r[large ? 0 : 1], large ? vain : got, costMs, 0, at(t));
            }
        }
        check(borrowed == 2000 && asked[0] == asked[2] && asked[2] > 3 && asked[2] < 200, "pauses: two arrays of "+std::to_string(n)+" bytes in turn, "+std::to_string(readMs)+" ms a read, "+std::to_string(costMs)+" a question: "+
              std::to_string(borrowed)+" of 2000 borrow, the other asks "+std::to_string(asked[0])+" times, "+std::to_string(asked[2])+" alone");
    }
    // (a block a little smaller is held back as the same one, and one a little below 3/4 isn't; the size is the nearest whole number)
    {
        Memory one;
        Read r = of_(8*bytes);
        r.offers.resize(1);
        r.offers[0].bytes = 4000;
        notePause(one, m.f, r, vain, 0.8, 0, at(0));
        const auto with = [&](const uint64_t block, const double decoded){ Decision d = asks; Read q = r; q.offers[0].bytes = block; q.decoded = decoded; lookAtPause(d, m.f, q, one, at(1)); return d.why; };
        const double size = 8*(double)bytes;
        check(with(3000, size) == Why::InVain && with(9000, size) == Why::InVain && with(2999, size) == Why::Asks, "pauses: nearly the same block");
        Memory two;
        uint64_t p = 1;
        while(p < bytes) p *= 2;
        r.decoded = (double)p;
        notePause(two, m.f, r, vain, 0.8, 0, at(0));
        Decision d = asks;
        r.decoded = (double)p-1e-6;
        lookAtPause(d, m.f, r, two, at(1));
        check(d.why == Why::InVain, "pauses: a size told a little below a power of two");
    }

    // That the program's threads run holds for reads of any size, from the second in a row on, and never for longer than that
    now += 20000;
    for(int i = 0; i < 4; i++, now += 200){
        notePause(mem, m.f, of_(i%2 ? bytes : 8*bytes), others, 0.8, 30, at(now));
        for(const uint64_t n : {bytes/16, bytes, 8*bytes, 64*bytes})
            check(whyOf(n, now+94.9) == (i ? Why::OthersRan : Why::Asks) && whyOf(n, now+95.1) == Why::Asks, "pauses: the threads run, "+std::to_string(i+1)+" in a row, a read of "+std::to_string(n)+" bytes");
    }

    // After the second OthersRun in a row, not for 50 times what asking and the wait before it cost; always the same, and beside what
    // questions in vain leave. Another answer begins the count anew. A loan ends it all for its own size and the smaller ones, not for a larger one
    now += 20000;
    const auto put = [&](const Outcome &o, const double waitMs, const uint64_t of){ notePause(mem, m.f, of_(of), o, 0.8, waitMs, at(now)); };
    const auto left = [&](const double ms, const Why w){ return why(m.f, mem, now+ms-0.01) == w && why(m.f, mem, now+ms+0.01) == Why::Asks; };
    put(lent, 0, bytes);
    put(others, 30, bytes);
    check(why(m.f, mem, now) == Why::Asks, "pauses: the first time that the threads run");
    for(int i = 0; i < 5; i++, now += 200){
        const double wait = i%2 ? 0.3 : 30;
        put(others, wait, bytes);
        check(left(50*(0.8+std::min(wait, 1.1)), Why::OthersRan), "pauses: the threads run, time "+std::to_string(i+2));
    }
    for(const Outcome* const o : {&unread, &lent, &vain}){
        put(others, 0, bytes);
        put(others, 0, bytes);
        now += 6000;
        put(*o, 0, bytes);
        now += 6000;
        put(others, 0, bytes);
        check(why(m.f, mem, now) == Why::Asks, "pauses: the threads run, once after another answer");
        put(others, 0, bytes);
        check(why(m.f, mem, now) == Why::OthersRan, "pauses: the threads run, twice after another answer");
        now += 6000;
    }
    put(lent, 0, bytes);
    put(vain, 0, bytes);
    now += 41;
    for(int i = 0; i < 3; i++) put(others, 0, bytes);
    now += 100;
    put(vain, 0, bytes);
    check(left(80, Why::InVain), "pauses: in vain, the threads having run meanwhile");
    for(const uint64_t of : {bytes/4, bytes/2, 2*bytes, 16*bytes}){
        put(lent, 0, 64*bytes);
        put(vain, 0, bytes);
        put(others, 0, bytes);
        put(others, 0, bytes);
        put(lent, 0, of);
        check(why(m.f, mem, now) == (of > bytes ? Why::Asks : Why::InVain), "pauses: a loan of "+std::to_string(of)+" bytes, for questions of "+std::to_string(bytes));
    }
    // (in the lender's words)
    typedef GpuZarrScratch Z;
    check(reasonOf<Z>(Why::InVain) == Z::NoRoom && reasonOf<Z>(Why::OthersRan) == Z::OthersRun && reasonOf<Z>(Why::HasRoom) == Z::NoReason && reasonOf<Z>(Why::NotFaster) == Z::NoReason, "pauses: said to the lender");
    for(const auto reason : {Z::Threw, Z::NoThread, Z::NoReason, Z::OtherContext}){
        put(lent, 0, bytes);
        put(outcomeOf<Z>(Z::Nothing, reason), 0, bytes);
        check(why(m.f, mem, now) == Why::InVain, "pauses: in vain, for reason "+std::to_string(reason));
    }
    check(outcomeOf<Z>(Z::Nothing, Z::OthersRun).othersRun && !outcomeOf<Z>(Z::Nothing, Z::Unread).othersRun && !outcomeOf<Z>(Z::NotAsked, Z::OthersRun).othersRun, "pauses: said by the lender");
}


// The clock, and how long the program's work went on
void clocks(){
    Clock c(after(0));
    c.stop(Clock::Buffers, after(1)); c.go(after(3));
    c.stop(Clock::Look, after(4)); c.go(after(9));
    c.stop(Clock::Reading, after(10));
    c.stop(Clock::Buffers, after(11)); c.go(after(12));                 // (within the reading)
    c.go(after(20));
    check(near(c.at(after(30)), 13) && near(c.at(after(30), true), 18), "the clock: "+std::to_string(c.at(after(30)))+", "+std::to_string(c.at(after(30), true)));
    check(near(c.at(after(2)), 1) && near(c.at(after(3)), 1) && near(c.at(after(15)), 3), "the clock within its stops");
    check(near(c.took(Clock::Reading), 10) && near(c.took(Clock::Buffers), 2) && near(c.took(Clock::Look), 5), "what it was stopped for");
    struct Seen { double seen, ended, ms; bool exact; };
    for(const Seen &s : {Seen{0, 0.02, 0, true}, Seen{0, 0.9, 0, true}, Seen{19.9, 20, 20, true}, Seen{0, 30, 0, false}, Seen{5, 30, 5, false}, Seen{0.6, 1.5, 1.5, true}}){
        const CallerWork w = CallerWork::of(s.seen, s.ended);
        check(near(w.ms, s.ms) && w.exact == s.exact, "the program's work, seen at "+std::to_string(s.seen)+", over at "+std::to_string(s.ended)+": "+std::to_string(w.ms));
    }
    std::atomic<uint64_t> last{0};
    check(lastBusy(last) < 0, "no such time yet");
    noteBusy(last, 0);
    check(near(lastBusy(last), 0), "an empty stream");
    noteBusy(last, 150); noteBusy(last, 20); noteBusy(last, 3);
    check(near(lastBusy(last), 150), "the longest of three");
    noteBusy(last, 0);
    check(near(lastBusy(last), 20), "the longest of the last three");
    noteBusy(last, 1e9);
    check(lastBusy(last) > 1e5, "a very long one");

    // A read's files from memory (2 ms), or from slow storage: all before the question, all after it, or some of both. It tells the same, and the next
    // read of the content, its files in memory, chooses the same. (Told with the storage's time, the way it took would look far slower)
    for(const bool cpu : {true, false}) for(const Came came : {Came::NotAsked, Came::Borrowed}){
        double zero = 0, lent = 0;
        Why why = Why::Whys;
        for(const auto &ms : std::vector<std::pair<double, double>>{{2, 0}, {0, 2}, {400, 0}, {0, 400}, {150, 250}}){
            Made made;
            made.cpu = cpu;
            made.room = 50;
            made.seen = false;
            made.reading = ms.first;
            Memory mem;
            Asked a;
            ask(made, mem, a);
            // (30 % slower than told, either way)
            const double own = 1.3*(came == Came::Borrowed ? a.d.answer.rawLentMs : a.d.answer.rawZeroMs), memory = fromMemoryMs(mem.constants[Zstd], a.r);
            Clock k(after(0));
            k.stop(Clock::Reading, after(1)); k.go(after(1+ms.first));
            k.stop(Clock::Reading, after(5+ms.first)); k.go(after(5+ms.first+ms.second));
            const double end = own+ms.first+ms.second;
            Outcome o;
            o.came = came;
            const double told = ownMs(mem, a.r, a.d, k.at(after(end), true), k.took(Clock::Reading));
            check(near(told, own+std::min(memory, ms.first+ms.second)), "told of a read with "+std::to_string(ms.first+ms.second)+" ms of reading: "+std::to_string(told));
            afterRead(mem, a.d, o, told, 0);
            const Decision d = decide(made.f, a.r, mem);
            if(why == Why::Whys){ why = d.why; zero = d.answer.zeroMs; lent = d.answer.lentMs; }
            check(d.why == why && std::fabs(d.answer.zeroMs-zero) < 1 && std::fabs(d.answer.lentMs-lent) < 1, std::string(cpu ? "the CPU's way, " : "in rounds, ")+(came == Came::Borrowed ? "borrowed, " : "")+
                  std::to_string(ms.first)+" and "+std::to_string(ms.second)+" ms of reading: the next read "+words(d.why)+", 0 "+std::to_string(d.answer.zeroMs)+" ms, lent "+std::to_string(d.answer.lentMs)+
                  "; with files in memory "+words(why)+", "+std::to_string(zero)+", "+std::to_string(lent));
        }
    }

    // The driver holds up a look at the device's free memory, for 50 or 180 ms, before the question or after it: whichever way the read takes, and whether the
    // same content was read before or not, it tells the same, and the forecast is then the same. What held up the lender counts in full
    for(const bool cpu : {true, false}) for(const bool seen : {false, true}) for(const Came came : {Came::NotAsked, Came::Borrowed}) for(const double held : {0.0, 50.0, 180.0}) for(const int where : {0, 1, 2}){
        if(where == 2 && came != Came::Borrowed) continue;
        const auto after_ = [&](const double hold, double &told, double &before, Memory &mem){
            Made made;
            made.cpu = cpu;
            made.room = 50;
            made.seen = seen;
            Asked a;
            const auto run = [&](const Clock &k, const double at){ before = k.at(after(at)); made.before = before; ask(made, mem, a); };
            Clock k(after(0));
            const double early = where == 0 ? hold : 0;
            if(early > 0){ k.stop(Clock::Free, after(0.5)); k.go(after(0.5+early)); }
            run(k, 1+early);
            const double own = 1.3*(came == Came::Borrowed ? a.d.answer.rawLentMs : a.d.answer.rawZeroMs);
            if(hold > early){ const Clock::What w = where == 1 ? Clock::Free : Clock::Look; k.stop(w, after(1.5)); k.go(after(1.5+hold)); }
            Outcome o;
            o.came = came;
            told = ownMs(mem, a.r, a.d, k.at(after(own+hold), came == Came::Borrowed), 0);
            afterRead(mem, a.d, o, told, 0);
            return decide(made.f, a.r, mem);
        };
        double was = 0, wasBefore = 0, told = 0, before = 0;
        Memory quiet, stalled;
        const Decision q = after_(0, was, wasBefore, quiet), d = after_(held, told, before, stalled);
        const std::string name = std::string(cpu ? "the CPU's way, " : "in rounds, ")+(seen ? "read before, " : "")+(came == Came::Borrowed ? "borrowed, " : "")+std::to_string(held)+" ms "+
                                 (where == 0 ? "at a look before the question: " : where == 1 ? "at a look after it: " : "at the lender's: ")+"told "+std::to_string(told)+", else "+std::to_string(was);
        check(std::fabs(before-wasBefore) < 1e-3, name+"; before the question "+std::to_string(before)+", else "+std::to_string(wasBefore));
        check(std::fabs(told-was-(where == 2 ? held : 0)) < 1e-3, name);
        const std::string next = "; the next read "+std::string(words(d.why))+", 0 "+std::to_string(d.answer.zeroMs)+" ms, lent "+std::to_string(d.answer.lentMs)+", else "+words(q.why)+", "+std::to_string(q.answer.zeroMs)+", "+std::to_string(q.answer.lentMs);
        if(where < 2) check(d.why == q.why && std::fabs(d.answer.zeroMs-q.answer.zeroMs) < 1e-3 && std::fabs(d.answer.lentMs-q.answer.lentMs) < 1e-3, name+next);
        // (told as slower than before, or no more asked for: the forecast says then what its constants do)
        else if(held > 0) check(d.why == Why::NotFaster ? q.why == Why::Asks : d.answer.lentMs > q.answer.lentMs+0.2*held, name+next);
    }

    // The same read beside work of the program of 0, 20 and 150 ms, files read in 0 or 50 ms: the same is learnt of its own way
    double learnt = 0;
    for(const double busy : {0.0, 20.0, 150.0}) for(const double reading : {0.0, 50.0}){
        Made made;
        made.room = 50;
        made.seen = false;
        Memory mem;
        Asked a;
        ask(made, mem, a);
        const double host = a.d.answer.hostZeroMs+made.before, gpu = 1.2*(a.d.answer.rawZeroMs-host), end = std::max(host, busy)+gpu, t = std::max(host, busy)+gpu/2;
        Clock k(after(0));
        if(reading > 0){ k.stop(Clock::Reading, after(t)); k.go(after(t+reading)); }
        afterRead(mem, a.d, Outcome(), k.at(after(end+reading)), busy);
        const double z = decide(made.f, a.r, mem).answer.zeroMs;
        if(learnt == 0) learnt = z;
        check(z > a.d.answer.rawZeroMs && std::fabs(z-learnt) < 1, "the program's work "+std::to_string(busy)+" ms, reading "+std::to_string(reading)+" ms: learnt "+std::to_string(z)+" ms, else "+std::to_string(learnt));
    }
}
// Two parts at once, the first offer: where its own forecast tells it to be faster than the read's own way, whatever one at a time is told; that is offered
// after it, but in a smaller block; the only offer where the read goes one whole part at a time without. And what came of it
void pairs(){
    int taken = 0, left = 0, alone_ = 0;
    for(const size_t parts : {2, 3, 8}) for(const bool overlap : {true, false}) for(const bool larger : {true, false}) for(const double times : {1.0, 40.0}){
        Made m;
        m.cpu = true;
        m.parts = parts;
        Memory mem;
        Asked a;
        ask(m, mem, a);
        const std::string name = "two of "+std::to_string(parts)+" parts at once"+(overlap ? "" : ", no faster")+(times > 1 ? ", dear" : "")+(larger ? ": " : ", its block no larger: ");
        const Decision alone = a.d;
        const size_t all = alone.offers.size();
        Offer o;
        o.pair = true;
        o.bytes = larger ? 2*a.r.offers[0].bytes : a.r.offers[0].bytes;
        // (dear: so many batches that nobody would borrow for them)
        o.lent = alike(a.r.stored, a.r.decoded, a.r.frames, (double)(parts*m.chunks), (size_t)times > 1 ? 5000 : parts);
        o.lent.inFlight = overlap ? 2 : 1;
        a.r.offers.insert(a.r.offers.begin(), o);
        const Decision d = decide(m.f, a.r, mem);
        check(alone.why == Why::Asks && d.why == Why::Asks, name+words(d.why));
        if(d.offers.empty() || alone.offers.empty()) continue;
        const forecast::Answer both = forecast::ask(mem.state[Zstd], mem.constants[Zstd], questionOf(a.r, &a.r.offers[0]));
        const bool better = both.way == forecast::Borrow;
        // (what is not offered is kept too: a read that goes without compares for it)
        check(d.all.size() == a.r.offers.size(), name+"the forecast of "+std::to_string(d.all.size())+" of "+std::to_string(a.r.offers.size())+" offers kept");
        check((d.offers[0] == 0) == better && better == (both.lentMs < both.zeroMs), name+std::to_string(both.lentMs)+" ms against "+std::to_string(both.zeroMs));
        (better ? taken : left)++;
        if(better){
            check(std::fabs(d.ms[0]-(both.lentMs-a.r.before)) < 1e-9 && d.answers[0].lentMs == both.lentMs && d.answer.lentMs == both.lentMs, name+"told "+std::to_string(d.ms[0])+" ms");
            check(d.offers.size() == all+(larger ? 1 : 0) && d.offers[1] == (larger ? 1u : 2u), name+std::to_string(d.offers.size())+" offers, one at a time "+std::to_string(all));
        }
        else check(d.offers.size() == all && d.offers[0] == 1 && d.ms == alone.ms, name+"one at a time as ever");
        // (told to ask always: two at once, whatever the times)
        Facts always = m.f;
        always.ask = Switch::Always;
        const Decision told = decide(always, a.r, mem);
        check(!told.offers.empty() && told.offers[0] == 0, name+"not offered though told to ask always");
        // (a read that would not ask for one part at a time asks for two all the same)
        Read cheap = a.r;
        cheap.offers.resize(2);
        cheap.offers[1].lent = alike(cheap.stored, cheap.decoded, cheap.frames, (double)(parts*m.chunks), 5000);
        const Decision two = decide(m.f, cheap, mem);
        check(better ? two.offers == std::vector<size_t>{0} : two.offers.empty() && two.why == Why::NotFaster, name+"by its own forecast alone: "+words(two.why));
        // (room for one whole part, none for two: nothing else is offered)
        Read one = a.r;
        one.own = Own::OnePart;
        one.ownBatches = alike(one.stored, one.decoded, one.frames, (double)(parts*m.chunks), parts);
        one.offers.resize(1);
        const Decision only = decide(m.f, one, mem);
        const forecast::Answer its = forecast::ask(mem.state[Zstd], mem.constants[Zstd], questionOf(one, &one.offers[0]));
        check(its.zeroMs > 0 && (its.way == forecast::Borrow ? only.why == Why::Asks && only.offers == std::vector<size_t>{0} : only.why == Why::NotFaster && only.offers.empty()) && only.zeroMs > 0 && only.counts,
              name+"one whole part at a time without: "+words(only.why)+", "+std::to_string(its.lentMs)+" ms against "+std::to_string(its.zeroMs));
        alone_ += only.why == Why::Asks;
        if(times > 1) check(only.why == Why::NotFaster, name+"one whole part at a time without, and asked");
        // (files read beside the GPU's work hide it: nothing is learnt)
        Outcome came;
        came.came = Came::Borrowed;
        check(whatToTell(d, came).tells, name+"it teaches");
        came.hidden = true;
        check(!whatToTell(d, came).tells, name+"it teaches though reading hid the GPU's work");
    }
    std::printf("two parts at once: taken %d times, left %d; beside one whole part at a time %d\n", taken, left, alone_);
    check(taken >= 6 && left >= 6 && alone_ > 0, "two parts at once: taken "+std::to_string(taken)+" times, left "+std::to_string(left)+"; beside one whole part at a time "+std::to_string(alone_));
}
}  // namespace

// A program's 400 equal reads. One that is made to compare with, but teaches nothing of the way asked about (it went another one, or is told as another offer's), is a comparison made, for every offer that was
// due: the next read borrows again, with none of them due. Where its time holds more than its own (a wait for another call, its files' time) it is made again until eight such have been seen,
// from then on twice at the most, once after a run without one that counts, and no more after two; where it failed, until one doesn't. No read borrows in one offer while another that is told faster is due: that would put its comparison off.
// (A: borrows, a: with an offer due, f: a faster one, c: compares, -: another reason not to ask)
void comparisons(){
    typedef std::function<Outcome(int)> Own;                 // of the k-th comparison, from 0 on
    const auto program = [&](const Made &made, const Own &own, const double ownTook, std::string &how, std::vector<int> &runs){
        Memory mem;
        int asks = 0;
        size_t made_ = 0;
        for(int i = 0; i < 400; i++){
            Asked a;
            ask(made, mem, a);
            const bool asked = a.d.why == Why::Asks;
            bool due = false, faster = false;
            for(const forecast::Answer &x : a.d.all){ due = due || x.due; faster = faster || (x.due && x.lentMs < a.d.answer.lentMs); }
            asks += asked;
            const bool compares = !asked && due;
            if(compares){ if(!how.empty() && how.back() == 'c') runs.back()++; else runs.push_back(1); }
            how += asked ? faster ? 'f' : due ? 'a' : 'A' : compares ? 'c' : '-';
            Outcome o;
            if(asked) o.came = Came::Borrowed;
            else if(compares) o = own((int)made_++);
            afterRead(mem, a.d, o, asked ? a.d.answer.rawLentMs : compares && ownTook ? std::max(ownTook, 0.0) : a.d.answer.rawZeroMs, 0, 500);
        }
        return asks;
    };
    Outcome good, way, waited, failed, mixed, left;
    left.came = Came::Nothing;
    left.givenUp = left.noLook = true;
    way.otherwise = waited.waited = failed.failed = true;
    mixed.mixedShare = 0.2;
    // (from the forecast's text. All comparisons waited: made again until eight such have been seen, the ninth isn't: 9 in a row. None was told since, so then one is made again: 2. And then none: 1 each time.
    // Two that waited (w) and a told one (t), in turn: made again until the eighth, which the fourth row of three holds. From then on a row ends with a told one, or with one that waited and finds two made again
    // before it, told ones between them or not; one, where the row before ended so and none was told since. So after those four: w, w t, w w, t, w w t, and the same over and over)
    const std::vector<int> once{1}, fewer{9, 2, 1}, thirds{3, 3, 3, 3, 1, 2, 2, 1, 3};
    struct Row { const char* name; Own own; double ms; std::vector<int> runs; };          // (how many comparisons in a row: as in runs, and from then on as in the last five of them, over and over, or the last one)
    const std::vector<Row> rows{
        {"teaches", [&](int){ return good; }, 0, once},
        {"goes another way", [&](int){ return way; }, 35, once},
        {"goes another way every other time", [&](int k){ return k%2 ? good : way; }, 0, once},
        {"waited for another call", [&](int){ return waited; }, 500, fewer},
        {"has its files' time mixed in", [&](int){ return mixed; }, 500, fewer},
        {"waited for another call, but for every third time", [&](int k){ return k%3 == 2 ? good : waited; }, 0, thirds},
        {"failed, the first time", [&](int k){ return k ? good : failed; }, 0, {2, 1}},
        {"failed", [&](int){ return failed; }, 1, {396}},
        {"was given up on", [&](int){ return left; }, 500, fewer},
        {"has no time left once all else is taken off", [&](int){ return good; }, -1, fewer}};
    for(const bool cpu : {false, true}) for(const Row &r : rows){
        Made made;
        made.seen = false;
        made.cpu = cpu;
        made.room = 50;
        std::string how, is;
        std::vector<int> runs;
        const int asks = program(made, r.own, r.ms, how, runs);
        bool right = !runs.empty();
        for(size_t i = 0; i < runs.size(); i++){
            is += " "+std::to_string(runs[i]);
            // (the last one may be cut off by the end)
            const size_t n = r.runs.size(), again = n > 5 ? 5 : 1;
            const int want = r.runs[i < n ? i : n-again+(i-n)%again];
            right = right && (runs[i] == want || (i+1 == runs.size() && how.back() == 'c' && runs[i] < want));
        }
        const std::string name = std::string(cpu ? "the CPU's way" : "in rounds")+", a comparison that "+r.name+": ";
        std::printf("%s%d of 400 ask, comparisons in a row:%s, %s\n", name.c_str(), asks, is.c_str(), how.substr(0, 120).c_str());
        check(right && how.find("ca") == std::string::npos && how.find('f') == std::string::npos && how.find('-') == std::string::npos, name+is+", "+how);
    }
}

// Reads of several parts: each part is a batch of its own at the least, whatever its size, and the forecast is of all of them one after the other
void severalParts(){
    const forecast::Constants cards[] = {gpuask::pricesFor(7, 1.335), gpuask::pricesFor(8, 1.41)};
    const auto part = [](const double mb, const uint64_t chunkBytes, const double share = 0.6){ PartOf p; p.chunks = (size_t)std::max(1.0, std::ceil(1e6*mb/(double)chunkBytes)); p.decoded = (double)(p.chunks*chunkBytes); p.stored = share*p.decoded; return p; };
    // (the batches of a list of parts, with what each holds)
    const auto look = [&](const std::vector<PartOf> &parts, const size_t n, const std::string &name, const bool lent){
        const Work w = workOf((uint64_t)parts[0].decoded);
        const Batches all = byParts(parts, (double)w.decoded, (double)w.frames, (double)parts[0].chunks, n, lent);
        check(all.batch.size() == parts.size() && all.batch[0].times == (int)std::min(n, parts[0].chunks), name+": the first part's batches");
        double stored = 0, decoded = 0, frames = 0, units = 0, should = 0, shouldStored = 0, chunks = 0;
        for(size_t i = 0; i < parts.size(); i++){
            const forecast::Batch &b = all.batch[i];
            check(b.times >= 1 && b.times <= (int)parts[i].chunks && std::fabs(b.stored*b.times/parts[i].stored-1) < 1e-9,
                  name+": part "+std::to_string(i)+" in "+std::to_string(b.times));
            // (cut as split does, from the front by bytes, whole chunks: never fewer than told in lent memory, never more by the read's own way)
            const size_t mine = std::min(n, parts[0].chunks), each = (parts[0].chunks+mine-1)/mine, least = parts[0].chunks/mine;
            const double one = parts[0].decoded/(double)parts[0].chunks, chunk = parts[i].decoded/(double)parts[i].chunks;
            const size_t few = std::max<size_t>(1, (size_t)((double)each*one/chunk+1e-6)), many = std::max<size_t>(1, (size_t)((double)least*one/chunk+1e-6));
            if(i) check(lent ? b.times >= (int)((parts[i].chunks+few-1)/few) : b.times <= (int)((parts[i].chunks+many-1)/many), name+": part "+std::to_string(i)+(lent ? " in lent memory" : " by its own way")+" told in "+std::to_string(b.times));
            // (in lent memory: the bytes of a batch, both kinds, fit where the first part's largest one did, unless it is one chunk; and with chunks like the
            // first part's no more batches than that takes)
            if(i && lent){
                const double both = (parts[i].stored+parts[i].decoded)/(double)parts[i].chunks, room = (double)each*(parts[0].stored+parts[0].decoded)/(double)parts[0].chunks;
                const size_t holds = (parts[i].chunks+(size_t)b.times-1)/(size_t)b.times;
                check(holds == 1 || (double)holds*both <= room*(1+1e-9), name+": part "+std::to_string(i)+" in "+std::to_string(b.times)+": a batch of "+std::to_string((double)holds*both/1e6)+" MB, the first part's "+std::to_string(room/1e6));
                if(std::fabs(chunk/one-1) < 1e-9 && std::fabs(both*(double)parts[0].chunks/(parts[0].stored+parts[0].decoded)-1) < 1e-9)
                    check(b.times <= (int)((parts[i].chunks+least-1)/least), name+": part "+std::to_string(i)+" of like chunks in "+std::to_string(b.times));
            }
            stored += b.times*b.stored; decoded += b.times*b.decoded; frames += b.times*b.frames; units += b.times*b.units;
            should += parts[i].decoded; shouldStored += parts[i].stored; chunks += (double)parts[i].chunks;
        }
        check(std::fabs(stored/shouldStored-1) < 1e-9 && std::fabs(decoded/should-1) < 1e-9 && std::fabs(units/chunks-1) < 1e-9 && std::fabs(frames/w.frames/(should/parts[0].decoded)-1) < 1e-9, name+": the whole read's bytes, frames and chunks");
        // (its files in memory and its uploads beside the part before it: less than the parts' times added by that much at most)
        for(const forecast::Constants &k : cards){
            double sum = 0, host = 0;
            for(const forecast::Batch &b : all.batch){
                forecast::Plan one;
                one.batches = &b;
                one.count = 1;
                sum += forecast::planMs(k, w, one, 4, 1, nullptr);
                host += b.times*b.stored*(1/k.readGBs+1/k.uploadGBs)/1e6+b.times*(k.eachMs+b.frames*k.readFrameUs/1e3);
            }
            const double told = forecast::planMs(k, w, all.plan(), 4, 1, nullptr);
            check(told <= sum*(1+1e-9) && told >= sum-host-1e-6, name+": told "+std::to_string(told)+" ms, its parts "+std::to_string(sum));
        }
        return all;
    };
    // 32 and 15 MB
    for(const uint64_t chunk : {uint64_t(512*KiB), uint64_t(2*MiB)}){
        const std::vector<PartOf> two{part(32, chunk), part(15, chunk)};
        const Batches b = look(two, 1, "32 and 15 MB", true);
        check(b.batch.size() == 2 && b.batch[0].times == 1 && b.batch[1].times == 1, "32 and 15 MB are two batches");
        const Work w = workOf((uint64_t)two[0].decoded);
        PartOf whole;
        whole.chunks = two[0].chunks+two[1].chunks; whole.stored = two[0].stored+two[1].stored; whole.decoded = two[0].decoded+two[1].decoded;
        const double like = whole.decoded/two[0].decoded;
        const Batches one = alike(whole.stored, like*(double)w.decoded, like*(double)w.frames, (double)whole.chunks, 1);
        for(const forecast::Constants &k : cards){
            const double told = forecast::planMs(k, w, b.plan(), 4, 1, nullptr), asOne = forecast::planMs(k, w, one.plan(), 4, 1, nullptr);
            std::printf("32 and 15 MB, chunks of %d KiB: %.1f ms, as one batch %.1f\n", (int)(chunk/KiB), told, asOne);
            check(told > 1.2*asOne, "32 and 15 MB: told "+std::to_string(told)+" ms, as one batch "+std::to_string(asOne));
        }
    }
    // Later parts that compress worse, and one whose chunks don't share out evenly
    const auto chunks = [](const size_t n, const double share){ PartOf p; p.chunks = n; p.decoded = (double)(n*uint64_t(512*KiB)); p.stored = share*p.decoded; return p; };
    const Batches worse = look({chunks(38, 0.2), chunks(51, 0.95)}, 4, "stored worse later", true), uneven = look({chunks(17, 0.6), chunks(51, 0.6)}, 5, "17 chunks in 5, then 51", true);
    check(uneven.batch[1].times == 17, "17 chunks in 5, then 51: in "+std::to_string(uneven.batch[1].times));
    std::printf("38 chunks in 4, then 51 that compress worse: in %d; 17 in 5, then 51: in %d\n", worse.batch[1].times, uneven.batch[1].times);
    // Made-up lists, with a last part of any size
    uint32_t x = 99;
    const auto dice = [&](const uint32_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x%n; };
    for(int i = 0; i < 300; i++){
        const uint64_t chunk = (uint64_t)(64*KiB) << dice(7);
        const double mb = 8+dice(57);
        std::vector<PartOf> parts;
        const bool alikeAll = i%2 == 0;
        const auto share = [&]{ return alikeAll ? 0.6 : 0.05+0.01*dice(95); };
        for(uint32_t k = 0, n = 1+dice(6); k < n; k++) parts.push_back(part(mb, chunk, share()));
        parts.push_back(part(mb*(1+dice(100))/100, chunk, share()));
        const size_t n = 1+dice(12);
        const Batches in = look(parts, n, "list "+std::to_string(i), true), own = look(parts, n, "list "+std::to_string(i), false);
        for(size_t k = 0; k < parts.size(); k++) check(in.batch[k].times >= own.batch[k].times, "list "+std::to_string(i)+": in lent memory in fewer than by its own way");
    }
}

// What the CPU decompresses before it first waits for the program's work reaches the forecast: beside work that is longer than the read, that much less comes after it
void cpuAhead(){
    double after[3], done[3];
    const double shares[3] = {0, 0.25, 1};
    double alone = 0;
    for(int i = 0; i < 3; i++){
        Made m;
        m.cpu = true;
        m.seen = false;
        m.before = 0;
        Memory mem;
        Asked a;
        ask(m, mem, a);
        a.r.cpuAheadBytes = shares[i]*a.r.decoded;
        a.r.busyMs = 1000;
        a.d = decide(m.f, a.r, mem);
        alone = a.d.answer.rawZeroMs;
        done[i] = a.d.answer.hostZeroMs;
        after[i] = a.d.answer.zeroMs-1000;
    }
    std::printf("on the CPU, %.1f ms alone: after the program's work %.2f ms with nothing decompressed before it, %.2f with a quarter, %.2f with all\n", alone, after[0], after[1], after[2]);
    check(alone > 0 && near(done[0], 0) && near(after[0], alone), "nothing decompressed before the wait: "+std::to_string(after[0])+" ms after it, alone "+std::to_string(alone));
    check(done[2] > 0.5*alone && near(done[1], 0.25*done[2]) && near(after[1], alone-done[1]) && near(after[2], alone-done[2]), "a quarter, and all: "+std::to_string(after[1])+" and "+std::to_string(after[2])+" ms after the wait, alone "+std::to_string(alone));
}

// A question in vain costs a read on the CPU no more than what it would have decompressed beside the program's work, however long it waited for that work;
// a read whose own way is on the GPU waits for it all the same
void lostWaits(){
    for(const bool cpu : {true, false}){
        Made m;
        m.cpu = cpu;
        m.seen = false;
        m.before = 0;
        Memory mem;
        Asked a;
        ask(m, mem, a);
        if(cpu) a.r.cpuAheadBytes = a.r.decoded;
        a.r.busyMs = 1000;
        a.d = decide(m.f, a.r, mem);
        const double host = a.d.answer.times*a.d.answer.hostZeroMs;
        check(!cpu || (a.r.own == Own::Cpu && host > 1 && host < 500), "its own way is the CPU's, "+std::to_string(host)+" ms of it beside the program's work");
        for(const double wait : {0.0, 0.5*host, 5*host, 1000.0}){
            const double lost = lostWaitMs(a.r, a.d, wait), want = cpu ? std::min(wait, host) : 0;
            check(near(lost, want), std::string(cpu ? "on the CPU" : "on the GPU")+", a wait of "+std::to_string(wait)+" ms: "+std::to_string(lost)+" of it lost, not "+std::to_string(want));
        }
    }
}

// Programs of one content whose reads find now more room, now less, and take now longer than told, now less: so some of a read's offers are well known and others hardly, and one that is told faster than
// all that are worth it may be due to compare with. Then the read is that comparison: it asks nobody, or it would put it off each time
void fasterOneDue(){
    long put = 0, off = 0, asks = 0;
    for(const bool cpu : {false, true}) for(uint32_t seed = 1; seed <= 20; seed++){
        uint32_t x = 7919*seed;
        const auto dice = [&](const uint32_t n){ x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x%n; };
        Memory mem;
        const double slow = 0.8+0.1*dice(6);
        for(int i = 0; i < 200; i++){
            Made made;
            made.seen = false;
            made.cpu = cpu;
            made.room = 18+8*dice(5);
            Asked a;
            ask(made, mem, a);
            const bool asked = a.d.why == Why::Asks;
            double least = 1e30, due = 1e30;
            for(const forecast::Answer &w : a.d.all) if(w.way == forecast::Borrow) least = std::min(least, w.lentMs);
            for(const forecast::Answer &w : a.d.all) if(w.due) due = std::min(due, w.lentMs);
            put += asked && due < least;
            off += !asked && least < 1e30 && due < least;
            asks += asked;
            Outcome o;
            if(asked) o.came = Came::Borrowed;
            afterRead(mem, a.d, o, asked ? a.d.answers[0].rawLentMs*slow*(0.9+0.05*dice(5)) : a.d.answer.rawZeroMs*(0.9+0.05*dice(5)), 0);
        }
    }
    std::printf("a faster offer due: %ld reads compared for it though another one was worth it, %ld borrowed all the same, of %ld that asked\n", off, put, asks);
    check(!put && off > 0, "a faster offer due: "+std::to_string(put)+" reads put its comparison off, "+std::to_string(off)+" made it");
}

// A read that the driver refused, though there had seemed to be room: 200 reads of that size after it all ask, as ones that would fail, though borrowing takes three times as long as told and a comparison
// is due; other sizes don't. A loan ends nothing, a read served without lent memory does
void refused(){
    for(const bool said : {false, true}){
        Memory mem;
        Made made;
        made.seen = false;
        made.room = 50;
        const auto next = [&](){
            Asked a;
            ask(made, mem, a);
            a.r.wholeBytes = made.chunk*made.chunks;
            if(a.r.own != Own::Whole && mem.pauses.fails(a.r.wholeBytes)){ a.r.own = Own::Fails; a.d = decide(made.f, a.r, mem); }
            lookAtPause(a.d, made.f, a.r, mem, T0);
            Outcome o;
            if(a.d.why == Why::Asks){ o.came = Came::Borrowed; o.block = a.r.offers[a.d.offers[0]].bytes; }
            notePause(mem, made.f, a.r, o, 1, 0, T0);
            afterRead(mem, a.d, o, (a.d.why == Why::Asks ? 1.5 : 1)*a.d.answer.rawZeroMs, 0);
            return a;
        };
        const uint64_t size = (uint64_t)next().r.wholeBytes;
        if(said) mem.pauses.failed(size, true);
        check(size > 0 && mem.pauses.fails(size) == said && !mem.pauses.fails(4*size) && !mem.pauses.fails(size/4), "a read refused: which sizes ask after it");
        int asks = 0;
        for(int i = 0; i < 200; i++) asks += next().d.why == Why::Asks;
        std::printf("a read %s: %d of the 200 after it ask\n", said ? "refused" : "not refused", asks);
        check(said ? asks == 200 : asks < 100, "a read refused or not: "+std::to_string(asks)+" of the 200 after it ask");
        mem.pauses.failed(size, false);
        asks = 0;
        for(int i = 0; i < 200; i++) asks += next().d.why == Why::Asks;
        check(asks < 100, "one served without lent memory: "+std::to_string(asks)+" of the 200 after it ask");
    }
}

// Loans that end well, but whose time isn't their own: a program that makes only such ones, from the first on or after one or five that were told, still gets its comparisons with the read's own way
void loansNotTold(){
    Outcome good, waited, mixed, left, way;
    good.came = waited.came = mixed.came = left.came = way.came = Came::Borrowed;
    way.otherwise = true;
    waited.waited = true;
    mixed.mixedShare = 0.2;
    left.givenUp = true;
    struct Row { const char* name; const Outcome &o; double ms; };
    for(const Row &r : {Row{"waited after the question", waited, 0}, Row{"have their files' time mixed in", mixed, 0}, Row{"were given up", left, 0}, Row{"have no time left", good, -1}, Row{"went another way", way, 0}})
    for(const bool cpu : {false, true}) for(const int told : {0, 1, 5}){
        Memory mem;
        Made made;
        made.seen = false;
        made.cpu = cpu;
        made.room = 50;
        std::string how;
        int loans = 0;
        for(int i = 0; i < 400; i++){
            Asked a;
            ask(made, mem, a);
            const bool asked = a.d.why == Why::Asks, as = asked && loans++ < told;
            how += asked ? as ? 'A' : 'w' : 'c';
            const double takes = asked ? a.d.answer.rawLentMs : a.d.answer.rawZeroMs;
            afterRead(mem, a.d, !asked ? Outcome() : as ? good : r.o, asked && !as && r.ms ? 0 : takes, 0, takes+1);
        }
        const size_t from = how.find('w');
        const long c = from == std::string::npos ? 0 : std::count(how.begin()+(long)from, how.end(), 'c');
        const std::string name = std::string("loans that ")+r.name+(cpu ? ", the CPU's way" : ", in rounds")+", after "+std::to_string(told)+" told: ";
        std::printf("%s%ld comparisons in %zu reads, %s\n", name.c_str(), c, how.size()-std::min(how.size(), from), how.substr(0, 90).c_str());
        check(from != std::string::npos && c > 3, name+std::to_string(c)+" comparisons, "+how);
    }
}

// Every loan counts once, by the one or the other of the forecast's two functions: told, its time is time spent reading; one that waited adds none, and no loss. One that failed counts by neither
void loansCount(){
    struct Row { const char* name; bool failed, waited, otherwise, givenUp; double mixed, ms; int reads; bool told; };
    const Row rows[] = {
        {"its own time", false, false, false, false, 0, 30, 1, true},
        {"another way", false, false, true, false, 0, 30, 1, true},
        {"waited", false, true, false, false, 0, 30, 1, false},
        {"files' time mixed in", false, false, false, false, 0.2, 30, 1, false},
        {"given up", false, false, false, true, 0, 30, 1, false},
        {"no time left", false, false, false, false, 0, -1, 1, false},
        {"another way, waited", false, true, true, false, 0, 30, 1, false},
        {"another way, given up", false, false, true, true, 0, 30, 1, false},
        {"another way, no time left", false, false, true, false, 0, -1, 1, false},
        {"failed", true, false, false, false, 0, 30, 0, false},
        {"failed, waited", true, true, false, false, 0, 30, 0, false},
        {"failed, given up", true, false, false, true, 0, 30, 0, false},
        {"failed, another way", true, false, true, false, 0, 30, 0, false},
        {"failed, no time left", true, false, false, false, 0, -1, 0, false}};
    for(const bool cpu : {false, true}) for(const Row &r : rows){
        Memory mem;
        Made made;
        made.seen = false;
        made.cpu = cpu;
        made.room = 50;
        Asked a;
        for(int i = 0; i < 20 && a.d.why != Why::Asks; i++){ ask(made, mem, a); if(a.d.why != Why::Asks) afterRead(mem, a.d, Outcome(), a.d.answer.rawZeroMs, 0); }
        const forecast::State &s = mem.state[a.d.codec];
        const uint64_t reads = s.reads.load(), spent = s.spentUs.load(), lost = s.lostUs.load();
        Outcome o;
        o.came = Came::Borrowed;
        o.failed = r.failed; o.waited = r.waited; o.otherwise = r.otherwise; o.givenUp = r.givenUp; o.mixedShare = r.mixed;
        afterRead(mem, a.d, o, r.ms, 0, 1000);
        const std::string name = std::string("a loan, ")+r.name+(cpu ? ", the CPU's way" : ", in rounds");
        check(a.d.why == Why::Asks && s.reads.load() == reads+(uint64_t)r.reads && (s.spentUs.load() > spent) == r.told && (r.told || s.lostUs.load() == lost),
              name+": counts as "+std::to_string(s.reads.load()-reads)+" reads, "+std::to_string(s.spentUs.load()-spent)+" us spent reading, "+std::to_string(s.lostUs.load()-lost)+" lost");
    }
}

// A program all of whose reads wait: it borrows on while its loans take no longer with their waits than its comparisons with theirs, and no more once they take much longer. The time that counts is the
// read's, as of a comparison; the one from the call's beginning to its end only where nothing is left of that
void loansThatWait(){
    struct Row { const char* name; double loan, whole; bool goesOn; };         // (times the time that a comparison takes with its wait)
    for(const Row &r : {Row{"as long as the comparisons", 1, 20, true}, Row{"four times as long", 4, 0.1, false}, Row{"as long, no time left", -1, 1, true}, Row{"four times as long, no time left", -1, 4, false}})
    for(const bool cpu : {false, true}){
        Memory mem;
        Made made;
        made.seen = false;
        made.cpu = cpu;
        made.room = 50;
        Outcome zero, lent;
        lent.came = Came::Borrowed;
        zero.waited = true;
        lent.waited = r.loan > 0;
        int asks = 0, no = 0;
        std::string how;
        for(int i = 0; i < 300; i++){
            Asked a;
            ask(made, mem, a);
            // (the first one is told: a content needs one before it may borrow)
            const bool asked = a.d.why == Why::Asks, first = !i && !asked;
            const double takes = 3*a.d.answer.rawZeroMs;
            asks += i >= 100 && asked;
            no += i >= 100 && !asked && !std::strcmp(a.d.answer.why, "not faster where it waits");
            how += asked ? 'A' : a.d.answer.due ? 'c' : '-';
            afterRead(mem, a.d, asked ? lent : first ? Outcome() : zero, asked ? r.loan*takes : first ? a.d.answer.rawZeroMs : takes, 0, asked ? r.whole*takes : takes);
        }
        const std::string name = std::string("a program that always waits, its loans ")+r.name+(cpu ? ", the CPU's way" : ", in rounds")+": "+std::to_string(asks)+" of the last 200 ask, "+std::to_string(no)+" not faster where they wait";
        std::printf("%s, %s\n", name.c_str(), how.substr(0, 90).c_str());
        check(r.goesOn ? asks > 150 && !no : asks < 60 && no > 100, name+", "+how);
        if(r.goesOn) continue;
        // (nothing waits any more: every read as with 0 takes 1/64 off what the loans were too long by, told ones too, and 4 at the most lie above the 6 it needs)
        int more = 0;
        for(; more < 1000; more++){
            Asked a;
            ask(made, mem, a);
            if(a.d.why == Why::Asks) break;
            afterRead(mem, a.d, Outcome(), a.d.answer.rawZeroMs, 0);
        }
        check(more <= 4*64+1, name+": once nothing waits, "+std::to_string(more)+" reads until the next loan");
    }
}

// A program of 200 reads whose questions are refused with no look: because the program's other threads run, or because the file is still to be read. What that cost, whole, is booked once a read, and the
// account ends it: a question is asked only while what was lost is no more than 20 ms or 2 % of the time spent reading (Constants::allowMs, budget). So all of them cost at most the larger of the two and
// the last question's time. The pauses don't see to that: Unread has none, and one refusal between two loans none either
void refusedQuestions(){
    struct Row { const char* name; double refusalMs; bool unread, loans; };
    for(const bool cpu : {false, true}) for(const Row &r : {Row{"the files still to be read, at each question", 12, true, false}, Row{"the threads run at every other question, and loans", 12, false, true},
                                                           Row{"the threads run at every other read, cheap refusals", 0, false, true}}){
        const bool cheap = !(r.refusalMs > 0);
        Memory mem;
        Made made;
        made.codec = Lz4;
        made.ownForecast = true;
        made.seen = false;                // (else each question tells one more read)
        made.cpu = cpu;
        made.room = 50;
        double now = 1000, zeros = 0, took = 0, booked = 0;
        int questions = 0, refusals = 0, loans = 0;
        std::string how;
        for(int i = 0; i < 200; i++){
            Asked a;
            ask(made, mem, a);
            const Pauses::Time at = Pauses::Time{}+std::chrono::microseconds((int64_t)(1e3*now));
            lookAtPause(a.d, made.f, a.r, mem, at);
            const bool asked = a.d.why == Why::Asks, runs = cheap ? i%2 == 0 : r.unread || questions%2 == 0;
            const double refusal = cheap ? 0.05+0.05*(i%6) : r.refusalMs, zero = a.d.answer.rawZeroMs, lent = 0.9*zero;
            Outcome o;
            if(asked && runs){
                o = outcomeOf<GpuZarrScratch>(GpuZarrScratch::Nothing, r.unread ? GpuZarrScratch::Unread : GpuZarrScratch::OthersRun);
                o.lookMs = refusal;
                booked += refusal;
            }
            else if(asked) o.came = Came::Borrowed;
            const double ms = asked && !runs ? lent : zero;
            if(asked) notePause(mem, made.f, a.r, o, refusal, 0, at);
            afterRead(mem, a.d, o, ms, 0);
            questions += asked;
            refusals += asked && runs;
            loans += asked && !runs;
            zeros += zero;
            took += ms+(asked && runs ? refusal : 0);
            now += ms+(asked && runs ? refusal : 0);
            how += !asked ? '-' : runs ? 'r' : 'L';
        }
        const double most = std::max(mem.constants[Lz4].allowMs, mem.constants[Lz4].budget*zeros), lost = (double)mem.state[Lz4].lostUs.load()/1e3;
        const std::string name = std::string(r.name)+(cpu ? ", the CPU's way: " : ", in rounds: ")+std::to_string(refusals)+" refused and "+std::to_string(loans)+" lent of 200 reads, "+std::to_string(took/zeros)+
                                 " times as long as with 0; "+std::to_string(booked)+" ms of refusals, "+std::to_string(lost)+" booked";
        std::printf("%s, %s\n", name.c_str(), how.substr(0, 60).c_str());
        check(refusals > 0 && booked <= most+r.refusalMs+0.3, name+": more than "+std::to_string(most)+" ms and one more");
        check(took <= zeros+most+r.refusalMs+0.3, name+": too long");
        if(r.unread) check(std::fabs(lost-booked) < 0.002*refusals+0.01, name+": each once, whole");
        if(cheap) check(loans > 100*3/4, name+": lent to most of the reads whose threads rest");
    }
}

// Loans that take a fifth of the own way's time, 300 reads in which they take 1.3 times it (the few tries among them), and from then on a fifth again: the next loan comes soon, and all after it borrow.
// Each dear try puts off the next one, but only as a try; a loan that was asked for as faster and wasn't, in a row, does no more than the first.
// And a fast loan makes good for all of them: however many such stretches there were, the next one is put off no longer than one stretch alone would do. (Else the tries in vain of all of them add up)
void loansGetFaster(){
    for(const bool cpu : {false, true}){
        Memory mem;
        Made made;
        made.codec = Lz4;
        made.ownForecast = true;          // (told to take less than a fifth, too)
        made.seen = false;
        made.cpu = cpu;
        made.room = 50;
        std::string how;
        int next = -1, after = 0;
        const auto one = [&](const double times){
            Asked a;
            ask(made, mem, a);
            const bool asked = a.d.why == Why::Asks;
            Outcome o;
            if(asked) o.came = Came::Borrowed;
            const double zero = a.d.answer.rawZeroMs;
            afterRead(mem, a.d, o, asked ? times*zero : zero, 0);
            how += asked ? 'A' : '-';
            return asked;
        };
        for(int i = 0; i < 100; i++) one(0.2);
        for(int i = 0; i < 300; i++) one(1.3);
        for(int i = 0; i < 10000 && next < 0; i++) if(one(0.2)) next = i+1;
        for(int i = 0; i < 100; i++) after += one(0.2);
        const std::string name = std::string("loans that were slow for 300 reads")+(cpu ? ", the CPU's way" : ", in rounds")+": the next one after "+std::to_string(next)+" reads, then "+std::to_string(after)+" of 100";
        std::printf("%s, %s\n", name.c_str(), how.substr(80, 60).c_str());
        check(next > 0 && next <= 64 && after > 80, name);
        // (a stretch of 600 reads has room for the waits of 16 to 256 reads after its first loans, 496 together: what is left of a wait at its end is of 512 at most)
        int longest = 0;
        std::string waits;
        for(int stretch = 0; stretch < 3; stretch++){
            int wait = 1;
            for(int i = 0; i < 600; i++) one(1.05);
            while(wait < 20000 && !one(0.2)) wait++;
            for(int i = 0; i < 100; i++) one(0.2);
            longest = std::max(longest, wait);
            waits += " "+std::to_string(wait);
        }
        const std::string again = std::string("three stretches of slow loans, 100 fast ones after each")+(cpu ? ", the CPU's way" : ", in rounds")+": the next one after"+waits+" reads";
        std::printf("%s\n", again.c_str());
        check(longest <= 512, again);
    }
}

// Two parts at once whose time may be the files' (Outcome::hidden): not told where it is less than without lent memory is told to take. A loan that takes
// longer all the same is told, or such reads would borrow for good
static void hiddens(){
    for(const double f : {0.7, 0.95, 1.3, 2.0}) for(const bool cpu : {true, false}){
        Made m;
        m.cpu = cpu;
        m.seen = false;
        Memory mem;
        int loans = 0;
        for(int i = 0; i < 2000; i++){
            Asked a;
            ask(m, mem, a);
            Outcome o;
            double ms = a.d.answer.rawZeroMs;
            if(a.d.why == Why::Asks){
                o.came = Came::Borrowed;
                ms = f*a.d.answer.rawZeroMs;
                o.hidden = hides(a.d, ms, ms);
                loans++;
            }
            afterRead(mem, a.d, o, ms, 0);
        }
        const std::string name = "loans that take "+std::to_string(f)+" times as long, "+(cpu ? "CPU" : "GPU")+": "+std::to_string(loans)+" of 2000";
        std::printf("%s\n", name.c_str());
        // (untold, it compares once in some 32 reads)
        check(f > 1 ? loans < 20 : loans > 1900, name);
    }
}
// Reads one after the other beside another Python thread, on a clock made here, with the rule by which the lender lends then (python/lender.h, pays): an offer's time below the read's own
// way less all the time gone by, the thread's work for each read, and what a question takes. Three loans that took nearly as long as the own way, or longer, and then ones that are faster: with an idle
// thread they are found (after three in a row that were not worth it the next one is tried after 8 times the constants' retry reads, and the two before after 2 and 4 times as many: 8 on a card with measured prices, 32 on others), and with one that has 3 ms to do they are not asked for. Told as from the decision on, no loan would
// come any more: that the row tells the two apart is looked at too
void besideThreads(){
    const double own = 4.2, before = 0.556, usedUp = 1.2, asking = 0.86;
    struct Got { int loans = 0, lastSlow = -1, firstFast = -1; };
    for(const double slow : {3.8, 4.6}) for(const double retry : {8.0, 32.0}){
        const int until = (int)(8*retry)+8, all = (int)(14*retry)+308;
        const auto reads = [&](const double work, const bool fromDecision){
            Memory mem;
            mem.constants[Zstd].retry = retry;
            Got g;
            double t = 0;
            const auto at = [t0 = std::chrono::steady_clock::now()](const double ms){ return t0+std::chrono::microseconds((int64_t)(1e3*ms)); };
            for(int i = 0; i < all; i++){
                Facts f;
                f.lender = true;
                f.ask = Switch::Forecast;
                Read r;
                r.own = Own::Rounds; r.codec = Zstd; r.fitted = true; r.chunkBytes = MiB; r.stored = 7e6; r.decoded = 64.0*MiB; r.frames = 2048; r.cpus = 8; r.before = before;
                r.ownBatches = alike(r.stored, r.decoded, r.frames, 64, 2);
                Offer o;
                o.bytes = 112*MiB; o.rounds = 1;
                o.lent = alike(r.stored, r.decoded, r.frames, 64, 1);
                o.given.zeroMs = own-before; o.given.lentMs = 2.3; o.given.content = 1; o.given.measured = true;
                r.offers.push_back(o);
                Decision d = decide(f, r, mem);
                lookAtPause(d, f, r, mem, at(t));
                Outcome out;
                double ms = own;
                if(d.why == Why::Asks){
                    const double cost = mem.costs.last(at(t)), told = fromDecision ? d.ms[0] : fromQuestion(d.ms[0], usedUp-before, cost);
                    if(told < d.zeroMs-usedUp-work-cost){
                        ms = g.loans < 3 ? slow : 2.9;
                        if(g.loans == 2) g.lastSlow = i;
                        if(g.loans == 3) g.firstFast = i;
                        g.loans++;
                        out.came = Came::Borrowed;
                        out.lookMs = asking;
                        mem.costs.took(asking, at(t));
                    }
                    else{ out.came = Came::Nothing; out.noLook = out.othersRun = true; out.lookMs = 0.1; }
                    notePause(mem, f, r, out, out.lookMs, 0, at(t+ms));
                }
                t += ms;
                afterRead(mem, d, out, ms, 0);
            }
            return g;
        };
        const Got idle = reads(0, false), works = reads(3, false), was = reads(0, true);
        std::printf("  after three loans of %.1f ms, beside an idle thread: %d loans of %d reads, the last slow one at read %d and the first fast one at %d; beside one with 3 ms to do for each: %d; as told from the decision on, beside the idle one: %d\n", slow, idle.loans, all, idle.lastSlow, idle.firstFast, works.loans, was.loans);
        check(idle.loans >= 295 && idle.firstFast >= 0 && idle.firstFast-idle.lastSlow <= until, "beside an idle thread, slow loans and then fast ones: "+std::to_string(idle.loans)+" loans, the last slow one at read "+std::to_string(idle.lastSlow)+", the first fast one at "+std::to_string(idle.firstFast));
        check(!works.loans, "beside a thread with 3 ms to do for each read: "+std::to_string(works.loans)+" loans");
        check(was.loans < 10, "told as from the decision on: "+std::to_string(was.loans)+" loans, so that this row says nothing");
    }
    // What a question takes: the middle one of the last five of less than 5 s ago, the lower one of two
    Costs c;
    const auto now = std::chrono::steady_clock::now();
    const auto s = [&](const double x){ return now+std::chrono::milliseconds((int64_t)(1e3*x)); };
    std::vector<double> got = {c.last(now)};
    int k = 0;
    for(const double ms : {30.0, 1.0, 2.0, 40.0, 3.0, 50.0}){ c.took(ms, s(0.1*k++)); got.push_back(c.last(s(0.1*k))); }
    got.push_back(c.last(s(5.35)));
    got.push_back(c.last(s(9)));
    check(got == std::vector<double>({0, 30, 1, 2, 2, 3, 3, 3, 0}), "what a question takes by the last five");
    check(fromQuestion(4, 0.5, 1) == 2.5 && fromQuestion(4, 3, 2) == 0 && fromQuestion(4, -1, 1) == 3, "the time from the question on");
}

int main(){
    hiddens();
    pairs();
    table();
    besideThreads();
    refusedQuestions();
    loansGetFaster();
    loansNotTold();
    loansCount();
    loansThatWait();
    refused();
    fasterOneDue();
    severalParts();
    comparisons();
    cpuAhead();
    lostWaits();
    order();
    telling();
    again();
    waits();
    teaches();
    besideWork();
    pauses();
    clocks();
    std::printf("%d checks, %d failed\n", checks, failed);
    if(!failed) std::printf("When GPU reads ask for memory: PASSED\n");
    return failed ? 1 : 0;
}
