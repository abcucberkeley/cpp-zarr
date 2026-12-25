#ifndef GPUASK_H
#define GPUASK_H
// What a GPU read short of GPU memory has to know before it asks its caller to lend it some: what its chunks hold and what decoding them
// costs (for borrowforecast.h's ask), and in what sizes of block it could run, in how many rounds each (gpurounds.h). Nothing here calls
// the driver, touches a buffer or takes a lock.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "gpucommon.h"
#include "gpucrew.h"
#include "gpurounds.h"
// (hidden: see gpureadzarr.cpp)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif
#ifndef ZSTDWORK_NAMESPACE
#define ZSTDWORK_NAMESPACE cppzarr_zstdwork
#endif
#include "zstdwork.h"
#ifndef BORROWFORECAST_NAMESPACE
#define BORROWFORECAST_NAMESPACE cppzarr_forecast
#endif
namespace BORROWFORECAST_NAMESPACE { using ZSTDWORK_NAMESPACE::Work; }
#include "borrowforecast.h"

namespace gpuask {

namespace forecast = BORROWFORECAST_NAMESPACE;
typedef ZSTDWORK_NAMESPACE::Work Work;
typedef forecast::Constants Constants;
typedef std::array<uint64_t, gpurounds::Codecs> Streams;

// ---- Prices

// What chunks from to to of a part hold, from the records made as their streams were planned (one a chunk). zstd(i): whether chunk i's
// streams go to nvCOMP (the record of one decoded on the host means nothing). streams: these chunks' streams for nvCOMP by codec.
// Not known (Work::known false, for which there is no forecast: the read goes as it would without asking): a frame that was not counted,
// no zstd at all, or another codec beside it, whose sizes alone do not tell its price
template<class Zstd> inline Work workOf(const std::vector<Work> &records, const Zstd &zstd, const Streams &streams, const size_t from = 0, const size_t to = ~size_t(0)){
    Work w;
    for(size_t i = from; i < std::min(to, records.size()); i++) if(zstd(i)) czcuda::addWork(w, records[i]);
    for(int k = 0; k < gpurounds::Codecs; k++) if(k != czcuda::Zstd && streams[(size_t)k]) w.known = false;
    if(!w.frames || w.frames != streams[czcuda::Zstd]) w.known = false;
    return w;
}

// Whether the prices below are for such data: the decoded bytes of a chunk, and of the largest zstd frame (Work::mostDecoded). A plain zstd
// chunk is one frame, whose time on the GPU grows with it. One of Blosc is as many frames as it has blocks, and the GPU's work goes by those.
// Chunks of less than 512 KiB were not timed: there a process's own reads correct the forecast. For other data there is none to go by yet
constexpr uint64_t LeastFitted = uint64_t(128) << 10, MostFitted = uint64_t(4) << 20, MostFittedBlosc = uint64_t(32) << 20;
constexpr uint64_t LeastFittedBlock = uint64_t(32) << 10, MostFittedBlock = uint64_t(256) << 10;
inline bool fitted(const bool blosc, const uint64_t chunkBytes, const uint64_t largestFrame){
    if(!blosc) return chunkBytes >= LeastFitted && chunkBytes <= MostFitted;
    return chunkBytes >= LeastFitted && chunkBytes <= MostFittedBlosc && largestFrame >= LeastFittedBlock && largestFrame <= MostFittedBlock;
}

// The prices of zstd on a card (its compute capability's major number, its clock in GHz) for this library's reads, fitted to times of its
// own on two cards and their hosts, without what the read waits for its files before the question (so the forecast has no reading, and a
// time told to it has none either). lentMs is 0 on every card: reads that borrowed took nothing on these two that shows beside the rest of
// their forecast, and loops of them lost nothing with 0. ghz: pricedClock's
// (gpucrew.h), as a card may name another clock than the one its prices were taken at. Any other card, those among them that
// borrowforecast.h was fitted to (8 at 2.715 GHz, 10 at 1.965): nvCOMP's prices as it has them for the nearest it knows, the caller's side
// and the CPU's from the nearer of these two, and not counted as measured, since this library's reads were timed on the two only. There no
// first read borrows where the CPU would decode it: it goes as without asking, and the context learns from its own reads
inline Constants pricesFor(const int computeMajor, const double ghz){
    Constants c = forecast::constantsFor(computeMajor, ghz, false);
    const double card = computeMajor+c.ghz/10;
    const bool seven = std::fabs(card-7.1335) < std::fabs(card-8.141);
    c.measured = computeMajor == (seven ? 7 : 8) && std::fabs(card-(seven ? 7.1335 : 8.141)) < 0.002*c.ghz;
    // (2.3: the first borrowed read of a kind of data that was never measured can take far longer than told, so a process borrows for its first read
    // only where the CPU is told to take more than 2.3 times as long. Beside a deep queue of other kernels a borrowed read slowed down up to 3.4
    // times as much as one that the CPU decodes (not counted: reads that lasted until that queue had ended): such a first read then costs a loop of
    // ten at most 5 %. Reads done once win less for it, the same read again and again wins as much)
    c.firstMargin = 2.3;
    c.firstMarginGpu = 1.5;
    c.cpuCopied = c.readFrameUs = 0;
    c.lentMs = 0;   // (in place of the nearest card's, which constantsFor has set above)
    if(seven){
        c.cpuByte = 0.52252; c.cpuLiteral = 0.11265; c.cpuSequence = 9.5766; c.cpuFrameUs = 3.3173; c.cpuPower = 0.89942;
        c.readGBs = 1e6; c.readPower = 1; c.uploadGBs = 6.3303; c.eachMs = 0; c.fixedMs = 0.16133; c.afterGBs = 2000;
    }
    else{
        c.cpuByte = 0.43098; c.cpuLiteral = 0.092915; c.cpuSequence = 7.899; c.cpuFrameUs = 2.7361; c.cpuPower = 0.76266;
        c.readGBs = 1e6; c.readPower = 1; c.uploadGBs = 11.957; c.eachMs = 0.41671; c.fixedMs = 0.15452; c.afterGBs = 2000;
    }
    if(!c.measured) return c;
    // (7's further is from calls of nvCOMP alone: no read of its fit had frames with many sequences)
    c.beside = 8.3055e-08;
    if(seven){
        c.batch = 0.56666; c.literals = 0.1664; c.sequences = 0.19531; c.copied = 0; c.frameBytes = 0.0025513;
        c.allLiterals = 0; c.allSequences = 0.31094; c.allBytes = 0.032502; c.allFrames = 0.20701; c.further = 0.0909;
    }
    else{
        c.batch = 0.14167; c.literals = 0.10787; c.sequences = 0.36768; c.copied = 0.00025; c.frameBytes = 0.0029898;
        c.allLiterals = 0.000375; c.allSequences = 0.077736; c.allBytes = 0.0081254; c.allFrames = 0.051753; c.further = 0.090875;
    }
    return c;
}

// The read of work w in so many batches, for a Question's own or lent, all of them alike: rounds are cut to about the same need. stored:
// every byte uploaded, those of chunks not for nvCOMP too
inline forecast::Batch batchOf(const Work &w, const double stored, const Crew &crew, const size_t batches){
    const double n = (double)std::max<size_t>(batches, 1);
    forecast::Batch b;
    b.stored = stored/n;
    b.decoded = (double)w.decoded/n;
    b.frames = (double)w.frames/n;
    b.units = crew.units/n;
    b.times = (int)n;
    return b;
}
// (one after the other in one set of buffers. b stays the caller's and must live as long)
inline forecast::Plan planOf(const forecast::Batch &b){
    forecast::Plan p;
    p.batches = &b;
    p.count = 1;
    return p;
}

// ---- Offers

// What nvCOMP's size call said for the last runs it was asked about, for a WorkMemory: the offers ask about hundreds of rounds, of a few
// sizes only. A failure (a status that is not 0) is not kept
class SizeCalls {
    struct Said { int k = -1; uint64_t n = 0, most = 0, sum = 0, bytes = 0; };
    std::array<Said, 8> said{};
    size_t at = 0;
public:
    template<class Call> int ask(const int k, const gpurounds::Run &r, uint64_t &bytes, const Call &call){
        for(const Said &s : said) if(s.k == k && s.n == r.n && s.most == r.most && s.sum == r.sum){ bytes = s.bytes; return 0; }
        const int status = call(bytes);
        if(!status){
            Said &s = said[at++ % said.size()];
            s.k = k; s.n = r.n; s.most = r.most; s.sum = r.sum; s.bytes = bytes;
        }
        return status;
    }
};

// The numbers of rounds that blocks are offered for
constexpr size_t Counts = 16;
inline const size_t* counts(){
    static const size_t c[Counts] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256};
    return c;
}

// A block of memory that the part surely runs in, in so many rounds
struct Offer {
    size_t batches = 0;
    uint64_t bytes = 0;                   // the block's: whole pages of 2 MiB
    gpurounds::Four need{{0, 0, 0, 0}};   // the part's buffers, the room in front of and behind the decoded blocks among them (in the block: gpurounds::inBlock)
    size_t firstEnd = 0;                  // (see Offers::ends)
};

// A later part of the read whose files are not read yet: what the lists of its chunks say (of the largest, and of all of them)
struct LaterPart { uint64_t chunks = 0, mostStored = 0, mostDecoded = 0, stored = 0, decoded = 0; };

// The block for buffers of these sizes, one after the other (lentBytes), each from a 4 KiB boundary on: the first one lies up to 4 KiB
// behind the block's start
using gpurounds::BlockAlign;
inline uint64_t blockBytes(const gpurounds::Four &need){
    uint64_t t = BlockAlign;
    for(const uint64_t v : need) t += (v+BlockAlign-1)/BlockAlign*BlockAlign;
    return (t+gpurounds::Page-1)/gpurounds::Page*gpurounds::Page;
}

// Two parts at once: the block for the buffers of both, one from its start and one from its end, for the offer and for the reader alike.
// nvCOMP's memory is Apart at the least, as in memory lent before the call
constexpr uint64_t Apart = uint64_t(1) << 20;
inline gpurounds::Four apart(gpurounds::Four need){ need[3] = std::max(need[3], Apart); return need; }
inline uint64_t pairBytes(const gpurounds::Four &a, const gpurounds::Four &b){
    uint64_t t = BlockAlign;
    for(const gpurounds::Four &n : {apart(a), apart(b)}) for(const uint64_t v : n) t += (v+BlockAlign-1)/BlockAlign*BlockAlign;
    return (t+gpurounds::Page-1)/gpurounds::Page*gpurounds::Page;
}
// The room for the tables of a later part whose stored bytes are sent before its tables are known: told from the first one's (tables, for so many chunks), a
// quarter and 16 KiB more, for the offer and for the reader alike
inline uint64_t laterTables(const uint64_t tables, const uint64_t chunks, const uint64_t later){
    return (uint64_t)std::ceil(1.25*(double)tables*std::max((double)later/(double)std::max<uint64_t>(chunks, 1), 1.0))+(uint64_t(16) << 10);
}

struct Asked {
    size_t ownBatches = 0;         // the rounds, or smaller parts, that the part takes without a block: only fewer are offered. 0: it goes to the CPU, or fails: any
    bool rounds = true;            // whether it can be done in rounds at all (not with chunks decoded on the host or streams moved: then in one only)
    bool canCount = false;         // as for Needs: nvCOMP's memory for zstd can be had by the count of the headers
    std::vector<LaterPart> later;
    bool pair = false;             // whether two parts at once may be offered
};

// (sizes only, from what the read has counted: every input is const, and nothing of the read is laid out here. The offer that is served is
// laid out by the reader.) The blocks a part could run in, the fewest rounds first and so the largest block first. Each holds what the part's rounds need
// (Needs::rounds by the count, for split's ends) and one chunk of every later part. The same as asking split and Needs for each number, but
// from sums made once: those go over every chunk for each
class Offers {
    typedef gpurounds::Run Run;
    typedef gpurounds::Four Four;
    std::vector<Offer> list;
    std::vector<size_t> cuts;      // (each offer's ends, one offer after the other)
    std::vector<int> codecs;       // (the ones there are; for each, over the chunks before each chunk:)
    std::vector<Run> sums;         // (but most: the chunk's own)
    std::vector<size_t> longest;   // (from each chunk on the first with the codec's longest stream)
    std::vector<uint64_t> dec;
    std::vector<double> weigh;
    uint64_t most[gpurounds::Codecs] = {};
    size_t n = 0;
    uint64_t both = 0;             // (the block for two parts at once, see pair)

    Run run(const size_t c, const size_t i, const size_t k) const {
        const Run &a = sums[c*(n+1)+i], &b = sums[c*(n+1)+k];
        Run r;
        r.n = b.n-a.n;
        r.sum = b.sum-a.sum;
        r.blocks = b.blocks-a.blocks;
        r.sequenceBlocks = b.sequenceBlocks-a.sequenceBlocks;
        r.literalBlocks = b.literalBlocks-a.literalBlocks;
        r.literals = b.literals-a.literals;
        r.sequences = b.sequences-a.sequences;
        if(longest[c*(n+1)+i] < k) r.most = most[c];
        else for(size_t j = i; j < k; j++) r.most = std::max(r.most, sums[c*(n+1)+j].most);
        return r;
    }
    // Whether chunks i to k have streams of zstd's
    bool zstdIn(const size_t i, const size_t k) const {
        for(size_t c = 0; c < codecs.size(); c++) if(codecs[c] == gpurounds::ZstdRuns) return run(c, i, k).n != 0;
        return false;
    }
    // nvCOMP's memory for chunks i to k
    bool memory(const gpurounds::WorkMemory &temp, const bool canCount, const size_t i, const size_t k, uint64_t &bytes) const {
        bytes = 0;
        for(size_t c = 0; c < codecs.size(); c++){
            const Run r = run(c, i, k);
            if(!r.n) continue;
            uint64_t b = 0;
            if(temp(codecs[c], r, false, b)) return false;
            if(canCount && temp(codecs[c], r, true, b)) return false;
            bytes = std::max<uint64_t>({bytes, b, 16});
        }
        return true;
    }
    // The least block that holds one chunk of each later part, as a round of its own. Only its sizes are known: its streams are taken to
    // be like the dearest of this part's chunks. Where they are not, the read finds out once it has read them
    static bool laterBytes(const std::vector<gpurounds::Fact> &facts, const gpurounds::Tables &tables, const gpurounds::WorkMemory &temp, const Asked &a, uint64_t &bytes){
        bytes = 0;
        if(a.later.empty()) return true;
        gpurounds::Fact dear;
        for(const gpurounds::Fact &f : facts){
            dear.dec = std::max(dear.dec, f.dec);
            dear.rows = std::max(dear.rows, f.rows);
            for(size_t k = 0; k < f.runs.size(); k++){
                Run &d = dear.runs[k];
                const Run &r = f.runs[k];
                d.n = std::max(d.n, r.n); d.most = std::max(d.most, r.most); d.sum = std::max(d.sum, r.sum);
                d.blocks = std::max(d.blocks, r.blocks); d.sequenceBlocks = std::max(d.sequenceBlocks, r.sequenceBlocks); d.literalBlocks = std::max(d.literalBlocks, r.literalBlocks);
                d.literals = std::max(d.literals, r.literals); d.sequences = std::max(d.sequences, r.sequences);
            }
        }
        std::vector<LaterPart> done;
        for(const LaterPart &l : a.later){
            bool known = !l.chunks;
            for(const LaterPart &d : done) known = known || (l.chunks <= d.chunks && l.mostStored <= d.mostStored && l.mostDecoded <= d.mostDecoded);
            if(known) continue;
            done.push_back(l);
            // (a chunk larger than any here: so much more of all it holds)
            const double times = dear.dec && l.mostDecoded > dear.dec ? (double)l.mostDecoded/(double)dear.dec : 1;
            auto more = [&](const uint64_t v){ return times > 1 ? (uint64_t)std::ceil((double)v*times) : v; };
            std::vector<gpurounds::Fact> two(2);   // (the chunk, and all others of its part, whose tables the round holds too)
            two[0].stored = l.mostStored+16;
            two[1].placed = gpurounds::up16(two[0].stored);
            two[0].dec = gpurounds::up16(l.mostDecoded);
            two[0].rows = more(dear.rows);
            two[1].rows = two[0].rows*(l.chunks-1);
            for(size_t k = 0; k < dear.runs.size(); k++){
                const Run &d = dear.runs[k];
                Run &r = two[0].runs[k];
                r.n = more(d.n); r.most = more(d.most); r.sum = more(d.sum);
                r.blocks = more(d.blocks); r.sequenceBlocks = more(d.sequenceBlocks); r.literalBlocks = more(d.literalBlocks);
                r.literals = more(d.literals); r.sequences = more(d.sequences);
                two[1].runs[k].n = r.n*(l.chunks-1);
            }
            gpurounds::Tables t = tables;
            t.fixed += gpurounds::up16(4*l.chunks)+gpurounds::up16(t.chunk*l.chunks);
            gpurounds::Needs one(two, t, temp, Four{{0, 0, 0, 0}}, a.canCount);
            one.byCount(true);
            Four need{};
            if(!one.oneRound(0, 1, need)) return false;
            bytes = std::max(bytes, blockBytes(gpurounds::inBlock(need, one.inFront())));
        }
        return true;
    }
    // What a later part whole needs, told from the first one's need (one, its chunks' stored and decoded bytes), its tables by the number of
    // chunks, nvCOMP's memory by that or by the stored bytes and 1/16 more. Where it needs more after all, it waits for the part before it
    static Four laterNeed(const Four &one, const uint64_t stored, const uint64_t decoded, const uint64_t chunks, const LaterPart &l){
        const double c = (double)l.chunks/(double)chunks, by = std::max(c, (double)l.stored/(double)std::max<uint64_t>(stored, 1));
        auto times = [](const uint64_t v, const double k){ return (uint64_t)std::ceil((double)v*k); };
        Four n;
        n[0] = l.stored+16*l.chunks+laterTables(one[0]-std::min(one[0], stored), chunks, l.chunks);
        n[1] = l.decoded+16*l.chunks+(one[1]-std::min(one[1], decoded));
        n[2] = times(one[2], std::max(c, 1.0));
        n[3] = (times(one[3], by*17/16)+4095)/4096*4096;
        return n;
    }
public:
    // facts, tables, temp: what needs was made from. None where nvCOMP does not say what it needs. Changes nothing; how needs counts at the
    // moment (Needs::byCount) does not matter
    Offers(const std::vector<gpurounds::Fact> &facts, const gpurounds::Tables &tables, const gpurounds::WorkMemory &temp, const gpurounds::Needs &needs, const Asked &a) : n(facts.size()) {
        uint64_t floor = 0;
        if(!n || a.ownBatches == 1 || !laterBytes(facts, tables, temp, a, floor)) return;
        for(int k = 0; k < gpurounds::Codecs; k++) for(const gpurounds::Fact &f : facts) if(f.runs[(size_t)k].n){ codecs.push_back(k); break; }
        sums.resize(codecs.size()*(n+1));
        longest.resize(sums.size());
        for(size_t c = 0; c < codecs.size(); c++){
            Run* const s = &sums[c*(n+1)];
            size_t* const l = &longest[c*(n+1)];
            for(size_t i = 0; i < n; i++){
                const Run &r = facts[i].runs[(size_t)codecs[c]];
                s[i+1] = s[i];
                s[i+1].add(r);
                s[i].most = r.most;
                most[c] = std::max(most[c], r.most);
            }
            l[n] = n;
            for(size_t i = n; i-- > 0; ) l[i] = s[i].most == most[c] ? i : l[i+1];
        }
        dec.resize(n+1);
        for(size_t i = 0; i < n; i++) dec[i+1] = dec[i]+facts[i].dec;
        // (the part whole)
        uint64_t bytes = 0;
        if(!memory(temp, a.canCount, 0, n, bytes)) return;
        Offer one;
        one.batches = 1;
        one.need = needs.whole();
        if(a.canCount) one.need[3] = bytes;
        one.bytes = blockBytes(gpurounds::inBlock(one.need, needs.inFront()));
        // (Needs::weight, by the count)
        uint64_t decoded = 0;
        for(size_t c = 0; c < codecs.size(); c++) decoded += sums[c*(n+1)+n].sum;
        weigh.resize(n+1);
        for(size_t i = 0; i < n; i++){
            uint64_t own = 0;
            for(const int k : codecs) own += facts[i].runs[(size_t)k].sum;
            weigh[i+1] = weigh[i]+(double)(facts[i].stored+facts[i].dec+(decoded ? (uint64_t)((double)one.need[3]*(double)own/(double)decoded) : 0));
        }
        // (more rounds in a block no smaller are worth nothing)
        uint64_t least = ~uint64_t(0);
        auto offer = [&](const Offer &o){
            if(o.bytes < floor || o.bytes >= least) return false;
            least = o.bytes;
            list.push_back(o);
            return true;
        };
        list.reserve(Counts);
        if(offer(one)) cuts.push_back(n);
        if(a.pair && a.rounds && !list.empty() && !a.later.empty()){
            uint64_t stored = 0;
            for(const gpurounds::Fact &f : facts) stored += f.stored;
            Four before = one.need;
            for(const LaterPart &l : a.later){
                const Four next = laterNeed(one.need, stored, dec[n], n, l);
                both = std::max(both, pairBytes(before, next));
                before = next;
            }
        }
        for(size_t at = 1; at < Counts; at++){
            const size_t r = counts()[at];
            if(r > n || !a.rounds || (a.ownBatches && r >= a.ownBatches)) break;
            Offer o;
            o.batches = r;
            o.firstEnd = cuts.size();
            bool ok = true;
            for(size_t j = 1, i = 0, k = 0; j <= r && ok; j++, i = k){
                k = j < r ? gpurounds::cutAt(weigh, i, n-(r-j), weigh[n]*(double)j/(double)r) : n;
                cuts.push_back(k);
                ok = memory(temp, a.canCount, i, k, bytes);
                const Four b = needs.buffers(i, k, dec[k]-dec[i], zstdIn(i, k), bytes);
                for(int m = 0; m < 4; m++) o.need[m] = std::max(o.need[m], b[m]);
            }
            o.bytes = blockBytes(gpurounds::inBlock(o.need, needs.inFront()));
            if(!ok || !offer(o)) cuts.resize(o.firstEnd);
        }
    }
    size_t size() const { return list.size(); }
    // The block in which two of the read's parts run at once, each whole: 0 where that is not offered. The first part is laid out as in offer 0
    uint64_t pair() const { return both; }
    const Offer& operator[](const size_t i) const { return list[i]; }
    // The chunk each round of offer i ends before: the read in the block runs with these
    std::vector<size_t> ends(const size_t i) const {
        const auto from = cuts.begin()+(std::ptrdiff_t)list[i].firstEnd;
        return std::vector<size_t>(from, from+(std::ptrdiff_t)list[i].batches);
    }
};

}  // namespace gpuask
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
