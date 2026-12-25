#ifndef GPUROUNDS_H
#define GPUROUNDS_H
// A GPU read's part that has no room whole, done in rounds: its files read once and its tables made once, then the
// upload, decompression and placing of a few chunks at a time in one set of buffers, queued one after the other. Here:
// how many rounds, in which buffers, and how much they may hold. Nothing here calls the driver or touches a buffer.
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
// (hidden: see gpureadzarr.cpp. Its inline functions and classes would be exported)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif

namespace gpurounds {

constexpr int Codecs = 5;
// A part's four buffers, in bytes: stored bytes and tables, decoded blocks, the streams' pointers and results, nvCOMP's own
typedef std::array<uint64_t, 4> Four;
constexpr uint64_t Page = uint64_t(2) << 20;

// What a chunk brings to its part's buffers
// Streams of one codec that nvCOMP decompresses in one call: how many, their largest decoded size, and all of them
struct Run {
    uint64_t n = 0, most = 0, sum = 0;
    // (what the headers of zstd's say they hold, in all, for nvCOMP's memory)
    uint64_t blocks = 0, sequenceBlocks = 0, literalBlocks = 0, literals = 0, sequences = 0;
    void add(const uint64_t bytes){ n++; most = std::max(most, bytes); sum += bytes; }
    void add(const Run &r){
        n += r.n; most = std::max(most, r.most); sum += r.sum;
        blocks += r.blocks; sequenceBlocks += r.sequenceBlocks; literalBlocks += r.literalBlocks; literals += r.literals; sequences += r.sequences;
    }
};
struct Fact {
    const std::string* path = nullptr;   // its file, and its bytes there
    uint64_t at = 0, bytes = 0;
    uint64_t placed = 0, stored = 0;     // where its bytes are in the staging buffer, and how many
    uint64_t dec = 0;                    // its decoded blocks
    uint64_t rows = 0;                   // of the table of its blocks (placePieces)
    std::array<Run, Codecs> runs{};      // per codec: its streams
    bool dear = false;                   // (a round with it is: see MoreRounds)
};

// What a part's tables take whatever its chunks: the regions' and groups' (fixed), and each chunk's (chunk); and the room behind its decoded blocks
// where none of them is zstd's (spare, see withRoom)
// streams: per codec, the tables of 8 bytes a stream
struct Tables {
    uint64_t fixed = 0, chunk = 0, spare = 0;
    std::array<uint64_t, Codecs> streams;
    Tables(){ streams.fill(4); }
};

inline uint64_t up16(const uint64_t n){ return (n+15)/16*16; }
// The driver gives buffers above 1 MiB whole pages of their own; smaller ones share pages
inline uint64_t pages(const uint64_t n){ return n > Page/2 ? (n+Page-1)/Page*Page : 0; }
inline uint64_t held(const Four &b){
    uint64_t big = 0, small = 0;
    for(const uint64_t v : b){ big += pages(v); if(v <= Page/2) small += v; }
    return big+(small+Page-1)/Page*Page;
}
// Whether buffers b take no more of the device than o, whatever small buffers others have made on the pages these share
inline bool noMore(const Four &b, const Four &o){
    uint64_t big = 0, small = 0, oBig = 0, oSmall = 0;
    for(int k = 0; k < 4; k++){
        big += pages(b[k]);
        oBig += pages(o[k]);
        if(b[k] <= Page/2) small += b[k];
        if(o[k] <= Page/2) oSmall += o[k];
    }
    return big+(small > oSmall ? (small-oSmall+Page-1)/Page*Page : 0) <= oBig;
}
inline bool fits(const Four &need, const Four &have){
    for(int k = 0; k < 4; k++) if(need[k] > have[k]) return false;
    return true;
}

// nvCOMP's own memory for a run of codec k (its status: not 0, it does not say). exact: for zstd what the streams' headers count, not what nvCOMP
// asks for without them, which is several times that for most data; the same where that is not known
typedef std::function<int(int k, const Run &run, bool exact, uint64_t &bytes)> WorkMemory;
// That memory by the count, at the most what nvCOMP asks for
inline uint64_t byCount(const uint64_t count, const uint64_t asked){ return std::min(asked, (count+64+4095)/4096*4096); }
// The decoded blocks of a part, or of a round (dec bytes; zstd: some are of zstd streams), with the room behind the decoded blocks, which nothing of
// the read's own is in: spare, with zstd's ZstdSpare. The one place that says it, for parts of any size, their rounds, the slots' buffers and lent memory
constexpr uint64_t ZstdSpare = uint64_t(1) << 20;
constexpr int ZstdRuns = 0;   // (zstd's place in Fact::runs)
// front: the room in front of them, of a part with zstd's streams (frontOf), the same in all of its rounds: the first block starts behind it
constexpr uint64_t ZstdFront = uint64_t(1) << 20;
inline uint64_t frontOf(const bool zstd){ return zstd ? ZstdFront : 0; }
inline uint64_t withRoom(const uint64_t dec, const bool zstd, const uint64_t spare, const uint64_t front){ return dec ? front+dec+(zstd ? std::max(spare, ZstdSpare) : spare) : 16; }
// In lent memory the part's first buffer and its streams' pointers and results lie in front of the decoded blocks: only what is missing of front is added
constexpr uint64_t BlockAlign = 4096;   // (each buffer's place in a block: a multiple)
inline uint64_t frontThere(const Four &n, const uint64_t front){
    const auto up = [](const uint64_t v){ return (v+BlockAlign-1)/BlockAlign*BlockAlign; };
    return n[1] > front ? std::min(front, up(n[0])+up(n[2])) : 0;
}
// Buffers of these sizes as they lie in a block
inline Four inBlock(Four n, const uint64_t front){ n[1] -= frontThere(n, front); return n; }

// The needs of a part's chunks, from its facts
class Needs {
    const std::vector<Fact> f;
    const Tables t;
    const WorkMemory temp;
    uint64_t tab = 0, work = 0;   // (the whole part's tables, and its streams' pointers and results)
    uint64_t decoded = 0;         // (what its streams decode to)
    uint64_t front = 0;           // (see frontOf)
    const Four all;               // (what the whole part needs)
    const bool counted;           // (whether zstd's memory can be had by the count)
    Four least{{0, 0, 0, 0}};     // (the whole part's needs so)
    bool exact = false;
    std::map<std::pair<size_t, size_t>, std::pair<bool, Four>> known;
    struct Sum { Run runs[Codecs]; uint64_t rows = 0, dec = 0; };
    // (what the chunks before each one add up to, so that any run of chunks is summed at once: a search asks about hundreds of rounds. For each codec
    // there is; most: the chunk's own, and longer: the first chunk after it with a longer stream)
    struct Before { uint64_t rows = 0, dec = 0; };
    std::vector<Before> before;
    std::vector<int> codecs;
    std::vector<Run> runs;
    std::vector<size_t> longer;
    void addUp(){
        const size_t n = f.size();
        before.resize(n+1);
        for(size_t i = 0; i < n; i++){
            before[i+1].rows = before[i].rows+f[i].rows;
            before[i+1].dec = before[i].dec+f[i].dec;
        }
        for(int c = 0; c < Codecs; c++) for(const Fact &x : f) if(x.runs[c].n || x.runs[c].most){ codecs.push_back(c); break; }
        runs.resize(codecs.size()*(n+1));
        longer.resize(runs.size());
        for(size_t c = 0; c < codecs.size(); c++){
            Run* const r = &runs[c*(n+1)];
            size_t* const l = &longer[c*(n+1)];
            for(size_t i = 0; i < n; i++){
                const Run &own = f[i].runs[codecs[c]];
                r[i+1] = r[i];
                r[i+1].add(own);
                r[i].most = own.most;
            }
            for(size_t i = n; i-- > 0; ) for(l[i] = i+1; l[i] < n && r[l[i]].most <= r[i].most; ) l[i] = l[l[i]];
        }
    }
    Sum sums(const size_t i, const size_t k) const {
        Sum s;
        if(i >= k) return s;
        s.rows = before[k].rows-before[i].rows;
        s.dec = before[k].dec-before[i].dec;
        for(size_t c = 0; c < codecs.size(); c++){
            const Run* const r = &runs[c*(f.size()+1)];
            const size_t* const l = &longer[c*(f.size()+1)];
            Run &t = s.runs[codecs[c]];
            t.n = r[k].n-r[i].n;
            t.sum = r[k].sum-r[i].sum;
            t.blocks = r[k].blocks-r[i].blocks;
            t.sequenceBlocks = r[k].sequenceBlocks-r[i].sequenceBlocks;
            t.literalBlocks = r[k].literalBlocks-r[i].literalBlocks;
            t.literals = r[k].literals-r[i].literals;
            t.sequences = r[k].sequences-r[i].sequences;
            size_t j = i;
            while(l[j] < k) j = l[j];
            t.most = r[j].most;
        }
        return s;
    }
    bool tempOf(const Sum &s, const bool byCount, uint64_t &bytes) const {
        bytes = 0;
        for(int c = 0; c < Codecs; c++){
            if(!s.runs[c].n) continue;
            uint64_t b = 0;
            if(temp(c, s.runs[c], byCount, b)) return false;
            bytes = std::max<uint64_t>({bytes, b, 16});
        }
        return true;
    }
    static uint64_t decodedOf(const Sum &s, const uint64_t spare, const uint64_t front){ return withRoom(s.dec, s.runs[ZstdRuns].n != 0, spare, front); }
    static uint64_t workOf(const Sum &s){
        uint64_t n = 1;
        for(int c = 0; c < Codecs; c++) n = std::max(n, s.runs[c].n);
        return (up16(8*n)*3+up16(4*n))*Codecs+16*Codecs+64;
    }
    uint64_t tablesOf(const Sum &s, const uint64_t chunks) const {
        uint64_t b = 2*up16(8*s.rows)+2*up16(4*s.rows)+up16(s.rows)+up16(4*chunks)+up16(t.chunk*chunks)+t.fixed;
        for(int c = 0; c < Codecs; c++) b += t.streams[c]*up16(8*s.runs[c].n);
        return b;
    }
public:
    Needs(const std::vector<Fact> &facts, const Tables &tables, const WorkMemory &workMemory, const Four &wholeNeed, const bool canCount)
        : f(facts), t(tables), temp(workMemory), all(wholeNeed), counted(canCount) {
        addUp();
        const Sum s = sums(0, f.size());
        tab = tablesOf(s, f.size());
        for(const Run &r : s.runs) decoded += r.sum;
        front = frontOf(s.runs[ZstdRuns].n != 0);
        work = workOf(s);
        least = all;
        uint64_t tb = 0;
        if(counted && tempOf(s, true, tb)) least[3] = tb;
    }
    // Whether rounds, and the part whole as one, go by the count from here on. What smaller parts need (part) never does
    void byCount(const bool on){ exact = on && counted; }
    bool byCount() const { return exact; }
    const Four& now() const { return exact ? least : all; }
    size_t size() const { return f.size(); }
    bool dear() const { for(const Fact &x : f) if(x.dear) return true; return false; }
    const Four& whole() const { return all; }
    uint64_t staged(const size_t j) const { return f[j].bytes; }
    // Chunks i to k as a part of their own (files' bytes next to each other in one run)
    bool part(const size_t i, const size_t k, Four &n){
        const auto it = known.find({i, k});
        if(it != known.end()){ n = it->second.second; return it->second.first; }
        const Sum s = sums(i, k);
        uint64_t stored = 0, off = 0, end = 0;
        const std::string* path = nullptr;
        for(size_t j = i; j < k; j++){
            if(path && path == f[j].path && f[j].at >= off && f[j].at <= end+(64 << 10)) end = std::max(end, f[j].at+f[j].bytes);
            else{
                if(path) stored += up16(end-off);
                path = f[j].path;
                off = f[j].at;
                end = off+f[j].bytes;
            }
        }
        stored += up16(end-off);
        uint64_t tb = 0;
        const bool ok = tempOf(s, false, tb);
        n = {stored+tablesOf(s, k-i), decodedOf(s, t.spare, frontOf(s.runs[ZstdRuns].n != 0)), workOf(s), tb};
        known[{i, k}] = {ok, n};
        return ok;
    }
    // The tables of the whole part, which its rounds share, and where a round's stored bytes start behind them and the pointers
    uint64_t tables() const { return tab; }
    uint64_t dataAt() const { return tab+work; }
    // The room in front of its decoded blocks
    uint64_t inFront() const { return front; }
    // Where a round from chunk i on starts in the staging buffer, and its bytes there
    uint64_t from(const size_t i) const { return f[i].placed/16*16; }
    uint64_t slice(const size_t i, const size_t k) const { return f[k-1].placed+f[k-1].stored-from(i); }
    // The part in rounds that end before the chunks ends: one set of buffers for all of them
    bool rounds(const std::vector<size_t> &ends, Four &n) const {
        n = {0, 0, 0, 0};
        for(size_t r = 0; r < ends.size(); r++){
            Four one{};
            if(!oneRound(r ? ends[r-1] : 0, ends[r], one)) return false;
            for(int b = 0; b < 4; b++) n[b] = std::max(n[b], one[b]);
        }
        return true;
    }
    // One round, of chunks i to k. Its first buffer: the tables, the streams' pointers and results (both the whole part's), its stored bytes
    bool oneRound(const size_t i, const size_t k, Four &n) const {
        if(!i && k == f.size()){ n = now(); return true; }
        const Sum s = sums(i, k);
        uint64_t tb = 0;
        if(!tempOf(s, false, tb)) return false;
        if(exact && !tempOf(s, true, tb)) return false;
        n = buffers(i, k, s.dec, s.runs[ZstdRuns].n != 0, tb);
        return true;
    }
    // The buffers of a round of chunks i to k, not the part whole: dec, its decoded blocks (zstd: some are of zstd streams); given, nvCOMP's memory.
    // The one place that sizes them: gpuask.h's offers too, which add up dec and given in their own way
    Four buffers(const size_t i, const size_t k, const uint64_t dec, const bool zstd, const uint64_t given) const {
        return {dataAt()+up16(slice(i, k)), withRoom(dec, zstd, t.spare, front), 0, given};
    }
    // What any round with chunk i takes at the least, but nvCOMP's memory
    Four atLeast(const size_t i) const { return buffers(i, i+1, f[i].dec, f[i].runs[ZstdRuns].n != 0, 0); }
    // What chunk i adds to a round: its stored bytes, its decoded blocks, and its streams' share of nvCOMP's memory for all
    uint64_t weight(const size_t i) const {
        uint64_t own = 0;
        for(int c = 0; c < Codecs; c++) own += f[i].runs[c].sum;
        return f[i].stored+f[i].dec+(decoded ? (uint64_t)((double)now()[3]*(double)own/(double)decoded) : 0);
    }
    // Whether every chunk's bytes come after the ones of the chunk before it
    bool ascending() const {
        for(size_t i = 1; i < f.size(); i++) if(f[i].placed < f[i-1].placed+f[i-1].stored) return false;
        return true;
    }
};

// What a short read holds at its end when it is done in smaller parts, one file read and one set-up each (the parts'
// "again"), for a read alone in its context, all of whose buffers were let go: a bound for the buffers of rounds, which
// never hold more. Followed part by part. How the driver counts small buffers, and whether it gives out its last page, is
// not known: every way of it is followed.
class Ladder {
    struct Way {
        int small;                    // (0: they count nothing, 1: a page, 2: their bytes)
        uint64_t last;
        bool wholeNeed;               // (the first try's shortfall by all four buffers, or by the ones that were too small)
        uint64_t room;
        Four have;
        uint64_t cap;
        bool begun;
        bool told, past;              // (past: served only by what smaller parts do before they fail)
        int refuse;                   // (the whole part's buffer that the driver refused though it was thought to fit, from 1 on; 0: none)
    };
    std::vector<Way> ways;
    uint64_t least;
    const uint64_t roomB;
    bool failed = false;
    bool two = false;             // (its parts in two slots yet, as with room for the whole read; second: the other slot's buffers)
    Four second{{0, 0, 0, 0}};
    Four agreed{{0, 0, 0, 0}};
    static uint64_t asSmall(const int small, const uint64_t n){ return small == 2 ? n : small == 1 && n ? Page : 0; }
    // (the first chunk past the ones from i on that stage at most cap bytes, one at the least)
    static size_t cut(const Needs &n, const size_t i, const size_t k, const uint64_t cap){
        uint64_t acc = 0;
        size_t m = i;
        while(m < k && (m == i || acc+n.staged(m) <= cap)) acc += n.staged(m++);
        return m;
    }
    bool follow(Way &w, Needs &n, const uint64_t firstNeed, size_t &parts) const {
        std::vector<size_t> ends{n.size()};
        bool again = false;
        for(size_t i = 0; !ends.empty(); ){
            size_t k = ends.back();
            if(w.cap){
                const size_t m = cut(n, i, k, w.cap);
                if(m < k){ ends.push_back(m); k = m; }
            }
            Four need{};
            if(!n.part(i, k, need)) return false;
            uint64_t bytes = 0, big = 0, small = 0, want = 0;
            for(int b = 0; b < 4; b++) if(need[b] > w.have[b]){ bytes += std::max<uint64_t>(need[b], 16); w.have[b] = 0; }
            for(const uint64_t h : w.have){ big += pages(h); if(h <= Page/2) small += h; }
            uint64_t left = w.room-std::min(w.room, big+asSmall(w.small, small));
            // (the first try's shortfall is counted beside the buffers that were there)
            if(!w.begun && !w.wholeNeed && firstNeed > left) want = firstNeed;
            w.begun = true;
            if(!want && bytes > left) want = bytes;
            for(int b = 0; b < 4 && !want; b++){
                if(w.have[b] || !need[b]) continue;
                const uint64_t v = std::max<uint64_t>(need[b], 16);
                if(w.refuse == b+1) want = v;
                else if(v > Page/2){
                    if(pages(v)+w.last > left) want = v;
                    else left -= pages(v);
                }
                else{
                    const uint64_t was = asSmall(w.small, small);
                    small += v;
                    left -= std::min(left, asSmall(w.small, small)-was);
                }
                if(!want) w.have[b] = v;
            }
            if(w.refuse && !want) want = bytes;
            w.refuse = 0;
            if(!want){
                parts++;
                again = false;
                i = k;
                ends.pop_back();
                continue;
            }
            uint64_t all = 0;
            for(size_t j = i; j < k; j++) all += n.staged(j);
            uint64_t cap = all/2;
            if(left && left < want) cap = std::min<uint64_t>(cap, (uint64_t)((double)all*(double)left/(double)want*0.9));
            cap = std::max<uint64_t>(cap, least);
            const size_t m = cut(n, i, k, cap);
            if(k-i < 2 || all <= least || m >= k){
                w.past = true;
                // (what a refused try of its smallest part left goes, and it is tried once more; then it is halved, down to one chunk)
                if(!again && w.have != Four{{0, 0, 0, 0}}){
                    again = true;
                    w.have = {{0, 0, 0, 0}};
                    continue;
                }
                const size_t half = cut(n, i, k, all/2);
                if(half >= k) return false;
                again = false;
                ends.push_back(half);
                continue;
            }
            ends.push_back(m);
            w.cap = cap;
        }
        return true;
    }
public:
    // room: the device's free memory with the pages of all the context's buffers above half a page; morePages: how many more the small ones
    // give back at the most, once they are let go too; leastPart: the smallest part's staged bytes; refused: the driver refused the first
    // part whole (any of its buffers)
    Ladder(const uint64_t room, const uint64_t morePages, const uint64_t leastPart, const bool refused) : least(leastPart), roomB(room) {
        for(uint64_t more = 0; more <= morePages; more++)
            for(int small = 0; small < 3; small++)
                for(const uint64_t last : {uint64_t(Page), uint64_t(0)})
                    for(const bool whole : {false, true})
                        for(int b = refused ? 1 : 0; b <= (refused ? 4 : 0); b++) ways.push_back(Way{small, last, whole, room+more*Page, Four{{0, 0, 0, 0}}, 0, false, true, false, b});
    }
    // The read's next part followed. False: it fails, or it cannot be told: no rounds then. parts: how many it is cut into;
    // have: the buffers it ends with that hold the least
    bool next(Needs &n, const uint64_t firstNeed, size_t &parts, Four &have){
        parts = 0;
        if(failed) return false;
        // (the second slot's buffers beside the first one's: where they have no room all are let go, and one slot is left)
        if(two && !ways.empty()){
            for(int b = 0; b < 4; b++) second[b] = std::max(second[b], n.whole()[b]);
            if(held(ways[0].have)+held(second)+Page > roomB){
                two = false;
                for(Way &w : ways) w.have = {{0, 0, 0, 0}};
            }
        }
        uint64_t least = ~uint64_t(0);
        bool told = true;
        for(Way &w : ways){
            size_t p = 0;
            w.told = follow(w, n, firstNeed, p);
            if(!w.told){ told = false; continue; }
            if(!parts || p < parts) parts = p;
            if(held(w.have) < least){ least = held(w.have); have = w.have; }
        }
        return told;
    }
    // The most that smaller parts stage by now, the least of all ways; 0: they were not cut
    uint64_t cap() const {
        uint64_t c = 0;
        for(const Way &w : ways) if(w.cap && (!c || w.cap < c)) c = w.cap;
        return c;
    }
    // Whether smaller parts serve the read's parts so far only by what they do before they fail
    bool beyond() const {
        for(const Way &w : ways) if(!w.past) return false;
        return true;
    }
    // The least that a way ends with in which its smallest part had room (1 byte each: there is none)
    Four ends() const {
        Four least{{1, 1, 1, 1}};
        bool any = false;
        if(two) return Four{{0, 0, 0, 0}};
        for(const Way &w : ways) if(!w.past && w.told && (!any || held(w.have) < held(least))){ least = w.have; any = true; }
        for(uint64_t &v : least) v = std::max<uint64_t>(v, 1);
        return least;
    }
    // Some way ends the last part with just buffers b, the others fail: b is what smaller parts ask the driver for, too, and its answer decides
    bool agrees(const Four &b){
        for(const Way &w : ways) if(w.told && w.have == b){ agreed = b; return true; }
        return false;
    }
    // The first part has room whole: smaller parts then end with buffers b, whatever else is unknown (where the driver refuses them after all,
    // it refuses the read's own too, and the ladder is not asked again). slots: the next part goes to a second slot
    void wholeIn(const Four &b, const bool slots){
        two = slots;
        for(Way &w : ways){ w.have = b; w.begun = true; }
    }
    // The driver may refuse what is made anew beside the buffers there: all go then, and the part whole is made in buffers b
    void orIn(const Four &b){
        std::vector<Way> more = ways;
        for(Way &w : more) w.have = b;
        ways.insert(ways.end(), more.begin(), more.end());
    }
    // What the other one allows is asked as well: which of the two smaller parts come to is not known
    void join(const Ladder &o){ ways.insert(ways.end(), o.ways.begin(), o.ways.end()); }
    // After next() said false: the ways that fail leave nothing to compare with, so the others bound the read. False: none is left, smaller parts fail
    bool someServe(){
        ways.erase(std::remove_if(ways.begin(), ways.end(), [](const Way &w){ return !w.told; }), ways.end());
        failed = ways.empty();
        return !failed;
    }
    bool same(const Ladder &o) const {
        bool s = ways.size() == o.ways.size() && least == o.least && roomB == o.roomB && agreed == o.agreed && failed == o.failed && two == o.two && second == o.second;
        for(size_t i = 0; s && i < ways.size(); i++) s = ways[i].have == o.ways[i].have && ways[i].cap == o.ways[i].cap && ways[i].begun == o.ways[i].begun && ways[i].told == o.ways[i].told && ways[i].past == o.ways[i].past;
        return s;
    }
    // Whether a read may hold buffers b: no more than what this one ends with (so far), any way in which its smallest part had room. Where it had
    // none in any way, there is nothing to compare with: what the device has room for
    bool allows(const Four &b) const {
        if(held(b) && b == agreed) return true;
        bool serves = false;
        for(const Way &w : ways){
            if(w.past) continue;
            serves = true;
            if(!noMore(b, w.have)) return false;
        }
        return serves || held(b)+Page <= roomB;
    }
    // Whether it may allow buffers b or larger ones: what it does not allow, it allows no larger, but the ones agreed
    bool mayAllow(const Four &b) const { return allows(b) || (held(agreed) && fits(b, agreed)); }
};

// One round costs a decompression more: 2 to 2.4 ms with streams of 32 KiB. Making a part's buffers again costs 2.7 to 6.3 ms.
// So buffers that are there serve with one round more than new ones would, not with two. But a round lasts as long as its longest stream takes:
// 15 to 25 ms with frames of blocks of 128 KiB. With streams of more than DearStream bytes (chosen between the two, not measured), but lz4's
// and snappy's, never more rounds than smaller parts
constexpr size_t MoreRounds = 1;
constexpr uint64_t DearStream = 64 << 10;
// With room for the whole part again, but not yet for the second time in a row: the most rounds in the buffers that are there
constexpr size_t MostWaiting = 4;

// With less than Little bytes of values a decompression, and Many of those or more, the GPU takes longer than the CPU does with one thread: each costs the same
// 1 to 2.5 ms, however little is in it. times: what decompresses something (none for uncompressed chunks and those that blosc stored as they are)
constexpr uint64_t Little = 512 << 10;
constexpr size_t Many = 8;
inline bool dribbles(const uint64_t values, const size_t times){ return times >= Many && values/times < Little; }

// The part in so many rounds of about the same need (rounds <= chunks)
inline std::vector<size_t> split(const Needs &n, const size_t rounds){
    std::vector<size_t> e;
    double sum = 0, at = 0;
    for(size_t i = 0; i < n.size(); i++) sum += (double)n.weight(i);
    size_t i = 0;
    for(size_t r = 1; r < rounds; r++){
        // (a chunk goes to the round that holds the most of it; one chunk a round at the least)
        const double to = sum*(double)r/(double)rounds;
        const size_t last = n.size()-(rounds-r);
        do at += (double)n.weight(i++);
        while(i < last && at+(double)n.weight(i)/2 <= to);
        e.push_back(i);
    }
    e.push_back(n.size());
    return e;
}
// Where split ends the round that begins at chunk i: before the first chunk after it of which less than half still belongs to it. weigh: what the
// chunks before each one weigh, and all of them
inline size_t cutAt(const std::vector<double> &weigh, const size_t i, const size_t last, const double to){
    auto past = [&](const size_t j){ return j >= last || weigh[j]+(weigh[j+1]-weigh[j])/2 > to; };
    size_t lo = i+1, step = 1;
    if(past(lo)) return lo;
    while(!past(lo+step)){ lo += step; step *= 2; }
    while(step > 1){
        step /= 2;
        if(!past(lo+step)) lo += step;
    }
    return lo+1;
}
// Whether every round of split's that can hold chunk c is refused, of as many rounds or more. Such a round is the chunk alone, or less than bound (a
// round's weight, and one) lies between the middles of its first chunk and its last: with more rounds there are fewer such runs. Not told (false)
// where that would ask about more runs than there are chunks
template<class Refused> bool noneHolds(const std::vector<double> &weigh, const size_t c, const double bound, const Refused &refused){
    const auto mid = [&](const size_t i){ return weigh[i]+(weigh[i+1]-weigh[i])/2; };
    size_t left = weigh.size()-1;
    for(size_t a = c+1; a-- > 0 && (a == c || mid(c)-mid(a) < bound);)
        for(size_t b = c+1; b < weigh.size() && (b == a+1 || mid(b-1)-mid(a) < bound); b++) if(!left-- || !refused(a, b)) return false;
    return true;
}
// The fewest rounds of split's, at most most, whose buffers are allowed: the chunk each ends before (empty: none), and in need what they take.
// may: whether buffers of these sizes or larger ones may be allowed. Trying split and Needs::rounds for each number looks at every chunk each time,
// up to n times for n chunks: here a number is dropped at its first round that takes too much, and all of them where one chunk alone does, or every
// round that can hold it
template<class May, class Allowed> std::vector<size_t> fewest(const Needs &n, const size_t most, const May &may, const Allowed &allowed, Four &need){
    const size_t top = std::min(n.size(), most);
    std::vector<size_t> e;
    if(!top) return e;
    e.push_back(n.size());
    if(n.rounds(e, need) && allowed(need)) return e;
    e.clear();
    if(top < 2) return e;
    auto grow = [](Four &all, const Four &one){ for(int b = 0; b < 4; b++) all[b] = std::max(all[b], one[b]); };
    std::vector<double> weigh(n.size()+1);
    Four least{{0, 0, 0, 0}};
    for(size_t i = 0; i < n.size(); i++){
        grow(least, n.atLeast(i));
        weigh[i+1] = weigh[i]+(double)n.weight(i);
    }
    if(!may(least)) return e;
    const auto refused = [&](const size_t i, const size_t k){ Four one{}; return !n.oneRound(i, k, one) || !may(one); };
    // (the heaviest chunk that is refused by itself, once looked for: n.size() for none)
    size_t alone = n.size()+1;
    for(size_t r = 2, walked = 0; r <= top; r++){
        need = {{0, 0, 0, 0}};
        for(size_t i = 0; e.size() < r; i = e.back()){
            const size_t j = e.size()+1, k = j < r ? cutAt(weigh, i, n.size()-(r-j), weigh.back()*(double)j/(double)r) : n.size();
            Four one{};
            if(!n.oneRound(i, k, one)) break;
            grow(need, one);
            if(!may(need)) break;
            e.push_back(k);
        }
        if(e.size() == r && allowed(need)) return e;
        // (looked at whenever as many rounds as there are chunks were followed: it asks at most twice as much as they did)
        walked += e.size()+1;
        if(walked >= n.size() && alone != n.size()){
            walked = 0;
            if(alone > n.size()){
                alone = n.size();
                for(size_t i = 0; i < n.size(); i++) if((alone == n.size() || n.weight(i) > n.weight(alone)) && refused(i, i+1)) alone = i;
            }
            if(alone < n.size() && noneHolds(weigh, alone, weigh.back()/(double)r+1, refused)) return {};
        }
        e.clear();
    }
    return e;
}
// The fewest rounds, at most most, that the buffers have hold (empty: none)
inline std::vector<size_t> roundsIn(const Needs &n, const Four &have, const size_t most){
    Four need{};
    const auto in = [&](const Four &b){ return fits(b, have); };
    const std::vector<size_t> even = fewest(n, most, in, in, need);
    if(!even.empty()) return even;
    // (chunks of very different sizes: as many as fit, round by round)
    std::vector<size_t> e;
    for(size_t i = 0; i < n.size(); ){
        size_t k = i;
        for(size_t step = n.size()-i; step; step /= 2)
            while(k+step <= n.size()){
                Four b{};
                if(!n.oneRound(i, k+step, b) || !fits(b, have)) break;
                k += step;
            }
        if(k == i || e.size() == most) return {};
        e.push_back(k);
        i = k;
    }
    return e;
}
// The buffers made for a need: whole pages, as the driver gives them anyway, so that a read that needs a little more has them too; less the
// bytes of the small ones, so that together they ask for no more than the pages (what the device has free is compared with their bytes)
inline Four made(const Four &need){
    uint64_t small = 0;
    for(const uint64_t v : need) if(!pages(v)) small += v;
    Four b = need;
    for(uint64_t &v : b) if(pages(v) > v+small) v = pages(v)-small;
    return b;
}
// The fewest rounds, at most most, in new buffers that the ladder allows (empty: none); have: the least it ends with
inline std::vector<size_t> roundsWithin(const Needs &n, const Ladder &l, const Four &have, const size_t most){
    Four need{};
    const std::vector<size_t> even = fewest(n, most, [&](const Four &b){ return l.mayAllow(b); }, [&](const Four &b){ return l.allows(b); }, need);
    if(!even.empty()) return even;
    const std::vector<size_t> e = roundsIn(n, have, most);
    if(!e.empty() && n.rounds(e, need) && l.allows(need)) return e;
    return {};
}

// Whether a part that needs whole gets buffers of its own though those of rounds there, once grown inPlace, would hold it: smaller parts would not
// have kept as much (asIf: what they would have there by now; 1 byte in its first: nothing; 0: not known)
inline bool ownBuffers(const Four &whole, const Four &inPlace, const Four &asIf){
    // (with room no buffer is made smaller than 1 MiB)
    auto asMade = [](Four b){ for(uint64_t &v : b) if(v) v = std::max(v, Page/2); return b; };
    return asIf[0] && (!fits(whole, asIf) || !noMore(inPlace, asMade(asIf))) && !noMore(inPlace, asMade(whole));
}

// How a part is done: planPart's answer. It must go by the part's needs, the free memory and the buffers there alone, never
// by times or anything learnt from earlier reads: a read that used a block of the program's memory is planned once more without it, and has to
// come to what the same read in a program that never lends would do, whose times and earlier reads are others
struct Plan {
    enum Way { AsEver, Whole, Rounds } way = AsEver;   // (as ever: its buffers grown, or smaller parts where they are refused)
    bool there = false;                                // (in the buffers that are there; else in new ones, everything else let go first)
    bool grown = false;                                // (in the buffers that are there, those that are too small made anew)
    bool larger = false;                               // (whole, in new buffers larger than it needs)
    bool counted = false;                              // (nvCOMP's memory by the count: need holds for the part whole too)
    bool roomy = false;                                // (the part has room whole: the read is not short of memory)
    size_t cuts = 0;                                   // (the smaller parts it would come to, where that can be told; else 0)
    size_t parts = 0;                                  // (the same, as it was found for the ways that could be told: cuts is the number of chunks where one cannot)
    bool untold = false;                               // (what smaller parts would hold cannot be told: as ever)
    bool close = false;                                // (the driver may refuse it whole: planPart again then)
    std::vector<size_t> ends;                          // (the chunk each round ends before)
    Four need{{0, 0, 0, 0}};
    uint64_t cap = 0;                                  // (untold: what smaller parts stage at the most by now, 0: not known)
    int waits = 0;                                     // (for the slot that holds the buffers, see Holds)
    Four asIf{{0, 0, 0, 0}};                           // (the same)
    bool anew = false;                                 // (as ever, but in buffers of its own, for its parts are done in two slots: those of rounds go first)
};
struct Holds {
    Four have{{0, 0, 0, 0}};      // the buffers of the part's slot
    uint64_t others = 0;          // the pages of the context's other buffers, which are let go too where memory is short,
    uint64_t small = 0, smalls = 0;   // and those of at most half a page, which share pages: their bytes, and how many
    uint64_t shared = 0;          // what comes back once more when both those and the part's are let go: gpuroom.h's blocks
    uint64_t freeB = 0;           // the device's free memory (not looked at for a read's later parts)
    bool last = true;             // the read's last part: before it the buffers there may be more than smaller parts hold so far, as they were at the
                                  // read's start, for a later part may need them; what the read leaves is bounded as ever
    int waits = 0;                // 1: the slot's buffers were chosen for rounds, two or more; 2: since then the whole part had room once
    Four asIf{{0, 0, 0, 0}};      // what the reads since the slot's buffers were made for rounds would have left there in smaller parts (0: not known;
                                  // 1 byte each: none, they fail)
    // (with every buffer let go)
    Holds letGo() const {
        Holds h;
        h.freeB = freeB+others+shared;
        h.small = small;
        h.smalls = smalls;
        h.last = last;
        for(const uint64_t v : have){
            h.freeB += pages(v);
            if(v && v <= Page/2){ h.small += v; h.smalls++; }
        }
        return h;
    }
};
// The part whose needs are n, which the buffers there do not hold whole. steps: null at a read's first part, then kept from part to part by
// the caller; empty after it, or the part as ever: no rounds in this read any more. least: the smallest part's staged bytes.
// In this order: the part whole; the buffers there, with MoreRounds more than new ones would take; new ones. Buffers of rounds stay for one more
// read when the whole part has room again, and the whole part's are made when it has a second time in a row, so that a device short
// at every other read does not make buffers at each; with room to within a page they stay until there is more.
// tried: how often the driver refused the read's first part whole where it seemed to fit (Plan::close): 1, the buffers there grown; 2, new
// ones. h then holds none, and its free memory is all there was
inline Plan planPart(Needs &n, const Holds &h, const uint64_t least, std::unique_ptr<Ladder> &steps, const int tried){
    Plan p;
    const bool later = (bool)steps;
    std::unique_ptr<Ladder> l = std::move(steps);
    const Four &whole = n.whole();
    uint64_t firstNeed = 0, grown = 0, room = h.freeB+h.others+h.shared, small = h.small, smalls = h.smalls;
    Four inPlace = whole, more{{0, 0, 0, 0}};
    for(int k = 0; k < 4; k++){
        room += pages(h.have[k]);
        inPlace[k] = std::max(whole[k], h.have[k]);
        if(h.have[k] && h.have[k] <= Page/2){ small += h.have[k]; smalls++; }
        if(whole[k] <= h.have[k]) continue;
        firstNeed += std::max<uint64_t>(whole[k], 16);
        grown += std::max<uint64_t>(whole[k], Page/2);
        more[k] = whole[k];
    }
    const bool alone = !h.others && !h.smalls, first = !later && tried < 2,
               // (the buffers there hold the part, or would once grown, but those of smaller parts would not have, or are less: it gets its own, as there)
               theirs = !later && ownBuffers(whole, inPlace, h.asIf),
               grows = first && !tried && !(theirs && h.last) && grown <= h.freeB;
    // (each buffer that is too small is made anew in the pages it leaves)
    bool inPages = alone && first && !tried && !(theirs && h.last) && !grows && held(h.have);
    for(int k = 0; k < 4; k++) if(whole[k] > h.have[k] && (h.have[k] <= Page/2 || pages(whole[k]) > pages(h.have[k]))) inPages = false;
    inPages = inPages && noMore(inPlace, whole);
    const bool roomy = first && (grows || inPages || held(whole) <= room);
    // (within a page of the free memory the driver may refuse what seems to fit)
    p.roomy = roomy;
    p.close = roomy && (grows ? held(more)+Page > h.freeB : held(whole)+Page > room);
    const uint64_t morePages = std::min(smalls, (small+Page-1)/Page+1);
    if(!later) l.reset(new Ladder(room, morePages, least, tried == 2));
    size_t cuts = 0;
    Four most{{0, 0, 0, 0}};
    if(roomy){
        if(h.asIf[0] && (h.last || !theirs)) p.asIf = fits(whole, h.asIf) ? h.asIf : whole;
        l->wholeIn(grows || inPages ? inPlace : whole, grows && !h.last);
        if(grows && p.close) l->orIn(whole);
        // (so close, the buffers of rounds stay until there is clearly room: no more held than the part whole would leave, nor its refusal;
        // not where a round is dear)
        bool stay = h.waits && alone && !n.dear() && l->allows(h.have);
        if(stay && p.close){
            Ladder other(room, morePages, least, true);
            p.untold = !other.next(n, firstNeed, cuts, most);
            stay = !p.untold && other.allows(h.have);
            if(stay) l->join(other);
        }
        else stay = stay && h.waits == 1;
        n.byCount(stay);
        if(stay) p.ends = roundsIn(n, h.have, MostWaiting);
        p.there = !p.ends.empty();
        n.byCount(p.there);
        if(p.there){ p.waits = p.close ? 1 : 2; p.close = false; }
        else if(grows){ p.anew = theirs; return p; }
        else{
            p.ends = {n.size()};
            p.asIf = {{0, 0, 0, 0}};
            p.grown = inPages;
        }
    }
    else if(!l->next(n, later ? 0 : firstNeed, cuts, most)){
        // (the last part, with only what is too small made anew)
        if(h.last && alone && held(h.have) && l->agrees(inPlace)){
            p.ends = {n.size()};
            p.need = inPlace;
            p.grown = true;
            p.way = Plan::Whole;
            p.asIf = l->ends();
            steps = std::move(l);
            return p;
        }
        // (the count decides: rounds need less than the smallest part does)
        n.byCount(true);
        if(!n.byCount()){ p.untold = true; p.waits = h.waits; p.cap = l->cap(); l->someServe(); steps = std::move(l); return p; }
        l->someServe();
    }
    if(!roomy){
        n.byCount(true);
        const Four &mine = n.now();
        // (smaller parts whose smallest one had no room: no number of theirs to go by)
        p.parts = cuts;
        if(l->beyond()) cuts = n.size();
        if(h.last) p.asIf = l->ends();
        p.cuts = cuts;
        const size_t extra = n.dear() ? 0 : MoreRounds, atMost = cuts+extra;
        const std::vector<size_t> fresh = roundsWithin(n, *l, most, atMost);
        // Where the part fits whole once the buffers there that are too small are made anew, it takes no round more: the reads after it have them
        Four b = h.have;
        for(int k = 0; k < 4; k++) if(mine[k] > b[k]) b[k] = mine[k];
        const bool grow = fresh.size() == 1 && alone && held(h.have) && l->allows(b);
        if(alone && (!h.last || l->allows(h.have))) p.ends = roundsIn(n, h.have, grow ? 1 : fresh.empty() ? atMost : std::min(atMost, fresh.size()+extra));
        p.there = !p.ends.empty();
        if(!p.there) p.ends = fresh;
        if(p.ends.empty()){ p.waits = h.waits; p.cap = l->cap(); steps = std::move(l); return p; }
        // (the whole part's buffers are not those of rounds, but by the count: a read that needs a little more has them grown, as smaller parts would)
        p.waits = p.ends.size() > 1 || n.byCount() ? 1 : p.there ? h.waits : 0;
        p.grown = grow && !p.there;
    }
    if(!n.rounds(p.ends, p.need)) return p;
    if(p.grown && roomy) for(int k = 0; k < 4; k++) p.need[k] = std::max(p.need[k], h.have[k]);
    if(!p.there && !p.grown) p.need = made(p.need);
    // (rounds too: the buffers there stay where only the others have to be made and all of them are within the bound)
    if(!roomy && !p.there && p.ends.size() > 1 && alone && held(h.have)){
        Four b = h.have;
        for(int k = 0; k < 4; k++) if(p.need[k] > b[k]) b[k] = p.need[k];
        if(l->allows(b)){ p.need = b; p.grown = true; }
    }
    // (a last part that may not leave the buffers there leaves new ones up to the same bound, not just what it needs itself: the next read starts with them)
    if(!roomy && h.last && alone && !p.there && !p.grown && p.ends.size() == 1) for(int e = 7; e > 0; e--){
        Four b = p.need;
        for(int k = 0; k < 4; k++) b[k] = std::max(b[k], h.have[k]/8*(uint64_t)e);
        if(b == p.need || !l->allows(b)) continue;
        p.need = b;
        p.larger = true;
        break;
    }
    // (some of the buffers there grown, into the last page of the device's: the driver may refuse that. New ones, which leave a page, have room then)
    if(!roomy && !later && tried < 2 && p.grown && p.ends.size() == 1){
        uint64_t all = Page;
        for(int k = 0; k < 4; k++) all += pages(std::max(p.need[k], h.have[k]));
        p.close = all > room;
    }
    p.counted = n.byCount();
    p.way = p.ends.size() > 1 ? Plan::Rounds : Plan::Whole;
    steps = std::move(l);
    return p;
}

}  // namespace gpurounds
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
