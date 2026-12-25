// What a GPU read short of GPU memory knows before it asks to be lent some (src/gpu/gpuask.h): no GPU, no driver, every system.
// gpuAskTest [--times]: with it the times have to keep to their bars; else to five times those, on whatever machine
// Prices:
//   Q1 workOf over a part's records is what one count of all its frames gives: Blosc's zstd at levels 1, 3 and 5 and plain zstd at 1 and
//      3, in chunks of 64^3, 128^3 and 256^3 16-bit elements; also over a range of the chunks
//   Q2 a chunk decoded on the host does not count, whatever its record; not known: a frame that was not counted, streams of another codec
//      beside zstd's, no zstd
//   Q3 one chunk of 256^3 with 1, 2 and 8 threads: one thread's time where one thread decodes a chunk, and that of 8 threads, not of
//      fewer, where they share its blocks
//   Q4 pricesFor: the two cards of the fit count as measured, others do not; a read has a price on each; nvCOMP's is borrowforecast.h's there.
//      Every price is the fit's, and one read is told what those give, in 1 and in 3 rounds and by the CPU. By the clock a card names (pricedClock)
//   Q5 workOf over 5,000 chunks: at most 50 us
// Offers, over kinds of chunks, numbers of them, tails and ways they lie in their files, with nvCOMP's memory by the count and not:
//   O1 each holds what its rounds need, counted here once more from every chunk, laid out as a read lays it out in lent memory
//      (Lent, layOut), wherever the block begins; a block of one page less does not. And it is what split and Needs say
//   O2 fewest rounds first, each smaller than the one before; only fewer rounds than the read's own; only one round where rounds cannot be;
//      one offer for one chunk; none where nvCOMP does not say what it needs
//   O3 each holds one chunk of every later part, larger ones than the first part's among them; offers go only where one would not
//   O4 all offers of 8 and of 64 regions, 8 chunks each: at most 50 us; SizeCalls gives what the size call gives
//   O6 two parts at once: the block holds the first part's buffers and those told for the next one, one from its start and one from its end, wherever it
//      begins, and a page less does not; what is told of a later part like the first holds that; none without later parts, or where rounds cannot be
//   O5 what the read planned is the same, byte for byte, after all offers are made
// The search for the fewest rounds (src/gpu/gpurounds.h), over chunks of one size and of many, with a large one among them, and stored ones:
//   R1 it finds the rounds and the buffers that trying split and Needs::rounds for every number finds: in buffers that are there, in what smaller
//      parts allow (buffers agreed on, too) and in a block of lent memory
//   R2 with four times the chunks a plan asks about four times the questions about nvCOMP's memory, not sixteen times: where no number of rounds has room, where
//      many do, in lent memory, and where one chunk far behind has none by itself
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include <zstd.h>
#include "gpu/gpuask.h"

using namespace czcuda;
namespace zw = ZSTDWORK_NAMESPACE;
namespace bf = gpuask::forecast;
using gpurounds::Fact;
using gpurounds::Four;
using gpurounds::Run;
using gpuask::Work;

constexpr double slack = 5;
// (under a sanitizer, and in a build that is not optimised, times are printed, not judged)
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || (defined(__GNUC__) && !defined(__OPTIMIZE__))
constexpr bool timed = false;
#else
constexpr bool timed = true;
#endif
// (O5: made from const inputs, read through const)
static_assert(std::is_constructible<gpuask::Offers, const std::vector<Fact>&, const gpurounds::Tables&, const gpurounds::WorkMemory&, const gpurounds::Needs&, const gpuask::Asked&>::value, "");
static_assert(std::is_same<decltype(std::declval<gpuask::Offers&>()[0]), const gpuask::Offer&>::value && std::is_same<decltype(std::declval<gpuask::Offers&>().ends(0)), std::vector<size_t>>::value, "");
static_assert(std::is_trivially_copyable<Fact>::value && std::is_trivially_copyable<gpurounds::Tables>::value, "");

namespace {

int total = 0, failures = 0;
void check(const bool ok, const std::string &what){
    total++;
    if(!ok) failures++;
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
}
uint64_t x = 88172645463325252ull;
uint64_t next(){ x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }

// ---- chunks

struct Frame { std::vector<uint8_t> bytes; uint64_t decoded; };
struct Chunk { std::vector<Frame> frames; Work record; uint64_t stored = 0, decoded = 0; };
struct Kind { const char* name; int level; bool blosc; };
const Kind kinds[] = {{"blosc zstd 1", 1, true}, {"blosc zstd 3", 3, true}, {"blosc zstd 5", 5, true}, {"zstd 1", 1, false}, {"zstd 3", 3, false}};

// A chunk of side^3 16-bit elements, slow slopes with noise; Blosc's: in blocks of 32 KiB, low bytes before high ones
Chunk chunkOf(const Kind &k, const uint64_t side){
    Chunk c;
    c.decoded = 2*side*side*side;
    std::vector<uint8_t> v(c.decoded);
    const uint64_t noise = 3+next()%60, slope = 50+next()%200;
    for(uint64_t i = 0; i < c.decoded/2; i++){
        const uint64_t e = 100+i/slope%400+next()%noise;
        v[2*i] = (uint8_t)e;
        v[2*i+1] = (uint8_t)(e >> 8);
    }
    const uint64_t block = k.blosc ? 32768 : c.decoded;
    std::vector<uint8_t> s(block);
    for(uint64_t at = 0; at < c.decoded; at += block){
        const uint8_t* from = &v[at];
        if(k.blosc){
            for(uint64_t i = 0; i < block/2; i++){ s[i] = v[at+2*i]; s[block/2+i] = v[at+2*i+1]; }
            from = s.data();
        }
        Frame f;
        f.decoded = block;
        f.bytes.resize(ZSTD_compressBound(block));
        f.bytes.resize(ZSTD_compress(f.bytes.data(), f.bytes.size(), from, block, k.level));
        zw::addFrame(c.record, f.bytes.data(), f.bytes.size(), block);
        c.stored += f.bytes.size()+(k.blosc ? 4 : 0);
        c.frames.push_back(std::move(f));
    }
    return c;
}
std::vector<uint64_t> of(const Work &w){
    return {w.known, w.frames, w.stored, w.decoded, w.blocks, w.sequenceBlocks, w.literalBlocks, w.copied, w.filled, w.literals, w.sequences,
            w.mostLiterals, w.mostSequences, w.mostCopied, w.mostDecoded, w.mostBlocks};
}
gpuask::Streams zstdOnly(const uint64_t n){
    gpuask::Streams s{};
    s[Zstd] = n;
    return s;
}

// ---- parts

const uint32_t Version = 6100;
// nvCOMP's memory as a read asks for it: what a size call says (here: about 3 times the decoded bytes), and the count
long sizeCalls = 0;
uint64_t sizeCall(const int k, const uint64_t n, const uint64_t most, const uint64_t sum){
    sizeCalls++;
    return k == Zstd ? 3*sum+sum/20+n*600+most+4096 : sum/10+n*128+65536;
}
int workMemory(const int k, const Run &r, const bool exact, uint64_t &bytes, gpuask::SizeCalls* const said){
    auto call = [&](uint64_t &b){ b = sizeCall(k, r.n, r.most, r.sum); return 0; };
    if(said) said->ask(k, r, bytes, call);
    else call(bytes);
    if(k == Zstd){
        Work w;
        w.frames = r.n; w.decoded = r.sum;
        w.blocks = r.blocks; w.sequenceBlocks = r.sequenceBlocks; w.literalBlocks = r.literalBlocks; w.literals = r.literals; w.sequences = r.sequences;
        const uint64_t count = zw::workBytes(w, Version, bytes);
        bytes = std::max(bytes, count);
        if(exact) bytes = gpurounds::byCount(count, bytes);
    }
    return 0;
}

struct Part {
    std::vector<Fact> facts;
    gpurounds::Tables tables;
};
// How a part's chunks lie: one file each, one behind the other in shards, or in shards with chunks between that are not read
enum Lie { Files, Shards, Gaps };
Part partOf(const std::vector<const Chunk*> &chunks, const Lie lie, const uint64_t regions){
    static const std::string path = "c";
    Part p;
    uint64_t at = 0;
    for(size_t i = 0; i < chunks.size(); i++){
        const Chunk &c = *chunks[i];
        Fact f;
        f.path = &path;
        f.bytes = f.stored = c.stored;
        f.placed = f.at = at;
        at += c.stored;
        if(lie == Gaps) at += next()%30000;
        if(lie == Files || i % 8 == 7) at = (at+15)/16*16;
        for(const Frame &r : c.frames){ f.rows += placePieces(r.decoded/2, false); f.dec += (r.decoded+15)/16*16; }
        Run &r = f.runs[Zstd];
        for(const Frame &q : c.frames) r.add(q.decoded);
        r.blocks = c.record.blocks; r.sequenceBlocks = c.record.sequenceBlocks; r.literalBlocks = c.record.literalBlocks;
        r.literals = c.record.literals; r.sequences = c.record.sequences;
        p.facts.push_back(f);
    }
    p.tables.chunk = 24;
    p.tables.spare = 128 << 10;
    p.tables.fixed = gpurounds::up16(8*regions)+2*gpurounds::up16(24*regions)+gpurounds::up16(24)+gpurounds::up16(12);
    return p;
}
// A chunk as an lz4 one, or as one whose blocks are stored as they are
void asLz4(Fact &f){
    const uint64_t n = f.runs[Zstd].n, sum = f.runs[Zstd].sum;
    f.runs[Zstd] = Run();
    for(uint64_t i = 0; i < n; i++) f.runs[LZ4].add(sum/n);
}
void asStored(Fact &f){ f.runs[Zstd] = Run(); f.dec = 0; }

// What rounds that end before the chunks ends need, counted from every chunk: the sizes of a read's four buffers
Four really(const Part &p, const std::vector<size_t> &ends, const bool count){
    auto up = [](const uint64_t v){ return (v+15)/16*16; };
    uint64_t rows = 0, streams[NCodecs] = {}, longest = 1, front = 0;
    for(const Fact &f : p.facts){ rows += f.rows; for(int k = 0; k < NCodecs; k++) streams[k] += f.runs[(size_t)k].n; }
    for(const uint64_t n : streams) longest = std::max(longest, n);
    if(streams[Zstd]) front = 1 << 20;
    const uint64_t chunks = p.facts.size(), work = (3*up(8*longest)+up(4*longest))*NCodecs+16*NCodecs+64;
    uint64_t tables = 2*up(8*rows)+2*up(4*rows)+up(rows)+up(4*chunks)+up(p.tables.chunk*chunks)+p.tables.fixed;
    for(const uint64_t n : streams) tables += 4*up(8*n);
    Four most{{0, 0, 0, 0}};
    for(size_t r = 0, i = 0; r < ends.size(); i = ends[r++]){
        uint64_t dec = 0, temp = 0;
        Run all[NCodecs];
        for(size_t j = i; j < ends[r]; j++){
            dec += p.facts[j].dec;
            for(int k = 0; k < NCodecs; k++) all[k].add(p.facts[j].runs[(size_t)k]);
        }
        for(int k = 0; k < NCodecs; k++){
            if(!all[k].n) continue;
            uint64_t b = 0;
            workMemory(k, all[k], false, b, nullptr);
            if(count) workMemory(k, all[k], true, b, nullptr);
            temp = std::max(temp, b);
        }
        // (the room behind the decoded blocks, whose last bytes a read marks and looks at again, and in front of them; none where nothing is decoded)
        dec = dec ? front+dec+(all[Zstd].n ? 1 << 20 : p.tables.spare) : 16;
        const uint64_t from = p.facts[i].placed/16*16, stored = up(p.facts[ends[r]-1].placed+p.facts[ends[r]-1].stored-from);
        const Four one = ends.size() == 1 ? Four{{stored+tables, dec, work, temp}} : Four{{stored+tables+work, dec, 0, temp}};
        for(size_t k = 0; k < 4; k++) most[k] = std::max(most[k], one[k]);
    }
    return most;
}
// Whether a block of bytes at base holds buffers of these sizes, as a read lays them out: with zstd the first 1 MiB of the decoded blocks' buffer is
// room in front of them, which the two buffers before it are part of
bool holds(const uint64_t base, const uint64_t bytes, const Four &need, const bool zstd){
    Lent l;
    l.set((void*)(uintptr_t)base, bytes);
    size_t n[4] = {(size_t)need[0], (size_t)need[1], (size_t)need[2], (size_t)need[3]};
    const size_t there = zstd && n[1] > 16 ? std::min<size_t>(1 << 20, (n[0]+4095)/4096*4096+(n[2]+4095)/4096*4096) : 0;
    n[1] -= there;
    const CUdeviceptr at = l.take(1, lentBytes(n, 4));
    if(!at) return false;
    PartBufs v{};
    const int order[4] = {0, 2, 1, 3};
    layOut(v, at, n, 4, order);
    if(v.p[1]-there < base) return false;
    uint64_t end = base;
    for(const int k : order){
        if(!n[k]) continue;
        if(v.p[k] < end || v.p[k] % 4096) return false;
        end = v.p[k]+n[k];
    }
    return end <= base+bytes;
}
// (a block begins at a multiple of 256)
const uint64_t Bases[] = {uint64_t(1) << 40, (uint64_t(1) << 40)+256, (uint64_t(1) << 40)+(7 << 20)+4096-256};
bool everywhere(const uint64_t bytes, const Four &need, const bool zstd = true){
    for(const uint64_t b : Bases) if(!holds(b, bytes, need, zstd)) return false;
    return true;
}

struct Of {
    Part part;
    gpuask::SizeCalls said;
    long questions = 0;   // (about nvCOMP's memory, whether a size call answers them or the last answers do)
    gpurounds::WorkMemory temp;
    std::unique_ptr<gpurounds::Needs> needs;
    Of(const Part &p, const bool count) : part(p) {
        temp = [this](const int k, const Run &r, const bool exact, uint64_t &b){ questions++; return workMemory(k, r, exact, b, &said); };
        needs.reset(new gpurounds::Needs(part.facts, part.tables, temp, really(part, {part.facts.size()}, false), count));
    }
    Of(const Of&) = delete;
    gpuask::Offers offers(const gpuask::Asked &a) const { return gpuask::Offers(part.facts, part.tables, temp, *needs, a); }
    // (every byte the plan is made of: the facts, the tables, the needs with what they were asked so far, and what they answer)
    std::string bytes() const {
        std::string s((const char*)part.facts.data(), part.facts.size()*sizeof(Fact));
        s.append((const char*)&part.tables, sizeof part.tables);
        s.append((const char*)needs.get(), sizeof *needs);
        Four four{};
        needs->rounds(gpurounds::split(*needs, std::min<size_t>(3, needs->size())), four);
        s.append((const char*)&four, sizeof four);
        s.append((const char*)&needs->whole(), sizeof(Four));
        s.append((const char*)&needs->now(), sizeof(Four));
        return s;
    }
};
// (the least and the median of 201)
template<class F> std::pair<double, double> timeOf(const F &f){
    std::vector<double> t;
    for(int i = 0; i < 201; i++){
        const auto a = std::chrono::steady_clock::now();
        f();
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-a).count());
    }
    std::sort(t.begin(), t.end());
    return {t[0], t[100]};
}
std::string us(const std::pair<double, double> &t){
    char b[96];
    std::snprintf(b, sizeof b, "%.1f us (median %.1f)%s", t.first, t.second, timed ? "" : ", time not judged");
    return b;
}

}  // namespace

int main(int argc, char** argv){
    const double bar = 50*(argc > 1 && !std::strcmp(argv[1], "--times") ? 1 : slack);
    // (of each kind and size a few chunks; of 256^3 one)
    std::vector<std::vector<Chunk>> made[3];
    const uint64_t sides[3] = {64, 128, 256};
    for(int s = 0; s < 3; s++) for(const Kind &k : kinds){
        made[s].push_back({});
        for(int i = 0; i < (s == 0 ? 5 : s == 1 ? 3 : 1); i++) made[s].back().push_back(chunkOf(k, sides[s]));
    }
    const auto every = [](size_t){ return true; };
    // Q1
    for(int s = 0; s < 3; s++) for(size_t k = 0; k < made[s].size(); k++){
        const std::vector<Chunk> &c = made[s][k];
        std::vector<Work> records;
        Work all, some;
        uint64_t frames = 0, decoded = 0, first = 0;
        for(size_t i = 0; i < c.size(); i++){
            records.push_back(c[i].record);
            for(const Frame &f : c[i].frames){
                zw::addFrame(all, f.bytes.data(), f.bytes.size(), f.decoded);
                if(i) zw::addFrame(some, f.bytes.data(), f.bytes.size(), f.decoded);
                decoded += ZSTD_getFrameContentSize(f.bytes.data(), f.bytes.size());
                frames++;
                first += !i;
            }
        }
        const Work w = gpuask::workOf(records, every, zstdOnly(frames));
        bool ok = w.known && of(w) == of(all) && w.decoded == decoded && w.frames == frames && w.mostSequences && w.literals;
        if(c.size() > 1) ok = ok && of(gpuask::workOf(records, every, zstdOnly(frames-first), 1)) == of(some) && of(gpuask::workOf(records, every, zstdOnly(first), 0, 1)) == of(records[0]);
        check(ok, std::string("Q1 ")+kinds[k].name+", "+std::to_string(sides[s])+"^3, "+std::to_string(c.size())+" chunks, "+std::to_string(frames)+" frames: as one count of them all");
    }
    // Q2
    {
        const std::vector<Chunk> &c = made[0][0];
        std::vector<Work> records;
        for(const Chunk &q : c) records.push_back(q.record);
        const uint64_t n = c[0].frames.size();
        std::vector<Work> bad = records;
        std::vector<uint8_t> f = c[1].frames[0].bytes;
        f[0] ^= 1;   // (no frame)
        zw::addFrame(bad[1], f.data(), f.size(), c[1].frames[0].decoded);
        const Work host = gpuask::workOf(bad, [](const size_t i){ return i != 1; }, zstdOnly(n*(c.size()-1)));
        check(host.known && host.frames == n*(c.size()-1), "Q2 a chunk decoded on the host beside zstd ones: known, without it");
        check(!gpuask::workOf(bad, every, zstdOnly(n*c.size())).known, "Q2 a frame that was not counted: not known");
        bad = records;
        bad[1] = Work();
        check(gpuask::workOf(records, every, zstdOnly(n*c.size())).known && !gpuask::workOf(bad, every, zstdOnly(n*c.size())).known, "Q2 a chunk whose frames were never counted: not known");
        gpuask::Streams two = zstdOnly(n*c.size());
        two[LZ4] = 3;
        check(!gpuask::workOf(records, every, two).known, "Q2 lz4 beside zstd: not known");
        gpuask::Streams lz{};
        lz[LZ4] = 80;
        check(!gpuask::workOf(records, [](size_t){ return false; }, lz).known && !gpuask::workOf({}, every, {}).known, "Q2 no zstd: not known");
        const uint64_t K = 1024, side[4] = {2*32*32*32, 2*64*64*64, 2*128*128*128, 2*256*256*256};
        bool ok = true;
        for(int i = 0; i < 4; i++) ok = ok && gpuask::fitted(false, side[i], side[i]) == (i == 1 || i == 2) && gpuask::fitted(true, side[i], 32*K) == (i > 0) && gpuask::fitted(true, side[i], 256*K) == (i > 0);
        ok = ok && !gpuask::fitted(true, side[3]+1, 32*K) && !gpuask::fitted(true, side[3], 16*K) && !gpuask::fitted(true, side[3], 512*K) && !gpuask::fitted(false, side[2]+1, side[2]+1);
        check(ok, "Q2 fitted: plain zstd in chunks of 64^3 and 128^3; Blosc's in those and 256^3, in blocks of 32 to 256 KiB");
    }
    // Q3
    {
        const Chunk &c = made[2][0][0];
        const Work &w = c.record;
        const gpuask::Constants k = gpuask::pricesFor(8, 1.41);
        auto ms = [&](const int threads, const uint64_t blocks, const bool share = true){
            const gpuask::Crew t = gpuask::threadsFor(threads, 1, blocks, share);
            const bf::Batch b = gpuask::batchOf(w, (double)c.stored, t, 1);
            return bf::cpuMs(k, w, b.decoded, b.frames, t.cpus, b.units);
        };
        const uint64_t blocks = c.frames.size();
        const double one = ms(1, 0), eight = ms(8, blocks), right = bf::cpuMs(k, w, (double)w.decoded, (double)w.frames, 8, (double)blocks);
        // (a default chunk with 8 threads: one of them decodes it, or all share its blocks; never both counted)
        const gpuask::Crew now = gpuask::threadsFor(8, 1, blocks), few = gpuask::threadsFor(8, 1, 3, true);
        check(ms(8, blocks, false) == one && now.cpus == 8 && now.units == (gpuask::ThreadsShareAChunk ? (double)blocks : 1.) && few.cpus == 8 && few.units == 3 && ms(8, 3) == ms(3, 3) && ms(8, 3) > eight,
              std::string("Q3 one chunk of 256^3 with 8 threads: ")+(gpuask::ThreadsShareAChunk ? "they share its blocks" : "one thread decodes it"));
        check(one > 0 && ms(2, 0) == one && ms(8, 0) == one && ms(2, blocks) < 0.7*one && eight == right && eight < 0.7*ms(2, blocks),
              "Q3 one chunk of 256^3 on the CPU: "+std::to_string(one)+" ms with 1, 2 and 8 threads; where they share its blocks "+std::to_string(ms(2, blocks))+" with 2, "+std::to_string(eight)+" with 8");
    }
    // Q4
    {
        std::string bad;
        const std::pair<int, double> cards[] = {{7, 1.335}, {8, 1.41}, {8, 2.715}, {10, 1.965}, {9, 1.98}, {7, 1.9}};
        for(int i = 0; i < 6; i++){
            const gpuask::Constants k = gpuask::pricesFor(cards[i].first, cards[i].second), h = bf::constantsFor(cards[i].first, cards[i].second, false);
            const bool fit = i < 2;
            const gpuask::Crew t = gpuask::threadsFor(4, 32, 0);
            Work all;
            for(int j = 0; j < 32; j++) addWork(all, made[0][0][0].record);
            const bf::Batch b2 = gpuask::batchOf(all, (double)all.stored, t, 2), b1 = gpuask::batchOf(all, (double)all.stored, t, 1);
            const double two = bf::planMs(k, all, gpuask::planOf(b2), t.cpus, 1), whole = bf::planMs(k, all, gpuask::planOf(b1), t.cpus, 1), cpu = bf::cpuMs(k, all, b1.decoded, b1.frames, t.cpus, b1.units);
            if(k.measured != fit || !(whole > 0) || !(two > whole) || !(cpu > 0) || (!fit && (k.batch != h.batch || k.allFrames != h.allFrames || k.retry != 8)) || (fit && k.batch == h.batch))
                bad += " "+std::to_string(cards[i].first)+" at "+std::to_string(cards[i].second);
        }
        check(bad.empty(), "Q4 prices for six cards, two of them measured"+(bad.empty() ? "" : ": NO,"+bad));
        // (as the fit wrote them)
        typedef gpuask::Constants K;
        struct Price { const char* name; double K::* at; double fit[2]; };
        const Price prices[] = {
            {"cpuByte", &K::cpuByte, {0.5225155123189938, 0.43098079073849466}},
            {"cpuLiteral", &K::cpuLiteral, {0.11264884884121618, 0.09291492559503041}},
            {"cpuSequence", &K::cpuSequence, {9.576605916260677, 7.898967768561195}},
            {"cpuCopied", &K::cpuCopied, {0.0, 0.0}},
            {"cpuFrameUs", &K::cpuFrameUs, {3.3172560855305746, 2.736136281349748}},
            {"readGBs", &K::readGBs, {1000000.0, 1000000.0}},
            {"readPower", &K::readPower, {1.0, 1.0}},
            {"readFrameUs", &K::readFrameUs, {0.0, 0.0}},
            {"batch", &K::batch, {0.5666601515131429, 0.14166503788542778}},
            {"literals", &K::literals, {0.1664028012125376, 0.1078669997111459}},
            {"sequences", &K::sequences, {0.1953087421638946, 0.3676793105101176}},
            {"copied", &K::copied, {0.0, 0.0002500000000008331}},
            {"frameBytes", &K::frameBytes, {0.0025513108986214617, 0.0029898250104717786}},
            {"allLiterals", &K::allLiterals, {0.0, 0.0003750000014567015}},
            {"allSequences", &K::allSequences, {0.3109433090247649, 0.07773582728850195}},
            {"allBytes", &K::allBytes, {0.03250155894995826, 0.008125389778346965}},
            {"allFrames", &K::allFrames, {0.20701225084736585, 0.05175306272268998}},
            {"further", &K::further, {0.0909, 0.09087494449231084}},
            {"beside", &K::beside, {8.305498269793192e-08, 8.305498269793192e-08}},
            {"uploadGBs", &K::uploadGBs, {6.330290590744754, 11.957039297755578}},
            {"eachMs", &K::eachMs, {0.0, 0.41671008234489426}},
            {"fixedMs", &K::fixedMs, {0.16133051279457927, 0.15451772340634565}},
            {"lentMs", &K::lentMs, {0.0, 0.0}},
            {"afterGBs", &K::afterGBs, {1999.9999999999998, 1999.9999996878537}},
            {"cpuPower", &K::cpuPower, {0.8994212395813603, 0.7626559353696891}},
            {"firstMargin", &K::firstMargin, {2.3, 2.3}},
            {"firstMarginGpu", &K::firstMarginGpu, {1.5, 1.5}},
            {"unsureOnce", &K::unsureOnce, {-9, 0.3}},
            {"hopeCpuOnce", &K::hopeCpuOnce, {-9, -0.1}},
        };
        const auto near = [](const double a, const double b){ return std::fabs(a-b) <= 1e-4*std::fabs(b); };
        std::string off;
        for(int card = 0; card < 2; card++){
            const K k = gpuask::pricesFor(cards[card].first, cards[card].second);
            for(const Price &p : prices) if(!near(k.*p.at, p.fit[card])) off += std::string(" ")+p.name+" of "+std::to_string(cards[card].first);
            if(k.retry != K().retry) off += " retry of "+std::to_string(cards[card].first);
        }
        check(off.empty(), "Q4 every price of the two cards is the fit's"+(off.empty() ? "" : ": NO,"+off));
        // (another card: the caller's side and the CPU's of the nearer of the two)
        off.clear();
        const std::pair<int, double> others[] = {{7, 1.455}, {7, 1.53}, {8, 0.183}, {8, 1.279}, {10, 1.965}};
        for(const auto &o : others){
            const K k = gpuask::pricesFor(o.first, o.second), n = gpuask::pricesFor(o.first == 7 ? 7 : 8, o.first == 7 ? 1.335 : 1.41);
            for(double K::* const at : {&K::cpuByte, &K::cpuLiteral, &K::cpuSequence, &K::cpuCopied, &K::cpuFrameUs, &K::cpuPower, &K::readGBs, &K::readPower, &K::readFrameUs, &K::uploadGBs,
                                        &K::eachMs, &K::fixedMs, &K::lentMs, &K::afterGBs, &K::firstMargin, &K::firstMarginGpu}) if(k.*at != n.*at) off += " "+std::to_string(o.first)+" at "+std::to_string(o.second);
            if(k.measured || k.retry != 8 || k.ghz != o.second) off += " "+std::to_string(o.first)+" at "+std::to_string(o.second)+" (measured)";
        }
        check(off.empty(), "Q4 other cards: not measured, with the caller's side of the nearer one"+(off.empty() ? "" : ": NO,"+off));
        // (by the clock and the multiprocessors that a card names: the two cards themselves, one like the first, slices of the second, a number that could not
        // be read, one never seen)
        struct Named { int major; double ghz; int processors; bool measured; };
        const Named named[] = {{7, 1.455, 80, true}, {8, 1.41, 108, true}, {7, 1.38, 80, false}, {7, 1.53, 80, false}, {7, 1.335, 80, false}, {8, 1.42, 108, false}, {8, 1.41, 98, false}, {8, 1.41, 14, false}, {8, 1.41, 0, false}, {7, 1.455, 0, false}, {7, 1.455, 73, false}, {10, 1.965, 148, false}, {8, 2.505, 142, false}, {8, 1.41, 107, false}, {9, 1.98, 132, false}};
        off.clear();
        for(const Named &c : named) if(gpuask::pricesFor(c.major, gpuask::pricedClock(c.major, c.ghz, c.processors)).measured != c.measured) off += " "+std::to_string(c.major)+" at "+std::to_string(c.ghz)+" with "+std::to_string(c.processors);
        check(off.empty(), "Q4 the two cards count as measured by the clocks they name, another card or a slice does not"+(off.empty() ? "" : ": NO,"+off));
        // (a slice is told the clock by its share of the multiprocessors, half of it where their number could not be read)
        const double slice = gpuask::pricedClock(8, 1.41, 14), unread = gpuask::pricedClock(8, 1.41, 0);
        check(std::fabs(slice-0.1828) < 0.0001 && std::fabs(unread-0.705) < 0.0001, "Q4 a slice of 14 of 108 multiprocessors at 1.41 GHz: told "+std::to_string(slice)+", their number not known: "+std::to_string(unread));
        // (two cards that the header has prices for, but this library no times: nvCOMP's are the header's, not measured, so the first read waits)
        const auto first = [&](const K &k){
            Work all;
            for(int j = 0; j < 64; j++) addWork(all, made[0][0][0].record);
            const bf::Batch b = gpuask::batchOf(all, (double)all.stored, gpuask::threadsFor(1, 64, 0), 1);
            bf::State state;
            bf::Question q;
            q.work = &all;
            q.zeroOnCpu = true;
            q.lent = gpuask::planOf(b);
            return bf::ask(state, k, q);
        };
        const Named timed[] = {{8, 2.505, 142, false}, {10, 1.965, 148, false}};
        for(const Named &c : timed){
            const double ghz = gpuask::pricedClock(c.major, c.ghz, c.processors);
            const K k = gpuask::pricesFor(c.major, ghz), h = bf::constantsFor(c.major, ghz, false);
            bool same = h.measured && !k.measured && k.retry == 8 && k.ghz == h.ghz;
            for(double K::* const at : {&K::batch, &K::literals, &K::sequences, &K::further, &K::copied, &K::frameBytes, &K::allLiterals, &K::allSequences, &K::allBytes, &K::allFrames, &K::beside}) same = same && k.*at == h.*at;
            const bf::Answer a = first(k);
            check(same && a.way == bf::AsWithZero && std::string(a.why) == "the first read" && a.zeroMs > 2*a.lentMs, "Q4 "+std::to_string(c.major)+" at "+std::to_string(ghz)+" GHz: the header's prices, not measured; a first read told "+
                  std::to_string(a.zeroMs)+" ms by the CPU, "+std::to_string(a.lentMs)+" borrowed: "+a.why);
        }
        check(first(gpuask::pricesFor(7, 1.335)).way == bf::Borrow && first(gpuask::pricesFor(8, 1.41)).way == bf::Borrow, "Q4 the same first read borrows on the two cards that were measured");
        // (8 plain frames of 4 MiB with many sequences, in 1 and in 3 rounds and by 4 threads: worked out apart from the header, from the fit's prices)
        Work w;
        w.frames = 8; w.stored = 20000000; w.decoded = 8 << 22; w.literals = 16000000; w.sequences = 4000000;
        w.mostLiterals = 100000; w.mostSequences = 600000; w.mostDecoded = 4 << 20;
        const double told[2][3] = {{68.1512, 194.6015, 24.9823}, {61.5201, 180.3445, 22.4291}};
        const gpuask::Crew crew = gpuask::threadsFor(4, 8, 0);
        std::string says;
        bool ok = true;
        for(int card = 0; card < 2; card++){
            const K k = gpuask::pricesFor(cards[card].first, cards[card].second);
            const bf::Batch one = gpuask::batchOf(w, (double)w.stored, crew, 1), three = gpuask::batchOf(w, (double)w.stored, crew, 3);
            const double ms[3] = {bf::planMs(k, w, gpuask::planOf(one), crew.cpus, 1), bf::planMs(k, w, gpuask::planOf(three), crew.cpus, 1), bf::cpuMs(k, w, one.decoded, one.frames, crew.cpus, one.units)};
            for(int i = 0; i < 3; i++){ ok = ok && near(ms[i], told[card][i]); says += " "+std::to_string(ms[i]); }
            ok = ok && one.times == 1 && three.times == 3 && near(3*three.stored, one.stored) && near(3*three.decoded, one.decoded) && near(3*three.frames, one.frames) && one.units == 8 && near(3*three.units, 8);
        }
        check(ok, "Q4 one read in 1 and in 3 rounds and by the CPU, ms:"+says);
    }
    // Q5
    {
        const std::vector<Chunk> &c = made[0][0];
        std::vector<Work> records;
        for(int i = 0; i < 5000; i++) records.push_back(c[(size_t)i % c.size()].record);
        const gpuask::Streams s = zstdOnly(5000*c[0].frames.size());
        // (every number of it used)
        volatile uint64_t used[16] = {};
        const auto t = timeOf([&](){
            const Work w = gpuask::workOf(records, every, s);
            const uint64_t v[16] = {w.known, w.frames, w.stored, w.decoded, w.blocks, w.sequenceBlocks, w.literalBlocks, w.copied, w.filled, w.literals, w.sequences,
                                    w.mostLiterals, w.mostSequences, w.mostCopied, w.mostDecoded, w.mostBlocks};
            for(int i = 0; i < 16; i++) used[i] = v[i];
        });
        check((!timed || t.first <= bar) && used[0] && used[1] == s[Zstd], "Q5 5,000 chunks: "+us(t));
    }
    // O1, O2, O5
    {
        long offers = 0, parts = 0, wrong = 0, small = 0, other = 0, order = 0, changed = 0, most = 0;
        std::string first;
        for(const bool count : {true, false}) for(int s = 0; s < 2; s++) for(size_t k = 0; k < made[s].size(); k++) for(const Lie lie : {Files, Shards, Gaps})
            for(const size_t n : {1, 2, 3, 5, 8, 27, 64, 150, 300}) for(int odd = 0; odd < 5; odd++){
                if(n*(s ? 4 : 1) > 300) continue;
                // (odd: 1 a last chunk much smaller; 2 one of another kind and size in the middle; 3 lz4 and stored chunks among them; 4 all lz4)
                std::vector<const Chunk*> c;
                for(size_t i = 0; i < n; i++) c.push_back(&made[s][k][next() % made[s][k].size()]);
                Chunk tail;
                if(odd == 1){
                    tail.frames.push_back(made[0][k][0].frames[0]);
                    const Frame &f = tail.frames[0];
                    tail.stored = f.bytes.size();
                    zw::addFrame(tail.record, f.bytes.data(), f.bytes.size(), f.decoded);
                    c.back() = &tail;
                }
                if(odd == 2) c[n/2] = &made[1-s][(k+3) % made[s].size()][0];
                Part p = partOf(c, lie, 1+n/8);
                for(size_t i = 0; i < n; i++){
                    if(odd == 4 || (odd == 3 && i % 5 == 1)) asLz4(p.facts[i]);
                    else if(odd == 3 && i % 7 == 2) asStored(p.facts[i]);
                }
                Of o(p, count);
                gpurounds::Needs &needs = *o.needs;
                needs.byCount(parts % 2 != 0);
                gpuask::Asked a;
                a.canCount = count;
                const std::string before = o.bytes();
                const gpuask::Offers l = o.offers(a);
                changed += o.bytes() != before;
                parts++;
                if(!l.size()) wrong++;
                needs.byCount(true);
                for(size_t i = 0; i < l.size(); i++){
                    offers++;
                    const std::vector<size_t> ends = l.ends(i);
                    const Four need = really(p, ends, count);
                    const bool zstd = std::any_of(p.facts.begin(), p.facts.end(), [](const Fact &f){ return f.runs[Zstd].n != 0; });
                    const bool serves = everywhere(l[i].bytes, need, zstd) && l[i].bytes % (2 << 20) == 0, less = everywhere(l[i].bytes-(2 << 20), need, zstd);
                    Four same{};
                    const bool as = need == l[i].need && ends == gpurounds::split(needs, l[i].batches) && needs.rounds(ends, same) && same == need;
                    if(first.empty() && (!serves || less || !as))
                        first = std::string("; first: ")+kinds[k].name+", "+std::to_string(n)+" chunks, odd "+std::to_string(odd)+", "+std::to_string(l[i].batches)+" rounds, "+std::to_string(l[i].bytes)+" bytes for "+
                                std::to_string(need[0])+"+"+std::to_string(need[1])+"+"+std::to_string(need[2])+"+"+std::to_string(need[3]);
                    wrong += !serves;
                    small += less;
                    other += !as;
                    if(i && !(l[i].batches > l[i-1].batches && l[i].bytes < l[i-1].bytes)) order++;
                    most = std::max(most, (long)l[i].batches);
                }
                if(l.size() && l[0].batches != 1) order++;
                if(n == 1 && l.size() != 1) order++;
                // (only fewer rounds than the read's own, and the same ones)
                a.ownBatches = 4;
                const gpuask::Offers few = o.offers(a);
                size_t under = 0;
                while(under < l.size() && l[under].batches < 4) under++;
                if(few.size() != under) order++;
                for(size_t i = 0; i < few.size() && i < under; i++) if(few[i].batches != l[i].batches || few[i].bytes != l[i].bytes || few.ends(i) != l.ends(i)) order++;
                a.ownBatches = 1;
                if(o.offers(a).size()) order++;
                a.ownBatches = 0;
                a.rounds = false;
                const gpuask::Offers whole = o.offers(a);
                if(whole.size() != 1 || whole[0].batches != 1) order++;
            }
        check(!wrong && !small && offers > 3000 && most >= 64, "O1 "+std::to_string(offers)+" offers for "+std::to_string(parts)+" parts, up to "+std::to_string(most)+" rounds: "+std::to_string(wrong)+" do not hold their rounds, "+
              std::to_string(small)+" would with a page less"+first);
        check(!other, "O1 the rounds and the buffers are split's and Needs' own"+(other ? ": NO, "+std::to_string(other)+" others" : ""));
        check(!order, "O2 fewest rounds first, each block smaller, fewer rounds than the read's own, one offer without rounds"+(order ? ": NO, "+std::to_string(order)+" times" : ""));
        check(!changed, "O5 what the read planned is the same, byte for byte, after its offers are made"+(changed ? ": NO, "+std::to_string(changed)+" times" : ""));
        Of one(partOf({&made[2][0][0]}, Files, 1), true);
        gpuask::Asked a;
        a.canCount = true;
        const gpuask::Offers l = one.offers(a);
        check(l.size() == 1 && l[0].batches == 1 && everywhere(l[0].bytes, really(one.part, {1}, true)), "O2 one chunk of 256^3: one offer, of "+std::to_string(l.size() ? l[0].bytes >> 20 : 0)+" MiB");
        Of silent(partOf({&made[0][0][0], &made[0][0][1]}, Files, 1), true);
        silent.temp = [](int, const Run&, bool, uint64_t&){ return 11; };
        check(!silent.offers(a).size(), "O2 no offer where nvCOMP does not say what it needs");
    }
    // O3
    {
        long wrong = 0, dropped = 0, kept = 0, needless = 0;
        for(size_t k = 0; k < made[0].size(); k++) for(const size_t later : {1, 9, 300}) for(const int s : {0, 1, 2}){
            // (a first part of chunks of 64^3; the later one's of 64^3, 128^3 or 256^3)
            std::vector<const Chunk*> c, d;
            for(size_t i = 0; i < 64; i++) c.push_back(&made[0][k][i % made[0][k].size()]);
            uint64_t stored = 0;
            for(size_t i = 0; i < later; i++){
                d.push_back(&made[s][k][i % made[s][k].size()]);
                stored = std::max(stored, d.back()->stored);
            }
            Of o(partOf(c, Shards, 3), true);
            gpuask::Asked a;
            a.canCount = true;
            const gpuask::Offers all = o.offers(a);
            a.later.push_back({later, stored, d[0]->decoded});
            const gpuask::Offers l = o.offers(a);
            // (what the later part needs in rounds of one chunk each)
            std::vector<size_t> alone;
            for(size_t j = 1; j <= later; j++) alone.push_back(j);
            const Four need = really(partOf(d, Files, 3), alone, true);
            const uint64_t bytes = gpuask::blockBytes(need);
            kept += (long)l.size();
            dropped += (long)(all.size()-l.size());
            for(size_t j = 0; j < l.size(); j++) wrong += !everywhere(l[j].bytes, need);
            // (gone though it would hold the chunk: only where that is close, as its streams are taken to be the dearest of the first part)
            for(size_t j = 0; j < all.size(); j++){
                bool there = false;
                for(size_t m = 0; m < l.size(); m++) there = there || l[m].batches == all[j].batches;
                if(!there && all[j].bytes > bytes+bytes/4+(4 << 20)) needless++;
            }
        }
        check(!wrong && !needless && kept > 20 && dropped > 20, "O3 a later part's largest chunk: "+std::to_string(wrong)+" of "+std::to_string(kept)+" offers do not hold it; "+std::to_string(dropped)+" others are gone, "+std::to_string(needless)+" of them for nothing");
        // (two later parts, the one with the larger chunks last and first)
        long two = 0, many = 0, gone = 0;
        wrong = 0;
        for(size_t k = 0; k < made[0].size(); k++) for(const int large : {1, 0}){
            std::vector<const Chunk*> c;
            for(size_t i = 0; i < 64; i++) c.push_back(&made[0][k][i % made[0][k].size()]);
            Of o(partOf(c, Shards, 3), true);
            gpuask::Asked a;
            a.canCount = true;
            const Chunk* const d[2] = {&made[large][k][0], &made[1-large][k][0]};
            for(const int i : {1, 0}) a.later.push_back({1, d[i]->stored, d[i]->decoded});
            const gpuask::Offers l = o.offers(a);
            two += (long)l.size();
            for(size_t j = 0; j < l.size(); j++) for(const Chunk* q : d) wrong += !everywhere(l[j].bytes, really(partOf({q}, Files, 3), {1}, true));
        }
        check(!wrong && two > 20, "O3 two later parts, the larger chunks last and first: "+std::to_string(wrong)+" of "+std::to_string(two)+" offers do not hold them");
        // (a later part of so many chunks that their tables take many pages)
        const Chunk* const q = &made[0][3][0];
        Of o(partOf(std::vector<const Chunk*>(300, q), Files, 3), true);
        gpuask::Asked a;
        a.canCount = true;
        const size_t all = o.offers(a).size();
        wrong = 0;
        for(size_t later = 100000; later <= 300000; later += 10000){
            a.later.assign(1, {later, q->stored, q->decoded});
            const gpuask::Offers l = o.offers(a);
            std::vector<size_t> alone(later);
            for(size_t j = 0; j < later; j++) alone[j] = j+1;
            const Four need = really(partOf(std::vector<const Chunk*>(later, q), Files, 3), alone, true);
            many += (long)l.size();
            gone += (long)(all-l.size());
            for(size_t j = 0; j < l.size(); j++) wrong += !everywhere(l[j].bytes, need);
        }
        check(!wrong && many > 20 && gone > 20, "O3 a later part of 100,000 to 300,000 chunks: "+std::to_string(wrong)+" of "+std::to_string(many)+" offers do not hold its tables, "+std::to_string(gone)+" others are gone");
    }
    // O6
    {
        const auto both = [](const uint64_t base, const uint64_t bytes, const Four &x, const Four &y){
            Lent l;
            l.set((void*)(uintptr_t)base, bytes);
            uint64_t end = base;
            for(int p = 0; p < 2; p++){
                const Four n = gpuask::apart(p ? y : x);
                const size_t b[4] = {(size_t)n[0], (size_t)n[1], (size_t)n[2], (size_t)n[3]};
                const CUdeviceptr at = l.take(1+p, lentBytes(b, 4));
                if(!at || b[3] < (size_t(1) << 20)) return false;
                PartBufs v{};
                layOut(v, at, b, 4);
                for(int k = 0; k < 4; k++) if(b[k]){ if(v.p[k] < end) return false; end = v.p[k]+b[k]; }
            }
            return end <= base+bytes;
        };
        long pairs = 0, none = 0, small = 0, large = 0, waits = 0;
        for(int i = 0; i < 300; i++){
            Four n[2];
            for(Four &f : n) for(int k = 0; k < 4; k++) f[(size_t)k] = next()%8 ? 16+next()%(uint64_t(1) << (10+next()%18)) : k == 3 ? 0 : 16;
            const uint64_t bytes = gpuask::pairBytes(n[0], n[1]);
            for(const uint64_t b : Bases) small += !both(b, bytes, n[0], n[1]);
            // (a page less: for no start of the block within its first 4 KiB, but for some of them it may hold them)
            bool less = true;
            for(const uint64_t b : Bases) less = less && both(b, bytes-(2 << 20), n[0], n[1]);
            large += less;
        }
        for(size_t k = 0; k < made[0].size(); k++) for(const size_t later : {4, 32, 64, 96}) for(const size_t parts : {1, 3}){
            std::vector<const Chunk*> c, d;
            for(size_t i = 0; i < 64; i++) c.push_back(&made[0][k][i % made[0][k].size()]);
            gpuask::LaterPart q;
            for(size_t i = 0; i < later; i++){
                d.push_back(c[i%64]);
                q.chunks++; q.stored += c[i%64]->stored; q.decoded += c[i%64]->decoded;
                q.mostStored = std::max(q.mostStored, c[i%64]->stored); q.mostDecoded = std::max(q.mostDecoded, c[i%64]->decoded);
            }
            Of o(partOf(c, Files, 3), true);
            gpuask::Asked a;
            a.canCount = a.pair = true;
            none += o.offers(a).pair() != 0;
            a.later.assign(parts, q);
            const gpuask::Offers l = o.offers(a);
            const Four one = really(o.part, {64}, true), after = really(partOf(d, Files, 3), {later}, true);
            pairs += l.pair() > l[0].bytes;
            waits += !both(Bases[0], l.pair(), one, after);
            // (and where its stored bytes lie last, sent before the tables are known: with the room told for those, which holds them)
            uint64_t before = 0, sent = 0;
            for(const Chunk* const x : c) before += x->stored;
            for(const Chunk* const x : d) sent += (x->stored+15)/16*16;
            Four last = after;
            last[0] = sent+gpuask::laterTables(one[0]-before, c.size(), later);
            waits += last[0] < after[0] || !both(Bases[0], l.pair(), one, last);
            a.rounds = false;
            none += o.offers(a).pair() != 0;
            a.rounds = true; a.pair = false;
            none += o.offers(a).pair() != 0;
        }
        check(!small && !large, "O6 the block for two parts: "+std::to_string(small)+" of 900 do not hold them, "+std::to_string(large)+" would with a page less");
        check(pairs == (long)(8*made[0].size()) && !none && !waits, "O6 offered to "+std::to_string(pairs)+" of "+std::to_string(8*made[0].size())+" reads of several parts, to "+std::to_string(none)+" others; "+std::to_string(waits)+" later parts told too small");
    }
    // O4
    {
        for(const size_t regions : {8, 64, 625}){
            std::vector<const Chunk*> c;
            for(size_t i = 0; i < 8*regions; i++) c.push_back(&made[0][0][next() % made[0][0].size()]);
            Of o(partOf(c, Files, regions), true);
            gpuask::Asked a;
            a.canCount = true;
            size_t n = 0;
            const long before = sizeCalls;
            const auto t = timeOf([&](){ o.said = gpuask::SizeCalls(); n = o.offers(a).size(); });
            const long calls = (sizeCalls-before)/201;
            o.needs->byCount(true);
            Four need{};
            const auto plain = regions > 64 ? std::pair<double, double>{0, 0} : timeOf([&](){
                for(size_t i = 0; i < gpuask::Counts && gpuask::counts()[i] <= c.size(); i++) o.needs->rounds(gpurounds::split(*o.needs, gpuask::counts()[i]), need); });
            // (beyond 64 regions: at most 1 % of what the read itself is told to take, by its faster way on the faster of the two cards, with 24 threads)
            std::vector<Work> records;
            uint64_t frames = 0, stored = 0;
            for(const Chunk* x : c){ records.push_back(x->record); frames += x->frames.size(); stored += x->stored; }
            const Work w = gpuask::workOf(records, every, zstdOnly(frames));
            const gpuask::Crew crew = gpuask::threadsFor(24, c.size(), frames);
            double read = 1e9;
            for(const int card : {7, 8}){
                const gpuask::Constants k = gpuask::pricesFor(card, card == 7 ? 1.335 : 1.41);
                const auto b = gpuask::batchOf(w, (double)stored, crew, 1);
                read = std::min({read, bf::planMs(k, w, gpuask::planOf(b), crew.cpus, 1), bf::cpuMs(k, w, b.decoded, b.frames, crew.cpus, b.units)});
            }
            const double most = regions > 64 ? 10*read*bar/50 : bar;
            check(w.known && (!timed || t.first <= most), "O4 "+std::to_string(regions)+" regions, "+std::to_string(c.size())+" chunks: "+std::to_string(n)+" offers in "+us(t)+", "+std::to_string(calls)+" size calls"+
                  (regions > 64 ? ", "+std::to_string(t.first/read/10)+" % of the read's "+std::to_string(read)+" ms" : "; by split and Needs "+us(plain)));
        }
        gpuask::SizeCalls s;
        long wrong = 0, calls = 0;
        for(int i = 0; i < 2000; i++){
            Run r;
            r.n = 1+next()%4; r.most = 1000*(1+next()%2); r.sum = r.n*1000;
            const int k = next()%2 ? Zstd : LZ4;
            uint64_t b = 0;
            const bool refused = next()%16 == 0;
            const int status = s.ask(k, r, b, [&](uint64_t &v){ calls++; if(refused) return 3; v = sizeCall(k, r.n, r.most, r.sum); return 0; });
            wrong += status ? !refused : b != sizeCall(k, r.n, r.most, r.sum);
        }
        check(!wrong && calls < 2000, "O4 SizeCalls: "+std::to_string(wrong)+" wrong of 2000 answers, "+std::to_string(calls)+" calls");
    }
    // R1
    {
        auto chunksOf = [&](const size_t n, const int mix){
            std::vector<const Chunk*> c;
            for(size_t i = 0; i < n; i++){
                const int size = mix == 1 ? (int)(next()%3) : mix == 2 ? 2*(i == n/2) : mix == 3 ? 2*(i+1 == n) : 0;
                const std::vector<Chunk> &of = made[size][next()%made[size].size()];
                c.push_back(&of[next()%of.size()]);
            }
            Part p = partOf(c, (Lie)(next()%3), 1+next()%4);
            if(mix == 4) for(Fact &f : p.facts) if(next()%2) asStored(f);
            if(mix == 5) for(Fact &f : p.facts) if(next()%2) asLz4(f);
            if(mix == 6) p.facts[n-1-n/20].runs[Zstd].sequences *= 40;
            return p;
        };
        // (every number of rounds, each over every chunk)
        auto plain = [](const gpurounds::Needs &n, const size_t most, const std::function<bool(const Four&)> &allowed, Four &need){
            for(size_t r = 1; r <= std::min(n.size(), most); r++){
                const std::vector<size_t> e = gpurounds::split(n, r);
                if(n.rounds(e, need) && allowed(need)) return e;
            }
            return std::vector<size_t>();
        };
        long wrong[4] = {}, found[4] = {}, tried = 0;
        for(int i = 0; i < 600; i++){
            Of o(chunksOf(1+next()%(i % 20 ? 60 : 400), i % 7), i % 3 != 0);
            gpurounds::Needs &n = *o.needs;
            n.byCount(i % 2 == 0);
            const Four whole = n.now();
            const size_t most = i % 4 ? n.size() : 1+next()%n.size();
            Four have{}, need{}, was{};
            for(size_t k = 0; k < 4; k++) have[k] = 4096+whole[k]/(1+next()%12)+(k == 1 ? next()%4 << 20 : 0);
            // (or just enough for the chunk that takes the most by itself, or just not)
            Four alone{};
            if(i % 7 == 6 && n.oneRound(n.size()-1-n.size()/20, n.size()-n.size()/20, alone))
                for(size_t k = 0; k < 4; k++) have[k] = k == 3 ? alone[k]+(next()%8 << 14)-(4 << 14) : whole[k]+alone[k];
            auto same = [&](const int way, const std::vector<size_t> &e, const std::vector<size_t> &before){
                wrong[way] += e != before || (!e.empty() && need != was);
                found[way] += before.size() > 1;
            };
            tried++;
            const auto in = [&](const Four &b){ return gpurounds::fits(b, have); };
            same(0, gpurounds::fewest(n, most, in, in, need), plain(n, most, in, was));
            const uint64_t room = gpurounds::held(whole)/(1+next()%16)+(next()%4 << 20);
            const auto lent = [&](const Four &b){ return gpuask::blockBytes(gpurounds::inBlock(b, n.inFront())) <= room; };
            same(1, gpurounds::fewest(n, most, lent, lent, need), plain(n, most, lent, was));
            gpurounds::Ladder l(room, next()%2, 256 << 10, false);
            size_t cuts = 0;
            Four ends{};
            l.next(n, 0, cuts, ends);
            const auto allowed = [&](const Four &b){ return l.allows(b); };
            const auto may = [&](const Four &b){ return l.mayAllow(b); };
            same(2, gpurounds::fewest(n, most, may, allowed, need), plain(n, most, allowed, was));
            // (all but the buffers agreed on are refused, larger ones and smaller ones: they are those of some number of rounds here)
            gpurounds::Ladder none(0, 0, 256 << 10, false);
            const std::vector<size_t> some = gpurounds::split(n, 1+next()%n.size());
            Four agreed{};
            if(!n.rounds(some, agreed)) continue;
            none.wholeIn(agreed, false);
            if(!none.agrees(agreed)) continue;
            none.wholeIn(Four{{0, 0, 0, 0}}, false);
            const auto only = [&](const Four &b){ return none.allows(b); };
            const auto mayOnly = [&](const Four &b){ return none.mayAllow(b); };
            same(3, gpurounds::fewest(n, most, mayOnly, only, need), plain(n, most, only, was));
        }
        const char* const ways[4] = {"in buffers that are there", "in a block of lent memory", "as smaller parts allow", "in the buffers agreed on"};
        for(int w = 0; w < 4; w++) check(!wrong[w] && found[w] > 20, std::string("R1 ")+ways[w]+": "+std::to_string(wrong[w])+" other answers of "+std::to_string(tried)+", "+std::to_string(found[w])+" of them in rounds");
    }
    // (and with sizes of nvCOMP's that follow no rule, but for one chunk that asks for much by itself: larger runs with it may ask for less)
    {
        long wrong = 0, found = 0, none = 0;
        for(int i = 0; i < 20000; i++){
            const size_t many = 4+next()%28, large = next()%many;
            Part p;
            uint64_t at = 0;
            for(size_t j = 0; j < many; j++){
                Fact f;
                f.placed = f.at = at;
                f.stored = f.bytes = 1000+next()%(i % 3 ? 9000 : 300);
                at += f.bytes;
                f.dec = 4096;
                f.rows = 1;
                f.runs[Zstd].add(4096);
                f.runs[Zstd].sequences = j == large ? 1000 : 1;
                f.runs[Zstd].literals = next()%4000;
                p.facts.push_back(f);
            }
            const uint64_t salt = next(), often = 2+next()%200;
            const gpurounds::WorkMemory temp = [&](int, const Run &r, bool, uint64_t &b){
                const uint64_t h = (salt+r.sum*2654435761u+r.literals*40503u)*0x9E3779B97F4A7C15u >> 20;
                b = r.sequences >= 1000 ? (r.n == 1 || h % often ? 100 << 20 : 1 << 20) : h % 50 ? 1 << 20 : 100 << 20;
                return 0;
            };
            const gpurounds::Needs n(p.facts, p.tables, temp, Four{{1 << 20, 1 << 20, 1 << 20, 200 << 20}}, false);
            Four have{{1 << 30, 1 << 30, 1 << 30, 50 << 20}}, need{}, took{};
            const auto in = [&](const Four &b){ return gpurounds::fits(b, have); };
            std::vector<size_t> e;
            for(size_t r = 1; r <= many && e.empty(); r++){
                e = gpurounds::split(n, r);
                if(!n.rounds(e, took) || !in(took)) e.clear();
            }
            const std::vector<size_t> got = gpurounds::fewest(n, many, in, in, need);
            wrong += got != e || (!e.empty() && need != took);
            (e.empty() ? none : found)++;
        }
        check(!wrong && found > 1000 && none > 1000, "R1 with sizes that follow no rule: "+std::to_string(wrong)+" other answers of 20000, "+std::to_string(found)+" with rounds");
    }
    // R2
    {
        const char* const what[4] = {"no number of rounds has room", "many rounds", "in lent memory", "one far behind has no room"};
        for(int w = 0; w < 4; w++){
            double each[2] = {}, most = 0;
            size_t rounds = 0;
            bool told = true;
            for(int large = 0; large < 2; large++){
                const size_t many = large ? 4096 : 1024;
                std::vector<const Chunk*> c;
                // (w == 3: the others all alike, so that a search that goes on follows every number of rounds up to the late one)
                for(size_t i = 0; i < many; i++){ const size_t at = next() % made[0][0].size(); c.push_back(&made[0][0][w == 3 ? 0 : at]); }
                Part p = partOf(c, Shards, 1);
                if(w == 3) p.facts[many-many/20].runs[Zstd].sequences *= 40;
                Of o(p, true);
                const long before = o.questions;
                if(w == 3){
                    // (not for nvCOMP's memory, but without that memory it would have: the bound of one chunk does not tell)
                    o.needs->byCount(true);
                    Four need{}, have{};
                    o.needs->oneRound(many-many/20, many-many/20+1, have);
                    for(size_t k = 0; k < 4; k++) have[k] = k == 3 ? have[k]-4096 : have[k]+o.needs->now()[k];
                    const auto in = [&](const Four &b){ return gpurounds::fits(b, have); };
                    told = told && in(o.needs->atLeast(many-many/20));
                    rounds = gpurounds::fewest(*o.needs, many, in, in, need).size();
                }
                else if(w == 2){
                    o.needs->byCount(true);
                    Four need{};
                    const uint64_t room = gpurounds::held(o.needs->now())/64;
                    const auto in = [&](const Four &b){ return gpuask::blockBytes(gpurounds::inBlock(b, o.needs->inFront())) <= room; };
                    rounds = gpurounds::fewest(*o.needs, many, in, in, need).size();
                }
                else{
                    gpurounds::Holds h;
                    h.freeB = w ? gpurounds::held(o.needs->whole())/64 : 3 << 20;
                    std::unique_ptr<gpurounds::Ladder> steps;
                    rounds = gpurounds::planPart(*o.needs, h, 256 << 10, steps, 0).ends.size();
                }
                each[large] = (double)(o.questions-before)/(double)many;
                most = std::max(most, each[large]);
            }
            check(told && most < (w < 3 ? 4 : 16) && each[1] < 2*each[0]+0.1 && (w % 3 ? rounds > 4 : !rounds), std::string("R2 ")+what[w]+": "+std::to_string(each[0])+" size questions a chunk with 1,024, "+std::to_string(each[1])+" with 4,096 ("+std::to_string(rounds)+" rounds)");
        }
    }
    std::printf("%d of %d checks of what a read asks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
