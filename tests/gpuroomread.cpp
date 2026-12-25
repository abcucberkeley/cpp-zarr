// GPU reads with room behind the decoded blocks (src/gpu/gpuroom.h): when it is made, the right values with it and without it, and all of it let go.
// On a stand-in for the driver and nvCOMP with the driver's virtual memory calls (tests/standinrule.cpp; Linux, no GPU). gpuRoomReadTest <folder>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zstd.h>
#include "gpu/gpurounds.h"
#include "gpureadzarr.h"
#include "zarr.h"
#define ZSTDCHECK_NAMESPACE gpuroomread_zstdcheck
#include "gpu/zstdcheck.h"

typedef unsigned long long Ptr;
extern "C" {
struct StandinState { size_t free, libBytes, libPinned, pinCost, low; uint64_t libHash; long libBuffers, streams, events, bad, counts[6]; long early; };
void standinProgram(int);
void standinFree(size_t);
void standinState(StandinState*, int);
void standinLend(Ptr, size_t);
void standinPlace(int);
void standinLag(int);
void standinStall(long);
void standinEndless(int);
void standinBefore(int, void (*)());
uint64_t standinPlaced();
const char* standinBadWhat();
void standinReset();
void standinList(char*, size_t);
void standinFrames(long*, long*);
void standinLinger(long);
void standinBusy(double);
void standinNoAnswer(long);
void standinGuard(int);
void standinRoomRefuse(long);
long standinRoomCalls();
long standinRoomsMade();
long standinRoomsGone();
long standinRoomLeft();
const char* standinRoomRefused();
void standinCheck(int, void (*)());
void standinHold(double, double, double);
void standinHoldNow(double);
void standinClock(int);
void standinLazy(int);
void standinFail(long, long);
void standinAtDone(void (*)());
long standinAsked();
long standinGoneAsked();
long standinChecks();
size_t standinRoomBlock();
long standinQueued();
long standinTake(Ptr);
int standinNone();
int standinUses(Ptr, size_t);
void standinArea(size_t);
int cuMemAlloc_v2(Ptr*, size_t);
int cuMemFree_v2(Ptr);
int cuCtxSetCurrent(void*);
}
namespace {
const size_t MiB = size_t(1) << 20;
const uint64_t C = 32, N = 256;                        // (chunks of 64 KiB, 512 of them)
int failed = 0;
void check(const bool ok, const std::string &what){ std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str()); std::fflush(stdout); failed += !ok; }

// The array: a zstd frame a chunk. A chunk `cut` holds 2 bytes less than it should, without its size in the frame
std::vector<uint16_t> values;
// (Words of 8 bytes, 200 of them in no order, so that a frame has very many sequences, beside a run of one number, so that a match can be long. Some: a run, some
// words and noise, headers that allow a few MiB; Words: nothing else, more sequences; Far: chunks of 64^3 with a long run, headers that allow far more than 256 MiB;
// Both: Words, and at the end of every second chunk of 32^3 in the last axis a run, headers that allow more than 128 MiB; Long: one number, but words with a shorter run
// among them at the end of each chunk of 64^3, headers that allow more than 512 MiB; Mixed: Long in every second chunk in the last axis, else words at the start of the chunk, headers that allow a few MiB)
enum class Data { Some, Words, Far, Front, Few, Both, Long, Mixed };
void make(const Data what = Data::Some){
    values.resize(N*N*N);
    uint32_t x = 7;
    for(uint64_t i = 0; i < values.size(); i++){
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        const uint64_t k = i/(N*N)%(what == Data::Far || what == Data::Both ? 2*C : C);
        const bool run = what == Data::Some ? k == 0 : (what == Data::Far || what == Data::Both) && k >= 2*C-9, noise = what == Data::Some && k > C/4;
        // (Few: Words at the end, else one number)
        if(what == Data::Few && i/(N*N) < N-C){ values[i] = 0; continue; }
        if(what == Data::Long || what == Data::Mixed){
            const uint64_t z = i/(N*N), at = z%(2*C);
            values[i] = (what == Data::Long || z/(2*C)%2 ? at < C+C/2 || (at >= 2*C-11 && at < 2*C-6) : at >= C/2) ? 0 : i%4 ? values[i-1]*31+7 : 1+(x >> 7)%200;
            continue;
        }
        // (Front: chunks of 128^3, each the same noise again after 1.5 MiB)
        if(what == Data::Front){ values[i] = i/(N*N)%(4*C) < 48 ? (uint16_t)(x >> 9) : values[i-48*N*N]; continue; }
        values[i] = (uint16_t)(run ? 0 : noise ? x >> 9 : i%4 ? values[i-1]*31+7 : 1+(x >> 7)%200);
    }
}
void write(const std::string &path, const std::vector<std::string> &cut, const int level = 1, const uint64_t C = ::C, const int window = 0){
    ::mkdir(path.c_str(), 0700);
    const std::string n = std::to_string(N), c = std::to_string(C);
    std::ofstream(path+"/.zarray") << "{\"zarr_format\": 2, \"shape\": ["+n+", "+n+", "+n+"], \"chunks\": ["+c+", "+c+", "+c+"], \"dtype\": \"<u2\", \"compressor\": {\"id\": \"zstd\", \"level\": 1}, "
        "\"fill_value\": 0, \"order\": \"F\", \"filters\": null, \"dimension_separator\": \".\"}";
    std::vector<uint16_t> v(C*C*C);
    std::vector<char> z(ZSTD_compressBound(2*v.size()));
    for(uint64_t k = 0; k < N; k += C) for(uint64_t j = 0; j < N; j += C) for(uint64_t i = 0; i < N; i += C){
        for(uint64_t q = 0; q < C*C; q++) std::memcpy(&v[q*C], &values[i+N*(j+q%C+N*(k+q/C))], 2*C);
        const std::string name = std::to_string(i/C)+"."+std::to_string(j/C)+"."+std::to_string(k/C);
        const bool less = std::find(cut.begin(), cut.end(), name) != cut.end();
        ZSTD_CCtx* const cc = ZSTD_createCCtx();
        ZSTD_CCtx_setParameter(cc, ZSTD_c_compressionLevel, level);
        if(less) ZSTD_CCtx_setParameter(cc, ZSTD_c_contentSizeFlag, 0);
        if(window) ZSTD_CCtx_setParameter(cc, ZSTD_c_windowLog, window);
        const size_t got = ZSTD_compress2(cc, z.data(), z.size(), v.data(), 2*v.size()-(less ? 2 : 0));
        ZSTD_freeCCtx(cc);
        std::ofstream o(path+"/"+name, std::ios::binary);
        if(ZSTD_isError(got) || !o.write(z.data(), (std::streamsize)got)){ std::printf("could not write %s\n", path.c_str()); std::exit(9); }
    }
}
Ptr out[3] = {0, 0, 0};
int threads = 2;
// (the same box into the second output too, in the same read; also: of that array, with the same values)
bool twice = false;
std::string also;
// (the output's order: C, or F as the file is stored)
bool cOrder = false;
std::string read(const std::string &path, const uint64_t n = N, const int to = 0, GpuZarrScratch* const lent = nullptr){
    try{
        zarr z(path), z2(twice && !also.empty() ? also : path);
        std::vector<GpuRegion> r(twice ? 2 : 1);
        for(size_t k = 0; k < r.size(); k++){
            r[k].start = {0, 0, 0};
            r[k].end = {n, n, n};
            r[k].array = k ? &z2 : &z;
            r[k].out = (void*)(uintptr_t)out[k ? 1 : to];
        }
        z.set_chunkInfo(r[0].start, r[0].end);
        z2.set_chunkInfo(r[0].start, r[0].end);
        std::string err;
        const uint8_t bad = gpuReadZarr(r, cOrder, nullptr, threads, err, false, lent);
        return bad && err.empty() ? "failed without a word" : bad ? err : "";
    }
    catch(const std::string &e){ return "thrown: "+e; }
    catch(const std::exception &e){ return std::string("thrown: ")+e.what(); }
}
bool right(const uint64_t n = N, const int to = 0){
    const uint16_t* const o = (const uint16_t*)(uintptr_t)out[to];
    for(uint64_t k = 0; k < n; k++) for(uint64_t j = 0; j < n; j++) if(std::memcmp(o+n*(j+n*k), &values[N*(j+N*k)], 2*n)) return false;
    return true;
}
// A read into cleared memory: "" where its values are right
std::string whole(const std::string &path, const uint64_t n = N, const int to = 0, GpuZarrScratch* const lent = nullptr){
    std::memset((void*)(uintptr_t)out[to], 0x5B, 2*n*n*n);
    if(twice) std::memset((void*)(uintptr_t)out[1], 0x5B, 2*n*n*n);
    const std::string e = read(path, n, to, lent);
    return !e.empty() ? e : right(n, to) && (!twice || right(n, 1)) ? "" : "OTHER VALUES";
}
StandinState state(){ StandinState s; standinState(&s, 1); return s; }
// (nothing done that the driver refuses or does not allow, and nothing of the room left once the buffers are given back)
// (one buffer stays, by which the library knows the context again)
void clean(const std::string &what){
    gpuReleaseBuffers();
    const StandinState s = state();
    check(!s.bad && !standinRoomLeft() && s.libBuffers <= 1, what+": all given back ("+std::to_string(standinRoomLeft())+" parts of room, "+std::to_string(s.libBuffers)+" buffers left"+(s.bad ? std::string("; ")+standinBadWhat() : "")+")");
}
void start(){
    cuCtxSetCurrent((void*)(uintptr_t)0xC0);
    standinProgram(1);
    standinFree(size_t(16) << 30);
    for(Ptr &o : out){ cuMemAlloc_v2(&o, 2*N*N*N+4096); standinLend(o, 2*N*N*N+4096); }
    standinProgram(0);
    standinPlace(1);
    standinLag(2);
}
void room(const char* const v){ if(v) setenv("CPPZARR_GPU_ROOM", v, 1); else unsetenv("CPPZARR_GPU_ROOM"); }

// Not made for one read, only once following frames has taken 6 ms by their headers, the threads' work side by side, and nothing asked of the driver before;
// not had for want of memory, asked for again after twice as much
void pays(const std::string &p){
    room(nullptr);
    threads = 4;
    std::string e = whole(p);
    standinPlace(0);
    check(e.empty() && !standinRoomCalls(), "a first read asks for no room: "+std::to_string(standinRoomCalls())+" calls "+e);
    // (memory for the read, whose buffers are there, and not eight times what the least room takes beside the decode buffer)
    standinFree(60*MiB);
    int n = 1, at[3] = {0, 0, 0};
    long most = 0;
    for(int k = 0; k < 3 && e.empty(); k++){
        standinRoomRefuse(0);
        for(; n < 4000 && !standinRoomCalls() && e.empty(); n++) e = read(p);
        at[k] = n;
        most = std::max(most, standinRoomCalls());
    }
    const int first = at[0], second = at[1]-at[0], third = at[2]-at[1];
    // (one call: how much memory a room takes)
    check(e.empty() && first > 3 && second > first && std::abs(second-2*first) <= 2+first/8 && std::abs(third-2*second) <= 2+second/8 && most <= 1 && !standinRoomsMade(),
          "short of memory for it: asked for with read "+std::to_string(first)+", then after "+std::to_string(second)+" and "+std::to_string(third)+" more, "+std::to_string(most)+" call each time "+e);
    standinFree(size_t(16) << 30);
    for(; n < 9000 && !standinRoomsMade() && e.empty(); n++) e = read(p);
    standinPlace(1);
    if(e.empty()) e = whole(p);
    check(e.empty() && standinRoomsMade(), "with memory again it is made: with read "+std::to_string(n)+" "+e);
    for(int i = 0; i < 100 && e.empty(); i++) e = read(p);
    // (the slot of each of the parts in flight)
    if(e.empty()) e = whole(p);
    standinPlace(0);
    check(e.empty() && standinRoomsMade() <= 2, "and stays for the reads after it: "+std::to_string(standinRoomsMade())+" made in 100 more "+e);
    clean("reads of the same");
    // (not had three times: 48 ms from then on)
    int again = 0;
    for(const long made = standinRoomsMade(); again < 4000 && standinRoomsMade() == made && e.empty(); again++) e = read(p);
    check(e.empty() && std::abs(again-8*first) <= 8+first, "after gpuReleaseBuffers it is made again, eight times as long after as at first: "+std::to_string(again)+" reads, "+std::to_string(first)+" "+e);
    clean("and again");
}
std::string boxPath;
std::atomic<int> played{0};                             // (the scenes that a kernel's launch began)
void sizes(const std::string &p){
    boxPath = p;
    room("256");
    std::string e;
    for(const uint64_t n : {(uint64_t)32, (uint64_t)192, (uint64_t)256, (uint64_t)33, (uint64_t)130, (uint64_t)256}){ const std::string w = whole(p, n); if(!w.empty()) e += " "+std::to_string(n)+": "+w; }
    check(e.empty() && standinRoomsMade() > 0, "boxes of every size with "+std::to_string(standinRoomsMade())+" buffers made with room:"+e);
    // (its block of 16 MiB: made with eight times as much free beside the decode buffer, for reads of one part, however little their buffers hold, the read's own,
    // whatever other slots do. With less free one of 4 MiB, from eight times as much on)
    clean("boxes");
    int as = 0, with = 0, boxes = 0;
    played = 0;
    std::string differ;
    for(uint64_t n = 96; n <= N; n += 8){
        setenv("CPPZARR_GPU_PART_MAX_MB", "1024", 1);
        room("0");
        standinFree(size_t(16) << 30);
        e += whole(p, n);
        const size_t holds = state().libBytes;
        gpuReleaseBuffers();
        // (another slot's buffers beside)
        e += whole(p, n);
        room("256");
        // (the whole chunks of the box, with 1 MiB in front of them and behind)
        const size_t side = (n+C-1)/C*C, makes = 2*MiB+2*side*side*side, frees[4] = {31*MiB+makes, 33*MiB+makes, 127*MiB+makes, 129*MiB+makes};
        size_t block[4];
        for(const int k : {0, 1, 2, 3}){
            // (a buffer that has room serves: without any again)
            if(k >= 2){
                gpuReleaseBuffers();
                standinFree(size_t(16) << 30);
                room("0");
                e += whole(p, n);
                room("256");
            }
            standinFree(frees[k]);
            const long before = standinRoomsMade();
            if(k == 3) standinBefore(0, []{ played++; std::thread([]{ cuCtxSetCurrent((void*)(uintptr_t)0xC0); read(boxPath, 96, 2); }).join(); });
            e += whole(p, n);
            block[k] = standinRoomsMade() > before ? standinRoomBlock()/MiB : 0;
        }
        boxes++;
        with += holds < 48*MiB;
        const bool right = !block[0] && block[1] == 4 && block[2] == 4 && block[3] == 16;
        as += right;
        if(!right){
            differ += " "+std::to_string(n)+": "+std::to_string(holds/MiB)+" MiB, blocks of";
            for(const size_t b : block) differ += " "+std::to_string(b);
            differ += " MiB;";
        }
        gpuReleaseBuffers();
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
    }
    check(e.empty() && as == boxes && played == boxes && with > 0 && with < boxes, "made from so much free memory on: "+std::to_string(as)+" of "+std::to_string(boxes)+" boxes, "+std::to_string(with)+" of them with buffers of less than 48 MiB"+differ+" "+e);
    standinFree(size_t(16) << 30);
    room("0");
    const std::string off = whole(p);
    clean("boxes of every size");
    const long had = standinRoomsMade();
    const std::string none = whole(p);
    check(off.empty() && none.empty() && standinRoomsMade() == had, "none made with CPPZARR_GPU_ROOM=0 "+off+none);
    clean("without room");
}
// Two reads at once, of one part each: the second one's buffer gets the least room with as much memory free as the first one's would, although the block for it is there already
std::string beside2;
void second(const std::string &p){
    boxPath = p;
    std::string e;
    const uint64_t n = 128;
    const auto both = [&]{
        beside2 = "NOT READ";
        standinBefore(0, []{ std::thread([]{ cuCtxSetCurrent((void*)(uintptr_t)0xC0); beside2 = read(boxPath, 128, 2); }).join(); });
        e += whole(p, n);
        e += beside2;
    };
    // (nvCOMP is started by a read before them: else the second one waits for its start by the first one, and then reads on the CPU)
    room("0");
    e += whole(p, n);
    both();
    room("256");
    e += whole(p, n);
    const long one = standinRoomsMade();
    long more[2];
    for(const int k : {0, 1}){
        // (its buffers are there: the decode buffer is made anew, with the least room, from the block that is there)
        standinFree((k ? 33 : 31)*MiB+2*MiB+2*n*n*n);
        const long before = standinRoomsMade();
        both();
        more[k] = standinRoomsMade()-before;
    }
    check(e.empty() && right(n, 2) && one == 1 && !more[0] && more[1] == 1, "two reads at once, the first one's buffer with room: the second one's gets none with 31 MiB free beside it ("+std::to_string(more[0])+" made), and room with 33 ("+
          std::to_string(more[1])+") "+e);
    standinFree(size_t(16) << 30);
    clean("two at once");
}
// What following a frame takes by its headers, in ns: 8 a sequence and 1300 a block that has some
uint64_t takes(const std::string &path){
    std::ifstream f(path, std::ios::binary);
    const std::string z((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto at = [&](const size_t i){ return i < z.size() ? (size_t)(unsigned char)z[i] : 0; };
    const size_t tells = at(4) >> 6, single = at(4) >> 5 & 1;
    uint64_t ns = 0;
    for(size_t q = 5+!single+(tells ? (size_t)1 << tells : single); q+3 < z.size();){
        const size_t h = at(q) | at(q+1) << 8 | at(q+2) << 16, n = h >> 3;
        if((h >> 1 & 3) == 2){
            // (the literals' header, 1 to 5 bytes, and the literals, then how many sequences)
            const size_t l = q+3, kind = at(l) & 3, form = at(l) >> 2 & 3;
            const uint64_t v = at(l) | at(l+1) << 8 | at(l+2) << 16 | (uint64_t)at(l+3) << 24 | (uint64_t)at(l+4) << 32;
            const size_t head = kind < 2 ? (form == 1 ? 2 : form == 3 ? 3 : 1) : form < 2 ? 3 : form+2, bits = form < 2 ? 10 : form == 2 ? 14 : 18;
            const size_t c = l+head+(size_t)(kind == 1 ? 1 : kind ? v >> (4+bits) & (((uint64_t)1 << bits)-1) : form == 1 ? v >> 4 & 0xFFF : form == 3 ? v >> 4 & 0xFFFFF : v >> 3 & 31);
            const size_t some = at(c) < 128 ? at(c) : at(c) < 255 ? ((at(c)-128) << 8)+at(c+1) : at(c+1)+(at(c+2) << 8)+0x7F00;
            if(some) ns += 8*some+1300;
        }
        q += 3+((h >> 1 & 3) == 1 ? 1 : n);
        if(h & 1) break;
    }
    return ns;
}
// Small reads, whose buffers hold less than three times the room's memory: it is made once following frames has taken 6 ms by
// their headers, once for all sizes up to the largest; with less free asked for again after twice as much
void small(const std::string &p){
    room(nullptr);
    const uint64_t n = 64;
    std::string e = whole(p, n);
    standinPlace(0);
    const long before = standinRoomCalls();
    standinFree(30*MiB);
    int at[3] = {1, 0, 0};
    long most = 0;
    for(int k = 0; k < 2; k++){
        standinRoomRefuse(0);
        for(; at[k] < 9000 && !standinRoomCalls() && e.empty(); at[k]++) e = read(p, n);
        most = std::max(most, standinRoomCalls());
    }
    const long none = standinRoomsMade();
    standinFree(136*MiB);
    for(; at[2] < 20000 && !standinRoomsMade() && e.empty(); at[2]++) e = read(p, n);
    standinPlace(1);
    const size_t holds = state().libBytes;
    for(int i = 0; i < 100 && e.empty(); i++) e = i%10 ? read(p, n) : whole(p, n);
    // (the box is one chunk)
    const uint64_t ns = takes(p+"/0.0.0");
    const int asks = ns ? (int)(6000000/ns)+1 : 0;
    check(e.empty() && !before && at[0] > 3 && std::abs(at[0]-asks) <= 1 && std::abs(at[1]-2*at[0]) <= 2+at[0]/8 && std::abs(at[2]-4*at[0]) <= 2+at[0]/4 && most <= 1 && !none && standinRoomsMade() == 1 && standinRoomBlock() == 16*MiB && holds < 64*MiB,
          "small reads: with 30 MiB free asked for with read "+std::to_string(at[0])+", 6 ms of following with read "+std::to_string(asks)+", and after "+std::to_string(at[1])+" more, made with 136 after "+std::to_string(at[2])+", "+std::to_string(standinRoomsMade())+" in all, "+
          std::to_string(holds/MiB)+" MiB held "+e);
    clean("small reads");
    standinFree(size_t(16) << 30);
    // (each larger than the one before: right values, with room each time)
    room("1024");
    for(const uint64_t k : {(uint64_t)32, (uint64_t)33, (uint64_t)64, (uint64_t)65, (uint64_t)96, (uint64_t)128, (uint64_t)40}){ const std::string w = whole(p, k); if(!w.empty()) e += " "+std::to_string(k)+": "+w; }
    check(e.empty() && standinRoomsMade() > 1, "small boxes, each larger than the last: "+std::to_string(standinRoomsMade()-1)+" made"+e);
    clean("small boxes");
}
// Reads of several parts, two in flight, each in a slot of its own. Their buffers there: the room asked for with four times its block and three times a part's four buffers
// free; with less the least one, for one slot or for both, by eight times its block and the new decode buffer. The two slots' are as large as each other
size_t filesOf(const std::string &path){
    size_t n = 0;
    for(const auto &f : std::filesystem::directory_iterator(path)) n += std::filesystem::file_size(f.path());
    return n;
}
void several(const std::string &p, const std::string &large){
    const auto parts = [](const std::string &least, const std::string &most){ setenv("CPPZARR_GPU_PART_MB", least.c_str(), 1); setenv("CPPZARR_GPU_PART_MAX_MB", most.c_str(), 1); };
    parts("4", "16");
    std::string e;
    // (nothing there but what `before` leaves, made with plenty of memory and no room)
    const auto fresh = [&](const std::function<std::string()> &before){
        gpuReleaseBuffers();
        standinFree(size_t(16) << 30);
        room("0");
        if(before) e += before();
        room("256");
    };
    const auto list = [](){ char l[4000]; standinList(l, sizeof l); return std::string(l); };
    fresh([&]{ return whole(p); });
    // (the two slots' buffers of more than 1 MiB, each kind's two beside each other by size: stored bytes, decoded ones, nvCOMP's; a slot has less than 2 MiB in smaller ones)
    const std::string both = list();
    const auto sizes = [](const std::string &l){
        std::vector<size_t> v;
        for(const char* c = l.c_str(); *c; c += *c == '+') v.push_back(std::strtoull(c, const_cast<char**>(&c), 10));
        return v;
    };
    const std::vector<size_t> kib = sizes(both);
    size_t holds = 0;
    bool alike = kib.size() == 6;
    for(size_t i = 0; i+1 < kib.size(); i += 2){ holds += kib[i]; alike = alike && kib[i] == kib[i+1]; }
    holds = holds*1024/MiB;
    // (a new decode buffer, in whole pages of 2 MiB)
    const size_t dec = alike ? (kib[2]+2047)/2048*2 : 0;
    const struct { size_t free; long made; size_t block; } of[] = {{29+dec, 0, 0}, {33+dec, 1, 4}, {33+2*dec, 1, 4}, {37+2*dec, 2, 4}, {64+3*holds-4, 2, 4}, {64+3*(holds+2)+4, 2, 16}};
    bool as = true, stays = true;
    std::string said;
    for(const auto &o : of){
        fresh([&]{ return whole(p); });
        standinFree(o.free*MiB);
        const long before = standinRoomsMade();
        e += whole(p);
        const long made = standinRoomsMade()-before;
        const size_t block = standinRoomBlock()/MiB;
        as = as && made == o.made && block == o.block;
        said += " "+std::to_string(made)+" of "+std::to_string(block)+" MiB with "+std::to_string(o.free)+" free,";
        if(o.made < 2) continue;
        // (with much memory after it: nothing is asked for again)
        standinFree(size_t(16) << 30);
        standinRoomRefuse(0);
        e += whole(p);
        stays = stays && !standinRoomCalls() && standinRoomsMade()-before == made;
    }
    check(e.empty() && alike && 37+2*dec < 64+3*holds-4 && as, "several parts, buffers of "+std::to_string(holds)+" MiB each, "+std::to_string(dec)+" of them decoded blocks:"+said+" ("+both+" KiB) "+e);
    check(e.empty() && stays, "and kept, with nothing asked for, once there is much memory "+e);
    // (three parts: the third goes into the first one's slot, while that one is in flight as the second is made, and that slot's buffers served such a part before)
    parts("9", "16");
    fresh([&]{ return whole(p); });
    const std::vector<size_t> three = sizes(list());
    const size_t pages = three.size() == 6 ? (three[3]+2047)/2048*2 : 0;
    standinFree((37+2*pages)*MiB);
    long was = standinRoomsMade();
    state();
    e += whole(p);
    const long times3 = state().counts[4], made3 = standinRoomsMade()-was;
    check(e.empty() && pages && times3 == 3 && made3 == 2, "three parts, "+std::to_string(37+2*pages)+" MiB free: "+std::to_string(made3)+" made in "+std::to_string(times3)+" decompressions "+e);
    parts("4", "16");
    // (both slots get their buffers with as little memory free as without room: with nothing there, and with the first slot's there for a larger part. slots: how many
    // there are of each slot's three of more than 1 MiB, with room or without. With CPPZARR_TEST_LONG=1 from 10 MiB on, else where the second slot's just fit and where there is room beside them)
    int cases = 0, same = 0, one = 0, roomed = 0;
    std::string differ;
    const bool all = std::getenv("CPPZARR_TEST_LONG") != nullptr;
    for(const bool larger : {false, true}) for(size_t mib = all ? 10 : larger ? 3*holds/2 : 3*holds+6; mib < (all || !larger ? 5*holds : 3*holds); mib += all ? 3 : larger ? 5 : mib < 7*holds/2 ? 1 : 8){
        long slots[2], given[2];
        for(const int k : {0, 1}){
            fresh(larger ? std::function<std::string()>([&]{ parts("1024", "1024"); const std::string w = whole(p); parts("4", "16"); return w; }) : nullptr);
            if(!k) room("0");
            standinFree(mib*MiB);
            state();
            e += whole(p);
            const std::string l = list();
            given[k] = state().counts[4];
            slots[k] = l.empty() ? 0 : 1+(long)std::count(l.begin(), l.end(), '+');
            if(k) roomed += standinRoomsMade() > standinRoomsGone();
        }
        const bool is = slots[0] == slots[1] && given[0] == given[1];
        cases++;
        same += is;
        one += slots[0] < 6;
        if(!is && differ.size() < 2000) differ += "\n        "+std::to_string(mib)+" MiB"+(larger ? ", one there" : "")+": "+std::to_string(slots[0])+" and "+std::to_string(slots[1])+" buffers, decompressions "+std::to_string(given[0])+" and "+std::to_string(given[1])+";";
    }
    check(e.empty() && same == cases && one > cases/10 && one < cases*9/10 && roomed > cases/5, "the two slots' buffers made, by so much memory free: "+std::to_string(same)+" of "+std::to_string(cases)+" as without room, "+std::to_string(one)+
          " of them in one slot, "+std::to_string(roomed)+" with room"+differ+" "+e);
    // (two arrays in a read, one part with chunks of both, whose needs do not tell the next one's: only that one's buffer gets the least room, being the last.
    // Of one kind: both)
    long mixed[2];
    for(const int k : {0, 1}){
        also = k ? p : large;
        twice = true;
        parts(std::to_string((filesOf(p)+filesOf(also)/2)/1000000), "1024");
        fresh([&]{ return whole(p); });
        standinFree(150*MiB);
        was = standinRoomsMade();
        e += whole(p);
        mixed[k] = standinRoomsMade()-was;
        as = standinRoomBlock() == 4*MiB;
        if(!as) e += " a block of "+std::to_string(standinRoomBlock()/MiB)+" MiB";
        twice = false;
        also.clear();
    }
    check(e.empty() && mixed[0] == 1 && mixed[1] == 2, "arrays of two kinds in a read: "+std::to_string(mixed[0])+" made, of one kind "+std::to_string(mixed[1])+" "+e);
    unsetenv("CPPZARR_GPU_PART_MB");
    unsetenv("CPPZARR_GPU_PART_MAX_MB");
    standinFree(size_t(16) << 30);
    clean("several parts");
}
// Reads in lent memory, which never has room, do not count towards the room of the library's own buffers: it is asked for with the same own read after
// 200 of them as without
void besideLent(const std::string &p, const uint64_t n){
    room(nullptr);
    threads = 4;
    standinPlace(0);
    Ptr block = 0;
    standinProgram(1);
    cuMemAlloc_v2(&block, 256*MiB);
    standinProgram(0);
    standinLend(block, 256*MiB);
    int own[2] = {0, 0}, used = 0;
    std::string e;
    for(const int k : {0, 1}){
        gpuReleaseBuffers();
        for(int i = 0; k && i < 200 && e.empty(); i++){
            GpuZarrScratch s;
            s.base = (void*)(uintptr_t)block;
            s.bytes = 256*MiB;
            s.keep = true;
            e = read(p, n, 0, &s);
            used += s.used > 0;
        }
        const long was = standinRoomCalls();
        for(; own[k] < 4000 && standinRoomCalls() == was && e.empty(); own[k]++) e = read(p, n);
    }
    check(e.empty() && used == 200 && own[0] > 3 && own[1] == own[0], "a box of "+std::to_string(n)+": room asked for with own read "+std::to_string(own[0])+", and after "+std::to_string(used)+" reads in lent memory with own read "+
          std::to_string(own[1])+" "+e);
    clean("reads in lent memory before");
}
// With less memory free than eight times a block of 16 MiB, and at least that of one of 4 MiB: room as long as the frames ask for, up to 512 MiB, once, also where some frames' headers
// allow more, which are followed as before. For that the longer one is asked for ever more seldom, and made once there is memory for it
void less(const std::string &p){
    room(nullptr);
    const uint64_t n = 128;
    std::string e = whole(p, n);
    standinFree(90*MiB);
    int at[4] = {1, 0, 0, 0};
    for(; at[0] < 9000 && !standinRoomsMade() && e.empty(); at[0]++) e = read(p, n);
    const size_t first = standinRoomBlock(), left = state().free;
    // (the box is 8 chunks: the four with a run are followed, and some of the others until there is room, then those four alone: 6 ms again and then 12)
    double ns = 0, still = 0;
    for(const char* const i : {"0", "1"}) for(const char* const j : {"0", "1"}) for(const char* const k : {"0", "1"}){
        const uint64_t one = takes(p+"/"+i+"."+j+"."+k);
        ns += (double)one;
        if(*k == '1') still += (double)one;
    }
    for(int k = 1; k < 3; k++){
        standinRoomRefuse(0);
        for(; at[k] < 9000 && !standinRoomCalls() && e.empty(); at[k]++) e = read(p, n);
    }
    for(int i = 0; i < 10*at[0] && e.empty(); i++) e = i%10 ? read(p, n) : whole(p, n);
    const long made = standinRoomsMade(), gone = standinRoomsGone();
    // (a larger box, with the block that is there, and memory for its buffers)
    standinFree(140*MiB);
    e += whole(p, 160);
    const long grown = standinRoomsMade();
    const size_t larger = standinRoomBlock();
    standinFree(size_t(16) << 30);
    for(; at[3] < 9000 && standinRoomsMade() == grown && e.empty(); at[3]++) e = read(p, n);
    const size_t last = standinRoomBlock();
    standinRoomRefuse(0);
    for(int i = 0; i < 100 && e.empty(); i++) e = i%10 ? read(p, n) : whole(p, n);
    const bool marks = at[0] >= 6000000/ns && at[1] > at[0]+3 && std::abs(at[1]-6000000/still) <= 2 && std::abs(at[2]-2*at[1]) <= 2;
    check(e.empty() && marks && made == 1 && !gone && first == 4*MiB && left >= 84*MiB, "90 MiB free: made with read "+std::to_string(at[0])+" ("+std::to_string(ns/1e6)+" ms at most each), a block of "+std::to_string(first/MiB)+" MiB, "+
          std::to_string(left/MiB)+" free after it; the longer one asked for after "+std::to_string(at[1])+" and "+std::to_string(at[2])+" more ("+std::to_string(still/1e6)+" ms each), "+std::to_string(made)+" made and "+std::to_string(gone)+" let go in all "+e);
    check(e.empty() && grown == made+1 && larger == 4*MiB, "a larger box: "+std::to_string(grown-made)+" made more, a block of "+std::to_string(larger/MiB)+" MiB "+e);
    check(e.empty() && last == 16*MiB && standinRoomsMade() == grown+1 && !standinRoomCalls(), "with memory again: after "+std::to_string(at[3])+" more reads a block of "+std::to_string(last/MiB)+" MiB, "+
          std::to_string(standinRoomsMade()-grown)+" made, "+std::to_string(standinRoomCalls())+" calls in 100 reads more "+e);
    clean("the least room");
}
// How long the least room is: as often its block as the frames ask for, 32 times, 64 or 128, and nothing is asked for after it. (The values are not looked at here)
void pieces(const std::string &some, const std::string &both, const std::string &far){
    room(nullptr);
    struct { const std::string &p; uint64_t n; long times; } of[] = {{some, 128, 32}, {both, 64, 64}, {far, 128, 128}};
    std::string e, said;
    bool as = true;
    for(const auto &o : of){
        standinFree(size_t(16) << 30);
        e += read(o.p, o.n);
        standinFree(90*MiB);
        const long before = standinRoomsMade();
        for(int i = 0; i < 9000 && standinRoomsMade() == before && e.empty(); i++) e = read(o.p, o.n);
        // (the block, its buffer, the place of both and what lies in it: the buffer, the block once in front and so often behind)
        const long parts = standinRoomLeft();
        const size_t block = standinRoomBlock();
        standinRoomRefuse(0);
        for(int i = 0; i < 100 && e.empty(); i++) e = read(o.p, o.n);
        as = as && block == 4*MiB && parts > o.times && parts < o.times+8 && !standinRoomCalls() && standinRoomsMade() == before+1;
        said += " "+std::to_string(parts)+" parts for "+std::to_string(o.times)+" times "+std::to_string(block/MiB)+" MiB, "+std::to_string(standinRoomCalls())+" calls after it;";
        gpuReleaseBuffers();
    }
    check(e.empty() && as, "90 MiB free, frames that ask for up to 128, 256 and 512 MiB:"+said+" "+e);
    standinFree(size_t(16) << 30);
    clean("rooms of three lengths");
}
// Frames whose headers all allow more than the least room: that is not made for them
void none(const std::string &p){
    room(nullptr);
    const uint64_t n = 128;
    std::string e = whole(p, n);
    standinFree(60*MiB);
    for(int i = 0; i < 400 && e.empty(); i++) e = read(p, n);
    const long little = standinRoomsMade();
    standinFree(size_t(16) << 30);
    int at = 0;
    for(; at < 9000 && !standinRoomsMade() && e.empty(); at++) e = read(p, n);
    check(e.empty() && !little && standinRoomsMade() == 1 && standinRoomBlock() == 16*MiB, "headers that allow more than the least room: "+std::to_string(little)+" made in 400 reads with 60 MiB free, with memory again a block of "+
          std::to_string(standinRoomBlock()/MiB)+" MiB after "+std::to_string(at)+" more "+e);
    clean("more than the least room");
}
// A read that makes the least room: its buffers there, and so much free beside its new decode buffer (bytes) that only that is allowed
std::string little(const std::function<std::string()> &reads, const size_t bytes, size_t &held){
    room("0");
    std::string e = reads();
    const size_t before = 16*1024*MiB-state().free;
    room("256");
    standinFree(bytes+34*MiB);
    e += reads();
    held = before+bytes+34*MiB-state().free;
    return e;
}
// Reads short of GPU memory after one that had plenty, whose buffers they find: as without room, the next one too with no more memory free than that
// left. How: 0 without room, 1 with it, 2 with it and streams that say for a moment after their work's end that it goes on, 3 and 4 as 1 and 2 with the least room
struct Short { std::string err; uint64_t placed[2]; long given[2]; bool made = false, kept = false; std::string bad; };
Short shortOnce(const std::string &p, const size_t mib, const int how, const bool several, const uint64_t n = N){
    Short r;
    room(how ? "256" : "0");
    // (several parts: they take turns in two slots)
    if(several){ setenv("CPPZARR_GPU_PART_MB", "8", 1); setenv("CPPZARR_GPU_PART_MAX_MB", "32", 1); }
    standinFree(size_t(16) << 30);
    // (the device's memory beside the program's, whatever of it the library holds)
    size_t held = 0;
    if(how < 3) r.err = whole(p, n);
    else r.err = little([&]{ return whole(p, n); }, 2*MiB+2*n*n*n, held);
    if(how < 3) held = 16*1024*MiB-state().free;
    r.made = standinRoomBlock() == (how < 3 ? 16 : 4)*MiB;
    standinFree(mib*MiB > held ? mib*MiB-held : 0);
    for(const int k : {0, 1}){
        const uint64_t from = standinPlaced();
        if(how == 2 || how == 4) standinLinger(10);
        r.err += whole(p, n);
        standinLinger(0);
        const StandinState s = state();
        r.placed[k] = standinPlaced()-from;
        r.given[k] = s.counts[4];
        if(s.bad) r.bad = standinBadWhat();
        // (what is free now goes to another program)
        if(!k){ r.kept = r.made && s.counts[1] && standinRoomLeft(); standinFree(0); }
    }
    gpuReleaseBuffers();
    state();
    unsetenv("CPPZARR_GPU_PART_MB");
    unsetenv("CPPZARR_GPU_PART_MAX_MB");
    return r;
}
void shortOf(const std::string &p, const bool several, const uint64_t n = N){
    int same = 0, cases = 0, onCpu = 0;
    std::string differ;
    for(size_t mib = 2; mib <= 1200; mib += n < N && mib < 48 ? 1 : mib < 32 ? 5 : mib < 256 ? 21 : 236){
        const Short was = shortOnce(p, mib, 0, several, n);
        onCpu += was.placed[0] > 0;
        for(int how = 1; how <= 4; how++){
            const Short r = shortOnce(p, mib, how, several, n);
            const bool as = r.err == was.err && r.err.empty() && r.made && !r.kept && r.bad.empty() && !std::memcmp(r.placed, was.placed, sizeof r.placed) && !std::memcmp(r.given, was.given, sizeof r.given);
            cases++;
            same += as;
            if(as || differ.size() > 3000) continue;
            differ += "\n        "+std::to_string(mib)+" MiB, "+std::to_string(how)+":";
            for(const int k : {0, 1}) differ += " from the host "+std::to_string(was.placed[k])+" and "+std::to_string(r.placed[k])+", decompressions "+std::to_string(was.given[k])+" and "+std::to_string(r.given[k])+";";
            differ += (r.made ? "" : " NO ROOM BEFORE")+std::string(r.kept ? " ROOM KEPT " : " ")+was.err+" | "+r.err+" "+r.bad;
        }
    }
    check(same == cases, std::string("short of GPU memory, ")+(n < N ? "small reads" : several ? "several parts" : "one part")+": "+std::to_string(same)+" of "+std::to_string(cases)+" as without the room ("+std::to_string(onCpu)+" sizes on the CPU)"+differ);
    standinFree(size_t(16) << 30);
    clean("short of GPU memory");
}
// A read of half as much, which had plenty, and then the whole one, whose buffers must be made: with so much memory in all (the room's own too), as with as much
// without room. No room is kept where the part does not go whole. (less: the first read alone holds more)
struct After { std::string err; uint64_t placed; long given; bool made, kept, less; size_t held; };
// (dense: another array read first, as much of it, which takes fewer stored bytes: its decode buffer is large enough. none: the whole one by a caller that lends memory and says that
// no allocator has any cached)
After afterHalf(const std::string &p, const size_t mib, const int how, const std::string &dense, const bool none = false){
    After r;
    room(how ? "256" : "0");
    standinFree(size_t(16) << 30);
    twice = !dense.empty();
    const auto first = [&]{ return twice ? read(dense) : whole(p); };
    size_t held = 0;
    if(how < 3) r.err = first();
    else r.err = little(first, 2*MiB+(twice ? 4 : 2)*N*N*N, held);
    if(how < 3) held = 16*1024*MiB-state().free;
    twice = false;
    r.made = standinRoomBlock() == (how < 3 ? 16 : 4)*MiB;
    r.less = mib*MiB < held;
    standinFree(r.less ? 0 : mib*MiB-held);
    if(how == 2 || how == 4) standinLinger(10);
    GpuZarrScratch scratch;
    scratch.nothingCached = true;
    const uint64_t from = standinPlaced();
    twice = true;
    r.err += whole(p, N, 0, none ? &scratch : nullptr);
    twice = false;
    standinLinger(0);
    const StandinState s = state();
    r.placed = standinPlaced()-from;
    r.given = s.counts[4];
    r.held = s.libBytes;
    if(s.bad) r.err += standinBadWhat();
    r.kept = standinRoomLeft() > 0;
    gpuReleaseBuffers();
    return r;
}
void shortAfter(const std::string &p, const std::string &dense = ""){
    setenv("CPPZARR_GPU_PART_MAX_MB", "1024", 1);
    int same = 0, cases = 0, parts = 0, gone = 0;
    bool until = false;
    std::string differ;
    const long plenty = afterHalf(p, 4096, 0, dense).given;
    // (from where the part has room whole, over as much as the room takes, down to what the first read holds)
    bool less = false;
    for(size_t mib = dense.empty() ? 225 : 345; mib >= 60 && !less; mib -= 3){
        const After was = afterHalf(p, mib, 0, dense);
        for(const int how : {1, 2, 3, 4}){
            const After r = afterHalf(p, mib, how, dense);
            if((less = r.less)) break;
            const bool inParts = was.given != plenty || was.placed, as = r.err.empty() && was.err.empty() && r.made && !(inParts && r.kept) && r.placed == was.placed && r.given == was.given;
            // (from the largest size on that leaves no room, how many hold as much after it as without the room. Not where the streams say for a
            // moment that their work goes on: how long the library looks at them is a matter of time)
            if(how == 1){
                until = until || (!r.kept && r.held != was.held);
                gone += !r.kept && !until;
            }
            cases++;
            parts += inParts;
            same += as;
            if(as || differ.size() > 3000) continue;
            differ += "\n        "+std::to_string(mib)+" MiB, "+std::to_string(how)+": from the host "+std::to_string(was.placed)+" and "+std::to_string(r.placed)+", decompressions "+std::to_string(was.given)+" and "+
                      std::to_string(r.given)+(r.made ? "" : " NO ROOM BEFORE")+(inParts && r.kept ? " ROOM KEPT " : " ")+std::to_string(was.held/MiB)+" and "+std::to_string(r.held/MiB)+" MiB held after "+was.err+" | "+r.err;
        }
    }
    unsetenv("CPPZARR_GPU_PART_MAX_MB");
    // (after fewer stored bytes the part goes whole, in rounds just below the memory that it needs with the room: that goes then, and a buffer without it is held in its place)
    check(same == cases && (dense.empty() ? parts > 5 && parts < cases-10 : gone > 3), std::string("short of GPU memory after a read of ")+(dense.empty() ? "half as much: " : "fewer stored bytes: ")+std::to_string(same)+" of "+std::to_string(cases)+" as without the room ("+std::to_string(parts)+" of them not whole, held as without it after "+std::to_string(gone)+")"+differ);
    standinFree(size_t(16) << 30);
    clean("short after half as much");
}
// The same by a caller that lends memory and says that no allocator has any cached: such a read, where it is short, gives the slots' buffers back at its end, the room with them
void shortNone(const std::string &p){
    setenv("CPPZARR_GPU_PART_MAX_MB", "1024", 1);
    int same = 0, cases = 0, parts = 0, fails = 0;
    size_t most = 0;
    std::string differ;
    const long plenty = afterHalf(p, 4096, 0, "", true).given;
    const auto shortOf = [](const std::string &e){ return e.find("Not enough GPU memory") != std::string::npos && e.find("OTHER VALUES") == std::string::npos; };
    bool less = false;
    for(size_t mib = 225; mib >= 60 && !less; mib -= 2){
        const After was = afterHalf(p, mib, 0, "", true);
        for(const int how : {1, 3}){
            const After r = afterHalf(p, mib, how, "", true);
            if((less = r.less)) break;
            const bool fail = !was.err.empty(), inParts = fail || was.given != plenty || was.placed;
            const bool as = (fail ? shortOf(was.err) && shortOf(r.err) : r.err.empty()) && r.made && !(inParts && r.kept) && r.placed == was.placed && r.given == was.given && (!inParts || r.held == was.held) &&
                            (!inParts || fail || r.held < MiB);
            cases++;
            parts += inParts;
            fails += fail;
            if(inParts) most = std::max(most, r.held);
            same += as;
            if(!as) differ += "\n        "+std::to_string(mib)+" MiB, "+std::to_string(how)+": from the host "+std::to_string(was.placed)+" and "+std::to_string(r.placed)+", decompressions "+std::to_string(was.given)+" and "+std::to_string(r.given)+
                              (r.made ? "" : " NO ROOM BEFORE")+(inParts && r.kept ? " ROOM KEPT " : " ")+std::to_string(was.held)+" and "+std::to_string(r.held)+" bytes held after "+was.err+" | "+r.err;
        }
    }
    unsetenv("CPPZARR_GPU_PART_MAX_MB");
    check(same == cases && parts-fails > 5 && parts < cases, "short of GPU memory after a read of half as much, with nobody to lend any: "+std::to_string(same)+" of "+std::to_string(cases)+" as without the room ("+std::to_string(parts)+" of them not whole, "+std::to_string(fails)+" fail; at most "+std::to_string(most)+" bytes held after those)"+differ);
    standinFree(size_t(16) << 30);
    clean("short with nobody to lend any");
}
// Programs that are short of memory at every read, or now and then: how often the room is made and let go.
// How many reads of so large a box take 6 ms by their headers
int reads6(const std::string &p, const uint64_t n, std::string &e){
    const long made = standinRoomsMade();
    int k = 0;
    for(; k < 4000 && standinRoomsMade() == made && e.empty(); k++) e = read(p, n);
    gpuReleaseBuffers();
    return k;
}
// (as many as the marks allow that double each time, from 6 ms on, and the one before)
long allowed(const double ms){ long k = 1; for(double mark = 6, sum = 6; sum <= ms; k++){ mark = std::min(2*mark, 384.); sum += mark; } return k; }
void often(const std::string &p){
    std::string e;
    room(nullptr);
    standinPlace(0);
    threads = 4;
    const double each = 6./reads6(p, N, e), less = 6./reads6(p, 192, e);
    // (the time that passes: 27 frames shared by the read's threads, of which the others come 0.75 ms after the first: more than 3 ms and at most 6 with one, 1.1 to 1.5 with 8)
    {
        int n[2] = {0, 0};
        for(const int k : {0, 1}){ standinReset(); threads = k ? 8 : 1; n[k] = reads6(p, 192, e); }
        threads = 4;
        standinReset();
        check(e.empty() && n[0] == 2 && n[1] >= 5 && n[1] <= 6, "6 ms by the headers with 1 and 8 threads: "+std::to_string(n[0])+" and "+std::to_string(n[1])+" reads "+e);
    }
    // (one frame a read takes as long with many threads as with one)
    {
        int n[3] = {0, 0, 0};
        for(const int k : {0, 1, 2}){ standinReset(); threads = k == 2 ? 16 : k ? 4 : 1; n[k] = reads6(p, 2*C, e); }
        threads = 4;
        standinReset();
        check(e.empty() && n[0] > 8 && n[1] == n[0] && n[2] == n[0], "6 ms by the headers, one frame a read, with 1, 4 and 16 threads: "+std::to_string(n[0])+", "+std::to_string(n[1])+" and "+std::to_string(n[2])+" reads "+e);
    }
    // (the memory stays as it is: reads of one part and of several)
    long most = 0, mostGone = 0, over = 0;
    for(const bool several : {false, true}) for(size_t mib = 8; mib <= 2048; mib *= 2){
        if(several){ setenv("CPPZARR_GPU_PART_MB", "4", 1); setenv("CPPZARR_GPU_PART_MAX_MB", "16", 1); }
        standinReset();
        standinFree(mib*MiB);
        const long made = standinRoomsMade(), gone = standinRoomsGone();
        for(int i = 0; i < 40 && e.empty(); i++) e = read(p);
        most = std::max(most, standinRoomsMade()-made);
        over += standinRoomsMade()-made > allowed(40*each)+1;
        mostGone = std::max(mostGone, standinRoomsGone()-gone);
        gpuReleaseBuffers();
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
    }
    check(e.empty() && !over, "40 reads with the same memory free each time, 8 MiB to 2 GiB, "+std::to_string(each)+" ms each by their headers: at most "+std::to_string(most)+" made and "+
          std::to_string(mostGone)+" let go "+e);
    // (another program takes all of it now and then, before a read that needs larger buffers, and gives it back: 40 times 3 ms of reads by their headers,
    // and that read behind each `every`-th)
    const int some = std::max(1, (int)(3/less+0.5));
    for(const int every : {0, 5, 2, 1}){
        // (the marks begin anew with the context)
        standinReset();
        double ms = 0;
        const long before = standinRoomsMade(), went = standinRoomsGone();
        std::string at;
        for(int i = 0; i < 40 && e.empty(); i++){
            standinFree(size_t(16) << 30);
            const long had = standinRoomsMade();
            for(int k = 0; k < some && e.empty(); k++) e = read(p, 192);
            if(standinRoomsMade() != had) at += (at.empty() ? "" : ", ")+std::to_string(i);
            ms += some*less;
            if(!every || i%every != every-1) continue;
            standinFree(0);
            if(e.empty()) e = read(p);
            ms += each;
        }
        const long made = standinRoomsMade()-before, gone = standinRoomsGone()-went, least = every ? 3 : 1, top = every ? allowed(ms) : 1;
        check(e.empty() && made >= least && made <= top && gone >= made-1, "40 times "+std::to_string(some)+" reads, "+std::to_string(ms)+" ms by their headers, "+
              (every ? "one short of memory after every "+std::to_string(every) : "none short of memory")+": "+std::to_string(made)+" made (at "+at+") and "+std::to_string(gone)+" let go, "+std::to_string(top)+" allowed "+e);
    }
    standinFree(size_t(16) << 30);
    standinReset();
    clean("short again and again");
}
// A program that gives the buffers back after each read is not short of memory: made anew with each 6 ms of following, never after longer
void released(const std::string &p){
    room(nullptr);
    threads = 4;
    standinPlace(0);
    std::string e;
    int first = 0, n = 0;
    for(; first < 4000 && !standinRoomsMade() && e.empty(); first++){ e = read(p); gpuReleaseBuffers(); }
    for(; n < 9*first && e.empty(); n++){ e = read(p); gpuReleaseBuffers(); }
    const long made = standinRoomsMade(), gone = standinRoomsGone();
    check(e.empty() && made >= 9 && made <= 11 && gone == made, "gpuReleaseBuffers after each of "+std::to_string(first+n)+" reads, "+std::to_string(first)+" of them for 6 ms: "+std::to_string(made)+" made, "+
          std::to_string(gone)+" let go "+e);
    clean("released after each read");
}
// The first buffer with room is checked, once a process, with no lock held: other reads go on beside it, without room, and gpuReleaseBuffers too. Where the check fails, or
// its work has not ended within nine tenths of the read's own time limit, the read goes on without room, and so do those after it. (how: standinCheck's; limit: CPPZARR_GPU_TIMEOUT; before: so many ms of
// work the program queued before the read, from whose end on the limit counts)
std::thread beside3;
std::string beside3Said;
std::atomic<bool> beside3Done{false}, beside3Late{false};
void checkedOnce(const std::string &p, const int how, const char* const limit, const int before = 0){
    room("256");
    boxPath = p;
    beside3Said = "NOT READ";
    standinCheck(how, how > 1 ? nullptr : (void (*)())[]{
        beside3 = std::thread([]{
            cuCtxSetCurrent((void*)(uintptr_t)0xC0);
            beside3Said = read(boxPath, 96, 2);
            gpuReleaseBuffers();
            beside3Said += read(boxPath, 100, 2);
            beside3Done = true;
        });
        for(int i = 0; i < 3000 && !beside3Done; i++) usleep(1000);
        beside3Late = !beside3Done;
    });
    if(limit) setenv("CPPZARR_GPU_TIMEOUT", limit, 1);
    if(before) standinBusy(before);
    const auto t0 = std::chrono::steady_clock::now();
    std::string e = whole(p);
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    unsetenv("CPPZARR_GPU_TIMEOUT");
    if(beside3.joinable()) beside3.join();
    const bool other = how > 1 || (beside3Said.empty() && !beside3Late && right(100, 2));
    const long made = standinRoomsMade(), gone = standinRoomsGone(), left = standinRoomLeft(), checks = standinChecks();
    // (more buffers: two parts take turns)
    for(int i = 0; i < 3 && e.empty(); i++){
        setenv("CPPZARR_GPU_PART_MB", "8", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "16", 1);
        e = whole(p);
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
        if(e.empty()) e = whole(p);
    }
    const long more = standinRoomsMade()-made;
    gpuReleaseBuffers();
    const StandinState s = state();
    const long stays = standinRoomLeft();
    const double most = limit ? std::atof(limit) : 30;
    const bool ends = how != 1 && (how < 2 || !most || how < before+900*most);
    // (the last: its work has ended before all is given back)
    const bool ok = ends ? more > 0 && !gone && !stays : !more && gone == (how == 1) && !stays && (how == 1 || left);
    check(e.empty() && other && !s.bad && made == 1 && checks == 1 && standinChecks() == 1 && ok && (how < 2 || (took >= (ends ? how/1000. : 0.9*most) && took < 2+how/1000.)),
          std::string(!how ? "the first buffer with room is the one that is checked" : how == 1 ? "a check that fails" : "a check that takes "+std::to_string(how)+" ms, with "+(!limit ? "the read's own limit" : most ? "a limit of "+std::string(limit)+" s" : "no limit")+(before ? ", behind "+std::to_string(before)+" ms of the program's work" : ""))+": "+
          std::to_string(made)+" made, "+std::to_string(gone)+" let go, "+std::to_string(more)+" made by the reads after it, "+std::to_string(stays)+" parts of room there at the end, "+std::to_string(standinChecks())+" check; "+
          (how > 1 ? "the read took "+std::to_string(took)+" s" : beside3Late ? "reads and gpuReleaseBuffers beside it WAITED for it" : "reads and gpuReleaseBuffers beside it went on")+" "+e+(how > 1 ? "" : beside3Said)+(s.bad ? standinBadWhat() : ""));
    clean("checked");
}
bool apart(const std::function<void()> &f);
// The check of a device's first room and the read around it have one time limit. Somebody else's work keeps the GPU busy from the check's first fill on: the check's fills, its
// copies and the library's other work do not run for so many times the limit (-1: for good). All times are counted, not measured (standinClock). Limit "0": none, 1 s counts for it
struct Limited {
    const char* what;
    double fills, copies, others;
    bool right;              // (whether the read is; else it fails at its limit)
    double least, most;      // (what it takes, in limits; and 0.3 s more)
    bool serves;             // (whether the check is seen to end: later buffers have room)
    int lag = 2;             // (so many looks at an event, before its work is seen to have ended)
    bool parts = false;      // (8 parts, two at once)
    bool second = false;     // (the check is made for the second one)
    bool ended = false;      // (the first one has ended by then)
    double later = 0;        // (the GPU is busy again from the launch on that is so far on in the read, for 0.8 of the limit)
    double before = 0;       // (the program's own work before the read)
    bool fails = false;      // (every launch after the check fails)
    const char* limit = "2";
    bool release = false;    // (what is held is let go by gpuReleaseBuffers; else by the end of the next read)
};
long launchesSeen = 0, busyAt = 0;
double busyFor = 0;
bool memoryAtFirst = false;
void launched(){
    if(++launchesSeen == 1 && memoryAtFirst) standinFree(size_t(16) << 30);
    if(launchesSeen == busyAt) standinHoldNow(busyFor);
    standinBefore(0, launched);
}
bool checkEnds = false, checkFails = false;
void limited(const std::string &p, const Limited &c){
    const double limit = std::atof(c.limit), s = limit ? limit : 1;
    if(c.parts){
        setenv("CPPZARR_GPU_PART_MB", "4", 1);
        setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
    }
    room("0");
    std::string e = whole(p);
    standinBefore(0, launched);
    e += whole(p);
    const long launches = launchesSeen;
    launchesSeen = 0;
    busyAt = (long)(c.later*(double)launches)+(c.later > 0);
    busyFor = 800*s;
    memoryAtFirst = c.second;
    if(c.second) standinFree(4*MiB);
    checkEnds = c.ended;
    checkFails = c.fails;
    standinCheck(0, []{ if(checkEnds) standinStall(-1); if(checkFails) standinFail(6, 0); });
    const auto ms = [&](const double x){ return x < 0 ? -1 : 1000*s*x; };
    standinHold(ms(c.fills), ms(c.copies), ms(c.others));
    standinLag(c.lag);
    standinLazy(1);
    setenv("CPPZARR_GPU_TIMEOUT", c.limit, 1);
    room("256");
    standinClock(10000);
    if(c.before > 0) standinBusy(ms(c.before));
    const auto t0 = std::chrono::steady_clock::now();
    const std::string said = whole(p);
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    standinClock(1);
    standinBefore(0, nullptr);
    standinFail(0, 0);
    standinLazy(0);
    unsetenv("CPPZARR_GPU_TIMEOUT");
    const long made = standinRoomsMade(), checks = standinChecks();
    const bool as = c.right ? said.empty() : c.fails ? !said.empty() : said.find("within CPPZARR_GPU_TIMEOUT ("+std::string(c.limit)+" s)") != std::string::npos && said.find("may still write into out") != std::string::npos;
    // (what the check was not seen to end in: there while its work goes on, after a read that ends beside it or, where that work holds up all, after all is given back; and gone after it)
    const bool goesOn = c.copies < 0;
    if(goesOn && c.right) e += whole(p);
    else gpuReleaseBuffers();
    const long held = standinRoomLeft();
    standinHold(0, 0, 0);
    standinLag(2);
    if(c.release) gpuReleaseBuffers();
    else e += whole(p);
    const long then = standinRoomLeft();
    for(int i = 0; i < 3; i++) e += whole(p);
    const long more = standinRoomsMade()-made, slots = c.parts && c.right ? 2 : 1;
    const StandinState st = state();
    check(e.empty() && as && took >= c.least*s && took <= c.most*s+0.3 && made == slots && checks == 1 && !st.bad && (more > 0) == c.serves && (held > 0) == goesOn && (c.serves || !then), std::string("one limit of ")+c.limit+" s, "+c.what+": "+
          (said.empty() ? "right" : "failed")+" after "+std::to_string(took)+" s, "+std::to_string(made)+" made, "+std::to_string(more)+" made by the reads after it, "+std::to_string(held)+" parts of room while it goes on, "+std::to_string(then)+" after it, "+std::to_string(launches)+" launches "+
          (as ? "" : said.substr(0, 200))+e+(st.bad ? standinBadWhat() : ""));
    if(c.parts){
        unsetenv("CPPZARR_GPU_PART_MB");
        unsetenv("CPPZARR_GPU_PART_MAX_MB");
    }
    clean("one limit");
}
void limits(const std::string &p){
    Limited all[14] = {
        {"the GPU busy for good", -1, -1, -1, false, 1, 1, false},
        {"the GPU free after 0.7 of it", 0.7, 0.7, 0.7, true, 0.7, 1, true},
        {"the GPU free after 0.95 of it", 0.95, 0.95, 0.95, true, 0.95, 1, false},
        {"the check's stream alone held up for good", -1, -1, 0, true, 0.9, 1, false, 5},
        {"the check's copies alone held up, after fills that took 0.6 of it", 0.6, -1, -1, false, 1, 1, false},
        {"the program's own work of 1.5 of it before", 2, 2, 2, true, 2, 2, true, 5},
        {"none, the GPU busy for 3 s", 3, 3, 3, true, 3, 3, true},
        {"8 parts, the check of 0.7 in the first, 0.8 for a later one", 0.7, 0.7, 0.7, true, 1.5, 1.5, true},
        {"the same, the first part ended at the first look", 0.7, 0.7, 0.7, true, 1.5, 1.5, true, 1},
        {"8 parts, the check in the second, the first one ended, the GPU busy for good", -1, -1, -1, false, 1, 1, false},
        {"8 parts, the check of 0.7 in the second, 0.8 for its own work", 0.7, 0.7, 0.75, true, 1.5, 1.6, true},
        {"8 parts, the check in the second, every launch after it fails, the GPU busy for good", -1, -1, -1, false, 1, 1, false},
        {"the check's stream alone held up for good, and all given back", -1, -1, 0, true, 0.9, 1, false, 5},
        {"none, 8 parts, the GPU busy for 3 s, and again", 3, 3, 3, true, 3.8, 3.8, true}};
    all[5].before = 1.5;
    all[6].limit = all[13].limit = "0";
    for(const int k : {7, 8, 9, 10, 11, 13}) all[k].parts = true;
    for(const int k : {7, 8, 13}) all[k].later = 0.8;
    all[10].later = 0.3;
    for(const int k : {9, 10, 11}) all[k].second = true;
    all[9].ended = all[11].fails = all[12].release = true;
    for(const Limited &c : all) apart([&]{ limited(p, c); });
}
// A buffer whose check was not seen to end, and its context reset meanwhile (how 0: then all is given back, 1: then a read, 2: as the next read's work has ended): it stays, as its work may
// still run for all that is known, and nobody asks the stream that is gone. 3: the driver cannot say whether the context is there as all is given back, 4: nor as the next read ends: it
// stays until the driver can
void limitedReset(const std::string &p, const int how){
    room("0");
    std::string e = whole(p);
    standinCheck(0, nullptr);
    standinHold(-1, -1, 0);
    setenv("CPPZARR_GPU_TIMEOUT", "0.3", 1);
    room("256");
    e += whole(p);
    unsetenv("CPPZARR_GPU_TIMEOUT");
    const long held = standinRoomLeft();
    long stays = held;
    if(how < 2) standinReset();
    if(how == 0) gpuReleaseBuffers();
    if(how == 1) e += whole(p);
    if(how == 2){ standinAtDone([]{ standinReset(); }); e += whole(p); }
    if(how > 2){
        standinHold(0, 0, 0);
        if(how == 3){ standinNoAnswer(1L << 40); gpuReleaseBuffers(); }
        else{ standinAtDone([]{ standinNoAnswer(1L << 40); }); e += whole(p); }
        stays = standinRoomLeft();
        standinNoAnswer(0);
        gpuReleaseBuffers();
    }
    standinHold(0, 0, 0);
    if(how < 3) for(int i = 0; i < 2; i++){ e += whole(p); gpuReleaseBuffers(); }
    const long then = standinRoomLeft(), asked = standinGoneAsked();
    const StandinState st = state();
    static const char* const what[5] = {"its context reset, and all given back", "its context reset, and a read", "its context reset as a read's work has ended", "all given back while the driver cannot say whether the context is there", "a read that ends while the driver cannot say it"};
    check(e.empty() && held && stays == held && then == (how < 3 ? held : 0) && !asked && !st.bad, std::string("a check not seen to end, ")+what[how]+": "+std::to_string(held)+" parts of room, "+std::to_string(stays)+", then "+std::to_string(then)+", "+std::to_string(asked)+
          " questions about a stream that is gone "+e+(st.bad ? standinBadWhat() : ""));
    e = whole(p);
    check(e.empty(), "the read after it "+e);
    if(how > 2) clean("a check not seen to end");
}
// Where no such buffer is there: how often a read asks the driver without room, with it, short of memory for it, and where it lets the room of the reads before it go for want of
// memory. No oftener than before such buffers came back
void asksNoMore(const std::string &p){
    const long most[4] = {3, 3, 4, 6};
    std::string e, s;
    bool ok = true;
    for(const int k : {0, 1, 2, 3}){
        gpuReleaseBuffers();
        standinFree(size_t(16) << 30);
        room(k ? "256" : "0");
        if(k != 2) e += whole(p, k == 3 ? 192 : N);
        if(k > 1) standinFree(k == 2 ? 60*MiB : 0);
        const long calls = standinRoomCalls(), gone = standinRoomsGone(), asked = standinAsked();
        e += whole(p);
        const long n = standinAsked()-asked, more = standinRoomCalls()-calls, went = standinRoomsGone()-gone;
        ok = ok && n > 0 && n <= most[k] && (k == 3) == (went > 0) && (k > 1 || !more);
        s += (k ? ", " : "")+std::to_string(n)+" ("+std::to_string(more)+", "+std::to_string(went)+")";
    }
    standinFree(size_t(16) << 30);
    check(ok && e.empty(), "asked about streams and buffers (calls for room, let go) in a read without room, with it, short of memory, and where it lets room go for that: "+s+" "+e);
    clean("what it asks");
}
// Reads beside the check, with frames enough to follow for a room of their own, go on without, and that does not count as one not had: the next one is due as soon as the first was
void checkedBeside(const std::string &p){
    room(nullptr);
    boxPath = p;
    beside3Said = "NOT READ";
    standinCheck(0, []{
        std::thread([]{
            cuCtxSetCurrent((void*)(uintptr_t)0xC0);
            beside3Said = "";
            for(int i = 0; i < 40 && beside3Said.empty(); i++) beside3Said = read(boxPath, 192, 2);
        }).join();
    });
    std::string e;
    int first = 0, again = 0;
    for(; first < 4000 && !standinRoomsMade() && e.empty(); first++) e = read(p, 192);
    gpuReleaseBuffers();
    for(const long made = standinRoomsMade(); again < 4000 && standinRoomsMade() == made && e.empty(); again++) e = read(p, 192);
    check(e.empty() && beside3Said.empty() && standinChecks() == 1 && first > 1 && std::abs(again-first) <= 1, "40 reads beside the check: a room after "+std::to_string(first)+" reads, the next after "+std::to_string(again)+" "+e+beside3Said);
    clean("reads beside the check");
}
// Each of the driver's calls for it refused once, in a process of its own
// (least: with so much memory free that only the least room is allowed)
bool refused(const std::string &p, const long k, const bool least){
    std::string e;
    if(least){
        room("0");
        e = whole(p);
        standinFree(2*MiB+2*N*N*N+34*MiB);
    }
    room("256");
    standinRoomRefuse(k);
    e += whole(p);
    const std::string again = whole(p);
    const long made = standinRoomsMade();
    gpuReleaseBuffers();
    const bool there = standinRoomCalls() >= k;
    standinRoomRefuse(0);
    const std::string after = whole(p);
    gpuReleaseBuffers();
    gpuReleaseBuffers();
    const StandinState s = state();
    // (as the first buffer is made: short of memory, the next read makes it; where the driver refuses anything else, none does)
    const std::string what = there ? standinRoomRefused() : "";
    const bool never = !standinRoomsMade(), asked = !there || (what == "create" || what == "unmap" ? made == 1 : what == "reserve" || what == "map" || what == "access" ? never : made == 1 || never);
    const bool ok = e.empty() && again.empty() && after.empty() && !s.bad && !standinRoomLeft() && s.libBuffers <= 1 && asked;
    if(!ok) check(false, "call "+std::to_string(k)+(least ? " for the least room" : "")+" refused: "+e+"|"+again+"|"+after+"| "+what+", "+std::to_string(made)+" made, left "+std::to_string(standinRoomLeft())+" and "+std::to_string(s.libBuffers)+" buffers "+(s.bad ? standinBadWhat() : ""));
    return there;
}
// A read that ends at its time limit: its buffers stay while its work may run
void late(const std::string &p){
    room("256");
    check(whole(p).empty(), "a read before");
    setenv("CPPZARR_GPU_TIMEOUT", "0.2", 1);
    standinStall(1);
    const std::string e = read(p);
    const long left = standinRoomLeft();
    gpuReleaseBuffers();
    check(!e.empty() && left && standinRoomLeft() == left && !state().bad, "at its time limit: nothing of its room let go beside its work ("+std::to_string(left)+", "+std::to_string(standinRoomLeft())+"): "+e.substr(0, 90));
    standinStall(-1);
    unsetenv("CPPZARR_GPU_TIMEOUT");
    const std::string after = whole(p);
    check(after.empty(), "the read after it "+after);
    clean("once its work has ended");
}
// Work that never ends: its buffers and their room stay, whatever the program does next, and its next reads are refused. In a lent block the read says that
// its work may still run, as without room: the block stays lent
const char* const StillRuns = "the GPU is still running the work of an earlier call that timed out";
void aside(const std::string &p){
    std::string said[2], lentSaid[2];
    const std::string may = "its work may still write into out";
    for(const int on : {0, 1}){
        room(on ? "256" : "0");
        std::string e = whole(p, 192);
        const long before = standinRoomLeft();
        setenv("CPPZARR_GPU_TIMEOUT", "0.2", 1);
        standinStall(1);
        said[on] = read(p, 192);
        standinEndless(1);
        const long left = standinRoomLeft();
        state();
        const std::string what = on ? "with room" : "without room";
        check(e.empty() && (before > 0) == (on > 0) && left == before && said[on].find(may) != std::string::npos, what+", work that never ends: "+said[on].substr(0, 110));
        gpuReleaseBuffers();
        const long released = standinRoomLeft();
        e = read(p, 192, 1);
        const long second = standinRoomLeft();
        StandinState s = state();
        check(e.find(StillRuns) != std::string::npos && released == left && second == left && !s.bad && !s.counts[1], what+", gpuReleaseBuffers and the next read: "+std::to_string(left)+", "+std::to_string(released)+" and "+
              std::to_string(second)+" parts of room, "+std::to_string(s.counts[1])+" frees, "+e.substr(0, 90)+(s.bad ? std::string("; ")+standinBadWhat() : ""));
        // (short of memory: a larger box, with nothing free)
        standinFree(0);
        e = read(p, N, 1);
        const long shorter = standinRoomLeft();
        gpuReleaseBuffers();
        s = state();
        check(e.find(StillRuns) != std::string::npos && shorter == left && standinRoomLeft() == left && !s.bad, what+", a read short of memory after it: "+std::to_string(shorter)+" parts of room, "+e.substr(0, 90)+(s.bad ? std::string("; ")+standinBadWhat() : ""));
        standinFree(size_t(16) << 30);
        standinEndless(0);
        e = whole(p, N, 1);
        check(e.empty(), what+", once it has ended "+e);
        clean(what+", once it has ended");
        // (a lent block, beside a buffer of the library's with room)
        e = whole(p, 192);
        standinProgram(1);
        Ptr lent = 0;
        cuMemAlloc_v2(&lent, 256*MiB);
        standinProgram(0);
        standinLend(lent, 256*MiB);
        GpuZarrScratch g;
        g.base = (void*)(uintptr_t)lent;
        g.bytes = 256*MiB;
        g.keep = true;
        standinStall(1);
        lentSaid[on] = read(p, 192, 0, &g);
        standinEndless(1);
        const long uses = standinQueued();
        gpuReleaseBuffers();
        const std::string next = read(p, 192, 1);
        s = state();
        check(e.empty() && next.find(StillRuns) != std::string::npos && g.used && uses && lentSaid[on].find(may) != std::string::npos && !s.bad, what+", in a lent block: "+lentSaid[on].substr(0, 110)+"; the next read "+next.substr(0, 90)+e+(s.bad ? std::string("; ")+standinBadWhat() : ""));
        unsetenv("CPPZARR_GPU_TIMEOUT");
        standinEndless(0);
        e = whole(p, 192);
        check(e.empty(), what+", in a lent block, once it has ended "+e);
        clean(what+", in a lent block");
        standinProgram(1);
        cuMemFree_v2(lent);
        standinProgram(0);
    }
    check(said[0] == said[1] && lentSaid[0] == lentSaid[1], "the same errors with room and without");
}
// The same, and its context is reset: the room of its buffers stays until the process ends, that of the reads after it goes
void asideReset(const std::string &p){
    room("256");
    std::string e = whole(p, 192);
    const long one = standinRoomLeft();
    setenv("CPPZARR_GPU_TIMEOUT", "0.2", 1);
    standinStall(1);
    const std::string said = read(p, 192);
    standinEndless(1);
    unsetenv("CPPZARR_GPU_TIMEOUT");
    standinReset();
    e += whole(p, 192, 1);
    const long after = standinRoomLeft();
    gpuReleaseBuffers();
    gpuReleaseBuffers();
    const long left = standinRoomLeft();
    const StandinState s = state();
    check(e.empty() && one && after > one && left == one && said.find("its work may still write into out") != std::string::npos && !s.bad, "work that never ends, and its context reset: "+std::to_string(one)+
          " parts of room, "+std::to_string(after)+" after the reset and a read, "+std::to_string(left)+" once all is given back "+e+(s.bad ? standinBadWhat() : ""));
}
// A context reset while a read has work queued: that work was not seen to end, and the room of its buffers stays
void cutOff(const std::string &p){
    room("256");
    std::string e = whole(p, 192);
    const long one = standinRoomLeft();
    standinBefore(0, []{ standinReset(); });
    const std::string said = read(p, 192);
    e += whole(p, 192, 1);
    const long both = standinRoomLeft();
    gpuReleaseBuffers();
    gpuReleaseBuffers();
    const long left = standinRoomLeft();
    const StandinState s = state();
    check(e.empty() && one && !said.empty() && both > one && left == one && !s.bad, "a context reset while a read runs: "+std::to_string(one)+" parts of room, "+std::to_string(both)+" with the next read's, "+
          std::to_string(left)+" once all is given back: "+said.substr(0, 110)+" | "+e+(s.bad ? standinBadWhat() : ""));
}
// A read under way, work of another one's beside it that never ends, and no memory left: nothing of either's is let go, and the first ends as ever
std::string beside[2], besidePath;
long besideLeft = 0;
void between(const std::string &p){
    room("256");
    std::string e = whole(p, 192);
    besidePath = p;
    const long gone = standinRoomsGone();
    standinBefore(0, []{
        std::thread([]{
            cuCtxSetCurrent((void*)(uintptr_t)0xC0);
            // (what the read under way has queued is done)
            standinStall(-1);
            setenv("CPPZARR_GPU_TIMEOUT", "0.2", 1);
            standinStall(1);
            beside[0] = read(besidePath, 192, 2);
            standinEndless(1);
            unsetenv("CPPZARR_GPU_TIMEOUT");
            standinFree(0);
            besideLeft = standinRoomLeft();
            beside[1] = read(besidePath, N, 2);
        }).join();
    });
    e += whole(p, 192, 1);
    gpuReleaseBuffers();
    const long after = standinRoomLeft();
    const StandinState s = state();
    check(e.empty() && beside[0].find("its work may still write into out") != std::string::npos && beside[1].find(StillRuns) != std::string::npos && besideLeft && after == besideLeft && standinRoomsGone() == gone && !s.bad,
          "a read under way, and work that never ends beside it: "+std::to_string(besideLeft)+" parts of room, "+std::to_string(after)+" after both, "+std::to_string(standinRoomsGone()-gone)+" let go "+e+
          " | "+beside[0].substr(0, 60)+" | "+beside[1].substr(0, 60)+(s.bad ? standinBadWhat() : ""));
    standinFree(size_t(16) << 30);
    standinEndless(0);
    e = whole(p);
    check(e.empty(), "once it has ended "+e);
    clean("once it has ended");
}
// A read that needs a larger buffer than the one with room it finds: while the stream's work goes on that one stays, and goes with the next read's end
void grown(const std::string &p){
    room("256");
    std::string e = whole(p, 192);
    const long one = standinRoomLeft(), made = standinRoomsMade();
    standinLinger(1L << 40);
    e += whole(p);
    const long two = standinRoomLeft();
    standinLinger(0);
    e += whole(p);
    const long then = standinRoomLeft();
    check(e.empty() && made && standinRoomsMade() == made+1 && one && two > one && then < two && !state().bad, "a buffer outgrown while its stream's work goes on: "+std::to_string(one)+" parts of room, "+std::to_string(two)+
          " with both, "+std::to_string(then)+" after the next read "+e+(state().bad ? standinBadWhat() : ""));
    clean("one outgrown");
}
// What a read prints in the profile (stderr goes to file)
std::string profiled(const std::string &file, const std::function<void()> &f){
    if(!std::freopen(file.c_str(), "w", stderr)) return "";
    f();
    std::fflush(stderr);
    std::ifstream in(file);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
// Reads of several parts whose caller has a block for two at once, after one with plenty of memory that left both slots a buffer with room
struct Loan {
    static constexpr size_t Bytes = size_t(128) << 20;
    GpuZarrScratch s;
    GpuZarrScratch::Lender l;
    Ptr p = 0;
    int lends = 0, backs = 0;
    // (as it lends)
    void (*then)() = nullptr;
    Loan(){
        standinProgram(1);
        cuMemAlloc_v2(&p, Bytes);
        standinProgram(0);
        s.lender = &l;
        l.arg = this;
        l.lend = [](void* const me, const GpuZarrScratch::Need* const n, GpuZarrScratch::Piece* const to) -> uint64_t {
            Loan &o = *static_cast<Loan*>(me);
            o.lends++;
            for(uint64_t i = 0; i < n->count; i++) if(n->offers[i].pieces == 1 && n->offers[i].bytes <= Bytes){
                to[0].base = (void*)(uintptr_t)o.p;
                to[0].bytes = n->offers[i].bytes;
                standinLend(o.p, n->offers[i].bytes);
                if(o.then) o.then();
                return i+1;
            }
            return 0;
        };
        // (memory that work may still use stays lent)
        l.back = [](void* const me, const uint64_t state, uint64_t){ Loan &o = *static_cast<Loan*>(me); o.backs++; if(state != GpuZarrScratch::MayRun) standinTake(o.p); };
    }
    ~Loan(){
        standinTake(p);
        standinProgram(1);
        cuMemFree_v2(p);
        standinProgram(0);
    }
};
// (the read with plenty, of small parts; then mib MiB free beside its buffers, for larger ones. Returns the parts of room there are)
long roomsFirst(const std::string &p, const size_t mib, std::string &e){
    standinFree(size_t(16) << 30);
    setenv("CPPZARR_GPU_PART_MB", "2", 1);
    setenv("CPPZARR_GPU_PART_MAX_MB", "2", 1);
    const long made = standinRoomsMade();
    e += whole(p);
    if(standinRoomsMade() != made+2) e += " "+std::to_string(standinRoomsMade()-made)+" rooms made";
    setenv("CPPZARR_GPU_PART_MB", "4", 1);
    setenv("CPPZARR_GPU_PART_MAX_MB", "4", 1);
    standinFree(mib*MiB);
    return standinRoomLeft();
}
// (what is left once the buffers are given back, and what the stand-in found wrong)
std::string leaves(){
    gpuReleaseBuffers();
    const StandinState s = state();
    return (standinRoomLeft() || s.libBuffers > 1 ? " "+std::to_string(standinRoomLeft())+" parts of room and "+std::to_string(s.libBuffers)+" buffers left" : "")+(s.bad ? std::string(" ")+standinBadWhat() : "");
}
int launchesLeft = 0;
size_t kernelsNeed = 0;
long queuedThen = -1;
void noKernels(){
    if(--launchesLeft > 0){ standinBefore(0, noKernels); return; }
    queuedThen = standinQueued();
    standinArea(kernelsNeed);
    standinFree(0);
}
int stallAfter = 0;
void besidePair(const std::string &p){
    const bool long_ = std::getenv("CPPZARR_TEST_LONG") != nullptr;
    room("256");
    setenv("CPPZARR_GPU_ASK", "always", 1);
    // (looked at once a process)
    setenv("CPPZARR_GPU_PROFILE", "1", 1);
    if(!std::freopen((p+".txt").c_str(), "w", stderr)) std::printf("no file for the profile\n");
    size_t at = 0;
    int pairs = 0;
    std::string wrong;
    for(size_t mib = 0; mib <= 48; mib += long_ ? 2 : 12){
        size_t left[2] = {0, 0};
        long rooms[2] = {0, 0};
        std::string line, e[2];
        long before = 0;
        for(const int lend : {0, 1}){
            Loan loan;
            before = roomsFirst(p, mib, e[lend]);
            line = profiled(p+".txt", [&]{ e[lend] += whole(p, N, 0, lend ? &loan.s : nullptr); });
            const StandinState s = state();
            left[lend] = s.free;
            rooms[lend] = standinRoomLeft();
            if(s.bad) e[lend] += std::string(" ")+standinBadWhat();
            if(lend && loan.lends != loan.backs) e[1] += " lent "+std::to_string(loan.lends)+" times, given back "+std::to_string(loan.backs);
            e[lend] += leaves();
        }
        if(line.find(" | two parts at once, ") == std::string::npos){ if(!e[1].empty()) wrong += " "+std::to_string(mib)+" MiB: "+e[1]; continue; }
        pairs++;
        if(!at) at = mib;
        if(!e[0].empty() || !e[1].empty() || !before || rooms[0] || rooms[1] || left[0] != left[1])
            wrong += " "+std::to_string(mib)+" MiB: "+std::to_string(rooms[1])+" parts of room (else "+std::to_string(rooms[0])+") of "+std::to_string(before)+", "+std::to_string(left[1])+" bytes free (else "+std::to_string(left[0])+")"+e[1]+" / "+e[0]+";";
    }
    check(pairs > 0 && wrong.empty(), "two parts at once in a lent block, after a read that left room: "+std::to_string(pairs)+" reads, no room left and as much memory free as with nobody to lend"+wrong);
    if(!pairs) return;
    // The kernels' memory is lost at each of the launches from the loan on (some of them, but with CPPZARR_TEST_LONG=1). Where there is none for it at all the
    // read fails; where the read's own buffers make room for it, once they are let go, it is made once more without the block. The first launch is the look at
    // that memory before the block is used: the block goes back, and the read fails as with nobody to lend. After its last part the read looks twice more, for
    // how it would have gone without the block, and is right whatever is said there
    for(const size_t need : {size_t(8)*MiB, size_t(64) << 30}){
        const bool fails = need > 8*MiB;
        int lost = 0, beside_ = 0, served = 0;
        std::string first;
        bool ended = false;
        wrong.clear();
        for(int k = 1; k < 200; k += long_ ? 1 : 3){
            std::string e, said;
            {
                Loan loan;
                loan.then = []{ standinBefore(0, noKernels); };
                kernelsNeed = need;
                launchesLeft = k;
                queuedThen = -1;
                roomsFirst(p, at, e);
                said = whole(p, N, 0, &loan.s);
                standinBefore(0, nullptr);
                standinArea(0);
                standinFree(size_t(16) << 30);
                if(state().bad) e += std::string(" ")+standinBadWhat();
                if(loan.lends != 1 || loan.backs != 1) e += " lent "+std::to_string(loan.lends)+" times, given back "+std::to_string(loan.backs);
            }
            e += whole(p);
            e += leaves();
            if(queuedThen < 0){ if(!e.empty() || !said.empty()) wrong += " after the last: "+e+" | "+said; break; }
            lost++;
            beside_ += queuedThen > 0;
            served += said.empty();
            if(k == 1) first = said;
            if(fails && k > 1){ if(ended && !said.empty()) e += " an error after a read that was right"; ended = ended || said.empty(); }
            if(!said.empty() && said.find("for the GPU kernels' own memory") == std::string::npos) e += " "+said;
            if(!e.empty()) wrong += " launch "+std::to_string(k)+":"+e+";";
        }
        check(lost > 9 && beside_ >= lost-2 && !first.empty() && (fails ? served <= 2 : served == lost-1) && wrong.empty(), std::string("the kernels' memory lost in a read of two parts at once, ")+(fails ? "for good" : "until its buffers go")+": at "+std::to_string(lost)+
              " launches, "+std::to_string(beside_)+" beside work, "+std::to_string(served)+" of these reads right, the others an error, and nothing left"+wrong);
    }
    // Its work goes on for longer than the time limit, from each of its pieces on: both rooms stay, and the next read is refused, until it has ended
    // (idle: all that does not end is a launch that uses no memory, after the block's work: the room may have gone by then, as with nobody to lend)
    int places = 0, idle = 0;
    wrong.clear();
    for(stallAfter = 1; stallAfter < 400; stallAfter += long_ ? 1 : 5){
        std::string e;
        Loan loan;
        loan.then = []{ standinStall(stallAfter); };
        const long before = roomsFirst(p, at, e);
        setenv("CPPZARR_GPU_TIMEOUT", "0.1", 1);
        const std::string said = whole(p, N, 0, &loan.s);
        unsetenv("CPPZARR_GPU_TIMEOUT");
        if(said.empty()){ standinStall(-1); wrong += e+leaves(); break; }
        places++;
        const bool none = standinNone() && !standinUses(loan.p, Loan::Bytes);
        idle += none;
        if(said.find("its work may still write into out") == std::string::npos) e += " "+said;
        gpuReleaseBuffers();
        const long left = standinRoomLeft();
        const std::string next = read(p, 64, 1);
        if(standinRoomLeft() != left || (left != before && !(none && !left))) e += " "+std::to_string(left)+" parts of room of "+std::to_string(before);
        if(next.find(StillRuns) == std::string::npos) e += " the next read: "+next;
        if(state().bad) e += std::string(" ")+standinBadWhat();
        standinStall(-1);
        standinTake(loan.p);
        standinFree(size_t(16) << 30);
        e += whole(p);
        e += leaves();
        if(!e.empty() && wrong.size() < 2000) wrong += " after "+std::to_string(stallAfter)+" pieces:"+e+";";
    }
    check(places > (long_ ? 40 : 8) && idle < 4 && wrong.empty(), "work of two parts at once that outlasts the time limit: from "+std::to_string(places)+" places on, "+std::to_string(idle)+" of them of no memory's: both rooms stay until it has ended, then all goes"+wrong);
    unsetenv("CPPZARR_GPU_PART_MB");
    unsetenv("CPPZARR_GPU_PART_MAX_MB");
    unsetenv("CPPZARR_GPU_ASK");
}
// The last of the marks behind the decoded blocks changed: with room behind them the read is made again on the CPU
void marks(const std::string &p){
    for(const int which : {1, 2}) for(const char* const v : {"0", "256"}){
        room(v);
        std::string e = whole(p);
        const long had = standinRoomLeft();
        standinGuard(which);
        const std::string w = whole(p);
        const bool ends = which == 2 && v[0] == '0';
        check(e.empty() && (had > 0) == (v[0] != '0') && (ends ? w.find("start a new process") != std::string::npos : w.empty()), std::string(which == 2 ? "the last mark" : "a mark")+" changed, "+
              (v[0] == '0' ? "no room: " : "with room: ")+(ends ? "the read ends" : "right, from the CPU")+" "+w.substr(0, 120));
        gpuReleaseBuffers();
    }
    clean("marks");
}
void during(const std::string &p){
    room("256");
    std::string e;
    played = 0;
    for(int i = 0; i < 20; i++){
        standinBefore(0, []{ played++; gpuReleaseBuffers(); });
        const std::string w = whole(p);
        if(!w.empty()) e = w;
    }
    check(e.empty() && played == 20 && standinRoomsMade() > 0, "gpuReleaseBuffers while a read runs, "+std::to_string(played.load())+" times "+e);
    clean("released while a read ran");
}
void reset(const std::string &p){
    room("256");
    std::string e;
    long left = 0;
    for(int i = 0; i < 5; i++){
        e += whole(p);
        left = std::max(left, standinRoomLeft());
        standinReset();
    }
    e += whole(p);
    check(e.empty() && left && standinRoomLeft() <= left, "a context reset between reads, 5 times: "+std::to_string(standinRoomLeft())+" parts of room there, "+std::to_string(left)+" after one read "+e);
    standinReset();
    clean("after a reset");
    // (the driver does not answer whether the context is the same: nothing of the old one's is let go while that is not known)
    e = whole(p);
    const long there = standinRoomLeft();
    // (the two questions of a read that finds it so)
    standinNoAnswer(2);
    e += whole(p);
    const long both = standinRoomLeft();
    standinReset();
    e += whole(p);
    check(e.empty() && there && both > there, "the driver does not say whether it was reset: "+std::to_string(there)+" parts of room, then "+std::to_string(both)+" "+e);
    standinReset();
    clean("once it says so");
}
void two(const std::string &p){
    room("256");
    std::string e[2];
    std::vector<std::thread> t;
    for(const int k : {0, 1}) t.emplace_back([&, k]{
        cuCtxSetCurrent((void*)(uintptr_t)0xC0);
        for(int i = 0; i < 40 && e[k].empty(); i++){ e[k] = whole(p, k ? N : 64+(uint64_t)i, k); if(i%7 == 3) gpuReleaseBuffers(); }
    });
    for(std::thread &x : t) x.join();
    check(e[0].empty() && e[1].empty() && standinRoomsMade() > 0, "two threads, 40 reads each, "+std::to_string(standinRoomsMade())+" buffers made with room "+e[0]+" "+e[1]);
    clean("two threads");
}
// Which frames are followed first: the last two, 2 bytes short, go to nvCOMP only where there is room behind them
// (a bit near the end of a frame's first block, where its first sequences are, changed at random until its sequences make its size only if offsets may go
// back before its own start)
bool goesBack(const std::string &path, const uint64_t bytes){
    std::ifstream f(path, std::ios::binary);
    const std::string sound((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const auto at = [&](const size_t i){ return (size_t)(unsigned char)sound[i]; };
    const size_t tells = at(4) >> 6, single = at(4) >> 5 & 1, head = 5+!single+(tells ? (size_t)1 << tells : single), n = (at(head) | at(head+1) << 8 | at(head+2) << 16) >> 3;
    static gpuroomread_zstdcheck::FollowTables tables;
    uint32_t x = 2463534242u;
    for(int i = 0; i < 20000 && n > 4096; i++){
        std::string v = sound;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        v[head+3+n-1-(x >> 3)%2048] ^= (char)(1 << (x & 7));
        const auto comes = [&](const uint64_t inFront){ return gpuroomread_zstdcheck::followFrame((const uint8_t*)v.data(), v.size(), bytes, tables, inFront); };
        if(!comes(MiB) || comes(0)) continue;
        std::ofstream(path, std::ios::binary) << v;
        return true;
    }
    return false;
}
// (the name of the array's last chunk)
std::string lastOf(const uint64_t C){ const std::string l = std::to_string(N/C-1); return l+"."+l+"."+l; }
void look(const std::string &p, const std::string &p19, const std::string &pFar, const std::string &pFront, const std::string &pBack){
    long given = 0, wrong = 0;
    const auto sees = [&](const char* const v, GpuZarrScratch* const lent = nullptr, const std::string &of = ""){
        room(v);
        standinFrames(&given, &wrong);
        const std::string e = read(of.empty() ? p : of, N, 0, lent);
        standinFrames(&given, &wrong);
        return e;
    };
    // (frames of level 19 are spared by it as any others)
    std::string e = sees("256", nullptr, p19);
    check(!e.empty() && standinRoomsMade() == 1, "a part of frames of level 19: "+std::to_string(standinRoomsMade())+" buffers made with it");
    gpuReleaseBuffers();
    e = sees("0");
    check(wrong == 0 && !e.empty(), "no room: both followed first ("+std::to_string(wrong)+" given of the 2, "+std::to_string(given)+" frames)");
    for(const bool flip : {false, true}){
        cOrder = flip;
        // (the last two are such)
        e = sees("0");
        check(wrong == 0 && e.find(lastOf(C).substr(1)+" ") != std::string::npos, std::string("a last chunk whose frame comes out short, ")+(flip ? "C order" : "F order")+": followed, refused, and the read is the CPU's ("+std::to_string(wrong)+" given) "+e.substr(0, 200));
    }
    cOrder = false;
    e = sees("256");
    check(wrong == 2 && !e.empty(), "with room: neither ("+std::to_string(wrong)+" given)");
    standinProgram(1);
    Ptr lent = 0;
    cuMemAlloc_v2(&lent, 256*MiB);
    standinProgram(0);
    standinLend(lent, 256*MiB);
    GpuZarrScratch s;
    s.base = (void*)(uintptr_t)lent;
    s.bytes = 256*MiB;
    s.keep = true;
    e = sees("256", &s);
    check(wrong == 0 && s.used && !e.empty(), "in a lent block, beside a buffer with room: both followed ("+std::to_string(wrong)+" given, "+std::to_string(s.used)+" bytes used)");
    gpuReleaseBuffers();
    standinRoomRefuse(3);
    e = sees("256");
    standinRoomRefuse(0);
    check(wrong == 0 && !e.empty(), "the room refused: both followed ("+std::to_string(wrong)+" given)");
    e = sees("256");
    check(wrong == 2, "and with room again: neither ("+std::to_string(wrong)+" given)");
    e = sees("256", nullptr, pFar);
    check(wrong == 0 && !e.empty() && standinRoomLeft(), "whose headers allow more than the room holds: both followed ("+std::to_string(wrong)+" given)");
    e = sees("256", nullptr, p19);
    check(wrong == 2 && !e.empty(), "of level 19: neither ("+std::to_string(wrong)+" given)");
    // (the first frame, whose offsets could go back further than what lies in front of it)
    gpuReleaseBuffers();
    e = sees("0", nullptr, pFront);
    check(wrong == 0 && !e.empty(), "the first one, whose headers name offsets of 2 MiB: followed ("+std::to_string(wrong)+" given)");
    e = sees("256", nullptr, pFront);
    check(wrong == 1 && !e.empty() && standinRoomLeft(), "with room in front: not ("+std::to_string(wrong)+" given of "+std::to_string(given)+" frames) "+e.substr(0, 200));
    // (the last frame, followed with room too: its offsets are held against its own start)
    e = sees("256");
    e = sees("256", nullptr, pBack);
    check(wrong == 0 && e.find("/"+lastOf(2*C)+" ") != std::string::npos && standinRoomLeft(), "one with offsets before its start, room in front: "+std::to_string(wrong)+" given, "+e.substr(e.size() < 90 ? 0 : e.size()-90));
    // (a buffer that has room, and one made in its place without)
    gpuReleaseBuffers();
    room("256");
    e = read(p, 192);
    const long had = standinRoomLeft();
    standinRoomRefuse(3);
    e = sees("256");
    standinRoomRefuse(0);
    check(had && wrong == 0 && !e.empty(), "a larger buffer without room in place of one with it: both followed ("+std::to_string(wrong)+" given)");
    clean("which are followed");
}
// Each in a process of its own: whether it passed
bool apart(const std::function<void()> &f){
    std::fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    const pid_t p = fork();
    if(!p){ failed = 0; start(); f(); std::fflush(stdout); _exit(failed ? 1 : 0); }
    int st = 0;
    const bool ok = p > 0 && waitpid(p, &st, 0) == p && !st;
    if(WIFSIGNALED(st)) std::printf("FAIL  ended by signal %d\n", WTERMSIG(st));
    std::printf("      (%.0f s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count());
    failed += !ok;
    return ok;
}
// Reads short of GPU memory
void shortRows(const std::string &p, const std::string &few){
    make(Data::Few);
    write(few, {});
    make();
    write(p, {});
    apart([&]{ shortOf(p, false); });
    apart([&]{ shortOf(p, true); });
    apart([&]{ shortOf(p, false, 96); });
    apart([&]{ shortAfter(p); });
    apart([&]{ shortNone(p); });
    apart([&]{ shortAfter(p, few); });
}
}  // namespace

// gpuRoomReadTest [--short] <folder>: with --short the reads short of GPU memory, else all the others
int main(int argc, char** argv){
    const bool shorts = argc > 2 && !std::strcmp(argv[1], "--short");
    if(argc < 2+shorts){ std::printf("gpuRoomReadTest [--short] <folder>\n"); return 2; }
    const std::string in = argv[1+shorts], p = in+"/room.zarr", few = in+"/roomfew.zarr", ends = in+"/roomends.zarr";
    if(shorts){
        shortRows(p, few);
        std::printf("%s\n", failed ? "GPU ROOM TESTS FAILED" : "GPU room tests passed");
        return failed ? 1 : 0;
    }
    {
        // (what is free with every buffer let go: the room's block once)
        gpurounds::Holds h;
        h.freeB = 100*MiB; h.others = 30*MiB; h.shared = 16*MiB; h.have = {{8*MiB, 6*MiB, 0, 0}};
        const gpurounds::Holds all = h.letGo(), again = all.letGo();
        check(all.freeB == 160*MiB && !all.shared && !all.others && again.freeB == all.freeB, "every buffer let go: "+std::to_string(all.freeB/MiB)+" MiB free, and again "+std::to_string(again.freeB/MiB));
    }
    make();
    write(p, {});
    const auto lastTwo = [](const uint64_t C){
        const std::string l = std::to_string(N/C-1);
        return std::vector<std::string>{std::to_string(N/C-2)+"."+l+"."+l, l+"."+l+"."+l};
    };
    write(ends, lastTwo(C));
    write(ends+"19", lastTwo(C), 19);
    // (what is read of the last is not compared)
    make(Data::Far);
    write(ends+"far", lastTwo(2*C), 1, 2*C);
    make(Data::Front);
    write(ends+"front", {"0.0.0"}, 1, 4*C, 22);
    make(Data::Far);
    write(ends+"back", {}, 1, 2*C);
    const std::string last = std::to_string(N/C/2-1);
    if(!goesBack(ends+"back/"+last+"."+last+"."+last, 16*C*C*C)) check(false, "no frame found with an offset before its start");
    make(Data::Words);
    const std::string many = in+"/roommany.zarr";
    write(many, {}, 1, 2*C);
    apart([&]{ pays(many); });
    apart([&]{ often(many); });
    apart([&]{ released(many); });
    apart([&]{ small(many); });
    apart([&]{ besideLent(many, 64); });
    apart([&]{ besideLent(many, N); });
    make(Data::Both);
    const std::string both = std::string(argv[1])+"/roomboth.zarr", far = std::string(argv[1])+"/roomfar.zarr", mixed = std::string(argv[1])+"/roommixed.zarr", large = std::string(argv[1])+"/roomlong.zarr";
    write(both, {});
    make(Data::Far);
    write(far, {}, 1, 2*C);
    apart([&]{ pieces(many, both, far); });
    make(Data::Mixed);
    write(mixed, {}, 1, 2*C);
    apart([&]{ less(mixed); });
    make(Data::Long);
    write(large, {}, 1, 2*C);
    apart([&]{ none(large); });
    make();
    write(both+"some", {}, 1, 2*C);
    apart([&]{ sizes(p); });
    apart([&]{ second(p); });
    apart([&]{ several(p, both+"some"); });
    apart([&]{ checkedOnce(p, 0, nullptr); });
    apart([&]{ checkedOnce(p, 1, nullptr); });
    apart([&]{ checkedOnce(p, 1300, nullptr); });
    apart([&]{ checkedOnce(p, 1300, "0"); });
    apart([&]{ checkedOnce(p, 3000, "1"); });
    apart([&]{ checkedOnce(p, 2000, "1", 1500); });
    limits(p);
    for(const int how : {0, 1, 2, 3, 4}) apart([&]{ limitedReset(p, how); });
    apart([&]{ asksNoMore(p); });
    apart([&]{ checkedBeside(many); });
    apart([&]{ late(p); });
    apart([&]{ aside(p); });
    apart([&]{ asideReset(p); });
    apart([&]{ cutOff(p); });
    apart([&]{ between(p); });
    apart([&]{ grown(p); });
    apart([&]{ besidePair(p); });
    apart([&]{ marks(p); });
    apart([&]{ during(p); });
    apart([&]{ reset(p); });
    apart([&]{ two(p); });
    apart([&]{ look(ends, ends+"19", ends+"far", ends+"front", ends+"back"); });
    for(const bool least : {false, true}){
        long calls = 0;
        const int before = failed;
        for(long k = 1; k < 600; k++){
            // (2: there are no more calls)
            std::fflush(stdout);
            const pid_t c = fork();
            if(!c){ failed = 0; start(); const bool there = refused(p, k, least); std::fflush(stdout); _exit(failed ? 1 : there ? 0 : 2); }
            int st = 0;
            waitpid(c, &st, 0);
            if(WIFEXITED(st) && WEXITSTATUS(st) == 2) break;
            calls++;
            failed += st != 0;
        }
        check(failed == before && calls > (least ? 40 : 25), "each of the driver's "+std::to_string(calls)+" calls for "+(least ? "the least room" : "it")+" refused once: right values and nothing left");
    }
    std::printf("%s\n", failed ? "GPU ROOM TESTS FAILED" : "GPU room tests passed");
    return failed ? 1 : 0;
}
