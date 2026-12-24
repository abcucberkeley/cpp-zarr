#pragma once
// borrowforecast.h, version 8: which way is faster for a read short of GPU memory, through a borrowed block or as with borrowing off ("as with 0")?
//
// A forecast, corrected by the times of the process's own reads. The GPU's time comes from what the headers of the zstd frames say of the work in them, the number of batches and constants of
// the card; the CPU's from the same and constants of the machine. For another codec the caller brings its own forecast (Question::given).
//
// What borrowing may cost, for one State (one GPU context and codec): what its borrowed reads take beyond the least the way of 0 may take (Answer::lowZeroMs) is added up, and a read borrows only
// while that sum, with what the read itself may lose, stays within 2 % of the time spent reading or 20 ms, whichever is more (Constants::budget, allowMs). So, against 0, a process loses at most
//     2 % of its reading, or 20 ms, plus x ms: what one read takes beyond the most it was told to take, once for each thread that reads at that time (they do not see each other's reads before the end)
// That holds to within a few tens of ms; a few programs of the tests went further past it ("What the tests found").
// x has no ceiling: how long a content takes through the block is a forecast until it went that way once, and that one read costs its whole excess over what it was told. It is then known, and counts
// in the sum. Bounding it beforehand was tried on the 1,835 reads below: no first try where 2 times the time told would cost more than 5 % of the time spent reading so far, with no allowance besides,
// wins 60 % of what borrowing can win in loops of 10 reads, this rule 77 %.
// It needs that 0 takes no less than the least assumed for it: within 5 % of what the same read took when it last went as with 0, at most 32 borrowed reads ago, or, not measured yet, within the
// errors that the constants had on the reads they were fitted to (zeroSort, zeroOther, unsure). If a content's times change, that holds again after the next comparison. Not in the sum: what one read
// takes beyond 3 times 0's time (atMost: a process that was stopped), and one look for memory beyond a second. What tests found of x and of the rest stands above the body ("What the tests found").
//
// - Where 0 decodes on the CPU, the first read goes as with 0, but on a card that was measured where 0's time is told more than Constants::firstMargin times the borrowed one's (cpp-tiff's 2.8, about a third).
//   Where both ways are the GPU's, it borrows where 0's time is told more than Constants::firstMarginGpu times the borrowed one's, on any card.
// - The least is kept for each content, not only for its sort: a time with 0 counts in full for the same content in the same plan (State::seen); for others it lies well below (Constants::zeroSort).
//   Of repeated reads the least time counts, since a disturbance only adds; and a time far above the constants' forecast is believed only after four of them.
// - A content not read before is taken to be as far from its forecast as the same content in reads of another size was, else as all others were on average. Where
//   0 took longer than forecast for the same read or another of its sort, and none of them was measured through the block, the block may be as far off: storage, copying or the machine may be slow
//   for both. Known from other sorts only, 0's excess is not held against the block: a second content may borrow once where both ways are slow, and costs an x.
// - Work of the program still running on the caller's stream when the read begins (Question::busyMs) holds up what needs the GPU, not reading, uploading or decoding by the CPU: a way that takes t0 on an empty
//   stream, d of it after that work, takes max(busy, t0 - d) + d (besideMs; seen with kernels of known length on two cards, 2 to 8 CPUs, both ways: 0.2 % off with d measured, 2 % with d told by the constants).
//   Not known beforehand, its length is taken from the last three reads that saw some, the longest; before any, as with 0. What is learnt of a way is its time without that work; where the work hid
//   that time, only that it was no longer than what was waited. The tables the constants were fitted to hold no read beside running kernels: only what this form says of them is known.
// - A content that borrows goes as with 0 again after 2, then 8, then every 32 borrowed reads (later where borrowing is far ahead, sooner where it gains little), to compare with. One that was not worth
//   it, or was never tried because of what others of its sort had shown, is tried after 8 reads of its sort (32 on a card that was not measured), then after twice as many ..., if the constants alone tell it
//   faster by the margin a content not tried yet needs (gain; hopeCpu or hopeCpuOnce where 0 decodes on the CPU).
//
// The same file is carried by cpp-tiff and cpp-zarr: C++11, standard library only, nothing of TIFF, Zarr or CUDA in it, no file access, no allocation, no lock
// (nothing that a fork or an interrupt could leave held), no exception. Before the include each library names the namespace it all lives in, so that both can be in one process:
//     #define BORROWFORECAST_NAMESPACE cpptiff_forecast
// (a named namespace, not an anonymous one: State is a member of a context's struct that several source files see.) Include it with hidden visibility: its inline functions hold
// static tables, which a library would export otherwise, on Linux as unique symbols; and the standard headers before that, so that nothing of theirs is hidden:
//     #include <atomic>
//     #include <cmath>
//     #include <cstddef>
//     #include <cstdint>
//     #pragma GCC visibility push(hidden)
//     #include "borrowforecast.h"
//     #pragma GCC visibility pop
#ifndef BORROWFORECAST_NAMESPACE
#error "define BORROWFORECAST_NAMESPACE, a name of the library's own, before including borrowforecast.h"
#endif
#define BORROWFORECAST_VERSION 8
#ifndef ZSTDWORK_NAMESPACE
#define ZSTDWORK_NAMESPACE BORROWFORECAST_NAMESPACE
#endif
#include "zstdwork.h"
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace BORROWFORECAST_NAMESPACE {

// (Work, addFrame, addFrameAt and workBytes come from zstdwork.h, in the same namespace. For the forecast a sample of a read's frames does: 8 to 16, spread evenly over what the caller has
// of it)

// ---- The question

// Batches of one call of nvCOMP each, alike: times of them
struct Batch {
    double stored = 0, decoded = 0; // bytes, of one batch
    double frames = 0;              // streams handed to nvCOMP, of one batch (Blosc: every split stream)
    int times = 1;
    double units = 0;               // pieces that one thread reads, or decodes, as a whole, of one batch: strips, tiles, chunks (a Blosc chunk is one, however many frames it holds). 0: each frame is one
};

// A way through the GPU: its batches in order, and how many are in flight at once, each on a stream and with memory of its own (1 to 8). A batch waits for its costliest frame, so
// what counts is how often that price is paid one after another: all bytes over the bytes in flight. Two halves in flight cost what one whole does.
// Usable: count and times 1 or more, inFlight 1 to 8, decoded above 0, no number negative, infinite or NaN.
struct Plan {
    const Batch* batches = nullptr;
    int count = 0;
    int inFlight = 1;
};

// A forecast of the caller's own, for a codec that Work and the constants know nothing of (all but zstd). Everything after the forecast is the same: what is learnt, the margins, the account.
// ms: all that the call takes that way with the stream empty, what a borrowing read alone has included, but without Question::before and again. fixedMs, lentMs and the prices of Constants are not
// added, afterBytes and work not looked at; the plans are, for their bytes. hostMs: how much of it runs before the GPU is needed (Answer::hostZeroMs; planMs and cpuMs give it for their form, and a
// caller may use planMs with prices and a Work of its own making for the walk through the batches). Never 0 for the CPU's way of a read beside work of the program: that is not understood.
// zeroMs must not depend on the block on offer. Set where one of the two ms is not 0; 0 where no block is on offer (lentMs).
// For such a codec the caller has: a State of its own for each context (another's contents and speed say nothing of it; the account is a State's, so each codec may cost what allowMs and budget say),
// and Constants whose part "the choice" fits its forecast: unsure and unsureGpu as far as it errs (84 and 94 % of its reads), firstMargin and firstMarginGpu above the most a read was told too good.
// What the tests found (above the body) was found with zstd's forecast. mostGainMs is not for it (see there)
struct Given {
    double zeroMs = 0, zeroHostMs = 0;
    double lentMs = 0, lentHostMs = 0;
    int content = 0;             // 0 to 15, the caller's own numbers: contents that its forecast is likely to miss alike (as by the stored share of the decoded bytes, the size of the strips). The size of the read is added here
    bool measured = false;       // fitted on this very card: the first read may borrow (firstMargin, firstMarginGpu). Else it goes as with 0, both ways the GPU's or not. In place of Constants::measured
};

struct Question {
    const Work* work = nullptr;
    int cpus = 1;                // threads this read may use
    bool zeroOnCpu = false;      // as with 0, the read is decoded on the CPU; else on the GPU, in the batches of own
    bool zeroFails = false;      // as with 0, the read fails: the answer is Borrow, if lent is usable, whatever else is known
    Plan own;                    // without the block (zeroOnCpu: not looked at)
    Plan lent;                   // with the block on offer
    double again = 0;            // ms: what a read does once and one that borrows twice (planning its batches), as the caller timed it; 0 if nothing
    double before = 0;           // ms: what this call has taken before it asks and what is the same either way (walking the directories of a file, looking at headers), as the caller timed it. Told, not
                                 // forecast: it is in every time of the answer and in what tell is given, but nothing is learnt from it
    double afterBytes = 0;       // decoded bytes that need a step after decoding (Blosc's shuffle); 0 for none
    Given given;                 // the caller's own forecast of both ways; not set: work and the constants
    double busyMs = 0;           // how long after the call began the caller's stream is still busy with work of the program: 0: empty (asked by an event recorded
                                 // on the stream; cuStreamQuery is wrong for blocking streams); 1e9 or more: not understood; below 0: busy, for how long is not known,
                                 // and the longest of the last three that tell was given is taken; before there is one, as with 0. Above 0: the caller knows better
    double cpuAheadBytes = -1;   // where 0 decodes on the CPU: how many decoded bytes it has decoded, at most, when it first has to wait for work of the program on the caller's stream: what its
                                 // buffers hold at once. One part's where one part is in flight, two parts' where a second is decoded while the first waits. More than the read has: all of it; 0: that work
                                 // is waited for before anything is decoded. Below 0: not told, two parts of Constants::cpuPartMB. It says nothing of a read beside no such work, whose time stays as it
                                 // was, and is not looked at where 0 decodes on the GPU or the forecast is the caller's own (Given::zeroHostMs says it there).
                                 // (mostGainMs is not told: it came out too low by at most 1.1 ms, in 14 of 2,000,000 questions made for that, none of them one where 3 ms were to be won)
};

// ---- The answer

enum Way { AsWithZero = 0, Borrow = 1 };

struct Answer {
    Way way = AsWithZero;
    double zeroMs = 0, lentMs = 0;         // the forecast of each way, corrected by this process's times
    // as the constants alone give it, or the caller (Question::given) (tell needs them). rawZeroMs NEVER depends on State, nor on the block on offer, nor on the answer: a caller may choose between ways of its own by it
    // and choose the same with borrowing off. 0 where it cannot be said (content not known, no constants, own not usable)
    double rawZeroMs = 0, rawLentMs = 0;
    double lowZeroMs = 0;                  // the least the way of 0 may take: what a borrowed read takes beyond it counts as lost
    bool zeroOnCpu = false;
    double busyMs = 0;                     // the program's work this answer reckoned with (Question::busyMs); below 0: not known
    double hostZeroMs = 0, hostLentMs = 0; // how much of each forecast runs beside that work (without what was told, which does too)
    // for tell:
    double times = 1, lowTimes = 1;        // zeroMs and lowZeroMs, as so many times the constants' forecast
    bool counts = false;                   // the read counts in State::reads and spentUs: the forecast was asked for a way of 0 that works
    bool learns = false;                   // and its time says something of the forecast
    double leastShare = 0;                 // the way of 0 is not measured yet: its least is this share of what the borrowed read takes; else 0
    double toldZeroMs = 0, toldLentMs = 0; // how much of each time was told (again, before), not forecast
    uint32_t sameZero = 0, sameLent = 0;   // what tells this read from others of its sort: the constants' forecast, the shares of literals and of stored bytes
    int sort = 0;                          // the sort of content, made from the headers (0 .. State::sorts - 1)
    const char* why = "";                  // a few words for a profile line; never null
};

struct State;
struct Constants;

// Which way? Changes nothing: ask as often as needed. A caller that could run in several numbers of batches in the block asks for the FEWEST it has room for, and only for that: the
// forecast says whether it is worth taking, not which is best. (Of 185 reads timed in several numbers of batches the fewest was within 5 % of the best in 91 %, 1.01 times as long on average; picking by
// lentMs did no better. The worst, 1.22, with one CPU: 256 MiB in strips of 32 KiB took longer in two batches than in nine, which are read while others decode.)
// In this order: lent not usable: as with 0. zeroFails: Borrow. own not usable where it is looked at, again, before or afterBytes negative, infinite or NaN, given not as it says there; without given:
// content not known, constants without a price of a batch (batch 0): as with 0. Then the forecast.
inline Answer ask(const State &state, const Constants &constants, const Question &question);

// After the read: which way it went in the end, and the time its caller waited for it, in ms: from entering the library to the END OF THE CALL, handing the block back
// included, WITHOUT the time for making and freeing the library's own buffers, the same for both ways and by the same clock (Constants::lentMs is thus all that only a borrowing read has:
// asking, taking, buffers made in the block, handing back). The caller also takes off
// the time of a question that found no memory, where the read then went as with 0 (foundNothing). Not for a read that failed, or that waited for another read. answer: ask's, for the
// plan as it ran. busy, in ms: how long the caller's stream was still busy after the call began, measured (two events: at the call's begin and at that work's end); 0: it was empty; below 0: not known, and
// nothing is learnt from the read. It stays IN waitedMs. Of work of more than 125 s only so much is remembered.
// tell is for every read the rule decided about, yes or no: short of memory, or in more than one batch of its own. A read with room for all never comes here. Each adds to State::reads and
// spentUs, also one whose content was not understood; not one that would have failed with 0.
// (busy: Busy(ms), a type of its own since a call as older versions had it, with another time in that place, would compile and be read as this one)
struct Busy { double ms; explicit Busy(double v) : ms(v) {} };
inline void tell(State &state, const Constants &constants, const Answer &answer, Way went, double waitedMs, Busy busy = Busy(0));

// The caller looked for memory because ask said Borrow, and found none it could use; or a read through the block failed and went as with 0 after all: what that took, in ms (a second at most), counts
// as lost, in the same account as a try that was not worth it. tell is called as well, with AsWithZero and the time without the look. How long to wait before the next look is the caller's (it knows the clock and the size of the read);
// whether one is worth it at all, too: zeroMs - lentMs should be more than the last look took. Not for a read with zeroFails, which has nothing to lose
inline void foundNothing(State &state, double lookMs);

// The most a block could win for a read of this size whatever its content, in ms, before a header is read: 0's time for the dearest content less the block's for the cheapest, by the constants
// alone, 0's taken as somewhat too low (half of zeroSort). Less than a look at the headers and a question cost: neither. stored, decoded, frames: of the
// whole read. The dearest content: as many Huffman-coded literals as the stored bytes hold, and a sequence for every 8 decoded bytes, about as many as the densest frame measured had. A crafted file can be dearer; it loses
// a chance to borrow, no more. An unusable question or no constants: 0. Nothing of State, no allocation.
// For zstd only: it saves the look at the headers. A codec with a forecast of its own (Question::given) that needs no look asks at once; one that does bounds it by its own prices in the same way
inline double mostGainMs(const Constants &constants, double stored, double decoded, double frames, int cpus, bool zeroOnCpu, const Plan &own, const Plan &lent);

// The forecast time of a way by the constants alone, in ms, for a choice of the caller's own (part of the interface; not corrected by what was learnt: Answer has that). cpuMs: decoded
// bytes, frames and units (Batch::units; 0: the frames) of the whole read, by the CPU with cpus threads, and uploaded. planMs: the batches of a plan through the GPU; afterShare: the share of the decoded
// bytes that needs a step after decoding. Neither holds fixedMs, lentMs or again. work known and not empty, plan usable, or the answer means nothing
// hostMs, if given: how much of it runs beside work of the program on the caller's stream (reading, uploading to buffers of the library's own; decoding by the CPU, as far as aheadBytes says: Question::cpuAheadBytes)
inline double cpuMs(const Constants &constants, const Work &work, double decoded, double frames, int cpus, double units = 0, double* hostMs = nullptr, double aheadBytes = -1);
inline double planMs(const Constants &constants, const Work &work, const Plan &plan, int cpus, double afterShare, double* hostMs = nullptr);

// A way's time beside work of the program that ends busyMs after the call began: ms with the stream empty, hostMs of it before the GPU is needed. THE one form for both comparisons, borrowed
// or as with 0, and the GPU or the CPU in a read of the library's own; for the latter with nothing that was learnt. A caller adds to ms and hostMs what comes before
inline double besideMs(double ms, double hostMs, double busyMs);

// ---- The constants: data, which a caller may change or replace (fitted to timings of reads whose headers were counted)
// Of the card, the same for every library: nvCOMP's, ghz and beside. Of the library, since its own reading, placing and buffers are in them: those of the caller's side and of the CPU.
// constantsFor gives cpp-tiff's; another library fits these on reads of its own and sets them in what constantsFor returned.

struct Constants {
    // nvCOMP, in ms*GHz (divided by ghz below)
    double ghz = 1.41;
    double batch = 0, literals = 0, sequences = 0, further = 0, copied = 0, frameBytes = 0; // of the costliest frame: a batch; a 1000 of each (further: sequences beyond a block's share)
    double allLiterals = 0, allSequences = 0, allBytes = 0, allFrames = 0;                 // of all in the batch: a million of each; a 1000 frames
    double beside = 0;           // how much longer the sequences of a batch take for each other batch in flight beside it, as a share (literals and copies take no longer)
    // the caller's side (reading with n threads: n^readPower times as fast)
    double readGBs = 8, readPower = 0.7, readFrameUs = 2, uploadGBs = 12, eachMs = 0.1, fixedMs = 1, lentMs = 1, afterGBs = 100; // (eachMs: a batch)
    bool uploadsBeside = true;   // stored bytes are uploaded to buffers of the library's own on streams of its own, so beside work of the program on the caller's stream
    bool overlaps = false;       // a batch is read while the one before is uploaded (else after it); one batch alone never overlaps with itself
    // the CPU, one thread, ns: a decoded byte, a Huffman-coded literal, a sequence, a byte only copied; us a frame. n threads: n^cpuPower times as fast, in parts of cpuPartMB
    double cpuByte = 0, cpuLiteral = 0, cpuSequence = 0, cpuCopied = 0, cpuFrameUs = 0, cpuPower = 0.95, cpuPartMB = 67;
    // the choice
    double gain = 0.03;          // borrow only where the forecast is at least this share faster
    // how far off a way's time may be from what is known of it (natural logarithms), for the least the way of 0 may take: from the same read measured before; from its sort, or the
    // same content in another size; from other sorts (99 % of the pairs in the fits, but 95 % for other sorts)
    double zeroSame = 0.05, zeroSort = 0.30, zeroOther = 0.40;
    double trusted = 0.10;       // until a read was measured as with 0 four times, its time counts at most so far above the forecast of the constants: it may have been disturbed
    // the same for the most a borrowed one may take (95 %)
    double lentSame = 0.10, lentSort = 0.25, lentSize = 0.30, lentOther = 0.35;
    double unsure = 0.52;        // and before any borrowed read was measured, where 0 is the CPU's way (84 % of the reads, a kind of data left out; 95 % would be 0.80 and win 4 points less in loops of 10),
    double unsureGpu = 0.33;     // or where both are the GPU's, whose errors are partly the same (94 %)
    // The same two once 0 was measured twice for this very read, the two times within 10 % of each other, on a card that was measured: from then on only the block's time is a forecast. Not set (below -1):
    // unsure and hopeCpu still. What 0 by the CPU takes does not show a GPU that has become slower, so they are for cards that a training step does not slow: constantsFor sets 0.30 and -0.10 (the block's time
    // alone: 84 % of the reads within 0.25, 95 % within 0.44) for the A100s (8 at 1.41 GHz), whose block right after a step took more than 1.3 times as long as alone in 1 of 554 pairs, the median 1.01. Not for
    // 7 at 1.335 (18 of 436, up to 1.72) and 8 at 2.715 (181 of 562, up to 2.18), nor for 10 at 1.965 (not timed beside a step). They are zstd's errors: never used with a forecast of the caller's own
    // (Question::given), which has unsure and hopeCpu
    double unsureOnce = -9, hopeCpuOnce = -9;
    double far = 0.75;           // where borrowing at the most takes at most this share of the least of 0, comparisons with 0 come later
    double compare = 96;         // and at the latest after this many borrowed reads times the share they gain (10 % faster: after 10)
    bool measured = false;       // these are zstd's prices of this very card (constantsFor knows it by its number and clock; it cannot know the host, whose CPU and reading they hold
                                 // too; Given has its own): then a first read may borrow where 0 decodes on the CPU,
    double firstMargin = 2.8;    // if 0's forecast is more than so many times the borrowed one's. Each library's own, by what a wrong first read costs it
    double firstMarginGpu = 2;   // the same where both ways are the GPU's, on any card: else the first read of a process goes as with 0 (of 1,835 reads, their kind of data or their card left out, the one
                                 // that needed the most, 1.08 times as long borrowed, was told 1.70 times as fast)
    double retry = 8;            // a content that was not worth borrowing for, or was never tried since others were not worth it, is tried after this many reads of its sort if these constants alone tell it faster by the
                                 // margin a content not tried yet needs, then after twice as many (32 on a card not measured)
    double hope = 0.05;          // a way through the block not measured yet is tried where its forecast is at most this share slower, too: once tried it is known;
    double hopeCpu = -0.20;      // where 0 decodes on the CPU only where it is told at least this share faster (as a number below 0): what slows the GPU, as a clock lowered beside a training step, slows the block alone
    double atMost = 3;           // one read counts in the account as at most so many times as long as 0 is told: a stopped process is no slow read (of the reads told to be worth it, the worst took 1.84 times as long)
    double budget = 0.02;        // what borrowed reads may cost in all: this share of the time spent reading,
    double allowMs = 20;         // or this, whichever is more
};

// The constants for a card: its CUDA compute capability's major number (7: TITAN V), the clock of its units in GHz (CU_DEVICE_ATTRIBUTE_CLOCK_RATE / 1e6), and whether the caller's steps
// overlap. They hold for a card AND ITS HOST: the prices of the CPU and of reading are the machine's it was measured in (one card's told its host's CPU 3.9 times too slow with another's). Measured are 7 at
// 1.335 GHz, 8 at 1.41 and at 2.715, 10 at 1.965; any other card gets those of the nearest of them (capability first, then clock) and, where 0 decodes on the CPU, waits for a first read as with 0
inline Constants constantsFor(int computeMajor, double ghz, bool overlaps);

// ---- What the process has learnt: one for each GPU context, decompressor and codec, held by the caller; about 8 KB. Safe with several threads (atomics only; two reads that end at
// once may count as one). reset() after a reset of the context and in a child made by fork()

struct State {
    enum { sorts = 64, ways = 3, kept = 4 };
    State(){ reset(); }
    inline void reset();
    // For tests: from here on tell takes these times in place of the measured ones (ms, above 0; else the clock again), so that a test always goes the same way
    inline void fixTimes(double zeroMs, double lentMs);
    std::atomic<uint64_t> learnt[sorts][ways];   // (packed: see the body)
    std::atomic<uint64_t> seen[sorts*ways*kept]; // single reads seen before, so that a time counts for the same content only
    std::atomic<uint64_t> spentUs, lostUs;       // time spent reading; what borrowed reads took beyond the least of the other way's
    std::atomic<uint32_t> reads;
    std::atomic<uint64_t> busy;                  // how long the program's work went on in the last three reads that began beside it
    std::atomic<int64_t> fixedUs[2];
    State(const State&) = delete;
    State& operator=(const State&) = delete;
};

// ---- What the tests found
//
// 1,835 reads measured on four cards, each timed both ways, were played through ask and tell in made-up programs, with constants fitted without their kind of data or without their card. "Beyond": what a
// program lost against 0 more than 20 ms or 2 %, whichever is more. The searches look for the worst program (order, contents, reads disturbed) and find a bad one, not always the worst.
//   the same read again and again, a new process each, with the constants below: above 1.05 times as long as with 0 were 26 of the 1,835 after 2 reads (up to 1.20), 16 after 3 (1.13), 5 after 5 (1.08),
//     none after 10 or more. None beyond
//   every content keeps its times: 314 searches a length: 46 ms beyond with 10 reads, 46 with 40, 36 with 200, in 9, 13 and 5 of them, nearly all of it one read of a content the constants had not
//     seen (strips of 2 MiB: 47 ms with 0, 112 borrowed). That is the x above
//   a content's times change once, as a training step begins or ends beside it: none of 6,316 programs beyond. They change again and again, each time just after a comparison: 44 ms beyond with 10
//     reads, 61 with 40, 29 with 200
//   the first reads, up to 19, disturbed by 6 to 18 ms whichever way they went, the worst order: 293 ms beyond (40 reads), 485 (200). One or two reads anywhere three times as long: 434 (10 reads),
//     720 (40), 127 (200)
//   times further from the forecast than those measured (by up to 1.4 times with 0, 1.8 borrowed), the worst order: 2,266 of 9,988 ms (200 reads)
//   a forecast of the caller's own (Question::given) that is off by up to 7 times for the block, every read picked to lose the most: more than 20 ms or 2 % and the worst single read together in 13 of
//     100,800 programs: 11 by 30 ms at most, two by 173 ms (0.8 % of their reading). Off by up to 20 times: in 232 of 33,600, the worst by 2.6 of 22.5 seconds and 3.8 of 113, since one read counts as atMost says
//   several threads that begin at once, each with a content of its own (errors of the forecast at random): 2 % or 75 ms, all threads' waits together, passed in
//     31 of 20,000 programs with 4 threads, 85 with 16; none with 1
//   16 threads whose first borrowed reads all stand still at once: each counts as a try not worth it, so the next try comes only after some 8,000 reads of the sort. In made-up programs on
//     one card about 45 % of what borrowing can win in 4,000 reads, 75 % in 20,000, 90 % in 60,000. It ends by itself
//   100,000 reads of twelve contents in one process, 1 to 3 % noise: each new content borrowed as soon and as often as in a new process, the old ones as often at the end as at the beginning
// So with one thread, contents that keep their times and nvCOMP running already: 2 % or 20 ms, and 46 ms at the most found. Where times change or reads are disturbed there is no such bound, but
// the loss ends: 0's time is measured again and again

// ==== The body ====

// (the price)

namespace inside {

inline double more(const double a, const double b){ return a > b ? a : b; }
inline double less(const double a, const double b){ return a < b ? a : b; }
inline bool sound(const double v){ return v >= 0 && v < 1e18; }  // (not so NaN)

inline bool usable(const Plan &p){
    if(!p.batches || p.count < 1 || p.inFlight < 1 || p.inFlight > 8) return false;
    for(int i = 0; i < p.count; i++){
        const Batch &b = p.batches[i];
        if(!sound(b.stored) || !sound(b.decoded) || !sound(b.frames) || !sound(b.units) || !(b.decoded > 0) || b.times < 1) return false;
    }
    return true;
}

// nvCOMP's time for a batch, ms: it waits for the costliest of its frames, whatever else is in it, and takes a little for each byte
inline double batchMs(const Constants &k, const Work &w, const Batch &b, const int beside){
    const double share = b.decoded/(double)w.decoded;            // (what the sample held, for the bytes of the batch)
    const double first = (double)w.mostSequences*less(1, 131072/more(1, (double)w.mostDecoded)); // (a block's share of the longest frame's: those of further blocks take less each)
    const double sequences = ((k.sequences*first + k.further*((double)w.mostSequences - first))/1e3 + k.allSequences*(double)w.sequences*share/1e6)*(1 + k.beside*beside);
    const double longest = k.batch + (k.literals*(double)w.mostLiterals + k.copied*(double)w.mostCopied + k.frameBytes*(double)w.mostDecoded)/1e3;
    const double all = (k.allLiterals*(double)w.literals*share + k.allBytes*b.decoded)/1e6 + k.allFrames*b.frames/1e3;
    return (longest + sequences + all)/more(k.ghz, 0.1);
}

inline double unitsOf(const Batch &b){ return b.units > 0 ? b.units : b.frames; }
inline void bytesOf(const Plan &p, double &decoded, double &frames, double &units){
    decoded = frames = units = 0;
    for(int i = 0; i < p.count; i++){ const Batch &b = p.batches[i]; decoded += b.decoded*b.times; frames += b.frames*b.times; units += unitsOf(b)*b.times; }
}
// The threads that have a unit to work on
inline double busy(const int cpus, const double units){ return more(1, less((double)cpus, units)); }

inline int sizeOf(const double decoded){ return decoded <= 25e6 ? 0 : decoded <= 100e6 ? 1 : decoded <= 400e6 ? 2 : 3; }
// The sort of a read: what most of its content is made of, the size of its frames and its own
inline int sortOf(const Work &w, const double decoded){
    const double all = (double)w.decoded, size = all/(double)w.frames;
    const int kind = (double)w.copied > 0.5*all ? 0 : (double)w.literals > 0.5*all ? 1 : (double)w.filled > 0.5*all ? 2 : 3;
    return kind*16 + (size <= 49152 ? 0 : size <= 196608 ? 4 : size <= 786432 ? 8 : 12) + sizeOf(decoded);
}
// A way's forecast of the caller's own, as it should be (not so NaN)
inline bool fits(const double ms, const double hostMs){ return ms > 0 && ms < 1e9 && hostMs >= 0 && hostMs <= ms; }

// What is learnt of a way with a sort: the logarithm of time over forecast (off), the least of it so far (least, of the way of 0 only), how many reads there were (n, up to 15), how many tries
// in a row were not worth it (bad), their count, and the count of the other way at the last of them (mark). In one atomic word, so that no reader sees half of one
struct Learnt {
    double off, least;
    unsigned n, bad, count, mark;
};
inline uint64_t bits12(const double v){ return (uint64_t)((int)std::floor(more(-7.9, less(7.9, v))*256 + 0.5) + 2048); }
inline double from12(const uint64_t v){ return ((double)(v & 4095) - 2048)/256; }
inline uint64_t pack(const Learnt &l){
    return bits12(l.off) | bits12(l.least) << 12 | (uint64_t)(l.n > 15 ? 15 : l.n) << 24 | (uint64_t)(l.bad > 15 ? 15 : l.bad) << 28 | (uint64_t)(l.count & 0xFFFF) << 32 | (uint64_t)(l.mark & 0xFFFF) << 48;
}
inline Learnt unpack(const uint64_t v){
    Learnt l;
    l.n = (unsigned)(v >> 24) & 15; l.bad = (unsigned)(v >> 28) & 15; l.count = (unsigned)(v >> 32) & 0xFFFF; l.mark = (unsigned)(v >> 48);
    l.off = l.n ? from12(v) : 0; l.least = l.n ? from12(v >> 12) : 0;
    return l;
}
inline Learnt load(const State &s, const int sort, const int way){ return unpack(s.learnt[sort][way].load(std::memory_order_relaxed)); }

// What other sorts say of a way not measured with this one: the same content in reads of another size (near: 1), else all others (2); 0 where none was read that way
inline int others(const State &s, const int sort, const int way, double &off, double* const least = nullptr){
    for(int step = 1; step <= 2; step++){
        double sum = 0, low = 99;
        int n = 0;
        for(int k = step == 1 ? sort & ~3 : 0, end = step == 1 ? (sort & ~3) + 4 : (int)State::sorts; k < end; k++){ const Learnt l = load(s, k, way); if(l.n){ sum += l.off; low = less(low, l.least); n++; } }
        if(n){ off = sum/n; if(least) *least = low; return step; }
    }
    off = 0;
    if(least) *least = 0;
    return 0;
}

// What is learnt of single reads: the same content in the same plan, read before. Same: the sort, the way, the forecast of the constants (two steps of 1/64, 4.7 % off at most), the shares of literals
// and of stored bytes (1/16). Four a sort and way; the one not seen for longest goes. In one word: raw forecast 12 bits, shares 4 and 4, off 12, apart 12, n 3, since 6, age 11
struct Seen {
    uint32_t key;                // raw | literals << 12 | stored << 16
    double off, apart;           // time over forecast (a logarithm); how far the last time lay from what off was before it
    unsigned n, since, age;      // how many; the borrowed reads since (of the way of 0); the number of reads at the last
};
inline uint64_t pack(const Seen &l){
    return (uint64_t)(l.key & 0xFFFFF) | bits12(l.off) << 20 | bits12(l.apart) << 32 | (uint64_t)(l.n > 7 ? 7 : l.n) << 44 | (uint64_t)(l.since > 63 ? 63 : l.since) << 47 | (uint64_t)(l.age & 0x7FF) << 53;
}
inline Seen unpackSeen(const uint64_t v){
    Seen l;
    l.key = (uint32_t)(v & 0xFFFFF); l.off = from12(v >> 20); l.apart = from12(v >> 32); l.n = (unsigned)(v >> 44) & 7; l.since = (unsigned)(v >> 47) & 63; l.age = (unsigned)(v >> 53);
    return l;
}
inline uint32_t keyOf(const Work &w, const double raw){
    const double all = (double)w.decoded; const auto part = [&](const uint64_t v){ return (uint32_t)less(15, 16*(double)v/all); };
    return (uint32_t)more(0, less(4095, std::floor(std::log(raw)*64 + 1024.5))) | part(w.literals) << 12 | part(w.stored) << 16;
}
inline bool alike(const uint32_t a, const uint32_t b){
    const auto near = [&](const int from, const int bits, const int most){ const int d = (int)((a >> from) & ((1u << bits) - 1)) - (int)((b >> from) & ((1u << bits) - 1)); return d <= most && d >= -most; };
    return near(0, 12, 2) && near(12, 4, 1) && near(16, 4, 1);
}
// The entry of this read, or -1; free: where a new one goes
inline int find(const State &s, const int sort, const int way, const uint32_t key, Seen &l, int* const free = nullptr){
    const int from = (sort*(int)State::ways + way)*(int)State::kept; const unsigned now = s.reads.load(std::memory_order_relaxed); unsigned oldest = 0; int best = -1, bestOff = 99;
    if(free) *free = from;
    for(int i = from; i < from + State::kept; i++){
        const Seen e = unpackSeen(s.seen[i].load(std::memory_order_relaxed));
        if(e.n && alike(e.key, key)){ const int d = (int)(e.key & 4095) - (int)(key & 4095), m = d < 0 ? -d : d; if(m < bestOff){ bestOff = m; best = i; l = e; } }
        const unsigned age = e.n ? (now - e.age) & 0x7FF : 0x800;
        if(free && age > oldest){ oldest = age; *free = i; } }
    return best;
}

}  // namespace inside

inline double besideMs(const double ms, const double hostMs, const double busyMs){ return inside::more(ms, busyMs + (ms - hostMs)); }

namespace inside {

// A plan's time where the GPU decodes nothing before freeMs. A batch is read by the host into its slot's buffer, uploaded and decoded there; each stage takes the batches in order, the slots in turn
inline double planFrom(const Constants &k, const Work &w, const Plan &p, const int cpus, const double afterShare, const double freeMs){
    const int slots = p.inFlight;
    double readEnd = 0, upEnd = 0, slot[8] = {0, 0, 0, 0, 0, 0, 0, 0}, end = 0;
    int at = 0;
    for(int i = 0; i < p.count; i++){
        const Batch &b = p.batches[i];
        const double n = busy(cpus, unitsOf(b)), read = k.eachMs + b.stored/(k.readGBs*1e6*std::pow(n, k.readPower)) + b.frames*k.readFrameUs/1e3/n, up = b.stored/(k.uploadGBs*1e6);
        const int beside = (b.times < slots && p.count == 1 ? b.times : slots) - 1;
        const double gpu = batchMs(k, w, b, beside) + afterShare*b.decoded/(k.afterGBs*1e6);
        const int walked = b.times < 4*slots ? b.times : 4*slots;
        for(int t = 0; t < walked; t++){
            readEnd = more(k.overlaps ? readEnd : upEnd, slot[at]) + read;
            upEnd = more(more(readEnd, upEnd), k.uploadsBeside ? 0 : freeMs) + up;
            slot[at] = more(upEnd, freeMs) + gpu;
            end = more(end, slot[at]);
            at = (at + 1) % slots;
        }
        if(b.times > walked){                                    // (many batches alike: the pace is steady by now)
            const double rest = more(k.overlaps ? more(read, up) : read + up, (read + up + gpu)/slots)*(b.times - walked);
            readEnd += rest; upEnd += rest; end += rest;
            for(double &s : slot) s += rest;
        }
    }
    return end;
}

}  // namespace inside

inline double planMs(const Constants &k, const Work &w, const Plan &p, const int cpus, const double afterShare, double* const hostMs){
    const double ms = inside::planFrom(k, w, p, cpus, afterShare, 0);
    // (what runs beside the program's work: what the plan still takes once that ends after all of it is less by so much)
    if(hostMs) *hostMs = inside::less(ms, inside::more(0, ms - (inside::planFrom(k, w, p, cpus, afterShare, ms) - ms)));
    return ms;
}

// The CPU way, ms: decoded by all threads in parts, each uploaded while the next is decoded. The units are handed out one at a time: no more threads work than there are units, and at the end of
// a part all but the last wait, for half a unit on average
inline double cpuMs(const Constants &k, const Work &w, const double decoded, const double frames, const int cpus, const double units, double* const hostMs, const double aheadBytes){
    using namespace inside;
    const double share = decoded/(double)w.decoded, copied = less((double)w.copied*share, decoded);
    const double one = (k.cpuByte*(decoded - copied) + k.cpuLiteral*(double)w.literals*share + k.cpuSequence*(double)w.sequences*share + k.cpuCopied*copied)/1e6 + k.cpuFrameUs*frames/1e3;
    const double parts = more(1, std::ceil(decoded/(k.cpuPartMB*1e6) - 0.2)), each = more(1, (units > 0 ? units : frames)/parts), n = busy(cpus, each),
                 d = one/parts/std::pow(n, k.cpuPower)*(1 + (n - 1)*0.5/each), u = decoded/(k.uploadGBs*1e6)/parts;
    // (the uploads wait for the program's work. Decoded meanwhile: the first part and one more, into a second buffer, or as many as the caller says, a share of one too. Each after the first hides
    // an upload where the stream is empty, and does not here)
    if(hostMs && aheadBytes >= 0){ const double ahead = less(aheadBytes/decoded*parts, parts); *hostMs = less(ahead, 1)*d + more(0, ahead - 1)*more(0, d - u); }
    else if(hostMs) *hostMs = parts > 1 ? d + more(0, d - u) : d;
    return d + (parts - 1)*more(d, u) + u;
}

inline double mostGainMs(const Constants &k, const double stored, const double decoded, const double frames, const int cpus, const bool zeroOnCpu, const Plan &own, const Plan &lent){
    using namespace inside;
    if(!usable(lent) || !(zeroOnCpu || usable(own)) || !(k.batch > 0) || !sound(stored) || !(decoded >= 1 && decoded < 1e18) || !(frames >= 1 && frames < 1e18)) return 0;
    const int n = cpus > 0 ? cpus : 1;
    const double biggest = less(decoded, 1.25*decoded/frames);   // (a frame's: strips and chunks are of one size, but for the last)
    Work dear, cheap;
    dear.known = cheap.known = true;
    dear.frames = cheap.frames = 1;
    dear.decoded = cheap.decoded = cheap.filled = (uint64_t)decoded;
    dear.literals = (uint64_t)less(decoded, 8*stored);
    dear.sequences = (uint64_t)(decoded/8);
    dear.mostDecoded = cheap.mostDecoded = (uint64_t)biggest;
    dear.mostLiterals = (uint64_t)less(biggest, 8*stored);
    dear.mostSequences = (uint64_t)(biggest/8);
    double d, f, units;
    bytesOf(lent, d, f, units);
    const double zero = zeroOnCpu ? cpuMs(k, dear, decoded, frames, n, units) : k.fixedMs + planMs(k, dear, own, n, 1);
    // (beside work of the program the way with more to do before the GPU is needed gains by the difference)
    double host0 = 0, hostB = 0;
    const double block = k.fixedMs + k.lentMs + planMs(k, cheap, lent, n, 0, &hostB);
    if(zeroOnCpu) cpuMs(k, cheap, decoded, frames, n, units, &host0);
    else planMs(k, dear, own, n, 1, &host0);
    return zero*std::exp(0.5*k.zeroSort) - block + more(0, hostB - host0);
}

// (the choice)

namespace inside {

// Each way's time where what is forecast of it takes so many times as long, beside work of the program that ends busyMs after the call began
inline double zeroAt(const Answer &a, const double times, const double busyMs){ return besideMs(a.toldZeroMs + times*(a.rawZeroMs - a.toldZeroMs), a.toldZeroMs + times*a.hostZeroMs, more(0, busyMs)); }
inline double lentAt(const Answer &a, const double times, const double busyMs){ return besideMs(a.toldLentMs + times*(a.rawLentMs - a.toldLentMs), a.toldLentMs + times*a.hostLentMs, more(0, busyMs)); }
// The other way round: how many times as long as forecast, from what it took. known: false where the program's work hid it: the time then holds too little of the way's own
inline double timesOf(const double ms, const double told, const double raw, const double host, const double busyMs, bool &known){
    const double free = (ms - told)/raw, behind = raw > host ? (ms - busyMs)/(raw - host) : free;
    known = !(busyMs > 0 && behind < free) || raw - host >= 0.4*raw;
    return busyMs > 0 ? less(free, behind) : free;
}
// (the last three, in ms/16, 21 bits each and 1 more than the value)
inline double lastBusy(const State &s){ const uint64_t v = s.busy.load(std::memory_order_relaxed); uint64_t m = 0; for(int i = 0; i < 3; i++){ const uint64_t x = (v >> (21*i)) & 0x1FFFFF; if(x > m) m = x; } return m ? (double)(m - 1)/16 : -1; }
inline void noteBusy(State &s, const double ms){
    const uint64_t x = 1 + (uint64_t)less(2e6, std::ceil(16*ms)); uint64_t was = s.busy.load(std::memory_order_relaxed);
    while(!s.busy.compare_exchange_weak(was, ((was << 21) | x) & 0x7FFFFFFFFFFFFFFFULL, std::memory_order_relaxed)){}
}

}  // namespace inside

inline Answer ask(const State &state, const Constants &k, const Question &q){
    using namespace inside;
    Answer a;
    a.zeroOnCpu = q.zeroOnCpu;
    // (the constants' own forecast first: it is the same whatever the process has learnt and whatever is on offer)
    const Given &g = q.given;
    const bool given = g.zeroMs != 0 || g.lentMs != 0, measured = given ? g.measured : k.measured;
    const bool givenFits = !given || (fits(g.zeroMs, g.zeroHostMs) && g.content >= 0 && g.content < 16 && (!q.zeroOnCpu || q.busyMs == 0 || g.zeroHostMs > 0));
    const bool lentRuns = usable(q.lent), zeroRuns = (q.zeroOnCpu || usable(q.own)) && sound(q.again) && sound(q.before) && sound(q.afterBytes) && q.busyMs < 1e9 && q.busyMs == q.busyMs && (!q.zeroOnCpu || given || q.cpuAheadBytes == q.cpuAheadBytes) && givenFits;
    const bool priced = (given || (k.batch > 0 && q.work && q.work->known && q.work->frames && q.work->decoded)) && zeroRuns && (lentRuns || !q.zeroOnCpu);
    Work own;                    // (given: for keyOf, the stored bytes of the plan in place of the literals)
    const Work* const w = given ? &own : q.work;
    const int cpus = q.cpus > 0 ? q.cpus : 1;
    if(priced){
        double decoded, frames, units;
        bytesOf(lentRuns ? q.lent : q.own, decoded, frames, units);
        const double after = less(1, q.afterBytes/decoded);
        a.toldZeroMs = q.before + q.again; a.toldLentMs = q.before + 2*q.again;
        if(given){
            const Plan &p = lentRuns ? q.lent : q.own;
            double stored = 0;
            for(int i = 0; i < p.count; i++) stored += p.batches[i].stored*p.batches[i].times;
            own.decoded = (uint64_t)less(1e18, more(1, decoded)); own.literals = (uint64_t)less(1e18, stored);
            a.hostZeroMs = g.zeroHostMs;
        }
        a.rawZeroMs = a.toldZeroMs + (given ? g.zeroMs : q.zeroOnCpu ? cpuMs(k, *w, decoded, frames, cpus, units, &a.hostZeroMs, q.cpuAheadBytes) : k.fixedMs + planMs(k, *w, q.own, cpus, after, &a.hostZeroMs));
        if(lentRuns && given){ if(fits(g.lentMs, g.lentHostMs)){ a.rawLentMs = a.toldLentMs + g.lentMs; a.hostLentMs = g.lentHostMs; } }
        else if(lentRuns) a.rawLentMs = a.toldLentMs + k.fixedMs + k.lentMs + planMs(k, *w, q.lent, cpus, after, &a.hostLentMs);
        a.sort = given ? g.content*4 + sizeOf(decoded) : sortOf(*w, decoded);
        // (busy, for how long is not known: what the last such reads saw, the longest of three)
        a.busyMs = q.busyMs < 0 ? lastBusy(state) : q.busyMs;
        a.zeroMs = a.lowZeroMs = zeroAt(a, 1, a.busyMs);
        a.lentMs = a.rawLentMs > 0 ? lentAt(a, 1, a.busyMs) : 0;
    }
    if(!lentRuns){ a.why = "no way through the block"; return a; }
    if(q.zeroFails){ a.way = Borrow; a.why = "it fails otherwise"; return a; }
    a.counts = true;
    if(!zeroRuns){ a.why = "question not understood"; return a; }
    if(!given && !(k.batch > 0)){ a.why = "no constants"; return a; }
    if(!priced){ a.why = "content not known"; return a; }
    if(!(a.rawZeroMs > 0 && a.rawLentMs > 0 && a.rawZeroMs < 1e9 && a.rawLentMs < 1e9)){ a.why = "no forecast"; return a; }
    const int way0 = q.zeroOnCpu ? 0 : 1;
    const double zero = a.rawZeroMs - a.toldZeroMs, lent = a.rawLentMs - a.toldLentMs;     // (what is forecast of each)
    if(!(zero > 0 && lent > 0)){ a.why = "no forecast"; return a; }                        // (so small a one of the caller's that nothing is left of it beside what was told)
    a.learns = true;
    a.sameZero = keyOf(*w, zero);
    a.sameLent = keyOf(*w, lent);
    if(a.busyMs < 0){ a.why = "the program's own work not timed yet"; return a; }
    const Learnt z = load(state, a.sort, way0), b = load(state, a.sort, 2);
    Seen sameZ = Seen(), sameB = Seen();
    const bool seenZ = find(state, a.sort, way0, a.sameZero, sameZ) >= 0, seenB = find(state, a.sort, 2, a.sameLent, sameB) >= 0;
    // (how far off each way's forecast is, and how sure that is: from this very read, seen before; else from its sort, the same content in another size, all others; else, where both ways are the
    // GPU's, from the other way)
    double off0 = z.off, least0 = z.least, unsure0 = k.zeroSort, offB = b.off, unsureB = k.lentSort;
    unsigned known0 = z.n, since0 = (b.count - z.mark) & 0xFFFF;
    if(seenZ){ off0 = least0 = sameZ.off; unsure0 = k.zeroSame; known0 = sameZ.n; since0 = seenB && sameB.since > sameZ.since ? sameB.since : sameZ.since; }   // (another that looks alike may have gone as with 0 meanwhile)
    else if(!z.n){
        const int told = others(state, a.sort, way0, off0, &least0);
        if(told) unsure0 = told == 1 ? k.zeroSort : k.zeroOther;
        else if(q.zeroOnCpu){
            // (on a card that was measured, a read told to be faster by the library's margin need not wait for a comparison; nor the ones after it, while what they took at its worst stays below the least of 0)
            const bool ahead = seenB || b.n ? lentAt(a, std::exp(seenB ? sameB.off + k.lentSame : b.off + k.lentSort), a.busyMs) < zeroAt(a, std::exp(-k.unsure), a.busyMs) : more(1, k.firstMargin)*lentAt(a, 1, a.busyMs) < zeroAt(a, 1, a.busyMs);
            if(!measured || !ahead){ a.why = "the first read"; return a; }
            off0 = least0 = 0;
            unsure0 = k.unsure;
        }
        else{
            // (both the GPU's: a first read of the process that is told to be faster by less than the library's margin goes as with 0, and is known from then on)
            if(!seenB && !b.n && !others(state, a.sort, 2, offB) && ((given && !measured) || !(more(1, k.firstMarginGpu)*lentAt(a, 1, a.busyMs) < zeroAt(a, 1, a.busyMs)))){ a.why = "the first read"; return a; }
            off0 = least0 = b.n ? b.off : 0; unsure0 = b.n ? k.unsureGpu : 0; if(!b.n) a.leastShare = zero/lent*std::exp(-k.unsureGpu);
        }
        if(told == 1) known0 = 2;
    }
    const bool once = !given && q.zeroOnCpu && measured && seenZ && sameZ.n >= 2 && sameZ.apart < 0.0973;     // (0's time is known, only the block's is a forecast; 10 % and half a step of bits12)
    if(seenB){ offB = sameB.off; unsureB = k.lentSame; }
    else if(!b.n){
        const int told = others(state, a.sort, 2, offB);
        if(!told && !q.zeroOnCpu) offB = off0;
        unsureB = told == 1 ? k.lentSize : told ? k.lentOther : once && k.unsureOnce >= 0 ? k.unsureOnce : q.zeroOnCpu ? k.unsure : k.unsureGpu;
    }
    // (0 was found above its forecast, for this read or its sort: the block, never measured, may be as far off. Not where only others showed it: that would cost too much where just the CPUs are slow)
    if(!seenB && !b.n && (seenZ || z.n)) unsureB = more(unsureB, off0 - offB);
    // (a content that borrowed eight times on what others said of 0)
    if(!seenZ && seenB && sameB.since >= 8){ known0 = 0; since0 = 99; }
    a.times = std::exp(off0);
    a.zeroMs = zeroAt(a, a.times, a.busyMs);
    a.lowTimes = std::exp(least0 - unsure0);
    // (one or two times far above the forecast may have been disturbed ones: until there are more, they count only so far)
    if(!seenZ || known0 < 4) a.lowTimes = less(a.lowTimes, std::exp(k.trusted));
    a.lowZeroMs = zeroAt(a, a.lowTimes, a.busyMs);
    a.lentMs = lentAt(a, std::exp(offB), a.busyMs);
    double highLent = lentAt(a, std::exp(offB + unsureB), a.busyMs);
    const double worth = b.n ? 1 - k.gain : 1 + (once && k.hopeCpuOnce >= -1 ? k.hopeCpuOnce : q.zeroOnCpu ? k.hopeCpu : k.hope);
    if(!(a.lentMs < worth*a.zeroMs)){
        // (tried and not worth it, or not tried since others were not: once more after k.retry reads of the sort, then twice as many ..., where the constants alone say so, since what was measured may
        // have been a disturbed read)
        const unsigned since = (z.count - b.mark) & 0xFFFF;
        if(since < ((unsigned)more(1, less(1024, k.retry)) << (b.bad < 10 ? b.bad : 10)) || !(lentAt(a, 1, a.busyMs) < less(1 - k.gain, worth)*a.zeroMs)){ a.why = "not faster"; return a; }
        highLent = a.lentMs;
    }
    const bool far = highLent < k.far*less(a.lowZeroMs, zeroAt(a, 1, a.busyMs));
    // (where borrowing gains little a comparison costs little, and a change of 0's time is the likelier to turn it round: then more often)
    const unsigned wait = far ? (known0 == 0 ? 4u : known0 == 1 ? 6u : known0 == 2 ? 16u : 32u) : known0 == 0 ? 1u : known0 == 1 ? 2u : known0 == 2 ? 8u : 32u;
    if(since0 >= wait || (double)since0 >= more(2, k.compare*(1 - a.lentMs/a.zeroMs))){ a.why = "to compare with"; return a; }
    // (no more than tell will count: else one read that stood still, tried again, would hold up all others until 2 % of the reading covers its whole time)
    const double risk = less(more(0, highLent - a.lowZeroMs), more(1, k.atMost)*a.zeroMs);
    if((double)state.lostUs.load(std::memory_order_relaxed) + 1e3*risk > more(1e3*k.allowMs, k.budget*(double)state.spentUs.load(std::memory_order_relaxed))){ a.why = "not sure enough yet"; return a; }
    a.way = Borrow;
    a.why = "faster";
    return a;
}

inline void tell(State &state, const Constants &k, const Answer &a, const Way went, const double waitedMs, const Busy busy){
    using namespace inside;
    const double busyMs = busy.ms;
    if(busyMs > 0 && busyMs < 1e9) noteBusy(state, busyMs);
    if(!a.counts) return;
    const int64_t fixed = state.fixedUs[went == Borrow].load(std::memory_order_relaxed);
    const double ms = fixed >= 0 ? (double)fixed/1e3 : waitedMs, told = went == Borrow ? a.toldLentMs : a.toldZeroMs, raw = (went == Borrow ? a.rawLentMs : a.rawZeroMs) - told, host = went == Borrow ? a.hostLentMs : a.hostZeroMs;
    if(!(ms > 0 && ms < 1e9)) return;
    // (each way's time beside the work there was, not the work ask reckoned with; not timed: what ask had. Work that ended after the read did, by another clock, hid it whole)
    const bool given = busyMs >= 0 && busyMs < 1e9, timed = given && busyMs < ms;
    const double busyFor = given ? less(busyMs, ms) : a.busyMs, zeroNow = zeroAt(a, a.times, busyFor), most = more(1, k.atMost)*zeroNow;
    const unsigned now = state.reads.fetch_add(1, std::memory_order_relaxed);
    // (the time the reads would have taken as with 0, and what borrowing took beyond the least of it. One that stood still, as in a stopped process, counts as atMost says, in both)
    state.spentUs.fetch_add((uint64_t)(1e3*(a.learns ? less(ms, went == Borrow ? zeroNow : most) : ms)), std::memory_order_relaxed);
    if(!a.learns || !(raw > 0)) return;
    // (no read as with 0 measured yet: its least follows from what the borrowed one took)
    bool known = true;
    const double times = timesOf(ms, told, raw, host, busyFor, known), low = zeroAt(a, a.leastShare > 0 ? less(a.lowTimes, more(0, times)*raw*a.leastShare/(a.rawZeroMs - a.toldZeroMs)) : a.lowTimes, busyFor);
    if(went == Borrow && ms > low) state.lostUs.fetch_add((uint64_t)(1e3*less(ms - low, most)) + 1, std::memory_order_relaxed);
    // (a read whose own time is not known, not timed or hidden by the program's work, counts as one, so that comparisons go on, and tells the most its time can be)
    const bool learnt = timed && known;
    const int sort = a.sort & (State::sorts - 1), way0 = a.zeroOnCpu ? 0 : 1, way = went == Borrow ? 2 : way0, other = went == Borrow ? way0 : 2;
    const double e = std::log(more(times*raw, 0.05*ms)/raw);                                 // (over what the forecast was of)
    const double longest = std::log(more(ms - told, 0.05*ms)/raw);                           // (hidden or not, the read's own time is no more than what was waited)
    // (this very read. The least counts, since a disturbance only adds: down at once, up slowly, but for the first three of the borrowed way: their mean)
    int place = 0;
    Seen l = Seen();
    const uint32_t key = went == Borrow ? a.sameLent : a.sameZero;
    const int at = find(state, sort, way, key, l, &place);
    if(at < 0){ l = Seen(); l.key = key; l.off = e; }
    else{
        place = at;
        if(learnt){
            l.apart = std::fabs(e - l.off);
            const double d = l.n < 2 && went == Borrow ? e - l.off : more(-0.3, less(0.3, e - l.off));
            l.off = e < l.off ? e : l.off + d*(went == Borrow && l.n < 3 ? 1.0/(l.n + 1) : 0.3);
        }
        else l.off = less(l.off, longest);
    }
    if(learnt) l.n++;
    // (since: the borrowed reads of this content since the last as with 0, kept with both)
    l.since = went == Borrow ? l.since + 1 : 0; l.age = now;
    if(learnt || at >= 0) state.seen[place].store(pack(l), std::memory_order_relaxed);
    const int mate = find(state, sort, other, went == Borrow ? a.sameZero : a.sameLent, l);
    if(mate >= 0){ l.since = went == Borrow ? l.since + 1 : 0; l.age = now; state.seen[mate].store(pack(l), std::memory_order_relaxed); }
    // (its sort)
    std::atomic<uint64_t> &slot = state.learnt[sort][way];
    const unsigned others = load(state, sort, other).count;
    uint64_t was = slot.load(std::memory_order_relaxed), is;
    do{
        Learnt s = unpack(was);
        if(learnt){
            if(!s.n) s.off = s.least = e;
            else{
                // (one disturbed read moves it little: a step counts as 0.3 at most once two reads have been seen)
                s.off += (s.n < 2 ? e - s.off : more(-0.3, less(0.3, e - s.off)))*(s.n < 3 ? 1.0/(s.n + 1) : 0.3);
                s.least = e < s.least ? e : s.least + 0.05*(e - s.least);
            }
            s.n++;
            if(went == Borrow) s.bad = ms > zeroNow ? s.bad + 1 : 0;
        }
        else if(s.n){ s.off = less(s.off, longest); s.least = less(s.least, longest); }
        s.count++;
        s.mark = others;
        is = pack(s);
    }while(!slot.compare_exchange_weak(was, is, std::memory_order_relaxed));
}

inline void foundNothing(State &state, const double lookMs){
    if(lookMs > 0 && lookMs < 1e9) state.lostUs.fetch_add((uint64_t)(1e3*inside::less(lookMs, 1e3)) + 1, std::memory_order_relaxed);
}

inline Constants constantsFor(const int computeMajor, const double ghz, const bool overlaps){
    Constants c;
    c.ghz = ghz > 0.1 && ghz < 10 ? ghz : 1;
    c.overlaps = overlaps;
    // (the cards measured, as capability + GHz/10, each with its prices; another card gets the nearest's, and what its reads show counts for longer than they do)
    const double cards[] = {7.1335, 8.141, 8.2715, 10.1965}, card = computeMajor + c.ghz/10;
    int nearest = 0;
    for(int i = 1; i < 4; i++) if(std::fabs(card - cards[i]) < std::fabs(card - cards[nearest])) nearest = i;
    c.measured = (int)cards[nearest] == computeMajor && std::fabs(card - cards[nearest]) < 0.002*c.ghz;
    if(!c.measured) c.retry = 32;
    if(nearest == 0){ c.batch = 0.07738; c.literals = 0.1596; c.sequences = 0.5141; c.copied = 0.01032; c.frameBytes = 0.0007395; c.allLiterals = 0.03527; c.allSequences = 0.1313; c.allBytes = 0.008881; c.allFrames = 0.03054; c.beside = 0.7925; c.readGBs = 6.609; c.readPower = 1.001; c.readFrameUs = 1.852; c.uploadGBs = 7.244; c.eachMs = 0.1609; c.fixedMs = 1.888; c.lentMs = 2.099; c.cpuByte = 0.1935; c.cpuLiteral = 1.192; c.cpuSequence = 10.15; c.cpuCopied = 0.2648; c.cpuFrameUs = 1.264; c.cpuPower = 1.001; c.further = 0.1196; }
    else if(nearest == 1){ c.batch = 0.04272; c.literals = 0.1028; c.sequences = 0.5516; c.copied = 0.007689; c.frameBytes = 0.0021; c.allLiterals = 0.009127; c.allSequences = 0; c.allBytes = 0.01243; c.allFrames = 0.09151; c.beside = 0.1295; c.readGBs = 40; c.readPower = 1.001; c.readFrameUs = 1.598; c.uploadGBs = 10.47; c.eachMs = 0.3599; c.fixedMs = 1.223; c.lentMs = 2.898; c.cpuByte = 0.1379; c.cpuLiteral = 0.8492; c.cpuSequence = 7.229; c.cpuCopied = 0.1887; c.cpuFrameUs = 0.9005; c.cpuPower = 0.9253; c.further = 0.1829; }
    else if(nearest == 2){ c.batch = 0.07431; c.literals = 0.1002; c.sequences = 0.5075; c.copied = 0.009245; c.frameBytes = 0.0007299; c.allLiterals = 0.01836; c.allSequences = 0; c.allBytes = 0.008208; c.allFrames = 0; c.beside = 0.1295; c.readGBs = 14.99; c.readPower = 0.6212; c.readFrameUs = 0.2979; c.uploadGBs = 21.56; c.eachMs = 0.3731; c.fixedMs = 1.133; c.lentMs = 0; c.cpuByte = 0.1204; c.cpuLiteral = 0.7415; c.cpuSequence = 6.313; c.cpuCopied = 0.1648; c.cpuFrameUs = 0.7863; c.cpuPower = 0.9867; c.further = 0.2886; }
    else if(nearest == 3){ c.batch = 0.04841; c.literals = 0.07716; c.sequences = 0.6351; c.copied = 0.01991; c.frameBytes = 0.0001846; c.allLiterals = 0.06444; c.allSequences = 0.005938; c.allBytes = 0.003215; c.allFrames = 0.00271; c.beside = 0.1295; c.readGBs = 40; c.readPower = 1.001; c.readFrameUs = 5.881; c.uploadGBs = 24.14; c.eachMs = 0; c.fixedMs = 0.518; c.lentMs = 0.518; c.cpuByte = 0.06317; c.cpuLiteral = 0.3891; c.cpuSequence = 3.312; c.cpuCopied = 0.08645; c.cpuFrameUs = 0.4126; c.cpuPower = 1.001; c.further = 0.3164; }
    if(c.measured && computeMajor == 8 && c.ghz < 2){ c.unsureOnce = 0.30; c.hopeCpuOnce = -0.10; }   // (the A100s: see there)
    return c;
}

inline void State::reset(){
    for(auto &s : learnt) for(auto &w : s) w.store(0, std::memory_order_relaxed);
    for(auto &s : seen) s.store(0, std::memory_order_relaxed);
    spentUs.store(0, std::memory_order_relaxed);
    lostUs.store(0, std::memory_order_relaxed);
    reads.store(0, std::memory_order_relaxed);
    busy.store(0, std::memory_order_relaxed);
    fixedUs[0].store(-1, std::memory_order_relaxed);
    fixedUs[1].store(-1, std::memory_order_relaxed);
}

inline void State::fixTimes(const double zeroMs, const double lentMs){
    fixedUs[0].store(zeroMs > 0 && zeroMs < 1e9 ? (int64_t)(zeroMs*1e3) : -1, std::memory_order_relaxed);
    fixedUs[1].store(lentMs > 0 && lentMs < 1e9 ? (int64_t)(lentMs*1e3) : -1, std::memory_order_relaxed);
}
}  // namespace
