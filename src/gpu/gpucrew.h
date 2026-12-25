#ifndef GPUCREW_H
#define GPUCREW_H
// What the forecasts of gpuask.h go by: who decodes the chunks of a GPU read that go to the CPU, and the clock that the prices are
// for. Nothing else here
#include <algorithm>
#include <cmath>
#include <cstdint>
// (hidden: see gpureadzarr.cpp. The table below would be exported)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif

namespace gpuask {

// Whether several threads decode one chunk's Blosc blocks when the CPU decodes a part. THE one switch: it goes with the reader that does so
constexpr bool ThreadsShareAChunk = true;

// Who decodes on the CPU: the threads the call may use, all of them, and the pieces that one thread decodes as a whole: the chunks, or, where
// threads share a chunk, `blocks`: the pieces as the reader counts them, a chunk that it gives to one thread as one (0: it shares none of
// them). It has to be the reader's own rule that counts: not every chunk of Blosc's is shared. No more threads work than there are pieces, which the forecast sees
// to: they never come here already cut to the chunks, or a read of few chunks with many blocks would be told as slow as with one
struct Crew { int cpus; double units; };
inline Crew threadsFor(const int threads, const uint64_t chunks, const uint64_t blocks, const bool share = ThreadsShareAChunk){
    return {std::max(1, threads), (double)std::max<uint64_t>({chunks, share ? blocks : 0, 1})};
}

// The cards whose prices were measured: what each names, its clock (CU_DEVICE_ATTRIBUTE_CLOCK_RATE/1e6, the same whatever it runs at now) and its
// multiprocessors (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), and the clock in GHz that its times were taken at
struct PricedCard { int computeMajor; double named; int multiprocessors; double priced; };
inline const PricedCard* pricedCards(int &n){
    static const PricedCard cards[] = {
        {7, 1.455, 80, 1.335},   // TITAN V
        {8, 1.41, 108, 1.41},    // A100, 40 and 80 GB
        {8, 2.505, 142, 2.715},  // RTX 6000 Ada
        {10, 1.965, 148, 1.965}, // B200
    };
    n = (int)(sizeof(cards)/sizeof(cards[0]));
    return cards;
}
// The clock in GHz to tell a card's times with:
// 1. A measured card: the clock its prices were taken at.
// 2. A slice of one, with its clock and another number of multiprocessors: the clock it names, scaled by its share of the multiprocessors (half, where
//    their number could not be read).
// 3. Any other card: the clock it names, for borrowforecast.h's general prices.
// Only 1 counts as measured: borrowforecast.h takes a clock within 2 % of a priced one for a measured card's, so 2 and 3 are told 5 % lower, once or
// twice, where they lie within 3 % of one (80 of 142 multiprocessors at 2.505 come to 1.411; no card here names 1.335 or 2.715)
inline double pricedClock(const int computeMajor, const double named, const int multiprocessors){
    int n = 0;
    const PricedCard* const cards = pricedCards(n);
    const PricedCard* own = nullptr;
    for(const PricedCard* c = cards; c < cards+n && !own; c++) if(c->computeMajor == computeMajor && std::fabs(c->named-named) < 0.003) own = c;
    if(own && multiprocessors == own->multiprocessors) return own->priced;
    // (borrowforecast.h takes no clock of 0.1 or less, nor of 10 or more)
    if(!own && !(named > 0.11 && named < 10)) return named;
    double ghz = !own ? named : std::max(0.11, named*(multiprocessors > 0 ? (double)multiprocessors/own->multiprocessors : 0.5));
    for(int i = 0; i < n; i++) if(cards[i].computeMajor == computeMajor && std::fabs(cards[i].priced-ghz) < 0.03*ghz){ ghz *= 0.95; i = -1; }
    return ghz;
}

}  // namespace gpuask
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
