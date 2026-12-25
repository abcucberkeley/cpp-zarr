#ifndef PYTHON_STEP_TIMES_H
#define PYTHON_STEP_TIMES_H
#include <algorithm>
#include <cstdint>

// Whether a loop gets shorter by something that shortens its steps, but holds other threads up. No look at those tells: one that may go on again can then wait for a disk or for another library's
// threads, and the loop for that. The time from one step's beginning to the next one's does. Each step may do it until one has held somebody up. Then come pairs of three steps with it and three
// without, in an order drawn for each pair, and before every second pair one step more, so that no rhythm of the loop's own (each sixth step a long one) fits them. The first of each three has what
// the one before left behind in it, and does not count. A pair says that it helps where that saves a fifth of what one such step gains by itself. Three more that say so than do not: it goes on for
// three times as long as all this took. One more that does not: not for twenty times as long. Neither after eight pairs: not known, and so not for five times as long. Then all begins anew.
// (A loop of long steps and short ones can make a pair say anything: so little is needed for no, and no lasts long. Multiples: with a fixed time a program of long steps would be at it all the
// while, and one of short steps that changes its ways be held up for long.) Milliseconds in, yes or no out: no clock, no lock, no Python
class StepTimes {
public:
    enum Is { Free, Trying, Helps, HelpsNot, NotKnown };
    explicit StepTimes(const uint64_t order = 1) : drawn(order) {}
    // As a step begins, now: may it? who: the number of its thread. The steps of one count, until it has made none for 5 s
    bool begins(const double now, const uint64_t who = 0) {
        const bool other = who != of;
        if (other && is != Free && now-at < Gone) return is == Helps;
        const double took = std::min(now-at, most);
        of = who;
        at = now;
        passed += took;
        if (other || (is != Trying && passed >= until)) is = Free;
        if (is == Trying) counts(took);
        return is == Trying ? with() : is == Free || is == Helps;
    }
    // The step that began last did it, and held somebody up. gains: by how much it was itself shorter for that
    void heldUp(const double gains) {
        if (is != Free) return;
        is = Trying;
        from = passed;
        most = 20*gains;
        least = gains/5*(Block-1);
        lead = pairs = 0;
        next();
        step = -1;
    }
    Is now() const { return is; }

private:
    enum { Block = 3, For = 3, Against = 1, Pairs = 8 };
    static constexpr double Gone = 5000;
    bool with() const { return first == (step < Block); }
    void next() {
        drawn = drawn*6364136223846793005u+1442695040888963407u;
        first = drawn >> 63;
        step = -(pairs%2);
        sum[0] = sum[1] = 0;
    }
    // (step -1: the one that held somebody up, or the one more)
    void counts(const double took) {
        if (step > 0 && step%Block) sum[with()] += took;
        if (++step < 2*Block) return;
        lead += sum[0]-sum[1] > least ? 1 : -1;
        if (++pairs < Pairs && lead < For && lead > -Against) return next();
        is = lead >= For ? Helps : lead <= -Against ? HelpsNot : NotKnown;
        until = passed+(passed-from)*(is == Helps ? 3 : is == HelpsNot ? 20 : 5);
    }
    Is is = Free;
    bool first = false;
    int step = 0, lead = 0, pairs = 0;
    // (passed: all steps' time, of each no more than most: a pause to save something or to check it says nothing. Where one step gains less than a twentieth of itself, all count alike, and it does not help)
    double at = -1e300, passed = 0, from = 0, until = 0, most = 0, least = 0, sum[2] = {0, 0};
    uint64_t of = 0, drawn;
};
#endif
