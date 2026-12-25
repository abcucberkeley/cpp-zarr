// StepTimes alone, by arithmetic: no Python, no thread, no clock. Loops of made-up steps, each longer or shorter by so much with the loan (at its end, or in the step after it)
#include "steptimes.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

static int bad = 0;
static void check(const bool yes, const char *what, const double is) {
    std::printf("%s %s: %.3f\n", yes ? "ok    " : "FAILED", what, is);
    bad += !yes;
}
struct Rng { uint64_t r; double next() { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return (r >> 11)/9007199254740992.; } };
struct Loop {
    double base = 16, by = 0, saves = 7, noise = .02;
    // of each group of so many steps the first so many are so many times as long
    int group = 1, longOnes = 0;
    double times = 1;
    // the change shows in the step after
    bool later = false;
    // from the first step after StepTimes has said so on, it is by so much instead; only the 600 steps from there count then
    StepTimes::Is changesAt = StepTimes::Free;
    double to = 0;
    // every so many steps the program does something else for 2 s, which does not count here
    int pauses = 0;
    // only each so-manyth step's loan does by, as only that one holds somebody up: the others save what a loan saves
    int each = 1;
    // all times are so many times as long
    double scale = 1;
};
// How long the loops take with the loans that StepTimes lets through, without any, and with all of them: over every starting place or from one of them, with several orders, 600 steps each
struct Took { double with, without, all; };
static Took run(const Loop &l, const int one = -1) {
    Took sum{0, 0, 0};
    for (int place = one < 0 ? 0 : one; place < (one < 0 ? std::max({l.group, l.pauses, l.each}) : one+1); place++) for (int order = 0; order < 40; order++) {
        StepTimes s(order*104729+place+1);
        Rng r{(uint64_t)(place*100+order*7+13)};
        double t = 1e5;
        bool before = false, changed = l.changesAt == StepTimes::Free;
        for (int i = 0, n = 0; n < 600 && i < 6000; i++) {
            const bool may = s.begins(t);
            changed = changed || s.now() == l.changesAt;
            const double by = (i+place)%l.each ? -l.saves : changed && l.changesAt != StepTimes::Free ? l.to : l.by;
            const double x = l.scale*l.base*(1+l.noise*(r.next()-.5))*((i+place)%l.group < l.longOnes ? l.times : 1), y = x+((l.later ? before : may) ? l.scale*by : 0);
            if (may && (i+place)%l.each == 0) s.heldUp(l.scale*l.saves);
            before = may;
            t += y+(l.pauses && (i+place)%l.pauses == 0 ? 2000 : 0);
            if (!changed) continue;
            n++;
            sum.without += x;
            sum.with += y;
            sum.all += x+l.scale*by;
        }
    }
    return sum;
}
static double longer(const Loop &l, const int one = -1) { const Took t = run(l, one); return t.with/t.without; }
static double kept(const Loop &l) { const Took t = run(l); return (t.without-t.with)/(t.without-t.all); }

int main() {
    // a writer that waits for a disk after its turn: each loan makes the loop 3.8 ms longer; one that wants only its turns: 7 ms shorter
    Loop writer, poller;
    writer.by = 3.8;
    poller.by = -7;
    check(longer(writer) <= 1.02, "a loop that gets longer by each loan, every step alike: so many times as long", longer(writer));
    check(kept(poller) >= .9, "a loop that gets shorter: the share of it that is kept", kept(poller));
    for (const bool half : {true, false}) {
        double most = 0, mostFrom = 0, least = 9, mean = 0;
        int n = 0;
        for (const int g : {4, 5, 6, 7, 8, 10, 12, 14, 16}) for (const double times : {1.5, 3.}) {
            for (Loop *l : {&writer, &poller}) { l->group = g; l->longOnes = half ? g/2 : 1; l->times = times; }
            const double w = longer(writer), p = kept(poller);
            most = std::max(most, w);
            for (int place = 0; place < g; place++) mostFrom = std::max(mostFrom, longer(writer, place));
            least = std::min(least, p);
            mean += p;
            n++;
        }
        check(most <= (half ? 1.03 : 1.02), half ? "groups of 4 to 16 steps, half of them 1.5 or 3 times as long: the worst one so many times as long" : "one long step in each group: the worst one", most);
        check(mostFrom <= 1.035, "from its worst starting place", mostFrom);
        check(least >= (half ? .13 : .28), "the share kept in the worst one", least);
        check(mean/n >= (half ? .43 : .7), "on average", mean/n);
    }
    // a writer that has more to do: each loan makes a step 1.41 times as long. The bar for each shape, also from the moment where it turns into this after borrowing was found to help: 1.05
    Loop turns;
    for (const bool turned : {false, true}) {
        double most = 0;
        const auto look = [&](const int group, const int longOnes, const double times, const double noise) {
            Loop l;
            l.by = turned ? -7 : 6.6;
            if (turned) l.changesAt = StepTimes::Helps;
            l.to = 6.6;
            l.group = group;
            l.longOnes = longOnes;
            l.times = times;
            l.noise = noise;
            most = std::max(most, longer(l));
        };
        for (const double noise : {.02, .6}) look(1, 0, 1, noise);
        for (const int g : {4, 5, 6, 7, 8, 10, 12, 14, 16}) for (const double times : {1.5, 3.}) for (const int l : {1, g/2}) look(g, l, times, .02);
        check(most <= 1.05, turned ? "a heavier writer, once borrowing was found to help: the worst shape so many times as long" : "a heavier writer: the worst shape so many times as long", most);
    }
    // held up at each second loan, each third, fourth, fifth only, by as much as the heavier writer, and by three times as much
    for (const double by : {6.6, 20.}) {
        double most = 0;
        for (const int each : {2, 3, 4, 5}) for (int place = 0; place < each; place++) {
            Loop l;
            l.by = by;
            l.each = each;
            most = std::max(most, longer(l, place));
        }
        check(most <= 1.05, "held up at each second to fifth loan only, the worst starting place: so many times as long", most);
    }
    // it changes its ways right after StepTimes has decided: the 600 steps from there
    turns.changesAt = StepTimes::Helps;
    turns.by = -7;
    turns.to = 3.8;
    check(longer(turns) <= 1.03, "a loop that begins to get longer once it was found to get shorter: so many times as long from there", longer(turns));
    turns.group = 6;
    turns.longOnes = 3;
    turns.times = 1.5;
    check(longer(turns) <= 1.035, "the same in groups of 6", longer(turns));
    turns = {};
    turns.changesAt = StepTimes::HelpsNot;
    turns.by = 3.8;
    turns.to = -7;
    check(kept(turns) >= .63, "one that begins to get shorter once it was found to get longer: the share kept from there", kept(turns));
    // pauses
    for (const int often : {20, 50}) {
        writer = Loop();
        writer.by = 3.8;
        writer.pauses = often;
        check(longer(writer) <= 1.02, "a pause of 2 s every so many steps: so many times as long", longer(writer));
        poller = Loop();
        poller.by = -7;
        poller.pauses = often;
        check(kept(poller) >= .77, "the share kept", kept(poller));
        turns = Loop();
        turns.changesAt = StepTimes::Helps;
        turns.by = -7;
        turns.to = 3.8;
        turns.pauses = often;
        check(longer(turns) <= 1.035, "begins to get longer once it was found to get shorter", longer(turns));
    }
    // long steps and short ones, all alike
    {
        Loop slow, fast;
        slow.by = fast.by = 3.8;
        slow.scale = 16;
        fast.scale = .25;
        check(longer(slow) <= 1.02 && longer(fast) <= 1.02, "steps of 256 ms: so many times as long", longer(slow));
        slow.by = fast.by = -7;
        check(kept(slow) >= .9 && kept(fast) >= .9, "the share kept", kept(slow));
    }
    // what it asks for: a fifth of what the step gains by itself
    Loop some;
    some.noise = .002;
    some.by = -.27*some.saves;
    check(kept(some) >= .85, "shorter by 0.27 of a step's gain: the share kept", kept(some));
    some.later = true;
    check(kept(some) >= .85, "the same, where it shows in the step after", kept(some));
    some.later = false;
    some.by = -.13*some.saves;
    check(kept(some) <= .1, "by 0.13", kept(some));
    // nobody held up: every step may
    {
        StepTimes s;
        int may = 0;
        for (int i = 0; i < 1000; i++) may += s.begins(1e5+i*16);
        check(may == 1000 && s.now() == StepTimes::Free, "nobody held up: steps that may, of 1000", may);
    }
    // its thread's steps alone count, and another one does not do it meanwhile, until the first has made none for 5 s
    {
        StepTimes s;
        double t = 1e5;
        int other = 0;
        for (int i = 0; i < 100 && s.now() != StepTimes::Helps; i++) {
            const bool may = s.begins(t, 1);
            if (may) s.heldUp(7);
            if (s.now() == StepTimes::Trying) other += s.begins(t+1, 2);
            t += may ? 9 : 16;
        }
        check(s.now() == StepTimes::Helps && !other && s.begins(t, 2), "another thread's steps between its own: of them, those that may", other);
        for (int i = 0; i < 10; i++) s.begins(t += 600, 1);
        check(s.now() == StepTimes::Free, "later it begins anew", s.now());
        s.heldUp(7);
        s.begins(t += 10, 1);
        s.begins(t += 5001, 3);
        check(s.now() == StepTimes::Free, "a thread that makes no more steps in the middle", s.now());
    }
    // pairs that say yes and no in turn (of 6 and 7 steps, and before the first the one that held somebody up): not known, so nothing for five times as long, and then anew
    {
        StepTimes s;
        double t = 1e5;
        bool may = s.begins(t);
        s.heldUp(7);
        int pair = 0, left = 7;
        while (s.now() == StepTimes::Trying && pair < 20) {
            may = s.begins(t += may ? pair%2 ? 20 : 9 : 16);
            if (!--left) left = ++pair%2 ? 7 : 6;
        }
        check(s.now() == StepTimes::NotKnown && pair == 8, "pairs that say yes and no in turn: how many", pair);
        const double since = t;
        while (!s.begins(t += 1) && t < since+90000) {}
        check(std::abs(t-since-5*(since-1e5)) < 2, "not known: ms without, for each that it took", (t-since)/(since-1e5));
    }
    // a gain that is little beside a step of 64 ms: below a twentieth nothing is lent, and what is lost by that is less than a twentieth; above it as ever
    for (const double gains : {1., 3., 4.}) {
        Loop w, p;
        w.base = p.base = 64;
        w.saves = p.saves = w.by = gains;
        p.by = -gains;
        check(longer(w) <= 1.01, "steps of 64 ms, each loan holds them up by as much as it gains, 1, 3 or 4 ms: so many times as long", longer(w));
        const Took t = run(p);
        check(t.with/t.all <= 1.05, "each loan makes them so much shorter: so many times as long as with all loans", t.with/t.all);
        check(gains < 64/20. ? kept(p) < .1 : kept(p) > .85, "the share kept", kept(p));
    }
    // next to no gain: no, whatever the steps do, and that lasts twenty times as long as the trial; none at all, with which nobody calls it: no trial that never ends
    for (const double gains : {.1, 1e-9, 0.}) {
        StepTimes s;
        double t = 1e5;
        int loans = 0;
        for (int i = 0; i < 1300; i++, t += 16) if (s.begins(t)) {
            loans++;
            s.heldUp(gains);
        }
        check(gains > 0 ? loans < 100 : loans < 800, gains > 0 ? "next to no gain: loans in 1300 steps" : "none at all", loans);
    }
    // every step alike: no, for twenty times as long as that took
    {
        StepTimes s;
        double t = 1e5;
        s.begins(t);
        s.heldUp(7);
        while (s.now() == StepTimes::Trying) s.begins(t += 16);
        const double since = t;
        while (!s.begins(t += 1) && t < since+90000) {}
        check(std::abs(t-since-20*(since-1e5)) < 2, "no gain at all: ms without, for each that it took", (t-since)/(since-1e5));
    }
    std::printf(bad ? "FAILED: %d\n" : "all as it must be\n", bad);
    return bad != 0;
}
