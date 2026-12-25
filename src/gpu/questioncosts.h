#ifndef CPPZARR_QUESTIONCOSTS_H
#define CPPZARR_QUESTIONCOSTS_H
#include <algorithm>
#include <chrono>
#include <mutex>
#include <vector>
// (hidden as in gpureadzarr.cpp)
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif

namespace gpuaskwhen {

// What a question takes: the middle one of the last five that are less than 5 s old (the lower one of two), 0: there was none. The lender takes the same figure off the read's own
// way (python/threads_at_rest.h, Questions::last): the two must go by one rule, and the scene "costs" of python/tests/threads_walk.py asks both. (A file of its own for that: it needs
// nothing else of the library.) One difference is left: a question that ended with OthersRun after Python was asked counts there and not here, where nothing tells it from those that the
// lender turned down itself, in next to no time. While such ones are among the last five the two figures can differ, either way: with quick ones a loan can hold the program's other threads up for longer than it gains,
// by up to what a question takes, at each such loan
class Costs {
public:
    using Time = std::chrono::steady_clock::time_point;
    double last(const Time now) const {
        const std::lock_guard<std::mutex> g(m);
        std::vector<double> took;
        for(const One &o : all) if(o.there && now-o.at < std::chrono::seconds(5)) took.push_back(o.ms);
        std::sort(took.begin(), took.end());
        return took.empty() ? 0 : took[(took.size()-1)/2];
    }
    void took(const double ms, const Time now){
        const std::lock_guard<std::mutex> g(m);
        One &o = all[next++%5];
        o.there = true;
        o.ms = ms;
        o.at = now;
    }
private:
    struct One { bool there = false; double ms = 0; Time at; };
    mutable std::mutex m;
    One all[5];
    unsigned next = 0;
};

}

#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
