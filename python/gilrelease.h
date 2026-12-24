// The GIL let go for as long as an object lives: GILRELEASE_NAMESPACE::GilReleased, for a scope or as pybind11's call_guard,
// in place of pybind11::gil_scoped_release (without that class's disassoc; in a subinterpreter that ends alone the thread
// sleeps too, though the process goes on). C++11.
//
// Define GILRELEASE_NAMESPACE before including this, a name of the library's own: several libraries with this header can be
// loaded in one process, each with a copy of its own, which it does not export.
//
// Once Python has begun to end, no thread but the one that ends it gets the GIL again: PyEval_RestoreThread does not return.
// From Python 3.13.8 on the thread sleeps in it until the process ends. Before that Python ends the thread (pthread_exit),
// for which glibc unwinds its stack: it runs the destructors of the C++ code the thread is in. gil_scoped_release takes the
// GIL back in such a destructor, which nothing may unwind through, so the process ended with "terminate called without an
// active exception" (exit code 134), after the program had done its work, when a daemon thread was in a call as it ended.
// Here the unwinding meets a destructor that never returns first, and the thread sleeps, as with a newer Python. It must not
// go on: the destructors after it would give back references to Python objects without the GIL. Where pthread_exit runs no
// C++ destructors (macOS) and on Windows (_endthreadex runs none either) the thread ends as before.
// Asking first whether Python is ending would not do: it can begin to right after.
//
// A thread that sleeps keeps what it holds: hold no lock that others need where the GIL is taken back
#ifndef GILRELEASE_H
#define GILRELEASE_H
#ifndef GILRELEASE_NAMESPACE
#error "define GILRELEASE_NAMESPACE, a name of the library's own, before including gilrelease.h"
#endif
#include <Python.h>
#ifdef __GLIBC__
#include <unistd.h>
#endif

#if defined(__GNUC__) && !defined(_WIN32)
namespace GILRELEASE_NAMESPACE __attribute__((visibility("hidden"))) {
#else
namespace GILRELEASE_NAMESPACE {
#endif

#ifdef __GLIBC__
// (a function of its own, not inlined: its cleanup runs before the unwinding comes to the destructor that called it. A
// destructor and not a handler (catch): the C++ runtime ends the process when a thread that is being ended comes to a
// handler while it is in another one)
struct SleepUnlessBack {
    bool back;
    SleepUnlessBack() : back(false) {}
    ~SleepUnlessBack() { while (!back) pause(); }
    SleepUnlessBack(const SleepUnlessBack&) = delete;
    SleepUnlessBack &operator=(const SleepUnlessBack&) = delete;
};
__attribute__((noinline)) inline void takeGilBack(PyThreadState *state) {
    SleepUnlessBack sleep;
    PyEval_RestoreThread(state);
    sleep.back = true;
}
#else
inline void takeGilBack(PyThreadState *state) { PyEval_RestoreThread(state); }
#endif

class GilReleased {
    PyThreadState *state;
public:
    // (with the GIL held)
    GilReleased() : state(PyEval_SaveThread()) {}
    ~GilReleased() { takeGilBack(state); }
    GilReleased(const GilReleased&) = delete;
    GilReleased &operator=(const GilReleased&) = delete;
};

}
#endif
