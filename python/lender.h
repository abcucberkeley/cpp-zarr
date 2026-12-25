#ifndef PYTHON_LENDER_H
#define PYTHON_LENDER_H
// The two Python functions with which a GPU read borrows idle memory in the middle of the call (Scratch::Lender: the
// library's struct says when), for the binding of the read. The same file in cpp-zarr and in cpp-tiff.
//   lend(box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still, alone)   offers: ((bytes, pieces, ms), ...), the fastest
//     first; restReads, onlyLook: the library's (-1: its struct has no such field); caller: the thread that called it;
//     still: for less than how many milliseconds other Python threads may stand still for this read, see threads_at_rest.h;
//     alone(question): called before anything else but the look at Python's count of its threads: whether all threads other than caller wait (threads_at_rest.h), or, with None, no other
//     interpreter is there whose threads that count leaves out;
//     -> 0 or None: nothing; -1: nothing now, but a piece fits a part that has been read; or (-1, bytes): the same, and how many bytes such a piece has;
//     -2: nothing, as asking is not worth it now (OthersRun in gpureadzarr.h); or (k, ((address, bytes), ...)): offers[k-1], with its
//     pieces. What it takes is in box (a list) from before it asks an allocator for it, so that an exception at any point leaves the block to be
//     found there. Or a function plan(go): other Python threads are there, see hold below
//   back(box, state, reason)   gives back, or after MayRun keeps, everything in box, and takes each block out of it once that is done
// The binding's lender=(lend, back[, kind[, when]]): kind, which allocator is asked (0 to 3: the library's pauses after questions in vain are apart); when, 0 (left out):
// where borrowing is faster, 1: wherever there is an offer, 2: only where the read would fail
// The library calls both on a thread of its own, on which Python runs no signal handler, while the calling thread waits inside the
// library without the GIL. (Python before 3.13.8 ends the other threads as it shuts down, where they ask for the GIL; later ones let them wait there for good: no destructor in here
// uses Python without the GIL.) Around the two, here and not in Python, where one failing line would skip the next:
// - no garbage collection starts from the first step with the GIL to the last one, and until the blocks are back: a finalizer is the program's code, and may
//   wait for a lock that the calling thread holds, which waits in the library for this one. gc's threshold is 0 meanwhile, for the whole process, and
//   gc.isenabled() stays as it is: CuPy's pool switches collection off and back at each request, and would undo a switch, or keep it
//   (that ends before its time where a thread calls gc.set_threshold itself during a question, or where another library's module with this file in it had set the 0 first and is
//   done first: each module counts its own questions. A lend or back that does not return then is for ending, see below)
// - no exception leaves either of them, of whatever class: what lend had taken goes back, and the read goes on as without lend. Its
//   text is asked for only then: that can be the program's code
// - back is called once more where it raised or left a block in box; what is left then is kept for the life of the process
// - lend and back have a second each (ending): code of the program's that runs on their thread after all, a finalizer or a hook of the interpreter's, may wait for the calling
//   thread. Then the read goes on without them, the thread that was left behind gives back what it took once it can, and no read of the process borrows any more. Beside an audit
//   hook nobody is asked at all
// - what threading.current_thread() leaves of a thread that Python did not start is taken out again (up to Python 3.12 it stays)
// Beside other Python threads a block is lent only while none of them can run: all of them wait, in calls that they cannot leave without the GIL,
// and one more thread, the keeper, has the GIL from that look until the block is back
#include <pybind11/pybind11.h>
#include "gilrelease.h"
#include "threads_at_rest.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(__GLIBCXX__)
#include <cxxabi.h>
#endif
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

// (this module's own, as pybind11's types are)
namespace {

inline bool pythonIsEnding() {
#if PY_VERSION_HEX >= 0x030D0000
    return Py_IsFinalizing();
#else
    return _Py_IsFinalizing();
#endif
}

// The built-in functions of gc and the threading module, looked up once, as this module is imported: nothing is imported on the
// library's thread (an import takes locks that the calling thread may hold), and a program that replaces gc.disable changes nothing.
// (PyGC_Disable is there only since Python 3.10)
struct LenderPython {
    PyObject *gcDisable = nullptr, *gcEnable = nullptr, *gcIsOn = nullptr, *gcGet = nullptr, *gcSet = nullptr, *zero = nullptr, *threading = nullptr;
    static LenderPython &get() { static LenderPython p; return p; }
    void find() {
        pybind11::module_ gc = pybind11::module_::import("gc");
        gcDisable = pybind11::object(gc.attr("disable")).release().ptr();
        gcEnable = pybind11::object(gc.attr("enable")).release().ptr();
        gcIsOn = pybind11::object(gc.attr("isenabled")).release().ptr();
        gcGet = pybind11::object(gc.attr("get_threshold")).release().ptr();
        gcSet = pybind11::object(gc.attr("set_threshold")).release().ptr();
        zero = pybind11::make_tuple(0).release().ptr();
        threading = pybind11::module_::import("threading").release().ptr();
        if (!AtRest::find()) throw pybind11::error_already_set();
    }

    // From here on no collection starts by itself. first: this read's thread was not in yet. With the GIL, as all below: plain numbers do (a free-threaded Python has it on
    // with this module)
    void hold(bool first) {
        if (first) holds++;
        const Off off(*this);
#if PY_VERSION_HEX >= 0x030C0000
        // (one that is due already would run at the next line of Python, whatever the threshold, on 3.12 also one of another thread's: this drops it, as collection is off)
        if (PyErr_CheckSignals()) PyErr_Clear();
#endif
        // (0 already: another read's thread is in, or the program's own, which stays)
        PyObject *now = threshold();
        if (now && PyObject_IsTrue(now) == 1) {
            std::swap(noted, now);
            Py_XDECREF(PyObject_CallObject(gcSet, zero));
        }
        Py_XDECREF(now);
        PyErr_Clear();
    }
    // The last one out: the threshold as it was, unless the program has set one since
    void letGo() {
        if (holds > 0 && --holds == 0) giveBack();
    }
    // In a forked child, which has none of the threads that were in
    void forked() {
        AtRest::forked();
        States::find(true);
        if (holds) giveBack();
        holds = 0;
    }
    // Collection switched off for the lines that change the threshold, in one hold of the GIL, on every version: get_threshold and set_threshold make tuples, which could
    // start a collection, or have one marked as due
    struct Off {
        const LenderPython &p;
        const bool on;
        explicit Off(const LenderPython &p) : p(p), on(quiet(p.gcIsOn)) { if (on) quiet(p.gcDisable); }
        ~Off() { if (on) quiet(p.gcEnable); }
        Off(const Off&) = delete;
        Off& operator=(const Off&) = delete;
    };

private:
    // (how many are in, and gc's threshold as the first one found it)
    int holds = 0;
    PyObject *noted = nullptr;

    // (only where it is still 0: one that the program has set meanwhile stays. A program that sets the threshold to 0 itself during a question gets the old one back, and one that reads
    // it then, to set it again later, leaves collection off)
    void giveBack() {
        if (!noted) return;
        const Off off(*this);
        PyObject *now = threshold(), *back = now && PyObject_IsTrue(now) == 0 ? PyTuple_Pack(1, noted) : nullptr;
        if (back) Py_XDECREF(PyObject_CallObject(gcSet, back));
        Py_XDECREF(back);
        Py_XDECREF(now);
        Py_CLEAR(noted);
        PyErr_Clear();
    }
    // gc's threshold, the first of the three, or null with an exception
    PyObject *threshold() const {
        PyObject *all = PyObject_CallObject(gcGet, nullptr), *one = all && PyTuple_Check(all) && PyTuple_GET_SIZE(all) ? PyTuple_GET_ITEM(all, 0) : nullptr;
        Py_XINCREF(one);
        Py_XDECREF(all);
        return one;
    }
    static bool quiet(PyObject *f) {
        // f(), a built-in of gc; whether it returned something true
        PyObject *r = PyObject_CallObject(f, nullptr);
        const bool yes = r && PyObject_IsTrue(r) == 1;
        Py_XDECREF(r);
        PyErr_Clear();
        return yes;
    }
};

// Fields and reasons that the library's struct may not have yet
template <class N> auto restReadsOf(const N &n, int) -> decltype((long long)n.restReads) {
    return n.size >= (size_t)(reinterpret_cast<const char*>(&n.restReads+1)-reinterpret_cast<const char*>(&n)) ? (long long)n.restReads : -1;
}
template <class N> long long restReadsOf(const N &, long) { return -1; }
template <class N> auto onlyLookOf(const N &n, int) -> decltype((bool)n.onlyLook) {
    return n.size >= (size_t)(reinterpret_cast<const char*>(&n.onlyLook+1)-reinterpret_cast<const char*>(&n)) && n.onlyLook;
}
template <class N> bool onlyLookOf(const N &, long) { return false; }
template <class N> auto zeroMsOf(const N &n, int) -> decltype((double)n.zeroMs) {
    return n.size >= (size_t)(reinterpret_cast<const char*>(&n.zeroMs+1)-reinterpret_cast<const char*>(&n)) ? n.zeroMs : -1;
}
template <class N> double zeroMsOf(const N &, long) { return -1; }
template <class L, class F> auto setEnding(L &l, F f, int) -> decltype((void)(l.ending = f)) { l.ending = f; }
template <class L, class F> void setEnding(L &, F, long) {}
template <class S> constexpr auto endingOf(int) -> decltype((uint64_t)S::Ending) { return S::Ending; }
template <class S> constexpr uint64_t endingOf(long) { return S::Threw; }
template <class S> constexpr auto othersRunOf(int) -> decltype((uint64_t)S::OthersRun) { return S::OthersRun; }
template <class S> constexpr uint64_t othersRunOf(long) { return S::NoReason; }
template <class S> constexpr auto unreadOf(int) -> decltype((uint64_t)S::Unread) { return S::Unread; }
template <class S> constexpr uint64_t unreadOf(long) { return S::NoReason; }

// Whether this thread has the GIL. (PyGILState_Check, but that says yes to every thread once the process has had another interpreter. Up to Python 3.11 no on a thread that is at work in another one)
inline bool haveGil() {
#if PY_VERSION_HEX >= 0x030D0000
    const PyThreadState *const now = PyThreadState_GetUnchecked();
#else
    const PyThreadState *const now = _PyThreadState_UncheckedGet();
#endif
    return now && now == PyGILState_GetThisThreadState();
}

// The way to the GIL for threads that are new to Python. Once Python has ended, a state for such a thread would be made for an interpreter that is gone, which crashes;
// asking first whether Python ends does not help, as it can begin to, and be done, right after. So each of them counts itself in, looks whether the door is shut, and counts itself out once it has
// the GIL. A function of atexit's shuts the door and waits, without the GIL, for those on their way. (A thread that Python knows needs none of this: it is ended or sleeps as it asks for the GIL)
// (A module that is first imported in a function of atexit's comes too late for one of its own: it is to shut the door at once. In a second interpreter none has one: PyLender asks for nothing there.
// Left as it is, with pythonIsEnding alone: one that is first imported by a thread that a function of atexit's starts and waits for)
class Door {
public:
    static bool enter() {
        State &s = mine();
        s.onTheWay++;
        if (!s.shut) return true;
        s.onTheWay--;
        return false;
    }
    static void leave() { mine().onTheWay--; }
    // (each read asks this, with room too: no call of the system. A child forked behind the shut door does not borrow)
    static bool isShut() {
        const State *const s = last().load();
        return s && s->shut;
    }
    // For atexit, in the main interpreter only, with the GIL. False: one was still on its way after 5 s. (Each of them only waits for the GIL, which is let go here)
    static bool shuts() {
        State &s = mine();
        s.shut = true;
        if (!s.onTheWay) return true;
        const GILRELEASE_NAMESPACE::GilReleased without;
        const auto until = std::chrono::steady_clock::now()+std::chrono::seconds(5);
        while (s.onTheWay && std::chrono::steady_clock::now() < until) std::this_thread::sleep_for(std::chrono::microseconds(50));
#if PY_VERSION_HEX >= 0x030F0000
        // (no more states from here on. One that is being made needs no GIL, and is waited for without a limit, as Python's own end does for PyGILState_Ensure's)
        s.over = true;
        while (s.making) std::this_thread::sleep_for(std::chrono::microseconds(50));
#endif
        return !s.onTheWay;
    }
#if PY_VERSION_HEX >= 0x030F0000
    // The state of a thread that has entered, or null: there is no memory for it, or shuts has given up on that thread. Without the GIL
    static PyThreadState *makesState() {
        State &s = mine();
        s.making++;
        PyThreadState *const made = s.over ? nullptr : PyThreadState_New(PyInterpreterState_Main());
        s.making--;
        return made;
    }
#elif PY_VERSION_HEX < 0x030C0000 && !defined(_WIN32)
    // The state of a thread that has entered, or null: there is no memory for it. Without the GIL. No fork of this process comes in between: forks wait for it, see beforeFork
    static PyThreadState *makesState() {
        State &s = mine();
        const std::lock_guard<std::mutex> g(s.makes);
        // (once a process, and its children have it from there: before the first state is made, not as the module is imported)
        static bool heard = false;
        if (!heard) {
            heard = true;
            (void)pthread_atfork(beforeFork, afterFork, afterFork);
        }
        return PyThreadState_New(PyInterpreterState_Main());
    }
#endif
private:
    // (a forked child makes its own, open and with nobody on the way: it does not have those threads. As Questions' Hold does)
    struct State {
        const long process;
        std::atomic<int> onTheWay{0};
        std::atomic<bool> shut{false};
#if PY_VERSION_HEX >= 0x030F0000
        std::atomic<int> making{0};
        std::atomic<bool> over{false};
#elif PY_VERSION_HEX < 0x030C0000 && !defined(_WIN32)
        std::mutex makes;
        // (the one that forks and has makes)
        std::atomic<std::thread::id> forks{std::thread::id()};
#endif
        explicit State(const long p) : process(p) {}
    };
    static std::atomic<State*> &last() { static std::atomic<State*> s{nullptr}; return s; }
    static State &mine() {
        std::atomic<State*> &now = last();
#if defined(_WIN32)
        const long process = 0;
#else
        const long process = getpid();
#endif
        State *s = now.load();
        if (s && s->process == process) return *s;
        State *made = new State(process);
        if (now.compare_exchange_strong(s, made)) return *made;
        delete made;
        return *s;
    }
#if PY_VERSION_HEX < 0x030C0000 && !defined(_WIN32)
    // On the thread that forks, whoever's fork it is, right before it and right after it, there and in the child. Not for good: with tracemalloc on, a thread asks for the GIL as its state is made,
    // which the one that forks has. It then waits outside of Python's own lock, and the child is well. (About 0.3 s, less than the second of a question that is under way: see ending. Counted in turns,
    // for a process that was stopped meanwhile)
    static void beforeFork() {
        State *const s = last().load();
        if (!s || s->process != getpid()) return;
        for (int i = 0; i < 2500; i++) {
            if (s->makes.try_lock()) { s->forks = std::this_thread::get_id(); return; }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    static void afterFork() {
        State *const s = last().load();
        if (!s || s->forks.load() != std::this_thread::get_id()) return;
        s->forks = std::thread::id();
        s->makes.unlock();
    }
#endif
};

// The GIL on a thread of the library's, for PyGILState_Release, and the only place where one that is new to Python asks for it. False: Python is ending, or about to, and it must not ask, or there is no
// memory for its state (3.15 on, and before 3.12). A thread that Python knows is ended as it asks then (up to 3.13.7), or sleeps for good. (From Python 3.14 on one whose state is made as Python ends is let in, and
// then runs beside the end of everything it uses: that one goes to sleep here)
inline bool getGil(PyGILState_STATE &s) {
    const bool isNew = !PyGILState_GetThisThreadState();
    if (isNew) {
        if (!Door::enter()) return false;
        // (where atexit's function gave up, or never ran)
        if (pythonIsEnding()) { Door::leave(); return false; }
    }
#if PY_VERSION_HEX >= 0x030F0000 || (PY_VERSION_HEX < 0x030C0000 && !defined(_WIN32))
    // (PyGILState_Ensure counts such a thread, from Python 3.15 on, for as long as it makes its state, and Python does not end before none is counted. A child that is forked meanwhile has the count,
    // but not the thread, and its end never comes. So the state is made here, as PyGILState_Ensure makes it, for PyGILState_Release, and counted by the door, whose counts a child begins anew.
    // Before Python 3.12 a child that is forked just as a thread makes its state, for which that needs no GIL, waits for good for the lock that the thread had, up to 3.9.19, 3.10.14 and 3.11.9.
    // PyGILState_Ensure goes on to wait for the GIL, so that no fork could wait for it: here only the state's making is held against forks)
    if (isNew) {
        PyThreadState *const state = Door::makesState();
        // (none. For States one is being made from then on, and other threads count as they do beside that: fewer loans, never a wrong one)
        if (!state) { Door::leave(); return false; }
        PyEval_RestoreThread(state);
        s = PyGILState_UNLOCKED;
    }
    else
#endif
    s = PyGILState_Ensure();
    if (isNew) Door::leave();
#if PY_VERSION_HEX >= 0x030E0000
    // (asked with the GIL, without which Python cannot begin to end. From 3.15 on only one that no function of atexit's waited for, see Door, can come here as it ends)
    if (s == PyGILState_UNLOCKED && pythonIsEnding()) { PyEval_SaveThread(); for (;;) std::this_thread::sleep_for(std::chrono::hours(1)); }
#endif
    return true;
}

// The GIL for a scope, also on a thread that never had it: no where Python ends. Left without it where Python ended the thread as it asked for it
class Gil {
public:
    Gil() : isNew(!PyGILState_GetThisThreadState()), noted(isNew && States::begins()), got(getGil(s)) { if (isNew && got) States::done(noted); }
    ~Gil() {
        if (!got || !haveGil()) return;
        if (isNew) States::ends();
        PyGILState_Release(s);
    }
    explicit operator bool() const { return got; }
    Gil(const Gil&) = delete;
    Gil& operator=(const Gil&) = delete;
private:
    // (a state is made only for a thread that has none)
    const bool isNew, noted;
    PyGILState_STATE s = PyGILState_UNLOCKED;
    const bool got;
};

// Whether the program has an audit hook (sys.addaudithook), which runs on every thread and at calls of the allocators' own: once there it stays. With the GIL. (The arguments of an event are
// made only where there is a hook)
inline bool isAudited() {
    static bool yes = false;
    if (yes) return true;
    PyObject *(*const heard)(void*) = [](void *of) -> PyObject* { *static_cast<bool*>(of) = true; Py_RETURN_NONE; };
    if (PySys_Audit("lend", "O&", heard, static_cast<void*>(&yes))) PyErr_Clear();
    return yes;
}

template <class Scratch> class PyLender : public std::enable_shared_from_this<PyLender<Scratch>> {
public:
    // Each thread that is in it has a share, and the calling one: one that was left behind may use it long after the read. The last to let go has the GIL, or, as Python ends, leaves it
    // for good
    static std::shared_ptr<PyLender> make(const pybind11::object &lender, const pybind11::object &box, const pybind11::object &outs, const pybind11::object &kept) {
        return std::shared_ptr<PyLender>(new PyLender(lender, box, outs, kept), [](PyLender *p) { if (haveGil()) delete p; });
    }

private:
    // With the GIL, before the library is entered. lender: (lend, back[, kind[, when]]), the two numbers as in Scratch::Lender, None: nobody lends; box: an empty list; outs,
    // kept: the binding's keep and kept
    // (only for a read on the thread that ends Python, as a rule the main one: if Python ends while another thread is in lend or back, that one waits for the GIL for good, and the read goes on without it: see ending)
    PyLender(const pybind11::object &lender, const pybind11::object &boxIn, const pybind11::object &outsIn, const pybind11::object &keptIn)
        : who(lender), box(boxIn), outs(outsIn), kept(keptIn) {
        if (lender.is_none()) return;
        if (!PyTuple_Check(lender.ptr()) || PyTuple_GET_SIZE(lender.ptr()) < 2 || PyTuple_GET_SIZE(lender.ptr()) > 4 || !PyList_CheckExact(box.ptr()) || PyList_GET_SIZE(box.ptr())) {
            throw std::runtime_error("lender must be (lend, back[, kind[, when]]), with box an empty list");
        }
        // (as Python ends the library's thread would never get the GIL, and threads that Python has ended are not to be looked at: see PythonThreads. Whatever the kind: before all else)
        // (nor in a second interpreter: it has no door, and beside another interpreter no loan is given)
        if (pythonIsEnding() || Door::isShut() || PyInterpreterState_Get() != PyInterpreterState_Main() || never() || isAudited()) return;
        const pybind11::tuple t = pybind11::reinterpret_borrow<pybind11::tuple>(lender);
        if (t.size() > 2) l.kind = t[2].cast<uint64_t>();
        if (t.size() > 3) l.when = t[3].cast<uint64_t>();
        // (as in the library: no lender)
        if (t[0].is_none() || t[1].is_none() || l.kind > 3) return;
        caller = PyThread_get_thread_ident();
        AtRest::begin();
        States::find();
        time = OthersTime::begin();
        l.arg = this;
        l.lend = [](void *self, const typename Scratch::Need *need, typename Scratch::Piece *pieces) { return static_cast<PyLender*>(self)->lend(*need, pieces); };
        l.back = [](void *self, uint64_t state, uint64_t reason) { static_cast<PyLender*>(self)->back(state, reason); };
        setEnding(l, static_cast<bool (*)(void*)>([](void *self) { return static_cast<PyLender*>(self)->ending(); }), 0);
        given = true;
    }
    PyLender(const PyLender&) = delete;
    PyLender& operator=(const PyLender&) = delete;

public:
    // (settled by the calling thread, by Settled)
    ~PyLender() = default;

    struct Settled {
        PyLender &of;
        ~Settled() { of.settle(); }
    };

    // How long lend and back may take (a test sets it), and whether one took longer: then no read of this process borrows any more
    static std::atomic<double> &waitsMs() { static std::atomic<double> ms{1000}; return ms; }
    static std::atomic<bool> &never() { static std::atomic<bool> no{false}; return no; }

    // To go as the library has returned or thrown, before the calling thread asks for the GIL: a keeper that has it and has heard nothing, as where the library's thread was ended
    // before it gave the block back, lets it go
    struct Returned {
        PyLender &of;
        ~Returned() { if (!of.isLeft() && of.keeper.joinable()) of.tell(Scratch::MayRun, Scratch::Threw); }
    };

    // Before the library is entered: how many bytes it is to write. (Beside other threads each read counts for StepTimes from here on, whether it asks or not. Only once a loan has held somebody up, or while
    // reads are short of memory: it takes a call of the system)
    void writes(const uint64_t n) {
        bytes = n;
        if (given && time.others() && (Questions::hasHeldUp() || Questions::isShort())) loopGains = Questions::begins(n, caller);
    }

    // As the library has returned, before settle: a call that asked nothing. (Put off: see State in gpureadzarr.h)
    void over() {
        if (given && l.state == Scratch::NotAsked) time.over(l.reason == (uint64_t)Scratch::NoRoom || (l.reason && l.reason == (uint64_t)othersRunOf<Scratch>(0)), bytes);
    }

    // For Scratch::lender; null: nobody lends
    typename Scratch::Lender *lender() { return given ? &l : nullptr; }

    // Once the library has returned or thrown, with the GIL, or without it as Python ends: a block still out, as after the library's thread was ended or could not get
    // the GIL, is kept for good, and collection is as it was. No Python code runs here
    void settle() {
        if (!given) return;
        if (!isLeft() && keeper.joinable()) {
            // (it uses this object until it ends, without the GIL too, as where Python has ended this thread. lent and not told: the library's thread was ended before it gave the
            // block back, and what its work does with it is not known. A second guard: in every test the library's thread, or Returned, has told the keeper before)
            std::unique_ptr<GILRELEASE_NAMESPACE::GilReleased> without(haveGil() ? new GILRELEASE_NAMESPACE::GilReleased : nullptr);
            tell(Scratch::MayRun, Scratch::Threw);
            // (what it still has to do is Python's, and has its second too)
            bool ended = false;
            {
                std::unique_lock<std::mutex> g(signals->m);
                since = Questions::clock();
                for (polls = 0; !ended && !pythonIsEnding() && !isLong();) ended = signals->cv.wait_for(g, std::chrono::milliseconds(20), [&] { return signals->gone; });
            }
            if (ended) keeper.join();
            else {
                keeper.detach();
                turn = Left;
                if (!pythonIsEnding()) giveUp(AfterBack);
            }
        }
        if (!haveGil()) return;
        if (!isLeft() && time.isOpen()) {
            const LenderPython::Off off(LenderPython::get());
            time.confirm();
        }
        if (!isLeft() && refused) {
            Py_CLEAR(plan);
            PyList_SetSlice(box.ptr(), 0, PyList_GET_SIZE(box.ptr()), nullptr);
        }
        // (a thread that was left behind has all else, and gives back what is out; the hold on collection is this one's to end)
        if (!isLeft() && PyList_GET_SIZE(box.ptr())) {
            stuck = true;
            if (wrong.empty()) say("back", "the library's thread ended with a block out");
            keepBox();
        }
        collect();
        given = false;
    }

    // What became of the question, for the wrapper, after settle: (state, reason, ownBatches, batches, askMs, backMs, what went wrong in lend
    // or back or None, whether a block could not be given back and is kept, whether back raised, or lend a TypeError, AttributeError, NameError or
    // LookupError: an allocator is not as the wrapper knows it, whether the keeper let the GIL go before the block was back, whether a thread was left behind: 0, 1 in lend, 2 in back,
    // with the block still out, 3 after it)
    pybind11::tuple outcome() const {
        // (what else there is a thread that was left behind may still write)
        if (isLeft()) return pybind11::make_tuple(l.state, endingOf<Scratch>(0), l.ownBatches, l.batches, l.askMs, l.backMs, pybind11::none(), false, false, false, (int)tooLong.load());
        return pybind11::make_tuple(l.state, wrong.empty() ? l.reason : (uint64_t)Scratch::Threw, l.ownBatches, l.batches, l.askMs, l.backMs,
                                    wrong.empty() ? pybind11::object(pybind11::none()) :
                                    pybind11::reinterpret_steal<pybind11::object>(PyUnicode_DecodeUTF8(wrong.data(), (Py_ssize_t)wrong.size(), "replace")), stuck, notKnown, waitedLong, 0);
    }

private:
    // (what current_thread() called on this thread leaves in threading._active, taken out as the last step. An entry that was there before is
    // of an earlier thread with the same id, the program's: it stays)
    class Trace {
    public:
        Trace() {
            active = PyObject_GetAttrString(LenderPython::get().threading, "_active");
            id = PyLong_FromUnsignedLong(PyThread_get_thread_ident());
            known = !active || !id || PyDict_Contains(active, id) != 0;
            PyErr_Clear();
        }
        ~Trace() {
            if (!haveGil()) return;
            if (!known && PyDict_Contains(active, id) == 1) PyDict_DelItem(active, id);
            PyErr_Clear();
            Py_XDECREF(active);
            Py_XDECREF(id);
        }
        Trace(const Trace&) = delete;
        Trace& operator=(const Trace&) = delete;
    private:
        PyObject *active = nullptr, *id = nullptr;
        bool known = true;
    };

    // From here on no collection starts by itself, whichever of this read's threads was first; and as it was
    void noCollection() {
        // (left behind: the calling thread has ended this read's hold, and nobody would end another one)
        if (isLeft()) return;
        LenderPython::get().hold(!holds);
        holds = true;
    }
    void collect() {
        if (holds) LenderPython::get().letGo();
        holds = false;
    }

    // None for a scope: made right after the GIL is taken, before anything at which Python could collect, and gone right before the GIL is let go. stay: until the block is
    // back, or the keeper has done its part
    struct NoCollection {
        PyLender &of;
        bool stay = false;
        explicit NoCollection(PyLender &p) : of(p) { of.noCollection(); }
        ~NoCollection() { if (!stay && haveGil()) of.collect(); }
        NoCollection(const NoCollection&) = delete;
        NoCollection& operator=(const NoCollection&) = delete;
    };

    // The exception that is set, if any, taken away, with everything its traceback holds
    struct Raised {
        PyObject *type = nullptr, *value = nullptr, *trace = nullptr;
        Raised() = default;
        void fetch() { PyErr_Fetch(&type, &value, &trace); }
        ~Raised() { if (!haveGil()) return; Py_XDECREF(trace); Py_XDECREF(value); Py_XDECREF(type); }
        Raised(const Raised&) = delete;
        Raised& operator=(const Raised&) = delete;
        // (by the class itself: a class of the program's can have such a name)
        bool isNotKnown() const {
            for (PyObject *c : {PyExc_TypeError, PyExc_AttributeError, PyExc_NameError, PyExc_LookupError}) if (PyErr_GivenExceptionMatches(type, c)) return true;
            return false;
        }
    };

    // Its class and text added to wrong
    void note(const char *where, const Raised &e) {
        std::string text = PyType_Check(e.type) ? reinterpret_cast<PyTypeObject*>(e.type)->tp_name : "an exception";
        if (PyObject *s = e.value ? PyObject_Str(e.value) : nullptr) {
            const char *u = PyUnicode_AsUTF8(s);
            if (u && *u) text += std::string(": ") + std::string(u).substr(0, 300);
            Py_DECREF(s);
        }
        PyErr_Clear();
        say(where, text);
    }
    void say(const char *where, const std::string &text) { wrong += (wrong.empty() ? "" : "; ") + std::string(where) + ": " + text; }

    // Everything in box into kept, which is kept for the life of the process, and out of box
    void keepBox() {
        while (const Py_ssize_t n = PyList_GET_SIZE(box.ptr())) {
            PyObject *o = PyList_GET_ITEM(box.ptr(), n-1);
            // (no memory for the entry: a reference that nobody ever drops does the same)
            if (kept.is_none() || PyList_Append(kept.ptr(), o)) Py_INCREF(o);
            PyErr_Clear();
            if (PyList_SetSlice(box.ptr(), n-1, n, nullptr)) { PyErr_Clear(); Py_INCREF(o); return; }
        }
    }

    // Everything in box given back, or after MayRun kept, by back; what is left after its second call is kept
    void giveBack(const uint64_t state, const uint64_t reason) {
        Raised e[2];
        for (int i = 0; i < 2 && (!i || PyList_GET_SIZE(box.ptr())); i++) {
            PyObject *r = PyObject_CallFunction(PyTuple_GET_ITEM(who.ptr(), 1), "OKK", box.ptr(), (unsigned long long)state, (unsigned long long)reason);
            e[i].fetch();
            Py_XDECREF(r);
        }
        if (PyList_GET_SIZE(box.ptr())) {
            if (state != Scratch::MayRun) stuck = true;
            keepBox();
        }
        for (const Raised &x : e) {
            if (!x.type) continue;
            // (whatever it is: the block may be lost, and so would be one of each further read)
            notKnown = true;
            note("back", x);
        }
        if (stuck && wrong.empty()) say("back", "it left a block");
    }

    uint64_t ask(const typename Scratch::Need &need, typename Scratch::Piece *pieces) {
        PyObject *offers = PyTuple_New((Py_ssize_t)need.count);
        for (uint64_t i = 0; offers && i < need.count; i++) {
            PyObject *o = Py_BuildValue("KKd", (unsigned long long)need.offers[i].bytes, (unsigned long long)need.offers[i].pieces, need.offers[i].ms);
            if (!o) { Py_CLEAR(offers); break; }
            PyTuple_SET_ITEM(offers, (Py_ssize_t)i, o);
        }
        static PyMethodDef def = {"alone", [](PyObject *self, PyObject *question) { return static_cast<PyLender*>(PyCapsule_GetPointer(self, nullptr))->alone(question); }, METH_O, nullptr};
        PyObject *self = PyCapsule_New(this, nullptr, nullptr), *alone = self ? PyCFunction_New(&def, self) : nullptr;
        const auto handle = [](void *p) { return (unsigned long long)reinterpret_cast<uintptr_t>(p); };
        PyObject *r = !offers || !alone ? nullptr :
                      PyObject_CallFunction(PyTuple_GET_ITEM(who.ptr(), 0), "OOKKKOKLikdO", box.ptr(), outs.ptr(), handle(need.stream), handle(need.context),
                                            handle(need.callerContext), offers, (unsigned long long)need.part, restReadsOf(need, 0), (int)onlyLookOf(need, 0), caller,
                                            still, alone);
        Py_XDECREF(alone);
        Py_XDECREF(self);
        Py_XDECREF(offers);
        uint64_t k = 0;
        if (r && PyCallable_Check(r)) { plan = r; return 0; }
        if (r && r != Py_None) k = answer(need, pieces, r);
        Py_XDECREF(r);
        return PyErr_Occurred() ? 0 : k;
    }

    // lend's alone: with the GIL in one hold
    PyObject *alone(PyObject *question) {
        if (question != Py_None ? !AtRest::look(question, caller) : AtRest::otherInterpreters()) { PyErr_Clear(); Py_RETURN_FALSE; }
        Py_RETURN_TRUE;
    }

    // Without the GIL: for less than how many milliseconds the other threads may stand still. False: for none of the offers, which needs no GIL to say
    bool mayAsk(const typename Scratch::Need &n) {
        return pays(n, time.work(zeroMsOf(n, 0), bytes));
    }
    bool pays(const typename Scratch::Need &n, const double work) {
        const double without = zeroMsOf(n, 0);
        // (no other Python thread: the library has held both ways against each other, and what asking costs is part of the time of the loans that it learns from. Once more here, no loan would
        // come that could show it that they have become faster. still: for threads that begin meanwhile)
        if (!time.others()) { still = mayStandStillFor(without, 0, -1, 0); return n.count; }
        // (the questions made alone count here too: dear ones put this off for up to 5 s, which is as without borrowing)
        double look = 0;
        // (a read that would fail asks in any case)
        if (!Questions::last(look) && without > 0) return false;
        // (a later part: its zeroMs begins with it)
        const double before = n.part ? 0 : time.before();
        saves = without-before;
        still = mayStandStillFor(without, before, work, look);
        // (a read that would fail asks in any case)
        if (!loopGains && without > 0) return false;
        for (uint64_t i = 0; i < n.count; i++) if (n.offers[i].ms < still) return true;
        return false;
    }

    // lend's answer read; an exception is set where it is none (ask leaves it set)
    uint64_t answer(const typename Scratch::Need &need, typename Scratch::Piece *pieces, PyObject *r) {
        if (PyLong_Check(r)) {
            const long n = PyLong_AsLong(r);
            if (n == -1 && !PyErr_Occurred()) says = unreadOf<Scratch>(0);
            if (n == -2) says = othersRunOf<Scratch>(0);
            if (n == 0 || n == -1 || n == -2) return 0;
        }
        // (-1, bytes): as -1, and how many bytes a piece would have held, for a library that wants to know. What is no such pair is read below, as if this were not
        // here (r came back from a call, so no exception was set before)
        if (PyTuple_Check(r)) {
            long no = 0;
            unsigned long long fits = 0;
            if (!PyArg_ParseTuple(r, "lK", &no, &fits)) PyErr_Clear();
            else if (no == -1) { says = unreadOf<Scratch>(0); pieces[0] = {nullptr, fits}; return 0; }
        }
        unsigned long long k = 0;
        PyObject *got = nullptr;
        if (!PyTuple_Check(r) || !PyArg_ParseTuple(r, "KO!", &k, &PyTuple_Type, &got)) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_TypeError, "an answer that is neither 0 nor (k, pieces)");
            return 0;
        }
        // (k beyond the offers goes on to the library, which has the block given back)
        if (k > need.count) { say("lend", "an answer that names no offer"); return k; }
        const Py_ssize_t n = PyTuple_GET_SIZE(got);
        if (!k || n > 8 || (uint64_t)n != need.offers[k-1].pieces) {
            PyErr_SetString(PyExc_ValueError, "an answer with other pieces than the offer it names");
            return 0;
        }
        for (Py_ssize_t i = 0; i < n; i++) {
            unsigned long long base = 0, bytes = 0;
            PyObject *p = PyTuple_GET_ITEM(got, i);
            if (!PyTuple_Check(p)) PyErr_SetString(PyExc_TypeError, "a piece that is not (address, bytes)");
            if (PyErr_Occurred() || !PyArg_ParseTuple(p, "KK", &base, &bytes)) return 0;
            pieces[i] = {reinterpret_cast<void*>(static_cast<uintptr_t>(base)), bytes};
        }
        return k;
    }

    // ---- Beside other Python threads: on a thread of its own, the keeper, lend's plan(go) prepares the request (context, stream, which piece) and
    // calls go, which is hold: from its look at the other threads until the block is back no line of Python runs and the GIL is never let go, so
    // that none of them can ask for memory meanwhile, whatever its code is

    // The numbers of counts, ((function, (path, ...)), ...): what each function returns, or what its dict has at each path
    static bool counted(PyObject *counts, std::vector<long long> &got) {
        got.clear();
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(counts); i++) {
            PyObject *f, *paths;
            if (!PyArg_ParseTuple(PyTuple_GET_ITEM(counts, i), "OO!", &f, &PyTuple_Type, &paths)) return false;
            PyObject *r = PyObject_CallObject(f, nullptr);
            if (r && !PyTuple_GET_SIZE(paths)) got.push_back(PyLong_AsLongLong(r));
            for (Py_ssize_t k = 0; r && k < PyTuple_GET_SIZE(paths); k++) {
                PyObject *path = PyTuple_GET_ITEM(paths, k), *at = r;
                for (Py_ssize_t d = 0; at && d < PyTuple_GET_SIZE(path); d++) at = PyDict_Check(at) ? PyDict_GetItemWithError(at, PyTuple_GET_ITEM(path, d)) : nullptr;
                if (!at && !PyErr_Occurred()) PyErr_SetObject(PyExc_KeyError, path);
                if (at) got.push_back(PyLong_AsLongLong(at));
            }
            Py_XDECREF(r);
            if (PyErr_Occurred()) return false;
        }
        return true;
    }

    // Why hold lent nothing
    enum : long { NotAtRest = -1, Changed = -2, NoPiece = -3, Disturbed = -4, KeepsNoMore = -5 };

    // go(takes, counts, before, look, grant, at, giver, miss, taken) -> the offer's number once its block is back, or, after MayRun, is to be kept; or why not
    // takes: the requests, ((number, function or None, by how much it changes each of the counts, address), ...), the first that serves; None, for
    // onlyLook: one that is known to serve. counts: see counted; before: what the first of them returned as the plan was made, or None. grant: the list that holds
    // the block. at(block): its address, or (address, 'Memory': any other word is not the GPU's own memory); or at: (at, asks, word), where asks(address), in C, puts into word.value, a
    // ctypes number, whether it is another kind of memory, and returns 0. giver(block): a function that gives it back;
    // None: it goes as grant is emptied. miss: the exception that says no such piece. taken: None, or a function that is called as soon as a
    // piece is there
    PyObject *hold(PyObject *args) {
        PyObject *takes, *counts, *before, *look, *grant, *at, *giver, *miss, *taken;
        if (!PyArg_ParseTuple(args, "O!O!OO!O!OOOO", &PyTuple_Type, &takes, &PyTuple_Type, &counts, &before, &PyTuple_Type, &look, &PyList_Type, &grant, &at, &giver, &miss, &taken)) return nullptr;
        if (keepsNoMore() || isLeft()) return PyLong_FromLong(KeepsNoMore);
        // (let go of once first: threads that were waiting for the GIL have their turn before the look, not in the middle of what follows)
        const auto begun = std::chrono::steady_clock::now();
        for (int i = 0;; i++) {
            since = Never;
            PyThreadState *s = PyEval_SaveThread();
            if (i) std::this_thread::sleep_for(std::chrono::microseconds(100));
            PyEval_RestoreThread(s);
            begins();
            if (AtRest::look(look, caller)) break;
            PyErr_Clear();
            if (std::chrono::steady_clock::now()-begun > std::chrono::milliseconds(1)) return PyLong_FromLong(NotAtRest);
        }
        std::vector<long long> was, is, want;
        for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(takes); i++) {
            unsigned long long number = 0, address = 0;
            PyObject *take, *changes;
            if (!PyArg_ParseTuple(PyTuple_GET_ITEM(takes, i), "KOO!K", &number, &take, &PyTuple_Type, &changes, &address)) return nullptr;
            if (!number || number > need->count || need->offers[number-1].pieces != 1) { PyErr_SetString(PyExc_ValueError, "a request for no offer"); return nullptr; }
            // (the request before found no piece: Python lines of its hook ran)
            if (i && !AtRest::look(look, caller)) { PyErr_Clear(); return PyLong_FromLong(NotAtRest); }
            if (!counted(counts, was)) return nullptr;
            if (before != Py_None) {
                // (all of it: as nothing has run since the look, the piece that was chosen is still there, and no request asks the device or empties the cache)
                PyObject *now = PyObject_CallObject(PyTuple_GET_ITEM(PyTuple_GET_ITEM(counts, 0), 0), nullptr);
                const int same = now ? PyObject_RichCompareBool(now, before, Py_EQ) : -1;
                Py_XDECREF(now);
                if (same < 0) return nullptr;
                if (!same) return PyLong_FromLong(Changed);
            }
            const bool looks = onlyLookOf(*need, 0);
            if (take == Py_None) {
                if (!looks) { PyErr_SetString(PyExc_ValueError, "a request that takes nothing"); return nullptr; }
                return lentOut(number, address, false);
            }
            PyObject *block = PyObject_CallObject(take, nullptr);
            if (!block) {
                if (miss == Py_None || !PyErr_ExceptionMatches(miss)) return nullptr;
                PyErr_Clear();
                continue;
            }
            const int bad = PyList_Append(grant, block);
            Py_DECREF(block);
            if (bad) return nullptr;
            if (taken != Py_None) {
                PyObject *r = PyObject_CallObject(taken, nullptr);
                if (!r) return nullptr;
                Py_DECREF(r);
            }
            // Was it alone? First the allocator's numbers, then the threads: a take can let the GIL go after all (a lock that another thread has, a finalizer
            // in C). Then the block goes back unused
            const bool counts_ = counted(counts, is), rests = counts_ && AtRest::look(look, caller);
            want = was;
            for (Py_ssize_t k = 0; k < PyTuple_GET_SIZE(changes) && k < (Py_ssize_t)want.size(); k++) want[k] += PyLong_AsLongLong(PyTuple_GET_ITEM(changes, k));
            const bool fine = !PyErr_Occurred() && rests && is == want && addressOf(at, block, address);
            Raised e;
            e.fetch();
            PyObject *back_ = giver == Py_None ? nullptr : PyObject_CallFunctionObjArgs(giver, block, nullptr);
            if (giver != Py_None && !back_) return nullptr;
            if (fine && !looks) {
                PyObject *done = lentOut(number, address, true);
                const bool early = waitTold();
                // (threads that have waited for the GIL since are known from now on, those of a C library's too)
                // (a loan for speed gains something: a read asks only then. One that a read cannot do without does not count for StepTimes)
                const double gains = saves-need->offers[number-1].ms;
                if (OthersTime::heldUp(caller, Questions::asksWhoWaits(bytes)) && gains > 0) Questions::heldUp(bytes, gains);
                if (!early && toldState == Scratch::MayRun) { Py_XDECREF(back_); return done; }
                const bool ok = giveQuick(grant, back_) && !PyList_SetSlice(box.ptr(), 0, PyList_GET_SIZE(box.ptr()), nullptr);
                Py_XDECREF(back_);
                if (!ok) { Py_XDECREF(done); return nullptr; }
                { std::lock_guard<std::mutex> g(signals->m); cleared = true; }
                signals->cv.notify_all();
                return done;
            }
            const bool ok = giveQuick(grant, back_);
            Py_XDECREF(back_);
            if (!ok) return nullptr;
            if (fine) return lentOut(number, address, false);
            if (e.type) { PyErr_Restore(e.type, e.value, e.trace); e.type = e.value = e.trace = nullptr; return nullptr; }
            return PyLong_FromLong(Disturbed);
        }
        return PyLong_FromLong(NoPiece);
    }

    // The block out of grant and back, with no line of Python. (CuPy before 14.3 waits here, with the GIL let go, for a thread that has the pool's lock and
    // waits for the GIL: none that waits where waits() saw it has it. And one lock of the allocators' can be held by a thread in C++ that needs no GIL: this
    // one then waits for it with the GIL kept, as every request of the program's for memory does)
    static bool giveQuick(PyObject *grant, PyObject *back_) {
        PyObject *r = back_ ? PyObject_CallObject(back_, nullptr) : nullptr;
        if (back_ && !r) return false;
        Py_XDECREF(r);
        return !PyList_SetSlice(grant, 0, PyList_GET_SIZE(grant), nullptr);
    }

    static bool addressOf(PyObject *at, PyObject *block, unsigned long long &address) {
        if (PyTuple_Check(at)) {
            PyObject *asks, *word;
            if (!PyArg_ParseTuple(at, "OOO", &at, &asks, &word) || !addressOf(at, block, address)) return false;
            PyObject *r = PyObject_CallFunction(asks, "K", address), *other = r && PyLong_Check(r) && !PyObject_IsTrue(r) ? PyObject_GetAttrString(word, "value") : nullptr;
            const bool gpu = other && PyObject_IsTrue(other) == 0;
            Py_XDECREF(other);
            Py_XDECREF(r);
            return gpu;
        }
        PyObject *r = PyObject_CallFunctionObjArgs(at, block, nullptr);
        const char *kind = "Memory";
        const bool ok = r && (PyTuple_Check(r) ? PyArg_ParseTuple(r, "Ks", &address, &kind) != 0 : (address = PyLong_AsUnsignedLongLong(r), !PyErr_Occurred()));
        const bool gpu = ok && std::string(kind) == "Memory" && address;
        Py_XDECREF(r);
        return gpu;
    }

    // The answer. out: with a block, which the library's thread hears at once
    PyObject *lentOut(const uint64_t number, const uint64_t address, const bool out) {
        {
            std::lock_guard<std::mutex> g(signals->m);
            got = number;
            answer_[0] = {reinterpret_cast<void*>(static_cast<uintptr_t>(address)), need->offers[number-1].bytes};
            lent = out;
        }
        if (out) signals->cv.notify_all();
        return PyLong_FromUnsignedLongLong(number);
    }

    // On the keeper, with the GIL, until the block is asked back; for long only without it: something that the read waits for may need Python (a callback of the
    // program's on the GPU's stream, a file system in this process). Then no read keeps the GIL any more in this process
    static constexpr int limitMs = 2000;
    static std::atomic<bool> &keepsNoMore() { static std::atomic<bool> no{false}; return no; }
    // Then the pieces come back first, if the library has not touched them (Scratch::Lender::claim): true. Else they stay out, and the others run meanwhile
    bool waitTold() {
        {
            std::unique_lock<std::mutex> g(signals->m);
            if (signals->cv.wait_for(g, std::chrono::milliseconds(limitMs), [&] { return told; })) return false;
            keepsNoMore() = waitedLong = true;
            // (under m, before back or settle can say anything: once either has, claim is the library's next question's, or is gone with this object)
            if (takeBack(l)) return true;
        }
        // (the others collect as ever meanwhile)
        collect();
        PyThreadState *s = PyEval_SaveThread();
        { std::unique_lock<std::mutex> g(signals->m); signals->cv.wait(g, [&] { return told; }); }
        PyEval_RestoreThread(s);
        noCollection();
        return false;
    }

    // Whether pieces that the library has not touched are this side's again; neither side can have them after the other
    static bool takeBack(typename Scratch::Lender &l) {
        uint64_t was = Scratch::Untouched;
        return l.claim.compare_exchange_strong(was, Scratch::TakenByLender);
    }

    void tell(const uint64_t state, const uint64_t reason) {
        { std::lock_guard<std::mutex> g(signals->m); if (!told) { toldState = state; toldReason = reason; } told = true; }
        signals->cv.notify_all();
    }

    // What is left of the keeper for those that wait for it
    struct Signals {
        std::mutex m;
        std::condition_variable cv;
        bool gone = false;
    };
    // What the keeper leaves however it ends, as when it is ended from outside: a GIL that nobody lets go of would stop the program for good. (As the thread's very last step, when it
    // may have the last share of the lender's no more)
    struct Net {
        std::shared_ptr<Signals> of;
        ~Net() {
            if (!of) return;
            if (haveGil()) {
                AtRest::gone() = true;
                PyEval_SaveThread();
            }
            { std::lock_guard<std::mutex> g(of->m); of->gone = true; }
            of->cv.notify_all();
        }
    };

    static void keep(std::shared_ptr<PyLender> of) {
        Questions::Own::isThis();
        static thread_local Net net;
        net.of = of->signals;
        // (else each loan would look like a thread of Python's that began, and what the C libraries' did would count for the next twenty)
        const bool noted = States::begins();
        PyGILState_STATE s = PyGILState_UNLOCKED;
        // (nothing was taken yet)
        if (!getGil(s)) { of->refused = true; return; }
        States::done(noted);
        of->begins();
        of->carryOut();
        // (its share goes with the GIL: it can be the last)
        of.reset();
        States::ends();
        PyGILState_Release(s);
    }

    void carryOut() {
        try {
            // (none already, since lend, whose last part this is)
            const NoCollection without(*this);
            Trace trace;
            static PyMethodDef def = {"go", [](PyObject *self, PyObject *args) { return static_cast<PyLender*>(PyCapsule_GetPointer(self, nullptr))->hold(args); }, METH_VARARGS, nullptr};
            PyObject *self = PyCapsule_New(this, nullptr, nullptr), *go = self ? PyCFunction_New(&def, self) : nullptr;
            PyObject *r = go ? PyObject_CallFunctionObjArgs(plan, go, nullptr) : nullptr;
            Raised e;
            e.fetch();
            Py_XDECREF(r); Py_XDECREF(go); Py_XDECREF(self);
            Py_CLEAR(plan);
            if (PyList_GET_SIZE(box.ptr())) giveBack(lent ? toldState : (uint64_t)Scratch::Unused, lent ? toldReason : (uint64_t)Scratch::Threw);
            if (e.type) {
                notKnown = notKnown || e.isNotKnown();
                note("lend", e);
            }
        }
#if defined(__GLIBCXX__)
        catch (abi::__forced_unwind &) { throw; }
#endif
        catch (...) {}
    }

    // On the library's thread, without the GIL: the plan carried out by a keeper. Once it has lent, it has the GIL, and this thread takes none until the block is back
    uint64_t lendKept(const typename Scratch::Need &n, typename Scratch::Piece *pieces) {
        need = &n;
        signals = std::make_shared<Signals>();
        lent = told = cleared = false;
        since = Never;
        got = 0;
        bool none = false;
        try { keeper = std::thread(keep, this->shared_from_this()); }
        catch (...) { none = true; }
        // (not in the handler: a thread that is ended as it asks for the GIL must not be in one)
        if (none) {
            Gil gil;
            if (!gil) { refused = true; return 0; }
            begins();
            const NoCollection without(*this);
            Py_CLEAR(plan);
            if (PyList_GET_SIZE(box.ptr())) giveBack(Scratch::Unused, Scratch::Threw);
            return 0;
        }
        {
            std::unique_lock<std::mutex> g(signals->m);
            signals->cv.wait(g, [&] { return lent || signals->gone; });
        }
        if (!lent) keeper.join();
        if (got) pieces[0] = answer_[0];
        return got;
    }

    // The library asks, on the calling thread and without the GIL, every 20 ms while its thread is in lend or back, whether to go on without that thread: as Python ends, when it may
    // sleep for good, and after the second that lend has had with the GIL, or back since it was called. Either this or lend's answer comes first, never both
    bool ending() {
        // (lend and back come back by themselves then, and the calling thread waits for that)
        if (isLeft()) return false;
        const bool ends = pythonIsEnding();
        if (!ends && !isLong()) return false;
        const bool lends = asks;
        int was = Asking;
        if (!turn.compare_exchange_strong(was, (int)Left)) return false;
        if (!ends) giveUp(lends ? InLend : InBack);
        return true;
    }
    bool isLeft() const { return turn.load() == Left; }
    // (by the number of its questions too: a process that was stopped for a while, as by a debugger, is not slow)
    bool isLong() {
        const bool yes = Questions::clock()-since.load() >= waitsMs();
        polls = yes ? polls+1 : 0;
        return yes && polls >= 3;
    }
    void begins() { since = Questions::clock(); }
    enum Late : int { NotLate, InLend, InBack, AfterBack };
    void giveUp(const Late where) { tooLong = where; never() = true; }
    static constexpr double Never = 1e300;
    // On the library's thread. (No C++ exception leaves them, as this module's C++ runtime is not the library's: only the unwinding with which Python, before 3.13.8, ends a thread that asks
    // for the GIL as it ends, which must not be stopped.) Once they return, nothing of this side's touches claim, but while the block is out, nor this object, but its own share
    uint64_t lend(const typename Scratch::Need &n, typename Scratch::Piece *pieces) {
        std::shared_ptr<PyLender> self = this->shared_from_this();
        since = Never;
        asks = true;
        says = Scratch::NoReason;
        int was = Idle;
        if (!turn.compare_exchange_strong(was, (int)Asking)) return 0;
        const double at = Questions::clock();
        bool asked = false;
        uint64_t k = 0;
        try {
            // (still out, as back did not come through: it stays so, and claim with it)
            if (out) says = Scratch::Threw;
            else k = lendNow(n, pieces, asked);
        }
#if defined(__GLIBCXX__)
        catch (abi::__forced_unwind &) { throw; }
#endif
        catch (...) { says = Scratch::Threw; k = 0; }
        // (what came of it is written once it is known that the calling thread waits for it)
        was = Asking;
        if (turn.compare_exchange_strong(was, (int)Answered)) {
            if (says != Scratch::NoReason) l.reason = says;
            if (asked) Questions::asked(Questions::clock()-at);
            out = out || (k && !onlyLookOf(n, 0));
            turn = Idle;
            return k;
        }
        // (left behind: what was taken goes back unused, and nobody hears of it)
        if (keeper.joinable()) { tell(Scratch::Unused, endingOf<Scratch>(0)); keeper.join(); }
        if (!pythonIsEnding()) {
            Gil gil;
            if (gil && PyList_GET_SIZE(box.ptr())) { Trace trace; giveBack(Scratch::Unused, endingOf<Scratch>(0)); }
            self.reset();
        }
        return 0;
    }

    uint64_t lendNow(const typename Scratch::Need &n, typename Scratch::Piece *pieces, bool &asked) {
        if (pythonIsEnding()) return 0;
        if (!mayAsk(n)) { says = othersRunOf<Scratch>(0); return 0; }
        asked = true;
        // (of an earlier question of this read)
        if (keeper.joinable()) keeper.join();
        {
            Gil gil;
            if (!gil) return 0;
            begins();
            NoCollection without(*this);
            if (!time.confirm() && !pays(n, time.work(0, 0))) { says = othersRunOf<Scratch>(0); return 0; }
            Trace trace;
            const uint64_t k = ask(n, pieces);
            without.stay = plan || (k && !onlyLookOf(n, 0));
            if (k && !onlyLookOf(n, 0)) return k;
            if (!plan) {
                Raised e;
                e.fetch();
                if (PyList_GET_SIZE(box.ptr())) giveBack(Scratch::Unused, Scratch::Threw);
                if (e.type) {
                    notKnown = notKnown || e.isNotKnown();
                    note("lend", e);
                }
                return k;
            }
        }
        return lendKept(n, pieces);
    }

    void back(const uint64_t state, const uint64_t reason) {
        std::shared_ptr<PyLender> self = this->shared_from_this();
        begins();
        asks = false;
        int was = Idle;
        if (!turn.compare_exchange_strong(was, (int)Asking)) return;
        backNow(state, reason);
        was = Asking;
        if (turn.compare_exchange_strong(was, (int)Idle)) return;
        // (left behind: the block is back all the same, only later)
        if (keeper.joinable()) keeper.join();
        if (!pythonIsEnding()) { Gil gil; self.reset(); }
    }

    void backNow(const uint64_t state, const uint64_t reason) {
        try {
            if (keeper.joinable()) {
                // (the keeper gives it back; what else it has to do, it does beside the rest of the read, without a look at l: settle waits for it. It needs the GIL, which this
                // thread does not have)
                tell(state, reason);
                std::unique_lock<std::mutex> g(signals->m);
                signals->cv.wait(g, [&] { return cleared || signals->gone; });
            }
            else if (!pythonIsEnding()) {
                Gil gil;
                if (!gil) return;
                const NoCollection without(*this);
                Trace trace;
                // (as a keeper takes them. Pieces that the library had taken for itself and did not use after all are unused too: claim says InUse then)
                if (state == Scratch::Unused) takeBack(l);
                giveBack(state, reason);
            }
            else return;
            out = false;
        }
#if defined(__GLIBCXX__)
        catch (abi::__forced_unwind &) { throw; }
#endif
        catch (...) {}
    }

    const pybind11::object who, box, outs, kept;
    typename Scratch::Lender l;
    std::string wrong;
    // (out: the library has a block)
    bool given = false, out = false, holds = false, stuck = false, notKnown = false, waitedLong = false;
    // (Asking: lend or back runs; Answered: its answer is written; Left: the calling thread went on without it, for good. That one then has nothing more to do with what follows, but the hold
    // on collection, which is with the GIL, and tooLong)
    enum Turn : int { Idle, Asking, Answered, Left };
    std::atomic<int> turn{Idle}, tooLong{NotLate};
    std::atomic<double> since{Never};
    std::atomic<bool> asks{false};
    int polls = 0;
    // (lend's reason, until its answer counts)
    uint64_t says = 0;
    unsigned long caller = 0;
    OthersTime time;
    uint64_t bytes = 0;
    // (saves: how much of the time without borrowing was left at the last question. loopGains: whether loans that hold others up make the program's loop shorter, or that is being tried, or none has yet)
    double still = 0, saves = 0;
    bool loopGains = true;
    // (the keeper's: signals->m guards the flags and what comes with them; plan: with the GIL)
    std::thread keeper;
    std::shared_ptr<Signals> signals;
    // (refused: the keeper did not get the GIL: Python ends, or, from 3.15 on, there was no memory for its state)
    bool lent = false, told = false, cleared = false, refused = false;
    uint64_t got = 0, toldState = 0, toldReason = 0;
    const typename Scratch::Need *need = nullptr;
    typename Scratch::Piece answer_[1] = {};
    PyObject *plan = nullptr;
};

}

#endif
