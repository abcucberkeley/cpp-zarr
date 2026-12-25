#ifndef PYTHON_THREADS_AT_REST_H
#define PYTHON_THREADS_AT_REST_H
// Beside which other Python threads one can keep the GIL for a while so that none of them runs, and what that costs them:
// - AtRest: whether every other Python thread waits in a call that it cannot leave without the GIL. _threads_at_rest.py has the table of these calls
// - OthersTime: how much CPU time the others use for each piece of work, by the kernel's clocks of the threads
// - Questions: what earlier ones have shown: what the others used between two of them, and what the last one took
// - mayStandStillFor: for how long they may be kept from running so that the program as a whole does not lose by it
// - StepTimes (steptimes.h): whether it does not, by the time that its steps take with it and without
// With the GIL, but for OthersTime::work and Questions, which are asked first: where the others compute, the GIL alone takes milliseconds to get. None of it runs a line of Python, but for what the look's functions are, built-in ones
#include <Python.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <frameobject.h>
#include "steptimes.h"
#if defined(__linux__)
#include <cstdlib>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#endif
#if defined(__GLIBC__)
#include <dlfcn.h>
#include <link.h>
#endif

namespace {

// (threading._active, the threads by their identifiers, as it is: threading.enumerate has a lock that an interrupt can leave held)
inline PyObject *&activeThreads() { static PyObject *p = nullptr; return p; }

// What Python keeps for each thread that has asked for the GIL: its states, from its own list of them. One of a thread that was ended from outside, or inside a C library, stays there for good.
// Python has a lock for that list which it keeps to itself, and a state can be made, or deleted and its memory given back, without the GIL. So each one is copied by the kernel,
// which answers with an error where there is no memory any more; and a copy counts only if it is this interpreter's and points back to the one before it. Else all is read once more, three times at
// the most. One that is there all the while is so never missed: a state that goes takes the back link to it along. A new one is put before the first, and its thread has not had
// the GIL yet. Nothing is read from the C stack of a thread but by the kernel, as its stack is gone where it was ended (sys._current_frames reads there, and would crash)
class PythonThreads {
public:
    struct Thread {
        // Python's number of the state (PyThreadState_GetID: none comes twice)
        uint64_t id;
        unsigned long ident;
        // The kernel's number of the thread, 0: not known (up to Python 3.10; or a state that no thread has taken yet)
        long tid;
        // Whether it may be inside a Python function, and the innermost one's frame, null: that cannot be looked at now
        bool inside;
        const void *frame;
        // (from Python 3.11 on, with that: where the part of the state's own stack that is in use ends)
        const char *end;
    };
    enum Answer { Whole, Changing, Refused };

    // With the GIL. frames: for frameOf too. Changing: not this time. Refused: the system does not let it
    // (what the kernel copies goes to one place for all looks: the GIL keeps them apart, and nothing in one lets it go. So there is none where another one may run beside it)
    static Answer read(std::vector<Thread> &of, const bool frames) {
        if (!isOneAtATime()) return Changing;
        PyThreadState *const me = PyThreadState_Get();
        PyInterpreterState *const in = PyThreadState_GetInterpreter(me);
        Answer a = Changing;
        for (int i = 0; i < 3 && a == Changing; i++) a = refuses() ? Refused : walk(of, PyInterpreterState_ThreadHead(in), in, me, frames);
        last() = a;
        return a;
    }
    // (for the tests: as where process_vm_readv is refused)
    static bool &refuses() { static bool yes = false; return yes; }
    static Answer &last() { static Answer a = Whole; return a; }
    // Whether the clocks of the threads could not be read (Questions::Clocks): then what others lose is never known
    static std::atomic<bool> &noClocks() { static std::atomic<bool> yes{false}; return yes; }
    // Not so without the GIL, as in a Python that was told to run so, nor where another interpreter may have one of its own
    static bool isOneAtATime();
    // The kernel's numbers of those that have none, as all up to Python 3.10
    static void number(std::vector<Thread> &of);

    // How a thread sleeps now. ForGood: until another one wakes it, as one of a C library's that waits for its next work does. Limited: with a time limit, as each that waits for the GIL does (Python
    // has it look again every 5 ms). Else: it runs, or sleeps in another way. Unknown: that cannot be read. From the kernel: the number of the call that it is in, and its arguments, the fourth of
    // futex's being the limit. (A state that another thread uses than the one that made it has its maker's number)
    enum Sleep { ForGood, Limited, Else, Unknown };
    // word: for the address of the word in memory that it waits for
    static Sleep sleepOf(const long tid, unsigned long *const word = nullptr) {
#if defined(__linux__)
        const int f = tid > 0 ? open(("/proc/self/task/"+std::to_string(tid)+"/syscall").c_str(), O_RDONLY | O_CLOEXEC) : -1;
        if (f < 0) return Unknown;
        char text[256];
        const ssize_t n = ::read(f, text, sizeof text-1);
        close(f);
        if (n <= 0) return Unknown;
        text[n] = 0;
        long call = -1;
        unsigned long at = 0, how, value, limit = 0;
        const bool waits = std::sscanf(text, "%ld %lx %lx %lx %lx", &call, &at, &how, &value, &limit) == 5 && call == SYS_futex;
        if (word) *word = at;
        return waits ? limit ? Limited : ForGood : Else;
#else
        return word || tid ? Unknown : Else;
#endif
    }
    // Whether it waits for the GIL now: with a limit, for a word in what Python keeps for the whole process (_PyRuntime). Yes too where that cannot be told
    static bool waitsForGil(const long tid) {
        unsigned long word = 0;
        const Sleep how = sleepOf(tid, &word);
#if defined(__GLIBC__)
        static const ElfW(Sym) *is = nullptr;
        static void *const from = dlsym(RTLD_DEFAULT, "_PyRuntime");
        static Dl_info in;
        static const bool known = from && dladdr1(from, &in, (void**)&is, RTLD_DL_SYMENT) && is;
        if (how == Limited && known) return word-(uintptr_t)from < is->st_size;
#endif
        return how == Limited || how == Unknown;
    }

    static Answer walk(std::vector<Thread> &of, [[maybe_unused]] const PyThreadState *at, [[maybe_unused]] const PyInterpreterState *in, [[maybe_unused]] const PyThreadState *me, [[maybe_unused]] const bool frames) {
        of.clear();
#if defined(__linux__)
        bool mine = false;
        // (not on this thread's stack, which can be the next one's: there it would leave what looks like that state's)
        alignas(PyThreadState) static char copy[Bytes];
        const PyThreadState &t = *reinterpret_cast<const PyThreadState*>(copy);
        for (const PyThreadState *before = nullptr; at; before = at, at = t.next) {
            const ssize_t n = read(at, copy, Bytes);
            if (n < 0 && errno != EFAULT) return Refused;
            if (n != Bytes || of.size() == Most) return Changing;
            if (t.interp != in || (before && t.prev != before)) return Changing;
            mine = mine || at == me;
            of.push_back({t.id, t.thread_id, numberOf(t), false, nullptr, nullptr});
            findFrame(t, at, of.back(), frames);
        }
        // (without this one's: the first one was just being made, and did not have the next one yet)
        return mine ? Whole : Changing;
#else
        return Refused;
#endif
    }
    enum { Most = 4096 };

    // The frame object of one that was just read, a new reference, or null. The GIL was not let go of since, and no collection can start here: the frames are where they were, also those of a
    // thread that was ended. PyThreadState_GetFrame looks at the frame of the state that it gets, and at nothing else of it: so it gets one with that alone
    // table: look's, or null
    static PyFrameObject *frameOf(const Thread &of, [[maybe_unused]] PyObject *table = nullptr) {
        if (!of.frame) return nullptr;
#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030D0000
        if (!isFrame(of, table)) return nullptr;
#endif
#if PY_VERSION_HEX >= 0x030C0000
        // (it goes on to the one before, which can be on a C stack, where this one has not begun yet)
        _PyInterpreterFrame *const f = (_PyInterpreterFrame*)of.frame;
        PyObject *const code = PyUnstable_InterpreterFrame_GetCode(f);
        const bool begun = PyCode_Check(code) && PyUnstable_InterpreterFrame_GetLasti(f) >= 2*reinterpret_cast<PyCodeObject*>(code)->_co_firsttraceable;
        Py_DECREF(code);
        if (!begun) return nullptr;
#endif
        // (not on this thread's stack either)
        static PyThreadState s;
#if PY_VERSION_HEX >= 0x030D0000
        s.current_frame = (decltype(s.current_frame))of.frame;
#elif PY_VERSION_HEX >= 0x030B0000
        s.cframe = &s.root_cframe;
        s.root_cframe.current_frame = (decltype(s.root_cframe.current_frame))of.frame;
#else
        s.frame = (decltype(s.frame))of.frame;
#endif
        return PyThreadState_GetFrame(&s);
    }

    // Whether there is no state but this thread's and that of the thread that began a piece of work last, if it has the identifier caller. Without a copy: both threads are in their calls here,
    // and no other state is read
    static bool areOnly(const unsigned long caller) {
        const PyThreadState *const me = PyThreadState_Get(), *at = PyInterpreterState_ThreadHead(PyThreadState_GetInterpreter(PyThreadState_Get()));
        if (!isOneAtATime()) return false;
        while (at && (at == me || (at == began().of && began().ident == caller))) at = at->next;
        return !at;
    }
    struct Began { const PyThreadState *of; unsigned long ident; };
    static Began &began() { static Began b{nullptr, 0}; return b; }

#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030D0000
    // Python 3.11 and 3.12: the address comes from a C stack, and on that of a thread that is just being ended, or was, anything can stand there, also an address in the middle of one of its own
    // frames (seen so, with threads that were ended as they waited). A frame has code first (3.12) or fifth (3.11), and the innermost one ends where the state's own stack does, as Python itself takes for granted.
    // No address is followed before it is known: that of the code is in the table, which holds it, or the kernel copies what is there
    static bool isFrame(const Thread &of, PyObject *table) {
        const char *const f = (const char*)of.frame;
#if PY_VERSION_HEX >= 0x030C0000
        enum { Code = 0 };
        const auto words = [](const PyCodeObject *c) { return (long)c->co_framesize; };
#else
        enum { Code = 4, Head = 9 };
        const auto words = [](const PyCodeObject *c) { return (long)c->co_nlocalsplus+c->co_stacksize+Head; };
#endif
        enum : long { Word = sizeof(void*), Bytes = offsetof(PyCodeObject, _co_firsttraceable) };
        if (of.end-f <= Code*Word) return false;
        const PyCodeObject *code;
        std::memcpy(&code, f+Code*Word, Word);
        PyObject *const id = table ? PyLong_FromVoidPtr((void*)code) : nullptr, *const entry = id ? PyDict_GetItemWithError(table, id) : nullptr;
        Py_XDECREF(id);
        PyErr_Clear();
        if (entry && PyTuple_Check(entry) && PyTuple_GET_SIZE(entry) && PyTuple_GET_ITEM(entry, 0) == (const PyObject*)code) return f+words(code)*Word == of.end;
        alignas(PyCodeObject) char copy[Bytes];
        const PyCodeObject *const c = reinterpret_cast<const PyCodeObject*>(copy);
        return read(code, copy, Bytes) == Bytes && Py_TYPE(c) == &PyCode_Type && f+words(c)*Word == of.end;
    }
#endif
private:
    // (what is read of each: these fields have been at the same places in every release of a minor version)
#if PY_VERSION_HEX >= 0x030D0000
    enum : long { Bytes = offsetof(PyThreadState, datastack_limit) };
#elif PY_VERSION_HEX >= 0x030B0000
    enum : long { Bytes = offsetof(PyThreadState, root_cframe)+sizeof(_PyCFrame) };
#else
    enum : long { Bytes = offsetof(PyThreadState, id)+sizeof(uint64_t) };
#endif
#if defined(__linux__)
    // In one step, by the kernel
    static ssize_t read(const void *at, void *to, const size_t bytes) {
        const iovec here{to, bytes}, there{const_cast<void*>(at), bytes};
        return process_vm_readv(getpid(), &here, 1, &there, 1, 0);
    }
#else
    static long read(const void *, void *, size_t) { return -1; }
#endif
    static long numberOf(const PyThreadState &t) {
#if PY_VERSION_HEX >= 0x030B0000
        return (long)t.native_thread_id;
#else
        return t.id ? 0 : 0;
#endif
    }
#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030D0000
    // Whether the thread of this state still lives. (The kernel can have given its number to a new thread of this process: what was read is looked at all the same, isFrame)
    static bool isThere(const PyThreadState &t);
#endif
    // t: the copy of the state at. From Python 3.11 on the frames of functions lie on a stack of the state's own, on the heap, in pieces, and the innermost one in the newest: there for as
    // long as the state is. One that lies elsewhere is a generator's, or on the C stack (of a function that C called, as what it held is let go of), or no frame at all, where the
    // stack that it was read from is another thread's by now
    static void findFrame([[maybe_unused]] const PyThreadState &t, [[maybe_unused]] const PyThreadState *at, [[maybe_unused]] Thread &of, const bool frames) {
#if defined(__linux__)
#if PY_VERSION_HEX >= 0x030D0000
        const char *f = (const char*)t.current_frame;
        // (Python 3.15 has one in the state itself, for none)
        if (f > (const char*)at && f < (const char*)at+sizeof(PyThreadState)+256) f = nullptr;
#elif PY_VERSION_HEX >= 0x030B0000
        // (inside a function cframe is on the thread's C stack. It is null in a state that is just being made)
        static _PyCFrame c;
        c = t.root_cframe;
        const void *const own = (const char*)at+offsetof(PyThreadState, root_cframe);
        of.inside = t.cframe && t.cframe != own;
        if (of.inside && !frames) return;
        // (only a thread that is still there after that had its stack to itself until then. One that is just being ended is there too: see isFrame)
        const bool got = !of.inside || read(t.cframe, &c, sizeof c) == sizeof c;
        if (of.inside && !isThere(t)) return;
        if (!got) return;
        const char *f = t.cframe ? (const char*)c.current_frame : nullptr;
#else
        const char *f = (const char*)t.frame;
#endif
        of.inside = f;
#if PY_VERSION_HEX >= 0x030B0000
        if (f < (const char*)t.datastack_chunk+offsetof(_PyStackChunk, data) || f >= (const char*)t.datastack_top) return;
        of.frame = f;
        of.end = (const char*)t.datastack_top;
#else
        of.frame = f;
#endif
#endif
        (void)frames;
    }
};

class AtRest {
public:
    // Once, as the module is imported, OthersTime's too: false with an exception set
    static bool find() {
        PyObject *gc = PyImport_ImportModule("gc");
        calls() = gc ? PyObject_GetAttrString(gc, "callbacks") : nullptr;
        collect() = gc ? PyObject_GetAttrString(gc, "collect") : nullptr;
        isOn() = gc ? PyObject_GetAttrString(gc, "isenabled") : nullptr;
        turnOff() = gc ? PyObject_GetAttrString(gc, "disable") : nullptr;
        turnOn() = gc ? PyObject_GetAttrString(gc, "enable") : nullptr;
        Py_XDECREF(gc);
        static PyMethodDef def = {"note_collection", [](PyObject *, PyObject *args) -> PyObject* {
            const char *phase = "";
            PyObject *info;
            if (!PyArg_ParseTuple(args, "sO", &phase, &info)) return nullptr;
            collection() = std::string(phase) == "start" ? Runs : None;
            Py_RETURN_NONE;
        }, METH_VARARGS, nullptr};
        mark() = PyCFunction_New(&def, nullptr);
#ifdef Py_GIL_DISABLED
        isLocked() = PySys_GetObject("_is_gil_enabled");
        Py_XINCREF(isLocked());
#endif
        PyObject *threading = PyImport_ImportModule("threading");
        activeThreads() = threading ? PyObject_GetAttrString(threading, "_active") : nullptr;
        Py_XDECREF(threading);
#if defined(__linux__)
        process() = getpid();
#endif
        return calls() && PyList_Check(calls()) && collect() && isOn() && turnOff() && turnOn() && mark() && activeThreads();
    }

    // The entry in gc.callbacks. As it is put in, for the first time or because the program had taken it out, a collection may be running: whether one does is known only once one has
    // started or ended after that
    static void watch() {
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(calls()); i++) if (PyList_GET_ITEM(calls(), i) == mark()) return;
        collection() = NotKnown;
        PyList_Append(calls(), mark());
        PyErr_Clear();
    }

    // As a piece of work of the calling thread begins, where Python may collect at any time: a loop that frees all that it makes never starts a collection, so a small one is asked for, as
    // often as it takes: while another one runs it does nothing. (Finalizers of the program's can run in it, as in any: before the read has asked for or noted anything.) Where the program has turned collection off, its own next one is waited for
    static void begin() {
        PythonThreads::began() = {PyThreadState_Get(), PyThread_get_thread_ident()};
        watch();
        if (collection() != NotKnown) return;
        PyObject *on = PyObject_CallObject(isOn(), nullptr), *n = on == Py_True ? PyObject_CallFunction(collect(), "i", 0) : nullptr;
        Py_XDECREF(n);
        Py_XDECREF(on);
        PyErr_Clear();
    }

    // Whether there is another interpreter (concurrent.interpreters): its threads can share the GIL and run, and no function of this one shows them. (The newest is the first of the list,
    // the main one the last. Not by the list's links: one with a GIL of its own can go just then)
    static bool otherInterpreters() { return PyInterpreterState_Head() != PyInterpreterState_Main(); }

    // Not so in a child that a C library forked, unknown to Python: it has all of its parent's states, and none of the threads
    static bool isThisProcess() {
#if defined(__linux__)
        return process() == getpid();
#else
        return true;
#endif
    }
    // (one that Python did not start is among them too, once it has asked for its name)
    static bool isThreadings(const unsigned long ident) {
        PyObject *const id = PyLong_FromUnsignedLong(ident), *const t = id ? PyDict_GetItemWithError(activeThreads(), id) : nullptr;
        Py_XDECREF(id);
        PyErr_Clear();
        return t && std::strcmp(Py_TYPE(t)->tp_name, "_DummyThread");
    }
    // Why the others were not at rest, where it is not that one was just at work, in words that go on from "nothing is borrowed beside other threads: ", or null
    static const char *whyNot() {
        return gone() ? "a thread of this library's was ended from outside" :
               !isThisProcess() ? "this process was forked by a C library, and Python was not told" :
               otherInterpreters() ? "another Python interpreter is there" :
               PythonThreads::last() == PythonThreads::Refused ? "this system does not let a process read its own memory with process_vm_readv, as filters of older containers do" :
               PythonThreads::noClocks() ? "this system does not let a process read the CPU time of its threads (/proc/self/task)" :
               ended() ? "one was ended from outside, inside a Python function" :
               strange() ? "one is inside a Python function that the threading module did not start" : nullptr;
    }
    static bool &strange() { static bool yes = false; return yes; }
    static bool &ended() { static bool yes = false; return yes; }
    // The kernel's number of a thread of threading's, -1: it has none. In a forked child that of the thread that forked is still its parent's, up to Python 3.12
    static long numberOf(PyObject *thread) {
        PyObject *n = PyObject_GetAttrString(thread, "_native_id");
        const long tid = n && PyLong_Check(n) ? PyLong_AsLong(n) : -1;
        Py_XDECREF(n);
        PyErr_Clear();
        if (tid <= 0 || !forker().ident || lives(tid)) return tid;
        PyObject *const id = PyObject_GetAttrString(thread, "_ident");
        const unsigned long ident = id && PyLong_Check(id) ? PyLong_AsUnsignedLong(id) : 0;
        Py_XDECREF(id);
        PyErr_Clear();
        return ident == forker().ident ? forker().tid : tid;
    }
    // In a forked child, on the thread that forked
    static void forked() {
#if defined(__linux__)
        process() = getpid();
        forker() = {PyThread_get_thread_ident(), (long)PyThread_get_thread_native_id()};
#endif
    }
    struct Forker { unsigned long ident; long tid; };
    static Forker &forker() { static Forker f{0, 0}; return f; }
    static bool lives(const long tid) {
#if defined(__linux__)
        timespec t;
        return !clock_gettime((clockid_t)((~(unsigned int)tid) << 3 | 6), &t);
#else
        return tid < 0;
#endif
    }

    // No collection that starts by itself, for as long as this is there, in one hold of the GIL: up to Python 3.11 one can start as a frame object is made, and run a finalizer that lets the GIL go
    class Uncollected {
    public:
        Uncollected() {
            PyObject *const on = PyObject_CallObject(isOn(), nullptr);
            if (on == Py_True) Py_XDECREF(PyObject_CallObject(turnOff(), nullptr));
            was = on == Py_True;
            Py_XDECREF(on);
            PyErr_Clear();
        }
        ~Uncollected() {
            if (was) Py_XDECREF(PyObject_CallObject(turnOn(), nullptr));
            PyErr_Clear();
        }
        Uncollected(const Uncollected&) = delete;
        Uncollected &operator=(const Uncollected&) = delete;
    private:
        bool was;
    };

    // (the lender's own thread was ended from outside)
    static bool &gone() { static bool yes = false; return yes; }

    // Whether every other Python thread waits so. The threads that must be seen: the main one, and as many of the threading module's as Python counts. One without a
    // frame, which runs a function in C or is starting, makes the numbers differ; one that threading did not start is not among its own. caller: the
    // thread that waits for this one, and is not looked at.
    // question: _threads_at_rest.question's (the table, a list for the code objects that it does not have, sys._current_frames, which is not asked, _thread._count, what of that
    // count is not to be seen, the main thread, Thread._bootstrap's code, not needed either, sys.monitoring.get_tool or None, _signal.getsignal, the handlers of the signals from 1 on).
    // With no collection that can start by itself (lender.h's noCollection): up to Python 3.11 the look could start one, by what it makes.
    // No frame is held once it returns: what the functions hold, GPU memory too, would live on after they have returned. (One that was ended from outside while it waited so stays there for
    // good, and nothing is to be feared from it)
    static bool look(PyObject *question, const unsigned long caller) {
        PyObject *table, *unknown, *frames, *count, *bootstrap, *tool, *handler, *handlers;
        long less = 0, seen = 0;
        unsigned long main = 0;
        if (!PyArg_ParseTuple(question, "O!O!OOlkOOOO!", &PyDict_Type, &table, &PyList_Type, &unknown, &frames, &count, &less, &main, &bootstrap, &tool, &handler, &PyTuple_Type, &handlers)) return false;
        std::vector<PythonThreads::Thread> threads;
        bool yes = noCollection() && !otherInterpreters() && !gone() && isThisProcess();
        for (int i = 0; yes && tool != Py_None && i < 6; i++) yes = isStill(PyObject_CallFunction(tool, "i", i), Py_None);
        for (Py_ssize_t i = 0; yes && i < PyTuple_GET_SIZE(handlers); i++) yes = isStill(PyObject_CallFunction(handler, "n", i+1), PyTuple_GET_ITEM(handlers, i));
        PyObject *n = yes ? PyObject_CallObject(count, nullptr) : nullptr;
        strange() = ended() = false;
        // (nothing from here on lets the GIL go)
        yes = n && PythonThreads::read(threads, true) == PythonThreads::Whole;
        bool mainSeen = main == caller, callerSeen = false;
        // (not by its identifier: this thread can have that of one that was ended, with its stack)
        const uint64_t own = PyThreadState_GetID(PyThreadState_Get());
        for (const PythonThreads::Thread &t : threads) {
            if (!yes) break;
            if (!t.inside || t.id == own) continue;
            if (t.ident == caller) {
                // (a second one is another thread's, for which the caller made its state)
                yes = !callerSeen;
                callerSeen = true;
                continue;
            }
            if (t.ident == main) mainSeen = true; else seen++;
            strange() = !isThreadings(t.ident);
            PyFrameObject *const frame = strange() ? nullptr : PythonThreads::frameOf(t, table);
            yes = frame && waits(table, reinterpret_cast<PyObject*>(frame), unknown);
            Py_XDECREF(frame);
        }
        yes = yes && mainSeen && seen == PyLong_AsLong(n)-less && !PyErr_Occurred();
        Py_XDECREF(n);
        return yes;
    }

    // How many other threads there are that work in Python or may do so just now: one inside a function, or one of a C library's that has a state (one whose state is made for each of its calls
    // is seen only during these) and does not sleep until it is woken, as PyTorch's for backward does between two of them. Without those of quiet and ours, two tuples of identifiers. Or -1: a thread of ours is not in the function whose code is idle, or -2: one of quiet is in no
    // function, or -3: that is not known. (The first argument, sys._current_frames, is asked outside of Linux only)
    static long others(PyObject *, unsigned long caller, PyObject *quiet, PyObject *ours, PyObject *idle);

private:
    // gc.callbacks, and the entry there that notes whether a collection runs. A thread whose collection runs a finalizer can seem to stand
    // at the call that it has just left, while the finalizer, made in C, lets the GIL go
    static PyObject *&calls() { static PyObject *p = nullptr; return p; }
    static PyObject *&collect() { static PyObject *p = nullptr; return p; }
    static PyObject *&isOn() { static PyObject *p = nullptr; return p; }
    static PyObject *&turnOff() { static PyObject *p = nullptr; return p; }
    static PyObject *&turnOn() { static PyObject *p = nullptr; return p; }
    static PyObject *&mark() { static PyObject *p = nullptr; return p; }
    // (sys._is_gil_enabled, in a free-threaded Python. It cannot change any more once this module is there: that turns the GIL on for good, or it is off for good)
    static PyObject *&isLocked() { static PyObject *p = nullptr; return p; }
    friend class PythonThreads;
    enum { NotKnown, None, Runs };
    static std::atomic<int> &collection() { static std::atomic<int> c{NotKnown}; return c; }

    static bool noCollection() {
        watch();
        return collection() == None;
    }

    // The process in which Python knows its threads
    static long &process() { static long p = 0; return p; }

    static bool isStill(PyObject *got, PyObject *was) {
        Py_XDECREF(got);
        return got == was;
    }

    static PyObject *codeOf(PyFrameObject *f) {
        // (borrowed: the frame has it)
        PyObject *code = reinterpret_cast<PyObject*>(PyFrame_GetCode(f));
        Py_XDECREF(code);
        return code;
    }

    // Whether this frame, a thread's innermost, stands at one of the calls of table, and nothing traces it: a tool's own function could be running there
    static bool waits(PyObject *table, PyObject *frame, PyObject *unknown) {
        PyObject *code = codeOf(reinterpret_cast<PyFrameObject*>(frame)), *id = PyLong_FromVoidPtr(code), *entry = id ? PyDict_GetItemWithError(table, id) : nullptr, *own, *places;
        Py_XDECREF(id);
        if (!entry || !PyArg_ParseTuple(entry, "OO!", &own, &PyDict_Type, &places) || own != code) {
            if (!PyErr_Occurred()) PyList_Append(unknown, code);
            return false;
        }
        PyObject *at = PyObject_GetAttrString(frame, "f_lasti"), *trace = PyObject_GetAttrString(frame, "f_trace"), *place = at ? PyDict_GetItemWithError(places, at) : nullptr, *may, *guard;
        const bool yes = place && trace == Py_None && PyArg_ParseTuple(place, "OO", &may, &guard) && isUntouched(code, PyLong_AsLong(at), may) && isMeant(code, frame, guard);
        Py_XDECREF(trace);
        Py_XDECREF(at);
        return yes;
    }

    // Whether the instruction at n is one of may: since Python 3.12 a tool shows as another one
    static bool isUntouched(PyObject *code, const long n, PyObject *may) {
        if (may == Py_None) return true;
        PyObject *now = PyObject_GetAttrString(code, "_co_code_adaptive");
        const bool yes = now && PyBytes_Check(now) && PyBytes_Check(may) && n >= 0 && n < PyBytes_GET_SIZE(now) &&
                         std::memchr(PyBytes_AS_STRING(may), PyBytes_AS_STRING(now)[n], (size_t)PyBytes_GET_SIZE(may));
        Py_XDECREF(now);
        return yes;
    }

    // Whether the names in guard, (global name, what it must be, its attribute or None, what that must be), are what they were taken for
    static bool isMeant(PyObject *code, PyObject *frame, PyObject *guard) {
        if (guard == Py_None) return true;
        PyObject *name, *is, *attribute, *what, *globals = PyObject_GetAttrString(frame, "f_globals"), *locals = nullptr, *value = nullptr;
        bool yes = globals && PyDict_Check(globals) && PyArg_ParseTuple(guard, "OOOO", &name, &is, &attribute, &what) && PyDict_GetItemWithError(globals, name) == is;
        if (yes && !(reinterpret_cast<PyCodeObject*>(code)->co_flags & CO_OPTIMIZED)) {
            // (no function, but a module's code, a class's, or a string's, that may find the name among its locals first. A function's are not asked for: that changes them)
            locals = PyObject_GetAttrString(frame, "f_locals");
            yes = locals == globals;
        }
        if (yes && attribute != Py_None) yes = (value = PyObject_GetAttr(is, attribute)) == what;
        Py_XDECREF(value);
        Py_XDECREF(locals);
        Py_XDECREF(globals);
        return yes;
    }
};

inline bool PythonThreads::isOneAtATime() {
#ifdef Py_GIL_DISABLED
    PyObject *const yes = AtRest::isLocked() ? PyObject_CallObject(AtRest::isLocked(), nullptr) : nullptr;
    Py_XDECREF(yes);
    PyErr_Clear();
    if (yes != Py_True) return false;
#endif
    return !AtRest::otherInterpreters();
}

#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030D0000
inline bool PythonThreads::isThere(const PyThreadState &t) {
    // (in a forked child the state of the thread that forked has its parent's number before Python 3.11.2)
    const bool yes = AtRest::lives((long)t.native_thread_id) || (t.thread_id == AtRest::forker().ident && AtRest::lives(AtRest::forker().tid));
    if (!yes) AtRest::ended() = true;
    return yes;
}
#endif

inline void PythonThreads::number(std::vector<Thread> &of) {
#if defined(__linux__) && PY_VERSION_HEX < 0x030B0000
    // (the kernel says where a thread's list of robust locks is: in glibc's block of the thread, at the same place in each, and the block's address is the identifier. With another C library
    // none may fit, and they stay unknown)
    const auto listOf = [](const long tid) { void *at = nullptr; size_t size; return syscall(SYS_get_robust_list, tid, &at, &size) ? 0 : (unsigned long)at; };
    static const unsigned long from = listOf(0)-(unsigned long)pthread_self();
    DIR *const d = of.empty() ? nullptr : opendir("/proc/self/task");
    while (const dirent *e = d ? readdir(d) : nullptr) {
        const long tid = std::atol(e->d_name);
        const unsigned long at = tid > 0 ? listOf(tid) : 0;
        for (Thread &t : of) if (at && t.ident == at-from) t.tid = tid;
    }
    if (d) closedir(d);
#else
    (void)of;
#endif
}

// The states that Python has made for threads: whether, from one look to the next, a thread of Python's, or one of C's that took the GIL, may have begun or ended. They are numbered in the order in
// which they are made, and no number comes twice (PyThreadState_GetID). Those that this library makes itself, for its threads' questions and for each look, are counted in the interpreter's dict,
// and those of every other library that does as this one does: a capsule of 16 bytes that stay for good. Where one of them is just being made nothing is known, and all counts.
// (One that ends is no more in the list of them)
class States {
public:
    struct Seen {
        // (the states' numbers, but ours. One outside of all Python functions only once it has been there at two looks: else each loan of another library's would seem to end one)
        std::vector<uint64_t> there;
        uint64_t others = 0;
        bool known = false;
        // Whether none began from then to now, and whether none ended either
        bool noneBegan(const Seen &now) const { return known && now.known && others == now.others; }
        bool same(const Seen &now) const { return noneBegan(now) && std::includes(now.there.begin(), now.there.end(), there.begin(), there.end()); }
    };

    // With the GIL, before the first thread of ours. In a forked child too, whose parent's other threads were perhaps just making one: they are not there
    static void find(const bool forked = false) {
        // (PyGILState_Ensure makes its state in the main interpreter, and each one numbers its own)
        if (PyInterpreterState_Get() != PyInterpreterState_Main()) return;
        PyObject *const d = own() ? nullptr : PyInterpreterState_GetDict(PyInterpreterState_Get()), *const key = d ? PyUnicode_FromString(Name) : nullptr;
        if (key) {
            // (the first library's stays)
            Count *const c = new Count;
            PyObject *const p = PyCapsule_New(c, Name, nullptr), *const is = p ? PyDict_SetDefault(d, key, p) : nullptr;
            if (is && PyCapsule_IsValid(is, Name)) own() = static_cast<Count*>(PyCapsule_GetPointer(is, Name));
            if (is != p || !is) delete c;
            Py_XDECREF(p);
        }
        if (d) PyErr_Clear();
        Py_XDECREF(key);
        Count *const c = own();
        // (its Questions are new too: no reading of its parent's is compared with one of its own)
        if (c && forked) c->done = c->begun.load();
        if (forked) ours().clear();
    }

    static Seen look() {
        std::vector<PythonThreads::Thread> all;
        return PythonThreads::read(all, false) == PythonThreads::Whole ? look(all) : Seen();
    }
    // With the GIL, not let go since all was read. One is made for it, never used, and its number is the next one
    static Seen look(const std::vector<PythonThreads::Thread> &all) {
        Seen s;
        PyInterpreterState *const in = PyInterpreterState_Get();
        Count *const c = own();
        if (!c || in != PyInterpreterState_Main() || AtRest::otherInterpreters()) return s;
        for (const PythonThreads::Thread &t : all) if (counts(t)) s.there.push_back(t.id);
        before().clear();
        for (const PythonThreads::Thread &t : all) before().push_back(t.id);
        std::sort(before().begin(), before().end());
        std::sort(s.there.begin(), s.there.end());
        c->begun++;
        PyThreadState *const t = PyThreadState_New(in);
        // (the number first: one that is made since then has begun, and is not done before this thread lets the GIL go. Nothing in between may do that)
        const uint64_t number = t ? PyThreadState_GetID(t) : 0, done = ++c->done, begun = c->begun;
        if (t) {
            PyThreadState_Clear(t);
            PyThreadState_Delete(t);
        }
        if (!t || begun != done) return s;
        static uint64_t last = 0, noted = 0, others = 0;
        if (number-last != done-noted) others++;
        last = number;
        noted = done;
        s.others = others;
        s.known = true;
        return s;
    }

    // Around the making of one of ours, whose thread waits for the GIL in it: before, without the GIL, and after it, with it. Then as it goes, with the GIL
    static bool begins() {
        Count *const c = own();
        if (c) c->begun++;
        return c;
    }
    static void done(const bool begun) {
        if (begun) own()->done++;
        ours().push_back(PyThread_get_thread_ident());
    }
    static void ends() { ours().erase(std::remove(ours().begin(), ours().end(), PyThread_get_thread_ident()), ours().end()); }

    // Whether one is a thread of the program's: inside a function of Python's, or with a state that it keeps
    static bool counts(const PythonThreads::Thread &t) { return !isOurs(t.ident) && (t.inside || std::binary_search(before().begin(), before().end(), t.id)); }
    static bool isOurs(const unsigned long ident) { return std::find(ours().begin(), ours().end(), ident) != ours().end(); }

private:
    // (all that were there at the last look)
    static std::vector<uint64_t> &before() { static std::vector<uint64_t> *const v = new std::vector<uint64_t>; return *v; }
    // (the same in every library that knows the name)
    static constexpr const char *Name = "gpu_lender_thread_states";
    struct Count { std::atomic<uint64_t> begun{0}, done{0}; };
    static_assert(sizeof(Count) == 16 && std::atomic<uint64_t>::is_always_lock_free, "the capsule's 16 bytes");
    static Count *&own() { static Count *c = nullptr; return c; }
    // (ours that are there now: they come and go, and are no reason)
    static std::vector<unsigned long> &ours() { static std::vector<unsigned long> *const v = new std::vector<unsigned long>; return *v; }
};

inline long AtRest::others([[maybe_unused]] PyObject *frames, const unsigned long caller, PyObject *quiet, PyObject *ours, PyObject *idle) {
#if defined(__linux__)
    std::vector<PythonThreads::Thread> threads;
    if (gone() || !isThisProcess()) return -3;
    // (a program without other threads borrows where the system does not let them be looked at, too)
    if (!PyTuple_GET_SIZE(ours) && !PyTuple_GET_SIZE(quiet) && PythonThreads::areOnly(caller)) return 0;
    const Uncollected now;
    if (PythonThreads::read(threads, PyTuple_GET_SIZE(ours)) != PythonThreads::Whole) return -3;
    const uint64_t own = PyThreadState_GetID(PyThreadState_Get());
    const auto inside = [&](const unsigned long ident) { return std::find_if(threads.begin(), threads.end(), [&](const PythonThreads::Thread &t) { return t.inside && t.id != own && t.ident == ident; }); };
    long n = 0;
    const auto keeps = [&](const PythonThreads::Thread &t) { return !t.inside && t.id != own && t.ident != caller && !States::isOurs(t.ident); };
    if (std::any_of(threads.begin(), threads.end(), keeps)) PythonThreads::number(threads);
    for (const PythonThreads::Thread &t : threads) n += (t.inside && t.id != own) || (keeps(t) && PythonThreads::sleepOf(t.tid) != PythonThreads::ForGood);
    n -= inside(caller) != threads.end();
    for (Py_ssize_t i = 0; n >= 0 && i < PyTuple_GET_SIZE(ours); i++) {
        const auto t = inside(PyLong_AsUnsignedLong(PyTuple_GET_ITEM(ours, i)));
        PyFrameObject *const frame = t != threads.end() ? PythonThreads::frameOf(*t) : nullptr;
        n = frame && codeOf(frame) == idle ? n-1 : -1;
        Py_XDECREF(frame);
    }
    for (Py_ssize_t i = 0; n >= 0 && i < PyTuple_GET_SIZE(quiet); i++) if (inside(PyLong_AsUnsignedLong(PyTuple_GET_ITEM(quiet, i))) == threads.end()) n = -2;
#else
    // (nothing is lent here: this count serves the tests of who asks for it, and nobody else. By what frames returns, sys._current_frames)
    const Uncollected now;
    PyObject *const all = PyObject_CallObject(frames, nullptr);
    if (!all) return -3;
    long n = PyDict_Check(all) ? (long)PyDict_Size(all) : -3;
    for (const unsigned long t : {PyThread_get_thread_ident(), caller}) {
        PyObject *const id = PyLong_FromUnsignedLong(t);
        if (n > 0 && id && PyDict_GetItemWithError(all, id)) n--;
        Py_XDECREF(id);
    }
    for (Py_ssize_t i = 0; n >= 0 && i < PyTuple_GET_SIZE(ours); i++) {
        PyObject *const frame = PyDict_GetItemWithError(all, PyTuple_GET_ITEM(ours, i)), *const code = frame ? PyObject_GetAttrString(frame, "f_code") : nullptr;
        n = code && code == idle ? n-1 : -1;
        Py_XDECREF(code);
        PyErr_Clear();
    }
    for (Py_ssize_t i = 0; n >= 0 && i < PyTuple_GET_SIZE(quiet); i++) if (!PyDict_GetItemWithError(all, PyTuple_GET_ITEM(quiet, i))) n = -2;
    Py_DECREF(all);
#endif
    return PyErr_Occurred() ? -3 : n;
}

// How long, in milliseconds, all other Python threads may stand still for a piece of work that so takes less time (it must take less than this). without: what it takes in all if they do
// not have to, 0: it may be asked for in any case. before: how much of that is over. work: what the others have to do for each such piece, as OthersTime says, negative: not known. At the
// worst none of it is done yet, and the program waits for it after the standing still, where it would have been done beside the piece of work. look: what asking takes, as Questions says
inline double mayStandStillFor(const double without, const double before, const double work, const double look) {
    if (without == 0) return std::numeric_limits<double>::infinity();
    return work < 0 || !(without > 0) ? 0 : std::max(0.0, without-before-work-look);
}

// What earlier questions of this process have shown, apart for pieces of work of different size: by powers of two of without (as above)
class Questions {
public:
    enum { Sizes = 32, Kept = 20, Costs = 5 };
    // The CPU time of each thread of the process, in the order of their numbers, and of the whole process, which has that of the threads that have ended too. In milliseconds
    struct Clock { long tid; double cpu; };
    struct Clocks {
        std::vector<Clock> of;
        std::vector<long> python;
        States::Seen states;
        // Whether they were looked at, and one of Python's may have begun since the reading before this one
        bool looked = false, began = false;
        // Whether that is not known, as the reading before had not looked
        bool first = false;
        // (ours: of the lender's own threads that had ended)
        double all = 0, ours = 0;
        bool there = false;
        bool read() {
            readings()++;
#if defined(__linux__)
            // (this thread is one of them, if it is the lender's)
            Own::isThis();
            ours = Own::ended();
            DIR *d = opendir("/proc/self/task");
            PythonThreads::noClocks() = !d;
            if (!d) return false;
            timespec t;
            // (the threads' are read one after the other: the process's in the middle of that)
            clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
            all = ms(t)/2;
            while (const dirent *e = readdir(d)) {
                const long tid = std::atol(e->d_name);
                if (tid > 0 && !clock_gettime(clockOf(tid), &t)) of.push_back({tid, ms(t)});
            }
            closedir(d);
            clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
            all += ms(t)/2;
            std::sort(of.begin(), of.end(), [](const Clock &x, const Clock &y) { return x.tid < y.tid; });
            return there = !of.empty();
#else
            return false;
#endif
        }
#if defined(__linux__)
        // (as pthread_getcpuclockid makes it, but for a thread that has ended an error: the kernel's number is no address)
        static clockid_t clockOf(const long tid) { return (clockid_t)((~(unsigned int)tid) << 3 | 6); }
        static double ms(const timespec &t) { return t.tv_sec*1e3+t.tv_nsec/1e6; }
#endif
    };
    // The CPU time of the lender's own threads, which is none of the others'. Each one notes it right before it ends (a reading in the microseconds until the kernel has ended it too takes it off
    // the others' once, up to one question's time); a thread that has a state of Python's is the reading one, and none of these
    class Own {
    public:
        static bool isThis() {
            static thread_local bool is = false;
            if (is || PyGILState_GetThisThreadState()) return is;
            static thread_local const Own notes;
            return is = true;
        }
        static double ended() { return sum().load(); }
        static double now() {
#if defined(__linux__)
            timespec t;
            return clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) ? 0 : t.tv_sec*1e3+t.tv_nsec/1e6;
#else
            return 0;
#endif
        }
        ~Own() {
            const double ms = now();
            double was = sum().load();
            while (!sum().compare_exchange_weak(was, was+ms)) {}
        }
        Own(const Own&) = delete;
        Own &operator=(const Own&) = delete;
    private:
        Own() {}
        static std::atomic<double> &sum() { static std::atomic<double> ms{0}; return ms; }
    };

    struct Size {
        // The others' clocks at the last question, and what they used from one question to the next: of the last Kept, -1 for none
        Clocks was;
        double used[Kept];
        int next = 0;
    };

    // Whether any piece of work was short of memory less than 5 s ago
    static bool isShort() { return clock()-shortAt().load(std::memory_order_relaxed) < Longest; }
    static std::atomic<double> &shortAt() { static std::atomic<double> t{-1e300}; return t; }
    // Whether a loan has held somebody up in this process, ever: then each read counts for StepTimes, also where steps take more than 5 s
    static std::atomic<bool> &hasHeldUp() { static std::atomic<bool> yes{false}; return yes; }

    // Which Size the last question of a piece of work with an output of so many bytes had (by powers of two), and when one of these was last short of memory
    struct Last { int size = 0; double at = -1e300; };

    // Whether loans that hold others up make a loop shorter: of its pieces of work with an output of so many bytes. As one begins, from the thread caller: may it borrow, beside others? No where another
    // thread has all of it
    static bool begins(const uint64_t bytes, const unsigned long caller) {
        const Hold h(0);
        return h && h.steps(bytes).begins(clock(), caller);
    }
    // As its loan ends: whether it is to be told if that held somebody up. That takes a file for each thread: so after 32 loans in a row that held up nobody only one in eight
    // is looked at. (Not each eighth: one that is held up at every second loan could always fall between these. By the golden ratio: in no short rhythm)
    static bool asksWhoWaits(const uint64_t bytes) {
        const Hold h(0);
        if (!h || h.steps(bytes).now() != StepTimes::Free) return false;
        const uint32_t n = ++h.steps(bytes).loans;
        return n <= 32 || n*2654435769u < 1u<<29;
    }
    static void heldUp(const uint64_t bytes, const double gains) {
        const Hold h(0);
        if (!h) return;
        hasHeldUp() = true;
        h.steps(bytes).heldUp(gains);
        h.steps(bytes).loans = 0;
    }

    // What a question took, and when it was over
    struct Cost { double ms = 0, at = -1e300; };
    // (loans: since one held somebody up)
    struct Steps : StepTimes { using StepTimes::StepTimes; uint32_t loans = 0; };

    // All of it, for one thread at a time: null where another one has it, which is not waited for
    class Hold {
    public:
        explicit Hold(const double without) : Hold(sizeOf(without)) {}
        explicit Hold(const int size) : all(mine()), size(size) { if (all->busy.test_and_set(std::memory_order_acquire)) all = nullptr; }
        ~Hold() { if (all) all->busy.clear(std::memory_order_release); }
        explicit operator bool() const { return all; }
        Size *operator->() const { return &all->sizes[size]; }
        int which() const { return size; }
        Last &last(uint64_t bytes) const { int n = 0; while (bytes >>= 1) n++; return all->last[n]; }
        Steps &steps(uint64_t bytes) const { int n = 0; while (bytes >>= 1) n++; return all->steps[n]; }
        Cost *costs() const { return all->costs; }
        int &nextCost() const { return all->nextCost; }
        Hold(const Hold&) = delete;
        Hold &operator=(const Hold&) = delete;
    private:
        struct All {
#if defined(__linux__)
            const long process = getpid();
#else
            const long process = 0;
#endif
            std::atomic_flag busy = ATOMIC_FLAG_INIT;
            Size sizes[Sizes];
            Last last[64];
            Steps steps[64];
            Cost costs[Costs];
            int nextCost = 0;
            All() {
                for (Size &s : sizes) std::fill(s.used, s.used+Kept, -1.0);
                // (two sizes in one loop: each with an order of its own)
                for (int i = 0; i < 64; i++) steps[i] = Steps(i);
            }
        };
        // (a forked child makes its own: a thread that it does not have may have held its parent's, and was perhaps writing in it. That one stays where it is)
        static All *mine() {
            // (there before the program starts: no lock for a first use, which a fork could leave taken)
            static std::atomic<All*> now{nullptr};
#if defined(__linux__)
            const long process = getpid();
#else
            const long process = 0;
#endif
            All *a = now.load();
            if (a && a->process == process) return a;
            All *made = new All;
            if (now.compare_exchange_strong(a, made)) return made;
            delete made;
            return a;
        }
        static int sizeOf(const double without) { return without > 0 ? 1+std::min(std::max(std::ilogb(without)+10, 0), Sizes-2) : 0; }
        All *all;
        int size;
    };

    // What a question takes: the middle one of the last five's, of those less than 5 s ago (the lower one of two), 0: there was none. More than that must be there to gain. One alone that took
    // long, as beside other programs on the same CPUs, so says nothing against the next. (When to ask again after one in vain is the library's to say.) False: another thread has all of it
    static bool last(double &look) {
        look = 0;
        const Hold h(0);
        if (!h) return false;
        std::vector<double> took;
        const double t = clock();
        for (int i = 0; i < Costs; i++) if (t-h.costs()[i].at < Longest) took.push_back(h.costs()[i].ms);
        std::sort(took.begin(), took.end());
        if (!took.empty()) look = took[(took.size()-1)/2];
        return true;
    }
    static void asked(const double took) {
        const Hold h(0);
        if (!h) return;
        h.costs()[h.nextCost()++%Costs] = {took, clock()};
    }

    static double clock() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count()+ahead().load(std::memory_order_relaxed); }

    // (for the tests: how far this clock is ahead, and how often the threads' were read)
    static std::atomic<double> &ahead() { static std::atomic<double> ms{0}; return ms; }
    static std::atomic<long> &readings() { static std::atomic<long> n{0}; return n; }
    // (milliseconds: for how long what is known of the reads goes on)
    enum { Longest = 5000 };
};

// The CPU time that the other Python threads use for each piece of work: from one for which their clocks were read to the next of its size, whichever thread asks. They are read as one
// asks, and at the end of each that asks nothing while such work is short of memory (over). The time of a thread that has ended since
// counts too, whatever thread it was, and so does that of a new one, but where States saw no thread of Python's begin or end meanwhile: a C library's then, as OpenMP starts and
// ends them where a team changes its size. That of the C libraries' threads that go on and never ask for the GIL never does: they never have to stand still
class OthersTime {
public:
    OthersTime() = default;
    // With the GIL, as a piece of work of the calling thread begins
    static OthersTime begin() {
        OthersTime t;
        t.at = Questions::clock();
        t.several = PyDict_Check(activeThreads()) && PyDict_Size(activeThreads()) > 1;
        // (as the clocks are read: not in a program whose work is never short of memory)
        t.looked = t.several && Questions::isShort();
        if (t.looked) {
            std::vector<PythonThreads::Thread> all;
            const bool whole = PythonThreads::read(all, false) == PythonThreads::Whole;
            PythonThreads::number(all);
            const unsigned long me = PyThread_get_thread_ident();
            for (const PythonThreads::Thread &s : all) if (s.tid > 0 && s.ident != me && s.inside && !States::isOurs(s.ident)) t.others_.push_back(s.tid);
            // (this thread itself may have been held up by a loan that another one asked for)
            const long own = (long)PyThread_get_thread_native_id();
            for (const Caller &c : callers()) if (c.tid != own && t.at < c.until) t.others_.push_back(c.tid);
            if (whole) t.states = States::look(all);
        }
        t.known = t.several && list(t.others_);
        return t;
    }

    // With the GIL, as others have stood still for a loan, right before they may go on: those of a C library's threads that wait for the GIL now were held up by it, and their time counts from
    // now on, for 5 s: a loan after that shows them again. No others of that library's: one can keep a state, work much between the pieces of work, and never ask for the GIL while one is under way
    // -> whether the loan held up any thread, looked for among Python's own too if all_. Yes where that cannot be told, as for a state that the caller made for another thread. (One that a third thread
    // uses has its maker's number: what that one does counts)
    static bool heldUp(const unsigned long caller, const bool all_) {
        std::vector<PythonThreads::Thread> all;
        if (PythonThreads::read(all, false) != PythonThreads::Whole) return true;
        PythonThreads::number(all);
        const uint64_t own = PyThreadState_GetID(PyThreadState_Get());
        bool any = false;
        const double now = Questions::clock();
        std::vector<Caller> &c = callers();
        c.erase(std::remove_if(c.begin(), c.end(), [&](const Caller &x) { return x.until <= now; }), c.end());
        for (const PythonThreads::Thread &t : all) {
            if (t.id == own || States::isOurs(t.ident)) continue;
            if (t.inside) { any = any || (all_ && t.ident != caller && PythonThreads::waitsForGil(t.tid)); continue; }
            any = any || t.ident == caller;
            // (where that cannot be read it counts, and less is borrowed)
            if (!PythonThreads::waitsForGil(t.tid)) continue;
            any = true;
            if (t.tid <= 0) continue;
            const auto is = std::find_if(c.begin(), c.end(), [&](const Caller &x) { return x.tid == t.tid; });
            if (is != c.end()) is->until = now+Questions::Longest; else c.push_back({t.tid, now+Questions::Longest});
        }
        return any;
    }

    // Milliseconds since it began
    double before() const { return Questions::clock()-at; }

    // Whether there was another Python thread as it began
    bool others() const { return several; }

    // Without the GIL, or with it. The most that they used for one of the last twenty pieces of this size: at the worst so one in 21 is wrong. Negative: not known, as at the first question,
    // or where a clock cannot be read, or another thread asks. The first question of a piece of work counts
    // bytes: of its output
    double work(const double without, const uint64_t bytes) {
        if (asked || !several) return most;
        asked = true;
        Questions::Clocks is;
        const bool read = is.read();
        const Questions::Hold h(without);
        if (!h) return most;
        // (after a break of 5 s without one of this size: what the others used meanwhile is no single piece's. What is known of the last twenty stays, also where the others have begun
        // to work since: they stand still for one loan in 5 s at the most then; where that is nothing, it is at the least no more than all of it)
        const double t = Questions::clock();
        const bool goesOn = t-h.last(bytes).at < Questions::Longest;
        h.last(bytes) = {h.which(), t};
        Questions::shortAt() = t;
        Questions::Clocks &was = h->was;
        if (known && read && was.there) {
            const Used used = since(was, is);
            const double before = *std::max_element(h->used, h->used+Questions::Kept);
            if (goesOn) note(h, used);
            const bool counts = goesOn || before < 0;
            // (the first one of all, or after a break, has not looked at the states, and the next one does not know what began just before it: now all counts, but not for the next twenty, as a
            // C library's may be in it)
            atMost = counts ? std::max(before, used.sum) : before;
            most = counts && used.all == used.sum ? std::max(before, used.least) : atMost;
        }
        moves(is, was);
        return most;
    }

    // Whether confirm has something to look for
    bool isOpen() const { return atMost > most || lower.size; }

    // With the GIL, after work or over: whether no thread of Python's began or ended up to now either. If one did, work's answer is another one: all counts
    bool confirm() {
        if (!isOpen()) return true;
        const bool yes = states.same(States::look());
        if (yes && lower.size) {
            // (where another thread has it, all of it stays counted)
            const Questions::Hold h(lower.size-1);
            if (h && h->used[lower.at] == lower.from) h->used[lower.at] = lower.to;
        }
        lower = {};
        if (!yes) most = atMost;
        atMost = most;
        return yes;
    }

    // Without the GIL, or with it, at the end of a piece of work that has asked nothing: else what the others did for it would count as done for the next one that asks. The clocks are read
    // only while work with such an output is short of memory: one asked, or was put off (as this one: putOff), less than 5 s ago. Where one cannot be read, or another thread asks, nothing
    // is noted: the next interval is too long then, and never too short
    void over(const bool putOff, const uint64_t bytes) {
        if (asked || !several) return;
        asked = true;
        // (then none with such an output was either: what is known is not looked at, which takes a call of the system)
        if (!Questions::isShort()) return;
        int size;
        {
            const Questions::Hold h(0);
            if (!h) return;
            Questions::Last &last = h.last(bytes);
            const double t = Questions::clock();
            if (t-last.at >= Questions::Longest) return;
            if (putOff) {
                last.at = t;
                Questions::shortAt() = t;
            }
            size = last.size;
        }
        Questions::Clocks is;
        if (!known || !is.read()) return;
        const Questions::Hold h(size);
        if (!h || !h->was.there) return;
        note(h, since(h->was, is));
        moves(is, h->was);
    }

private:
    // sum: all of it. all: what counts for the next ones too. least: that without what is a C library's, if confirm says so
    struct Used { double least, all, sum; };

    // Whether the states were looked at both as this piece of work began and for the last reading
    bool seen(const Questions::Clocks &was) const { return looked && was.looked; }

    void moves(Questions::Clocks &is, Questions::Clocks &was) const {
        is.python = others_;
        is.looked = looked;
        is.first = !seen(was);
        is.began = !was.states.noneBegan(states);
        is.states = states;
        std::swap(was, is);
    }

    // Among the last twenty. (All of it, until confirm)
    void note(const Questions::Hold &h, const Used &used) {
        const int at = h->next++%Questions::Kept;
        h->used[at] = used.all;
        if (used.least < used.all) lower = {h.which()+1, at, used.all, used.least};
    }

    // What the others used from one reading of the clocks to the next
    Used since(const Questions::Clocks &was, const Questions::Clocks &is) const {
        double used = 0, fresh = 0, ended = is.all-was.all;
        const auto in = [](const std::vector<long> &of, long tid) { return std::binary_search(of.begin(), of.end(), tid); };
        for (const Questions::Clock &c : is.of) {
            const auto o = std::lower_bound(was.of.begin(), was.of.end(), c.tid, [](const Questions::Clock &x, long tid) { return x.tid < tid; });
            const bool there = o != was.of.end() && o->tid == c.tid && o->cpu <= c.cpu;
            const double now = c.cpu-(there ? o->cpu : 0);
            ended -= now;
            // (one that Python has done with is there for a moment more: one that was Python's at the last question, or that is new)
            if (in(others_, c.tid) || in(was.python, c.tid)) used += now;
            else if (!there) fresh += now;
        }
        const double sum = used+fresh+std::max(0.0, ended-(is.ours-was.ours));
        // (one that began before was may be known to nobody yet but itself: all counts once more)
        const bool same = seen(was) && was.states.same(states);
        if (!seen(was) || (was.first && same)) return {used, used, sum};
        return {same && !was.began ? used : sum, sum, sum};
    }

    // (the threads that heldUp has found, and until when they count)
    struct Caller { long tid; double until; };
    static std::vector<Caller> &callers() { static std::vector<Caller> *const v = new std::vector<Caller>; return *v; }

    // The kernel's numbers of all of threading's threads but the calling one, put in order with those that are there: a C library's that keep a state, or have been held up
    static bool list(std::vector<long> &got) {
        PyObject *all = PyDict_Items(activeThreads());
        const unsigned long me = PyThread_get_thread_ident();
        bool ok = all;
        for (Py_ssize_t i = 0; ok && i < PyList_GET_SIZE(all); i++) {
            PyObject *of = PyList_GET_ITEM(all, i);
            const unsigned long ident = PyLong_AsUnsignedLong(PyTuple_GET_ITEM(of, 0));
            if (ident == me) continue;
            const long tid = AtRest::numberOf(PyTuple_GET_ITEM(of, 1));
            // (an entry of a thread that the kernel does not know any more: one that Python did not start stays, up to Python 3.12, once it has asked for its name. The main thread's
            // that is not known is that of before a fork)
            ok = tid > 0 && (std::strcmp(Py_TYPE(PyTuple_GET_ITEM(of, 1))->tp_name, "_MainThread") || AtRest::lives(tid));
            got.push_back(tid);
        }
        Py_XDECREF(all);
        PyErr_Clear();
        std::sort(got.begin(), got.end());
        return ok;
    }

    std::vector<long> others_;
    States::Seen states;
    // (the entry that confirm may lower: the Size's number and 1, where, what it is, to what)
    struct { int size, at; double from, to; } lower{};
    double at = 0, most = -1, atMost = -1;
    bool several = false, known = false, asked = false, looked = false;
};


}

#endif
