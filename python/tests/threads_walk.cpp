// For threads_walk.py: threads_at_rest.h, called in the order in which lender.h calls it, with no GPU and no pybind11. (F: a function for Python)
#include <Python.h>
#include <unistd.h>
// (how often the header asks for the number of the process: a call of the system)
static long Pids = 0;
#define getpid() (Pids++, getpid())
#include "threads_at_rest.h"
// (src/ beside python/ in a clone; in it where a wheel is built, as setup.py needs it)
#if __has_include("../../src/gpu/questioncosts.h")
#include "../../src/gpu/questioncosts.h"
#define COSTS
#elif __has_include("../src/gpu/questioncosts.h")
#include "../src/gpu/questioncosts.h"
#define COSTS
#endif
// (Missed: of the loans at whose end engine's thread had wanted the GIL for 1 to 4 ms, so that it was surely in the first of its waits of 5 ms)
#define HELDUP const bool all = !Rule || Questions::asksWhoWaits(1 << 20); Looked += all; const double wants = Asked ? now_()-Asked : 0; Held = held = OthersTime::heldUp(me, all); Missed += wants > 1 && wants < 4 && !held;
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <pthread.h>
#include <omp.h>
#include <signal.h>
#include <sys/mman.h>
static double now_(){ return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
// (what engine's thread has to do, and since when it has wanted the GIL for it, or 0)
static std::atomic<double> *Works = new std::atomic<double>(0), Asked{0}; static PyObject *Hook = nullptr;
static void nap(double ms){ if(ms > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms)); }
static double cpu_(){ timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
static void spin(double ms){ const double e = cpu_()+ms; while(cpu_() < e); }
#define F(name) static PyObject *name(PyObject *, PyObject *a)
// step(question, W, Z, K, arm, honest): one read, as PyLender and the library do it. W ms before its question; Z ms more with memory of its own, or K with the GIL kept.
// arm 0: never asks; 2: as built. honest 0: zeroMs is W+Z, as in the teams scene; 1: what the read has taken up to its question, and Z, as the library has it (forecast's toldZeroMs)
// -> (lent, why, left, work, look, before, ms from the question to the GIL). why: 0 lent, 1 another thread asks, 2 the price without the GIL, 3 the price after confirm, 4 not at rest, 5 not asked
// rule(k, order): 0: without StepTimes, 1: with it. pauses(1): no question for 50 times what one in vain took, twice as long after each further one in vain in a row, 5 s at the most, as the library. held(): whether the last loan had
// held somebody up, -1: none was given. now(): what StepTimes says
static int Rule = 1, Held = -1, Looked = 0, Missed = 0; static bool Pauses = false; static double pauseTill = 0, atEnd[2]; static int inVain = 0;
F(now){ const Questions::Hold h(0); return PyLong_FromLong(h ? h.steps(1 << 20).now() : -1); }
F(rule){ unsigned long long order = 1; if(!PyArg_ParseTuple(a, "i|K", &Rule, &order)) return nullptr;
    { const Questions::Hold h(0); if(h) h.steps(1 << 20) = Questions::Steps(order); }
    Py_RETURN_NONE; }
// costs([(ms passed, ms that a question then took, or -1)]): after each what the lender takes off a read's own way for the next question (Questions::last), and what the library takes off
// an offer's time for it (gpuaskwhen::Costs): by one rule, or a loan is held against its own way with that once too often or too seldom.
// (None: a library that has no such file)
#ifdef COSTS
F(costs){ PyObject *l; if(!PyArg_ParseTuple(a, "O!", &PyList_Type, &l)) return nullptr; gpuaskwhen::Costs of; PyObject *out = PyList_New(0);
    const auto now = []{ return gpuaskwhen::Costs::Time(std::chrono::duration_cast<gpuaskwhen::Costs::Time::duration>(std::chrono::duration<double, std::milli>(Questions::clock()))); };
    for(Py_ssize_t i = 0; out && i < PyList_GET_SIZE(l); i++){ double passed, took, look = -1; if(!PyArg_ParseTuple(PyList_GET_ITEM(l, i), "dd", &passed, &took)){ Py_CLEAR(out); break; }
        Questions::ahead() = Questions::ahead()+passed; if(took >= 0){ Questions::asked(took); of.took(took, now()); }
        const bool known = Questions::last(look); PyObject *x = Py_BuildValue("(dd)", known ? look : -1., of.last(now())); if(!x || PyList_Append(out, x)) Py_CLEAR(out); Py_XDECREF(x); }
    return out; }
#else
F(costs){ Py_RETURN_NONE; }
#endif
F(held){ return PyLong_FromLong(Held); }
F(looked){ const int n = Looked; Looked = 0; return PyLong_FromLong(n); }
F(missed){ const int n = Missed; Missed = 0; return PyLong_FromLong(n); }
F(pids){ const long n = Pids; Pids = 0; return PyLong_FromLong(n); }
// found(quiet, every, start): after so many loans that held up nobody, each so-manyth holds somebody up: how many of these until one was looked at
F(found){ int quiet, every, start, n = 0; if(!PyArg_ParseTuple(a, "iii", &quiet, &every, &start)) return nullptr;
    { const Questions::Hold h(0); h.steps(1 << 20) = Questions::Steps(1); } for(int i = 0; i < quiet; i++) Questions::asksWhoWaits(1 << 20);
    for(int i = 0; i < 20000; i++){ const bool holds = i%every == start; n += holds; if(Questions::asksWhoWaits(1 << 20) && holds) return PyLong_FromLong(n); } return PyLong_FromLong(-1); }
F(pauses){ int y; if(!PyArg_ParseTuple(a, "i", &y)) return nullptr; Pauses = y; pauseTill = 0; inVain = 0; Py_RETURN_NONE; }
F(ahead){ double ms; if(!PyArg_ParseTuple(a, "d", &ms)) return nullptr; Questions::ahead() = Questions::ahead()+ms; Py_RETURN_NONE; }
F(clocks){ timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return Py_BuildValue("(ddddd)", t.tv_sec*1e3+t.tv_nsec/1e6, cpu_(), Questions::Own::ended(), atEnd[0], atEnd[1]); }
F(step){
    PyObject *q; double W, Z, K; int arm, honest; if(!PyArg_ParseTuple(a, "Odddii", &q, &W, &Z, &K, &arm, &honest)) return nullptr;
    const unsigned long me = PyThread_get_thread_ident(); double left = 0, work = -2, look = 0, before = 0, waited = 0; int why = 5; bool may = true, held = false; Held = -1;
    AtRest::begin(); States::find(); OthersTime o = OthersTime::begin();
    if(Rule && o.others() && (Questions::hasHeldUp() || Questions::isShort())) may = Questions::begins(1 << 20, me);
    if(arm == 2 && Pauses && now_() < pauseTill){ arm = 1; why = 7; }
    Py_BEGIN_ALLOW_THREADS
    nap(W);
    if(arm == 2){
        const double without = honest ? o.before()+Z : W+Z; double b;
        std::thread([&]{
            const double at = Questions::clock(); bool told = false;
            const auto pays = [&](double w){ work = w; if(!Questions::last(look)) return 1; b = before = o.before(); left = without-b-K; return K < (o.others() ? mayStandStillFor(without, b, w, look) : mayStandStillFor(without, b, 0, look)) ? 0 : 2; };
            const double asks = now_();
            why = pays(o.work(without, 1 << 20));
            if(!why && !may) why = 6;
            if(why) return;
            const bool isNew = !PyGILState_GetThisThreadState(), noted = isNew && States::begins(); const double t = now_();
            const PyGILState_STATE s = PyGILState_Ensure(); if(isNew) States::done(noted); waited = now_()-t;
            if(!o.confirm() && (why = pays(o.work(0, 0)))) { why = 3; }
            else {
                // (as hold: let go of first, and for 1 ms again and again)
                const double from = now_(); why = 4;
                for(int i = 0; why; i++){ PyThreadState *x = PyEval_SaveThread(); if(i) nap(.1); PyEval_RestoreThread(x); if(AtRest::look(q, me)){ why = 0; break; } PyErr_Clear(); if(now_()-from > 1) break; }
                // (as lend(): the question's cost ends where the block is granted; the loan is not in it)
                Questions::asked(Questions::clock()-at); told = true;
                if(!why){ nap(K); timespec c; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &c); atEnd[0] = c.tv_sec*1e3+c.tv_nsec/1e6; atEnd[1] = Questions::Own::ended();
                    HELDUP }
            }
            States::ends(); PyGILState_Release(s);
            if(!told) Questions::asked(Questions::clock()-at);
            if(!why) inVain = 0; else if(why == 4){ inVain++; pauseTill = now_()+std::min(5000., 50*(now_()-asks)*(1 << std::min(inVain-1, 12))); }
        }).join();
    }
    if(why) nap(Z);
    if(arm == 1) o.over(false, 1 << 20);
    Py_END_ALLOW_THREADS
    if(o.isOpen()) o.confirm();
    if(Rule && held) Questions::heldUp(1 << 20, left);
    return Py_BuildValue("(iiddddd)", !why, why, left, work, look, before, waited);
}
// look(q): AtRest::look on a thread of C's. begins(): the beginning of a read, where reads are short of memory. states(): one look at the states -> (known, others)
static unsigned long Asker = 0;
F(asker){ return PyLong_FromUnsignedLong(Asker); }
F(look){ PyObject *q; if(!PyArg_ParseTuple(a, "O", &q)) return nullptr; const unsigned long me = PyThread_get_thread_ident(); int yes = 0; AtRest::begin();
    Py_BEGIN_ALLOW_THREADS std::thread([&]{ Asker = PyThread_get_thread_ident(); PyGILState_STATE s = PyGILState_Ensure(); yes = AtRest::look(q, me); PyErr_Clear(); PyGILState_Release(s); }).join(); Py_END_ALLOW_THREADS return PyBool_FromLong(yes); }
// bare(): as look, with the same thread of C's and the same GIL, and no look: the control. crash(): where a crash is, on stderr
#include <execinfo.h>
#include <unistd.h>
static void where(int, siginfo_t *i, void *){ void *b[40]; dprintf(2, "CRASH at address %p, code %d, thread %ld of process %d\n", i->si_addr, i->si_code, (long)syscall(SYS_gettid), (int)getpid()); backtrace_symbols_fd(b, backtrace(b, 40), 2); _exit(139); }
F(crash){ void *b[4]; backtrace(b, 4); static char alt[1 << 16]; struct sigaction s{}; s.sa_sigaction = where; s.sa_flags = SA_SIGINFO; sigaction(SIGSEGV, &s, nullptr); sigaction(SIGBUS, &s, nullptr); (void)alt; Py_RETURN_NONE; }
F(bare){ AtRest::begin(); Py_BEGIN_ALLOW_THREADS std::thread([&]{ PyGILState_STATE s = PyGILState_Ensure(); PyGILState_Release(s); }).join(); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
F(begins){ AtRest::begin(); States::find(); Questions::shortAt() = Questions::clock(); OthersTime o = OthersTime::begin(); Py_RETURN_NONE; }
F(states){ AtRest::begin(); States::find(); const States::Seen s = States::look(); return Py_BuildValue("(iK)", (int)s.known, (unsigned long long)s.others); }
F(gone){ return PyBool_FromLong(AtRest::gone()); }
// A pool of a C library's threads that stay. give(f, ms, n): n pieces of work: f() with the GIL (PyGILState_Ensure and _Release around each, so with a new state each time, or, once keeps(1) was said
// before the pool, on a state that each keeps), then ms of C. done(): waits for all of them. grow(k)
struct Pool { std::mutex m; std::condition_variable cv, over; std::deque<std::pair<PyObject*, double>> q; int busy = 0; } *P = new Pool; static bool KEEPS = false;
F(keeps){ int k; if(!PyArg_ParseTuple(a, "i", &k)) return nullptr; KEEPS = k; Py_RETURN_NONE; }
F(grow){ int k; if(!PyArg_ParseTuple(a, "i", &k)) return nullptr; for(int i = 0; i < k; i++) std::thread([]{ if(KEEPS){ PyGILState_Ensure(); PyEval_SaveThread(); }
    for(;;){ std::pair<PyObject*, double> w; { std::unique_lock<std::mutex> g(P->m); P->cv.wait(g, []{ return !P->q.empty(); }); w = P->q.front(); P->q.pop_front(); P->busy++; }
        PyGILState_STATE s = PyGILState_Ensure(); PyObject *r = PyObject_CallObject(w.first, nullptr); if(!r) PyErr_Print(); Py_XDECREF(r); Py_DECREF(w.first); PyGILState_Release(s); spin(w.second);
        { std::lock_guard<std::mutex> g(P->m); P->busy--; } P->over.notify_all(); } }).detach(); Py_RETURN_NONE; }
F(give){ PyObject *f; double ms, after = 0; int n; if(!PyArg_ParseTuple(a, "Odi|d", &f, &ms, &n, &after)) return nullptr; for(int i = 0; i < n; i++) Py_INCREF(f);
    const auto put = [=]{ { std::lock_guard<std::mutex> g(P->m); for(int i = 0; i < n; i++) P->q.push_back({f, ms}); P->busy += after > 0 ? -1 : 0; } P->cv.notify_all(); };
    if(after > 0){ { std::lock_guard<std::mutex> g(P->m); P->busy++; } std::thread([=]{ nap(after); put(); }).detach(); } else put(); Py_RETURN_NONE; }
F(done){ Py_BEGIN_ALLOW_THREADS { std::unique_lock<std::mutex> g(P->m); P->over.wait(g, []{ return P->q.empty() && !P->busy; }); } Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// once(f, ms, n): the same work on n new threads that end; joined by done1()
static std::vector<std::thread> *T = new std::vector<std::thread>;
F(once){ PyObject *f; double ms, after; int n; if(!PyArg_ParseTuple(a, "Odid", &f, &ms, &n, &after)) return nullptr; for(int i = 0; i < n; i++){ Py_INCREF(f); T->emplace_back([=]{ nap(after); PyGILState_STATE s = PyGILState_Ensure(); PyObject *r = PyObject_CallObject(f, nullptr); Py_XDECREF(r); Py_DECREF(f); PyGILState_Release(s); spin(ms); }); } Py_RETURN_NONE; }
F(done1){ Py_BEGIN_ALLOW_THREADS for(auto &t : *T) t.join(); Py_END_ALLOW_THREADS T->clear(); Py_RETURN_NONE; }
// quits(ms): lets the GIL go, sleeps, and ends the thread there (pthread_exit)
F(quits){ double ms; if(!PyArg_ParseTuple(a, "d", &ms)) return nullptr; PyEval_SaveThread(); nap(ms); pthread_exit(nullptr); return nullptr; }
// ended(f, bytes, ms): a C thread with a stack of so many bytes calls f(), and ms later is cancelled, as QThread::terminate does; it is waited for
static void *calls(void *f){ PyGILState_STATE s = PyGILState_Ensure(); PyObject *r = PyObject_CallObject((PyObject*)f, nullptr); Py_XDECREF(r); PyGILState_Release(s); return nullptr; }
F(ended){ PyObject *f; long bytes; double ms; if(!PyArg_ParseTuple(a, "Old", &f, &bytes, &ms)) return nullptr; Py_INCREF(f); pthread_attr_t at; pthread_attr_init(&at); if(bytes) pthread_attr_setstacksize(&at, bytes); pthread_t t;
    Py_BEGIN_ALLOW_THREADS pthread_create(&t, &at, calls, f); nap(ms); pthread_cancel(t); pthread_join(t, nullptr); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// A second pool, of threads that have no state of Python's at all, as blosc's or a decoder's: serve(ms, n): n of them work ms each, and the caller waits for them without the GIL. spins(n): n threads that work all the time.
// alone(ms): works ms on this thread without the GIL
static Pool *P2 = new Pool;
F(serve){ double ms; int n; if(!PyArg_ParseTuple(a, "di", &ms, &n)) return nullptr; static int there = 0; for(; there < n; there++) std::thread([]{ for(;;){ double w; { std::unique_lock<std::mutex> g(P2->m); P2->cv.wait(g, []{ return !P2->q.empty(); }); w = P2->q.front().second; P2->q.pop_front(); P2->busy++; } spin(w); { std::lock_guard<std::mutex> g(P2->m); P2->busy--; } P2->over.notify_all(); } }).detach();
    Py_BEGIN_ALLOW_THREADS { std::lock_guard<std::mutex> g(P2->m); for(int i = 0; i < n; i++) P2->q.push_back({nullptr, ms}); } P2->cv.notify_all(); { std::unique_lock<std::mutex> g(P2->m); P2->over.wait(g, []{ return P2->q.empty() && !P2->busy; }); } Py_END_ALLOW_THREADS Py_RETURN_NONE; }
F(spins){ int n; if(!PyArg_ParseTuple(a, "i", &n)) return nullptr; for(int i = 0; i < n; i++) std::thread([]{ for(;;) spin(1000); }).detach(); Py_RETURN_NONE; }
F(alone){ double ms; if(!PyArg_ParseTuple(a, "d", &ms)) return nullptr; Py_BEGIN_ALLOW_THREADS spin(ms); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// omp(k, ms): a parallel part of k threads, ms each. idle(n): n C threads that come and go, so that stacks are used again
F(omp){ int k; double ms; if(!PyArg_ParseTuple(a, "id", &k, &ms)) return nullptr; Py_BEGIN_ALLOW_THREADS
#pragma omp parallel num_threads(k)
    spin(ms);
    Py_END_ALLOW_THREADS Py_RETURN_NONE; }
F(others){ int n; if(!PyArg_ParseTuple(a, "i", &n)) return nullptr; Py_BEGIN_ALLOW_THREADS { std::vector<std::thread> t; for(int i = 0; i < n; i++) t.emplace_back([]{ volatile char x[60000]; for(int k = 0; k < 60000; k++) x[k] = (char)0x5a; nap(1); }); for(auto &x : t) x.join(); } Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// count(caller, quiet, ours, idle): AtRest::others on a thread of C's. refuses(yes): as where process_vm_readv is refused. why(): the sentence. forked(): as lender.h in a forked child. walk() -> (answer, [(id, ident, tid, inside, frame or None), ...])
F(count){ PyObject *quiet, *ours, *idle; if(!PyArg_ParseTuple(a, "O!O!O", &PyTuple_Type, &quiet, &PyTuple_Type, &ours, &idle)) return nullptr; const unsigned long me = PyThread_get_thread_ident(); long n = 0; AtRest::begin(); States::find();
    Py_BEGIN_ALLOW_THREADS std::thread([&]{ PyGILState_STATE s = PyGILState_Ensure(); n = AtRest::others(PySys_GetObject("_current_frames"), me, quiet, ours, idle); PyErr_Clear(); PyGILState_Release(s); }).join(); Py_END_ALLOW_THREADS return PyLong_FromLong(n); }
F(refuses){ int yes; if(!PyArg_ParseTuple(a, "i", &yes)) return nullptr; PythonThreads::refuses() = yes; Py_RETURN_NONE; }
F(why){ const char *w = AtRest::whyNot(); if(!w) Py_RETURN_NONE; return PyUnicode_FromString(w); }
F(forked){ AtRest::forked(); States::find(true); Py_RETURN_NONE; }
F(walk){ std::vector<PythonThreads::Thread> all; const int r = PythonThreads::read(all, true); PyObject *l = PyList_New(0); for(auto &t : all){ PyFrameObject *const frame = PythonThreads::frameOf(t); PyObject *x = Py_BuildValue("(KkliN)", (unsigned long long)t.id, t.ident, t.tid, (int)t.inside, frame ? (PyObject*)frame : Py_BuildValue("")); PyList_Append(l, x); Py_DECREF(x); } return Py_BuildValue("(iN)", r, l); }
// leftover(ident, q, caller, at, tid): AtRest::look, while the place where that thread's innermost frame is noted, on its C stack, holds the address at, as a stack that is in use again can; tid: and while the
// state has that number of the kernel's, 0: its own -> (the look, whether at is a frame, what frameOf makes of it). stackOf(ident) -> (the beginning of its state's own stack, the end of what is in use, its innermost frame, tid)
F(leftover){ unsigned long who, c, at; long tid; PyObject *q; if(!PyArg_ParseTuple(a, "kOkkl", &who, &q, &c, &at, &tid)) return nullptr;
#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030D0000
    for(PyThreadState *t = PyInterpreterState_ThreadHead(PyInterpreterState_Get()); t; t = t->next) if(t->thread_id == who && t->cframe){ auto *const was = t->cframe->current_frame; const auto of = t->native_thread_id; t->cframe->current_frame = (decltype(t->cframe->current_frame))at; if(tid) t->native_thread_id = tid;
        const int yes = AtRest::look(q, c); PyErr_Clear(); t->cframe->current_frame = was; t->native_thread_id = of; PythonThreads::Thread x{t->id, who, 0, true, (void*)at, (const char*)t->datastack_top};
        const bool in = at >= (unsigned long)&t->datastack_chunk->data && at < (unsigned long)t->datastack_top; const int is = in && PythonThreads::isFrame(x, nullptr); PyFrameObject *const frame = in ? PythonThreads::frameOf(x) : nullptr;
        return Py_BuildValue("(iiN)", yes, is, frame ? (PyObject*)frame : Py_BuildValue("")); }
#endif
    Py_RETURN_NONE; }
// number(ident, tid): that state has the number tid from now on, as after a fork in the first releases of Python 3.11
F(number){ unsigned long who; long tid; if(!PyArg_ParseTuple(a, "kl", &who, &tid)) return nullptr;
#if PY_VERSION_HEX >= 0x030B0000
    for(PyThreadState *t = PyInterpreterState_ThreadHead(PyInterpreterState_Get()); t; t = t->next) if(t->thread_id == who) t->native_thread_id = tid;
#endif
    Py_RETURN_NONE; }
F(stackOf){ unsigned long who; if(!PyArg_ParseTuple(a, "k", &who)) return nullptr;
#if PY_VERSION_HEX >= 0x030B0000
    for(PyThreadState *t = PyInterpreterState_ThreadHead(PyInterpreterState_Get()); t; t = t->next) if(t->thread_id == who)
#if PY_VERSION_HEX >= 0x030D0000
        return Py_BuildValue("(kkkl)", (unsigned long)t->datastack_chunk, (unsigned long)t->datastack_top, (unsigned long)t->current_frame, (long)t->native_thread_id);
#else
        return Py_BuildValue("(kkkl)", (unsigned long)t->datastack_chunk, (unsigned long)t->datastack_top, (unsigned long)t->cframe->current_frame, (long)t->native_thread_id);
#endif
#endif
    Py_RETURN_NONE; }
// traces(q, from, to): AtRest::look on a thread of C's with a stack made here: how many addresses from from up to to it has left on that -> (the look, where they are from the first on)
F(traces){ PyObject *q; unsigned long from, to; if(!PyArg_ParseTuple(a, "Okk", &q, &from, &to)) return nullptr; const size_t bytes = 1 << 20; unsigned long *m = (unsigned long*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_STACK, -1, 0);
    static struct { PyObject *q; unsigned long me; int yes; } w; w = {q, PyThread_get_thread_ident(), 0}; AtRest::begin(); pthread_t t; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstack(&at, m, bytes);
    Py_BEGIN_ALLOW_THREADS pthread_create(&t, &at, [](void*) -> void* { const PyGILState_STATE s = PyGILState_Ensure(); w.yes = AtRest::look(w.q, w.me); PyErr_Clear(); PyGILState_Release(s); return nullptr; }, nullptr); pthread_join(t, nullptr); Py_END_ALLOW_THREADS
    PyObject *l = PyList_New(0); for(size_t i = 0; i < bytes/8; i++) if(m[i] >= from && m[i] < to){ PyObject *n = PyLong_FromLong((m[i]-from)/8); PyList_Append(l, n); Py_DECREF(n); } munmap(m, bytes); return Py_BuildValue("(iN)", w.yes, l); }
// moved(ident, words): what frameOf makes of an address so many words behind the frame of that thread: it, or None. fake(words): no code object, but with the size of one's frame where that has it
F(moved){ unsigned long who; long words; if(!PyArg_ParseTuple(a, "kl", &who, &words)) return nullptr; std::vector<PythonThreads::Thread> all; PythonThreads::read(all, true); PyFrameObject *frame = nullptr;
    for(auto &t : all) if(t.ident == who && t.frame){ t.frame = (const char*)t.frame+8*words;
#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030D0000
        const bool is = PythonThreads::isFrame(t, nullptr);
#else
        const bool is = false;
#endif
        frame = PythonThreads::frameOf(t); if(!frame && is) return PyUnicode_FromString("a frame, but not begun"); } return frame ? (PyObject*)frame : Py_BuildValue(""); }
F(fake){ int words; if(!PyArg_ParseTuple(a, "i", &words)) return nullptr; PyObject *b = PyBytes_FromStringAndSize(nullptr, sizeof(PyCodeObject)+64); memset(PyBytes_AS_STRING(b), 0, sizeof(PyCodeObject)+64);
#if PY_VERSION_HEX >= 0x030C0000
    ((PyCodeObject*)b)->co_framesize = words;
#elif PY_VERSION_HEX >= 0x030B0000
    ((PyCodeObject*)b)->co_nlocalsplus = words-9;
#endif
    return b; }
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
// planted(what): a walk over a list made here, of three states, me the last one -> the answer. good; gone: the second one's memory is; back: the third one points back to none; foreign: the second one is another
// interpreter's; ring: the last one goes on to the second, which points back to it; without: me is not in it
F(planted){ const char *w; if(!PyArg_ParseTuple(a, "s", &w)) return nullptr; const std::string s = w; const size_t page = 4096; char *m = (char*)mmap(nullptr, 3*page, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    PyThreadState *x[3]; for(int i = 0; i < 3; i++) x[i] = (PyThreadState*)(m+i*page); PyInterpreterState *const in = PyInterpreterState_Get();
    for(int i = 0; i < 3; i++){ x[i]->interp = in; x[i]->id = 3-i; x[i]->prev = i ? x[i-1] : nullptr; x[i]->next = i < 2 ? x[i+1] : nullptr; }
    if(s == "back") x[2]->prev = nullptr;
    if(s == "foreign") x[1]->interp = (PyInterpreterState*)m;
    if(s == "ring"){ x[2]->next = x[1]; x[1]->prev = x[2]; x[0]->next = x[2]; x[2]->prev = x[1]; }
    if(s == "gone") munmap(m+page, page);
    std::vector<PythonThreads::Thread> all; const int r = PythonThreads::walk(all, s == "ring" ? x[1] : x[0], in, s == "without" ? (PyThreadState*)m+1 : x[2], true); return PyLong_FromLong(r); }
// place(n): of one state, made here, whose own stack is from 4096 to 8192 so far and has room up to 12288, and whose innermost frame is at n, -1: in the state itself, -2: it is just being made -> (inside, whether its frame
// can be looked at)
F(place){ long n; if(!PyArg_ParseTuple(a, "l", &n)) return nullptr; static PyThreadState s[4]; PyThreadState &x = s[0]; memset((void*)s, 0, sizeof s); x.interp = PyInterpreterState_Get(); x.id = 1;
#if PY_VERSION_HEX >= 0x030B0000
    x.datastack_chunk = (_PyStackChunk*)4096; x.datastack_top = (PyObject**)8192; x.datastack_limit = (PyObject**)12288;
#endif
#if PY_VERSION_HEX >= 0x030D0000
    x.current_frame = (decltype(x.current_frame))(n == -1 ? (long)(&x+1) : n == -2 ? 0 : n);
#elif PY_VERSION_HEX >= 0x030B0000
    static _PyCFrame c; memset(&c, 0, sizeof c); c.current_frame = (decltype(c.current_frame))(n > 0 ? n : 0); x.cframe = n == -1 ? &x.root_cframe : n == -2 ? nullptr : &c;
#else
    x.frame = (decltype(x.frame))(n > 0 ? n : 0);
#endif
    std::vector<PythonThreads::Thread> all; if(PythonThreads::walk(all, &x, x.interp, &x, true) != PythonThreads::Whole) Py_RETURN_NONE; return Py_BuildValue("(ii)", (int)all[0].inside, (int)!!all[0].frame); }
// here(q, caller): AtRest::look on the calling thread. calls(f): f() on a new thread of C's, waited for without the GIL
F(here){ PyObject *q; unsigned long c; if(!PyArg_ParseTuple(a, "Ok", &q, &c)) return nullptr; const int yes = AtRest::look(q, c); PyErr_Clear(); return PyBool_FromLong(yes); }
// seen(): the states now against those of the last time -> (known, none began, the same)
F(seen){ static States::Seen was; AtRest::begin(); States::find(); const States::Seen now = States::look(); PyObject *r = Py_BuildValue("(iii)", (int)now.known, (int)was.noneBegan(now), (int)was.same(now)); was = now; return r; }
F(calls_){ PyObject *f; if(!PyArg_ParseTuple(a, "O", &f)) return nullptr; Py_BEGIN_ALLOW_THREADS std::thread([=]{ PyGILState_STATE s = PyGILState_Ensure(); PyObject *r = PyObject_CallObject(f, nullptr); if(!r) PyErr_Print(); Py_XDECREF(r); PyGILState_Release(s); }).join(); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// stays(k): k threads of C's that wait and have no state -> the first one's number. leaves(k): k threads of C's that had a state, outside of all Python functions, and ended without giving it back
F(stays){ int k; if(!PyArg_ParseTuple(a, "i", &k)) return nullptr; std::atomic<long> n{0}; for(int i = 0; i < k; i++) std::thread([&]{ n = syscall(SYS_gettid); for(;;) pause(); }).detach(); while(!n) usleep(100); return PyLong_FromLong(n); }
// idles(k): k threads of C's that keep a state and sleep, but not as those of a library's pool do
F(idles){ int k; if(!PyArg_ParseTuple(a, "i", &k)) return nullptr; for(int i = 0; i < k; i++) std::thread([]{ PyGILState_Ensure(); PyEval_SaveThread(); for(;;) syscall(SYS_ppoll, nullptr, 0, nullptr, nullptr, 8); }).detach(); Py_RETURN_NONE; }
F(leaves){ int k; if(!PyArg_ParseTuple(a, "i", &k)) return nullptr; Py_BEGIN_ALLOW_THREADS for(int i = 0; i < k; i++) std::thread([]{ PyGILState_Ensure(); PyEval_SaveThread(); }).join(); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// handed(f, from, f2) -> its identifier: f() on a thread of C's with a state that another one made. from 0: the calling thread made it; 1: a thread of C's that stays and has none itself; 2: the same,
// after it has run f2 with it
struct Hand { PyObject *f; PyThreadState *t; };
static void *takes(void *h){ PyThreadState *t = ((Hand*)h)->t; PyEval_RestoreThread(t); PyObject *r = PyObject_CallObject(((Hand*)h)->f, nullptr); Py_XDECREF(r); PyEval_SaveThread(); return nullptr; }
F(handed){ PyObject *f, *f2; int from; if(!PyArg_ParseTuple(a, "OiO", &f, &from, &f2)) return nullptr; PyInterpreterState *in = PyInterpreterState_Get(); Hand h{f, nullptr}; Py_INCREF(f);
    if(!from) h.t = PyThreadState_New(in);
    pthread_t t; Py_BEGIN_ALLOW_THREADS
    if(from){ std::atomic<bool> made{false}; std::thread([&]{ PyThreadState *t = PyThreadState_New(in); if(from == 2){ PyEval_RestoreThread(t); PyObject *r = PyObject_CallObject(f2, nullptr); Py_XDECREF(r); PyEval_SaveThread(); } h.t = t; made = true; for(;;) pause(); }).detach(); while(!made) usleep(100); }
    pthread_create(&t, nullptr, takes, new Hand(h)); usleep(50000);
    Py_END_ALLOW_THREADS return PyLong_FromUnsignedLong((unsigned long)t); }
// engine(ms, f, beside): a thread of C's that keeps a state works for ms, and then runs f, if that is not None: as PyTorch's for backward, without and with a hook. It is waited for, or, beside, by engined()
static void waitFor(){ std::unique_lock<std::mutex> g(P->m); P->over.wait(g, []{ return *Works == 0; }); }
F(engine){ double ms; PyObject *h = Py_None; int beside = 0; if(!PyArg_ParseTuple(a, "d|Oi", &ms, &h, &beside)) return nullptr; static bool there = false;
    if(!there){ there = true; std::thread([]{ PyGILState_Ensure(); PyEval_SaveThread(); std::unique_lock<std::mutex> g(P->m); for(;;){ P->cv.wait(g, []{ return *Works > 0; }); g.unlock(); spin(*Works);
        if(Hook){ Asked = now_(); PyGILState_STATE s = PyGILState_Ensure(); Asked = 0; PyObject *r = PyObject_CallObject(Hook, nullptr); if(!r) PyErr_Print(); Py_XDECREF(r); PyGILState_Release(s); } g.lock(); *Works = 0; P->over.notify_all(); } }).detach(); }
    Py_XDECREF(Hook); Hook = h == Py_None ? nullptr : h; Py_XINCREF(Hook);
    Py_BEGIN_ALLOW_THREADS { std::lock_guard<std::mutex> g(P->m); *Works = ms; } P->cv.notify_all(); if(!beside) waitFor(); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// heldup(caller, work): OthersTime::heldUp on a thread of C's that has had the GIL for 8 ms. With work: engine's thread (its f told before) begins once this one has the GIL, works so many ms, and has waited
// for the GIL for 2.5 ms then: in the middle of the first of its waits, each of which is 5 ms long
F(heldup){ unsigned long c = PyThread_get_thread_ident(); double work = 0; if(!PyArg_ParseTuple(a, "|kd", &c, &work)) return nullptr; int yes; Py_BEGIN_ALLOW_THREADS std::thread([&]{ PyGILState_STATE s = PyGILState_Ensure();
    if(work > 0){ { std::lock_guard<std::mutex> g(P->m); *Works = work; } P->cv.notify_all(); for(int i = 0; !Asked && i < 100000; i++) nap(.05); nap(2.5); } else nap(8);
    yes = OthersTime::heldUp(c, true); PyGILState_Release(s); }).join(); Py_END_ALLOW_THREADS return PyBool_FromLong(yes); }
// heldcost(n): what OthersTime::heldUp takes, us, the median of n
F(heldcost){ int n; if(!PyArg_ParseTuple(a, "i", &n)) return nullptr; std::vector<double> v; for(int i = 0; i < n; i++){ const double t = now_(); OthersTime::heldUp(0, true); v.push_back((now_()-t)*1e3); } std::sort(v.begin(), v.end()); return PyFloat_FromDouble(v[n/2]); }
// quick(): as if the last question had taken 0.1 ms: one that had to wait for the GIL keeps all from asking for 5 s, as it must, and a test of something else finds nothing then
F(quick){ Questions::asked(.1); Py_RETURN_NONE; }
F(engined){ Py_BEGIN_ALLOW_THREADS waitFor(); Py_END_ALLOW_THREADS Py_RETURN_NONE; }
// cancel(ident, join): the thread is ended where it waits, as QThread.terminate does; join 1: and its stack is free again; 2: without waiting for that (Python joins its own from 3.13 on, and detaches them before). within(f): f() called by C on this thread. slow(): an object in whose end C waits without the GIL
F(cancel){ unsigned long t; int join; if(!PyArg_ParseTuple(a, "ki", &t, &join)) return nullptr; const int r = pthread_cancel((pthread_t)t); Py_BEGIN_ALLOW_THREADS if(join == 1) pthread_join((pthread_t)t, nullptr); else if(!join) usleep(50000); Py_END_ALLOW_THREADS return PyLong_FromLong(r); }
// later(ident, ms): that, ms later, from a thread of C's
F(later){ unsigned long t; double ms; if(!PyArg_ParseTuple(a, "kd", &t, &ms)) return nullptr; std::thread([=]{ nap(ms); pthread_cancel((pthread_t)t); }).detach(); Py_RETURN_NONE; }
// depth(k, f): f() with k bytes more on this thread's C stack. lookdeep(q, k): as look, so much deeper
#include <alloca.h>
__attribute__((noinline)) static PyObject *deeper(long k, PyObject *f){ volatile char *x = (volatile char*)alloca(k+16); x[0] = 1; PyObject *r = PyObject_CallObject(f, nullptr); x[1] = 1; return r; }
F(depth){ long k; PyObject *f; if(!PyArg_ParseTuple(a, "lO", &k, &f)) return nullptr; return deeper(k, f); }
__attribute__((noinline)) static int looks_(long k, PyObject *q, unsigned long me){ volatile char *x = (volatile char*)alloca(k+16); x[0] = 1; const int y = AtRest::look(q, me); x[1] = 1; return y; }
F(lookdeep){ PyObject *q; long k; if(!PyArg_ParseTuple(a, "Ol", &q, &k)) return nullptr; const unsigned long me = PyThread_get_thread_ident(); int yes = 0; AtRest::begin();
    Py_BEGIN_ALLOW_THREADS std::thread([&]{ PyGILState_STATE s = PyGILState_Ensure(); yes = looks_(k, q, me); PyErr_Clear(); PyGILState_Release(s); }).join(); Py_END_ALLOW_THREADS return PyBool_FromLong(yes); }
// ensures(): only a thread of C's that asks for the GIL and gives it back: no look, nothing of the header's
F(ensures){ Py_BEGIN_ALLOW_THREADS std::thread([]{ PyGILState_Release(PyGILState_Ensure()); }).join(); Py_END_ALLOW_THREADS Py_RETURN_TRUE; }
F(within){ PyObject *f; if(!PyArg_ParseTuple(a, "O", &f)) return nullptr; return PyObject_CallObject(f, nullptr); }
F(slow){ (void)a; return PyCapsule_New(P, "slow", [](PyObject*){ Py_BEGIN_ALLOW_THREADS for(;;) pause(); Py_END_ALLOW_THREADS }); }
// made(yes): a state that the calling thread makes and nobody has taken yet; not yes: it goes again
F(made){ int yes; static PyThreadState *t = nullptr; if(!PyArg_ParseTuple(a, "i", &yes)) return nullptr; if(yes) t = PyThreadState_New(PyInterpreterState_Get()); else { PyThreadState_Clear(t); PyThreadState_Delete(t); } Py_RETURN_NONE; }
// churn(k, ms): k threads of C's make and delete states for ms, without the GIL but for clearing them
F(churn){ int k; double ms; if(!PyArg_ParseTuple(a, "id", &k, &ms)) return nullptr; PyInterpreterState *in = PyInterpreterState_Get(); for(int i = 0; i < k; i++) std::thread([=]{ const double e = now_()+ms; while(now_() < e){ PyThreadState *t[8]; for(auto &x : t) x = PyThreadState_New(in);
    const PyGILState_STATE s = PyGILState_Ensure(); for(auto &x : t) if(x != PyThreadState_Get()) PyThreadState_Clear(x); PyThreadState *me = PyThreadState_Get(); PyThreadState *w = PyEval_SaveThread(); for(auto &x : t) if(x != me) PyThreadState_Delete(x); PyEval_RestoreThread(w); PyGILState_Release(s); } }).detach(); Py_RETURN_NONE; }
// filter(n): this process's call n is refused from now on, as by a container's filter
F(filter){ int n; if(!PyArg_ParseTuple(a, "i", &n)) return nullptr; sock_filter f[] = {BPF_STMT(BPF_LD|BPF_W|BPF_ABS, 0), BPF_JUMP(BPF_JMP|BPF_JEQ|BPF_K, (unsigned)n, 0, 1), BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ERRNO|EPERM), BPF_STMT(BPF_RET|BPF_K, SECCOMP_RET_ALLOW)}; sock_fprog p{4, f};
    prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0); return PyLong_FromLong(syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &p)); }
#ifndef US
#define US(x) [&]{ std::vector<double> v; for(int i = 0; i < n; i++){ const double a = now_(); x; v.push_back((now_()-a)*1e3); } std::sort(v.begin(), v.end()); return v[v.size()/2]; }()
#endif
F(cost){ PyObject *q; int n; if(!PyArg_ParseTuple(a, "Oi", &q, &n)) return nullptr; const unsigned long me = PyThread_get_thread_ident(); AtRest::begin(); States::find(); Questions::shortAt() = Questions::clock(); int yes = 0; double r[4] = {1e9, 1e9, 1e9, 1e9};
    // (in turn, nine times, with a warm core; of the nine medians the middle one)
    std::vector<double> of[4]; spin(100);
    for(int k = 0; k < 9; k++){
    std::vector<PythonThreads::Thread> all; of[2].push_back(US(PythonThreads::read(all, true))); of[3].push_back(US(for(const auto &t : all) Py_XDECREF(PythonThreads::frameOf(t))));
    of[0].push_back(US(yes += AtRest::look(q, me))); of[1].push_back(US(OthersTime::begin())); }
    for(int k = 0; k < 4; k++){ std::sort(of[k].begin(), of[k].end()); r[k] = of[k][4]; } return Py_BuildValue("(idddd)", yes, r[0], r[1], r[2], r[3]); }
#define M(n) {#n, n, METH_VARARGS, ""}
static PyMethodDef d[] = {M(step), M(rule), M(held), M(pauses), M(ahead), M(clocks), M(serve), M(spins), M(alone), M(look), M(bare), M(crash), M(begins), M(states), M(gone), M(keeps), M(grow), M(give), M(done), M(once), M(done1), M(quits), M(ended), M(omp), M(others),
    M(now), M(costs), M(heldup), M(looked), M(missed), M(found), M(pids), M(count), M(refuses), M(why), M(forked), M(walk), M(heldcost), M(planted), M(place), M(moved), M(leftover), M(stackOf), M(number), M(traces), M(fake), M(here), M(seen),
    M(calls_), M(cost), M(stays), M(leaves), M(idles), M(handed), M(cancel), M(engine), M(engined), M(quick), M(asker), M(within), M(depth), M(lookdeep), M(ensures), M(slow), M(made), M(churn), M(later), M(filter),
    {nullptr, nullptr, 0, nullptr}};
static PyModuleDef md = {PyModuleDef_HEAD_INIT, "threads_walk_lib", nullptr, -1, d, nullptr, nullptr, nullptr, nullptr};
PyMODINIT_FUNC PyInit_threads_walk_lib(void){ if(!AtRest::find()) return nullptr; return PyModule_Create(&md); }
