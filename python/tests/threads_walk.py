# threads_walk.py [scene ...]: what the walk over Python's thread states must say (PythonThreads and AtRest in ../threads_at_rest.h), beside threads that wait, work, are ended from outside, or
# are a C library's. Each scene is a process of its own; without a name all of them. Exit code 0 only if every one is as it must be. It builds threads_walk.cpp first (some 10 s): Linux, g++ with
# OpenMP, Python's headers. No GPU, no NumPy, and nothing of the package but _threads_at_rest.py. Up to three scenes run at once. Those that compare times (TIMES below) want two free CPUs: they
# run with CPPZARR_TEST_TIMES=1 alone, and one after the other once the rest is done. One of the others that does not end in 120 s, or one that goes by steps
# and takes no new one for 30 s, is ended, says where it stood, and runs once more, alone; the last line names it: a busy machine can be too slow for one. Never after a wrong answer or a crash, and not at all with CPPZARR_TEST_TIMES=1
# NOT JUDGED by name: a scene that this machine cannot show (hook, on one processor). A failure with CPPZARR_TEST_JUDGE_ALL=1
# CPPZARR_TEST_UNLOADED=1: nothing else runs on this machine. Then hook fails if more than one loan was asked for too late, or held up nobody
import _thread, collections, concurrent.futures, ctypes, faulthandler, gc, glob, importlib.util, os, queue, select, shutil, signal, socket, subprocess, sys, sysconfig, tempfile, threading, time, traceback
H = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(into):
    gxx, at = os.environ.get('CXX') or 'g++', into+'/threads_walk_lib'+sysconfig.get_config_var('EXT_SUFFIX')
    if not sys.platform.startswith('linux') or not shutil.which(gxx) or not os.path.exists(sysconfig.get_paths()['include']+'/Python.h'):
        print('NOT RUN: threads_walk.py needs Linux, g++ and the headers of Python')
        sys.exit(0)
    subprocess.run([gxx, '-O2', '-g', '-std=c++17', '-fopenmp', '-shared', '-fPIC', '-static-libstdc++', '-I'+sysconfig.get_paths()['include'], '-I'+os.path.dirname(H), H+'/threads_walk.cpp', '-o', at, '-lpthread'], check=True)
    return at


if len(sys.argv) != 3 or sys.argv[1] != '-1':
    TOP = tempfile.mkdtemp(prefix='threads_walk')
    os.environ['THREADS_WALK_LIB'] = build(TOP)
f7 = module('threads_walk_lib', os.environ['THREADS_WALK_LIB'])
R = module('_threads_at_rest', glob.glob(os.path.dirname(H)+'/*/_threads_at_rest.py')[0])
TIMES = 'hook engine team reader keeps stays nobody seldom now_and_then polled disk far_apart hidden waiting'.split()
V = '%d.%d' % sys.version_info[:2] + ('t' if getattr(sys, 'abiflags', '').endswith('t') else '')
VV = '%d.%d.%d' % sys.version_info[:3] + ('t' if V.endswith('t') else '')
def burn(ms):                       # Python for ms of this thread's CPU time
    t = time.thread_time()+ms/1e3
    while time.thread_time() < t: pass
def read(W, Z, K, arm=2, honest=0):
    q = R.question(threading.get_ident()); r = f7.step(q, W, Z, K, arm, honest)
    if r[1] == 4: R.learn(q[1])
    return r
def rests(): e = threading.Event(); t = threading.Thread(target=e.wait, daemon=True); t.start(); time.sleep(.02); return e
W, X = sys.version_info >= (3, 11), sys.executable
Whole, Changing, Refused = 0, 1, 2
me = threading.get_ident()
LEFT = 0                    # how many threads Python counts that a fork left behind
def looks(): f7.begins(); q = R.question(me, LEFT); y = f7.look(q); R.learn(q[1]); return y
def look(n=4): return [looks() for _ in range(n)][-1]      # (the first one learns the place where a thread waits)
def is_(got, must, what): assert got == must, '%s: %r, and it must be %r' % (what, got, must)
def within(f):               # f in the child of a fork, which ends with it
    try: f(); r = 0
    except BaseException: traceback.print_exc(); r = 1
    sys.stdout.flush(); os._exit(r)
def child(pid): r = os.waitpid(pid, 0)[1]; is_(r, 0, 'the child (signal %d, exit %d)' % (r & 127, r >> 8))
def sleeps(s=60): time.sleep(s)
# (what a thread waits in that is to be ended from outside. From 3.14 on Python keeps a list of those that wait for its locks, on their own stacks: with one of them ended, Python itself can crash at any lock
# from then on, look or no look. So there it sleeps)
Rests = None if sys.version_info < (3, 14) else sleeps
def quits(ms=5.): f7.quits(ms)
def again(): f7.others(8); f7.others(8)      # (the stacks of threads that ended are used again, and written to)
def yes(): is_((look(), f7.why()), (True, None), 'the look, why')
def no(why=None): w = is_(look(), False, 'the look') or f7.why(); assert (why is None and w is None) or why and w and why in w, w
def asleep():               # until the kernel says, twice in a row, that every other thread of this process sleeps. One that still waits for its turn to run Python is woken as this one lets the GIL go to read that, and
    # does not. Ended there it takes a lock of the GIL's along, and Python itself stands still from then on, look or no look
    def state(n):
        try: return open('/proc/self/task/%s/stat' % n).read().rsplit(')', 1)[1].split()[0]
        except OSError: return 'S'       # (gone)
    own, n, end = str(threading.get_native_id()), 0, time.time()+60
    while n < 2:
        n = n+1 if all(state(t) == 'S' for t in os.listdir('/proc/self/task') if t != own) else 0
        if not n: assert time.time() < end, 'a thread never sleeps'; time.sleep(.0005)
def waits(f=None): t = threading.Thread(target=f or threading.Event().wait, daemon=True); t.start(); time.sleep(.03); return t
Strange, Ended = 'threading module did not start', 'was ended from outside, inside a Python function'
Joins = int(sys.version_info >= (3, 13))
def cancel(ident, join=Joins):
    asleep(); is_(f7.cancel(ident, join), 0, 'cancelled')
def dead(ident, join=Joins): cancel(ident, join); again()
# (3.11 and 3.12: Python's place for a thread is on its C stack, and not to be told any more once the thread is gone)
Keeps = sys.version_info[:2] not in ((3, 11), (3, 12))
S = {}
def scene(f): S[f.__name__] = f; return f
@scene
def lists():                # lists made here
    for w, must in dict(good=Whole, gone=Changing, back=Changing, foreign=Changing, ring=Changing, without=Changing).items(): is_(f7.planted(w), must, w)
@scene
def places():               # where a frame may be looked at: on the state's own stack, in the part that is in use
    for n, inside, seen in (0, 0, 0), (4095, 1, not W), (4096, 1, not W), (4119, 1, not W), (4120, 1, 1), (8191, 1, 1), (8192, 1, not W), (12287, 1, not W), (99999, 1, not W), (-1, 0, 0), (-2, 0, 0): is_(f7.place(n), (inside, seen), n)
@scene
def middle():               # 3.11 and 3.12: an address in the middle of a frame, as a stack that is in use again can have it, is none, whatever lies there: also code, and what has the size of its frame
    if sys.version_info[:2] not in ((3, 11), (3, 12)): return 'not for this version'
    code = int(sys.version_info[1] == 11)*4; at = 9-code; size = [0]
    def f(c, b): time.sleep(60)
    size = f.__code__.co_stacksize+f.__code__.co_nlocals+9; b = f7.fake(size-at-1); t = waits(lambda: f(f.__code__, b)); look()
    is_(f7.moved(t.ident, 0).f_code, f.__code__, 'its frame'); [is_(f7.moved(t.ident, n), None, '%d words on' % n) for n in [at, at+1]+[*range(-size, 0)]+[*range(1, size+2)]]
def holds(n):               # a function with n locals, one after the other a function's code and that function, that waits
    d = {}; exec('def f(ev, code, g):\n'+''.join(' x%d = %s\n' % (i, 'code' if i % 2 else 'g') for i in range(n))+' ev.wait()', d); return lambda: d['f'](threading.Event(), holds.__code__, holds)
def words(t, tid=0, was=0):      # each word's address of the state's own stack in the place of its innermost frame's: only that one is a frame. -> the looks that said yes
    chunk, top, frame, _ = f7.stackOf(t.ident); frame = was or frame; yes = []; n = 0
    for at in [*range(chunk, top+8, 8)]:
        r = f7.leftover(t.ident, R.question(me, LEFT), me, at, tid); n += 1; is_((r[1], r[2] is not None), (at == frame, at == frame), '%d words on: a frame, its object' % ((at-chunk)//8)); yes += [at] if r[0] else []
    return n, [at == frame for at in yes]
def ends(t):                # a thread is ended as it waits, and gone
    n = t.native_id; cancel(t.ident, Joins or 2)
    while os.path.exists('/proc/self/task/%d' % n): time.sleep(.001)
@scene
def leftover():             # 3.11 and 3.12: the same with every address of the state's own stack, as a thread that has looked at the state can leave them there; with functions in one piece of that stack, and in several
    if sys.version_info[:2] not in ((3, 11), (3, 12)): return 'not for this version'
    def f(k): return f(k-1) if k else threading.Event().wait()
    sys.setrecursionlimit(5000); said = []
    for k in (0, 5, 200, 900): t = waits(lambda: f(k)); yes(); n, y = words(t); is_(y, [True], 'yes for its own one alone'); said.append(n)
    t = waits(holds(12)); yes(); n, y = words(t); is_(y, [True], 'yes for its own one alone'); print('   words', *said, n)
@scene
def given():                # 3.11 and 3.12: the same with a thread that was ended, and whose number the kernel has given to another one: only the look at what is there tells
    if sys.version_info[:2] not in ((3, 11), (3, 12)): return 'not for this version'
    t = waits(holds(12)); yes(); was = f7.stackOf(t.ident)[2]; ends(t); no('ended from outside'); n, y = words(t, 0, was); is_(y, [], 'yes'); n, y = words(t, f7.stays(1), was); is_(y, [True], 'yes for its own one alone'); print('   words', n)
@scene
def traces():               # a look leaves no address of what it has looked at on its own stack, where the next thread may put its own
    if not W: return 'not for this version'
    def f(k): return f(k-1) if k else threading.Event().wait()
    for k in (0, 5): t = waits(lambda: f(k)); yes(); chunk, top, frame, _ = f7.stackOf(t.ident); r, l = f7.traces(R.question(me), chunk, top+1); is_(r, 1, 'the look'); print('  ', l, 'the frame', (frame-chunk)//8, 'the end', (top-chunk)//8); assert set(l) <= {(frame-chunk)//8, (top-chunk)//8}
@scene
def sweep():                # a thread that waits so and so deep on its stack is ended there, and the thread that looks gets that stack: whatever stands there then. A process for each depth
    # (SWEEP=lock: it waits for a lock of Python's, SWEEP=ensures: that, and no look at all. See Rests. In steps of 16 bytes, as the stack itself goes: with 8, each depth comes twice)
    How = os.environ.get('SWEEP') or ('sleep' if sys.version_info >= (3, 14) else 'lock')
    fork = ctypes.PyDLL(None).fork; got = {}; e = threading.Event(); t = waits(e.wait if How != 'sleep' else lambda: sleeps(.5)); yes(); e.set(); t.join(); step = int(os.environ.get('STEP', 16)); bad = {}
    def one(k, deep):
        ev = threading.Event(); t = threading.Thread(target=lambda: f7.depth(k, ev.wait if How != 'sleep' else sleeps), daemon=True); t.start(); asleep(); q = f7.ensures if How == 'ensures' else lambda: f7.lookdeep(R.question(me), deep); a = [q() for _ in range(3)][-1]; ends(t); return a, q(), q()
    for deep in (0, 2048, 4096):
        for k in range(0, 6000 if deep else 2000, step):
            r, w = os.pipe(); pid = fork()
            if not pid:
                try: f7.forked(); os.write(w, repr(one(k, deep)).encode()); os._exit(0)
                except BaseException as e: os.write(w, repr(e).encode()); os._exit(9)
            os.close(w); os.write(1, b'.'); s = os.read(r, 999).decode(); os.close(r); c = os.waitpid(pid, 0)[1]; s = s if not c else 'signal %d, exit %d %s' % (c & 127, c >> 8, s); got[s] = got.get(s, 0)+1; bad.setdefault(s, []).append((deep, k))
    print('  ', got, {s: b[:4] for s, b in bad.items() if 'exit' in s}); is_(sorted(got, key=lambda s: 'exit' not in s), [repr((True, Keeps, Keeps) if How != 'ensures' else (True,)*3)], 'at rest: alive, ended, once more')
@scene
def resting():
    yes()
    for n in (1, 15, 48): [rests() for _ in range(n)]; yes()
    r, all = f7.walk(); is_((r, len(all)), (Whole, 65), 'the walk'); is_([t[3] and t[4] is not None for t in all], [1]*65, 'their frames'); is_(all[-1][4].f_code.co_name, 'resting', "this one's")
@scene
def refused():              # a program without other threads borrows all the same; beside another one nothing is looked at, and it is asked again each time
    idle = compile('0', '', 'eval'); f7.refuses(1); is_(f7.count((), (), idle), 0, 'alone'); e = rests(); is_(f7.count((), (), idle), -3, 'beside another thread')
    no('process_vm_readv'); f7.refuses(0); yes(); is_(f7.count((), (), idle), 1, 'beside another thread')
@scene
def filtered():             # the same, with the call really refused
    idle = compile('0', '', 'eval'); is_(f7.filter(310), 0, 'the filter'); is_(f7.count((), (), idle), 0, 'alone'); e = rests(); is_(f7.count((), (), idle), -3, 'beside another thread'); no('process_vm_readv')
@scene
def costs():                # what a question takes: the middle one of the last five that are less than 5 s old, the lower of two. The lender and the library must say the same
    # (cpp-tiff runs these scenes too, and its library has no such rule: said by name there. In cpp-zarr it must be there)
    if f7.costs([]) is None: is_(os.path.isdir(os.path.dirname(H)+'/cppzarr'), False, 'src/gpu/questioncosts.h is missing in cpp-zarr'); print('costs LEFT OUT: this library has no src/gpu/questioncosts.h'); return
    got = f7.costs([(100, -1), (100, 30), (100, 1), (100, 2), (100, 40), (100, 3), (100, 50), (3900, 60), (850, -1), (5000, -1), (10, 9)])
    is_([x for x, y in got], [0, 30, 1, 2, 2, 3, 3, 40, 40, 0, 9], 'by the lender'); is_([y for x, y in got], [x for x, y in got], 'by the library')
@scene
def counted():              # AtRest::others
    e = threading.Event(); t = threading.Thread(target=e.wait, daemon=True); t.start(); time.sleep(.03); idle = threading.Condition.wait.__code__; other = sleeps.__code__
    is_(f7.count((), (), idle), 1, 'one'); is_(f7.count((), (t.ident,), idle), 0, 'ours'); is_(f7.count((), (t.ident,), other), -1, 'ours, busy'); is_(f7.count((t.ident,), (), idle), 1, 'quiet'); is_(f7.count((12345,), (), idle), -2, 'quiet, in none')
    f7.leaves(1); is_(f7.count((), (), idle), 2, "a state of C's, in no function, whose thread is gone"); f7.made(1); is_(f7.count((), (), idle), 2, 'one that the caller made')
@scene
def backward():             # a C library's thread that keeps a state, as PyTorch's for backward: it counts while it works, and not while it sleeps until it is woken
    idle = compile('0', '', 'eval'); f7.engine(1.); time.sleep(.02); is_(f7.count((), (), idle), 0, 'it sleeps'); f7.engine(60., None, 1); time.sleep(.01); is_(f7.count((), (), idle), 1, 'it works'); f7.engined(); time.sleep(.02); is_(f7.count((), (), idle), 0, 'it sleeps again')
    f7.engine(1., lambda: time.sleep(.06), 1); time.sleep(.02); is_(f7.count((), (), idle), 1, 'in its hook'); f7.engined(); time.sleep(.02); is_(f7.count((), (), idle), 0, 'after that')
    f7.idles(1); time.sleep(.02); is_(f7.count((), (), idle), 1, 'one that sleeps in another way')
@scene
def cancelled():            # a thread of C's inside a Python function: nothing is lent beside it, nor beside its state, which stays when it was ended
    t = waits(); yes(); f7.keeps(1); f7.grow(1); f7.give(sleeps, 0., 1); time.sleep(.03); no(Strange); is_(f7.count((), (t.ident,), threading.Condition.wait.__code__), 1, 'others')
    f7.ended(sleeps, 0, 30.); again(); no(Strange if Keeps else Ended); f7.count((), (t.ident,), threading.Condition.wait.__code__)
@scene
def cancelled_():
    waits(); yes(); f7.ended(sleeps, 0, 30.); again(); no(Strange if Keeps else Ended); look(200); no(Strange if Keeps else Ended)
@scene
def exits():                # threading's, in the middle of its work
    waits(); yes(); waits(quits); time.sleep(.1); again(); no(None if Keeps else Ended)
@scene
def raw():                  # _thread's
    waits(); yes(); _thread.start_new_thread(quits, (500.,)); time.sleep(.1); no(Strange); time.sleep(.6); again(); no(Strange if Keeps else Ended)
@scene
def waited():               # threading's, while it waited: at rest for good, and lent beside
    waits(); t = waits(Rests); s = waits(sleeps); yes(); dead(t.ident); dead(s.ident); [looks() for _ in range(200)]; yes() if Keeps else no(Ended)
@scene
def same():                 # two states with one identifier: of one that was ended so, and of the one that has got its stack
    waits(); t = waits(Rests); yes(); cancel(t.ident); u = [waits()]
    while u[-1].ident != t.ident and len(u) < 50: u.append(waits())
    is_(u[-1].ident, t.ident, 'the same'); yes() if Keeps else no(Ended); is_(len([x for x in f7.walk()[1] if x[1] == t.ident]), 2, 'two states')
@scene
def asks():                 # the thread that looks has got the stack of one that was ended as it waited, and the identifier with it: that one is looked at all the same
    waits(); t = waits(Rests); yes(); cancel(t.ident); n = 0; look()
    while f7.asker() != t.ident and n < 50: waits(); look(); n += 1
    is_(f7.asker(), t.ident, 'the same'); yes() if Keeps else no(Ended)
@scene
def same_c():               # the first one was a thread of C's: Python does not count it, and nothing is lent
    ids = []; waits(); yes()
    def f(): ids.append(threading.get_ident()); (Rests or threading.Event().wait)()
    f7.ended(f, 0, 30.); u = [waits()]
    while u[-1].ident != ids[0] and len(u) < 50: u.append(waits())
    is_(u[-1].ident, ids[0], 'the same'); no() if Keeps else no(Ended)
@scene
def stranger():             # a thread of C's that waits where threading's do: not looked at, whatever the count
    global LEFT; e = threading.Event(); yes(); f7.keeps(1); f7.grow(1); f7.give(e.wait, 0., 1); time.sleep(.05); no(Strange); LEFT = -1; no(Strange)
@scene
def counted_():             # one that Python counts and that is in no function: not known
    waits(); yes(); _thread.start_new_thread(f7.quits, (500.,)); time.sleep(.05); no()
@scene
def clearing():             # what a function held, that C called, is let go of: Python's place for this thread is on its C stack then
    def f(): x = f7.slow()
    def g(): f7.within(f)
    waits(); yes(); t = waits(g); no(); dead(t.ident); no(None if Keeps else Ended)
@scene
def unbegun():              # a function's frame that has not begun, or never will (where Python calls __init__ without C): the one before it is not taken for it
    class A:
        def __init__(self, x): y = f7.slow() if x else None
    def g(): [A(i == 99) for i in range(100)]
    def h():
        for i in range(100): A(i == 99)
    waits(); t = waits(h); f = [x[4] for x in f7.walk()[1] if x[1] == t.ident][0]; print('   ', f and f.f_code.co_name); no()
    if sys.version_info >= (3, 13): is_(f, None, 'its frame')
@scene
def generator():            # one that waits in a generator itself: never at rest. In a function that the generator calls: at rest
    def g(): yield time.sleep(60)
    def h(): yield threading.Event().wait()
    waits(); waits(lambda: list(h())); yes(); waits(lambda: list(g())); no() if W else yes()
@scene
def deep():                 # functions within functions, over the borders of the pieces of the state's own stack
    waits(); yes()
    for n in range(1, 400, 9):
        e = threading.Event()
        def f(k): return f(k-1) if k else e.wait()
        t = waits(lambda: f(n)); yes(); e.set(); t.join()
@scene
def held():                 # nothing is held by a look, nor left behind: 3,000 looks beside 20 threads, five times more (the least of these: what grows with the looks does so each time)
    import gc, weakref; es = [threading.Event() for _ in range(20)]; was = []; frames = lambda: sum(type(o).__name__ == 'frame' for o in gc.get_objects())
    class C: pass
    def f(e): x = C(); was.append(weakref.ref(x)); e.wait()
    gc.collect(); before = frames(); ts = [waits(lambda e=e: f(e)) for e in es]; yes(); code = threading.Condition.wait.__code__; count = getattr(sys, 'gettotalrefcount', int)
    def one(): q = R.question(me); assert f7.look(q)
    def grows(what): gc.collect(); a = what(); [one() for _ in range(3000)]; gc.collect(); return what()-a
    said = []
    for name, what in (('references to the code', lambda: sys.getrefcount(code)), ('objects', lambda: len(gc.get_objects())), ('blocks', sys.getallocatedblocks), ('all references (debug builds)', count)):
        n = [grows(what) for _ in range(6)]; said.append(name+' %d %d %d %d %d %d' % tuple(n)); assert min(n[1:]) < 10, (name, n)
    print('  ', ', '.join(said)); [e.set() for e in es]; [t.join() for t in ts]; is_(sum(r() is not None for r in was), 0, 'what the functions held'); del ts; gc.collect(); assert frames() <= before+1, (frames(), before)
@scene
def loop():                 # asyncio's
    import asyncio; waits(lambda: asyncio.run(asyncio.sleep(60))); time.sleep(.2); yes()
@scene
def outside():              # ended outside of all Python functions: nothing of it is read
    waits(); f7.leaves(3); is_([t[3] for t in f7.walk()[1]], [0]*3+[1, 1], 'the states'); yes()
@scene
def unmapped():             # and its stack is given back to the system
    waits(); yes(); [f7.ended(sleeps, 64 << 20, 100.) for _ in range(3)]; no(Strange if Keeps else Ended)
@scene
def gap():                  # threads that are ended just as they are looked at
    import random; r = random.Random(7); waits(); yes(); n = 0
    for i in range(150):
        t = threading.Thread(target=[sleeps, threading.Event().wait][i % 2], daemon=True); t.start(); asleep(); f7.later(t.ident, r.random()*3); n += looks(); time.sleep(.003)
    print('    rests', n, 'of 150')
@scene
def collected():            # a collection may start with each object that is made, and a finalizer lets the GIL go: not while the others are counted
    import gc; t = waits(); gc.set_threshold(1); end = time.time()+3; idle = threading.Condition.wait.__code__
    class C:
        def __init__(self): self.me = self
        def __del__(self): time.sleep(.0002)
    def deep(n): C(); return n and deep(n-1)
    def works():
        while True: deep(30)
    if sys.version_info < (3, 12):          # (from 3.12 on one that is due starts between two of Python's steps only)
        on = []; note = lambda *_: threading.get_ident() == me or on.append(1); gc.callbacks.append(note); a = tuple([waits().ident for _ in range(6)]); on.clear(); f7.count((), a, idle); n = len(on); gc.callbacks.remove(note); is_(n, 0, 'collections as they are counted')
    [waits(works) for _ in range(3)]; ids = tuple(x.ident for x in threading.enumerate()[1:])
    while time.time() < end: C(); f7.count((), ids, idle); f7.count((), (t.ident,), idle)
    gc.set_threshold(700)
@scene
def handed():               # a state that the main thread made for another one, which is at work
    waits(); yes(); t = f7.handed(sleeps, 0, sleeps); no(); dead(t, 1); no() if Keeps else look(200)
@scene
def handed1():              # one that a thread of C's made that has none itself, and one that Python has a name for
    if hasattr(sys, 'gettotalrefcount'): return 'not for a debug build: Python itself stops at such a state there'
    waits(); yes(); t = f7.handed(sleeps, 1, sleeps); no(Strange); dead(t, 1); no(Strange) if Keeps else look(200)
@scene
def handed2():
    if hasattr(sys, 'gettotalrefcount'): return 'not for a debug build: Python itself stops at such a state there'
    global LEFT; waits(); yes(); f7.handed(sleeps, 2, threading.current_thread); no(Strange); LEFT = -1; no(Strange)
@scene
def cfork():                # fork() by a C library: not in the child; the parent goes on
    waits(); yes(); pid = ctypes.PyDLL(None).fork()
    if not pid: within(lambda: (no('forked'), is_(f7.count((), (), sleeps.__code__), -3, 'others')))
    child(pid); yes()
@scene
def unlocked():             # a free-threaded Python that was told to run without the GIL: nothing is looked at
    if not hasattr(sys, '_is_gil_enabled') or not V.endswith('t'): return 'not for this version'
    if sys._is_gil_enabled(): r = subprocess.run([X, '-W', 'ignore', __file__, '-1', 'unlocked'], env=dict(os.environ, PYTHON_GIL='0')); return is_(r.returncode, 0, 'without the GIL')
    idle = compile('0', '', 'eval'); is_(f7.count((), (), idle), -3, 'alone'); is_(f7.walk(), (Changing, []), 'the walk'); waits(); is_(look(), False, 'the look')
@scene
def hidden():               # where /proc cannot be read, as with no file more to open: the look says yes, a state that a C library keeps counts, and nothing is lent beside others for want of their clocks, which has a sentence
    import resource; idle = compile('0', '', 'eval'); waits(); yes(); f7.engine(1.); time.sleep(.02); is_(f7.count((), (), idle), 1, 'the one that waits, and not one of C'); is_([read(1., 13., 6.)[0] for _ in range(3)][-1], 1, 'lent')
    f = os.open('/dev/null', os.O_RDONLY); os.close(f); was = resource.getrlimit(resource.RLIMIT_NOFILE); resource.setrlimit(resource.RLIMIT_NOFILE, (f, was[1]))
    a = look(), f7.count((), (), idle); f7.quick(); r = [read(1., 13., 6.)[:2] for _ in range(3)]; w = f7.why(); resource.setrlimit(resource.RLIMIT_NOFILE, was)
    is_(a, (True, 2), 'the look, the states'); is_(r, [(0, 2)]*3, 'the reads'); assert w and '/proc' in w, w; f7.quick(); is_([read(1., 13., 6.)[0] for _ in range(3)][-1], 1, 'lent again'); is_(f7.why(), None, 'why')
@scene
def interpreters():         # beside another interpreter nothing is looked at
    try: import _interpreters as I
    except ImportError:
        try: import _xxsubinterpreters as I
        except ImportError: return 'no such module here'
    waits(); yes(); i = I.create(); is_(look(), False, 'the look'); is_(f7.walk(), (Changing, []), 'the walk'); is_(f7.states()[0], 0, 'the states'); I.destroy(i); yes()
@scene
def osfork():               # Python's own: in the child too
    waits(); yes(); pid = os.fork()
    def f():
        global LEFT; LEFT = _thread._count(); f7.forked(); yes(); waits(); yes()
    if not pid: within(f)
    child(pid); yes()
@scene
def oldfork():              # the same where the state of the thread that forked has its parent's number, as before Python 3.11.3
    global me; was = threading.main_thread().native_id; waits(); yes(); pid = os.fork()
    def f():
        global LEFT, me; LEFT = _thread._count(); f7.forked(); f7.number(threading.get_ident(), was); got = []
        def asks():
            global me; me = threading.get_ident()
            try: yes(); got.append(1)
            except BaseException: traceback.print_exc()
        t = threading.Thread(target=asks); t.start(); t.join(); assert got
    if not pid: within(f)
    child(pid)
@scene
def states():               # which ones count as begun, and as ended
    f7.seen(); f7.seen(); is_(f7.seen(), (1, 1, 1), 'nothing')
    f7.made(1); is_(f7.seen(), (1, 0, 0), 'one more'); f7.made(0); is_(f7.seen(), (1, 1, 1), 'there once, as a loan of another library')
    f7.made(1); f7.seen(); f7.seen(); f7.made(0); is_(f7.seen(), (1, 1, 0), 'one that was kept'); f7.refuses(1); is_(f7.seen(), (0, 0, 0), 'not known')
@scene
def churn():                # states that come and go without the GIL: one that is there all the while is in every whole answer
    [rests() for _ in range(3)]; ids = {t[0] for t in f7.walk()[1]}; n = [0, 0, 0]; f7.churn(3, 3000.); end = time.time()+2.5
    while time.time() < end:
        for _ in range(200): r, all = f7.walk(); n[r] += 1; assert r != Whole or (ids <= {t[0] for t in all} and not [t for t in all if t[3] and t[0] not in ids])
        time.sleep(0)
    print('   whole %d, changing %d' % tuple(n[:2])); assert n[Whole] > 100 and not n[Refused]; time.sleep(1); yes()
@scene
def futures():
    import concurrent.futures as cf; e = rests(); x = cf.ThreadPoolExecutor(8); [x.submit(time.sleep, .02) for _ in range(64)]; time.sleep(.01); x.shutdown(wait=False, cancel_futures=True); y = cf.ThreadPoolExecutor(8); y.map(time.sleep, [.02]*16); del y; time.sleep(.4); yes()
@scene
def pools():
    import multiprocessing as mp; e = rests()
    for how in ('fork', 'spawn'): p = mp.get_context(how).Pool(2); p.map_async(time.sleep, [.01]*8); time.sleep(.05); p.terminate(); p.join()
    time.sleep(.1); yes()
@scene
def interrupt():
    ts = [threading.Thread(target=time.sleep, args=(.3,), daemon=True) for _ in range(4)]; [t.start() for t in ts]; e = rests()
    for _ in range(10):
        try: threading.Timer(.01, lambda: os.kill(os.getpid(), signal.SIGINT)).start(); time.sleep(.5)
        except KeyboardInterrupt: pass
    [t.join() for t in ts]; time.sleep(.1); yes()
@scene
def handler():
    import faulthandler as fh; e = rests(); [(fh.dump_traceback_later(5, repeat=True), time.sleep(.01), fh.cancel_dump_traceback_later()) for _ in range(5)]; fh.enable(); yes()
@scene
def exception():            # a thread ended by an exception
    def runs():
        while True: time.sleep(.005)
    e = rests(); ts = [threading.Thread(target=runs, daemon=True) for _ in range(4)]; [t.start() for t in ts]; time.sleep(.03); threading.excepthook = lambda *a: 0
    [ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(t.ident), ctypes.py_object(SystemExit)) for t in ts]; [t.join(5) for t in ts]; time.sleep(.05); yes()
@scene
def qt():                   # Qt's threads: a pool, quit(), and terminate()
    try: from PyQt5.QtCore import QThread, QThreadPool, QRunnable, QCoreApplication
    except ImportError: return 'no Qt here'
    app = QCoreApplication([]); e = rests()
    class J(QRunnable):
        def run(s): time.sleep(.01)
    class T(QThread):
        def run(s): time.sleep(.02); s.exec_()
    class L(QThread):
        def run(s): time.sleep(60)
    q = QThreadPool(); q.setMaxThreadCount(4); q.setExpiryTimeout(20); [q.start(J()) for _ in range(24)]; q.waitForDone(); time.sleep(.2); w = [T() for _ in range(4)]; [x.start() for x in w]; time.sleep(.1); [x.quit() for x in w]; [x.wait() for x in w]; yes()
    x = L(); x.start(); time.sleep(.05); no(Strange); x.terminate(); x.wait(); again(); no(Strange if Keeps else Ended)
# Time: beside each read three pieces of 4 ms of Python by other threads, which a loan would hold up: the program would wait for them after it. How many of n reads are lent to
def lent(each, n=60): r = [each() for _ in range(n)]; return sum(x[0] for x in r[-40:]), sum(x[0] for x in r)
def beside(): f7.quick(); f7.give(lambda: burn(4.), 0., 3, 2.5); r = read(1., 13., 6.); f7.done(); return r
@scene
def stays():                # threads of C's that stay, with a new state for each call into Python: one loan shows them
    e = rests(); f7.grow(3); time.sleep(.05); n, all = lent(beside); assert n == 0 and all <= 3, (n, all)
@scene
def keeps():                # with a state that each keeps
    e = rests(); f7.keeps(1); f7.grow(3); time.sleep(.05); n, all = lent(beside); assert n == 0 and all <= 3, (n, all)
@scene
def reader():               # a thread of C's that reads itself: what it does between its reads is not the others' work, though a loan of another one's has held it up
    f7.rule(0); waits(); e = threading.Event(); out = []; f7.keeps(1); f7.grow(1); time.sleep(.05)      # (StepTimes goes by the steps of one thread at a time)
    for _ in range(5): f7.give(lambda: burn(.1), 0., 1, 2.5); read(1., 13., 6.); f7.done()
    def f(): burn(12.); out.append(read(1., 13., 6.)); e.set()
    for _ in range(40): e.clear(); f7.give(f, 0., 1); e.wait(); f7.done()
    n = sum(x[0] for x in out[-20:]); print('   lent', n, 'of 20'); assert n >= 5, n
@scene
def engine():               # one that keeps a state, works between the reads, and never asks for the GIL, as PyTorch's for backward: lent to
    waits()
    def each(hook=None): f7.engine(12., hook); f7.quick(); return read(1., 13., 6.)
    n, all = lent(each); m, all = lent(lambda: each(lambda: burn(1.))); print('   lent', n, 'of 40, with a hook', m, 'of 40'); assert n >= 10 and m >= 10, (n, m)
@scene
def hook():                 # the same one with a hook of 5 ms beside the read: nothing is lent while it runs, and one loan that holds it up shows its time
    waits(); there, cores = set(os.listdir('/proc/self/task')), sorted(os.sched_getaffinity(0)); e = threading.Event(); f7.engine(1., e.wait, 1); time.sleep(.03)
    # (that thread has a processor of its own, where there are two. It works for 9.5 ms on end: on one with it, the thread that asks may run only after that, when there is nothing left to hold up, and a scheduler
    # can leave the two there for good)
    for t in set(os.listdir('/proc/self/task'))-there if len(cores) > 1 else (): os.sched_setaffinity(int(t), cores[:1]); os.sched_setaffinity(0, cores[1:])
    no(Strange); e.set(); f7.engined(); yes()
    # (that it is held up is by the clocks, and beside other programs not at each loan. One where it was is seen, always: missed. The first one that counts is asked for within 2 ms: all of the hook and most of the
    # work before it are still to come then. One that comes later has less to hold up, shows less, and the next one may be lent. On one processor all come later)
    def each(): f7.quick(); f7.engine(4.5, lambda: burn(5.), 1); r = read(1., 13., 6.); f7.engined(); return f7.held() > 0, r
    f7.missed(); anew, others, end = [], 0, time.monotonic()+30
    while True:
        held, r = each()
        if r[0] and held and (r[5] < 2 or len(cores) < 2): break
        # (begin anew behind a loan that does not count: what it has shown counts for 5 s, and with StepTimes for longer)
        if r[0]: anew.append('asked after %.1f ms, %s' % (r[5], 'held up' if held else 'nobody held up')); f7.rule(1); f7.ahead(5001.)
        else: others += 1
        if time.monotonic() > end: assert len(cores) < 2, 'no loan in 30 s that holds it up'; return 'NOT JUDGED: on one processor no loan in 30 s that holds it up'
    r = [each()[1] for _ in range(40)]; lent = ['%.1f ms left, price %.1f, asked after %.1f' % (x[2], x[3], x[5]) for x in r if x[0]]; m = f7.missed()
    print('   the first such loan after', others, 'refused, begun anew', len(anew), 'times', anew[:6], 'then', len(lent), 'of 40; its time', round(r[-1][3], 1), 'ms; missed', m); assert not lent and m == 0 and r[-1][3] >= 7, (others, anew, lent, m, r[-1])
    # (with nothing else on the machine every first loan counts)
    assert len(anew) < 2 or os.environ.get('CPPZARR_TEST_UNLOADED') != '1', anew
@scene
def team():                 # a team of OpenMP's never asks for the GIL, nor does this thread's own work count: lent to
    e = rests(); f7.grow(1); time.sleep(.05)
    def each(): f7.omp(4, 2.); f7.give(lambda: burn(.1), 0., 1); burn(5.); r = read(1., 13., 6.); f7.done(); return r
    n, all = lent(each); print('   lent', n, 'of 40'); assert n >= 10, n
# ---- with StepTimes: what it does by itself is test_steptimes.cpp's
def polls(every=.002):
    while True: time.sleep(every); burn(.02)
@scene
def waiting():              # whether anybody waits for the GIL as a loan ends: no thread that sleeps, with a limit of its own or without one; one that polls does, and one of a C library's
    waits(); waits(sleeps); waits(lambda: threading.Event().wait(50)); s = socket.socketpair(); waits(lambda: s[0].recv(1)); f7.engine(1.); time.sleep(.02); is_([f7.heldup() for _ in range(20)], [False]*20, 'all asleep')
    # (one that waits for the GIL wakes up every 5 ms and is not seen in that moment)
    f7.engine(0., lambda: 0, 1); is_([(f7.heldup(me, .5), f7.engined())[0] for _ in range(5)], [True]*5, 'one of a C library that wants to call back'); time.sleep(.01); is_(f7.heldup(), False, 'and sleeps again')
    waits(polls); is_([f7.heldup() for _ in range(20)], [True]*20, 'one that polls')
@scene
def waiting0():             # the same without a word on how soon, in every run: no for threads that sleep, yes in the end for one that polls and for one of a C library's
    def comes(f): end = time.time()+60; return any(f() or time.sleep(.001) for _ in iter(lambda: time.time() < end, False))
    waits(); waits(sleeps); is_(comes(lambda: not any(f7.heldup() for _ in range(20))), True, 'all asleep')
    f7.engine(0., lambda: 0, 1); is_(comes(lambda: (f7.heldup(me, .5), f7.engined())[0]), True, 'one of a C library that wants to call back')
    is_(comes(lambda: not any(f7.heldup() for _ in range(20))), True, 'all asleep again'); waits(polls); is_(comes(f7.heldup), True, 'one that polls')
@scene
def waiting1():             # yes too where that cannot be told: without /proc, and for a state that this thread has made and no other one taken yet
    import resource; waits(); is_(f7.heldup(), False, 'asleep'); f = os.open('/dev/null', os.O_RDONLY); os.close(f); was = resource.getrlimit(resource.RLIMIT_NOFILE); resource.setrlimit(resource.RLIMIT_NOFILE, (f, was[1]))
    a = f7.heldup(); resource.setrlimit(resource.RLIMIT_NOFILE, was); is_(a, True, 'without /proc'); is_(f7.heldup(), False, 'asleep')
    A = ctypes.pythonapi; A.PyInterpreterState_Get.restype = A.PyThreadState_New.restype = ctypes.c_void_p; A.PyThreadState_New(ctypes.c_void_p(A.PyInterpreterState_Get())); is_(f7.heldup(), True, 'the state')
def loop(rule, n, works):   # rule: 0: without StepTimes, 1: with it, 2: no loans at all -> ms a step, and which reads were lent
    f7.rule(rule); f7.quick(); f7.ahead(5001.); l = []; at = [time.perf_counter()]
    for i in range(n): l.append(read(1., 13., 6., 2 if rule < 2 else 0)[0]); works(); at.append(time.perf_counter())
    loop.longest = sorted((b-a)*1e3 for a, b in zip(at, at[1:]))[-3:]; return (at[-1]-at[0])*1e3/n, l
@scene
def nobody():               # a program whose other threads all sleep: the same reads are lent with StepTimes as without
    waits(); waits(lambda: threading.Event().wait(50)); waits(sleeps); works = lambda: burn(1.); [loop(0, 20, works) for _ in range(2)]; x = [loop(r, 60, works) for r in (0, 1, 1, 0)]; is_(f7.now(), 0, 'what StepTimes says')
    print('   lent', [sum(l) for _, l in x], 'of 60'); is_([sum(l[1:]) for _, l in x], [59]*4, 'lent')
@scene
def seldom():               # there each loan's end looks for one that waits for the GIL 32 times, then one time in eight; one that is held up at each loan is found within 13, and the program is no longer for that
    q, over = queue.Queue(), threading.Event()
    def writes():
        while True: time.sleep(q.get()); burn(.1); time.sleep(.012); over.set()
    waits(writes); waits(); f7.rule(1); f7.quick(); f7.looked(); lent = [read(1., 13., 6., 2)[0] for _ in range(200)]; n = f7.looked(); is_((sum(lent[10:]), n), (190, sum(k <= 32 or k*2654435769 % 2**32 < 2**29 for k in range(1, sum(lent)+1))), 'lent, looked at')
    def go(n, arm):
        f7.ahead(5001.); t = time.perf_counter(); m = 0; first = None
        for i in range(n):
            over.clear(); q.put(.0035); m += read(1., 13., 6., arm)[0]; over.wait()
            if first is None and f7.now() != 0: first = i+1
        return (time.perf_counter()-t)*1e3/n, m, first
    b = go(100, 2); f7.looked(); a = go(100, 0); print('   without %.1f ms a step, with StepTimes %.1f (%d lent of 100), the first found after %s' % (a[0], b[0], b[1], b[2])); assert b[2] and b[2] <= 13, b; assert b[0] <= 1.05*a[0], (a, b)
    # (and from then on the first one that holds somebody up is found again: after each lent read StepTimes is no longer without an answer)
    f7.ahead(5001.); free = []
    for _ in range(320): over.clear(); q.put(.0035); r = read(1., 13., 6., 2); free += [f7.now() == 0] if r[0] else []; over.wait()
    n = f7.looked(); print('   lent', len(free), 'of 320, looked at', n); is_((any(free), 2 <= n < 12), (False, True), 'found at once')
@scene
def now_and_then():         # after many loans that held up nobody, one that is held up at each second loan, each third ... is found soon, from whichever loan on
    is_([min(f7.found(33+k, 2, s) for k in range(16)) > 0 for s in (0, 1)], [True]*2, 'one that is held up at each second loan is found')
    most = lambda every: max(f7.found(33+k, every, s) for k in range(100) for s in range(every)); n = [most(e) for e in range(1, 65)]; print('   found after', n[1], 'of each second,', max(n[:10]), 'up to each tenth,', max(n), 'at worst')
    is_((min(f7.found(33+k, e, s) for e in range(1, 65) for k in range(3) for s in range(e)) > 0, n[1] <= 13, max(n[:10]) <= 34, max(n) <= 210), (True,)*4, 'found')
    # (and in time: two reads a step, and at the second one a writer as in disk. A loan saves 2 ms of 13 here, so that the loop does not get shorter by the loans at the first ones)
    q, over = queue.Queue(), threading.Event()
    def writes():
        while True: time.sleep(q.get()); burn(.1); time.sleep(.012); over.set()
    waits(writes); waits(); f7.rule(1); f7.quick(); r = lambda arm: read(1., 13., 11., arm)[0]
    def go(n, arm, quiet):
        f7.ahead(5001.); k = 0
        while arm and k < quiet: k += r(arm)
        t = time.perf_counter()
        for i in range(n): r(arm); over.clear(); q.put(.0035); r(arm); over.wait()
        return (time.perf_counter()-t)*1e3/n
    a = go(60, 0, 0); b = [go(100, 2, n) for n in (40, 41)]; print('   without %.1f ms a step, with StepTimes %.1f, %.1f' % (a, *b)); assert max(b) <= 1.05*a, (a, b)
@scene
def room():                 # while nothing is short of memory a read beside others makes no call of the system for any of this
    def pids(rule, arm): f7.rule(rule); f7.ahead(5001.); [read(.1, .1, .1, arm) for _ in range(3)]; f7.pids(); [read(.1, .1, .1, arm) for _ in range(20)]; return f7.pids()
    waits(); a = pids(0, 0); b = pids(1, 1); print('   it asks for the number of the process', a, 'times in 20 reads that never ask, and', b); is_(b, a, 'how often it asks for the number of the process')
@scene
def far_apart():            # steps of 0.3, 3, 5.5 and 60 s, by the header's clock, and a thread that each loan holds up: loans end, however rare the reads are
    waits(polls); out = []
    for gap in (300., 3000., 5500., 60000.): f7.rule(1); f7.quick(); f7.ahead(60000.); out.append(sum((f7.ahead(gap), read(1., 13., 6., 2)[0])[1] for _ in range(30)))
    print('   lent', out, 'of 30'); assert min(out) >= 1 and max(out) <= 8, out
@scene
def polled():               # one that polls: loans go on, but for the trials
    waits(polls); loop(1, 10, int); a, b, c = (loop(r, 150, int) for r in (2, 0, 1)); k = (a[0]-c[0])/(a[0]-b[0]); said = 'without %.1f ms a step, with %.1f, with StepTimes %.1f (lent %d of 150, the longest steps %s ms): the share kept %.2f' % (a[0], b[0], c[0], sum(c[1]), ' '.join('%.0f' % x for x in loop.longest), k); print('  ', said); assert k >= .85, said
@scene
def disk():                 # one that waits 12 ms for a disk after a moment of Python, and the program for it: loans end
    q, over = queue.Queue(), threading.Event()
    def writes():
        while True: time.sleep(q.get()); burn(.1); time.sleep(.012); over.set()
    waits(writes)
    def go(rule, n):
        f7.rule(rule); f7.quick(); f7.ahead(5001.); t = time.perf_counter(); m = 0
        for i in range(n): over.clear(); q.put(.0035); m += read(1., 13., 6., 2 if rule < 2 else 0)[0]; over.wait()
        return (time.perf_counter()-t)*1e3/n, m
    go(1, 10); a, b, c = (go(r, 150) for r in (2, 0, 1)); print('   without %.1f ms a step, with %.1f (%d lent of 150), with StepTimes %.1f (%d)' % (a[0], *b, *c)); assert b[0] > 1.1*a[0], 'the scene does not hold it up'; assert c[0] <= 1.05*a[0], c[0]/a[0]
if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '-1': f7.crash(); faulthandler.register(signal.SIGUSR1); s = S[sys.argv[2]](); print('   '+s if s else '', end='\n' if s else ''); sys.stdout.flush(); os._exit(0)

    def run(n):
        p = subprocess.Popen([X, '-W', 'ignore', __file__, '-1', n], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, bufsize=0); o, b, end = b'', b'-', time.time()+120
        while b and select.select([p.stdout], [], [], max(0, end-time.time()))[0]:
            b = os.read(p.stdout.fileno(), 1 << 16); o += b
            if b.endswith(b'.'): end = time.time()+30          # (a step of the scene's)
        if not b: r = p.wait()
        else:       # (first it and its children say where they are; none of them stays)
            r = 'no end'; os.killpg(p.pid, signal.SIGUSR1); time.sleep(1); os.killpg(p.pid, signal.SIGKILL); o += p.communicate()[0]
        o = o.decode(errors='replace').lstrip('.')
        said = [line for line in o.split('\n') if line.strip() and 'leaked semaphore' not in line and 'warnings.warn' not in line]
        if not r and said and said[-1].strip().startswith('NOT JUDGED'): open_.append(n)
        print(f"{VV} {n} {'' if n in open_ else 'ok' if not r else f'FAILED ({r})'} {said[-1].strip()[:150] if said else ''}", flush=True)
        if r == 'no end': late.append(n); print('\n'.join('    '+line[:200] for line in said[-60:]), flush=True)
        return n if r else None
    named, late, twice, open_ = sys.argv[1:], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max(1, min(3, len(os.sched_getaffinity(0))-1))) as pool:
        bad = list(pool.map(run, [n for n in named or S if n not in TIMES]))
    if os.environ.get('CPPZARR_TEST_TIMES') != '1':
        for i, n in enumerate(bad):
            if n in late: twice.append(n); bad[i] = run(n)
    bad = [n for n in bad+[run(n) for n in TIMES if n in named or not named and os.environ.get('CPPZARR_TEST_TIMES') == '1'] if n]
    shutil.rmtree(TOP)
    print('threads walk tests '+('FAILED: '+' '.join(bad) if bad else 'PASSED')+(f', {len(twice)} ran twice: '+' '.join(twice) if twice else '')+(', NOT JUDGED: '+' '.join(open_) if open_ else ''), flush=True)
    sys.exit(bool(bad or open_ and os.environ.get('CPPZARR_TEST_JUDGE_ALL') == '1'))
