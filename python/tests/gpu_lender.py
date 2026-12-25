"""The two functions with which a GPU read borrows idle memory in the middle of its call (python/lender.h, _idle_back in
cppzarrwrappers.py), without a GPU: the real binding and the library's own thread for the question, around a stand-in for gpuReadZarr
(lender_library.cpp beside this file, compiled here with g++ or $CXX) and one for the allocator. Linux only, as GPU reads. Run by
test_python.py, or by hand: PYTHONPATH=python python python/tests/gpu_lender.py [W1 ...]. The checks:
 W1 Ctrl+C, and a signal handler of the program's own, at every point: before lend, in it, in the read, in back and as it returns: no block
    out as either runs, the output complete, garbage collection as before
 W2 exceptions of every kind in lend and back, also with the block had, and answers that are none: the block is back, the read goes on
 W3 a finalizer, a signal handler and an allocator that read themselves: no finalizer runs while a block is out, and nothing waits
 W4 as Python ends: a read of an exit function asks, one of a last finalizer does not
 W5 work that may still run, with an interrupt pending: the pieces and the outputs are kept
 W7 an allocator that calls threading.current_thread() and logs leaves no trace of the library's thread, and an older thread's entry stays.
    (Up to Python 3.12 the entry would stay for good; later versions take it out with the thread, so that there only the second half can fail)
 Beside other Python threads, with a keeper (CPPZARR_TEST_LOOKS: how often each):
 W8 none of them runs while the block is out; what the allocator's numbers or a second look show gives the block back; a question that only looks
 W9 where a thread may be taken to wait, and where not: other places, a table that does not fit, tools and tracers, a finalizer in C
 W10 the GIL is there again after every way out, the keeper's thread ended among them
 W11 a read that waits for Python goes on after 2 s
 W12 the table of the places where a thread waits, each of them
 W13 for how long other threads may stand still
 W17 Python ends as a daemon thread's read is in lend or back
 W18 lenders that are none
 W19 lend or back that waits for the reading thread: left behind after a second
 W21 two modules with lender.h in one process, each with its own count of the questions that hold collection off
 W22 the wrapper's own question asks no object of the program's for anything on the library's thread: a batch's later outputs, an allocator, a signal handler
 W24 what other threads do for the reads between two questions, and when that is measured
 W25 threads of a C library's that begin or end between two reads: not counted, but where one of Python's may have
 W23 a free-threaded Python that is told to run without the GIL: no lender
 W31 the state of the library's thread, which that makes for itself before Python 3.12 and from 3.15 on: a fork meanwhile, no memory for it, code that takes the GIL again, the end of Python
     (not covered from 3.15 on: that a thread which nobody waited for, as cppzarr was first imported by a thread of a function of atexit's, goes to sleep once Python has ended)
 W32 where cppzarr is first imported: no read borrows if that is in a function of atexit's or in a second interpreter
 W16 when a question is put again
 W15 the look and the price beside other interpreters, foreign threads, forks
 W20 no finalizer runs on the library's thread or the keeper, where it could wait for the thread that reads; collection as before after every way out
 W14 the place where a line waits is the waiting call's, never that of another call in the line"""
import atexit
import builtins
import collections
import contextlib
import contextvars
import ctypes
import faulthandler
import functools
import gc
import json
import logging
import operator
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import _thread
import tempfile
import threading
import time
import types
import warnings
import weakref

import numpy as np

# (Python's own SIGINT handler: a process started in the background (&) from a shell that is not interactive ignores SIGINT, and hands that
# down to its children; the checks' Ctrl+C then does nothing. The children started here run this line too)
signal.signal(signal.SIGINT, signal.default_int_handler)
HERE = os.path.dirname(os.path.abspath(__file__))
NOTHING, UNUSED, USED, AGAIN, MAY_RUN = 1, 2, 3, 4, 5
THREW, UNREAD = 8, 10
M = 1 << 20


class Plan(ctypes.Structure):
    _fields_ = [(n, ctypes.c_double if n.endswith('Ms') else ctypes.c_int64 * k if k > 1 else ctypes.c_int64) for n, k in (
        ('room', 1), ('count', 1), ('bytes', 16), ('pieces', 16), ('end', 1), ('reason', 1), ('interrupt', 1), ('noThread', 1), ('fails', 1),
        ('callerContext', 1), ('stream', 1), ('nap', 1), ('restReads', 1), ('onlyLook', 1), ('callback', 1), ('late', 1), ('zeroMs', 1), ('firstMs', 1), ('again', 1), ('hold', 1), ('beforeMs', 1), ('stays', 1), ('turn', 1), ('putOff', 1), ('batches', 1))]


class Seen(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int64) for n in ('reads', 'asked', 'answer', 'backs', 'state', 'reason', 'kind', 'when', 'first', 'claimed', 'second', 'after', 'overAtBack')] + [
        ('base', ctypes.c_uint64 * 8), ('got', ctypes.c_uint64 * 8)]


def compiled(folder, *flags):
    # The stand-in library, or None where there is no compiler or not the library's source
    root = os.path.dirname(os.path.dirname(HERE))
    src, installed = os.path.join(root, 'src'), os.path.join(root, 'install', 'include')
    if not sys.platform.startswith('linux') or not os.path.isdir(installed) or not os.path.isdir(src):
        return None
    so = os.path.join(folder, 'held.so' if flags else 'liblender.so')
    try:
        subprocess.run([*shlex.split(os.environ.get('CXX') or 'g++'), '-O1', '-std=c++17', '-shared', '-fPIC', '-pthread', '-I' + src,
                        '-I' + installed, os.path.join(HERE, 'lender_library.cpp'), '-o', so, *flags], check=True)
    except FileNotFoundError:
        return None
    return so


tmp = tempfile.TemporaryDirectory()
# (held: the one that is loaded already)
# (once: the processes that this one starts get it from here)
SO = os.environ['LD_PRELOAD'] if sys.argv[1:2] == ['held'] else os.environ.get('LENDER_LIBRARY') or compiled(tmp.name)
if SO is None:
    print('skipped: needs Linux, g++, and src and install/include of a clone')
    sys.exit(os.environ.get('CPPZARR_TEST_JUDGE_ALL') == '1')
os.environ['LENDER_LIBRARY'] = SO
# (before the module, which keeps the function: how often the threads are looked at)
looks = []
if sys.argv[1:2] == ['forked_in_c']:
    _thread._count = lambda count=_thread._count: looks.append(os.getpid()) or count()
# (before the module, whose own function runs first then: what a program does once that has said that Python ends)
behind_door = []
atexit.register(lambda: [f() for f in behind_door])
# (before the module, whose call of gpuReadZarr then finds this one first)
library = ctypes.CDLL(SO, mode=ctypes.RTLD_GLOBAL)
plan, seen = Plan.in_dll(library, 'plan'), Seen.in_dll(library, 'seen')

import cppzarr  # noqa: E402
from cppzarr import cppzarrwrappers as wr  # noqa: E402

# (as_python_ends, left_read: in the starting process's folder, as this one's own is gone before the last finalizers run)
PATH = os.path.join(os.environ['TMPDIR'] if sys.argv[1:2] in (['end'], ['left'], ['behind'], ['last_reads'], ['ends'], ['state']) else tmp.name, 'a.zarr')
cppzarr.write_zarr(PATH, np.zeros((8, 8, 8), np.uint8), chunks=[8, 8, 8], order='C')
failed, count = [], [0]
only = set(sys.argv[1:])


def check(name, ok, got=''):
    count[0] += 1
    if not ok:
        failed.append(name)
    print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else f': {got}'}"[:1200], flush=True)


# ---- the allocator: the addresses that are out, those given back, and what it raises next
out_now, given_back, refuse = set(), [], []


def free(m, held):
    if refuse:
        raise refuse.pop()
    for a in held:
        out_now.remove(a)
        given_back.append(a)
    del held[:]


wr._lend_free = free


class Out:
    # (a read's output)
    def __init__(self):
        self.a = np.zeros((8, 8, 8), np.uint8)
        self.at = self.a.ctypes.data

    def right(self):
        return bool((self.a == 7).all())


def take(box, address=1 << 40):
    # A block into box, as _Idle holds one of PyTorch's: the list that its address is put into
    b = object.__new__(wr._Idle)
    b.module, b.device, b.stream, b.context, b.grant, b.held, b.ptr, b.bytes = 'torch', 0, 0, 16, [], None, 0, 0
    box.append(b)
    out_now.add(address)
    b.grant.append(address)
    b.held, b.ptr = b.grant, address
    return b


lent = []


def lend(box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still, alone):
    alone(None)
    lent.append((threading.get_ident(), gc.isenabled() and gc.get_threshold()[0] > 0, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still))
    b = take(box)
    return 1, ((b.ptr, offers[0][0]),)


def reset(**k):
    ctypes.memset(ctypes.byref(plan), 0, ctypes.sizeof(plan))
    ctypes.memset(ctypes.byref(seen), 0, ctypes.sizeof(seen))
    plan.count, plan.bytes[0], plan.pieces[0], plan.end = 1, 64 * M, 1, USED
    for n, v in k.items():
        setattr(plan, n, v)
    out_now.clear()
    for n in ('taken', 'givenBack', 'takenInFinalizer', 'ranAtTake', 'ranAtBack'):
        ctypes.c_int64.in_dll(library, n).value = 0
    for a in (given_back, refuse, lent, wr._idle_notes, wr._lend_kept, wr._kept_after_lost_work):
        del a[:]


def read(lend=lend, back=wr._idle_back, out=None, lender=True, more=(), side=8):
    # One read through the binding: (its output, box, holder, the exception, what the binding says of the question)
    out, box, holder, error = out or Out(), [], [], None
    request = (PATH, [0, 0, 0], [side] * 3, out.at, '|u1', [side] * 3)
    try:
        wr.pybind11_read_zarr_gpu([request], 'C', 1, 0, -1, 0, 0, holder, [out], wr._kept_after_lost_work,
                                  **(dict(lender=(lend, back, *more), box=box) if lender else {}))
        # (Python runs a pending handler here at the latest)
        for _ in range(3):
            pass
    except BaseException as e:
        error = e.with_traceback(None)
    return out, box, holder, error, holder[2][6] if len(holder) > 2 and len(holder[2]) > 6 else None


THRESHOLDS = gc.get_threshold()


def as_before():
    return gc.isenabled() and gc.get_threshold() == THRESHOLDS


def collects():
    # Whether a collection can start by itself; gc.isenabled() stays as the program has it, and its first threshold is 0 while the wrapper's code runs on another thread
    assert gc.isenabled()
    return gc.get_threshold()[0] > 0


def clean(box):
    return not box and not out_now and not wr._kept_after_lost_work and as_before()


def test_plain():
    reset(callerContext=99, stream=5)
    plan.count, plan.bytes[1], plan.pieces[1] = 2, 7 * M, 1
    out, box, holder, error, asked = read()
    me = threading.get_ident()
    check('a read asks and gives back', error is None and out.right() and clean(box) and given_back == [1 << 40] and seen.backs == 1 and
          asked[:2] == (USED, 0) and asked[6:] == (None, False, False, False, 0) and asked[4] > 0 and (seen.base[0], seen.got[0]) == (1 << 40, 64 * M), (error, asked, given_back))
    t, collecting, *need = lent[0]
    check('lend: on another thread, collection off, told all of the need', t != me and not collecting and
          need == [5, 16, 99, ((64 * M, 1, 1.0), (7 * M, 1, 2.0)), 0, 0, 0, me, float('inf')], lent)
    check('kind and when: 0, or as given', (seen.kind, seen.when) == (0, 0) and
          (reset(), read(more=(1,)), seen.kind, seen.when)[2:] == (1, 0) and (reset(), read(more=(1, 2)), seen.kind, seen.when)[2:] == (1, 2), (seen.kind, seen.when))
    reset(room=1)
    out, box, holder, error, asked = read()
    check('a read with room calls neither', error is None and out.right() and not lent and asked[0] == 0, (error, asked))
    reset()
    out, box, holder, error, asked = read(lender=False)
    check('no lender: the result as it was', error is None and not lent and len(holder[2]) == 6, holder)
    reset()
    plan.count, plan.bytes[0], plan.pieces[0] = 1, 8 * M, 2
    out, box, holder, error, asked = read(lambda box, outs, *need: (1, tuple([(take(box, a << 40).ptr, 8 * M) for a in (3, 4)])))
    check('two pieces', error is None and clean(box) and list(seen.base[:2]) == [3 << 40, 4 << 40] and sorted(given_back) == [3 << 40, 4 << 40] and
          seen.backs == 1, (error, asked))
    reset(noThread=1)
    out, box, holder, error, asked = read()
    check('no thread can be started', error is None and out.right() and clean(box) and not lent, (error, asked))
    for bad, box in (((lend,), []), (lend, []), ((lend, wr._idle_back, 1, 1, 1), []), ((lend, wr._idle_back), None), ((lend, wr._idle_back), [1])):
        holder = []
        try:
            wr.pybind11_read_zarr_gpu([(PATH, [0, 0, 0], [8, 8, 8], out.a.ctypes.data, '|u1', [8, 8, 8])], 'C', holder=holder, lender=bad, box=box)
            check('a lender that is none is refused', False)
        except RuntimeError as e:
            check('a lender that is none is refused, before the library', 'lender must be' in str(e) and holder == [], (e, holder))


POINTS = 'before lend', 'after lend', 'in the read', 'before back', 'after back', 'in lend', 'in back'


def test_w1():
    ran = []

    def own(*_):
        ran.append((len(out_now), gc.isenabled(), threading.get_ident()))
    default = signal.getsignal(signal.SIGINT)
    me = threading.get_ident()

    def lend_hit(box, *a):
        os.kill(os.getpid(), signal.SIGINT)
        got = lend(box, *a)
        for _ in range(1000):
            pass
        return got

    def back_hit(box, *a):
        os.kill(os.getpid(), signal.SIGINT)
        for _ in range(1000):
            pass
        return wr._idle_back(box, *a)
    for where in POINTS:
        for mine in (False, True):
            for collects in (True, False):
                reset(interrupt=POINTS.index(where) + 1)
                del ran[:]
                try:
                    signal.signal(signal.SIGINT, own if mine else default)
                    if not collects:
                        gc.disable()
                    out, box, holder, error, asked = read(lend_hit if where == 'in lend' else lend, back_hit if where == 'in back' else wr._idle_back)
                    after = gc.isenabled()
                finally:
                    signal.signal(signal.SIGINT, default)
                    gc.enable()
                good = (out.right() and clean(box) and after == collects and seen.backs == 1 and seen.answer == 1 and lent[0][0] != me and
                        (error is None and ran == [(0, collects, me)] if mine else type(error) is KeyboardInterrupt))
                check(f"W1 {'a handler of its own' if mine else 'Ctrl+C'} {where}, collection {'on' if collects else 'off'}", good,
                      (repr(error), ran, box, out_now, after, asked))


class Odd(BaseException):
    def __str__(self):
        raise ValueError('no text')


def test_w2():
    def raising(e, first):
        def f(box, *a):
            if first:
                raise e
            take(box)
            raise e
        return f
    for e in (MemoryError(), RuntimeError('CUDA out of memory'), KeyboardInterrupt(), SystemExit(3), Odd(), UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'x'), GeneratorExit()):
        for first in (True, False):
            reset()
            out, box, holder, error, asked = read(raising(e, first))
            check(f"W2 {type(e).__name__} in lend {'before' if first else 'after'} the block", error is None and out.right() and clean(box) and seen.backs == 0 and
                  asked[:2] == (NOTHING, THREW) and type(e).__name__ in asked[6] and not asked[7] and len(given_back) == (not first), (repr(error), asked, given_back, out_now))
            e.__traceback__ = None
    for answer in (7, 'x', (1,), (1, 5), (1, ((1, 2, 3),)), (1, ((1, 2), (3, 4))), (0, ()), (1, ()), (1, (5,)), (-1, ()), (9, ()), (1, (('a', 2),)), [1, ((1, 2),)]):
        reset()
        out, box, holder, error, asked = read(lambda box, *a: [take(box), answer][1])
        check(f'W2 the answer {answer!r}', error is None and out.right() and clean(box) and asked[:2] == (NOTHING, THREW) and len(given_back) == 1 and 'lend: ' in (asked[6] or ''), (repr(error), asked, given_back))
    # (what the wrapper warns of: by the error's class, not by its name; and its text, the program's code, asked for once the block is back)
    class Said(Exception):
        def __str__(self):
            seen_out.append(len(out_now))
            return 'its text'
    seen_out = []
    for e, known in ((TypeError('x'), True), (AttributeError('x'), True), (NameError('x'), True), (KeyError('x'), True), (IndexError('x'), True), (UnboundLocalError('x'), True),
                     (ValueError('x'), False), (RuntimeError('x'), False), (type('TypeError', (Exception,), {})('x'), False), (Said(), False)):
        for first in (True, False):
            reset()
            out, box, holder, error, asked = read(raising(e, first))
            e.__traceback__ = None
            check(f"W2 {type(e).__name__} of {type(e).__module__} in lend {'before' if first else 'after'} the block: {'told' if known else 'not told'}", error is None and out.right() and
                  clean(box) and asked[:2] == (NOTHING, THREW) and asked[8] is known, (repr(error), asked))
    reset()
    refuse.append(Said())
    out, box, holder, error, asked = read()
    check('W2 the text of an error is asked for once the block is back', error is None and clean(box) and 'its text' in asked[6] and seen_out == [0] * 3, (asked, seen_out))
    for answer in (None, 0, False):
        reset()
        out, box, holder, error, asked = read(lambda *a: answer)
        # (seen: no piece, and no bytes of one)
        check(f'W2 the answer {answer!r}: nothing', (seen.base[0], seen.got[0]) == (0, 0) and error is None and out.right() and clean(box) and asked[:2] == (NOTHING, 0) and asked[6] is None, (repr(error), asked))
    # (a piece would have been there: with how many bytes, if the lender says so)
    for answer, fits in ((-1, 0), ((-1, 0), 0), ((-1, 5 * M), 5 * M), ((-1, 1 << 40), 1 << 40)):
        reset()
        out, box, holder, error, asked = read(lambda *a: answer)
        check(f'W2 the answer {answer!r}: unread, {fits} bytes', error is None and out.right() and not box and asked[:2] == (NOTHING, UNREAD) and asked[6] is None and
              (seen.base[0], seen.got[0]) == (0, fits) and not given_back, (repr(error), asked, seen.base[0], seen.got[0]))
    # (what is no such pair: the errors of an answer that is none, and the pieces of one)
    for answer, said in (((-1, 'a'), 'must be tuple, not str'), ((-1, 5.0), 'must be tuple, not float'), ((-2, 5), 'must be tuple, not int'), ((0, 5), 'must be tuple, not int'),
                         ((1, 5), 'must be tuple, not int'), ((-1, 5, 6), 'takes exactly 2 arguments (3 given)'), ((-1,), 'takes exactly 2 arguments (1 given)')):
        reset()
        out, box, holder, error, asked = read(lambda *a: answer)
        check(f'W2 the answer {answer!r}: its own error', error is None and out.right() and asked[:2] == (NOTHING, THREW) and said in (asked[6] or ''), (repr(error), asked))
    reset()
    refuse.append(RuntimeError('once'))
    out, box, holder, error, asked = read()
    check('W2 back raises once: called once more', error is None and out.right() and clean(box) and given_back == [1 << 40] and asked[:2] == (USED, THREW) and
          'once' in asked[6] and not asked[7], (repr(error), asked, out_now))
    for end in (USED, UNUSED, AGAIN):
        reset(end=end)
        refuse.extend([KeyboardInterrupt('always') for _ in range(2)])
        out, box, holder, error, asked = read()
        check(f'W2 back raises always, state {end}: the block is kept, and collection on', error is None and out.right() and not box and
              len(wr._kept_after_lost_work) == 1 and gc.isenabled() and asked[7] and 'always' in asked[6], (repr(error), asked, wr._kept_after_lost_work))
    # (an allocator whose free is not as the wrapper knows it: the first block is lost, and no second one)
    for e, known in ((AttributeError('no free'), True), (TypeError('no free'), True), (KeyError('no free'), True), (RuntimeError('no free'), True)):
        reset()
        warned, hears, wr._idle_warn = [], wr._idle_warn, lambda *a: warned.append(a)
        torch_like = type('Tensor', (), {'__module__': 'torch', 'device': type('D', (), {'index': 0})()})()
        was, wr._lend_device = wr._lend_device, lambda mem: 0
        lost, flags = [], []
        for i in range(3):
            if ('torch', 0) in wr._idle_shut:
                continue
            refuse.extend([e, e])
            out, box, holder, error, asked = read()
            del refuse[:]
            lost.append(asked[7]); flags.append(asked[8])
            wr._idle_after(asked, torch_like)
            wr._idle_heard()
        kept_now = len(wr._kept_after_lost_work)
        wr._idle_warn, wr._lend_device = hears, was
        wr._idle_shut.clear()
        e.__traceback__ = None
        check(f'W2 {type(e).__name__} in back, three reads: one block lost, and said', lost == [True] and flags == [known] and kept_now == 1 and len(warned) == 1 and
              'could not be given back' in str(warned[0]) and 'no free' in str(warned[0]), (lost, flags, kept_now, warned))
    # (one that raises once the block is out of its hands: that one is lost, and none of the next reads')
    reset()
    warned, hears, wr._idle_warn, was, wr._lend_device = [], wr._idle_warn, lambda *a: warned.append(a), wr._lend_device, lambda mem: 0
    reads = 0

    def lose(m, held):
        del held[:]
        raise RuntimeError('INTERNAL ASSERT FAILED')
    wr._lend_free = lose
    for i in range(3):
        if ('torch', 0) not in wr._idle_shut:
            reads += 1
            wr._idle_after(read()[4], torch_like)
            wr._idle_heard()
    wr._idle_warn, wr._lend_device, wr._lend_free = hears, was, free
    wr._idle_shut.clear()
    check('W2 an allocator that raises after it has taken the block: one lost, and said', reads == len(out_now) == len(warned) == 1 and 'INTERNAL ASSERT' in str(warned[0]), (reads, out_now, warned))
    # (the library's thread ended with a block out, and no text of what went wrong)
    reset()
    warned, wr._idle_warn, wr._lend_device = [], lambda *a: warned.append(a), lambda mem: 0
    wr._idle_after((USED, THREW, 1, 1, 0.1, 0.0, None, True, False, False, 0), torch_like)
    wr._idle_heard()
    wr._idle_warn, wr._lend_device = hears, was
    wr._idle_shut.clear()
    check('W2 a block kept without a word of why: no error of its own', len(warned) == 1 and 'could not be given back' in str(warned[0]), warned)
    reset(end=USED)
    refuse.extend([KeyboardInterrupt('always') for _ in range(2)])
    out, box, holder, error, asked = read()
    said = []
    say, wr._idle_say = wr._idle_say, said.append
    warn, wr._idle_warn = wr._idle_warn, lambda *a: said.append(a[0])

    def heard(*asked):
        wr._idle_after(asked, torch_like)
        wr._idle_heard()
    was, wr._lend_device = wr._lend_device, lambda mem: 0
    heard(*asked)
    wr._idle_notes.append('a note')
    heard(USED, 0, 1, 1, 0.1, 0.1, None, False, False, False, 0)
    heard(NOTHING, THREW, 1, 1, 0.1, 0.1, 'lend: ValueError: x', False, False, False, 0)
    told, wr._idle_told = wr._idle_told, True
    heard(NOTHING, THREW, 1, 1, 0.1, 0.1, 'lend: ValueError: x', False, False, False, 0)
    wr._idle_say, wr._idle_told, wr._idle_warn, wr._lend_device = say, told, warn, was
    wr._idle_shut.clear()
    check('W2 what is kept is said, a question that failed only in the profile', len(said) == 3 and 'could not be given back' in said[0] and said[1] == 'a note' and
          'ValueError' in said[2], said)
    # (an exception that escapes the library: what its work does is not known)
    reset(end=-1)
    out, box, holder, error, asked = read()
    kept = wr._kept_after_lost_work
    check('W2 an exception escapes the read: block and output kept', type(error) is RuntimeError and 'escapes' in str(error) and not box and gc.isenabled() and
          len(out_now) == 1 and any(k is out for k in kept) and any(type(k) is list and k == [1 << 40] for k in kept), (repr(error), kept, out_now))


def test_w3():
    ran = []

    class Finalizer:
        def __init__(self):
            self.me = self

        def __del__(self):
            ran.append((len(out_now), read(lender=False)[3]))

    on = []

    # (without the GIL a collection needs more garbage than this: whether one can start is asked too)
    def littering(box, *a):
        got = lend(box, *a)
        on.append(collects())
        for _ in range(50):
            Finalizer()
            [[] for _ in range(20)]
        return got

    def littered(box, *a):
        on.append(collects())
        [[] for _ in range(2000)]
        wr._idle_back(box, *a)
    was = gc.get_threshold()
    for back in (wr._idle_back, littered):
        reset()
        del ran[:], on[:]
        gc.collect()
        gc.set_threshold(5, 1, 1)
        try:
            out, box, holder, error, asked = read(littering, back)
        finally:
            gc.set_threshold(*was)
        gc.collect()
        check('W3 finalizers that read run only once the block is back', error is None and out.right() and clean(box) and len(ran) == 50 and not any(n or e for n, e in ran) and
              not any(on), (repr(error), asked, len(ran), ran[:3], on))
    # (a handler that reads, on the calling thread, borrowing too)
    inner = []
    default = signal.getsignal(signal.SIGINT)
    for at in (1, 2, 3, 4, 5):
        reset(interrupt=at)
        del inner[:]

        def handler(*_):
            plan.interrupt = 0
            inner.append((len(out_now), read()[3]))
        signal.signal(signal.SIGINT, handler)
        try:
            out, box, holder, error, asked = read()
        finally:
            signal.signal(signal.SIGINT, default)
        check(f'W3 a handler that reads, {POINTS[at - 1]}', error is None and out.right() and clean(box) and inner == [(0, None)] and seen.backs == 2, (repr(error), asked, inner))
    # (and one that reads, and frees a block, in the collection that a read asks for as it begins: see threads_at_rest.h's begin)
    freed = []

    class Reads:
        def __init__(self):
            self.me, self.block = self, Out()

        def __del__(self):
            inner = read()
            freed.append((inner[3], inner[0].right(), clean(inner[1]), len(out_now)))
            del self.block
    gc.collect()
    Reads()
    gc.callbacks.clear()
    reset()
    out, box, holder, error, asked = read()
    check('W3 a finalizer that reads as the read asks for a collection', error is None and out.right() and clean(box) and freed == [(None, True, True, 0)] and seen.backs == 2, (repr(error), asked, freed))
    # (an allocator that reads: the read inside lends nothing, which _lend_nested says)
    nested = []

    def allocator(box, *a):
        nested.append((wr._lend_nested(), read(lender=False)[3]))
        return lend(box, *a)
    reset()
    out, box, holder, error, asked = read(wr._lend_noted(allocator))
    check('W3 an allocator that reads', error is None and out.right() and clean(box) and nested == [(True, None)] and not wr._lend_inside and not wr._lend_nested(),
          (repr(error), asked, nested))
    # (nothing of the call is left: its output goes as its last name does)
    for what, f in (('lends', lend), ('raises', lambda *a: 1 / 0)):
        reset()
        out = Out()
        gone = weakref.ref(out)
        gc.disable()
        try:
            error = read(f, out=out)[3]
            del out
            check(f'W3 nothing keeps the output where lend {what}', error is None and gone() is None, (error, gone()))
        finally:
            gc.enable()


def test_w5():
    for at in range(6):
        reset(end=MAY_RUN, interrupt=at)
        out, box, holder, error, asked = read()
        kept = wr._kept_after_lost_work
        check(f"W5 work that may still run, {f'interrupted {POINTS[at - 1]}' if at else 'no interrupt'}: pieces and output kept",
              type(error) is (KeyboardInterrupt if at else type(None)) and len(out_now) == 1 and not given_back and not box and gc.isenabled() and
              sum(k is out for k in kept) == 1 and sum(type(k) is list and k == [1 << 40] for k in kept) == 1 and len(wr._lend_kept) == 1 and
              wr._lend_kept[0][3] == [1 << 40] and holder[1] is True, (repr(error), kept, wr._lend_kept, given_back, holder))
    # (and where back itself fails)
    reset(end=MAY_RUN)
    out, box, holder, error, asked = read(back=lambda *a: 1 / 0)
    kept = wr._kept_after_lost_work
    check('W5 back fails too: kept all the same', len(out_now) == 1 and not box and len(kept) == 2 and any(k is out for k in kept) and not asked[7] and gc.isenabled(), (kept, asked))


def test_w7():
    logging.lastResort = None
    log = logging.getLogger('an allocator')
    idents = []

    def lend_logs(box, *a):
        threading.current_thread()
        log.warning('lend')
        idents.append(threading.get_ident())
        return lend(box, *a)

    def back_logs(box, *a):
        log.warning('back')
        threading.current_thread()
        return wr._idle_back(box, *a)

    def lend_raises(*a):
        threading.current_thread()
        return 1 / 0

    def state():
        return threading.active_count(), len(threading.enumerate()), sorted(threading._active), len(threading._dangling)
    gc.collect()
    gc.disable()
    try:
        for what, l, b in (('lend', lend_logs, wr._idle_back), ('back', lend, back_logs), ('both', lend_logs, back_logs), ('lend, which raises', lend_raises, back_logs)):
            reset()
            before = state()
            error = read(l, b)[3]
            check(f'W7 {what}: no trace of the thread', error is None and state() == before, (repr(error), before, state()))
        # (an entry with the thread's id, of an earlier thread of the program's)
        same, stays, error = 0, True, None
        for _ in range(200):
            reset()
            old, i = threading.Thread(), idents[-1]
            threading._active[i] = old
            error = read(lend_logs, back_logs)[3]
            stays = threading._active.pop(i, None) is old
            same += idents[-1] == i
            if error or not stays or same == 3:
                break
        check('W7 an older entry of the same id stays', error is None and stays and same > 0, (repr(error), stays, same))
    finally:
        gc.enable()


# ---- beside other Python threads: the keeper of lender.h. The allocator is lender_library.cpp's, in C
kept_gil = ctypes.PyDLL(SO)
for f, args, result in (('poolTake', [ctypes.c_uint64], ctypes.c_uint64), ('poolGive', [ctypes.c_uint64], ctypes.c_int64), ('poolOut', [], ctypes.c_int64)):
    getattr(kept_gil, f).argtypes, getattr(kept_gil, f).restype = args, result
ran = (ctypes.c_int64 * 16).in_dll(library, 'ran')
MANY = int(os.environ.get('CPPZARR_TEST_LOOKS', 60))
FREES = {1 << 40: functools.partial(kept_gil.poolGive, 1 << 40)}
codes = []
nap = time.sleep
rest = wr._threads_at_rest
LONG = max(1, MANY / 100)


def number(name):
    return ctypes.c_int64.in_dll(library, name).value


def look_at(table=None):
    got = rest.question(calling[0], wr._idle_gone)
    return got if table is None else (table, *got[1:])


calling = [threading.get_ident()]


def beside(take=functools.partial(kept_gil.poolTake, 1 << 40), before=None, giver=FREES.get, table=None, changes=(1,), first=lambda: None, last=lambda: None, only=False, at=operator.index, taken=None):
    # A lend that has a keeper take the block, as _Idle.keep_torch and keep_cupy do
    def lend(box, *need):
        grant = []
        b = object.__new__(wr._Idle)
        b.module, b.device, b.stream, b.context, b.grant, b.held, b.ptr, b.bytes, b.code = 'cupy', 0, 0, 16, grant, None, 0, 0, 0
        box.append(b)
        calling[0] = need[-3]

        def plan(go):
            first()
            try:
                wr._Idle.go(b, go, ((1, take, changes, 1 << 40),), ((kept_gil.poolOut, ()),), before, look_at(table), at, giver, None, taken)
                codes.append(b.code)
                if codes[-1] < 0:
                    del box[:]
            finally:
                last()
        return plan
    return lend


def helpers():
    # The program's other threads, which wake thousands of times a second, each at another of the places where one can wait: a function that ends them
    import asyncio
    import multiprocessing
    import queue
    import socket
    stop, threads = [False], []

    def an_event(i):
        e = threading.Event()
        while not stop[0]:
            e.wait(0.0003)
            ran[i] += 1

    def a_queue(i):
        q = queue.Queue()
        while not stop[0]:
            try:
                q.get(timeout=0.0004)
            except queue.Empty:
                ran[i] += 1

    def a_loop(i):
        async def main():
            while not stop[0]:
                await asyncio.sleep(0.0005)
                ran[i] += 1
        asyncio.run(main())

    def a_pipe(i):
        a, b = multiprocessing.Pipe()
        while not stop[0]:
            b.poll(0.0005)
            ran[i] += 1

    def a_socket(i):
        a, b = socket.socketpair()
        f, e = b.makefile('rb'), threading.Event()
        while not stop[0]:
            a.send(b'x' * 10)
            f.read(10)
            e.wait(0.0006)
            ran[i] += 1
    for i, f in enumerate((an_event, a_queue, a_loop, a_pipe, a_socket, an_event)):
        threads.append(threading.Thread(target=f, args=(i,), daemon=True))
        threads[-1].start()
    # (each has waited and gone on: none is still starting)
    was, end_ = list(ran), time.monotonic() + 20
    while not all([ran[i] >= was[i] + 20 for i in range(len(threads))]) and time.monotonic() < end_:
        time.sleep(0.01)
    assert all([ran[i] >= was[i] + 20 for i in range(len(threads))]), list(ran)
    rest.learn([])

    def end():
        stop[0] = True
        for t in threads:
            t.join()
    return end


def test_w8():
    # Nobody runs from the look until the block is back, whatever the others wait at
    end = helpers()
    lets_go = ctypes.CDLL(SO)
    lets_go.poolTake.argtypes, lets_go.poolTake.restype = [ctypes.c_uint64], ctypes.c_uint64
    interval = sys.getswitchinterval()
    try:
        for what, times, fast in (('', MANY * 5, interval), (', the interpreter switching every 10 us', MANY * 5, 1e-5)):
            sys.setswitchinterval(fast)
            reset(nap=150)
            del codes[:]
            lent_, other, wrong = 0, 0, []
            for _ in range(times):
                reset(nap=150)
                out, box, holder, error, asked = read(beside())
                if codes[-1] == 1:
                    lent_ += 1
                    other += number('ranAtBack') != number('ranAtTake')
                if error or box or not out.right() or not gc.isenabled() or number('taken') != number('givenBack') or asked[0] != (USED if codes[-1] == 1 else NOTHING):
                    wrong.append((repr(error), asked, codes[-1]))
            check(f'W8 no other thread runs while the block is out{what} ({lent_} of {times} lent)', not wrong and not other and lent_ > times // 2, (other, lent_, wrong[:3], collections.Counter(codes)))
        sys.setswitchinterval(interval)
        # (blocks that do not say what kind of memory they are: the driver is asked as the block is out, with the GIL kept)
        driver, wr._lend_driver = wr._lend_driver, lambda: ctypes.CDLL(SO)
        try:
            for managed, fails, want in ((0, 0, 1), (1, 0, -4), (0, 201, -4)):
                ctypes.c_uint32.in_dll(library, 'kindSays').value, ctypes.c_int32.in_dll(library, 'kindFails').value = managed, fails
                got, wrong, before = collections.Counter(), [], number('ranInKind')
                for _ in range(10):
                    reset(nap=150)
                    del wr._idle_kinds[:], codes[:]
                    word = ctypes.c_uint()
                    out, box, holder, error, asked = read(beside(at=(operator.index, functools.partial(wr._idle_kind(), ctypes.byref(word), 8), word)))
                    got[codes[-1]] += 1
                    if error or box or not out.right() or not gc.isenabled() or number('taken') != number('givenBack') or asked[0] != (USED if codes[-1] == 1 else NOTHING):
                        wrong.append((repr(error), asked, codes[-1]))
                # (-1: another thread was not at rest)
                check(f'W8 a block whose kind the driver says, managed {managed}, error {fails}', got[want] >= 5 and set(got) <= {want, -1} and not wrong and number('ranInKind') == before,
                      (got, wrong[:3], number('ranInKind') - before))
        finally:
            wr._lend_driver = driver
            del wr._idle_kinds[:]
        # (a request that lets the GIL go: the guard after it sees most of those that let another thread run, and gives the block back unused)
        reset(nap=150)
        del codes[:]
        for _ in range(MANY * 5):
            read(beside(functools.partial(lets_go.poolTake, 1 << 40)))
        check('W8 a request that lets the GIL go: every block back', number('taken') == number('givenBack') > 0, (number('taken'), number('givenBack')))
        print(f'    requests that let the GIL go: {collections.Counter(codes)}')
    finally:
        sys.setswitchinterval(interval)
        end()
    # (what the allocator counts does not come out as it should: the block goes back unused)
    for name, k in (('another request came between', dict(changes=(2,))), ('it had changed before', dict(before=5))):
        reset(nap=100)
        del codes[:]
        out, box, holder, error, asked = read(beside(**k))
        check(f'W8 {name}: nothing lent', error is None and out.right() and not box and asked[0] == NOTHING and codes == [-4 if 'changes' in k else -2] and number('taken') == number('givenBack') and
              gc.isenabled() and asked[6] is None, (repr(error), asked, codes))
    # (a thread that waited at the first look and works at the second, with the allocator's numbers as they should be)
    go, busy, stop = threading.Event(), [], []

    def works():
        go.wait()
        busy.append(1)
        while not stop:
            pass

    def take():
        got = kept_gil.poolTake(1 << 40)
        go.set()
        while not busy:
            time.sleep(0.001)
        return got
    thread = threading.Thread(target=works, daemon=True)
    thread.start()
    time.sleep(0.05)
    for _ in range(3):
        reset(nap=100)
        del codes[:]
        out, box, holder, error, asked = read(beside(take))
        learn()
        if codes != [-1]:
            break
    stop.append(1)
    thread.join()
    check('W8 another thread has come to work meanwhile: nothing lent', error is None and out.right() and not box and codes == [-4] and number('taken') == number('givenBack'), (repr(error), asked, codes))
    # (a question that only looks changes nothing, and is answered as the real one)
    for name, take in (('takes nothing', None), ('takes and gives back at once', functools.partial(kept_gil.poolTake, 1 << 40))):
        reset(nap=100, onlyLook=1, again=1)
        del codes[:]
        seen_at = []

        def lend(box, *need):
            seen_at.append((number('taken'), number('taken') - number('givenBack'), len(box), need[7]))
            return beside(take if need[7] else functools.partial(kept_gil.poolTake, 1 << 40))(box, *need)
        out, box, holder, error, asked = read(lend)
        check(f'W8 only a look, which {name}: then the read asks anew', error is None and out.right() and not box and codes == [1, 1] and seen.first == seen.answer == 1 and seen.backs == 1 and
              seen_at == [(0, 0, 0, 1), (1 if take else 0, 0, 0, 0)] and asked[0] == USED and number('taken') == number('givenBack') == (2 if take else 1) and gc.isenabled(),
              (repr(error), asked, codes, seen_at, seen.first))
    # (a read off the main thread: that one is an other thread like any)
    got = []
    reset(nap=100)
    del codes[:]
    t = threading.Thread(target=lambda: got.append(read(beside())), daemon=True)
    t.start()
    t.join()
    check('W8 a read off the main thread', got[0][3] is None and codes == [1] and got[0][4][0] == USED, (got[0][3:], codes))


def places():
    # Where a thread can wait: (name, what it runs, what ends its waiting, whether it may be taken to be at rest)
    import asyncio
    import multiprocessing
    import queue
    import selectors
    import socket
    from concurrent.futures import Future, ThreadPoolExecutor
    e = [threading.Event() for _ in range(8)]
    yield 'Event.wait', e[0].wait, e[0].set, True
    yield 'Event.wait, with a limit', lambda: e[1].wait(20), e[1].set, True
    q = queue.Queue()
    yield 'Queue.get', q.get, lambda: q.put(1), True
    full = queue.Queue(1)
    full.put(0)
    yield 'Queue.put', lambda: full.put(1), full.get, True
    future = Future()
    yield 'Future.result', future.result, lambda: future.set_result(1), True
    pool = ThreadPoolExecutor(3)
    for _ in range(3):
        pool.submit(time.sleep, 0.02)
    time.sleep(0.05)
    yield 'an idle pool', None, pool.shutdown, True
    other = threading.Thread(target=e[2].wait, daemon=True)
    other.start()
    yield 'Thread.join', other.join, e[2].set, True
    loop = asyncio.new_event_loop()
    yield 'an idle event loop', loop.run_forever, lambda: loop.call_soon_threadsafe(loop.stop), True
    loop.close()
    for kind in ('SelectSelector', 'PollSelector', 'EpollSelector'):
        a, b = socket.socketpair()
        s = getattr(selectors, kind)()
        s.register(a, 1)
        yield kind, s.select, lambda: b.send(b'x'), True
    r, w = multiprocessing.Pipe(False)
    yield 'Connection.recv', r.recv, lambda: w.send(1), True
    r2, w2 = multiprocessing.Pipe(False)
    yield 'Connection.send into a full pipe', lambda: w2.send_bytes(b'x' * (1 << 21)), r2.recv_bytes, True
    yield 'Connection.poll', lambda: r.poll(None), lambda: w.send(1), True
    a, b = socket.socketpair()
    f = a.makefile('rb')
    yield 'a socket read as a file', lambda: f.read(1), lambda: b.send(b'x'), True
    listening = socket.socket()
    listening.bind(('127.0.0.1', 0))
    listening.listen()
    yield 'socket.accept', listening.accept, lambda: socket.create_connection(listening.getsockname()).close(), True
    child = subprocess.Popen(['sleep', '30'])
    yield 'Popen.wait', child.wait, child.kill, True
    stop = []

    def busy():
        while not stop:
            pass
    yield 'a thread that computes', busy, lambda: stop.append(1), False
    lock = threading.Lock()
    lock.acquire()
    yield "a lock in the program's own line", lambda: lock.acquire(), lock.release, False

    def traced():
        sys.settrace(lambda *a: lambda *a: None)
        e[3].wait()
    yield 'Event.wait, traced (a debugger)', traced, e[3].set, False

    def sleeping():
        time.sleep(LONG)
    yield 'time.sleep', sleeping, lambda: None, True

    yield 'time.sleep in code that is no function', functools.partial(exec, compile(f'time.sleep({LONG})', 'a cell', 'exec'), {'time': time}), lambda: None, True
    hidden = types.SimpleNamespace(sleep=lock.acquire)
    yield 'the same, with another time among its locals', functools.partial(exec, compile(f'time.sleep(True, {LONG})', 'a cell', 'exec'), {'time': time}, {'time': hidden}), lambda: None, False

    def sleeping_by_name(sleeps=LONG):
        nap(sleeps)
    yield 'time.sleep under another name (only sleep is known)', sleeping_by_name, lambda: None, False

    class Own:
        time = time
        sleep = time.sleep

        def by_module(self):
            self.time.sleep(LONG)

        def by_itself(self):
            self.sleep(LONG)
    yield "an object's own time.sleep", Own().by_module, lambda: None, False
    yield "an object's own sleep", Own().by_itself, lambda: None, False
    other_globals = {'time': types.SimpleNamespace(sleep=time.sleep)}
    exec('def f():\n    time.sleep(1)', other_globals)
    yield 'a global time that is not the module', other_globals['f'], lambda: None, False
    # (equal, but not the same code: with other globals, and so another lock)
    copied = types.FunctionType(threading.Condition.wait.__code__.replace(), dict(vars(threading)), 'wait', threading.Condition.wait.__defaults__)
    condition = threading.Condition()

    def by_copy():
        with condition:
            copied(condition)
    yield "a copy of a listed function", by_copy, lambda: [condition.acquire(), condition.notify(), condition.release()], False

    def raw():
        _thread.start_new_thread(time.sleep, (1.5,))
        time.sleep(0.05)
    raw()
    yield 'a thread that runs a function in C', None, lambda: time.sleep(1.6), False


def learn():
    # As _idle_after does once a read is over
    while wr._idle_strange:
        rest.learn(wr._idle_strange.pop())


def answers(times=None, **k):
    # What the looks said, after two that let the new places be known
    for _ in range(2):
        read(beside(**k))
        learn()
    del codes[:]
    for _ in range(times or MANY):
        reset(nap=1)
        read(beside(**k))
    return dict(collections.Counter(codes))


def test_w9():
    for name, target, undo, rests in places():
        if target is not None:
            threading.Thread(target=target, daemon=True).start()
        time.sleep(0.05)
        if name in ('time.sleep', 'Event.wait'):
            # (what is not known yet is refused, and known after it)
            rest.table.clear()
            rest._studied.clear()
            del codes[:]
            said = []
            for _ in range(3):
                reset(nap=1)
                said.append(read(beside())[4])
                learn()
            check(f'W9 {name}: known only after a first look that refuses', codes == [-1, 1, 1], (codes, said))
        got = answers()
        check(f"W9 {name}: {'at rest' if rests else 'not at rest'}", got == {1 if rests else -1: MANY}, got)
        if name == 'Event.wait, with a limit':
            for what, table in (('is empty', {}), ('has no places', {i: (c, {}) for i, (c, _) in rest.table.items()}), ('is two bytes off', {k: (c, {i + 2: b for i, b in at.items()}) for k, (c, at) in rest.table.items()})):
                got = answers(table=table)
                check(f'W9 a table that {what}: not at rest', got == {-1: MANY}, got)
            tools = getattr(sys, 'monitoring', None)
            if tools:
                # (a tool, and what it leaves in the code after it is gone: another instruction stands at the place then, or the same)
                tools.use_tool_id(3, 'a tool')
                got = answers()
                check('W9 a tool of sys.monitoring is there: not at rest', got == {-1: MANY}, got)
                table = rest.table
                tools.register_callback(3, tools.events.CALL, lambda *a: None)
                tools.set_events(3, tools.events.CALL)
                code, places_ = next((c, at) for c, at in table.values() if c.co_name == 'wait' and c.co_filename.endswith('threading.py'))
                # (the look without its question for tools: the instruction alone must tell)
                sees = [bytes([code._co_code_adaptive[i]]) in b for i, (b, _) in places_.items()]
                tools.set_events(3, 0)
                tools.free_tool_id(3)
                check('W9 a call that a tool watches is another instruction', not any(sees), sees)
                got = answers()
                check('W9 the tool gone: at rest again', got == {1: MANY}, got)
        undo()
        end = time.monotonic() + 5
        while _thread._count() and time.monotonic() < end:
            time.sleep(0.002)
        check(f'W9 {name}: its thread ends', not _thread._count(), _thread._count())
    # (a handler made in C works inside the main thread's waiting call, where no frame shows it: any that is no function of Python's)
    old = signal.signal(signal.SIGUSR1, functools.partial(print))
    try:
        check('W9 a signal handler made in C', rest._handlers() is None, rest._handlers())
        signal.signal(signal.SIGUSR1, lambda *a: None)
        check('W9 one of Python\'s', rest._handlers() is not None)
        signal.signal(signal.SIGUSR1, functools.partial(functools.partial(lambda *a: None, 1), 2))
        check("W9 a functools.partial of Python's", rest._handlers() is not None)
    finally:
        signal.signal(signal.SIGUSR1, old)
    # (two functions of the same text, as a cell of a notebook run twice makes them, have equal codes: both are known)
    stop, twins = [], []
    for _ in range(2):
        names = {'stop': stop, 'time': time}
        exec('def run():\n    while not stop:\n        time.sleep(0.02)\n', names)
        twins.append(threading.Thread(target=names['run'], daemon=True))
        twins[-1].start()
    time.sleep(0.05)
    for _ in range(2):
        reset(nap=1)
        read(beside())
        learn()
    got = answers()
    check('W9 two threads in equal functions: at rest', got == {1: MANY}, got)
    # (other locks than Python's own in threading's functions: not known)
    real, threading._allocate_lock = threading._allocate_lock, lambda: None
    try:
        check("W9 threading's locks replaced: not known", rest.question(threading.get_ident()) is None)
    finally:
        threading._allocate_lock = real
    stop.append(1)
    [t.join() for t in twins]
    # (one thread in C code without a frame beside one that Python did not start and that waits in a function of Python's: the numbers agree)
    e, ready = threading.Event(), threading.Event()
    call = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda _: (ready.set(), e.wait()) and None)
    c, made = ctypes.CDLL(None), ctypes.c_ulong()
    c.pthread_create.argtypes, c.pthread_join.argtypes = [ctypes.c_void_p, ctypes.c_void_p, type(call), ctypes.c_void_p], [ctypes.c_ulong, ctypes.c_void_p]
    c.pthread_create(ctypes.byref(made), None, call, None)
    ready.wait()
    _thread.start_new_thread(time.sleep, (1.5,))
    time.sleep(0.05)
    got = answers()
    check('W9 a thread without a frame beside one that is not counted: not at rest', got == {-1: MANY}, got)
    e.set()
    c.pthread_join(made, None)
    time.sleep(1.6)
    # (a program that empties gc.callbacks: whether a collection runs is not known then until one has started or ended)
    gc.disable()
    gc.callbacks.clear()
    del codes[:]
    for i in range(4):
        reset(nap=1)
        read(beside())
        if i == 1:
            gc.collect()
    # (with collection on, one is asked for)
    gc.enable()
    gc.callbacks.clear()
    reset(nap=1)
    read(beside())
    check('W9 after gc.callbacks was emptied: not at rest before a collection has been seen', codes[:2] == [-1, -1] and codes[2:] == [1, 1, 1], codes)
    # (a finalizer in C that lets the GIL go for 20 ms, in a collection that starts as a thread has just left its waiting call: its frame still stands there)
    import selectors
    new = ctypes.pythonapi.PyCapsule_New
    new.argtypes, new.restype = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p], ctypes.py_object
    finalizer = ctypes.cast(library.finalizerInC, ctypes.c_void_p).value
    waits = ctypes.PyDLL(SO).waitAndLitter
    waits.restype = ctypes.py_object
    selector = selectors.PollSelector()
    selector._selector = types.SimpleNamespace(poll=waits)
    ready, ended, over = threading.Event(), [], ctypes.c_int64.in_dll(library, 'waitsOver')

    def littering():
        while not ended:
            cycle = [new(1, None, finalizer)]
            cycle.append(cycle)
            del cycle
            ready.set()
            selector.select()
    t = threading.Thread(target=littering, daemon=True)
    t.start()
    answers(1)
    del codes[:]
    inside, took, stood = 0, 0, []
    for _ in range(20):
        ready.wait()
        ready.clear()
        time.sleep(0.01)
        gc.disable()
        junk = [[0] * 40 for _ in range(100000)]
        gc.enable()
        # (nothing here makes a container: the woken thread is the one that collects)
        over.value = 1
        for _ in range(50):
            nap(0.002)
            at_work = number('inFinalizer')
            if at_work:
                break
        # (and the thread stands where one stands that waits)
        frame = sys._current_frames()[t.ident]
        at_work = at_work and frame.f_lasti in rest.table.get(id(frame.f_code), (None, {}))[1]
        stood.append((frame.f_code.co_name, frame.f_lasti))
        del frame
        gc.disable()
        reset(nap=1)
        read(beside())
        inside += at_work and number('inFinalizer')
        took += number('takenInFinalizer')
        gc.enable()
        del junk
    ready.wait()
    ended.append(1)
    over.value = 1
    t.join()
    check('W9 a finalizer in C that lets the GIL go is not taken for waiting', inside > 5 and not took, (inside, took, collections.Counter(stood), codes))


def test_w12():
    # The table: each of its functions of this Python's, and each library's, for which a module with the same call stands in
    import importlib
    missing = []
    for module, function, chain, *prints in rest._PLACES:
        importlib.import_module(module)
        f = rest.function_of(module, function)
        if f is None or not rest.calls(f.__code__, chain) or prints and rest.fingerprint(f.__code__, chain) not in prints[0]:
            missing.append(chain)
    check('W12 every function of the standard library is as the table says', set(missing) == {'lock.acquire', 'self._handle.join', 'self._os_thread_handle.join'} - {'lock.acquire' if sys.version_info < (3, 13) else 'self._handle.join' if sys.version_info < (3, 14) else 'self._os_thread_handle.join'}, missing)
    # (not where a program put something else in its place)
    was, threading.Condition.wait = threading.Condition.wait, types.FunctionType((lambda waiter: waiter.acquire()).__code__, {'__name__': 'program'})
    try:
        check("W12 a function that is not the module's own", rest.function_of('threading', 'Condition.wait') is None)
    finally:
        threading.Condition.wait = was
    places_, majors = rest._LIBRARY_PLACES, rest._MAJORS
    for module, function, chain, fingerprints in places_:
        top = module.split('.')[0]
        where, name, tested = majors[top]
        lock = threading.Lock()
        lock.acquire()
        first, *others = chain.split('.')
        source = f"import time\nfrom time import sleep\n\ndef f({'' if 'sleep' in chain else first}):\n    {chain}({LONG if 'sleep' in chain else ''})\n"
        m = types.ModuleType(module)
        exec(source, m.__dict__)
        f, waits = m.f, lock.acquire
        for part in reversed(others):
            waits = types.SimpleNamespace(**{part: waits})
        *classes, last = function.split('.')
        setattr(functools.reduce(lambda o, c: (setattr(o, c, type(c, (), {})), getattr(o, c))[1], classes, m), last, f)
        own = rest.fingerprint(f.__code__, chain)
        # (a function that calls another library's: that one's version counts too)
        also = [majors[n] for n in ('zmq',) if module == 'ipykernel.heartbeat']
        old = {n: sys.modules.get(n) for n in (module, where, *(a[0] for a in also))}
        try:
            sys.modules[module], sys.modules[where] = m, types.SimpleNamespace(**{name: f'{tested[-1]}.0'})
            for a in also:
                sys.modules[a[0]] = types.SimpleNamespace(**{a[1]: f'{a[2][0]}.0'})
            for case, prints, version, rests in (('as tested', (own,), tested[-1], True), ('another function', fingerprints, tested[-1], False), ('another major version', (own,), 9999, False)):
                rest._LIBRARY_PLACES = ((module, function, chain, prints),)
                setattr(sys.modules[where], name, f'{version}.0')
                rest._studied.discard(module)
                rest.table.pop(id(f.__code__), None)
                t = threading.Thread(target=f, args=() if 'sleep' in chain else (waits,), daemon=True)
                t.start()
                time.sleep(0.02)
                # (a sleep is known anywhere)
                rests = rests or 'sleep' in chain
                got = answers(5)
                check(f"W12 {module} {function}, {case}: {'at rest' if rests else 'not at rest'}", got == {1 if rests else -1: 5}, got)
                if 'sleep' not in chain:
                    lock.release()
                t.join()
                if 'sleep' not in chain:
                    lock.acquire(False)
        finally:
            rest._LIBRARY_PLACES = places_
            rest._studied.discard(module)
            for n, o in old.items():
                if o is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = o
    # (the real one, where it is installed: its thread after a message that is not copied)
    try:
        import zmq
    except ImportError:
        print('    pyzmq is not installed: its thread not looked at')
    else:
        context = zmq.Context()
        a, b = context.socket(zmq.PAIR), context.socket(zmq.PAIR)
        a.bind('inproc://a')
        b.connect('inproc://a')
        a.send(bytes(1 << 20), copy=False)
        b.recv()
        time.sleep(0.1)
        got = answers()
        check(f'W12 pyzmq {zmq.__version__}: its thread is at rest', threading.active_count() == 2 and got == {1: MANY}, (threading.enumerate(), got))
        context.destroy(0)
        zmq.utils.garbage.gc.stop()


def burn(seconds):
    # (of this thread's own time: a wait for a processor is none)
    end = time.thread_time() + seconds
    while time.thread_time() < end:
        pass


def test_w13():
    # For how long the others may stand still: what they do for each read, by their own clocks
    import hashlib
    stills, waited, began, costs, last = [], [], [0.0], [], []
    # (did: what each of one's threads has done by its own clock; asked_, begun: all of them, at each question, and as its read begins)
    did, asked_, begun = {}, [], []

    def note(box, *need):
        stills.append(need[-2])
        waited.append(1000 * (time.perf_counter() - began[0]))
        asked_.append(sum(did.values()))
        # (a piece is there, but not yet: neither in vain nor lent)
        return -1

    def works(times=6, pause=0.03, each=lambda: None, **k):
        # What the others did for a read, from the third on, in ms: so much less than 1000 they may stand still
        del stills[:], waited[:], last[:]
        for _ in range(times):
            ends = each()
            reset(zeroMs=1000.0, **{'firstMs': -1e9, **k})
            # (what a question takes: the middle one of the last five's)
            last.append(sorted(costs[-5:])[(len(costs[-5:]) - 1) // 2] if costs else 0)
            begun.append(sum(did.values()))
            began[0] = time.perf_counter()
            costs.append(read(note)[4][4])
            nap(pause)
            if ends:
                ends()
        # (what of the read is over, and what asking took the last time, is in it: by the clock on the wall, so that one figure alone may be a wait for a processor. What the others are said to
        # have done stays for twenty reads, so that it is in each of them, and in the least)
        return [round(1000 - x, 1) for x in stills[2:]]

    def alone(got):
        # (without the time until the question, and without what the last ones took: a new thread of the read's waits 13 ms for a processor where another program keeps it busy, and in the
        # question for the GIL. That is neither the lender's nor the others' work, and a figure that has it says nothing of them; that the first counts for a read has a check of its own, with beforeMs)
        return [round(x - y - z, 1) for x, y, z in zip(got, waited[2:], last[2:])]

    def forget():
        works(22, 0)
    reset()
    read(note)
    check('W13 no time without borrowing is known: may be asked', stills == [float('inf')], stills)
    got = works()
    check('W13 no other thread: not known, and not needed', got == [1000] * 4, got)
    e = threading.Event()
    t = threading.Thread(target=e.wait, daemon=True)
    t.start()
    # (the last question beside others was long ago: what they did since then counts for twenty reads)
    forget()
    got = works()
    check('W13 one that waits: nearly all of the time', len(got) == 4 and min(alone(got)) < 3, (got, waited))
    # (one that is new counts once: what it is cannot be told)
    library.spinInC(ctypes.c_int64(700))
    nap(0.01)
    forget()
    got = works()
    check("W13 a C library's thread that computes is not counted", len(got) == 4 and min(alone(got)) < 5, (got, waited))
    nap(0.5)
    forget()
    got = works(beforeMs=50.0)
    check('W13 what of the read is over when it asks is not there any more', len(got) == 4 and 50 <= min(got) and min(alone(got)) < 3, (got, waited))
    e.set()
    t.join()
    stop, own = [], [0.0, 0.0]

    def busy(i=0):
        while not stop:
            own[i] = time.thread_time()

    def in_c(i):
        while not stop:
            hashlib.pbkdf2_hmac('sha256', b'x', b'y', 5000)
            own[i] = time.thread_time()
    for name, f, n, most in (('that computes', busy, 1, 60), ('that computes without the GIL', in_c, 1, 57), ('two of them', in_c, 2, 100)):
        ts = [threading.Thread(target=f, args=(i,), daemon=True) for i in range(n)]
        for t in ts:
            t.start()
        # (30 ms of work by each, and a switch interval of the GIL's each time this thread wants it back, four or more: of 1 ms here, so that a wait for a processor stays below the bar, and
        # what is counted twice above it. Each figure is of one read, without the time until its question and without the reads before it: what the others are said
        # to have done stays for twenty, the longest of them too)
        got, least, interval = [], [], sys.getswitchinterval()
        sys.setswitchinterval(0.001)
        for _ in range(7):
            for _ in range(22):
                reset(zeroMs=1000.0, firstMs=-1e9)
                read(note)
            # (by their own clocks: beside other programs they get less of a processor, and one of two much less than the other. 30 ms by each: on a
            # busy machine the figure has come out 12 ms above the work, and where one of two is left out it has to miss by more)
            was, did_ = own[:n], [0]
            while min(did_) < 0.03:
                nap(0.005)
                did_ = [x - y for x, y in zip(own, was)]
            least.append(sum(did_) * 1000)
            began[0] = time.perf_counter()
            read(note)
            got.append(round(1000 - stills[-1] - waited[-1], 1))
        sys.setswitchinterval(interval)
        print(f'     {name}: {got}')
        stop.append(1)
        for t in ts:
            t.join()
        del stop[:]
        # (5: a thread notes its clock only now and then)
        check(f'W13 one {name}: what it does between two reads', -5 < sorted(x - y for x, y in zip(got, least))[3] < most - 30, (got, [round(x, 1) for x in least]))
    # (one for each read, that has ended before the next: 20 ms of its own, some of it as this read's question comes and the rest before the next one's. At a switch interval of 1 ms, so that
    # little of it falls between the lender's look at the clocks and the question)

    def one():
        def works_():
            me = len(did)
            end = time.thread_time() + 0.02
            while time.thread_time() < end:
                did[me] = 1000 * time.thread_time()
        t = threading.Thread(target=works_, daemon=True)
        t.start()
        return t.join
    e.clear()
    t = threading.Thread(target=e.wait, daemon=True)
    t.start()
    forget()
    del asked_[:], begun[:]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(0.001)
    got = works(8, 0.001, one)
    sys.setswitchinterval(interval)
    # (the lender looks at the clocks between a read's beginning and its question, which can wait for the GIL in between: what they did from one question to the next read's beginning is in one
    # figure for certain, what they did from one beginning to the next question is the most that can be in it. The most of the ones up to this one, as it stays for twenty)
    least, most = [[max(y - x for x, y in zip([0] + before[:i], after[:i + 1])) for i in range(2, 8)] for before, after in ((asked_, begun), (begun, asked_))]
    check('W13 a new thread for each read, that has ended since', len(got) == 6 and all(x > m - 5 and y < n + 5 for x, y, m, n in zip(got, alone(got), least, most)),
          (got, [round(m, 1) for m in least], [round(m, 1) for m in most], waited, last))
    # (and one that Python has done with, while the system still ends it)

    def slow():
        over = threading.Event()

        def run():
            library.endsSlowly()
            burn(0.02)
            over.set()
        threading.Thread(target=run, daemon=True).start()
        over.wait()
        time.sleep(0.005)
    forget()
    got = works(8, 0.001, slow)
    check('W13 a new thread for each read, that is just ending', len(got) == 6 and min(got) > 15 and max(alone(got)) < 35, (got, waited))
    nap(0.1)
    # (and one that did much before, and ends)
    done = threading.Event()
    old = threading.Thread(target=lambda: (burn(0.3), done.set(), nap(0.2)), daemon=True)
    old.start()
    done.wait()
    nap(0.05)
    forget()
    old.join()
    got = works()
    check('W13 of a thread that ends, only what it did since the last read', len(got) == 4 and min(alone(got)) < 5, (got, waited))
    # (the most of the last twenty, as a step can have several reads)
    count_ = [0]

    def fifteenth():
        count_[0] += 1
        burn(0) if count_[0] % 15 else one()()
    got = works(50, 0, fifteenth)
    check('W13 work before each 15th read counts for all of them', len(got) == 48 and min(got[15:]) > 15, got)
    # (reads that ask nothing in between change nothing)
    forget()

    def small():
        end = one()
        end()
        for _ in range(9):
            reset(room=1)
            read(note)
    got = works(6, 0, small)
    check('W13 reads that ask nothing in between do not count', len(got) == 4 and min(got) > 15, got)
    # (nor do smaller ones that ask: what a thread did as a large read ran counts for the large ones)

    def smaller():
        def end():
            one()()
            for _ in range(25):
                reset(zeroMs=10.0, firstMs=-1e9, nap=1)
                read(lambda box, *need: -1)
        return end
    forget()
    got = works(6, 0, smaller)
    check('W13 smaller reads that ask in between do not hide it', len(got) == 4 and min(got) > 15, got)
    # (a C library's thread that works and calls Python now and then is not known, until a loan has held it up)
    over = number('callsOver')
    library.callsInC(ctypes.c_int64(3), ctypes.c_int64(600))
    nap(0.02)
    forget()
    before = works()
    early = alone(before)
    for _ in range(3):
        reset(nap=30000, zeroMs=1000.0, firstMs=-1e9)
        read(beside(), side=4)
        learn()
    lent = codes[-1]
    # (60 ms: beside other programs it gets less of a processor. The loans had an output of another size: once one has held somebody up, not each read of that size asks. See steptimes.h)
    got = works(pause=0.06)
    check("W13 a C library's thread that calls Python counts once a loan has held it up", min(early) < 5 and lent == 1 and len(got) == 4 and 15 < min(got) < 100, (before, lent, got))
    assert within(60, lambda: number('callsOver') > over), 'it computes on'
    e.set()
    t.join()
    # (a no is said without the GIL: beside a thread that computes in Python that takes a switch interval to get, 50 ms here)
    t = threading.Thread(target=busy, daemon=True)
    t.start()
    works(3)
    del stills[:]
    asks, interval = [], sys.getswitchinterval()
    sys.setswitchinterval(0.05)
    for _ in range(20):
        reset(zeroMs=2.0)
        got = read(note)[4]
        asks.append((got[4], got[1]))
        burn(0.01)
    sys.setswitchinterval(interval)
    stop.append(1)
    t.join()
    del stop[:]
    asks.sort()
    check('W13 a no costs no wait for the GIL', not stills and all(r == 13 for _, r in asks) and asks[10][0] < 40, (asks, stills))
    # (an offer that takes longer than the read without it. Alone the lender has no limit of its own: the library has held both ways against each other. Beside a thread that works it is
    # asked for only where that may be done in any case, 0, as with CPPZARR_GPU_LEND=1)
    for beside_ in (False, True):
        t = threading.Thread(target=busy, daemon=True)
        if beside_:
            t.start()
            works(3)
        for zero, asks_ in ((0.0, True), (10.0, not beside_)):
            del stills[:]
            reset(zeroMs=zero, firstMs=1e5, nap=1)
            out, box, holder, error, got = read(note)
            check(f'W13 an offer slower than the read without it, {"beside a thread that works" if beside_ else "alone"}, {zero:g} ms: {"asked for" if asks_ else "not asked for"}',
                  error is None and out.right() and ([x == float('inf') for x in stills] == ([zero == 0] if asks_ else [])) and (asks_ or got[1] == 13), (stills, got, error))
        stop.append(1)
        if beside_:
            t.join()
        del stop[:]
    # (what that thread did stays for twenty reads)
    forget()
    # (a thread without a number of the kernel's)
    ended = threading.Thread(target=int, daemon=True)
    ended._native_id = None
    threading._active[1] = ended
    got = works()
    del threading._active[1]
    check('W13 a clock that cannot be read: not known', got == [1000] * 4, got)


def test_w27():
    # Whether loans that hold others up make the program's steps shorter (steptimes.h; what it does by itself is test_steptimes.cpp's). A read of 13 ms, 6 in borrowed memory
    late, refused_ = [], []

    def steps(n, works, lends=True):
        # -> ms a step, and which reads were lent memory
        lent, t = [], time.perf_counter()
        del late[:], refused_[:]
        for _ in range(n):
            took = time.perf_counter()
            reset(nap=6000, zeroMs=13.0, firstMs=6.0)
            count_ = len(codes)
            # (a size of its own: where loans end, they do for all reads of that size, those of the tests after this one too)
            error, asked = read(beside() if lends else lambda box, *need: 0, side=6)[3:]
            assert error is None, error
            learn()
            lent.append(codes[count_:] == [1])
            # (it does nothing else then: one that took so long all the same was held up on its way to the question, by another program say, and had no more to gain)
            ms = (time.perf_counter() - took) * 1000
            late.append(not lent[-1] and ms > 6)
            if not lent[-1]:
                refused_.append((len(lent) - 1, round(ms, 1), asked and asked[:2]))
            # (one that is lent nothing takes its time without)
            time.sleep(0 if lent[-1] else max(0, 0.013 - (time.perf_counter() - took)))
            works()
        return (time.perf_counter() - t) * 1000 / n, lent
    end, todo, over = threading.Event(), queue.Queue(), threading.Event()
    asleep = [threading.Thread(target=end.wait, daemon=True) for _ in range(3)]
    for t in asleep:
        t.start()
    nap(0.05)
    # (what questions took before this test, as in one before it, counts for the next ones if it is no 5 s ago)
    wr.pybind11_gpu_clocks(6000.0)
    steps(25, lambda: burn(0.001))
    lent = steps(60, lambda: burn(0.001))[1]
    print(f'     lent nothing, of 60 reads (which, its ms, the answer and its reason): {refused_}; {sum(late)} came too late to their question')
    check('W27 a program whose other threads all sleep: each read that asks in time is lent memory', all(x or y for x, y in zip(lent, late)) and sum(late) <= 3, refused_)

    def writes():
        # (a moment after each step's read has begun it has something to do, and then waits 12 ms for a disk)
        while True:
            wait = todo.get()
            if wait is None:
                return
            time.sleep(wait)
            burn(0.0001)
            time.sleep(0.012)
            over.set()
    writer = threading.Thread(target=writes, daemon=True)
    writer.start()

    def loop(n, lends):
        def works():
            over.wait()
            over.clear()
            todo.put(0.0035)
        todo.put(0.0035)
        got = steps(n, works, lends)
        over.wait()
        over.clear()
        return got
    loop(10, True)
    without, (ms, lent) = loop(100, False)[0], loop(100, True)
    print(f'     {without:.1f} ms a step without, {ms:.1f} with, {sum(lent)} of 100 lent')
    check('W27 one that waits for a writer that it has held up: it goes on as without', ms <= 1.05 * without, (ms, without, sum(lent)))
    # (a read each 5.5 s, by the header's clock: nothing was short of memory for 5 s as it begins. One that wants the GIL all the while is held up by each loan)
    done = threading.Event()

    def polls():
        while not done.is_set():
            time.sleep(0.002)
            burn(0.00002)
    asleep.append(threading.Thread(target=polls, daemon=True))
    asleep[-1].start()
    lent = sum(steps(1, lambda: wr.pybind11_gpu_clocks(5500.0))[1][0] for _ in range(40))
    check('W27 reads far apart count too: loans that hold one up end', 1 <= lent <= 12, lent)
    done.set()
    todo.put(None)
    end.set()
    for t in [writer, *asleep]:
        t.join()


def test_w17():
    # Python ends as a daemon thread's read is in lend or back, whose thread is ended there or, from Python 3.13.8 on, sleeps for good: the read stops waiting, and another gets its turn
    ends = []
    for where in ('lend', 'back'):
        for turn in (2000, -1):
            try:
                run = subprocess.run([sys.executable, os.path.abspath(__file__), 'left', where, str(turn)], env=dict(os.environ, TMPDIR=tmp.name), capture_output=True, text=True, timeout=20)
                got = run.returncode, run.stdout, run.stderr[-500:]
            except subprocess.TimeoutExpired as e:
                got = 'hangs', e.stdout, e.stderr
            if got[:2] != (0, 'ending True, right True, waited False \n'):
                ends.append((where, turn, got))
    check('W17 Python ends as a daemon thread is in lend or back: a finalizer reads', not ends, ends)


def test_w16():
    # A question is put at each read that the library asks for, whatever the last answer was: the pauses are the library's. Alone, whatever there is to gain, too: what loans
    # took, the library knows. Beside another thread only where more is left to gain than a question takes
    asks = []

    def after(answer, zeroMs, wait=0, more=(), took=0.0, **k):
        # Whether a read asks, wait ms after the one before
        nap(wait / 1000)

        def lend(box, *need):
            asks.append(need)
            nap(took / 1000)
            return answer(box) if callable(answer) else answer
        del asks[:]
        reset(zeroMs=zeroMs, nap=1, **k)
        out, box, holder, error, asked = read(lend, more=more)
        assert error is None and out.right() and not box and (asks or asked[1] == 13), (error, asked)
        return len(asks)

    def gives(box):
        b = take(box)
        return 1, ((b.ptr, 64 * M),)
    big = 2e5
    got = [[after(answer, big, took=3) for _ in range(3)] for answer in (0, gives, -1, -2, lambda box: 1 / 0)]
    check('W16 after every answer: asked again at once', got == [[1] * 3] * 5, got)
    # (what one takes must be there to gain, the middle one of the last five's; the pieces would be out for 1 ms)
    def costs(*took):
        # Whether 25 ms are asked for after questions that took so long, and none before them for 5 s
        wr.pybind11_gpu_clocks(6000.0)
        return [after(-1, 100.0, took=ms) for ms in took] == [1] * len(took) and after(-1, 25.0)
    got = costs(30), costs(30, 30), costs(30, 30, 0, 0, 0)
    check('W16 alone, a gain smaller than what asking took: asked', got == (1, 1, 1), got)
    got = [after(-1, 100.0, beforeMs=40.0, firstMs=80.0) for _ in range(3)]
    check('W16 alone, the time that is over is not taken off what there is to gain: asked', got == [1] * 3, got)
    e = threading.Event()
    t = threading.Thread(target=e.wait, daemon=True)
    t.start()
    # (the first ones find out what the other thread does for a read, which is nothing)
    [after(-1, ms) for ms in (100.0, 25.0) * 4]
    got = costs(30), costs(30, 30), costs(30, 30, 0, 0, 0)
    check('W16 beside another thread, a gain smaller than what asking took: not asked', got == (0, 0, 1), got)
    got = [after(-1, 100.0, firstMs=50.0, beforeMs=ms) for ms in (1.0, 60.0, 1.0)]
    check('W16 beside another thread, the time that is over is no gain', got == [1, 0, 1], got)
    got = costs(0, 0, 0, 0, 30), costs(0, 30), costs(0, 30, 0, 30), costs(0, 30, 0, 30, 30), costs(30, 30, 30, 0, 0), costs(30, 30, 30, 0, 0, 0)
    e.set()
    t.join()
    check('W16 one that took long among others: asked; three of five: not', got == (1, 1, 1, 0, 0, 1), got)


def test_w11():
    # A read that waits for a function of Python's: it goes on after 2 s, says so, and no read keeps the GIL after it. (In a process of its own)
    def runs(*how, **env):
        return subprocess.run([sys.executable, os.path.abspath(__file__), *how], capture_output=True, text=True, timeout=60, env=dict(os.environ, **env))
    run, more = runs('long', 'early'), runs('long', 'late')
    run.stdout, run.stderr, run.returncode = run.stdout + more.stdout, run.stderr + more.stderr, run.returncode or more.returncode
    want = ('early: right True, the program\'s memory True, called 1, out then 0, state 2, reason 12, code 1, waited True, back True\nearly, the next: right True, the program\'s memory True, state 1, code -5, waited False, back True\n'
            'late: right True, the program\'s memory True, called 1, out then 1, state 3, reason 0, code 1, waited True, back True\nlate, the next: right True, the program\'s memory True, state 1, code -5, waited False, back True\n')
    check('W11 a read that waits for Python goes on after 2 s, once', run.returncode == 0 and run.stdout == want, (run.returncode, run.stdout, run.stderr[-900:]))
    # (the look at the program's memory sees a read that writes into the pieces before they are its own; the read's values are right)
    run = runs('long', 'unclaimed')
    check('W11 a read that writes before it has claimed the pieces is seen', run.returncode == 0 and "unclaimed: right True, the program's memory False, " in run.stdout, (run.returncode, run.stdout, run.stderr[-900:]))
    # (the keeper is held up as its 2 s are over, right before it takes the pieces back: until the library has asked again, or the call has ended)
    for how, want in (('again', f'again: right True, backs 1, second 0, claim 0, over at back 1, state {UNUSED}, back True, once True, codes [1, -5]\n'),
                      ('ended', 'ended: RuntimeError an exception that escapes the read, over 1, back True, once True, codes [1]\n'),
                      # (a mere look, and an answer of nothing, leave no keeper behind that could be held up)
                      ('look', f'look: right True, first 1, held 0, claim 1, back True\n'), ('nothing', 'nothing: right True, first 0, held 0, claim 0, back True\n')):
        run = runs('held', how, LD_PRELOAD=compiled(tmp.name, '-DHELD'))
        check(f'W11 a keeper held up before it takes the pieces back, {how}', run.returncode == 0 and run.stdout == want, (run.returncode, run.stdout, run.stderr[-900:]))


def memory():
    return bytes((ctypes.c_uint8 * 4096).in_dll(library, 'memory'))


def held_read(how):
    end = helpers()
    if how in ('look', 'nothing'):
        # (the read's second question is answered with the block, or, after a no, with a no again. Its own claim is what claim holds afterwards)
        for _ in range(100):
            reset(nap=100, onlyLook=how == 'look', again=1)
            out, box, holder, error, asked = read(beside(**({} if how == 'look' else dict(table={}))))
            learn()
            if how == 'nothing' or codes[-2:] == [1, 1]:
                break
        time.sleep(0.05)
        print(f"{how}: right {error is None and out.right()}, first {seen.first}, held {number('held')}, claim {number('claimNow')}, back {number('taken') == number('givenBack')}")
        return end()
    for _ in range(100):
        reset(nap=100, hold=700, end=-1 if how == 'ended' else USED)
        out, box, holder, error, asked = read(beside())
        over = number('heldOver')
        learn()
        if codes[-1] != -1:
            break
    same = f"back {number('taken') == number('givenBack')}, once {number('taken') == 1}, codes {[c for c in codes if c != -1]}"
    if how == 'ended':
        print(f'ended: {type(error).__name__} {error}, over {over}, {same}')
    else:
        print(f'again: right {error is None and out.right()}, backs {seen.backs}, second {seen.second}, claim {seen.after}, over at back {seen.overAtBack}, state {asked[0]}, {same}')
    end()


def long_read(when):
    # early: the pieces are not touched yet, and come back before another thread runs; late: they stay out
    end = helpers()
    called, out_then, said = [], [], []
    wr._idle_say, wr._lend_device = said.append, lambda mem: 0
    on, after = [], []
    f = ctypes.CFUNCTYPE(None)(lambda: (called.append(1), on.append(collects()), out_then.append(number('taken') - number('givenBack'))) and None)
    for name in (when, f'{when}, the next'):
        for _ in range(100):
            reset(nap=100, callback=ctypes.cast(f, ctypes.c_void_p).value, late={'early': 1, 'unclaimed': 3}.get(when, 0))
            since = time.monotonic()
            out, box, holder, error, asked = read(beside(last=lambda: after.append(collects())))
            took = time.monotonic() - since
            learn()
            if codes[-1] != -1:
                break
        assert (1.9 < took < 3) is (name == when), took
        more = f'called {len(called)}, out then {out_then[0]}, state {asked[0]}, reason {asked[1]}' if name == when else f'state {asked[0]}'
        print(f"{name}: right {error is None and out.right()}, the program's memory {memory() == bytes([9]) * 4096 or not number('taken')}, {more}, code {codes[-1]}, waited {asked[9]}, back {number('taken') == number('givenBack')}")
        wr._idle_after(asked, out)
        wr._idle_heard()
    assert len(said) == 1 and '2 s' in said[0] and not wr._idle_keeps, said
    # (while the others run with a block out they collect as ever; the keeper goes on without)
    assert (when != 'late' or on == [True]) and not any(after) and as_before(), (on, after)
    end()


def locked_reads(way, threshold):
    # The program holds a lock as it reads, and its garbage's finalizers take it: one that ran on the library's thread or the keeper would wait for the thread that waits for them
    lock, stop, ours, on = threading.RLock(), threading.Event(), set(), set()

    class Garbage:
        def __init__(self):
            self.me = self

        def __del__(self):
            with lock:
                on.add(threading.get_ident())

    def works():
        # (as the wrapper's own lines, which make some lists and tuples; and garbage, as an allocator's hook could)
        ours.add(threading.get_ident())
        Garbage()
        return len([[i] for i in range(60)])
    def switches():
        # As an allocator does at each request
        while not stop.is_set():
            was = gc.isenabled()
            gc.disable()
            time.sleep(0)
            if was:
                gc.enable()
            time.sleep(0.0001)
    if way != 'alone':
        threading.Thread(target=switches if way == 'switched' else stop.wait, daemon=True).start()
        time.sleep(0.05)
        learn()
    if threshold:
        gc.set_threshold(threshold)
    faulthandler.dump_traceback_later(40, exit=True)

    def lends(box, *need):
        works()
        return lend(box, *need)

    def kept(box, *need):
        works()
        return beside(first=works, last=works)(box, *need)

    def gives(box, *a):
        works()
        wr._idle_back(box, *a)
    reset()
    wrong = 0
    since, before = time.monotonic(), gc.get_threshold()
    for i in range(200 if threshold else 1500):
        if time.monotonic() - since > 8:
            break
        ctypes.memset(ctypes.byref(seen), 0, ctypes.sizeof(seen))
        for _ in range(3):
            Garbage()
        with lock:
            out, box, holder, error, asked = read(kept if way == 'keeper' else lends, gives)
        learn()
        wrong += error is not None or not out.right() or gc.get_threshold() != before or not (way == 'switched' or gc.isenabled()) or bool(box or out_now)
    gc.collect()
    faulthandler.cancel_dump_traceback_later()
    print(f'{i + 1} reads in {time.monotonic() - since:.1f} s', file=sys.stderr)
    print(f'{way}: wrong {wrong}, finalizers ran {bool(on)}, on ours {len(on & ours)}, lent {number("taken") > 0 or len(lent) > 0}')
    stop.set()
    time.sleep(0.05)
    assert gc.isenabled()


def test_w20():
    for way in ('alone', 'thread', 'switched', 'keeper'):
        for threshold in (0, 1):
            name = f"W20 finalizers that take a lock which the reading thread holds, {way}, {'collections as ever' if not threshold else 'one after each object'}"
            # (it ends itself after 40 s, with every thread's stack)
            run = subprocess.run([sys.executable, os.path.abspath(__file__), 'locked', way, str(threshold)], capture_output=True, text=True, timeout=120)
            check(name, run.returncode == 0 and run.stdout == f'{way}: wrong 0, finalizers ran True, on ours 0, lent True\n', (run.returncode, run.stdout, run.stderr[:1000]))
    # (in each function that runs on those threads: gc.isenabled() as before the read, its threshold 0. After the read: as before)
    stop, during = threading.Event(), []
    threading.Thread(target=stop.wait, daemon=True).start()
    time.sleep(0.05)
    learn()

    def noted(f):
        def g(*a):
            during.append((gc.isenabled(), gc.get_threshold()[0]))
            return f(*a)
        return g

    def misses():
        raise KeyError()

    def fails(*a):
        raise ValueError('of the test')

    def missing(box, *need):
        def plan(go):
            during.append((gc.isenabled(), gc.get_threshold()[0]))
            codes.append(go(((1, misses, (1,), 0),), ((kept_gil.poolOut, ()),), None, look_at(), [], operator.index, None, KeyError, None))
            during.append((gc.isenabled(), gc.get_threshold()[0]))
        calling[0] = need[-3]
        return plan
    note = noted(lambda: None)

    def gives_late(box, *a):
        during.append((gc.isenabled(), gc.get_threshold()[0]))
        if refuse:
            raise refuse.pop()
        wr._idle_back(box, *a)
    ways = {'lent': (lend, None), 'nothing': (lambda *a: 0, None), 'an error in lend': (fails, None), 'an error in back': (lend, ValueError('of the test')),
            'a keeper': (beside(first=note, last=note), 1), 'not at rest': (beside(table={}, first=note, last=note), -1), 'no piece': (missing, -3),
            'an error in the plan': (beside(first=fails), None), 'an error of the keeper after the block': (beside(last=fails), None)}
    for way, (lends, want) in ways.items():
        for on in (True, False):
            for again in range(20):
                reset()
                del during[:]
                if isinstance(want, Exception):
                    refuse.append(want)
                gc.enable() if on else gc.disable()
                try:
                    out, box, holder, error, asked = read(noted(lends), gives_late)
                    after = gc.isenabled(), gc.get_threshold()
                finally:
                    gc.enable()
                learn()
                if not isinstance(want, int) or codes[-1] == want:
                    break
            check(f"W20 collection, {'on' if on else 'off'} before: {way}", error is None and out.right() and after == (on, THRESHOLDS) and during and set(during) == {(on, 0)} and not box and
                  (not isinstance(want, int) or codes[-1] == want), (repr(error), asked, after, during, codes[-1:]))
    stop.set()
    # (a program's own thresholds, set before the read or in it, stay)
    try:
        for mine in ((0, 7, 7), (1234, 5, 6)):
            gc.set_threshold(*mine)
            reset()
            out, box, holder, error, asked = read(lend)
            check(f'W20 thresholds of the program, {mine}', error is None and out.right() and gc.get_threshold() == mine, gc.get_threshold())
        gc.set_threshold(*THRESHOLDS)
        reset()
        out, box, holder, error, asked = read(lambda *a: (gc.set_threshold(99), lend(*a))[1])
        check('W20 a threshold set during the question', error is None and out.right() and gc.get_threshold()[0] == 99, gc.get_threshold())
        # (in back nothing looks at it again before the end)
        gc.set_threshold(*THRESHOLDS)
        reset()
        out, box, holder, error, asked = read(lend, lambda *a: (wr._idle_back(*a), gc.set_threshold(99))[0])
        check('W20 a threshold set as the block goes back', error is None and out.right() and not box and gc.get_threshold()[0] == 99, gc.get_threshold())
    finally:
        gc.set_threshold(*THRESHOLDS)
    # (two reads' questions at once: the second one ends first, then the first one. And a child forked meanwhile by another thread)
    for first in (False, True):
        at, others, within, over = [], [], threading.Event(), threading.Event()

        def inner(box, *a):
            at.append(gc.get_threshold()[0])
            within.set()
            if first:
                over.wait(20)
            at.append(gc.get_threshold()[0])
            return 0
        other = threading.Thread(target=lambda: others.append(read(inner)), daemon=True)

        def outer(box, *a):
            at.append(gc.get_threshold()[0])
            other.start()
            within.wait(20) if first else other.join()
            at.append(gc.get_threshold()[0])
            return 0
        reset()
        out, box, holder, error, asked = read(outer)
        over.set()
        other.join()
        check(f"W20 two questions at once, the {'first' if first else 'second'} one ends first", error is None and out.right() and others[0][3] is None and others[0][0].right() and
              at == [0] * 4 and as_before(), (repr(error), others, at, gc.get_threshold()))
    child = []

    def forks():
        pid = os.fork()
        if not pid:
            os._exit(0 if as_before() else 1)
        child.append(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))

    def forked(box, *a):
        t = threading.Thread(target=forks, daemon=True)
        t.start()
        t.join()
        child.append(gc.get_threshold()[0])
        return 0
    reset()
    out, box, holder, error, asked = read(forked)
    check('W20 a child forked during the question collects as ever', error is None and out.right() and child == [0, 0] and as_before(), (repr(error), child))


def test_w26():
    # A collection that would start as the threads are looked at: up to Python 3.11.9 the process stood still for good
    try:
        run = subprocess.run([sys.executable, '-X', 'faulthandler', os.path.abspath(__file__), 'collecting', '6'], capture_output=True, text=True, timeout=45)
        got = run.returncode, run.stdout, '' if not run.returncode else run.stderr[-500:]
    except subprocess.TimeoutExpired:
        got = 'it stood still'
    check('W26 reads as collections start beside threads that begin and end', got == (0, 'reads True, right True, collected as they are counted 0\n', ''), got)
    run = subprocess.run([sys.executable, os.path.abspath(__file__), 'forked_in_c'], capture_output=True, text=True, timeout=60)
    check('W26 a child of a fork that Python was not told of: nothing looks, and it reads as with nothing to borrow', (run.returncode, run.stdout) == (0, 'child 0\n'), (run.returncode, run.stdout, run.stderr[-500:]))
    run = subprocess.run([sys.executable, os.path.abspath(__file__), 'refused'], capture_output=True, text=True, timeout=60)
    check('W26 a system that does not let a process read its own memory so: a read alone borrows, one beside another thread does not, and says why', (run.returncode, run.stdout) ==
          (0, '[0, False] (None, 1) {(None, 0)} 21 {-1} True nothing is borrowed beside other threads: this system does not let a process read its own memory with process_vm_readv, as filters of older containers do, then None 1\n'), (run.returncode, run.stdout, run.stderr[-500:]))
    run = subprocess.run([sys.executable, os.path.abspath(__file__), 'no_clocks'], capture_output=True, text=True, timeout=60)
    check("W26 where the threads' clocks cannot be read: none beside another thread, the profile line says why, and as before once they can", (run.returncode, re.sub(r'\[13\] \S+: ', '[13] ', run.stdout)) ==
          (0, 'lent True, then 0 [13] a GPU read short of GPU memory: nothing is borrowed beside other threads: this system does not let a process read the CPU time of its '
           'threads (/proc/self/task), then lent True\n'), (run.returncode, run.stdout, run.stderr[-500:]))
    # (what the program has turned off stays off, where the threads are looked at: beside one that waits)
    # (and what is on stays on, also where they are counted only)
    end, looked = threading.Event(), []
    beside_us = threading.Thread(target=end.wait, daemon=True)
    beside_us.start()
    nap(0.05)
    counts = [others(), gc.isenabled()]
    gc.disable()
    try:
        counts += [others(), gc.isenabled()]
        for _ in range(3):
            reset(nap=1)
            out, box, holder, error, asked = read(lambda box, *need: looked.append(need[-1](rest.question(need[-3], wr._idle_gone))) or -1)
        off = not gc.isenabled()
    finally:
        gc.enable()
        end.set()
        beside_us.join()
    check('W26 collection that is off stays off, and one that is on on', error is None and out.right() and off and len(looked) == 3 and counts == [1, True, 1, False], (repr(error), off, looked, counts))


def crashes(wrong):
    # What those ends said, by exit code and by the error that Python named, and all that each one wrote: (Python 3.12 crashes by itself, seldom, with gilstate_tss_set, where a thread starts as it ends)
    for g in wrong[:20]:
        print('     | ' + repr(g)[:3500])
    return dict(collections.Counter((g[-3 if isinstance(g[-1], str) else -4], next((line for line in str(g[-1 if isinstance(g[-1], str) else -2]).splitlines() if 'Fatal' in line), '')) for g in wrong))


def test_w28():
    # Python ends beside reads that borrow: the library's threads ask for the GIL no more once it is gone, which would crash, and the end is no later for that
    from concurrent.futures import ThreadPoolExecutor

    def ended(k, what=None):
        what = what or {0: 'forks', 1: 'handlers'}.get(k % 6, 'reads')
        # (a folder for each: they write their file at the same time)
        # (-W: Python itself warns of a fork beside threads from 3.12 on, and of the GIL that comes on)
        run = subprocess.Popen([sys.executable, '-W', 'ignore', os.path.abspath(__file__), 'ends', what, str(k)], env=dict(os.environ, TMPDIR=tempfile.mkdtemp(dir=d)), stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            run.stdout, run.stderr = run.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            # (first it says where it stands)
            run.send_signal(signal.SIGABRT)
            nap(2)
            os.killpg(run.pid, signal.SIGKILL)
            return k, what, 'it stood still', *run.communicate()
        said = run.stdout.splitlines()
        at = [[float(y) for y in x[8:].split()] for x in said if x.startswith('ends at ')]
        kids.extend(x for x in said if x.startswith('ends child'))
        fine = [x for x in said if x[:4] != 'ends'] == (['at first True', 'before True', 'behind False'] if what == 'handlers' else ['lent True']) and len(at) == 1 and time.time() - at[0][0] < 3
        # (its own code, and nothing on stderr but its own error)
        fine = fine and run.returncode == (0, 3, 1)[k % 3] and (run.stderr.startswith('Traceback ') and run.stderr.endswith('ValueError: mine\n') and run.stderr.count('\n') < 12 if k % 3 == 2 else not run.stderr)
        if at and what != 'handlers':
            near.append((*at[0][1:], k))
        return fine or (k, what, run.returncode, run.stdout, run.stderr[-3000:], time.time())
    kids = []
    n, near, alone = int(os.environ.get('CPPZARR_TEST_ENDS', 24)), [], []
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(4) as pool:
        if n > 24:
            alone = [g for g in pool.map(ended, range(n), ['alone'] * n) if g is not True]
            print(f'     {n} ends with no lender: {len(alone)} wrong {crashes(alone)}')
            near.clear()
        wrong = [g for g in pool.map(ended, range(n)) if g is not True]
    # (an end that no loan was near shows nothing, as where this program's own thread took long to say its error: reads beside one that computes are lent nothing)
    far = sum(not lent_ for lent_, _, _ in near)
    inside = sum(o for _, o, _ in near)
    no = [k for lent_, _, k in near if not lent_] or ''
    print(f'     {len(near) - far} ends beside a thread that reads and was lent memory for at least one of its last ten reads ({far} more do not count: for none{no}), {inside:.0f} came inside a read; wrong: {crashes(wrong)}')
    print('     children', dict(collections.Counter(kids)))
    check('W28 Python ends beside reads that borrow', not wrong and far <= len(near) / 10 and inside >= len(near) / 2, (len(wrong), far, inside, wrong[:3]))


def test_w30():
    # Python ends right after a read that has left the library's thread behind, on its way to the GIL
    from concurrent.futures import ThreadPoolExecutor

    def ended(k, tries=0):
        run = subprocess.run([sys.executable, '-W', 'ignore', os.path.abspath(__file__), 'ends_behind', str(k)], env=dict(os.environ, TMPDIR=tempfile.mkdtemp(dir=d)), capture_output=True, text=True, timeout=120)
        said = run.stdout.replace(', at ', '\n').splitlines()
        # (2: as it gave the block back. One that Python has ended in good time was lent memory and is left behind all the same)
        backs.extend(x for x in said if x.startswith('back '))
        said = [x for x in said if not x.startswith('back ')]
        # (the C library's thread, held up for 50 ms, comes once the block is back: nobody is left behind, and the end shows nothing. Again, a few times)
        early = said[:1] == ['lent 1, left 0'] and tries < 4
        fine = len(said) == 3 and (said[0] == 'lent 1, left 2' or early) and said[2] == 'shut True' and time.time() - float(said[1]) < 5 + 2 * early
        fine = fine and run.returncode == (0, 3, 1)[k % 3] and (run.stderr.startswith('Traceback ') and run.stderr.endswith('ValueError: mine\n') and run.stderr.count('\n') < 12 if k % 3 == 2 else not run.stderr)
        if fine and early:
            again.append(k)
            return ended(k, tries + 1)
        return fine or (k, run.returncode, run.stdout, run.stderr[-3000:])
    n, backs, again = int(os.environ.get('CPPZARR_TEST_ENDS', 12)), [], []
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(6) as pool:
        wrong = [g for g in pool.map(ended, range(n)) if g is not True]
    print(f'     {n} ends, {sum("left 2" in g[2] for g in wrong) + n - len(wrong)} with a thread left behind ({len(again)} more without one do not count); wrong: {crashes(wrong)}')
    print('     given back by the end of the read', dict(collections.Counter(backs)))
    check('W30 Python ends right after a read that has left its thread behind', not wrong, (len(wrong), wrong[:3]))


def run_program(*args, **env):
    # Python with these arguments: what it returned, or that it stood still, and what it said
    run = subprocess.Popen([sys.executable, '-W', 'ignore', *args], env=dict(os.environ, TMPDIR=tmp.name, **env), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, error = run.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(run.pid, signal.SIGKILL)
        return ('it stood still', *run.communicate())
    return run.returncode, out, error


def makes_state():
    # MAKER, for STATE_LIBRARY
    at = os.path.join(tmp.name, 'maker')
    with open(at + '.cpp', 'w') as f:
        f.write(MAKER)
    subprocess.run([*shlex.split(os.environ.get('CXX') or 'g++'), '-O1', '-std=c++17', '-shared', '-fPIC', at + '.cpp', '-o', at + '.so', '-ldl'], check=True)
    os.environ['STATE_LIBRARY'] = at + '.so'
    return at + '.so'


def test_w31():
    def runs(what, want, code=0, **env):
        returned, out, error = run_program(os.path.abspath(__file__), 'state', what, **env)
        said, _, ended = out.partition('ends at ')
        if what == 'end before':
            # (that thread is let in, and asks, or is too late for it)
            said = re.sub('asked [01]$', 'asked ...', said, flags=re.M)
        # (nobody is on the way to the GIL any more, for whom Python's end would wait 5 s)
        soon = not ended or time.time() - float(ended) < 4
        check(f'W31 the state of the thread that asks, {what}', (returned, said, error, soon) == (code, want, '', True), (returned, out, error[-1500:], soon))
    maker, cxx = makes_state(), shlex.split(os.environ.get('CXX') or 'g++')
    runs('fork', 'held up 1, child 4, right True, asked 1, lent 1, then right True, lent 1\n')
    if sys.version_info < (3, 12):
        # (with tracemalloc the thread then waits for the GIL, which the one that forks has: the fork waits for 0.3 s, not for good)
        for what in 'fork in the lock', 'fork in the lock, traced':
            runs(what, 'held up 1, child 4, after it True, right True, asked 1, lent 1, then right True, lent 1\n', LD_PRELOAD=maker)
    if sys.version_info >= (3, 14):
        # (its own state, or on 3.14 PyGILState_Ensure's: the thread sleeps for good, and the process ends as it would)
        runs('end', 'held up 1\nPython has ended, held up 1, before that went on 0, asked 0\n', LD_PRELOAD=maker, code=3)
    if (3, 12) <= sys.version_info < (3, 15):
        return
    if sys.version_info[:2] != (3, 11):
        # (3.11's PyThreadState_New crashes then)
        runs('no memory', 'held up 1, child None, right True, asked 1, lent 0, then right True, lent 1\n')
    if sys.version_info >= (3, 15):
        # (Python's end waits for that, for 7 s here)
        runs('end before', 'held up 1\nPython has ended, held up 1, before that went on 1, asked ...\n', code=3)
        # (nor is one made any more, once Python's end has given up on its thread)
        runs('end between', 'held up 1\nPython has ended, held up 1, before that went on 0, asked 0\n', LD_PRELOAD=maker, code=3)
    import importlib.util
    if not importlib.util.find_spec('pybind11'):
        print('     NOT JUDGED: code that takes the GIL again needs pybind11')
        check('W31 pybind11 is there', os.environ.get('CPPZARR_TEST_JUDGE_ALL') != '1')
        return
    import pybind11
    with open(os.path.join(tmp.name, 'states.cpp'), 'w') as f:
        f.write(STATES)
    with open(os.path.join(tmp.name, 'guards.c'), 'w') as f:
        f.write(GUARDS)
    at = os.path.join(tmp.name, 'states' + sysconfig.get_config_var('EXT_SUFFIX'))
    flags = ['-shared', '-fPIC', '-O1', '-I' + sysconfig.get_paths()['include'], '-I' + pybind11.get_include()]
    subprocess.run([*cxx, *flags, '-x', 'c', '-c', os.path.join(tmp.name, 'guards.c'), '-o', os.path.join(tmp.name, 'guards.o')], check=True)
    subprocess.run([*cxx, *flags, '-std=c++17', os.path.join(tmp.name, 'states.cpp'), os.path.join(tmp.name, 'guards.o'), '-o', at], check=True)
    runs('again', 'the same state True, one more of them True, counted [0], then as many as before True, counted 0, right True, lent 1\n', PYTHONPATH=os.pathsep.join([tmp.name, os.environ.get('PYTHONPATH', '')]))


def test_w32():
    # (a function of atexit's that is registered in another one is never called: nobody would wait for the library's threads as Python ends, nor for those of a module that only a second interpreter has)
    def runs(what, want):
        code, out, error = run_program('-c', IMPORTS, os.path.abspath(__file__), what)
        check(f'W32 cppzarr first imported {what}', (code, out, error) == (0, want, ''), (code, out, error[-1500:]))
        return out
    if 'STATE_LIBRARY' not in os.environ:
        makes_state()
    for what in 'at once', 'on another thread', 'in a forked child', 'in a spawned child':
        runs(what, 'shut False\n')
    runs('on a thread that is no daemon, after the main one', 'asked 1, lent 1\nshut False\n')
    # (with a daemon thread that reads, held up on its way until Python has ended)
    runs("in a function of atexit's", 'held up 0, right [True]\nshut True\nPython has ended, held up 0, before that went on 0, asked 0\n')
    if sys.version_info < (3, 12):
        # (it waits for the GIL in PyGILState_Ensure, which that thread holds in the other interpreter: before anything of cppzarr's own runs)
        print('     (not covered: cppzarr first imported in a second interpreter. pybind11 stands still in that import, up to Python 3.11)')
        return
    code, out, error = run_program('-c', IMPORTS, os.path.abspath(__file__), 'NumPy alone')
    if (code, out[:10], error) == (0, 'no NumPy: ', ''):
        print(f'     (not covered: cppzarr first imported in a second interpreter. {out.strip()})')
        return
    runs('in a second interpreter', 'asked 0, lent 0\n')


# IMPORTS <this file> <where>
IMPORTS = """import atexit, concurrent.futures.thread, os, signal, sys, threading
file, where = sys.argv[1:]
def shut():
    from cppzarr import cppzarrwrappers
    print('shut', cppzarrwrappers.pybind11_gpu_ends(True), flush=True)
def this(*args):
    # (this file, run as by hand)
    sys.argv[:] = [file, *args]
    try:
        exec(compile(open(file).read(), file, 'exec'), {'__name__': '__main__', '__file__': file})
    except SystemExit:
        pass
def last():
    threading.main_thread().join()
    signal.signal = lambda *a: None
    this('state', 'one')
    shut()
def late():
    this('state', 'late')
    shut()
if where == 'at once':
    shut()
elif where == 'on another thread':
    t = threading.Thread(target=shut, daemon=True)
    t.start()
    t.join()
elif where == 'in a forked child':
    pid = os.fork()
    if not pid:
        shut()
        os._exit(0)
    os.waitpid(pid, 0)
elif where == 'in a spawned child':
    import multiprocessing
    with multiprocessing.get_context('spawn').Pool(1) as pool:
        print('shut', pool.apply(eval, ("__import__('cppzarr.cppzarrwrappers', fromlist=['x']).pybind11_gpu_ends(True)",)), flush=True)
elif where == 'on a thread that is no daemon, after the main one':
    threading.Thread(target=last).start()
elif where == "in a function of atexit's":
    atexit.register(late)
else:
    try:
        import _interpreters as interpreters
        other = interpreters.create('legacy')
    except ImportError:
        import _xxsubinterpreters as interpreters
        other = interpreters.create(isolated=False)
    said = interpreters.run_string(other, '''try:
    import numpy
except ImportError as e:
    print('no NumPy:', e.__cause__ or e, flush=True)
''' if where == 'NumPy alone' else f'''import signal, sys
signal.signal, sys.path[:], sys.argv[:] = lambda *a: None, {sys.path!r}, [{file!r}, 'state', 'one']
try:
    exec(compile(open({file!r}).read(), {file!r}, 'exec'), {{'__name__': '__main__', '__file__': {file!r}}})
except SystemExit:
    pass
''')
    if said:
        print(said)
    interpreters.destroy(other)
"""
# The next thread that is new to Python, on its way to the GIL. how 1: is held up as its state is allocated (nothing else that such a thread asks Python's allocator for is as large), 2: is given no memory for it,
# 3: is held up with its state made (Python from 3.14 on, which looks for the thread's stack then; where this is loaded before all else). Until stateGoes is set. stateWaits: one has come, stateOn: and went on
# 6: is held up for 0.1 s as it puts its state among the others, with Python's lock over them, which it then lets go of (before Python 3.12; where this is loaded before all else)
MAKER = r"""#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <sys/syscall.h>
#include <unistd.h>
extern "C" {
struct Raw { void *ctx; void *(*malloc)(void*, size_t); void *(*calloc)(void*, size_t, size_t); void *(*realloc)(void*, void*, size_t); void (*free)(void*, void*); };
void PyMem_GetAllocator(int, Raw*); void PyMem_SetAllocator(int, Raw*); void* PyGILState_GetThisThreadState();
int64_t stateWaits, stateGoes, stateOn, asksRan;
static int64_t stateHow; static Raw raw;
static void holdsState(){
    for(int i = 0; !__atomic_load_n(&stateGoes, __ATOMIC_SEQ_CST) && i < 20000; i++) usleep(1000);
    __atomic_store_n(&stateOn, 1, __ATOMIC_SEQ_CST);
}
static bool isNext(const bool made){ return stateHow && stateHow < 4 && (stateHow == 3) == made && !PyGILState_GetThisThreadState() == !made && !__atomic_exchange_n(&stateWaits, 1, __ATOMIC_SEQ_CST); }
static thread_local bool makes;
static bool givesState(const size_t n){
    if(stateHow == 6 && n >= 128 && !PyGILState_GetThisThreadState()) makes = true;
    if(n < 128 || !isNext(false)) return true;
    if(stateHow == 1) holdsState();
    return stateHow == 1;
}
void nextState(int64_t how){
    stateHow = how;
    if(how >= 3 && how != 6) return;
    PyMem_GetAllocator(0, &raw);
    Raw mine = raw;
    mine.malloc = [](void *c, size_t n){ return givesState(n) ? raw.malloc(c, n) : nullptr; };
    mine.calloc = [](void *c, size_t n, size_t size){ return givesState(n*size) ? raw.calloc(c, n, size) : nullptr; };
    PyMem_SetAllocator(0, &mine);
}
int sem_post(sem_t *s){
    static const auto f = (int (*)(sem_t*))dlsym(RTLD_NEXT, "sem_post");
    if(makes && !__atomic_exchange_n(&stateWaits, 1, __ATOMIC_SEQ_CST)){ usleep(100000); __atomic_store_n(&stateOn, 1, __ATOMIC_SEQ_CST); }
    return f(s);
}
void asksRuns(){ asksRan++; }
// (once Python has ended. The process is there for a while more, and then says whether the question's own code ran)
void goesAtEnd(){ std::atexit([]{ const int on = (int)__atomic_load_n(&stateOn, __ATOMIC_SEQ_CST); __atomic_store_n(&stateGoes, 1, __ATOMIC_SEQ_CST); usleep(700000);
    dprintf(1, "Python has ended, held up %d, before that went on %d, asked %d\n", (int)stateWaits, on, (int)asksRan); }); }
// (how 4: right before the state of a thread is made the door asks which process this is. how 5: that question's number among all that such a thread asks)
static int64_t lastAsk; static thread_local int64_t asks; static thread_local bool had;
pid_t getpid(){
    if(stateHow >= 4 && !PyGILState_GetThisThreadState() && ++asks == lastAsk && stateHow == 4 && !__atomic_exchange_n(&stateWaits, 1, __ATOMIC_SEQ_CST)) holdsState();
    return (pid_t)syscall(SYS_getpid);
}
int pthread_getattr_np(pthread_t t, pthread_attr_t* a){
    if(isNext(true)) holdsState();
    if(stateHow == 5 && !had && PyGILState_GetThisThreadState()){ had = true; lastAsk = asks; }
    static const auto f = (int (*)(pthread_t, pthread_attr_t*))dlsym(RTLD_NEXT, "pthread_getattr_np");
    return f(t, a);
}
}
"""
# What code in a question can do: take the GIL that its thread has, or once more after it has let go of it, as C libraries do and as pybind11 does. look: this thread's state, the one that runs, how many there are, and
# how many threads Python counts that it would wait for at its end
STATES = """#include <pybind11/pybind11.h>
extern "C" long guards(void);
static pybind11::tuple look(){ long n = 0; for(PyThreadState *t = PyInterpreterState_ThreadHead(PyInterpreterState_Main()); t; t = PyThreadState_Next(t)) n++;
    return pybind11::make_tuple((size_t)PyGILState_GetThisThreadState(), (size_t)PyThreadState_Get(), n, guards()); }
template<class T> static pybind11::object by(){ T t; return look(); }
struct Ensured { PyGILState_STATE s = PyGILState_Ensure(); ~Ensured(){ PyGILState_Release(s); } };
template<class T> static pybind11::list both(){ pybind11::list l; l.append(by<T>()); PyThreadState *t = PyEval_SaveThread(); PyObject *o; { T again; o = look().release().ptr(); } PyEval_RestoreThread(t); l.append(pybind11::reinterpret_steal<pybind11::object>(o)); return l; }
PYBIND11_MODULE(states, m){ m.def("look", look); m.def("ensured", both<Ensured>); m.def("acquired", both<pybind11::gil_scoped_acquire>); }
"""
GUARDS = """#define Py_BUILD_CORE 1
#include <Python.h>
#if PY_VERSION_HEX >= 0x030F0000
#include <internal/pycore_interp_structs.h>
long guards(void){ return (long)PyInterpreterState_Main()->finalization_guards; }
#else
long guards(void){ return 0; }
#endif
"""


def test_w29():
    # CPPZARR_GPU_PROFILE=0 is off, as for the library
    was, told = os.environ.pop('CPPZARR_GPU_PROFILE', None), []
    try:
        for v in (None, '', '0', '1'):
            if v is not None:
                os.environ['CPPZARR_GPU_PROFILE'] = v
            wr._lend_env()
            told.append(wr._idle_told)
    finally:
        os.environ.pop('CPPZARR_GPU_PROFILE', None)
        if was is not None:
            os.environ['CPPZARR_GPU_PROFILE'] = was
        wr._lend_env()
    check('W29 CPPZARR_GPU_PROFILE not set, empty, 0, 1', told == [False, False, False, True], told)


def test_w4():
    # (as Python ends: an exit function's read asks as ever; one of the last finalizers' asks nothing, and neither waits)
    with tempfile.TemporaryDirectory() as d:
        run = subprocess.run([sys.executable, os.path.abspath(__file__), 'end'], env=dict(os.environ, TMPDIR=d), capture_output=True, text=True, timeout=60)
    want = f'exit function: ending False, state {USED}, right True, out 0\nfinalizer: ending True, state 0, right True, out 0\n'
    check('W4 reads as Python ends', run.returncode == 0 and run.stdout == want, (run.returncode, run.stdout, run.stderr[-500:]))

    # (one from a finalizer once Python has ended other threads inside their functions, 50 times: nothing looks at them, on any version)
    from concurrent.futures import ThreadPoolExecutor

    def ended(n):
        run = subprocess.run([sys.executable, os.path.abspath(__file__), 'last_reads', str(1 + n % 4)], env=dict(os.environ, TMPDIR=tempfile.mkdtemp(dir=d)), capture_output=True, text=True, timeout=60)
        return (run.returncode, run.stdout) == (0, 'ending True, right True, state 0, asked 0\n') or (run.returncode, run.stdout, run.stderr[-300:])
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(4) as pool:
        got = [g for g in pool.map(ended, range(50)) if g is not True]
    check('W4 a read of a finalizer once Python has ended other threads', not got, (len(got), got[:2]))
    # (first Python by itself: a free-threaded one can crash in its own next collection after such an end, 3.15 does, and then nothing can be said of the reads)
    # (on a stack too large to be used again, and on one of the usual size. reused, next: the next thread gets that stack, with the ended one's identifier: one of threading's, or the lender's.
    # From Python 3.13 on such a thread has to be joined for that)
    # (dropped: the program has let go of its Thread object. mapped: on a stack that a C library made, and that is gone after its end. raw: one that _thread started)
    crashed = set()
    for how in ('python', 'asked', 'price', 'python usual', 'asked usual', 'price usual', 'asked dropped', 'price dropped', 'python mapped', 'asked mapped', 'price mapped', 'python raw', 'asked raw', 'price raw', 'python reused', 'asked reused', 'price reused', 'python next', 'asked next', 'price next'):
        # (Python's own collection can crash after one such end and not after another; not over a stack that another thread has used since)
        kind = how.partition(' ')[2]
        if kind in crashed or '' in crashed and kind != 'reused':
            continue
        try:
            run = subprocess.run([sys.executable, os.path.abspath(__file__), 'ended_inside', *how.split()], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            check(f"W4 beside a thread that was ended inside a function, {how}", False, 'it stood still')
            continue
        if how.startswith('python') and run.returncode == -signal.SIGSEGV and sysconfig.get_config_var('Py_GIL_DISABLED'):
            print(f'     Python itself crashes after such an end, {how}: not looked at')
            crashed.add(kind)
            continue
        check(f"W4 beside a thread that was ended inside a function, {how}", (run.returncode, run.stdout) == (0, f'{how.split()[0]}: right True\n'), (run.returncode, run.stdout, run.stderr[-500:]))

    # (and while a daemon thread's read goes on, wherever it is: beside a keeper that asks for the GIL, has it, or gives the piece back, or as it returns. In all but the last two it never
    # returns, so that nothing but what is looked at asks for the GIL)
    ends = []
    for ms, *how in ((0,), (0,), (1,), (2,), (3,), (5,), (10,), (20,), (30,), (40,), (45,), (60,), (5, 'waits'), (20, 'waits'), (5, 'returns'), (20, 'returns')):
        run = subprocess.run([sys.executable, os.path.abspath(__file__), 'daemon', str(ms), *how], capture_output=True, text=True, timeout=30)
        if run.returncode or run.stdout != 'lent 1\n':
            ends.append((ms, how, run.returncode, run.stdout, run.stderr[-500:]))
    check('W4 Python ends as a daemon thread reads', not ends, ends)


# W14: sources of a line, and where a thread stands in it that waits there for 0.2 s. WAITS: in time.sleep or Q.get, a known place, or, in those of MAY_MISS, one that is given up on; OTHER: in another
# function, made in C, that lets the GIL go (acquire): never a known place
MAY_MISS = {'t.sleep(x if x else 0)', 't.sleep(0 or x)', 't.sleep(max(0, x) if x else min(0, 2))', 't.sleep(sum([i for i in (x,)]))', 'y = t.sleep(x) if x else 0', '0 or t.sleep(x)', 'nap(x)', 't.sleep(max(*(0, x)))'}
WAITS = (*sorted(MAY_MISS - {'nap(x)'}), 't.sleep(x)', 't.sleep(*args)', 't.sleep(*args, **{})', 't.sleep(*(max(x, 0),))', 't.sleep(0.2)', 't.sleep(max(0, x))', 't.sleep(max(0, min(abs(x) + 1, float(x))))', 't.sleep(round(x, ndigits=2))', "t.sleep(dict(a=x)['a'])", "t.sleep(dict(a=x).get('a', 1))",
         't.sleep(x * 2 - abs(-x))', 'str(t.sleep(max(x, 0)))', 't.sleep(max(0, 0)); t.sleep(max(0, x))', 'with nullcontext(t.sleep(max(x, 0))): pass', '[t.sleep(i) for i in (x,)]', 'try: t.sleep(max(x, 0))\n    finally: str(1)',
         'try: str(1)\n    finally: t.sleep(max(x, 0))', "try:\n        try: int('a')\n        finally: t.sleep(max(x, 0))\n    except ValueError: pass", 't.sleep(0), t.sleep(max(x, 0))', 'len((), *()) or Q.get(timeout=x)', 'len(()) or Q.get(timeout=max(x, 0))')
OTHER = ('(other or time).sleep(x)', '(None or other or time).sleep(x)', '(other if x else time).sleep(x)', '(snooze or sleep)(x)', '(snooze if x else sleep)(x)', '@stall\n    def f(n=t.sleep): pass', '@stall\n    def f(*, n=t.sleep): pass', 'stall(t.sleep)', 'stall(t.sleep.__call__)', 'besides(t.sleep(0), x)', 'besides(t.sleep, x)', 'besides(t.sleep, float(x))', 'besides(t.sleep, *args)', 'besides(*(t.sleep, x))', 'str(besides(t.sleep, x))', 'besides(Q.get, x)', 't.sleep(besides(t.sleep, x) or 0)', 't.sleep(*[acquire(True, x) * 0])',
         't.sleep(acquire(True, x))', 't.sleep(acquire(True, x) and 0)', 't.sleep(int(acquire(True, x)))', 't.sleep(max(0, acquire(True, x)))', 't.sleep(lock.acquire(True, x) * 0)', 't.sleep(acquire(timeout=x))', 't.sleep(*(acquire(True, x),))', 't.sleep(acquire(True, x) if x else 0)',
         't.sleep(0 if acquire(True, x) else 0)', 'y = t.sleep(0) if acquire(True, x) else 0', 'acquire(True, x); t.sleep(0)', 't.sleep(0); acquire(True, x)', 'max(acquire(True, x), int(t.sleep(0) is None))', 'with nullcontext(t.sleep(acquire(True, x))): pass',
         '[t.sleep(acquire(True, x)) for i in (1,)]', '[t.sleep(0) for i in (1,) if acquire(True, x)]', 'try: t.sleep(acquire(True, x))\n    finally: str(1)', 'try: t.sleep(0)\n    finally: acquire(True, x)', 'nap(x)', 'Q.get(acquire(True, x), 0.01)', 'Q.get(timeout=acquire(True, x) or 0.01)')


def test_w14():
    lock = threading.Lock()
    lock.acquire()
    besides = library.besides
    besides.argtypes = [ctypes.py_object, ctypes.c_double]
    # (with one argument: how a decorator is called)
    stall = ctypes.CFUNCTYPE(None, ctypes.py_object, ctypes.c_double)(('besides', library), ((1, 'f'), (1, 's', 0.2)))
    names = dict(besides=besides, stall=stall, time=time, x=0.2, args=(0.2,), nullcontext=contextlib.nullcontext, lock=lock, acquire=lock.acquire, Q=queue.SimpleQueue(), nap=time.sleep, sleep=time.sleep, snooze=functools.partial(besides, None), other=types.SimpleNamespace(sleep=functools.partial(besides, None)))
    running, special = lambda c: getattr(c, '_co_code_adaptive', c.co_code), 0
    for line, waits in [(a, True) for a in WAITS] + [(a, False) for a in OTHER]:
        for warm in (0, 400):
            globals_, text = dict(names), line.replace('t.sleep', 'time.sleep')
            exec(f'def run():\n    {text}\n', globals_)
            run = globals_['run']

            def once():
                try:
                    run()
                except queue.Empty:
                    pass
            # (run often enough for the interpreter to put its quicker instructions in)
            globals_.update(x=0.0, args=(0.0,), acquire=lambda *a, **k: 0.0)
            if '0.2' not in line and 'lock.' not in line and 'stall' not in line:
                for _ in range(warm):
                    once()
            globals_.update(names)
            # (a thread that has not begun yet, or is through already, shows nothing: another one is looked at then, five at the most.
            # So too where the look came late, as on a machine that stood still: the thread's wait of 0.2 s may be over then)
            for again in range(5):
                thread = threading.Thread(target=once, daemon=True)
                began = time.monotonic()
                thread.start()
                time.sleep(0.07)
                frame = sys._current_frames().get(thread.ident)
                late = time.monotonic()-began > 0.15
                while frame is not None and frame.f_code.co_filename != '<string>':
                    frame = frame.f_back
                at, code = (-1, run.__code__) if frame is None else (frame.f_lasti, frame.f_code)
                del frame
                thread.join()
                if at >= 0 and not late:
                    break
                print(f'     W14 {line!r}{" often run" if warm else ""}: look {again + 1} {"came late" if late else "did not find the thread in it"}')
            places_ = {**rest.calls(code, 'sleep'), **rest.calls(code, 'time.sleep'), **rest.calls(code, 'Q.get')}
            special += bool(warm) and at >= 0 and running(code)[at] != code.co_code[at]
            known = at in places_ and (places_[at][0] is None or running(code)[at] in places_[at][0])
            check(f"W14 {line!r}{' often run' if warm else ''}: {'its place' if waits else 'no known place'}", at >= 0 and (known if waits and line not in MAY_MISS else waits or not known), (at, sorted(places_)))
    check('W14 the quicker instructions were seen', bool(special) == (sys.version_info >= (3, 11)), special)


def test_w15():
    # What was once never at rest again, or wrongly so. (A thread waits all the while)
    e = threading.Event()
    t = threading.Thread(target=e.wait, daemon=True)
    t.start()
    reset(nap=1)
    got = answers()
    check('W15 a thread waits: at rest', got == {1: MANY}, got)
    # (Python counts it as one of its own, but the threading module does not know it: a C library's look like that)
    ends = threading.Event()
    _thread.start_new_thread(ends.wait, ())
    nap(0.05)
    reset(nap=1)
    got = answers(5), wr.pybind11_threads_why_not()
    ends.set()
    nap(0.05)
    check('W15 beside it one that _thread started, which waits in the same place: not at rest', got == ({-1: 5}, 'one is inside a Python function that the threading module did not start'), got)
    # (no collection begins in the look, which itself makes objects: none can start as it asks for Python's count of the threads, but again after a look that says no)
    was, on = rest.question, []

    def question(*a):
        q = list(was(*a))
        q[3] = lambda count=q[3]: (on.append(collects()), count())[1]
        return tuple(q)
    rest.question = question
    try:
        del codes[:]
        for table in (None, {}):
            reset(nap=1)
            read(beside(table=table))
    finally:
        rest.question = was
    learn()
    check('W15 no collection begins in a look', len(on) >= 2 and not any(on) and as_before(), (on, codes))
    # (another interpreter, whose threads are not among this one's)
    try:
        import _interpreters as interpreters
        other = interpreters.create('legacy')
    except ImportError:
        import _xxsubinterpreters as interpreters
        other = interpreters.create()
    try:
        got = answers(5)
        alone = []
        reset(nap=1)

        def asks(box, *need):
            alone.append(need[-1](None))
            return 0
        read(asks)
    finally:
        interpreters.destroy(other)
    reset(nap=1)
    read(asks)
    check('W15 another interpreter: not at rest, nor is no other thread known to be there', got == {-1: 5} and alone == [False, True], (got, alone))
    got = answers(5)
    check('W15 it has gone: at rest', got == {1: 5}, got)

    def priced(times=12):
        # How often a read borrows that is told what it takes otherwise
        del codes[:]
        for _ in range(times):
            reset(zeroMs=1000.0, nap=1)
            read(priced_lend)
            learn()
        return codes[-3:]

    def priced_lend(box, *need):
        return beside()(box, *need) if need[-2] > 1 else -1
    # (what the others did before this test, as in one before it, counts for the next twenty reads if it is no 5 s ago)
    wr.pybind11_gpu_clocks(6000.0)
    priced(22)
    got = priced()
    check('W15 a price is known: borrows', got == [1] * 3, got)
    # (a thread that Python did not start, that asks for its name, as logging does, and has ended: up to Python 3.12 its entry stays)
    c = ctypes.CDLL(None)
    made, call = ctypes.c_ulong(), ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda _: threading.current_thread() and None)
    c.pthread_create.argtypes = [ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p, type(call), ctypes.c_void_p]
    c.pthread_join.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    c.pthread_create(ctypes.byref(made), None, call, None)
    c.pthread_join(made, None)
    got = priced()
    check('W15 a foreign thread has asked for its name and ended: borrows', got == [1] * 3, (got, threading.enumerate()))
    # (a forked child, and one with a thread of its own)
    sys.stdout.flush()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r, w = os.pipe()
        child = os.fork()
        if not child:
            try:
                own = threading.Thread(target=threading.Event().wait, daemon=True)
                own.start()
                os.write(w, json.dumps(priced()).encode())
            finally:
                os._exit(0)
    os.close(w)
    got = json.loads(os.read(r, 1000) or b'null')
    os.waitpid(child, 0)
    os.close(r)
    check('W15 a forked child borrows beside a thread of its own', got == [1] * 3, got)
    # (one forked by a thread of threading's, which up to Python 3.12 keeps its parent's number there: another thread reads beside it, and what it does counts)

    def forks():
        child = os.fork()
        if not child:
            try:
                first, over, figures = [], threading.Event(), []

                def note(box, *need):
                    figures.append(1000 - need[-2])
                    return -1

                def reads():
                    first.append(priced())
                    over.set()
                    for _ in range(30):
                        reset(zeroMs=1000.0, firstMs=-1e9, nap=1)
                        read(note)
                        nap(0.02)
                    over.clear()
                other = threading.Thread(target=reads, daemon=True)
                other.start()
                over.wait(60)
                while over.is_set():
                    pass
                other.join()
                os.write(w, json.dumps([first[0], min(figures[-3:]) > 5]).encode())
            finally:
                os._exit(0)
        os.waitpid(child, 0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r, w = os.pipe()
        by = threading.Thread(target=forks, daemon=True)
        by.start()
        by.join()
    os.close(w)
    got = json.loads(os.read(r, 1000) or b'null')
    os.close(r)
    check('W15 a child forked by another thread than the main one: a thread of its own borrows beside that one, whose work counts', got == [[1] * 3, True], got)
    # (children made as another thread's read asks, whatever it is at: with one of its own waiting, each asks)
    stop, asks = [], []

    def note(box, *need):
        asks.append(need[-2] > 1)
        return -1

    def reads():
        while not stop:
            read(note)
    reset(zeroMs=1000.0, nap=1)
    reader = threading.Thread(target=reads, daemon=True)
    reader.start()
    ends = collections.Counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for _ in range(200):
            time.sleep(0.0013)
            child = os.fork()
            if not child:
                signal.alarm(5)
                threading.Thread(target=threading.Event().wait, daemon=True).start()
                reset(zeroMs=1000.0, nap=1)
                del asks[:]
                for _ in range(3):
                    read(note)
                os._exit(0 if any(asks) else 3)
            ends[os.waitpid(child, 0)[1]] += 1
    stop.append(1)
    reader.join()
    check('W15 a child forked as another thread asks: it asks', ends == {0: 200}, ends)
    e.set()
    t.join()


def test_w18():
    # What the library's struct says of a lender: one without lend or back, or with a kind that there is not, is none
    for name, k in (('no lend', dict(lend=None)), ('no back', dict(back=None)), ('kind 4', dict(more=(4,)))):
        reset()
        out, box, holder, error, asked = read(**k)
        check(f'W18 {name}: nobody is asked', error is None and out.right() and clean(box) and not lent and seen.asked == 0, (error, asked))
    reset()
    read(more=(3,))
    check('W18 kind 3: asked', seen.asked == 1 and seen.kind == 3, (seen.asked, seen.kind))
    reset(batches=5)
    out, box, holder, error, asked = read()
    check('W18 more parts begun than its own plan had', error is None and out.right() and clean(box) and asked[:4] == (USED, 0, 2, 5), (error, asked))


def threads_now():
    return len(os.listdir('/proc/self/task'))


def within(seconds, done):
    until = time.monotonic() + seconds
    while not done() and time.monotonic() < until:
        time.sleep(0.005)
    return done()


# (whether a question that lasted too long has ended all borrowing; again: it may go on, for the next test)
def asking(ms=1000.0, again=True):
    return wr.pybind11_gpu_asking(ms, again)


def waits_for(lock):
    # (code of the program's, on another thread than the reading one)
    if threading.get_ident() != MAIN:
        inside.append(len(out_now) or number('taken') - number('givenBack'))
        with lock:
            pass


MAIN, inside = threading.main_thread().ident, []
ENDING = 14


class Locks:
    # (an allocator's function in Python that waits for the reading thread, as the program's hook in one of C)
    def __init__(self, lock, f):
        self.lock, self.f = lock, f

    def __call__(self, *a):
        waits_for(self.lock)
        return self.f(*a)


def test_w19():
    # Code of the program's waits on the library's thread, or the keeper, for a lock that the reading thread holds: the read goes on after the limit, what was taken goes back once the lock
    # is free, collection is as before at once and afterwards, and no later read asks
    lock = threading.RLock()
    free_ = FREES[1 << 40]

    def asks(box, *need):
        waits_for(lock)
        return lend(box, *need)

    def asks_late(box, *need):
        got = lend(box, *need)
        waits_for(lock)
        return got

    def gives(box, state, reason):
        waits_for(lock)
        return wr._idle_back(box, state, reason)

    def gives_late(box, state, reason):
        wr._idle_back(box, state, reason)
        waits_for(lock)

    def no_line(**k):
        return dict(lend=beside(**k))
    waiting = functools.partial(waits_for, lock)
    # (what; the read; whether a keeper has it; what the read says; whether the block is out as the read has ended)
    cases = [('lend, before it takes', dict(lend=asks), 0, 1, 0), ('lend, with a block', dict(lend=asks_late), 0, 1, 1), ('back', dict(back=gives), 0, 2, 1),
             ('back, once it has given', dict(back=gives_late), 0, 2, 0),
             ('the plan, before go', no_line(first=waiting), 1, 1, 0), ('the request', no_line(take=Locks(lock, functools.partial(kept_gil.poolTake, 1 << 40))), 1, 1, 0),
             ('what follows it', no_line(taken=waiting), 1, 1, 1), ('the give-back', no_line(giver=lambda a: Locks(lock, free_)), 1, 2, 1), ('the plan, after go', no_line(last=waiting), 1, 3, 0)]
    if hasattr(sys, 'monitoring'):
        cases += [('a tool of sys.monitoring, lend', dict(lend=lend), 0, 1, None), ('a tool of sys.monitoring, back', dict(back=wr._idle_back), 0, 2, 1)]
    # (a function of the program's for every call, set for all threads while back runs)
    every = [(n, getattr(threading, f'set{n}_all_threads')) for n in ('trace', 'profile') if hasattr(threading, f'set{n}_all_threads')]

    def then(sets):
        def gives(box, state, reason):
            sets(lambda *a: waits_for(lock))
            return wr._idle_back(box, state, reason)
        return gives
    cases += [(f'{n} for all threads, back', dict(back=then(sets)), 0, 2, 1) for n, sets in every]
    for limit in (1000.0, 60.0):
        for what, how, kept, late, out_then in cases:
            # (a read that waits for the lock for good ends the test, with every thread's stack)
            faulthandler.dump_traceback_later(90, exit=True)
            end = helpers() if kept else lambda: None
            try:
                for _ in range(50):
                    asking(limit)
                    reset(nap=100)
                    del inside[:], codes[:]
                    gc.collect()
                    threads = threads_now()
                    outs = Out()
                    ref = weakref.ref(outs)
                    if 'monitoring' in what:
                        e, tool, code = sys.monitoring.events.PY_START, 3, (lend if 'lend' in what else wr._Idle.put_back).__code__
                        sys.monitoring.use_tool_id(tool, 'test')
                        sys.monitoring.register_callback(tool, e, lambda *a: waits_for(lock))
                        sys.monitoring.set_local_events(tool, code, e)
                    with lock:
                        since = time.monotonic()
                        out, box, holder, error, asked = read(out=outs, **how)
                        took = 1000 * (time.monotonic() - since)
                        now = as_before(), len(out_now) + number('taken') - number('givenBack')
                        never = asking(limit, False)
                        # (the next ones: as with nobody to ask)
                        many = [read(**how) for _ in range(100 if limit < 1000 else 3)]
                        fine = all([e is None and o.right() and not b and a[0] == 0 for o, b, h, e, a in many])
                        still_ = as_before(), len(inside)
                    del out, box, outs, many
                    # (the output too: threads was one too many if one of before was just ending)
                    back_then = within(10, lambda: threads_now() <= threads and not out_now and number('taken') == number('givenBack') and ref() is None)
                    if 'monitoring' in what:
                        sys.monitoring.set_local_events(tool, code, 0)
                        sys.monitoring.free_tool_id(tool)
                    if 'for all threads' in what:
                        for n, sets in every:
                            sets(None)
                    if codes[-1:] != [-1] or inside:
                        break
                    # (another thread was not at rest: nothing was taken)
                    if kept:
                        learn()
            finally:
                end()
                faulthandler.cancel_dump_traceback_later()
            check(f'W19 {what}, limit {limit:.0f} ms', error is None and holder and limit <= took < limit + 700 and asked[1] == ENDING and asked[0] == (NOTHING if late == 1 else USED) and
                  asked[6:] == (None, False, False, False, late) and now[0] and out_then in (None, now[1]) and never and fine and still_ == (True, 1) and back_then and as_before() and ref() is None and
                  not wr._kept_after_lost_work, (repr(error), took, asked, now, never, fine, still_, back_then, as_before(), ref(), codes, inside))
    asking()
    reset()
    out, box, holder, error, asked = read()
    check('W19 allowed again: the next read borrows', error is None and clean(box) and asked[0] == USED, asked)
    # (slow, but not that slow)
    reset()
    out, box, holder, error, asked = read(lambda *a: (nap(0.5), lend(*a))[1], lambda *a: (nap(0.5), wr._idle_back(*a))[1])
    check('W19 half a second in each: waited for', error is None and clean(box) and asked[0] == USED and asked[10] == 0 and not asking(), asked)
    for how in ('lend', 'back', 'keeper', 'late'):
        try:
            # (but a free-threaded Python's own word that this module turns the GIL on)
            run = subprocess.run([sys.executable, '-W', 'ignore:The global interpreter lock:RuntimeWarning', os.path.abspath(__file__), 'behind', how], env=dict(os.environ, TMPDIR=tmp.name), capture_output=True, text=True, timeout=30)
            got = run.returncode, run.stdout, run.stderr[-600:]
        except subprocess.TimeoutExpired as e:
            got = 'hangs', e.stdout, e.stderr
        check(f'W19 Python ends with a thread left behind in {how}', got == (0, 'right True, late True\n', ''), got)
    for how in ('hook', 'none'):
        run = subprocess.run([sys.executable, os.path.abspath(__file__), 'audited', how], capture_output=True, text=True, timeout=60)
        check(f'W19 an audit hook, {how}', (run.returncode, run.stdout) == (0, f"{how}: asked {how == 'none'}, right True\n"), (run.returncode, run.stdout, run.stderr[-900:]))
    behind_the_gil()
    answers_against_limit()


def behind_the_gil():
    # Another thread keeps the GIL as the block comes back, for longer than the limit: the library's thread gets it only once it was left behind, now before the reading thread, now after it. What it
    # still does ends the hold on collection that it takes
    lates, wrong = 0, []
    for _ in range(20):
        lent_ = threading.Event()

        def holds():
            lent_.wait(10)
            nap(0.01)
            ctypes.PyDLL(None).usleep(300000)

        def lends(box, *need):
            got = lend(box, *need)
            lent_.set()
            return got
        t = threading.Thread(target=holds, daemon=True)
        t.start()
        asking(60.0)
        reset(nap=60000)
        out, box, holder, error, asked = read(lends)
        lates += asked[10] == 2
        t.join()
        over = within(10, lambda: not out_now and number('taken') == number('givenBack') and as_before())
        if error or not out.right() or not over:
            wrong.append((repr(error), asked, gc.get_threshold(), len(out_now)))
            if len(wrong) == 3:
                break
    check('W19 the GIL is kept as the block comes back, for longer than the limit', lates >= 10 and not wrong, (lates, len(wrong), wrong[:3]))
    asking()


def answers_against_limit():
    # The answer against the limit, many times, both held up at every step around it: one of the two holds, never both, and every block comes back once
    import random
    rnd, end = random.Random(5), helpers()
    count_, wrong = collections.Counter(), []
    pause = [0, 0, 0, 0]

    def held_up(i, f):
        return lambda *a: (nap(pause[i]) if pause[i] else None, f(*a))[1]

    def slowly(box, *need):
        nap(pause[0])
        got = lend(box, *need)
        nap(pause[1])
        return got

    def gives(box, state, reason):
        nap(pause[2])
        wr._idle_back(box, state, reason)
        nap(pause[3])
    take_ = functools.partial(kept_gil.poolTake, 1 << 40)
    ways = {'alone': (slowly, gives), 'plan': (beside(first=lambda: nap(pause[0]), last=lambda: nap(pause[3])), wr._idle_back),
            # (a function in Python as the block is out: the GIL is let go, so that both sides move)
            'keeper': (beside(first=lambda: nap(pause[0]), take=held_up(1, take_), giver=lambda a: held_up(2, FREES[a]), last=lambda: nap(pause[3])), wr._idle_back)}
    threads = threads_now()
    try:
        for i in range(MANY * 50):
            name = rnd.choice(list(ways))
            pause[:] = [0, 0, 0, 0]
            pause[rnd.randrange(4)] = rnd.uniform(0.0575, 0.0625)
            asking(0.05)
            reset(nap=rnd.choice((1, 50, 200)))
            out, box, holder, error, asked = read(*ways[name])
            late = asked[10]
            count_[name, late or asked[0]] += 1
            never = asking(1000.0, False)
            back_ = within(5, lambda: threads_now() <= threads and not out_now and number('taken') == number('givenBack'))
            if (error or not out.right() or not back_ or never != bool(late) or late and (asked[1] != ENDING or asked[0] != (NOTHING if late == 1 else USED)) or
                    not late and (box or asked[0] == USED and asked[1] != 0) or not within(5, as_before)):
                wrong.append((i, name, repr(error), asked, never, back_, as_before(), box))
                if len(wrong) == 5:
                    break
    finally:
        end()
        asking()
    # (which of them a machine reaches depends on it: some on both sides of each way that waits in Python)
    lates = {name: sum(n for (w, late), n in count_.items() if w == name and late in (1, 2)) for name in ways}
    check(f'W19 the answer against the limit, {dict(count_)}', not wrong, (len(wrong), wrong[:3]))
    print(f'     (left behind {lates})')


def behind_read(where):
    # Python ends while a thread that was left behind still waits: for a lock that is never let go, or, late, for one that is as the last finalizers run
    lock, out = threading.RLock(), Out()
    out.right()
    wr.pybind11_gpu_asking(100.0, True)

    def asks(box, *need):
        waits_for(lock)
        return lend(box, *need)

    def gives(box, state, reason):
        waits_for(lock)
        return wr._idle_back(box, state, reason)
    reset(nap=100)
    lock.acquire()
    if where == 'keeper':
        ready, go = threading.Event(), threading.Event()
        threading.Thread(target=go.wait, daemon=True).start()
        for _ in range(50):
            wr.pybind11_gpu_asking(100.0, True)
            out, box, holder, error, asked = read(beside(first=functools.partial(waits_for, lock)))
            if asked[10]:
                break
    else:
        out, box, holder, error, asked = read(*(asks,) if where != 'back' else (lend, gives), out=out)
    os.write(1, f'right {error is None and out.right()}, late {bool(asked[10])}\n'.encode())
    if where == 'late':
        class Last:
            def __del__(self, release=lock.release, sleep=time.sleep):
                release()
                sleep(0.05)
        sys.last_of_all = Last()


@functools.lru_cache(None)
def two_modules():
    # This module and a second one of the same file, as another library's with lender.h in it: (the binding's functions of each), once in a process. pybind11 lets a type be registered once, so the second
    # one gets a register of its own
    import importlib.machinery
    import importlib.util
    first = sys.modules[wr.pybind11_read_zarr_gpu.__module__] if hasattr(wr.pybind11_read_zarr_gpu, '__module__') else None
    file = (first or sys.modules['cppzarr.cppzarr']).__file__
    copy = os.path.join(tmp.name, 'other_' + os.path.basename(file))
    shutil.copy(file, copy)
    state = ctypes.pythonapi.PyInterpreterState_GetDict
    state.restype, state.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    ctypes.pythonapi.PyInterpreterState_Get.restype = ctypes.c_void_p
    # (its dict without a reference of our own: as py_object ctypes would take it for ours, and drop it)
    places, kept = [vars(builtins), ctypes.cast(state(ctypes.pythonapi.PyInterpreterState_Get()), ctypes.py_object).value], []
    for d in places:
        kept.append({k: d.pop(k) for k in [k for k in d if isinstance(k, str) and k.startswith('__pybind11_internals')]})
    try:
        loader = importlib.machinery.ExtensionFileLoader('other.cppzarr', copy)
        other = importlib.util.module_from_spec(importlib.util.spec_from_loader('other.cppzarr', loader))
        loader.exec_module(other)
    finally:
        for d, k in zip(places, kept):
            d.update(k)
    assert other.pybind11_read_zarr_gpu is not wr.pybind11_read_zarr_gpu
    return wr, other


def read_by(m, lend, back, out=None):
    # (as read, by that module)
    out, box, holder = out or Out(), [], []
    m.pybind11_read_zarr_gpu([(PATH, [0, 0, 0], [8, 8, 8], out.at, '|u1', [8, 8, 8])], 'C', 1, 0, -1, 0, 0, holder, [out], wr._kept_after_lost_work, lender=(lend, back), box=box)
    return out, box, holder[2][6]


def two_reads(where, turned):
    # Two threads read, one by each module. The first one's question ends first, and gives the threshold back under the second one's: a collection then runs a finalizer of the program's there,
    # which waits for the lock that the second reading thread holds
    modules = two_modules()
    first, second = modules[::-1] if turned == 'turned' else modules
    lock, held, asks, inside_, went = threading.RLock(), threading.Event(), threading.Event(), threading.Event(), {}
    reader = []

    class Waits:
        def __init__(self):
            self.me = self

        def __del__(self):
            if threading.get_ident() not in reader:
                went.setdefault('waited', threading.get_ident())
                with lock:
                    pass

    def until(done):
        for _ in range(4000):
            if done():
                return
            nap(0.0005)
        raise RuntimeError('waited in vain')

    def collected():
        # (the program's garbage, and new objects until a collection starts)
        inside_.set()
        until(lambda: gc.get_threshold()[0])
        Waits()
        for _ in range(50):
            [[] for _ in range(20000)]
            if 'waited' in went:
                break

    def lend1(box, *need):
        asks.set()
        until(inside_.is_set)
        return lend(box, *need)

    def block(box, *need):
        need[-1](None)
        return 1, ((take(box, 2 << 40).ptr, need[4][0][0]),)

    def lend2(box, *need):
        got = block(box, *need)
        if where == 'lend':
            collected()
        went['lend'] = threading.get_ident()
        return got

    def back2(box, state, reason):
        if where == 'back':
            collected()
        return wr._idle_back(box, state, reason)

    def one():
        went['one'] = read_by(first, lend1, wr._idle_back)

    def two():
        reader.append(threading.get_ident())
        with lock:
            until(asks.is_set)
            since = time.monotonic()
            got = read_by(second, lend2, back2)
            went['two'], went['took'] = got, time.monotonic() - since
            went['later'] = [read_by(second, block, wr._idle_back)[2][0] for _ in range(20)]
    reset(nap=100)
    gc.collect()
    before = gc.get_threshold()
    threads = [threading.Thread(target=f, daemon=True) for f in (one, two)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert 'two' in went and 'one' in went, went
    (o1, b1, a1), (o2, b2, a2) = went['one'], went['two']
    clean_ = within(10, lambda: not out_now and gc.get_threshold() == before and gc.isenabled())
    # (the first module still borrows, the second one does not)
    again = read_by(first, block, wr._idle_back)
    print(f"{went['took']:.3f} s", file=sys.stderr)
    print(f"collected there {went.get('waited') not in (None, *(t.ident for t in threads))}, took about a second {1 <= went['took'] < 1.7}, right {o1.right() and o2.right() and again[0].right()}, "
          f"states {a1[0], a1[10], a2[0], a2[10]}, later {set(went['later'])}, {again[2][0]}, all given back {clean_ and not b1 and not again[1] and not wr._kept_after_lost_work}")


def two_random(n):
    # Two or three questions at once, by either module, begun and ended in any order: at the end of each round gc's threshold is what it was
    import random
    modules, rnd, wrong, together = two_modules(), random.Random(9), [], 0
    reset(nap=1)
    before = gc.get_threshold()
    for i in range(n):
        naps, count_, most = [[rnd.choice((0, 0, 1e-5, 1e-4, 3e-4)) for _ in range(4)] + [rnd.choice(modules)] for _ in range(rnd.choice((2, 3)))], [0], [0]

        def one(k, a, b, c, d, m):
            def lends(box, *need):
                need[-1](None)
                count_[0] += 1
                most[0] = max(most[0], count_[0])
                nap(b)
                return 1, ((take(box, (3 + k) << 40).ptr, need[4][0][0]),)

            def backs(box, state, reason):
                nap(c)
                wr._idle_back(box, state, reason)
                count_[0] -= 1
                nap(d)
            nap(a)
            out, box, asked = read_by(m, lends, backs)
            if asked[0] != USED or box or not out.right():
                wrong.append((i, k, asked))
        ts = [threading.Thread(target=one, args=(k, *x), daemon=True) for k, x in enumerate(naps)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(20)
        together += most[0] > 1
        if gc.get_threshold() != before or not gc.isenabled() or out_now:
            wrong.append((i, gc.get_threshold(), len(out_now)))
            break
    print(f'wrong {wrong[:3]}, some together {together > n // 20}')


def test_w21():
    for where in ('lend', 'back'):
        for turned in ('as they are', 'turned'):
            run = subprocess.run([sys.executable, os.path.abspath(__file__), 'two', where, turned], capture_output=True, text=True, timeout=120)
            want = (f"collected there True, took about a second True, right True, states ({USED}, 0, {NOTHING if where == 'lend' else USED}, {1 if where == 'lend' else 2}), "
                    f"later {{0}}, {USED}, all given back True\n")
            check(f'W21 the other module ends the hold on collection, {where}, {turned}', (run.returncode, run.stdout) == (0, want), (run.returncode, run.stdout, run.stderr[-900:]))
    run = subprocess.run([sys.executable, os.path.abspath(__file__), 'random', str(MANY * 50)], capture_output=True, text=True, timeout=300)
    check('W21 questions of both modules in any order', (run.returncode, run.stdout) == (0, 'wrong [], some together True\n'), (run.returncode, run.stdout, run.stderr[-900:]))


def audited_read(how):
    if how == 'hook':
        sys.addaudithook(lambda *a: None)
    reset()
    ok, asks = True, []
    for _ in range(3):
        out, box, holder, error, asked = read()
        ok, asks = ok and error is None and out.right() and not box, asks + [asked[0] == USED]
    assert len(set(asks)) == 1 and wr.pybind11_gpu_audited() is (how == 'hook')
    print(f'{how}: asked {asks[0]}, right {ok}')


def test_w24():
    # What the others do for a read is measured from one reading of their clocks to the next: at each question, and at the end of each other read of its size while such
    # reads are short of memory. (Their own clocks: how busy the machine is changes next to nothing. zeroMs less what the lender is told is what they do for a read, in ms)
    stills, NO_ROOM, OTHERS_RUN = [], 4, 13

    def note(box, *need):
        stills.append(round(1000 - need[-2], 1))
        return -1

    def clocks(ahead=0.0):
        return wr.pybind11_gpu_clocks(ahead)

    def one(kind, side=8, **k):
        # A read that asks, that has room, or that is put off; and how often it read the clocks
        reset(**{**dict(zeroMs=1000.0, firstMs=-1e9, nap=1), **({'room': 1} if kind == 'room' else {'putOff': kind} if kind != 'asks' else {}), **k})
        was = clocks()
        read(note, side=side)
        return clocks() - was

    def forget():
        # (as if none had asked: what is known is that the others do nothing)
        for _ in range(22):
            one('asks')
        del stills[:]

    def busy(ms):
        end = time.thread_time() + ms / 1000
        while time.thread_time() < end:
            pass

    def works(ms):
        t = threading.Thread(target=busy, args=(ms,), daemon=True)
        t.start()
        t.join()
    e = threading.Event()
    waits = threading.Thread(target=e.wait, daemon=True)
    waits.start()
    forget()
    # The clocks are read while reads are short, and never else
    clocks(6000.0)
    check('W24 reads with room read no clocks', sum(one('room') for _ in range(1000)) == 0)
    got = [one('asks')] + [one('room') for _ in range(20)] + [one(NO_ROOM), one('room'), one(OTHERS_RUN), one('room')]
    check('W24 the clocks once for each read while reads are short', got == [1] * 25, got)
    check('W24 none for reads of another size', [one('room', 2) for _ in range(5)] == [0] * 5)
    # (with CPPZARR_GPU_LEND=1 as with nothing set. With 0 _read_gpu passes no lender: none, though reads are short)
    environ, off, on, told = os.environ.get('CPPZARR_GPU_LEND'), wr._lend_off, wr._idle_on, wr._idle_told
    got = []
    for value in ('0', None, '1'):
        clocks(6000.0)
        one('asks')
        os.environ.pop('CPPZARR_GPU_LEND', None)
        if value:
            os.environ['CPPZARR_GPU_LEND'] = value
        wr._lend_env()
        how = dict(lender=False) if value == '0' and not wr._idle_on else dict(more=(0, int(value or 0)))
        for kind in ({}, {'room': 1}, {'putOff': NO_ROOM}):
            reset(zeroMs=1000.0, firstMs=-1e9, nap=1, **kind)
            was = clocks()
            read(note, **how)
            got.append(clocks() - was)
    wr._lend_off, wr._idle_on, wr._idle_told = off, on, told
    os.environ.pop('CPPZARR_GPU_LEND')
    if environ is not None:
        os.environ['CPPZARR_GPU_LEND'] = environ
    check('W24 with CPPZARR_GPU_LEND=0, not set, 1: a read that is short, has room, is put off', got == [0] * 3 + [1] * 6, got)
    for name, putOff in (('in vain', NO_ROOM), ('for the threads', OTHERS_RUN)):
        one('asks')
        clocks(4000.0)
        a = one('room'), one(putOff)
        clocks(4000.0)
        b = one('room')
        clocks(1100.0)
        got = a, b, [one('room') for _ in range(20)], one(putOff)
        check(f'W24 for 5 s after the last that was short, {name}', got == ((1, 1), 1, [0] * 20, 0), got)
    one('asks')
    check('W24 and again from the next question on', one('room') == 1)
    # A thread that does 20 ms of work for each read, one read of three or of ten asks: 20 ms, not what it does for all of them
    for name, other in (('have room', 'room'), ('are put off, in vain', NO_ROOM), ('are put off, for the threads', OTHERS_RUN)):
        for every in (3, 10):
            forget()
            for i in range(4 * every + 1):
                one(other if i % every else 'asks')
                works(20)
            check(f'W24 one read of {every} asks, the others {name}', len(stills) == 5 and 18 < stills[-1] < 35 and max(stills) < 35, stills)
    # Work before each 15th read alone: still there at every question
    forget()
    for i in range(61):
        if not i % 15:
            works(20)
        one(OTHERS_RUN if i % 3 else 'asks')
    check('W24 work before each 15th read counts for all of them', len(stills) == 21 and min(stills) > 18, stills)
    # A large read that asks and twenty small ones with room: what is done for the large one is not shared out
    forget()
    for _ in range(6):
        works(20)
        one('asks')
        for _ in range(20):
            one('room', 2)
    check('W24 small reads between large ones', len(stills) == 6 and min(stills) > 18, stills)
    # Work during a read alone, none between two: the question after a read that was put off finds it, its own interval being short
    forget()
    for _ in range(3):
        t = threading.Thread(target=burn, args=(0.02,), daemon=True)
        t.start()
        one(OTHERS_RUN, beforeMs=60.0)
        t.join()
        one('asks')
    check('W24 work as another read runs', len(stills) == 3 and min(stills) > 18, stills)
    # Threads that begin and end between two reads (joined before it), and such as end between a read's beginning and its end
    def later(over):
        nap(0.008)
        burn(0.002)
        over.append(time.perf_counter())
    for name, during in (('begin and end between two reads', False), ('end as a read runs', True)):
        forget()
        inside = 0
        for _ in range(20):
            over = []
            ts = [threading.Thread(target=later, args=(over,), daemon=True) if during else threading.Thread(target=burn, args=(0.002,), daemon=True) for _ in range(5)]
            for t in ts:
                t.start()
            if not during:
                for t in ts:
                    t.join()
            begun = time.perf_counter()
            one(OTHERS_RUN, beforeMs=30.0)
            until = time.perf_counter()
            for t in ts:
                t.join()
            inside += sum(begun < x < until for x in over)
        one('asks')
        check(f'W24 threads that {name}', len(stills) == 1 and 8 < stills[0] < 40 and (inside > 50) is during, (stills, inside))
    # Single short reads, one each 6 s, the clock moved on: what was known before stays, and what is done meanwhile counts for no read
    forget()
    for _ in range(21):
        works(5)
        one('room')
    del stills[:]
    # (by a thread that ends, and by one that stays)
    todo, done = queue.Queue(), queue.Queue()

    def stays():
        for ms in iter(todo.get, None):
            busy(ms)
            done.put(ms)
    there = threading.Thread(target=stays, daemon=True)
    there.start()
    for _ in range(5):
        works(60)
        todo.put(60)
        done.get()
        clocks(6000.0)
        for _ in range(3):
            one('room')
        one('asks')
        one('room')
    todo.put(None)
    there.join()
    check('W24 short reads every 6 s: what was known is kept', len(stills) == 5 and all(4 < x < 20 for x in stills), stills)
    # Nothing known yet (a zeroMs that no read before had): not known for the first question; for the next ones, 6 s after each, what the others did in all that time, which is nothing beside a thread that waits
    del stills[:]
    for _ in range(3):
        one('asks', zeroMs=5.0)
        clocks(6000.0)
    check('W24 single short reads beside a thread that waits', len(stills) == 3 and stills[0] == 1000 and max(stills[1:]) < 996, stills)
    e.set()
    waits.join()


def test_w25():
    # Work of threads that begin or end between two reads: a C library's is no reason not to ask, as the others would lose nothing by standing still; any that may be Python's is
    from concurrent.futures import ThreadPoolExecutor
    stills, NO_ROOM, KEY = [], 4, 'gpu_lender_thread_states'
    state = ctypes.pythonapi.PyInterpreterState_GetDict
    state.restype, state.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    ctypes.pythonapi.PyInterpreterState_Get.restype = ctypes.c_void_p
    entries = ctypes.cast(state(ctypes.pythonapi.PyInterpreterState_Get()), ctypes.py_object).value

    def note(box, *need):
        stills.append(round(1000 - need[-2], 1))
        return -1

    def burns(ms):
        end = time.thread_time() + ms / 1000
        while time.thread_time() < end:
            pass

    def one(by=wr, **k):
        reset(zeroMs=1000.0, firstMs=-1e9, nap=1, **k)
        by.pybind11_read_zarr_gpu([(PATH, [0, 0, 0], [8, 8, 8], out_.at, '|u1', [8, 8, 8])], 'C', 1, 0, -1, 0, 0, [], [out_], wr._kept_after_lost_work, lender=(note, wr._idle_back), box=[])

    def after(work, times=6, by=wr, **k):
        # What the others are said to have done for each read that asks, with work() before it. (22 reads before that forget what was)
        for _ in range(22):
            one(by)
        del stills[:]
        for _ in range(times):
            work()
            one(by, **k)
        return list(stills)

    def raw(f, *a):
        # (a thread that threading does not know, and its end: the count goes up as it runs, and down before its state is gone)
        n, runs = _thread._count(), []
        _thread.start_new_thread(lambda: (runs.append(1), f(*a)), ())
        while not runs or _thread._count() > n:
            time.sleep(0.0005)
        time.sleep(0.002)

    def thread(f, *a):
        t = threading.Thread(target=f, args=a, daemon=True)
        t.start()
        t.join()

    def pool():
        with ThreadPoolExecutor(1) as p:
            p.submit(burns, 8).result()

    def enters(f):
        # f on a thread of C's
        code, thread, lib = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p), ctypes.c_ulong(), ctypes.CDLL(None)
        call = code(lambda p: f())
        lib.pthread_create.argtypes, lib.pthread_join.argtypes = [ctypes.c_void_p, ctypes.c_void_p, code, ctypes.c_void_p], [ctypes.c_ulong, ctypes.c_void_p]
        assert lib.pthread_create(ctypes.byref(thread), None, call, None) == 0
        lib.pthread_join(thread, None)
    out_, e = Out(), threading.Event()
    waits = threading.Thread(target=e.wait, daemon=True)
    waits.start()
    turn = library.turnInC
    turn.argtypes = [ctypes.c_int64]
    # (what is counted stays for twenty reads: one figure alone is what asking took that time, which waits for a processor too)
    clean = lambda got, n=6: len(got) == n and min(got[-2:]) < 3
    counted = lambda got, n=6: len(got) == n and min(got) > 7
    got = after(lambda: turn(8))
    check("W25 a C library's thread begins and another one ends before each read", clean(got), got)

    def ended():
        turn(8)
        turn(0)
    got = after(ended)
    check("W25 one that begins and ends", clean(got), got)

    def put_off():
        turn(8)
        one(putOff=NO_ROOM)
    got = after(put_off)
    check('W25 before a read that is put off', clean(got), got)
    for name, work in (('by threading', lambda: thread(burns, 8)), ('by _thread', lambda: raw(burns, 8)), ('a pool for each read', pool), ('of C, which takes the GIL', lambda: enters(lambda: burns(8)))):
        got = after(work)
        check(f'W25 one of Python that begins and ends, {name}: counted', counted(got), got)
        got = after(lambda: (turn(1), work()))
        check(f"W25 one of Python that begins and ends, {name}, beside a C library's: counted", counted(got), got)
    # One that was there at the last read, works, and ends
    for name in ('by threading', 'by _thread'):
        goes, here = threading.Event(), threading.Event()

        def ends():
            here.set()
            goes.wait()
            burns(8)

        def last():
            n = _thread._count()
            goes.set()
            while _thread._count() >= n:
                time.sleep(0.0005)
            time.sleep(0.002)
        for _ in range(22):
            one()
        threading.Thread(target=ends, daemon=True).start() if name == 'by threading' else _thread.start_new_thread(ends, ())
        here.wait()
        one()
        one()
        del stills[:]
        last()
        one()
        check(f'W25 one of Python that was there and ends, {name}: counted', counted(stills, 1), stills)
    # One that begins as a read runs, before it asks: the read's beginning has not seen it
    starts, over = threading.Event(), []

    def later():
        while True:
            starts.wait()
            starts.clear()
            if over:
                return
            time.sleep(0.02)
            _thread.start_new_thread(burns, (8,))
    helper = threading.Thread(target=later, daemon=True)
    helper.start()
    got = after(starts.set, beforeMs=60.0)
    check('W25 one of Python that begins and ends as the read runs: counted', counted(got), got)
    got = after(lambda: (starts.set(), one(putOff=NO_ROOM, beforeMs=60.0)))
    check('W25 the same in a read that is put off: counted', counted(got), got)
    over.append(True)
    starts.set()
    helper.join()
    # Another library with the same header in the process: its threads and ours are told from others by what each has noted
    first, second = two_modules()
    # (its first two reads know of none before them, and where this is measured again its last twenty are those of the time before)
    for _ in range(22):
        one(second)
    got = after(lambda: (turn(8), one(second)))
    check("W25 another library's reads in between", clean(got[::2]) and clean(got[1::2]), got)
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.restype, get.argtypes = ctypes.c_void_p, [ctypes.py_object, ctypes.c_char_p]
    noted = (ctypes.c_uint64 * 2).from_address(get(entries[KEY], KEY.encode()))
    were = [noted[:]]
    for by in (first, second):
        one(by)
        were.append(noted[:])
    check('W25 what both make is noted in the same place: begun, done', all(a == b for a, b in were) and were[0][0] < were[1][0] < were[2][0], were)
    for name, by in (('ours', first), ('theirs', second)):
        got = after(lambda: (turn(8), one(second if by is first else first), raw(burns, 8)), by=by)
        check(f"W25 one of Python that begins and ends beside another library's reads, {name}: counted", len(got) == 12 and min(got[1::2]) > 7, got)
    # Nothing is made, and no frames are looked at, while no read is short of memory
    wr.pybind11_gpu_clocks(6000.0)
    was = noted[:]
    for _ in range(100):
        one(room=1)
    check('W25 reads with room, none short for 5 s: nothing is made', noted[:] == was, (was, noted[:]))
    # The first read after such a break has not looked at the states: a C library's work before it, and before the next one, counts for these two alone at the most
    for _ in range(22):
        one()
    wr.pybind11_gpu_clocks(6000.0)
    del stills[:]
    for _ in range(5):
        turn(8)
        one()
    check("W25 after a break, a C library's work before each read", min(stills[-2:]) < 3, stills)
    # A lender that is asked on the reading thread itself, which has its state already: nothing is made then
    got = after(lambda: (turn(8), one(again=2)))[1:]
    check('W25 asked on the reading thread', len(got) == 17 and min(got[-4::2]) < 3 and min(got[-3::2]) < 3, got)
    got = after(lambda: (one(again=2), raw(burns, 8)))
    check('W25 asked on the reading thread, then one of Python that begins and ends: counted', len(got) == 18 and min(got[2::3]) > 7, got)
    # (a library that notes none, and one that is just making one as ours looks: all counts)

    def silent():
        turn(8)
        now = noted[1]
        one(second)
        noted[0] = noted[1] = now
    got = after(silent)
    check('W25 another library that does not note its own: counted', len(got) == 12 and min(got[1::2]) > 7, got)
    for _ in range(22):
        one()
    turn(8)
    noted[0] += 1
    del stills[:]
    one()
    noted[1] += 1
    check('W25 another library that is making one: counted', counted(stills, 1), stills)
    got = after(lambda: turn(8))
    check('W25 and once it is made', clean(got), got)
    # A thread that is just being started has its state, and threading does not have it yet
    held, run_ = threading.Event(), threading.Thread._bootstrap_inner

    def late(self):
        if self.name == 'late':
            held.wait()
            burns(8)
        return run_(self)
    threading.Thread._bootstrap_inner = late
    try:
        for _ in range(22):
            one()
        t = threading.Thread(target=int, name='late', daemon=True)
        starter = threading.Thread(target=t.start, daemon=True)
        starter.start()
        nap(0.05)
        one()
        one()
        del stills[:]
        held.set()
        starter.join()
        t.join()
        # (the kernel's thread is there a moment longer)
        nap(0.005)
        one()
    finally:
        threading.Thread._bootstrap_inner = run_
    check('W25 one of Python that threading does not know yet, which works and ends: counted', counted(stills, 1), stills)
    # One that has its state and has run nothing yet, as a read begins, shows nowhere but in the count: its work is for the read after that one

    def soon():
        runs.append(1)
        nap(0.06)
        burns(8)
    got, switch = [], sys.getswitchinterval()
    # (also right after a break, as the second read: the first one has not looked)
    for k in range(6):
        for _ in range(22):
            one()
        if k > 2:
            wr.pybind11_gpu_clocks(6000.0)
            one()
        n, runs = _thread._count(), []
        sys.setswitchinterval(5)
        _thread.start_new_thread(soon, ())
        one()
        sys.setswitchinterval(switch)
        while not runs or _thread._count() > n:
            nap(0.001)
        nap(0.005)
        del stills[:]
        one()
        got += stills
    check('W25 one that has only just been started as a read begins, and ends before the next: counted', counted(got, 6), got)
    # A loan's own threads, the keeper's too, are none of Python's: how many of the twenty reads after one count a C library's work that they did not count before it
    def loan():
        reset(zeroMs=1000.0, firstMs=-1e9, nap=1)
        del codes[:]
        read(beside())
        learn()
        return codes[-1:] == [1]
    # (the first ones learn where the waiting thread waits)
    for _ in range(3):
        loan()
    after(lambda: turn(8))
    lent = loan()
    del stills[:]
    for _ in range(20):
        turn(8)
        one()
    # (what is counted stays for the next ones: a figure whose next one is small was a wait for a processor)
    anew = sum(a > 7 and b > 7 for a, b in zip(stills, stills[1:] + stills[-1:]))
    check("W25 after a loan by the keeper none of twenty reads counts a C library's work anew", lent and len(stills) == 20 and anew == 0, (lent, anew, stills))
    # What the lender's own thread used to ask is none of the others' work, also where one of Python's began and ended meanwhile
    dear = []

    def costly(ms):
        def asks(box, *need):
            dear.append(round(1000 - need[-2], 1))
            burns(ms)
            return -1
        reset(zeroMs=1000.0, firstMs=-1e9, nap=1)
        wr.pybind11_read_zarr_gpu([(PATH, [0, 0, 0], [8, 8, 8], out_.at, '|u1', [8, 8, 8])], 'C', 1, 0, -1, 0, 0, [], [out_], wr._kept_after_lost_work, lender=(asks, wr._idle_back), box=[])
    for own, work, least, most in ((20, 0, 19, 27), (20, 15, 33, 45)):
        for _ in range(22):
            one()
        for k in range(8):
            if k:
                raw(burns, work)
            costly(own)
        # (what asking takes comes off in any case: once three of the last five took so long)
        del dear[:3]
        check(f'W25 its own {own} ms, and {work} ms of one of Python: only those counted', least < min(dear) and max(dear) < most, dear)
        del dear[:]
    # In a forked child too, whose parent was making one just then
    noted[0] += 1
    stay = threading.Event()
    inside = [threading.Thread(target=stay.wait, daemon=True) for _ in range(5)]
    [t.start() for t in inside]
    with warnings.catch_warnings():
        # (that there are threads is what this is about)
        warnings.simplefilter('ignore')
        pid = os.fork()
    if not pid:
        ok = False
        try:
            library.forgetC()
            # (its first look finds nothing of the parent's other threads, whose stacks new ones take)
            e = threading.Event()
            for _ in range(5):
                threading.Thread(target=e.wait, daemon=True).start()
            ok = clean(after(lambda: turn(8))) and counted(after(lambda: raw(burns, 8)))
        finally:
            os._exit(0 if ok else 7)
    noted[1] += 1
    stay.set()
    [t.join() for t in inside]
    check('W25 a forked child, whose parent had threads inside functions', os.waitpid(pid, 0)[1] == 0)
    turn(0)
    e.set()
    waits.join()


def daemon_read(ms, *how):
    ready = threading.Event()
    end = helpers()
    for _ in range(100):
        reset(nap=100)
        read(beside())
        learn()
        if codes[-1] == 1:
            break
    if how == ('returns',):
        # (reads that borrow and ones that do not, until one returns while Python ends, which takes a while: the GIL is there no more)
        class Last:
            def __del__(self, nap=time.sleep):
                nap(0.4)
        last = Last()
        last.me = last
        globals()['last'] = last
        del last
        gc.collect()
    reset(**(dict(nap=30000) if how == ('returns',) else dict(nap=20000, stays=1)))

    def reads():
        ready.set()
        while how == ('returns',):
            read(beside())
            read(lambda box, *need: 0)
        # (waits: the keeper is without the GIL as Python ends, and asks for it after that)
        read(beside(first=lambda: time.sleep(0.3)) if how == ('waits',) else beside())
    threading.Thread(target=reads, daemon=True).start()
    ready.wait()
    print(f'lent {codes[-1]}', flush=True)
    time.sleep(ms / 1000)
    # (the helpers are no daemons)
    end()


def ends(what, k):
    # Python ends as a daemon thread reads, at any moment of a loan; or as the program reads in functions of atexit's; or in children forked meanwhile. And the process is there for a while more
    import random
    faulthandler.enable()
    rnd = random.Random(k)
    library.lingers(ctypes.c_int64(150000))
    threading.Thread(target=threading.Event().wait, daemon=True).start()
    # (how many reads were lent memory, whether each of the last ten was, and whether one is under way)
    lent_, last, on = [0], collections.deque(maxlen=10), [False]

    def one():
        reset(nap=2000)
        del codes[:]
        on[0] = True
        out, box, holder, error, asked = read(beside(), lender=what != 'alone')
        on[0] = False
        learn()
        # (alone: with no lender at all, for what Python does by itself)
        lent_[0] += codes == [1] or what == 'alone'
        last.append(codes == [1])
        # (asked[6]: what went wrong in lending)
        if error or box or not out.right() or asked and asked[6]:
            os.write(2, f'{error!r}, {box}, {out.right()}, {asked}\n'.encode())

    def several(name):
        lent_[0] = 0
        for _ in range(6):
            one()
        os.write(1, f'{name} {lent_[0] > 0}\n'.encode())

    def child(leaves):
        t, pid = time.monotonic(), os.fork()
        if not pid:
            del behind_door[:]
            one()
            if leaves:
                sys.exit(4)
            os._exit(4)
        over = 0, 0
        while not over[0] and time.monotonic() < t + 20:
            over = os.waitpid(pid, os.WNOHANG)
            time.sleep(0.002)
        if not over[0]:
            # (it says where it stands, and holds up nobody any more)
            os.write(2, b'a child stood still:\n')
            os.kill(pid, signal.SIGABRT)
            over = os.waitpid(pid, 0)
        os.write(1, f'ends child {over[0] and os.waitstatus_to_exitcode(over[1])}\n'.encode())
        if over[0] and os.waitstatus_to_exitcode(over[1]) != 4:
            os.write(2, f'a child ended with {os.waitstatus_to_exitcode(over[1])}\n'.encode())
        if time.monotonic() > t + 3:
            os.write(2, f'a child took {time.monotonic() - t:.1f} s\n'.encode())

    def reads():
        while True:
            one()
    if what == 'handlers':
        several('at first')
        atexit.register(several, 'before')
        behind_door.append(lambda: several('behind'))
    else:
        threading.Thread(target=reads, daemon=True).start()
        t = time.monotonic()
        while lent_[0] < 4 and time.monotonic() < t + 10:
            time.sleep(0.004)
        os.write(1, f'lent {lent_[0] >= 4}\n'.encode())
        # (it goes on reading behind the door for that long, or Python is gone at once: one still on its way to the GIL then crashes)
        if k % 2:
            behind_door.append(lambda: time.sleep(0.05))
        if what == 'forks':
            behind_door.append(lambda: child(False))
            for i in range(4):
                time.sleep(rnd.uniform(0.001, 0.02))
                child(i % 2)
        time.sleep(rnd.uniform(0.002, 0.03))
    # (first of all that Python does as it ends, but for its threads)
    atexit.register(lambda: os.write(1, f'ends at {time.time():.3f} {sum(last)} {on[0]:d}\n'.encode()))
    if k % 3 == 1:
        sys.exit(3)
    if k % 3 == 2:
        raise ValueError('mine')


def state(what):
    # The first question of a process, whose thread is on its way to the GIL. fork: a child that is forked as its state is just made, without that thread, ends as a program does. fork in the lock: also
    # where the thread has Python's lock over the states just then, which no fork comes in between; traced: with tracemalloc on. no memory: there is none for the state, and the read goes on by itself.
    # And the next read borrows
    if what in ('end', 'end before', 'end between', 'late'):
        return state_at_end(what)
    if what == 'again':
        return state_again()
    if what == 'one':
        reset(nap=2000)
        read(lend)
        print(f'asked {seen.asked}, lent {len(lent)}', flush=True)
        return
    maker = ctypes.PyDLL(os.environ['STATE_LIBRARY'])
    in_lock = what.startswith('fork in the lock')
    if what.endswith('traced'):
        import tracemalloc
        tracemalloc.start()
    maker.nextState(ctypes.c_int64(6 if in_lock else 1 + (what != 'fork')))
    got, child = [], None

    def one():
        out, box, holder, error, asked = read(lend)
        got.append(error is None and out.right() and not box)
    reset(nap=2000)
    t = threading.Thread(target=one)
    t.start()
    waits_state(maker)
    if what.startswith('fork'):
        pid = os.fork()
        if not pid:
            sys.exit(4 + (in_lock and not state_number(maker, 'stateOn').value))
        state_number(maker, 'stateGoes').value = 1
        until, over = time.monotonic() + 10, (0, 0)
        while not over[0] and time.monotonic() < until:
            over = os.waitpid(pid, os.WNOHANG)
            nap(0.005)
        if not over[0]:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        child = os.waitstatus_to_exitcode(over[1]) if over[0] else 'stood still'
        if in_lock:
            child = {4: '4, after it True', 5: '4, after it False'}.get(child, child)
    t.join()
    said = f'held up {state_number(maker, "stateWaits").value}, child {child}, right {got[0]}, asked {seen.asked}, lent {len(lent)}'
    reset(nap=2000)
    one()
    print(f'{said}, then right {got[1]}, lent {len(lent)}\nends at {time.time()}', flush=True)


def state_number(maker, name):
    return ctypes.c_int64.in_dll(maker, name)


def waits_state(maker):
    until = time.monotonic() + 10
    while not state_number(maker, 'stateWaits').value and time.monotonic() < until:
        nap(0.001)


def state_at_end(what):
    # Python ends with that thread held up. end: with its state made, and it goes on once Python is gone, 5 s after that has begun to end. end between: the same just before its state is made. end before: as
    # that is being made, for 7 s. late: the same, until Python is gone, where it isn't to come so far
    go, maker = threading.Event(), ctypes.PyDLL(os.environ['STATE_LIBRARY'])

    def lends(*need, runs=maker.asksRuns):
        runs()
        return 0
    reset(nap=2000)
    got = []

    def one():
        go.wait()
        out, box, holder, error, asked = read(lends)
        got.append(error is None and out.right())
    threading.Thread(target=one, daemon=True).start()
    nap(0.05)
    if what == 'end between':
        maker.nextState(ctypes.c_int64(5))
        # (the first read asks more often than those after it)
        for _ in range(2):
            read(lend)
            reset(nap=2000)
    maker.nextState(ctypes.c_int64({'end': 3, 'end between': 4}.get(what, 1)))
    maker.goesAtEnd()
    if what == 'end before':
        def goes():
            nap(7)
            state_number(maker, 'stateGoes').value = 1
        threading.Thread(target=goes, daemon=True).start()
    go.set()
    while not got and not state_number(maker, 'stateWaits').value:
        nap(0.001)
    print(f'held up {state_number(maker, "stateWaits").value}' + (f', right {got}' if got else ''), flush=True)
    if what != 'late':
        sys.exit(3)


def state_again():
    import states
    looks_, before = [], states.look()

    def lends(*need):
        looks_.extend([states.look(), *states.ensured(), *states.acquired(), states.look()])
        return lend(*need)
    reset(nap=2000)
    out, box, holder, error, asked = read(lends)
    after = states.look()
    print(f'the same state {len({x for s in looks_ for x in s[:2]}) == 1 and looks_[0][0] not in (0, before[0])}, one more of them {[s[2] for s in looks_] == [before[2] + 1] * 6}, counted {sorted({s[3] for s in looks_})}, '
          f'then as many as before {after[2] == before[2]}, counted {after[3]}, right {error is None and out.right()}, lent {len(lent)}', flush=True)


def ends_behind(k):
    # As shipped, with no other thread that reads: the read of the main thread borrows by itself, a C library's thread keeps the GIL for 1.3 s as it gives the block back, it goes on after 1 s, and Python ends
    # at once. The library's thread is still on its way to the GIL then, with the block out or just given back (back: 0 or 1)
    library.lingers(ctypes.c_int64(700000))
    reset(nap=100000)

    def lends(*need):
        library.keepsGil(ctypes.c_int64(150), ctypes.c_int64(1300))
        return lend(*need)
    behind_door.append(lambda: os.write(1, f'shut {wr.pybind11_gpu_ends(True)}\n'.encode()))
    asked = read(lends)[4]
    os.write(1, f'lent {len(lent)}, left {asked[10]}, at {time.time():.3f}\nback {len(given_back)}\n'.encode())
    if not asked[10]:
        # (nobody was left behind, for the C library's thread came late: keepsGil's own, which has no door as the library's threads do. Asking for the GIL after Python's end, as it would now, crashes it,
        # whatever the library does. An end with a thread of the library's left behind never waits here)
        time.sleep(2)
    if k % 3 == 1:
        sys.exit(3)
    if k % 3 == 2:
        raise ValueError('mine')


def last_reads(n):
    # Reads that are short beside n daemon threads in functions of Python's, and one more as Python ends, from a finalizer of a module's variable, once Python has ended those threads there
    out, asks = Out(), []
    out.right()
    threading.stack_size(64 * M)

    def runs(x):
        while True:
            x += 1

    def asked_(box, *need):
        asks.append(1)
        return -1

    class Last:
        def __del__(self, nap=time.sleep):
            nap(0.03)
            asks.clear()
            out_, box, holder, error, asked = read(asked_, out=out)
            os.write(1, f'ending {sys.is_finalizing()}, right {error is None and out.right()}, state {asked and asked[0]}, asked {len(asks)}{error or ""}\n'.encode())
    for _ in range(n):
        threading.Thread(target=runs, args=(0,), daemon=True).start()
    for _ in range(3):
        reset(zeroMs=1000.0, firstMs=-1e9, nap=1)
        read(asked_)
    # (0: asked for in any case, as where borrowing was asked for)
    reset(zeroMs=0.0 if n % 2 else 1000.0, firstMs=-1e9, nap=1)
    last = Last()
    last.me = last
    gc.collect()
    gc.disable()


kept_begins = []


def on_a_stack_of_its_own(t):
    # t run by a thread of the C library's, as one of its own, and ended in it; nobody can read its stack then (left where it is, so that nothing new gets its place)
    libc, size = ctypes.CDLL(None), 16 * M
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long
    libc.mprotect.argtypes = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    libc.pthread_attr_setstack.argtypes = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t
    libc.pthread_join.argtypes = ctypes.c_ulong, ctypes.c_void_p
    # (PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS)
    stack, attr, ident = libc.mmap(None, size, 3, 0x22, -1, 0), ctypes.create_string_buffer(256), ctypes.c_ulong()
    threading._limbo[t] = t
    if getattr(t, '_context', t) is None:
        # (what start() gives it)
        t._context = contextvars.copy_context()
    begins = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda _: t._bootstrap())
    # (for good: that thread is ended inside it)
    kept_begins.append(begins)
    assert not libc.pthread_attr_init(attr) and not libc.pthread_attr_setstack(attr, stack, size)
    assert not libc.pthread_create(ctypes.byref(ident), attr, begins, None)
    assert not libc.pthread_join(ident, None) and not libc.mprotect(stack, size, 0)
    return ident.value


def ended_inside(how, stack=''):
    # A thread that a C library ended inside a function of Python's: what looks for its frames on its stack crashes then
    import resource

    def ends():
        ctypes.CDLL(None).pthread_exit(None)
    # (a stack that no thread gets again: the C library keeps an ended one's, and gives it to a thread that asks for a fourth of its size or more. By default that is the system's limit: 8 MiB as a rule,
    # 16 on some systems)
    usual = resource.getrlimit(resource.RLIMIT_STACK)[0]
    threading.stack_size(0 if stack else max(64 * M, (0 if usual == resource.RLIM_INFINITY else 8 * usual) // 4096 * 4096))
    e = threading.Event()
    waits = threading.Thread(target=e.wait, daemon=True)
    first = stack in ('usual', 'dropped', 'mapped', 'next')
    if first:
        waits.start()
    if stack == 'mapped':
        ident = on_a_stack_of_its_own(threading.Thread(target=ends, daemon=True))
    elif stack == 'raw':
        # (no Thread object)
        _thread.start_new_thread(ends, ())
        ident = 0
    else:
        ended = threading.Thread(target=ends, daemon=True)
        ended.start()
        ident = ended.ident
        del ended
    nap(0.3)
    if stack in ('reused', 'next') and sys.version_info >= (3, 13):
        # (Python joins it only as threading does, which waits for more than its end; before 3.13 it lets it go at its start)
        assert ctypes.CDLL(None).pthread_join(ctypes.c_ulong(ident), None) == 0
    threading.stack_size(0)
    if not first:
        waits.start()
    # (the C library decides which stack is used again)
    assert (waits.ident == ident) == (stack == 'reused')
    if stack == 'dropped':
        del threading._active[ident]
        gc.collect()
    if how == 'python':
        gc.collect()
        print(f'{how}: right True', flush=True)
        os._exit(0)
    right = True
    if how == 'asked':
        # (first a look by the lender's own thread, not its keeper's)
        reset(nap=1)
        own = []
        out, box, holder, error, asked = read(lambda box, *need: (own.append(threading.get_ident()), need[-1](rest.question(need[-3], wr._idle_gone)), -1)[2])
        right = seen.asked == 1 and error is None and out.right() and (stack != 'next' or own == [ident])
    for i in range(30):
        reset(zeroMs=0.0 if how == 'asked' else 1000.0, firstMs=-1e9, nap=1)
        out, box, holder, error, asked = read(beside() if how == 'asked' else lambda box, *need: -1)
        right = right and error is None and out.right() and not box
    e.set()
    waits.join()
    print(f'{how}: right {right}', flush=True)
    os._exit(0)


def collecting(seconds):
    # Reads short of memory beside threads that start and end and garbage whose finalizer lets the GIL go: a collection may start where the threads are looked at
    class Garbage:
        def __init__(self):
            self.me = self

        def __del__(self):
            time.sleep(0)

    def starts():
        while True:
            t = threading.Thread(target=time.sleep, args=(0,), daemon=True)
            t.start()
            t.join()

    def deep(n=3):
        return deep(n - 1) if n else time.sleep(0.0002)

    def works():
        while True:
            deep()

    def counts(box, *need):
        # The threads are counted, as the wrapper has it done, a few new objects before a collection begins: beside a pool of its own whose thread waits, for which a frame object is made the first time
        while gc.get_count()[0] < THRESHOLDS[0] - n % 6:
            keep.append([])
        inside.append(0)
        wr.pybind11_gpu_others(None, need[-3], (), ours, wr._POOL_WAITS)
        ran.append(inside.pop())
        return -1

    def collected(*a):
        if inside:
            inside[-1] += 1
    inside, ran = [], []
    gc.callbacks.append(collected)
    for f in (starts, starts, works):
        threading.Thread(target=f, daemon=True).start()
    from concurrent.futures import ThreadPoolExecutor
    out, right, keep, n = Out(), True, [], 0
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        pool = ThreadPoolExecutor(1)
        pool.submit(int).result()
        ours = tuple([t.ident for t in pool._threads])
        gc.collect(0)
        Garbage()
        # (so many new objects before the next collection begins: in turn at each place of a read's beginning)
        del keep[:]
        while gc.get_count()[0] < THRESHOLDS[0] - n % 40:
            keep.append([])
        reset(zeroMs=1000.0, firstMs=-1e9)
        out_, box, holder, error, asked = read(counts, out=out)
        pool.shutdown()
        right = right and error is None and not box and gc.isenabled()
        n += 1
    print(f'reads {n > 50}, right {right and out.right()}, collected as they are counted {sum(ran)}', flush=True)
    os._exit(0)


def forked_in_c():
    # A child of a fork that Python was not told of, by a C library: Python there has the states of threads that are gone
    deep, end = (lambda n: deep(n - 1) if n else time.sleep(60)), threading.Event()
    for f in (functools.partial(deep, 20), end.wait):
        threading.Thread(target=f, daemon=True).start()
    # (a read that asks first: short of memory, as the child's begin. Once it was lent the block both threads sleep, and the library's have ended: a child that was made while a thread waited for the GIL
    # may stand still at its first change of it)
    until, right = time.monotonic() + 20, False
    while not right and time.monotonic() < until:
        nap(0.01)
        reset(zeroMs=1000.0, firstMs=-1e9, nap=1)
        read(beside())
        right = seen.asked == 1 and len(looks) > 0 and number('taken') == 1
        learn()
    # (with the GIL kept: the child has it too)
    pid = ctypes.PyDLL(None).fork()
    if not pid:
        for how in (0.0, 1000.0) * 10:
            reset(zeroMs=how, firstMs=-1e9, nap=1)
            out, box, holder, error, asked = read(beside())
            right = right and error is None and out.right() and not box and not number('taken')
        os._exit(0 if right and os.getpid() not in looks else 7)
    print(f'child {os.waitpid(pid, 0)[1]}', flush=True)
    os._exit(0)


def others():
    # How many threads the wrapper sees beside this one
    return wr.pybind11_gpu_others(None, threading.get_ident(), (), (), wr._POOL_WAITS)


def refused():
    # As in a container whose filter refuses process_vm_readv
    wr.pybind11_threads_why_not(1)
    reset(nap=1)
    alone = []
    got = [(read(lambda box, *need: alone.append(need[-1](None)) or lend(box, *need))[3], len(given_back) if alone == [True] else alone)]
    # (the wrapper's own question as well: none beside a read alone, also here. And a C library's thread is not among those that Python counts: only the look itself says no beside it)
    seen = [others()]
    library.callsInC(ctypes.c_int64(3), ctypes.c_int64(50))
    nap(0.02)
    read(lambda box, *need: seen.append(need[-1](rest.question(need[-3], wr._idle_gone))) or 0)
    nap(0.3)
    print(seen, end=' ')
    threading.Thread(target=threading.Event().wait, daemon=True).start()
    nap(0.05)
    del codes[:]
    for how in (0.0, 1000.0) * 10:
        reset(zeroMs=how, firstMs=-1e9, nap=1)
        out, box, holder, error, asked = read(beside())
        got.append((error, number('taken') + (not out.right()) + len(box)))
        learn()
    print(got[0], set(got[1:]), len(got), set(codes), 'process_vm_readv' in wr.pybind11_threads_why_not(), end='')
    # (what CPPZARR_GPU_PROFILE's line says)
    print('', wr._Idle.went(types.SimpleNamespace(code=-1), 'PyTorch', [1 << 20])[1], end='')
    # (asked again each time)
    wr.pybind11_threads_why_not(0)
    for _ in range(3):
        reset(nap=1)
        out, box, holder, error, asked = read(beside())
        learn()
    print(', then', error, codes[-1], flush=True)
    os._exit(0)


def no_clocks():
    # As where /proc cannot be read: no file more may be opened
    import resource
    at, was = os.open(os.devnull, os.O_RDONLY), resource.getrlimit(resource.RLIMIT_NOFILE)
    os.close(at)
    hides, limit = threading.Event(), was

    def waits():
        # (once the read has opened its array)
        while True:
            hides.wait()
            hides.clear()
            time.sleep(0.02)
            resource.setrlimit(resource.RLIMIT_NOFILE, limit)
    threading.Thread(target=waits, daemon=True).start()
    nap(0.05)

    def reads():
        got = []
        for _ in range(5):
            reset(nap=1, zeroMs=1000.0, firstMs=1.0, beforeMs=60.0)
            hides.set()
            out, box, holder, error, asked = read(beside())
            resource.setrlimit(resource.RLIMIT_NOFILE, was)
            assert error is None and out.right() and not box, (error, box)
            learn()
            got.append((number('taken'), asked))
        return got
    first = reads()[-1][0] == 1
    wr._idle_told = True
    limit = at, was[1]
    got = reads()
    limit = was
    wr._idle_after(got[-1][1], Out())
    note, = wr._idle_notes
    print(f'lent {first}, then {sum([n for n, _ in got])} {sorted({a[1] for _, a in got})} {note}, then lent {reads()[-1][0] == 1}', flush=True)
    os._exit(0)


def left_read(where, turn):
    # A daemon thread's read is in lend or back for good as Python ends, and has the turn: a finalizer's read of the main thread gets it nevertheless
    ready, out = threading.Event(), Out()
    # (NumPy imports at the first look, which it cannot as Python ends)
    out.right()

    def stays():
        ready.set()
        while True:
            time.sleep(0.05)

    def lends(box, *need):
        if where == 'lend':
            stays()
        return lend(box, *need)

    def gives(box, state, reason):
        if where == 'back':
            stays()
        return wr._idle_back(box, state, reason)

    class Last:
        def __del__(self):
            since = time.monotonic()
            out_, box, holder, error, asked = read(out=out)
            os.write(1, f'ending {sys.is_finalizing()}, right {error is None and out.right()}, waited {time.monotonic() - since > 1.5} {error or ""}\n'.encode())
    reset(nap=100, turn=turn)
    gc.collect()
    gc.disable()
    last = Last()
    last.me = last
    threading.Thread(target=read, args=(lends, gives), daemon=True).start()
    ready.wait()


def as_python_ends():
    # (made before: NumPy imports for an array's address, which it cannot as Python ends)
    outs = {'exit function': Out(), 'finalizer': Out()}

    def last_read(where):
        out, box, holder, error, asked = read(out=outs[where])
        os.write(1, f'{where}: ending {sys.is_finalizing()}, state {asked and asked[0]}, right {error is None and out.right()}, out {len(out_now)}{error or ""}\n'.encode())

    class Last:
        def __del__(self):
            last_read('finalizer')
    reset()
    gc.collect()
    gc.disable()
    last = Last()
    last.me = last
    atexit.register(last_read, 'exit function')


def unlocked_reads(says=False):
    # (a Python without the GIL; says: one with it, whose own word on it is changed for the wrapper) Reads on three threads at once, with the lender that the wrapper gives them: gc's thresholds before and after, here and in forked children
    sys.modules['torch'] = types.SimpleNamespace(__version__='2.5.0', _C=types.SimpleNamespace(_current_autograd_node=lambda: None))
    mem, given = type('Tensor', (), {'__module__': 'torch', 'nbytes': M})(), []
    wr._lend_device, wr._IDLE_OFF_MAIN = lambda mem: 0, True
    if says:
        wr._gil_enabled = lambda: False

    def reads(n):
        for _ in range(n):
            who, out = wr._idle_lender(mem, False), Out()
            given.append(who is not None)
            wr.pybind11_read_zarr_gpu([(PATH, [0, 0, 0], [8, 8, 8], out.at, '|u1', [8, 8, 8])], 'C', 1, 0, -1, 0, 0, [], [out], wr._kept_after_lost_work, **(dict(lender=who, box=[]) if who else {}))

    def round_(n):
        ts = [threading.Thread(target=reads, args=(n,), daemon=True) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return gc.get_threshold() == THRESHOLDS and gc.isenabled()
    plan.count, plan.bytes[0], plan.pieces[0], plan.end = 1, 64 * M, 1, USED
    right, children = {}, []
    for told in (False, True):
        wr._idle_told = told
        right[told] = all([round_(100) for _ in range(5)])
        for _ in range(20):
            pid = os.fork()
            if pid == 0:
                ok = False
                try:
                    ok = round_(30)
                finally:
                    os._exit(0 if ok else 1)
            children.append(os.waitpid(pid, 0)[1])
    print(json.dumps([wr._gil_enabled(), any(given), list(right.values()), sum(map(bool, children)), len(children)]), flush=True)


if sys.argv[1:] == ['end']:
    as_python_ends()
    sys.exit()
if sys.argv[1:2] == ['locked']:
    locked_reads(sys.argv[2], int(sys.argv[3]))
    sys.exit()
if sys.argv[1:2] == ['left']:
    left_read(sys.argv[2], int(sys.argv[3]))
    sys.exit()
if sys.argv[1:2] == ['behind']:
    behind_read(sys.argv[2])
    sys.exit()
if sys.argv[1:2] == ['two']:
    two_reads(sys.argv[2], sys.argv[3])
    sys.exit()
if sys.argv[1:2] == ['random']:
    two_random(int(sys.argv[2]))
    sys.exit()
if sys.argv[1:2] == ['ends']:
    ends(sys.argv[2], int(sys.argv[3]))
    sys.exit()
if sys.argv[1:2] == ['state']:
    state(sys.argv[2])
    sys.exit()
if sys.argv[1:2] == ['ends_behind']:
    ends_behind(int(sys.argv[2]))
    sys.exit()
if sys.argv[1:2] == ['last_reads']:
    last_reads(int(sys.argv[2]))
    sys.exit()
if sys.argv[1:2] == ['ended_inside']:
    ended_inside(*sys.argv[2:])
if sys.argv[1:2] == ['collecting']:
    collecting(float(sys.argv[2]))
if sys.argv[1:2] == ['refused']:
    refused()
if sys.argv[1:2] == ['no_clocks']:
    no_clocks()
if sys.argv[1:2] == ['forked_in_c']:
    forked_in_c()
if sys.argv[1:2] == ['audited']:
    audited_read(sys.argv[2])
    sys.exit()
if sys.argv[1:2] == ['unlocked']:
    unlocked_reads(not sysconfig.get_config_var('Py_GIL_DISABLED'))
    sys.exit(0)
if sys.argv[1:2] == ['held']:
    held_read(sys.argv[2])
    sys.exit()
if sys.argv[1:2] == ['daemon']:
    daemon_read(int(sys.argv[2]), *sys.argv[3:])
    sys.exit()
if sys.argv[1:2] == ['long']:
    long_read(sys.argv[2])
    sys.exit()
def test_w22():
    # Code of the program's in what it handed over, which takes a lock that the reading thread holds: never asked on the library's thread. Outputs of the library's own are lent as before
    lock, asked_ = threading.RLock(), []

    def code(*a):
        if threading.get_ident() != MAIN:
            asked_.append(threading.get_ident())
            with lock:
                pass

    class Mine:
        # (as a read accepts it: the interface, and a size that is code)
        __cuda_array_interface__ = dict(data=(1 << 20, False), typestr='|u1', shape=(1 << 20,), version=3)

        @property
        def nbytes(self):
            code()
            return M

    class Bare:
        __cuda_array_interface__ = Mine.__cuda_array_interface__

    def theirs(self, name):
        code()
        raise AttributeError(name)

    def tensor(n, module='torch'):
        return type('Tensor', (), {'__module__': module, 'nbytes': n})()
    Sub = type('Sub', (type(tensor(M)),), {'__module__': '__main__', 'nbytes': Mine.nbytes})
    was = wr._Idle.take, wr._idle_keep, wr._idle_told
    kept_ = []
    # (the allocator has a piece, and other threads are there: _Idle.take's answer then)
    wr._Idle.take, wr._idle_keep, wr._idle_told = lambda self, *a: (None, None), lambda module, block, which, asked, go: kept_.append(which), True
    go = threading.Event()
    beside_ = threading.Thread(target=go.wait, daemon=True)
    beside_.start()
    try:
        # (a wrapper without that limit, whose library asks for parts of a longer read, has it lent)
        by_bytes = hasattr(wr, '_IDLE_KEPT_BYTES')
        cases = [('one of its own', [tensor(M)], True), ('two', [tensor(M), tensor(M)], True), ('of both libraries', [tensor(M), tensor(M, 'cupy')], True), ('too long', [tensor(M), tensor(64 * M)], not by_bytes),
                 ('the interface alone', [tensor(M), Bare()], False), ('a size that is code', [tensor(M), Mine()], False), ('a class made from the tensor', [tensor(M), Sub()], False)]
        for what, outs, want in cases if getattr(sys, '_is_gil_enabled', lambda: True)() else ():
            for i in range(3):
                asking()
                reset()
                del kept_[:], asked_[:]
                out = Out()
                with lock:
                    since = time.monotonic()
                    out, box, holder, error, asked = read(lambda box, o, *need: wr._idle_lend('torch', box, outs, *need), out=out)
                    took = time.monotonic() - since
                notes = list(wr._idle_notes)
                reason = "an output is of a class of the program's own" if not want and what != 'too long' else 'the read is too long' if not want else None
                check(f'W22 a batch into {what}, read {i}', error is None and out.right() and clean(box) and not asked_ and took < 0.9 and asked[0] == NOTHING and asked[6:] == (None, False, False, False, 0) and
                      bool(kept_) == want and (not notes if want else len(notes) == 1 and reason in notes[0]) and not wr._idle_shut, (repr(error), took, asked, asked_, kept_, notes))
    finally:
        go.set()
        beside_.join()
        wr._Idle.take, wr._idle_keep, wr._idle_told = was
        wr._idle_shut.clear()
        del wr._idle_notes[:]
    # (the allocator that is set, and a signal's handler, may be any object)
    answers_ = []

    def there(f):
        t = threading.Thread(target=lambda: answers_.append(f()), daemon=True)
        with lock:
            t.start()
            t.join(1)
            late = t.is_alive()
        t.join()
        return late, answers_.pop()
    Any = type('Any', (), {'__getattr__': theirs, '__call__': lambda self, *a: None})
    Lies = type('Lies', (), {'__class__': property(lambda self: (code(), int)[1])})
    Pool = type('MemoryPool', (), {'malloc': lambda self, n: None})
    old, before = sys.modules.get('cupy'), signal.getsignal(signal.SIGUSR1)
    try:
        for what, allocator, want in (("the pool's own", Pool().malloc, True), ('a function', lambda n: None, False), ('a function in C', print, False), ('an object', Any(), False),
                                      ("a method of an object's", types.MethodType(print, Lies()), False)):
            del asked_[:]
            sys.modules['cupy'] = types.SimpleNamespace(cuda=types.SimpleNamespace(get_allocator=lambda: allocator, MemoryPool=Pool))
            got = there(lambda: wr._lend_standard_allocator('cupy'))
            check(f'W22 an allocator that is {what}', got == (False, want) and not asked_, (got, asked_))
        for what, handler, want in (('a function', lambda *a: None, True), ('a method', types.MethodType(lambda *a: None, 1), True), ('a function in C', print, False), ('an object with a method in Python', Any(), True),
                                    ('a method that is none of Python\'s', types.MethodType(print, 1), False), ('an object that says it is a number', type('L', (type(Lies()),), {'__call__': print})(), False)):
            del asked_[:]
            signal.signal(signal.SIGUSR1, handler)
            got = there(lambda: wr._threads_at_rest._handlers() is not None)
            check(f'W22 a signal handler that is {what}', got == (False, want) and not asked_, (got, asked_))
    finally:
        signal.signal(signal.SIGUSR1, before)
        sys.modules.pop('cupy', None)
        if old is not None:
            sys.modules['cupy'] = old


def test_w23():
    # (on a Python that has the GIL the wrapper is told that there is none: its own part is the same)
    run = subprocess.run([sys.executable, os.path.abspath(__file__), 'unlocked'], env=dict(os.environ, TMPDIR=tmp.name, **({'PYTHON_GIL': '0'} if sysconfig.get_config_var('Py_GIL_DISABLED') else {})),
                         capture_output=True, text=True, timeout=120)
    got = json.loads(run.stdout.splitlines()[-1]) if run.returncode == 0 and run.stdout else None
    check('W23 a Python told to run without the GIL: no lender, and collection as before, in forked children too', got == [False, False, [True, True], 0, 40] and
          run.stderr.count('without the GIL') == 1, (run.returncode, got, run.stderr[-600:]))


def test_w10():
    # The GIL is there again after every way out: another thread runs within 50 ms, and so does this one. (The last test of all, with nothing run or collected
    # after it: a thread that ends inside a Python function leaves its state behind, whose stack is gone. Up to Python 3.12 what sys._current_frames looks at is there, and a Python without the GIL
    # crashes as it collects)
    ends = helpers()

    def leaves():
        # (as pthread_exit, or a thread that Python ends: the keeper's, with the GIL)
        ctypes.PyDLL(None).pthread_exit(None)

    def raises(*a):
        raise RuntimeError('not today')
    nobody = [functools.partial(kept_gil.poolTake, 1 << 40)]
    try:
        for name, end, k, state in (
                ('Used', USED, {}, USED), ('Unused', UNUSED, {}, UNUSED), ('Again', AGAIN, {}, AGAIN), ('MayRun', MAY_RUN, {}, MAY_RUN),
                ('Nothing: not at rest', USED, dict(table={}), NOTHING), ('Nothing: the allocator refuses', USED, dict(take=functools.partial(int, 'x')), NOTHING),
                ('the plan raises before', USED, dict(first=raises), NOTHING), ('the plan raises after', USED, dict(last=raises), USED),
                ('giving back raises', USED, dict(giver=lambda block: functools.partial(int, 'x')), USED), ('an exception escapes the read', -1, {}, None), ('an exception before the pieces are touched', -1, dict(late=2), 'untouched'),
                ('the keeper ends before the look', USED, dict(first=leaves), NOTHING),
                ('the keeper ends in the request', USED, dict(take=functools.partial(ctypes.PyDLL(None).pthread_exit, None)), NOTHING)):
            late, k = k.get('late', 0), {n: v for n, v in k.items() if n != 'late'}
            for _ in range(3):
                reset(nap=2000, end=end, late=late)
                del codes[:], wr._idle_strange[:]
                free = wr._lend_free
                wr._lend_free = lambda m, held: nobody and kept_gil.poolGive(held)
                try:
                    out, box, holder, error, asked = read(beside(**k))
                finally:
                    wr._lend_free = free
                was, since = sum(ran), time.monotonic()
                while sum(ran) == was and time.monotonic() - since < 1:
                    time.sleep(0.0005)
                took = time.monotonic() - since
                if codes and codes[-1] == -1 and 'table' not in k:
                    continue
                break
            kept = wr._kept_after_lost_work
            fine = (asked is None and type(error) is RuntimeError if state in (None, 'untouched') else error is None and asked[0] == state) and took < 0.05 and not box and gc.isenabled()
            if state in (MAY_RUN, None):
                fine = fine and number('taken') == 1 and number('givenBack') == 0 and any(k_ is out for k_ in kept)
            elif 'keeper' not in name:
                fine = fine and number('taken') == number('givenBack')
            check(f'W10 {name}: the others run again', fine, (repr(error), asked, took, codes, number('taken'), number('givenBack'), len(kept), box, [getattr(c, 'co_name', c) for l in wr._idle_strange for c in l], threading.enumerate()))
    finally:
        ends()


def crowded():
    # Whether three threads that compute get less than three CPUs: how much longer they take than their CPU time, at the worst of five times
    import hashlib
    slowest = 0

    def compute(into):
        w, c = time.monotonic(), time.thread_time()
        while time.thread_time() - c < 0.05:
            hashlib.pbkdf2_hmac('sha256', b'x', b'y', 5000)
        into.append((time.monotonic() - w) / (time.thread_time() - c))
    for _ in range(5):
        into = []
        ts = [threading.Thread(target=compute, args=(into,), daemon=True) for _ in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        slowest = max(slowest, *into)
    return slowest


took, unjudged, repeated = [], [], []
for test in [f for n, f in list(globals().items()) if n.startswith('test_')]:
    if not only or test.__name__[5:].upper() in only:
        since = time.monotonic()
        # (these compare times of a few ms, of threads that have to run at the same time: what fails is measured again, up to twice (not with CPPZARR_TEST_TIMES=1). Where the machine then has no three CPUs for
        # them the times say nothing, and are only printed, unless CPPZARR_TEST_TIMES=1. The last lines name such a test: it did not pass, and with
        # CPPZARR_TEST_JUDGE_ALL=1 the exit code says so. They name one that passed only when it was measured again (AGAIN), too: what its first try had learnt was
        # there then, so a fault can hide in it)
        tries = 0
        for again in range(2 if test in (test_w13, test_w16, test_w24, test_w25, test_w27) and os.environ.get('CPPZARR_TEST_TIMES') != '1' else 0, -1, -1):
            before = count[0], len(failed)
            # (what a test leaves behind is not collected in the next one's threads)
            gc.collect()
            reset()
            test()
            if len(failed) == before[1]:
                if tries:
                    repeated.append(test.__name__[5:].upper())
                break
            tries += 1
            if not again:
                if test in (test_w13, test_w16, test_w24, test_w25, test_w27) and os.environ.get('CPPZARR_TEST_TIMES') != '1' and crowded() > 1.2:
                    print(f'     (not judged, {len(failed) - before[1]} failed: the machine is busy, or has fewer than three CPUs for this process)')
                    # (neither passed nor failed)
                    count[0] -= len(failed) - before[1]
                    del failed[before[1]:]
                    unjudged.append(test.__name__[5:].upper())
                break
            print('     (measured again)')
            count[0] = before[0]
            del failed[before[1]:]
            nap(1)
        took.append(f'{test.__name__[5:].upper()} {time.monotonic() - since:.0f}')
reset()
print('seconds:', ', '.join(took))
open_ = ''.join(f', {len(names)} {word}: {" ".join(names)}' for word, names in (('NOT JUDGED', unjudged), ('AGAIN', repeated)) if names)
print(f'{count[0]} checks, {len(failed)} failed{open_}')
nothing = not count[0] and not unjudged
print('cppzarr lender tests ' + ('FAILED: ' + json.dumps(failed) if failed else 'NOT RUN: no such test, or none for this Python' if nothing else 'PASSED') + open_)
sys.stdout.flush()
sys.exit(2 if nothing else bool(failed or unjudged and os.environ.get('CPPZARR_TEST_JUDGE_ALL') == '1'))
