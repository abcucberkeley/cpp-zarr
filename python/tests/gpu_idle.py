"""Reads that borrow idle memory while CPPZARR_GPU_LEND is not set (_idle_lend in cppzarrwrappers.py), without a GPU: PyTorch,
CuPy and the binding are stand-ins, the first two with a model of their allocators over a device of a few GiB. Run by
test_python.py, or by hand: PYTHONPATH=python python python/tests/gpu_idle.py [programs]. With a GPU, the random programs of 3
run on the real allocators: ... gpu_idle.py real torch|cupy [programs], for PyTorch also with
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True. Its last line is FAIL by design for a count too small for a tenth of the programs
to borrow, and for `real cupy` by itself: CuPy's pool picks among free blocks of one size by where Python's objects lie, so a few
programs have a request refused in one process and not in the other whatever the reads do. Compare those with 0 against 0.
The checks without a GPU:
 1 a read with room: one call of the binding, and neither allocator is asked anything
 2 a short read borrows the whole need, or what the largest idle piece holds: nothing new from the device, no cache emptied,
   and what PyTorch holds is afterwards what it was, piece for piece; the same for CuPy's pool
 3 random programs, whose requests include sizes that repeat, with PyTorch and with CuPy, a quarter of them short from their first
   read: none has a request refused that CPPZARR_GPU_LEND=0 serves, nor finds other memory free at any step until a request of its
   goes otherwise
 4 what forbids borrowing: whatever could run the program's code meanwhile (_idle_alone: other threads, shown or not, a call from
   one, backward(), Qt, trace functions, signal handlers), a memory history, settings, captures, allocators, pools and hooks of the
   program's, a small piece; and what does not
 5 a block that is not from an idle piece: given back, borrowing ends on that GPU, said once; a plain "no" says nothing; memory of
   another stream that has come back beside the piece meanwhile changes nothing
 6 a read with room runs nothing of the rule
 7 after an error that says work may still run the block is kept until the library says that work ended; after an interrupt or
   another error it is back, though the program keeps the exception; no garbage collection and no line on stderr while it is out,
   and collections as the program has them otherwise. An interrupt at any moment leaves no block out, collections on and the
   capture mode as it was
 8 CPPZARR_GPU_LEND=0, and any other value but 1, borrows nothing
 9 a read keeps no reference to its output
10 as Python ends, in processes of their own (gpu_idle.py end ...): a read in an exit function borrows as before; one in a finalizer
   that Python's last garbage collection runs, when other threads no longer go on, borrows nothing, and with CPPZARR_GPU_LEND=1
   waits for no other thread's call; every such process ends by itself, with exit code 0
15, 16 CuPy's current stream on every device, and its current device, are after a call what they were, however the program chose them: a
   short read, borrowing or not, a new array made on a stream given (gpu=True, stream=), an allocator that fails, Ctrl+C at every
   step. CuPy's stand-in keeps them as CuPy's source does
17 what the program's own arrays left in CuPy's pool is borrowed at every read, for as long as the device is short, also after a refusal
20 after a call on another GPU that timed out nothing is borrowed until its work has ended and one more call has run there
21 an error that says both that memory was short and that work may still run: the block is kept
22 a library call whose outcome is not known, and Ctrl+C at any step after it: the output is kept once for that call
L an interrupt and an error at each line of the question and of the give-back, on the library's thread, which imports and prints nothing
K an allocator whose functions are not as known: off for the process, with one warning; one short of memory: neither
B batches: one question a library call, of the allocator of the call's own first output
W4 a forked child, W6 which stream and GPU the block is asked for, W8 CPPZARR_GPU_LEND=1: a read lent nothing before its call asks in the middle
In 2 to 9 the PyTorch model also has idle memory of another stream, GPU and pool, and memory still in use by one, all larger than
what the reads may borrow."""
import _thread
import atexit
import bisect
import collections
import contextlib
import ctypes
import dis
import functools
import gc
import io
import itertools
import math
import operator
import os
import random
import shutil
import signal
import subprocess
import sys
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
K, M = 1024, 1024 * 1024


def program(seed, place, value):
    # One random program in place (Real or Model), with CPPZARR_GPU_LEND value: its requests refused, by number, how many of its
    # reads borrowed, and how many failed
    g = random.Random(seed)
    cap = g.choice((600, 1000, 1500, 3000)) * M
    place.start(cap, g.randrange(5), value)
    sizes = [int(g.uniform(0.2, 200) * M) for _ in range(g.choice((3, 6, 40)))]
    if g.random() < 0.5:
        # (a few sizes in whole pages, as equal layers and batches have)
        sizes = [g.choice((20, 32, 32, 64, 128, 256)) * M for _ in range(4)]
    if seed % 4 == 2:
        # (all but 0 to 16 MiB of the memory left idle by the allocator)
        place.free(next(p for p in (place.malloc(cap - t * M) for t in range(seed // 4 % 17, 99)) if p is not None))
    # (the program's first requests come before its first read, as a model's do)
    empties, held, refused, lent, failed, start = g.choice((0, 0, 0.02)), {}, [], 0, 0, g.choice((0, 30, 60))
    for i in range(g.choice((80, 200))):
        r, size, k = g.random() if i > start else g.uniform(0.35, 1), g.choice(sizes), g.random()
        if r < 0.2:
            borrowed, error = place.read()
            lent += borrowed
            failed += error
        elif r < 0.7:
            held[i] = place.malloc(size)
            if held[i] is None:
                del held[i]
                refused.append(i)
        elif r < 0.7 + empties:
            place.empty_cache()
        elif held:
            place.free(held.pop(sorted(held)[int(k * len(held))]))
    while held:
        place.free(held.popitem()[1])
    place.end()
    return refused, lent, failed


def worse_than(a, b):
    # Whether a program's first request to go otherwise was refused (a) where it had been served (b). What follows the first
    # differs anyway, as the program holds other memory
    first = min(set(a) ^ set(b), default=None)
    return first is not None and first in a


def other_memory(a, b):
    # Whether two runs of a program (Model.log) found other memory free before a request of theirs went otherwise
    return next((isinstance(x, int) and isinstance(y, int) for x, y in zip(a, b) if x != y), False)


class Real:
    # The real allocators on a GPU with a set amount of memory free (the rest taken from the driver), and real reads
    def __init__(self, name, folder):
        import cppzarr
        from cppzarr import cppzarrwrappers as wr
        self.torch = __import__('torch') if name == 'torch' else None
        self.cupy = __import__('cupy') if name == 'cupy' else None
        self.wr, self.release, self.read_zarr, self.GpuError = wr, cppzarr.gpu_release_buffers, cppzarr.read_zarr, cppzarr.GpuError
        self.calls, self.moved, self.wrong, self.files, self.taken, self.used, self.bytes = [], 0, 0, [], ctypes.c_uint64(), 0, 0
        library = wr.pybind11_read_zarr_gpu

        def noting(reqs, order, threads, handle, lend, *rest):
            got = library(reqs, order, threads, handle, lend, *rest)
            self.calls.append(got[6][0] if len(got) > 6 else 0)
            if self.calls[-1] == 3:
                # (it ran in the memory lent, so much of it)
                self.used, self.bytes = self.used + 1, self.bytes + got[2]
            return got
        wr.pybind11_read_zarr_gpu = noting
        for codec, mb in (('zstd', 32), ('lz4', 96), ('none', 128), ('zstd', 160), ('zstd', 256)):
            n = np.arange(mb * M, dtype=np.uint32)
            v = ((n // 3 + n % 13) * np.uint32(2654435761) >> np.uint32(24)).astype(np.uint8).reshape(-1, 512, 512)
            path = os.path.join(folder, f'{codec}{mb}.zarr')
            cppzarr.write_zarr(path, v, chunks=[32, 256, 256], cname=codec, order='C')
            out = (self.torch.zeros(v.shape, dtype=self.torch.uint8, device='cuda') if self.torch else
                   self.cupy.zeros(v.shape, dtype='uint8'))
            # (with room: nvCOMP's start and the kernels are made here, as for both of the runs compared)
            self.read_zarr(path, out=out)
            self.files.append((path, out, v))
        self.driver = ctypes.CDLL('libcuda.so.1')
        self.name = self.torch.cuda.get_device_name() if self.torch else 'the GPU'
        # (one read in four inside use_mem_pool, where PyTorch has it: the program's pool must stay empty)
        self.pool = self.torch.cuda.MemPool() if self.torch and hasattr(self.torch.cuda, 'use_mem_pool') else None

    def free_bytes(self):
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        assert self.driver.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)) == 0
        return f.value

    def start(self, cap, kind, value):
        self.file, self.did, self.reads = self.files[kind], False, 0
        self.empty_cache()
        self.release()
        n = (self.free_bytes() - cap) // (2 * M) * (2 * M)
        assert n >= 0 and (n == 0 or self.driver.cuMemAlloc_v2(ctypes.byref(self.taken), ctypes.c_size_t(n)) == 0), 'too little GPU memory is free'
        os.environ.pop('CPPZARR_GPU_LEND', None)
        if value is not None:
            os.environ['CPPZARR_GPU_LEND'] = value
        self.wr._lend_off = None

    def end(self):
        if self.taken.value:
            assert self.driver.cuMemFree_v2(self.taken) == 0
            self.taken.value = 0
        path, out, v = self.file
        self.wrong += self.did and not ((out.cpu().numpy() if self.torch else out.get()) == v).all()

    def malloc(self, n):
        try:
            return (self.torch.empty(n, dtype=self.torch.uint8, device='cuda') if self.torch else
                    self.cupy.get_default_memory_pool().malloc(n))
        except (self.torch.cuda.OutOfMemoryError if self.torch else self.cupy.cuda.memory.OutOfMemoryError):
            return None

    def free(self, held):
        # (the caller's was the last reference)
        del held

    def empty_cache(self):
        if self.torch:
            self.torch.cuda.empty_cache()
        else:
            self.cupy.get_default_memory_pool().free_all_blocks()

    def holds(self):
        # (what the allocator has from the device; PyTorch's counts of refusals and of emptied caches too)
        if self.torch:
            s = self.torch.cuda.memory_stats()
            return s['reserved_bytes.all.current'], s['num_ooms'], s['num_alloc_retries']
        return self.cupy.get_default_memory_pool().total_bytes()

    def read(self):
        before = self.holds()
        del self.calls[:]
        self.reads += 1
        try:
            with self.torch.cuda.use_mem_pool(self.pool) if self.pool and self.reads % 4 == 0 else contextlib.nullcontext():
                self.read_zarr(self.file[0], out=self.file[1])
            error, self.did = False, True
        except self.GpuError:
            error = True
        self.moved += self.holds() != before
        return any(state >= 2 for state in self.calls), error


def zeros(name, seeds):
    # As real runs its programs, up to the last of seeds, but every one with CPPZARR_GPU_LEND=0: what the two runs of each of seeds were refused
    folder = tempfile.mkdtemp()
    try:
        place = Real(name, folder)
        for seed in range(max(seeds) + 1):
            two = [program(seed, place, '0')[0] for _ in range(3 if seed % 5 == 0 else 2)][:2]
            if seed in seeds:
                print('ZEROS', seed, *('+'.join(map(str, x)) or '-' for x in two), flush=True)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def zeros_of(name, seeds):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), 'zeros', name, *map(str, seeds)], stdout=subprocess.PIPE, universal_newlines=True)
    lines = [x.split()[1:] for x in r.stdout.splitlines() if x.startswith('ZEROS ')]
    return {int(seed): [[int(i) for i in x.split('+') if i != '-'] for x in two] for seed, *two in lines} if r.returncode == 0 else {}


def real(name, n):
    folder = tempfile.mkdtemp()
    try:
        place = Real(name, folder)
        more = lent = reads = again = checked = 0
        failed, lost = [0, 0], {}
        for seed in range(n):
            a, b = program(seed, place, None), program(seed, place, '0')
            lent, reads = lent + (a[1] > 0), reads + a[1]
            if worse_than(a[0], b[0]):
                lost[seed] = [a[0], b[0]]
            more += len(b[0]) > len(a[0])
            failed = [failed[0] + a[2], failed[1] + b[2]]
            if seed % 5 == 0:
                # (0 against 0: what comes from the machine)
                checked += 1
                again += program(seed, place, '0')[0] != b[0]
            if seed % 50 == 49:
                print(f'{seed + 1} programs: {lent} borrowed, {len(lost)} to look at', flush=True)
        # (a run can find 4 to 16 MiB less free after one of its reads than the next one of the same program, memory that neither PyTorch nor the library's buffers
        # hold, by what ran before it: with 0 in both places too. So a process of its own runs the same programs in the same places, all with 0. A loss that is the
        # reads' is one that is not there as well, request for request. A program after one that really loses memory can be counted too: look at the first one)
        zero = zeros_of(name, lost) if lost else {}
        for seed, found in lost.items():
            print(f'program {seed}: refused {found[0]}, then with 0 {found[1]}; with 0 in both places {zero.get(seed)}', flush=True)
        worse = sum(zero.get(seed) != found for seed, found in lost.items())
        ok = not worse and len(lost) <= n // 50 and not place.moved and not place.wrong and lent > n // 10 and place.used and place.bytes and not place.wr._idle_off
        print(f'{"ok  " if ok else "FAIL"} {n} random programs on {place.name}, {name} {sys.modules[name].__version__}: {lent} borrowed, in {reads} reads, {place.used} of which ran in {place.bytes >> 20} MiB lent; {worse} had a request refused that '
              f'CPPZARR_GPU_LEND=0 serves, {len(lost) - worse} more (at most {n // 50} in all) one that it refuses too in the same place, {more} had fewer refused '
              f'(0 against 0 differed in {again} of {checked}); {place.moved} reads changed what the '
              f'allocator holds; {place.wrong} programs ended with wrong values; reads that failed {failed[0]}, with 0 {failed[1]}; '
              f'borrowing ended on {place.wr._idle_off or "no GPU"}')
        return ok
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if sys.argv[1:2] == ['zeros']:
    zeros(sys.argv[2], [int(x) for x in sys.argv[3:]])
    sys.exit(0)
if sys.argv[1:2] == ['real']:
    sys.exit(not real(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300))

for v in ('CPPZARR_GPU_LEND', 'CPPZARR_GPU_PROFILE', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
    os.environ.pop(v, None)


class Device:
    # (a device's memory: how much is free, and what was asked of it. first: its addresses begin at first << 40)
    def __init__(self, free, first=1):
        self.free, self.asked, self.at = free, 0, itertools.count(first)

    def alloc(self, n):
        self.asked += 1
        if n > self.free:
            return 0
        self.free -= n
        return next(self.at) << 40

    def release(self, a, n):
        self.free += n


OWN = 1000     # (a CUDA context of the program's own on GPU n is OWN + n, the GPU's primary one n + 1, none 0)
contexts = {}  # (of the allocators' memory, by its segments' addresses)


class Block:
    __slots__ = ('a', 'n', 'seg', 'prev', 'next', 'used')


class Allocator:
    # PyTorch's caching allocator (malloc, free_block, get_free_block of 2.10, one stream): the smallest idle piece that holds the
    # request, else a new segment, else its cache emptied and once more
    def __init__(self, dev):
        self.dev, self.idle, self.used, self.segs, self.emptied = dev, {True: [], False: []}, {}, {}, 0
        # (its counts, as memory_stats has them)
        self.took = self.gave = self.new = self.gone = self.short = 0

    def take_out(self, b):
        pool = self.idle[b.seg[1]]
        del pool[bisect.bisect_left(pool, (b.n, b.a))]

    def fit(self, n, small):
        pool = self.idle[small]
        i = bisect.bisect_left(pool, (n, 0))
        return pool.pop(i)[2] if i < len(pool) else None

    def segment(self, n, small):
        size = 2 * M if n <= M else 20 * M if n < 10 * M else (n + 2 * M - 1) // (2 * M) * (2 * M)
        a = self.dev.alloc(size)
        if not a:
            return None
        # (new memory is of the thread's CUDA context)
        contexts[a] = current.context or 1
        b = Block()
        b.a, b.n, b.seg, b.prev, b.next, b.used = a, size, (a, small, size), None, None, False
        self.segs[a] = b
        self.new += 1
        return b

    def empty_cache(self):
        self.emptied += 1
        for pool in self.idle.values():
            for _, _, b in list(pool):
                if b.prev is None and b.next is None:
                    self.take_out(b)
                    del self.segs[b.a]
                    self.gone += 1
                    self.dev.release(b.a, b.n)

    def malloc(self, n):
        n = max(512, (n + 511) // 512 * 512)
        small = n <= M
        b = self.fit(n, small) or self.segment(n, small)
        if b is None:
            self.empty_cache()
            b = self.segment(n, small)
        if b is None:
            self.short += 1
            raise OutOfMemoryError('CUDA out of memory')
        self.took += 1
        left = b.n - n
        if left >= 512 if small else left > M:
            r = Block()
            r.a, r.n, r.seg, r.prev, r.next, r.used = b.a + n, left, b.seg, b, b.next, False
            if b.next:
                b.next.prev = r
            b.next, b.n = r, n
            bisect.insort(self.idle[small], (r.n, r.a, r))
        b.used = True
        self.used[b.a] = b
        return b.a

    def free(self, a):
        b = self.used.pop(a)
        self.gave += 1
        b.used = False
        for other, first in ((b.prev, True), (b.next, False)):
            if other is not None and not other.used:
                self.take_out(other)
                x, y = (other, b) if first else (b, other)
                x.n += y.n
                x.next = y.next
                if y.next:
                    y.next.prev = x
                b = x
        b.used = False
        bisect.insort(self.idle[b.seg[1]], (b.n, b.a, b))

    def state(self):
        return self.dev.free, sorted(self.segs), {k: [x[:2] for x in v] for k, v in self.idle.items()}

    def snapshot(self):
        got = []
        for a, b in sorted(self.segs.items()):
            blocks = []
            while b is not None:
                blocks.append({'size': b.n, 'state': 'active_allocated' if b.used else 'inactive'})
                b = b.next
            got.append({'device': 0, 'address': a, 'stream': 0, 'segment_type': 'small' if self.segs[a].seg[1] else 'large',
                        'segment_pool_id': (0, 0), 'total_size': self.segs[a].seg[2], 'blocks': blocks})
        return got


class OutOfMemoryError(RuntimeError):
    __module__ = 'torch'


# PyTorch: what the wrapper uses of it. world: the allocator at work, and what was asked of it
# (where: the CUDA contexts it was asked in; capturing: the stream that is being captured into a CUDA graph; settings: the allocator's in force, None where the snapshot does not have them; gpu: the one that A's memory is on)
plain = {'max_split_size': -1, 'roundup_power2_divisions': {1: 0, 2: 0}, 'expandable_segments': False}
world = types.SimpleNamespace(A=None, under={}, asks=[], node=None, history=False, capturing=None, elsewhere=False, settings=plain, expandable=False,
                              pool=None, B=None, relaxed=[], backend='native', uncached=None, held=[], where=set(), gpu=0)


def noted(what, f):
    def g(*a):
        world.asks.append(what)
        return f(*a)
    return g


OTHER = 7      # (a stream of the program's, whose memory is world.B's)


def others(n):
    # Idle memory of n bytes that a read on GPU 0's default stream must not borrow
    for i, own in enumerate((dict(device=1 - world.gpu), dict(segment_pool_id=(0, 3)), dict(state='active_pending_free'), dict(segment_type='small'))):
        state = own.pop('state', 'inactive')
        yield dict(dict(device=world.gpu, address=(900 + i) << 40, stream=0, segment_type='large', segment_pool_id=(0, 0), total_size=n,
                        is_expandable=False, blocks=[{'size': n, 'state': state}]), **own)


def raw_alloc(n, stream):
    world.where.add(current.context)
    assert threading.get_ident() in world.relaxed, "this thread's capture mode is as it was"
    if stream == OTHER:
        return world.B.malloc(n)
    assert stream == 0, stream
    if world.uncached is not None:
        # (caching_allocator_enable(False): past the cache, from the device)
        a = world.A.dev.alloc(n)
        if not a:
            raise OutOfMemoryError('CUDA out of memory')
        world.uncached[a] = n
        return a
    if world.elsewhere or world.pool == threading.get_ident() or Binding.opened:
        # (as if the allocator took a new segment, although a piece is idle, of memory another process has just freed; or for the
        # program's pool that use_mem_pool named on this thread)
        world.A.dev.free += n
        b = world.A.segment(n, False)
        b.used = True
        world.A.used[b.a] = b
        return b.a
    return world.A.malloc(n)


def raw_delete(a):
    if world.uncached and a in world.uncached:
        return world.A.dev.release(a, world.uncached.pop(a))
    (world.A if a in world.A.used else world.B).free(a)


def stats(device):
    # (all that the allocator holds on the GPU, of every stream)
    assert device == world.gpu, device
    blocks = [b for x in (world.A, world.B) for s in x.snapshot() for b in s['blocks']]
    held, used = sum(b['size'] for b in blocks), sum(b['size'] for b in blocks if b['state'] != 'inactive')
    made = {k: sum(getattr(x, k) for x in (world.A, world.B)) for k in ('took', 'gave', 'new', 'gone', 'emptied', 'short')}
    return {'reserved_bytes': {'all': {'current': held}}, 'allocated_bytes': {'all': {'current': used}}, 'num_alloc_retries': made['emptied'], 'num_ooms': made['short'],
            'segment': {'all': {'allocated': made['new'], 'freed': made['gone']}}, 'allocation': {'all': {'allocated': made['took'], 'freed': made['gave']}}}


def snapshot():
    world.where.add(current.context)
    return dict(segments=[*others(8192 * M), *(dict(s, stream=OTHER - (1 << 64)) for s in world.B.snapshot()),
                          *(dict(s, is_expandable=world.expandable, device=world.gpu) for s in world.A.snapshot())], device_traces=[], **({} if world.settings is None else {'allocator_settings': world.settings}))


class Anything:
    def __init__(self, stream=0, **k):
        self.cuda_stream = stream if isinstance(stream, int) else 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


on_stream_ = threading.local()


class Binding:
    # (PyTorch 2.5 to 2.7: every thread's requests go to the pool that one thread has opened. torch._C has it, as _MemPoolContext, in the tests of those versions alone. asked: how often
    # active_pool() was, which can end the process in 2.5 and 2.6)
    __slots__ = 'pool', '__weakref__'
    opened, asked = 0, 0

    def __init__(self, pool):
        self.pool = pool

    @staticmethod
    def active_pool():
        Binding.asked += 1


def pytorchs_class():
    # (as PyTorch makes it: two of its modules have it by name, and nothing else. No line of this file may keep it)
    class MemPoolContext(Binding):
        def __init__(self, pool):
            super().__init__(pool)

        @staticmethod
        def active_pool():
            return Binding.active_pool()
    torch.cuda.MemPoolContext = torch.cuda.memory.MemPoolContext = MemPoolContext


@contextlib.contextmanager
def use_mem_pool(pool):
    ctx = torch.cuda.memory.MemPoolContext(pool)
    Binding.opened += 1
    try:
        yield
    finally:
        Binding.opened -= 1
        del ctx


class UntypedStorage:
    # (a thread's own request, on its current stream)
    a = 0

    def __new__(cls, n, device):
        world.asks.append('storage')
        got = object.__new__(cls)
        got.a = raw_alloc(n, getattr(on_stream_, 'now', 0))
        return got

    def data_ptr(self):
        return self.a

    def __del__(self):
        if self.a:
            raw_delete(self.a)


torch = types.ModuleType('torch')
torch.__version__ = '2.9.0+cu128'
torch.UntypedStorage, torch.device = UntypedStorage, lambda kind, n: types.SimpleNamespace(type=kind, index=n)
torch.cuda = types.SimpleNamespace(
    stream=Anything, current_stream=lambda *a: Anything(getattr(on_stream_, 'now', 0)), default_stream=lambda *a: Anything(), ExternalStream=lambda h, device: Anything(h), current_device=lambda: current.device,
    _exchange_device=lambda d: (current.device, d != current.device and current.choose(d))[0], _maybe_exchange_device=lambda d: d != current.device and current.choose(d),
    set_stream=lambda s: setattr(on_stream_, 'now', s.cuda_stream),
    is_current_stream_capturing=lambda: world.capturing == 0, get_allocator_backend=lambda: world.backend,
    memory=types.SimpleNamespace(_snapshot=noted('snapshot', snapshot)), is_initialized=lambda: True,
    caching_allocator_delete=lambda a: raw_delete(a))
torch._C = types.SimpleNamespace(
    _current_autograd_node=lambda: world.node, _cuda_isHistoryEnabled=lambda: world.history, _cuda_memoryStats=lambda d: stats(d),
    _cuda_cudaCachingAllocator_raw_alloc=noted('block', raw_alloc), _cuda_cudaCachingAllocator_raw_delete=lambda a: raw_delete(a))
pytorchs_class()


class Tensor:
    __module__ = 'torch'
    is_cuda, dtype, shape, device, nbytes = True, 'torch.uint8', (1, 8, 8), types.SimpleNamespace(index=0), 64

    def __init__(self, at=1 << 30):
        self.at = at

    def stride(self):
        return (64, 8, 1)

    def data_ptr(self):
        return self.at


# CuPy: its pool with the same model (its pieces, as PyTorch's, are cut and merged again), and hooks as its own calls them
class OutOfMemory(Exception):
    __module__ = 'cupy'


own_hooks = threading.local()


def hooks():
    return own_hooks.__dict__.setdefault('active', {})


class MemoryHook:
    # (as CuPy's: the thread's own dict, by the hooks' names)
    name = 'MemoryHook'

    def __enter__(self):
        if self.name in hooks():
            raise KeyError(f'memory hook {self.name} already exists')
        hooks()[self.name] = self
        return self

    def __exit__(self, *a):
        del hooks()[self.name]


def malloc_plain(n):
    raise AssertionError('the stand-in pool has its own way')


def malloc_managed(n):
    raise AssertionError('the stand-in pool has its own way')


def malloc_system(n):
    raise AssertionError('the stand-in pool has its own way')


class MemoryPool:
    # (CuPy keeps what a pool takes memory from out of sight: 13 in the closure of a dict's factory (old), 14 in an attribute of a class of C)
    __slots__ = ('A', 'part', 'limit')

    def __init__(self, A=None, under=malloc_plain, old=False):
        self.A, self.limit, self.part = A, 0, collections.defaultdict(lambda: under) if old else {0: under}

    def malloc(self, n):
        world.asks.append('pool')
        world.where.add(current.context)
        n = max(n, 2 * M)
        if not any(p[0] >= n for p in self.A.idle[False]):
            # (elsewhere: a pool that does not call its hooks, with memory that another process has just freed)
            world.A.dev.free += n if world.elsewhere else 0
            for h in [] if world.elsewhere else list(hooks().values()):
                h.alloc_preprocess(device_id=0, mem_size=n)
        chunk = Chunk(self.A, self.A.malloc(n))
        world.under[chunk.ptr] = self.part[0]
        return chunk

    def get_limit(self):
        return self.limit

    def total_bytes(self):
        return sum(b.seg[2] for b in self.A.segs.values())

    def free_bytes(self):
        return sum(p[0] for p in self.A.idle[False])


class PooledMemory:
    def __init__(self, A, a):
        self.A, self.ptr = A, a

    def free(self):
        a, self.ptr = self.ptr, 0
        if a:
            # (CuPy calls id() then, an event for the interpreter's audit hooks)
            world.hooked += bool(hooks())
            self.A.free(a)

    __del__ = free


class Chunk:
    # (CuPy's MemoryPointer)
    def __init__(self, A, a):
        self.mem, self.ptr = PooledMemory(A, a), a
        self.mem.identity = 'Memory'


class Current(threading.local):
    # (a thread's current device and, for each of two devices, its current stream and those of the "with" blocks around it, as CuPy
    # keeps them: use() sets the current one alone, and the end of a "with" makes the stream current that the "with" around it entered,
    # or the default one)
    def __init__(self):
        # (a thread that has not used CUDA has no context; the main one has GPU 0's primary one here)
        self.context, self.chosen = int(threading.get_ident() == threading.main_thread().ident), 0
        self.streams, self.stacks, self.entered = [Stream.null] * 2, [[Stream.null], [Stream.null]], []

    @property
    def device(self):
        return self.context % OWN if self.context >= OWN else self.context - 1 if self.context else self.chosen

    def choose(self, d):
        # (cudaSetDevice: the GPU's primary context, also in the place of one of the program's own there)
        self.chosen, self.context = d, d + 1

    def state(self):
        return self.context, self.device, *map(id, self.streams), *([*map(id, k)] for k in self.stacks), *self.entered


class Stream:
    # (device: the one it was made on; -1: used on whichever is current)
    null = ptds = None

    def __init__(self, ptr=0, device=-1):
        self.ptr, self.device_id = ptr, device

    @classmethod
    def from_external(cls, s):
        return cls(s.__cuda_stream__()[1])

    def on(self):
        if self.device_id not in (-1, current.device):
            raise RuntimeError(f'The device that the stream is created on ({self.device_id}) does not match with the current device ({current.device})')
        return current.device

    def use(self):
        current.streams[self.on()] = self
        return self

    def __enter__(self):
        d = self.on()
        current.stacks[d].append(self)
        current.entered.append(d)
        current.streams[d] = self
        return self

    def __exit__(self, *a):
        d = current.entered.pop()
        current.stacks[d].pop()
        current.streams[d] = current.stacks[d][-1]

    def is_capturing(self):
        return world.capturing == self.ptr


class ExternalStream(Stream):
    # (deprecated from CuPy 14 on)
    def __init__(self, ptr=0, device=-1):
        warnings.warn('ExternalStream is deprecated', DeprecationWarning, stacklevel=2)
        Stream.__init__(self, ptr, device)


class CupyDevice:
    made_current = 0

    def __init__(self, d=None):
        self.id, self.before = current.device if d is None else int(d), []

    def __int__(self):
        return self.id

    def use(self):
        CupyDevice.made_current += 1
        current.choose(self.id)
        return self

    def __enter__(self):
        self.before.append(current.device)
        return self.use()

    def __exit__(self, *a):
        current.choose(self.before.pop())


Stream.null, Stream.ptds = Stream(0), Stream(2)
current = Current()


class Driver:
    # (the driver's functions that the wrapper calls. The primary contexts are there, and kept counts those kept and not let go. Memory of
    # context c is at c << 30)
    kept, streams, waited = 0, {}, []
    # (what other threads do in a call of the driver's, as ctypes lets the GIL go for it; see asks_meanwhile)
    meanwhile = None

    def __getattribute__(self, name):
        f = object.__getattribute__(self, name)
        return functools.partial(Driver.meanwhile, f) if name[:2] == 'cu' and Driver.meanwhile else f

    def cuCtxGetCurrent(self, c):
        c._obj.value = current.context or None
        return 0

    def cuCtxSetCurrent(self, c):
        current.context = c.value or 0
        return 0

    def cuCtxGetDevice(self, d):
        d._obj.value = current.device
        return 0

    def cuDevicePrimaryCtxGetState(self, d, flags, active):
        active._obj.value = 1
        return 0

    def cuDevicePrimaryCtxRetain(self, c, d):
        c._obj.value = d + 1
        Driver.kept += 1
        return 0

    def cuDevicePrimaryCtxRelease_v2(self, d):
        Driver.kept -= 1
        return 0

    def cuPointerGetAttribute(self, c, what, p):
        # (the context; whether the memory is managed, of a block of CuPy's by what its pool is on: 1 returned for memory that CUDA does not know)
        assert what in (1, 8), what
        if what == 1:
            c._obj.value = p.value >> 30
            return 0
        assert c._obj.value == 0
        c._obj.value = int(world.under[p.value] is malloc_managed)
        return int(world.under[p.value] is malloc_system)

    def cuStreamGetCtx(self, h, c):
        # (streams: the context of a stream of the program's, by its handle, where a test says it)
        c._obj.value = self.streams.get(h.value)
        return int(h.value not in self.streams)

    def cuStreamSynchronize(self, h):
        # (the program's stream of another context, waited for on the host before a read)
        Driver.waited.append(h.value)
        return 0


driver = Driver()


pool = MemoryPool(None)
cupy = types.ModuleType('cupy')
cupy.__version__ = '14.3.0'
cupy.cuda = types.SimpleNamespace(
    Device=CupyDevice, MemoryPool=MemoryPool, MemoryHook=MemoryHook, Stream=Stream, ExternalStream=ExternalStream, get_current_stream=lambda: current.streams[current.device],
    get_allocator=lambda: pool.malloc, alloc=lambda n: pool.malloc(n),
    memory_hook=types.SimpleNamespace(get_memory_hooks=lambda: hooks()),
    driver=types.SimpleNamespace(ctxGetCurrent=lambda: current.context),
    runtime=types.SimpleNamespace(streamIsCapturing=lambda h: int(world.capturing == h)))

# (where the real CuPy has it, and only there: not in cupy.cuda)
sys.modules['cupy.cuda.memory'] = types.ModuleType('cupy.cuda.memory')
sys.modules['cupy.cuda.memory'].PooledMemory = PooledMemory
# (CuPy 13.5's and later: the class says that its blocks tell what memory they are of)
PooledMemory.identity = 'Memory'


class Array:
    __module__ = 'cupy'
    device, nbytes = CupyDevice(0), 64
    __cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (1, 8, 8), 'typestr': '|u1', 'version': 3, 'strides': None}


sys.modules['torch'] = torch
import cppzarr                                          # noqa: E402
from cppzarr import cppzarrwrappers as wr               # noqa: E402
wr._find_nvcomp, wr._lend_driver = lambda: None, lambda: driver
# (both are tested here, whichever of them reads borrow from by themselves)
wr._IDLE_FROM = ('torch', 'cupy')


class Clock:
    # (the wrapper's time, which only the tests move on)
    now = 100.0

    def monotonic(self):
        return self.now

    perf_counter = monotonic

    def sleep(self, s):
        self.now += s


clock = wr.time = Clock()
# (the places of the modules loaded so far, which a program's first read beside other threads has looked up after it)
wr._threads_at_rest.learn([])


def relax():
    # (a thread's own)
    world.relaxed.append(threading.get_ident())
    return 5


def relaxed(f):
    n = len(world.relaxed)
    try:
        relax()
        return f()
    finally:
        del world.relaxed[n:]


wr.pybind11_gpu_relaxed = relaxed
wr._check_named_stream = lambda *a, **k: None


NOT_ASKED, NOTHING, UNUSED, USED, AGAIN, MAY_RUN = range(6)      # (GpuZarrScratch's states)
MAIN = threading.get_ident()
# (the thread that reads)
CALLER = [MAIN]
# (what the binding says of a question that was not asked)
NOBODY = ((NOT_ASKED, 0, 0, 0, 0.0, 0.0, None, False, False, False, 0),)


# (opened once, here: each time that ctypes opens a library on Windows it imports a module, and nothing may be imported on the library's thread, see imports_nothing)
SYSTEM, INTERPRETER = (ctypes.WinDLL('kernel32'), None) if sys.platform == 'win32' else (ctypes.CDLL(None), ctypes.PyDLL(None))


def on_c_thread(f):
    # f() on a thread that Python did not start, while this one waits in C, where no signal handler runs, as the library asks its caller
    raised, begins = [], []

    def run(p):
        try:
            for begin in begins:
                begin()
            f()
        except BaseException as e:
            raised.append(e)
        return 0
    if sys.platform == 'win32':
        code = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
        lib, call = SYSTEM, code(run)
        lib.CreateThread.argtypes, lib.CreateThread.restype = [ctypes.c_void_p, ctypes.c_void_p, code, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p
        lib.WaitForSingleObject.argtypes, lib.CloseHandle.argtypes = [ctypes.c_void_p, ctypes.c_ulong], [ctypes.c_void_p]
        thread = lib.CreateThread(None, None, call, None, None, None)
        assert thread
        lib.WaitForSingleObject(thread, 0xffffffff)
        lib.CloseHandle(thread)
    else:
        # (not with ctypes.cast: what it makes is a reference cycle, which would keep the read's output)
        code = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        lib, call, thread = SYSTEM, code(run), ctypes.c_ulong()
        lib.pthread_join.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
        # (with the GIL kept until this one waits, else the new one could be far enough by then to interrupt it outside of C, which the library's caller never is)
        create, interval = INTERPRETER.pthread_create, sys.getswitchinterval()
        create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, code, ctypes.c_void_p]
        begins.append(lambda: sys.setswitchinterval(interval))
        sys.setswitchinterval(1)
        assert create(ctypes.byref(thread), None, call, None) == 0
        lib.pthread_join(thread, None)
    if raised:
        raise raised[0]


def at_rest(question, caller, library=0):
    # (library: the thread that waits for the one that looks, in C code where it is the library's. threads_at_rest.h's look, but for a collection under way and what runs in C)
    table, unknown, frames, count, less, main, bootstrap, *_ = question
    seen = 0
    for i, f in frames().items():
        if i in (threading.get_ident(), caller, library):
            continue
        seen += i != main
        own, places = table.get(id(f.f_code), (None, {}))
        outer = f
        while outer.f_back is not None:
            outer = outer.f_back
        if own is not f.f_code or f.f_lasti not in places or i != main and outer.f_code is not bootstrap:
            unknown.append(f.f_code)
            return False
    return seen == count() - less


def keeper(plan, in_it, state, looks=False):
    # (lender.h's keep and hold, on another thread that Python did not start: its answers, one for each request)
    said, library = [], threading.get_ident()

    def go(takes, counts, before, resting, grant, at, giver, miss, taken):
        end = time.monotonic() + 0.001
        while not at_rest(resting, CALLER[0], library):
            time.sleep(0.0001)
            if time.monotonic() > end:
                said.append(-1)
                return -1
        on = gc.isenabled()
        gc.disable()
        try:
            for number, take, changes, address in takes:
                was = [functools.reduce(operator.getitem, path, f()) for f, paths in counts for path in paths or ((),)]
                if before is not None and counts[0][0]() != before:
                    said.append(-2)
                    return -2
                if take is None:
                    assert looks, 'a request that takes nothing'
                    said.append(number)
                    return number
                try:
                    block = take()
                except BaseException as e:
                    if miss is None or not isinstance(e, miss):
                        raise
                    continue
                grant.append(block)
                if taken is not None:
                    taken()
                now = [functools.reduce(operator.getitem, path, f()) for f, paths in counts for path in paths or ((),)]
                if isinstance(at, tuple):
                    # (a CuPy whose blocks do not say what they are)
                    where = at[0](block)
                    where = where, 'Memory' if at[1](where) == 0 and not at[2].value else 'another'
                else:
                    where = at(block)
                gives = giver(block) if giver else None
                fine = [a + b for a, b in zip(was, changes)] == now and (not isinstance(where, tuple) or where[1] == 'Memory')
                where = where[0] if isinstance(where, tuple) else where
                del block
                if fine and not looks:
                    assert not address or address == where, 'another piece than the one foreseen'
                    in_it(number, where)
                if not (fine and state() == MAY_RUN):
                    if gives:
                        gives()
                    del grant[:]
                said.append(number if fine else -4)
                return said[-1]
            said.append(-3)
            return -3
        finally:
            if on:
                gc.enable()
    on_c_thread(lambda: plan(go))
    return said


class Library:
    # The library's reads: need bytes with plenty of memory, least for the smallest parts. Its own buffers taken from the device and kept
    # (needed: what a read that works says it needed). A read that is short asks lender once, in the middle, as src/gpu/lender_form.h and
    # python/lender.h do it (gpu_lender.py tests those). calls: what it was called with, (lend, bytes), and after that what came of a question: ('no', 0), or
    # ('lent', bytes), then ('again', 0) where it went on without
    needed = 0

    def __init__(self, dev, need, least=40 * M):
        self.dev, self.need, self.least, self.own, self.calls, self.fail, self.set_aside, self.out = dev, need, least, 0, [], None, 0, []
        # (worth: the smallest block that is worth borrowing, where that is more than a quarter more than it has. All of the need where the read would fail.
        # mute: the reasons for which its next short reads ask nothing. asked: what lend was told)
        self.worth, self.mute, self.asked = 0, [], []
        # (kept: what keepers were answered; rest, still: whether parts are still to be read, and for how long other threads may stand still)
        self.kept, self.rest, self.still, self.wrong = [], 0, math.inf, []
        # (what else happens on that thread: 'ask', 'lent', 'back')
        self.meanwhile = {}
        # (whether a thread was left behind: 1 in lend, 2 in back, 3 after it)
        self.late = 0
        # (whether a question only looks, and what each one that did so was answered; how often back was called)
        self.look, self.looked, self.backs = 0, [], 0

    def noted(self, what):
        # (blocks out, whether a garbage collection could run, and whether the calling thread's capture mode is left relaxed)
        self.calls.append(what)
        self.out.append((len(world.A.used), gc.isenabled(), world.relaxed.count(MAIN)))

    def ends(self, holder, keep, kept, text='', needed=0, asked=None, lender=None):
        # (as endGpuCall in cppzarr.cpp)
        if 'may still' in text:
            kept.extend(keep)
        holder.extend([None, 'may still' in text, (text, needed, 0, 0, False, False) + (() if lender is None else (asked,) if asked else NOBODY)])
        return holder[2]

    def offers(self, least):
        # (whole pages of 2 MiB: an eighth less each)
        return tuple([(n, 1, 9.0 - i) for i in range(8, 0, -1) for n in [-(-self.need * i // (16 * M)) * 2 * M] if n >= least])

    def question(self, reqs, handle, lender, box, keep, offers):
        # lend, the read in what it gave, and back: what the binding says of it, and the error of the read in the block. Beside other threads lend's answer is a
        # plan, which a keeper carries out on a thread of its own
        lend, back, kind, when = lender
        caller, state, reason, wrong, text = current.back_to, NOTHING, 0, None, ''
        current.context = reqs[0][3] >> 30
        world.relaxed.append(threading.get_ident())
        on = gc.isenabled()

        def alone(rests):
            if rests is not None and not at_rest(rests, CALLER[0]):
                return False
            gc.disable()
            return True

        def in_it(k, ptr):
            nonlocal state, reason, text
            n, A = offers[k - 1][0], world.A if ptr in world.A.used else world.B
            assert ptr in A.used and A.used[ptr].n >= n, "the block is not the allocator's, or not as offered"
            self.noted(('lent', n))
            self.meanwhile.get('lent', lambda: None)()
            state, fail = USED, self.fail or ''
            if contexts[A.used[ptr].seg[0]] != current.context:
                state, reason = UNUSED, 1
            elif 'may still' in fail:
                state, text = MAY_RUN, fail
            elif 'not on the GPU' in fail:
                state, reason = UNUSED, 2
            elif 'Not enough' in fail:
                state, reason = AGAIN, 4
            else:
                text = fail
        got = 0
        try:
            self.asked.append((handle, current.context, caller, offers, kind, when))
            self.meanwhile.get('ask', lambda: None)()
            got = lend(box, keep, handle, current.context, caller, offers, 0, self.rest, self.look, CALLER[0], self.still, alone)
            assert got or not box, 'a block is left as nothing is lent'
            if self.look:
                if callable(got):
                    self.kept.append(keeper(got, in_it, lambda: state, True))
                    got = max(self.kept[-1][-1], 0) if self.kept[-1] else 0
                self.looked.append(got[0] if isinstance(got, tuple) else max(got, 0))
                assert not box, 'a look leaves a block'
            elif callable(got):
                self.kept.append(keeper(got, in_it, lambda: state))
                got = state != NOTHING
                if box:
                    back(box, state if got else UNUSED, reason)
            elif isinstance(got, tuple):
                k, ((ptr, n),) = got
                assert n == offers[k - 1][0]
                in_it(k, ptr)
            else:
                got, reason = 0, -got and {1: 10, 2: 13}[-got]
            if not got:
                self.noted(('no', 0))
        except BaseException as e:
            state, reason, wrong = NOTHING, 8, f'lend: {type(e).__name__}: {e}'
            self.wrong.append(wrong)
        try:
            self.meanwhile.get('back', lambda: None)()
            if box:
                self.backs += 1
                back(box, state if state != NOTHING else UNUSED, reason)
            assert not box, 'back left a block'
        finally:
            if on:
                gc.enable()
            world.relaxed.pop()
        if state in (UNUSED, AGAIN):
            self.noted(('again', 0))
        return (state, reason, 9, 3, 0.1, 0.1, wrong, False, False, False, self.late), text

    def short_read(self, reqs, handle, holder, keep, kept, lender, box, offers, room):
        asked, text = self.question(reqs, handle, lender, box, keep, offers)
        if asked[0] < USED or asked[0] == AGAIN:
            text = '' if room >= self.least else SHORT
        return self.ends(holder, keep, kept, text, self.needed, asked, lender)

    def on_its_thread(self, *a):
        # (the whole rest of the call: an interrupt comes to the calling thread with the call's outcome there)
        done, before = [], current.context

        def run():
            current.back_to = before
            done.append(self.short_read(*a))
        on_c_thread(run)
        return done[0]

    def __call__(self, reqs, order, threads, handle, lend, ptr, nbytes, holder, keep, kept, lender=None, box=None):
        assert lend == -1 and not ptr
        self.handle = handle
        self.noted((lend, nbytes))
        text, asked = '', None
        if self.own < self.need:
            room = self.dev.free + self.own
            if room >= self.need:
                self.dev.free, self.own = room - self.need, self.need
            else:
                # (short: the buffers it kept go, and it keeps none)
                self.dev.free, self.own = room, 0
                offers = self.offers(self.need if room < self.least else max(self.worth, room + room // 4))
                if lender is not None and self.mute:
                    asked = NOT_ASKED, self.mute.pop(), 0, 0, 0.0, 0.0, None, False, False, False, 0
                elif lender is not None and offers and not sys.is_finalizing():
                    return self.on_its_thread(reqs, handle, holder, keep, kept, lender, box, offers, room)
                text = '' if room >= self.least else SHORT
        return self.ends(holder, keep, kept, text, self.needed, asked, lender)


SHORT = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free, for its smallest part)'


def new(free, need, value=None, cls=Allocator, keeps=False):
    # (a program's start: its device, PyTorch's allocator, the library and the wrapper's memory of all calls before)
    dev = Device(free)
    world.B = Allocator(Device(6144 * M, 500))
    world.B.free(world.B.malloc(6144 * M))
    world.relaxed, world.hooked = [], 0
    world.A, world.asks, world.node, world.history, world.capturing, world.elsewhere = cls(dev), [], None, False, None, False
    world.settings, world.expandable, world.uncached, world.gpu = plain, False, None, 0
    pool.A, pool.limit = world.A, 0
    lib = wr.pybind11_read_zarr_gpu = Library(dev, need)
    wr.pybind11_gpu_set_aside_on = lambda device: lib.set_aside
    if value is None:
        os.environ.pop('CPPZARR_GPU_LEND', None)
    else:
        os.environ['CPPZARR_GPU_LEND'] = value
    wr._lend_off = None
    # (whether reads borrow beside other threads too, see 25)
    wr._idle_keeps, wr._idle_given_up = keeps, False
    for d in (wr._idle_off, wr._idle_shut, wr._lend_inside, wr._lend_lost, wr._lend_unlendable, wr._lend_misfits, wr._lend_torch_native):
        d.clear()
    del wr._lend_kept[:], wr._kept_after_lost_work[:], wr._idle_notes[:]
    return dev, world.A, lib


def read(out, stream=None):
    # The calls of one read, what came of its question, and its error
    lib = wr.pybind11_read_zarr_gpu
    del lib.calls[:], lib.out[:], world.asks[:]
    try:
        wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, stream)
        return list(lib.calls), ''
    except (RuntimeError, KeyboardInterrupt) as e:
        return list(lib.calls), f'{type(e).__name__}: {e}'


def marks(got):
    return [c[0] for c in got[0]]


# (what a read does: nobody to ask, asked in vain, lent, lent and of no use)
SILENT, ASKED, LENT, IN_VAIN = [-1], [-1, 'no'], [-1, 'lent'], [-1, 'lent', 'again']


def told(f):
    # f() with CPPZARR_GPU_PROFILE set: its result, and what was said on stderr
    os.environ['CPPZARR_GPU_PROFILE'], err = '1', io.StringIO()
    wr._lend_env()
    try:
        with contextlib.redirect_stderr(err):
            return f(), err.getvalue()
    finally:
        del os.environ['CPPZARR_GPU_PROFILE']
        wr._lend_env()


bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print('ok  ' if ok else 'FAIL', what, flush=True)


def idle(A, *sizes):
    # (pieces of these sizes left idle: tensors made and deleted)
    for b in [A.malloc(n) for n in sizes]:
        A.free(b)


def last_read(out):
    # (what it did, in one line: whether Python's last garbage collection has begun, the binding's calls, blocks left out and the time)
    begun = time.monotonic()
    calls, error = read(out)
    os.write(1, f'ending {sys.is_finalizing()}, lend {[c[0] for c in calls]}, blocks left {len(world.A.used) - len(world.held)}, '
                f'{"at once" if time.monotonic() - begun < 10 else "after a wait"}{error and ", " + error}\n'.encode())


class Last:
    # An object of the program's that reads a file as it goes
    def __init__(self, out):
        self.out = out

    def __del__(self):
        last_read(self.out)


class Reports(Library):
    # (what a read needed told too, so that the next ones of its kind are lent it)
    stays = None

    def __call__(self, reqs, order, threads, handle, lend, ptr, nbytes, holder, keep, kept, *asks):
        self.calls.append((lend, nbytes))
        if self.stays:
            self.stays()
        holder.extend([None, False, ('', self.need, 0, 0, False, False) + NOBODY[:bool(asks)]])
        return holder[2]


def as_python_ends(how, value, name):
    # A program whose last read is made as Python ends. how: 'exit', in an exit function; 'garbage', by the finalizer of an object in a
    # reference cycle that it let go; 'line', the same, while a call of a daemon thread has the memory; 'local', by the finalizer of an
    # object in such a thread's own storage
    wr.time = time
    dev, A, lib = new(1088 * M, 600 * M, None if value == 'unset' else value)
    idle(A, 1024 * M)
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    if value == '1':
        lib.__class__ = Reports
    out, inside = (Tensor if name == 'PyTorch' else Array)(), threading.Event()
    if how in ('line', 'local'):
        def stays():
            world.held.extend(world.A.used)
            lib.stays = None
            inside.set()
            time.sleep(1000)
        read(out)

        def other(own):
            own.last = Last(out) if how == 'local' else None
            read((Tensor if name == 'PyTorch' else Array)())
        lib.stays = stays
        threading.Thread(target=other, args=(threading.local(),), daemon=True).start()
        inside.wait(30)
    # (no collection before Python's last one)
    gc.collect()
    gc.disable()
    atexit.register(gc.enable)
    if how == 'exit':
        atexit.register(last_read, out)
    elif how in ('garbage', 'line'):
        last = Last(out)
        last.me = last


if sys.argv[1:2] == ['end']:
    as_python_ends(*sys.argv[2:])
    sys.exit()

# 10 (first: these are processes of their own)
borrowed, not_borrowed = "ending False, lend [-1, 'lent'], blocks left 0, at once", 'ending True, lend [-1], blocks left 0, at once'
for how, value, name, want in (('exit', 'unset', 'PyTorch', borrowed), ('exit', 'unset', 'CuPy', borrowed),
                               ('garbage', 'unset', 'PyTorch', not_borrowed), ('garbage', 'unset', 'CuPy', not_borrowed),
                               ('garbage', '0', 'PyTorch', not_borrowed),
                               ('garbage', '1', 'PyTorch', 'ending True, lend [0], blocks left 0, at once'),
                               ('garbage', '1', 'CuPy', 'ending True, lend [0], blocks left 0, at once'),
                               ('line', '1', 'PyTorch', 'ending True, lend [0], blocks left 0, at once'),
                               ('local', '1', 'PyTorch', 'ending True, lend [0], blocks left 0, at once')):
    try:
        got = subprocess.run([sys.executable, os.path.abspath(__file__), 'end', how, value, name], capture_output=True, text=True, timeout=90)
        # (a free-threaded Python says once that it turns its GIL on for a module that does not declare it can do without)
        said = ''.join(line for line in got.stderr.splitlines(True) if 'RuntimeWarning: The global interpreter lock (GIL)' not in line)
        got = f'exit code {got.returncode}, {got.stdout.strip()}{said[-600:]}'
    except subprocess.TimeoutExpired as e:
        got = f'still there after {e.timeout} s'
    check(got == f'exit code 0, {want}', f'10 {name}, CPPZARR_GPU_LEND {value}, {how}: {got}')

for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    # 1
    dev, A, lib = new(4096 * M, 600 * M)
    idle(A, 2048 * M)
    del world.asks[:]
    world.where.clear()
    got = [read(out) for _ in range(2)]
    check(got == [([(-1, 0)], '')] * 2 and not world.asks and not world.where and not lib.asked, f'1 {name}, a read with room: {got}, asked {world.asks}')
    # 2: the first of the library's offers that an idle piece holds, and exactly its bytes
    for need, pieces, want in ((600 * M, (2048 * M,), 600), (2474 * M, (2048 * M,), 1856), (600 * M + 5, (100 * M, 656 * M, 656 * M), 602),
                               (1200 * M, (100 * M, 658 * M, 30 * M), 600), (300 * M, (290 * M,), 264)):
        dev, A, lib = new(sum(pieces) + 64 * M, need)
        idle(A, *pieces)
        before, asked = A.state(), dev.asked
        got = [read(out) for _ in range(2)]
        check(got == [([(-1, 0), ('lent', want * M)], '')] * 2 and A.state() == before and dev.asked == asked and not A.emptied and len(lib.asked) == 2,
              f'2 {name}, {need / M:.0f} MiB needed, {dev.free >> 20} free, idle {[p >> 20 for p in pieces]}: {got}, wanted {want}, the device asked '
              f'{dev.asked - asked} times, blocks out {len(A.used)}, its pieces and the device\'s free memory {"as before" if A.state() == before else "CHANGED"}')
    # 2: a piece below the smallest offer; one just above it
    dev, A, lib = new((300 + 64) * M, 600 * M)
    idle(A, 300 * M)
    lib.worth = 400 * M
    got, said = told(lambda: read(out))
    dev, A, lib = new((450 + 64) * M, 600 * M)
    idle(A, 450 * M)
    lib.worth = 400 * M
    then = read(out)
    check(marks(got) == ASKED and not got[1] and 'is of no use' in said and then == ([(-1, 0), ('lent', 450 * M)], '') and not A.used,
          f'2 {name}, worth borrowing from 450 MiB (the offer above 400), 300 idle, then 450: {got}, {said!r}, {then}')
    # 2: an offer of several pieces is passed over; one of nothing else gets no
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    whole = lib.offers
    lib.offers = lambda least: ((900 * M, 2, 0.5), *whole(least))
    got = [read(out)]
    lib.offers = lambda least: ((900 * M, 2, 0.5),)
    got.append(read(out))
    check([g[0][-1] for g in got] == [('lent', 600 * M), ('no', 0)] and not A.used, f'2 {name}, an offer of two pieces: {got}')
    # 2: the library asks nobody: no allocator is asked, and the read is made once, also where it fails for want of memory
    got = []
    for free, mute in ((300, [6]), (0, [6]), (0, [9])):
        dev, A, lib = new((1024 + 20 + free) * M, 600 * M)
        idle(A, 1024 * M)
        lib.mute = mute
        got.append(read(out))
    check([marks(g) for g in got] == [SILENT] * 3 and [bool(g[1]) for g in got] == [False, True, True] and not A.used,
          f'2 {name}, a short read that asks nobody: with room for smaller parts, without, where it never asks: {got}')
    # 2: from this library nothing is to be borrowed (_IDLE_FROM)
    dev, A, lib = new((300 + 64) * M, 600 * M)
    idle(A, 300 * M)
    before, wr._IDLE_FROM = A.state(), ('cupy' if name == 'PyTorch' else 'torch',)
    got, (loud, said) = read(out), told(lambda: read(out))
    asked = list(world.asks)
    wr._IDLE_FROM = ('torch', 'cupy')
    check(marks(got) == SILENT and marks(loud) == ASKED and not got[1] + loud[1] and A.state() == before and not asked and said.count('\n') == 1 and
          'memory is borrowed only for outputs of' in said, f'2 {name}, left out by _IDLE_FROM, 300 MiB idle: {got}; with CPPZARR_GPU_PROFILE {loud}, {said!r}, asked {asked}')
    # 5: a block from elsewhere
    dev, A, lib = new(600 * M + 64 * M, 2000 * M)
    idle(A, 300 * M, 300 * M)
    world.elsewhere, err, got, behind = True, io.StringIO(), [], []
    with contextlib.redirect_stderr(err):
        for _ in range(3):
            got.append(read(out))
            behind += [o[0] for c, o in zip(lib.calls, lib.out) if c[0] == 'no']
    said = err.getvalue()
    check(all(marks(g) == ASKED and not g[1] for g in got) and not A.used and said.count('\n') == 1 and f'no longer borrow idle memory from {name}' in said and not world.asks and
          behind == [0] * 3, f'5 {name}, a block from elsewhere: {[marks(g) for g in got]}, blocks out {len(A.used)}, as the read went on {behind}, said {said!r}')
    # 7
    for fail, kept in (('GPU: the GPU did not finish this read within CPPZARR_GPU_TIMEOUT (1 s); its work may still write into out', True),
                       ('GPU: nvCOMP could not decompress chunk 3', False)):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        before = A.state()
        lib.fail, lib.set_aside = fail, 1
        got = read(out)
        out_now, entries = len(A.used), len(wr._lend_kept)
        meanwhile = read(out) if kept else ([(-1, 0)], '')
        lib.fail, lib.set_aside = None, 0
        read(out)
        check(marks(got) == LENT and fail in got[1] and out_now == int(kept) and entries == 2 * kept and marks(meanwhile) == SILENT and A.state()[1:] == before[1:] and
              not wr._lend_kept and not wr._kept_after_lost_work,
              f'7 {name}, {fail[:40]!r}: blocks out {out_now}, entries {entries}, meanwhile {meanwhile}, then {"as before" if A.state()[1:] == before[1:] else "CHANGED"}')
    # 7: a block of no use is given back before the read goes on without, in the same call; an output that the library does not take blocks for: nobody asked again
    for fail, second in ((SHORT, IN_VAIN), ('GPU: the memory lent is not on the GPU of this read', SILENT)):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        lib.fail = fail
        got = read(out)
        blocks, then = [b[0] for b in lib.out], read(out)
        check(marks(got) == IN_VAIN and blocks == [0, 1, 0] and marks(then) == second and not got[1] + then[1], f'7 {name}, a block of no use ({fail[5:40]}): {got}, blocks out {blocks}, then {then}')
    for on in (True, False):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        gc.enable() if on else gc.disable()
        got, after = read(out), gc.isenabled()
        gc.enable()
        check(marks(got) == LENT and lib.out == [(0, on, 0), (1, False, 0)] and after == on and not world.relaxed,
              f'7 {name}, garbage collection {"on" if on else "off"}: {lib.out}, {"on" if after else "off"} afterwards')

    class Err(io.StringIO):
        out = []

        def write(self, text):
            Err.out.append(len(world.A.used))
            return super().write(text)

    class Full:
        # (a disk that is full, a terminal that is gone)
        def write(self, text):
            Err.out.append(len(world.A.used))
            raise OSError(28, 'No space left on device')

        flush = write

    class NoFlush:
        def write(self, text):
            Err.out.append(len(world.A.used))
    for what, err in (('replaced', Err()), ('closed', Err()), ('full', Full()), ('simple', NoFlush())):
        for off in (False, True):
            # (off: the line that says that nothing is borrowed any more, see 5, else that of CPPZARR_GPU_PROFILE)
            dev, A, lib = new(664 * M, 2000 * M) if off else new(1088 * M, 600 * M)
            idle(A, *((300 * M, 300 * M) if off else (1024 * M,)))
            Err.out[:] = []
            if off:
                world.elsewhere = True
            else:
                os.environ['CPPZARR_GPU_PROFILE'] = '1'
            if what == 'closed':
                err.close()
            with contextlib.redirect_stderr(err):
                got = read(out)
            os.environ.pop('CPPZARR_GPU_PROFILE', None)
            check(marks(got) == (ASKED if off else LENT) and not got[1] and not any(Err.out) and not A.used and gc.isenabled() and not wr._idle_notes and
                  (what != 'replaced' or ('no longer borrow' if off else 'borrowed 600 MiB') in err.getvalue()),
                  f'7 {name}, its line {"on no more borrowing " if off else ""}on a {what} stderr: {got}, blocks out as it is written {sorted(set(Err.out))}')
    # 8
    for value in ('0', 'off', 'false', '01'):
        dev, A, lib = new(1088 * M, 600 * M, value)
        idle(A, 1024 * M)
        del world.asks[:]
        got = read(out)
        check(got == ([(-1, 0)], '') and not world.asks, f'8 {name}, CPPZARR_GPU_LEND={value}: {got}, asked {world.asks}')

# 4
def busy():
    # Why nothing is borrowed beside the threads that are there now, or ''
    why, _, question = wr._idle_alone(0)
    return why or ('' if question is None or at_rest(question, 0) else 'a harmless thread is at work')


def forbidden(what, setup, out=Tensor, calls=(-1, 'no'), stream=None):
    # (calls: what the read did, see marks)
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    before, err = A.state(), io.StringIO()
    undo = setup() or (lambda: None)
    try:
        with contextlib.redirect_stderr(err):
            got = read(out(), stream)
        # (for the report: why, a moment later)
        why = busy()
    finally:
        undo()
    check(got[1] == '' and [c[0] for c in got[0]] == list(calls) and not err.getvalue() and A.state()[1:] == before[1:], f"4 {what}: {[c[0] for c in got[0]]} {err.getvalue()}, then {why!r}")


def with_thread(make):
    def setup():
        go = threading.Event()
        t = make(go)
        t.daemon = True
        t.start()
        # (without the GIL start() can return before the thread is in threading's own list, and cppzarr borrows beside no thread that is not)
        until = time.monotonic() + 5
        while t.ident not in threading._active and time.monotonic() < until:
            time.sleep(0.001)

        def undo():
            go.set()
            t.join(5)
        return undo
    return setup


class TMonitor(threading.Thread):
    __module__ = 'tqdm._monitor'

    def __init__(self, go):
        super().__init__()
        self.go = go

    def run(self):
        self.go.wait(5)


class _AsyncWriterThread(TMonitor):
    __module__ = 'tensorboard.summary.writer.event_file_writer'


class Mine(TMonitor):
    __module__ = 'mine'


def env(name, value):
    def setup():
        os.environ[name] = value
        return lambda: os.environ.pop(name)
    return setup


def put(where, name, value):
    if where is sys.modules:
        return lambda: (where.__setitem__(name, value), lambda: where.pop(name))[1]

    def setup():
        was = getattr(where, name)
        setattr(where, name, value)
        return lambda: setattr(where, name, was)
    return setup


def both(a, b):
    def setup():
        u, v = a(), b()
        return lambda: (u(), v())
    return setup


def compiled():
    # (what it compiled runs in a function of its module)
    global read
    name, plain_read = 'torch._inductor.cudagraph_trees', read
    module = sys.modules[name] = types.ModuleType(name)
    exec('def run(f, *a):\n    return f(*a)\n', module.__dict__)
    read = lambda *a: module.run(plain_read, *a)

    def undo():
        global read
        read = plain_read
        del sys.modules[name]
    return undo


def hidden_thread():
    undo = with_thread(lambda go: threading.Thread(target=go.wait, args=(5,)))()
    shown = put(threading, 'enumerate', lambda: [threading.main_thread()])()
    return lambda: (shown(), undo())


def native_thread():
    go, up, thread = threading.Event(), threading.Event(), ctypes.c_ulong()
    callback = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda p: (up.set(), go.wait(5), None)[2])
    lib = ctypes.CDLL(None)
    lib.pthread_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.pthread_join.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    assert lib.pthread_create(ctypes.byref(thread), None, ctypes.cast(callback, ctypes.c_void_p), None) == 0
    up.wait(5)
    assert _thread._count() == 0
    return lambda: (go.set(), lib.pthread_join(thread, None), callback)


def handler(number, f):
    return lambda: (lambda was: lambda: signal.signal(number, was))(signal.signal(number, f))


# (PyTorch's module, with the handler as it makes it)
workers = sys.modules['torch.utils.data._utils.signal_handling'] = types.ModuleType('torch.utils.data._utils.signal_handling')
exec('''def workers_handler(previous_handler):
    def handler(signum, frame):
        if previous_handler is not None:
            previous_handler(signum, frame)
    return handler
''', workers.__dict__)
workers_handler, workers.leaves = workers.workers_handler, workers.workers_handler(None)


@functools.wraps(workers.leaves)
def around(signum, frame):
    workers.leaves(signum, frame)


def raw_thread():
    go, up = threading.Event(), threading.Event()
    _thread.start_new_thread(lambda: (up.set(), go.wait(5)), ())
    up.wait(5)

    def undo():
        go.set()
        while _thread._count():
            time.sleep(0.001)
    return undo


# (each time that a test took new pools, as the ones before counted an idle thread too few)
renewed = []


def host_batch(again=0 if getattr(sys, '_is_gil_enabled', lambda: True)() else 5):
    # A batch of regions of two arrays read into host memory, as a program does: its pools' threads stay, waiting for work
    with tempfile.TemporaryDirectory() as d:
        paths = [os.path.join(d, f'{i}.zarr') for i in range(2)]
        for p in paths:
            cppzarr.write_zarr(p, np.ones((8, 8, 8), np.uint16), chunks=[4, 4, 4])
        got = cppzarr.read_zarr_batch([(p, [0, 0, z], [8, 8, z + 1]) for p in paths for z in range(8)], num_threads=4)
    assert len(got) == 16 and all((x == 1).all() for x in got) and wr._thread._count() > 0
    # (without the GIL about one new pool in 40 counts an idle thread too few, mostly until the next batch (a thread can take a request before
    # submit() has looked for an idle one): nothing is borrowed beside it meanwhile. New pools until they count right, a few times)
    if not settle(1 if again else 5) and again:
        renewed.append('a batch')
        end_pools()
        host_batch(again - 1)


def counts_low():
    # Python 3.12's pools can count too few idle threads for good: a thread that has just ended its work takes the next request without waiting for it, for
    # which submit() has struck another one off. All of them wait and nothing is queued: nothing is borrowed beside such a pool (below). Here
    # its count is put right, so that the checks see what they are about, and how often is said at the end
    frames, low = sys._current_frames(), 0
    if sys.version_info[:2] != (3, 12):
        return False
    for p in [*wr._pools.values(), wr._openers[0]]:
        if p is not None and p._work_queue.empty() and all(t.ident in frames and frames[t.ident].f_code is wr._POOL_WAITS for t in p._threads):
            for _ in range(len(p._threads) - p._idle_semaphore._value):
                p._idle_semaphore.release()
                low += 1
    uncounted.append(low)
    return low > 0


uncounted = []


unsettled = []


def settle(most=5):
    # (its threads go back to waiting a moment after the batch has its last read. Whether they did in time)
    end = time.monotonic() + most
    while busy():
        if counts_low():
            continue
        if time.monotonic() > end:
            unsettled.append(busy())
            return False
        time.sleep(0.001)
    return True


def end_pools():
    for pool in [*wr._pools.values(), wr._openers[0]]:
        if pool is not None:
            pool.shutdown()
    wr._pools.clear()
    wr._openers[:] = [None, None]


def after_batch(work=None):
    # The library's pools as a host batch leaves them, and work(go) on a thread of one
    def setup():
        host_batch()
        go, up = threading.Event(), threading.Event()
        if work is not None:
            next(iter(wr._pools.values())).submit(lambda: (up.set(), work(go)))
            up.wait(5)
        return lambda: (go.set(), end_pools())
    return setup


def named_as_ours():
    # A pool of the program's, its threads idle too and named as the library's
    host_batch()
    name = next(t.name for t in threading.enumerate() if t.name.startswith('cppzarr'))
    pool = wr.ThreadPoolExecutor(1, thread_name_prefix=name.rsplit('_', 1)[0])
    pool.submit(int).result()
    time.sleep(0.02)
    return lambda: (pool.shutdown(), end_pools())


def interrupted_batch():
    # Ctrl+C ends a batch while one of its reads goes on; then whole batches, before and after that read has ended: whether the library's threads
    # count as idle at each point, and with a count of idle ones that is one too high, as such a batch can leave it up to Python 3.11, and any
    # without the GIL
    hold, inside, whole, said = threading.Event(), threading.Event(), wr.pybind11_read_zarr_opened, []

    def slow(*a):
        if threading.current_thread() is not threading.main_thread() and not inside.is_set():
            inside.set()
            hold.wait(20)
        return whole(*a)

    def interrupt():
        inside.wait(10)
        time.sleep(0.1)
        # (a real signal: the main thread waits for the batch's reads)
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    host_batch()
    wr.pybind11_read_zarr_opened = slow
    t = threading.Thread(target=interrupt)
    t.start()
    try:
        host_batch()
        said.append('not interrupted')
    except KeyboardInterrupt:
        pass
    t.join()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'a.zarr')
        cppzarr.write_zarr(p, np.ones((8, 8, 8), np.uint16), chunks=[4, 4, 4])

        def batch(settled=0.05):
            cppzarr.read_zarr_batch([(p, [0, 0, z], [8, 8, z + 1]) for z in range(8)], num_threads=4)
            said.append(not settle(settled))
        for i in range(3):
            batch()
        hold.set()
        for i in range(3):
            batch(5)
        for p in wr._pools.values():
            p._idle_semaphore.release()
        said.append(bool(busy()))
    wr.pybind11_read_zarr_opened = whole
    end_pools()
    return said


forbidden('nothing in the way', lambda: None, calls=LENT)
got = interrupted_batch() if hasattr(signal, 'pthread_kill') else [True] * 3 + [False] * 4
# (without the GIL one of its pools counts an idle thread too few now and then, see host_batch: new pools then, a few times)
for again in range(0 if getattr(sys, '_is_gil_enabled', lambda: True)() else 3):
    if got[:3] == [True] * 3 and any(got[3:]):
        renewed.append('Ctrl+C')
        got = interrupted_batch()
check(got == [True] * 3 + [False] * 4, f"4 after a batch that Ctrl+C ended, the library's threads busy while its last read goes on, idle afterwards: {got}, {unsettled}")
forbidden('the threads that a batch read into host memory left', after_batch(), calls=LENT)
forbidden("those and tqdm's monitor", both(after_batch(), with_thread(TMonitor)), calls=LENT)
def counted_low():
    end = after_batch()()
    for p in wr._pools.values():
        assert p._idle_semaphore.acquire(timeout=0)
    return end


forbidden('those, a pool that counts an idle thread too few', counted_low)
forbidden('those, one still at work', after_batch(lambda go: go.wait(5)))
forbidden('those and another thread', both(after_batch(), with_thread(lambda go: threading.Thread(target=go.wait, args=(5,)))))
forbidden("those and an idle pool of the program's whose threads have their names", named_as_ours)
forbidden("tqdm's monitor", with_thread(TMonitor), calls=LENT)
forbidden("TensorBoard's writer", with_thread(_AsyncWriterThread), calls=LENT)
forbidden('a thread of a class of the same name', with_thread(Mine))
forbidden('any other thread', with_thread(lambda go: threading.Thread(target=go.wait, args=(5,))))
forbidden('a thread not made with threading', raw_thread)
forbidden('a thread hidden from threading.enumerate, as a debugger hides its', hidden_thread)
if sys.platform != 'win32':
    forbidden('a thread of C++ code in a Python callback', native_thread)
forbidden('PyQt5 loaded', put(sys.modules, 'PyQt5', types.ModuleType('PyQt5')), calls=ASKED)
forbidden('gevent loaded', put(sys.modules, 'gevent', types.ModuleType('gevent')), calls=ASKED)
def sibling(says):
    # (cpp-tiff's wrapper, some of whose GPU work may still run, or not)
    def setup():
        had = sys.modules.get('cpptiff.cpptiffwrappers')
        sys.modules['cpptiff.cpptiffwrappers'] = types.SimpleNamespace(_gpu_lost_work=lambda device=None: says)
        return lambda: sys.modules.pop('cpptiff.cpptiffwrappers') if had is None else sys.modules.update({'cpptiff.cpptiffwrappers': had})
    return setup


forbidden('GPU work of a cpp-tiff call that may still run', sibling(True))
forbidden('a trace function', lambda: (sys.settrace(lambda *a: None), lambda: sys.settrace(None))[1], calls=LENT)
forbidden('a profile function', lambda: (sys.setprofile(lambda *a: None), lambda: sys.setprofile(None))[1], calls=LENT)
if hasattr(sys, 'monitoring'):
    forbidden('a tool of sys.monitoring', lambda: (sys.monitoring.use_tool_id(4, 'a tool'), lambda: sys.monitoring.free_tool_id(4))[1], calls=ASKED)
forbidden('a signal handler', handler(signal.SIGTERM, lambda *a: None), calls=LENT)
forbidden('a handler for Ctrl+C', handler(signal.SIGINT, lambda *a: None), calls=LENT)
forbidden('a signal ignored', handler(signal.SIGTERM, signal.SIG_IGN), calls=LENT)
forbidden("the handler that a DataLoader's workers leave", handler(signal.SIGTERM, workers_handler(None)), calls=LENT)
forbidden('the same, set over one of the program', handler(signal.SIGTERM, workers_handler(lambda *a: None)), calls=LENT)
forbidden("a handler of the program's made with functools.wraps from it", handler(signal.SIGTERM, around), calls=LENT)
forbidden('a read on another stream than the current one, which is being captured', put(world, 'capturing', 0), calls=SILENT, stream=OTHER)
forbidden('the same, CuPy', put(world, 'capturing', 0), Array, SILENT, OTHER)
forbidden('another allocator', put(world, 'backend', 'cudaMallocAsync'), calls=ASKED)
forbidden("another allocator of CuPy's", put(cupy.cuda, 'get_allocator', lambda: print), Array, ASKED)
forbidden('inside backward()', put(world, 'node', object()), calls=SILENT)
forbidden('a memory history', put(world, 'history', True), calls=ASKED)
forbidden('max_split_size_mb in force', put(world, 'settings', dict(plain, max_split_size=128 * M)), calls=ASKED)
forbidden('roundup_power2_divisions in force', put(world, 'settings', dict(plain, roundup_power2_divisions={1: 0, 64 * M: 4})), calls=ASKED)
forbidden('max_split_size_mb set, and taken back since', env('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128'), calls=LENT)
forbidden('settings not known, max_split_size_mb set', both(put(world, 'settings', None), env('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:128')),
          calls=ASKED)
forbidden('settings not known, roundup_power2_divisions set', both(put(world, 'settings', None), env('PYTORCH_ALLOC_CONF', 'roundup_power2_divisions:4')),
          calls=ASKED)
forbidden('expandable segments', both(put(world, 'expandable', True), put(world, 'settings', dict(plain, expandable_segments=True))), calls=LENT)
forbidden('inside use_mem_pool, PyTorch 2.8 and later', put(world, 'pool', threading.get_ident()), calls=LENT)


class Pooled:
    # PyTorch 2.5 to 2.7: reads, each with the binding's calls wanted, and what the program does between them
    def __init__(self, what, free=1088 * M, held=1024 * M):
        self.what, self.lib, self.got = what, new(free, 600 * M, keeps=True)[2], []
        if held:
            idle(world.A, held)
        self.before, self.inside = world.A.state()[1:], None
        torch._C._MemPoolContext = Binding
        vars(wr._idle_pools).clear()
        vars(wr._idle_pools).update(refs=None, of=None, free=None)

    def read(self, *calls):
        got = read(Tensor())
        if -1 in [k for ks in self.lib.kept for k in ks]:
            # (a read before learns where the program's threads stand: the next one knows)
            del self.lib.kept[:]
            got = read(Tensor())
        self.got.append(([c[0] for c in got[0]], list(calls), got[1]))
        return self

    def open(self):
        # (a thread opens a pool, and waits inside)
        up, self.go = threading.Event(), threading.Event()

        def run():
            with use_mem_pool(object()):
                up.set()
                self.go.wait(20)
        self.inside = threading.Thread(target=run, daemon=True)
        self.inside.start()
        up.wait(5)
        return self

    def close(self):
        if self.inside is not None:
            self.go.set()
            self.inside.join(5)
            self.inside = None
        return self

    def end(self):
        self.close()
        del torch._C._MemPoolContext
        check(all(got == want and not error for got, want, error in self.got) and world.A.state()[1:] == self.before and not wr._idle_off and not Binding.asked,
              f"4 use_mem_pool, PyTorch 2.5 to 2.7, {self.what}: {[got for got, _, _ in self.got]} (wanted {[want for _, want, _ in self.got]}), "
              f'PyTorch\'s memory {"as it was" if world.A.state()[1:] == self.before else "CHANGED"}, off: {bool(wr._idle_off)}, active_pool() asked {Binding.asked} times')


NOT, YES, ROOM = ASKED, LENT, SILENT
abi = getattr(sys, 'abiflags', None)


def pooled(own=lambda: None):
    # Whether the library's thread takes a pool of the program's own to be open, nothing remembered. own: what the program does before, and has as long as it is asked
    torch._C._MemPoolContext, wr._idle_pools.free = Binding, None
    try:
        has = own()
        return wr._idle_other_pool(torch)
    finally:
        del torch._C._MemPoolContext
        has = None


def an_object():
    return torch.cuda.memory.MemPoolContext(object())


if 't' not in (abi or ''):
    Pooled('never used').read(*YES).read(*YES).end()
    t = Pooled('the reading thread inside, before the first read')
    with use_mem_pool(object()):
        t.read(*NOT).read(*NOT)
    t.read(*YES).end()
    t = Pooled('the reading thread inside later, and out again').read(*YES)
    with use_mem_pool(object()):
        t.read(*NOT)
    t.read(*YES).end()
    Pooled('another thread inside since before the first read').open().read(*NOT).read(*NOT).close().read(*YES).end()
    Pooled('another thread inside later').read(*YES).open().read(*NOT).read(*NOT).close().read(*YES).open().read(*NOT).close().read(*YES).end()
    Pooled('another thread inside for a while between two reads').read(*YES).open().close().read(*YES).end()
    # (an object of the class that was there before would not be seen. Two references of the program's in place of PyTorch's two names: it has as many as before)
    for kept in 2, 0:
        t, names = Pooled(f'another class in its place, as after a reload, the program has {kept} references to the one before').read(*YES), [torch.cuda.memory.MemPoolContext] * kept
        pytorchs_class()
        t.read(*NOT).open().read(*NOT).close().read(*NOT).end()
        names.clear()
    gc.collect()
    # (nothing of the library's keeps the class that has gone, and its number is still a number: one that agrees with none before)
    got = [wr._idle_pools.of(), *map(type, itertools.islice(iter(wr._idle_pools.refs, None), 2))]
    check(got == [None, int, int], f'4 use_mem_pool, the class that was there before has gone: {got}')
    Pooled('reads with room', 4096 * M, 0).read(*ROOM).read(*ROOM).end()
    t, many = Pooled('another thread inside, and gc.freeze()').open(), [[] for _ in range(6000)]
    gc.freeze()
    t.read(*NOT).read(*NOT).close().read(*YES)
    gc.unfreeze()
    t.read(*YES).end()
    del many
    # (a program that has the class by a name of its own, and one that made a class from it: not known, whether a pool is open)
    t = Pooled('the class by a name of its own, that goes as a pool opens').read(*YES)
    name = [torch.cuda.memory.MemPoolContext]
    t.read(*NOT).read(*NOT).open().read(*NOT)
    name.clear()
    t.read(*NOT).close().read(*YES).end()

    class Own(torch.cuda.memory.MemPoolContext):
        pass
    t = Pooled('a class of its own made from it').read(*NOT)
    own = Own(object())
    t.read(*NOT)
    del own, Own
    gc.collect()
    t.read(*YES).end()

    # (whatever holds the object, the class has one more reference)
    class Slot:
        __slots__ = ('it',)

        def __init__(self):
            self.it = an_object()

    def in_a_frame():
        def frames():
            it = an_object()  # noqa: F841
            yield
        g = frames()
        next(g)
        return g

    def on_a_thread():
        up, go = threading.Event(), threading.Event()

        def run():
            it = an_object()  # noqa: F841
            up.set()
            go.wait(20)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        up.wait(5)
        return types.SimpleNamespace(t=t, go=go)

    def twice(inside):
        # (one namespace under both names of PyTorch's: the other one has the class no more)
        was, one = torch.cuda.memory, torch.cuda
        one.memory = one
        del was.MemPoolContext
        try:
            return pooled(an_object if inside else lambda: None)
        finally:
            one.memory, was.MemPoolContext = was, one.MemPoolContext

    def by_two_names(inside):
        torch.cuda.memory.Another = torch.cuda.memory.MemPoolContext
        try:
            return pooled(an_object if inside else lambda: None)
        finally:
            del torch.cuda.memory.Another

    def meanwhile():
        # (a pool that another thread opens while PyTorch's own references are counted)
        asked, has = gc.get_referents, []

        def opens(*what):
            if not has:
                has.append(an_object())
            return asked(*what)
        gc.get_referents = opens
        try:
            return pooled()
        finally:
            gc.get_referents = asked
            has.clear()

    def threads_object():
        held = on_a_thread()
        try:
            return pooled()
        finally:
            held.go.set()
            held.t.join(5)

    def about_to():
        # (the class in hand while the pool is still being made: no object yet, but one more reference)
        got = []
        torch.cuda.memory.MemPoolContext(got.append(pooled()))
        return got[0]

    def in_a_local():
        context = torch.cuda.memory.MemPoolContext  # noqa: F841
        return pooled()

    def traced(own):
        # (with a trace function Python before 3.13 has one more reference to each local variable)
        def traces(*a):
            return traces
        sys.settrace(traces)
        try:
            return pooled(own)
        finally:
            sys.settrace(None)

    kinds = {'an object in a container': lambda: pooled(lambda: [{'it': an_object()}]), 'in a slot': lambda: pooled(Slot), "in a generator's frame": lambda: pooled(in_a_frame),
             "in a local variable of a thread's": threads_object, 'on its own': lambda: pooled(an_object), 'three': lambda: pooled(lambda: [an_object() for _ in range(3)]),
             'with a trace function': lambda: traced(an_object), 'one module under both names': lambda: twice(True), 'two names in one module': lambda: by_two_names(True),
             'made while the places are counted': meanwhile, 'about to be made': about_to, 'none, but the class in a local variable': in_a_local}
    none = {'': pooled, 'with a trace function': lambda: traced(lambda: None), 'one module under both names': lambda: twice(False), 'two names in one module': lambda: by_two_names(False)}
    for what, f in kinds.items():
        got = [f(), pooled()]
        check(got == [True, False], f'4 use_mem_pool, {what}: a pool is open {got[0]}, after it {got[1]}')
    for what, f in none.items():
        got = f()
        check(got is False, f'4 use_mem_pool, no object, {what or "nothing else"}: a pool is open {got}')
    # (two libraries in one process that ask in the same way: neither takes the other for a pool)
    ours, two, said = wr._idle_pools, [types.SimpleNamespace(refs=None, of=None, free=None) for _ in range(2)], []
    torch._C._MemPoolContext = Binding
    for own in lambda: None, lambda: None, an_object, lambda: None:
        has = own()
        for wr._idle_pools in two:
            said.append(wr._idle_other_pool(torch))
    wr._idle_pools, has = ours, None
    del torch._C._MemPoolContext
    check(said == [False] * 4 + [True] * 2 + [False] * 2, f'4 use_mem_pool, two libraries that ask in turn, no pool, no pool, one, none: {said}')
    # (one thread inside, while another one opens and closes pools)
    on, interval, held = [True], sys.getswitchinterval(), on_a_thread()

    def comes_and_goes():
        while on[0]:
            an_object()
    other = threading.Thread(target=comes_and_goes, daemon=True)
    sys.setswitchinterval(1e-4)
    other.start()
    until, n, wrong = time.monotonic() + 1, 0, 0
    while time.monotonic() < until or n < 1000:
        n, wrong = n + 1, wrong + (pooled() is not True)
    on[0] = False
    other.join()
    sys.setswitchinterval(interval)
    held.go.set()
    held.t.join(5)
    check(not wrong, f'4 use_mem_pool, a thread inside beside one that opens and closes pools: taken for none {wrong} times of {n}')

    # (Ctrl+C at each line of the question: the next answer is right)
    def cut(k):
        at = [0]

        def traces(frame, what, _):
            if what == 'line' and frame.f_code.co_filename == wr.__file__:
                at[0] += 1
                if at[0] == k:
                    sys.settrace(None)
                    raise KeyboardInterrupt
            return traces
        sys.settrace(traces)
        try:
            wr._idle_other_pool(torch)
        except KeyboardInterrupt:
            return True
        finally:
            sys.settrace(None)
        return False

    lines, wrong = [], []
    torch._C._MemPoolContext = Binding
    for inside in (False, True):
        held = on_a_thread() if inside else None
        for k in range(1, 1000):
            wr._idle_pools.refs = wr._idle_pools.of = wr._idle_pools.free = None
            came = cut(k)
            got = wr._idle_other_pool(torch)
            if got is not inside:
                wrong.append((inside, k, got))
            if not came:
                lines.append(k - 1)
                break
        if held:
            held.go.set()
            held.t.join(5)
    del torch._C._MemPoolContext
    check(not wrong and len(lines) == 2 and min(lines) > 20, f'4 use_mem_pool, Ctrl+C at each of {lines} lines of the question: {wrong[:4] or "then answered right"}')
    # (a pool that another thread opens once the piece has been chosen, and waits inside: what the keeper compares has changed)
    t, real_snapshot = Pooled('another thread that goes inside between the choice and the request').read(*YES), torch.cuda.memory._snapshot

    def opens():
        got = real_snapshot()
        if t.inside is None:
            t.open()
        return got
    with contextlib.ExitStack() as last:
        last.callback(with_thread(Mine)())
        t.read(*YES)
        torch.cuda.memory._snapshot = opens
        last.callback(setattr, torch.cuda.memory, '_snapshot', real_snapshot)
        t.read(*NOT)
    kept = [k for ks in t.lib.kept for k in ks]
    t.close().read(*YES).end()
    check(kept[-1:] == [-2] and -4 not in kept, f'4 use_mem_pool, the keeper there: {kept}')
    # (a pool open when the keeper takes its first numbers, closed before the choice looks for one, and another one opened before the request: the numbers are the same)
    t, real_stats, real_snapshot, steps = Pooled('another thread inside at the first numbers and at the request, not between them').read(*YES), stats, torch.cuda.memory._snapshot, []

    def opens_and_closes_(d):
        steps.append((t.open, t.close, lambda: None)[min(len(steps), 2)]())
        return real_stats(d)

    def opens_another():
        got = real_snapshot()
        if t.inside is None:
            t.open()
        return got
    with contextlib.ExitStack() as last:
        last.callback(with_thread(Mine)())
        t.read(*YES)
        stats, torch.cuda.memory._snapshot = opens_and_closes_, opens_another
        t.read(*NOT)
        stats, torch.cuda.memory._snapshot = real_stats, real_snapshot
    there = t.inside is not None
    check(len(steps) == 2 and there, f'4 use_mem_pool: the numbers were asked {len(steps)} times in that read, a pool open after it {there}')
    t.close().read(*YES).end()

    def imports_nothing(beside):
        # (a program may have put a function of its own in place of __import__ that takes a lock, and read while it holds that lock, as in a module that reads as it is imported: so nothing
        # is imported on the library's thread, each time as at the program's first question. The lock is waited for up to 2 s, not for good)
        import builtins
        whole, lock, here, found, stuck, counted = builtins.__import__, threading.RLock(), threading.get_ident(), [], [], []

        def locking(name, *a, **k):
            if threading.get_ident() != here:
                found.append(name)
            got = lock.acquire(timeout=2)
            try:
                return whole(name, *a, **k)
            finally:
                lock.release() if got else stuck.append(name)
        t = Pooled(f'a read inside an import{", beside a thread" if beside else ""}')
        with contextlib.ExitStack() as last:
            if beside:
                last.callback(with_thread(Mine)())
                t.read(*YES)
            last.callback(setattr, builtins, '__import__', whole)
            builtins.__import__ = locking
            for _ in range(3):
                vars(wr._idle_pools).update(refs=None, of=None, free=None)
                with lock:
                    t.read(*YES)
                counted.append(wr._idle_pools.free is not None)
        kept = [k for ks in t.lib.kept for k in ks]
        check(not found and not stuck and all(counted) and beside == bool(kept), f"4 use_mem_pool, a read inside an import{', beside a thread' if beside else ''}: imported on the library's thread {found}, "
              f'waited for the lock in vain {stuck}, the references counted {counted}, the keeper there {bool(kept)}')
        t.end()
    imports_nothing(False)
    imports_nothing(True)
sys.abiflags = 't'
Pooled('a free-threaded Python').read(*NOT).read(*NOT).end()
if abi is None:
    del sys.abiflags
else:
    sys.abiflags = abi
forbidden("inside torch.compile's graphs", compiled, calls=SILENT)
forbidden('expandable segments, turned off since', put(world, 'expandable', True), calls=ASKED)
forbidden('settings not known, none set', put(world, 'settings', None), calls=LENT)
forbidden("a CuPy pool with a limit", put(pool, 'limit', 1 << 40), Array, ASKED)
# (the driver is asked about each block, not the pool what it is on, which CuPy 13 does not let out. So a pool over an allocator of the program's lends,
# as with CPPZARR_GPU_LEND=1, where its memory is the GPU's own)
for old in (False, True):
    for what, under, calls in (('usual', malloc_plain, LENT), ('managed', malloc_managed, ASKED), ('unknown to the driver', malloc_system, ASKED),
                               ("the GPU's own, by an allocator of the program's", lambda n: malloc_plain(n), LENT)):
        forbidden(f"a CuPy pool as in {'13' if old else '14'}, its memory {what}", put(pool, 'part', MemoryPool(None, under, old).part), Array, calls)


class Lent(Library):
    # (a read lent a block, CPPZARR_GPU_LEND=1. short: threads whose next one has too little memory)
    short = {}

    def __init__(self, dev, need, least=40 * M):
        super().__init__(dev, need, least)
        self.needed = need

    def __call__(self, reqs, order, threads, handle, lend, ptr, nbytes, holder, keep, kept, lender=None, box=None):
        if lend == -1:
            return super().__call__(reqs, order, threads, handle, lend, ptr, nbytes, holder, keep, kept, lender, box)
        self.noted((lend, nbytes))
        assert not ptr or world.A.used[ptr].n >= nbytes
        self.meanwhile.pop('block', lambda: None)()
        short = max(nbytes, self.dev.free) < self.need or self.short.pop(threading.get_ident(), False)
        if short and lender is not None and self.offers(self.least) and not (self.mute and self.mute.pop()):
            assert not ptr, 'a read lent a block asks nobody'
            return self.on_its_thread(reqs, handle, holder, keep, kept, lender, box, self.offers(self.least), 0)
        text = f'GPU: Not enough GPU memory for this read ({(self.need - nbytes) >> 20} MiB more needed, 1 MiB free, for its smallest part)' if short else ''
        return self.ends(holder, keep, kept, text, self.need, None, lender)


def lent(value, reads):
    # (a program's start, and as many reads made before)
    dev, A, _ = new(1088 * M, 600 * M, value)
    lib = wr.pybind11_read_zarr_gpu = Lent(dev, 600 * M)
    idle(A, 1024 * M)
    for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_starved, wr._lend_vain, wr._lend_refused):
        d.clear()
    for _ in range(reads):
        read(out)
    return A, lib


def hooked(cls):
    # A CuPy hook of the program's on the calling thread, which raises where it is called
    def setup():
        def called(*a, **k):
            raise AssertionError("the program's hook was called")
        h = type('H', (MemoryHook,), {n: called for n in ('alloc_preprocess', 'free_preprocess', 'free_postprocess')})()
        h.__enter__()
        return lambda: h.__exit__()
    return setup


# (CuPy's hooks are a thread's own: the library's has none of the program's)
forbidden("a CuPy pool with a hook of the caller's", hooked(Array), Array, LENT)


class TheirPool(MemoryPool):
    # A pool of a class of the program's own: none of its methods runs inside the question
    __slots__ = ()
    get_limit = total_bytes = free_bytes = lambda self: raises(KeyError("the program's pool was asked"))()


theirs = TheirPool()
forbidden("a pool of a class of the program's, made from CuPy's", put(cupy.cuda, 'get_allocator', lambda: theirs.malloc), Array, ASKED)
check(not wr._idle_shut, f"4 a pool of the program's: CuPy goes on lending: {wr._idle_shut}")


class Racing(list):
    # (what is noted, said by another thread's read just as this one looks)
    def __bool__(self):
        return True


dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
notes, wr._idle_notes = wr._idle_notes, Racing()
got = read(Tensor())
wr._idle_notes = notes
check(marks(got) == LENT and not got[1], f"4 two threads' reads that end at once, a note said by the other one: {got}")
for which in ('MemoryAllocationCallbacks', 'MemoryDeallocationCallbacks'):
    trace = types.SimpleNamespace(**{n: types.SimpleNamespace(callback_list=[print] if n == which else []) for n in ('MemoryAllocationCallbacks', 'MemoryDeallocationCallbacks')})
    forbidden(f"a callback among PyTorch's {which}", put(sys.modules, 'torch.cuda._gpu_trace', trace), calls=ASKED)
forbidden("PyTorch's callbacks, none set", put(sys.modules, 'torch.cuda._gpu_trace', types.SimpleNamespace(
    MemoryAllocationCallbacks=types.SimpleNamespace(callback_list=[]), MemoryDeallocationCallbacks=types.SimpleNamespace(callback_list=[]))), calls=LENT)
dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
got = []
t = type('TMonitor', (threading.Thread,), {'__module__': 'tqdm._monitor', 'run': lambda self: got.append(read(Tensor()))})()
t.start()
t.join()
check(marks(got[0]) == SILENT and not got[0][1] and not world.asks, f"4 a read made on another thread, tqdm's own: {got[0]}")
for stream, where in ((1, 'A'), (OTHER, 'B')):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    B = world.B.state()
    got = read(Tensor(), stream)
    check(marks(got) == LENT and not got[1] and (lib.out[-1][0] == 1) == (where == 'A') and not A.used and world.B.state() == B and lib.asked[-1][0] == stream,
          f"4 a read on stream {stream}: {got[0]}, from the memory of {'the default stream' if lib.out[-1][0] else 'that stream'}")
# (PyTorch holds less than the smallest offer in all: no snapshot is made)
dev, A, lib = new(64 * M + 60 * M, 600 * M)
world.B = Allocator(Device(0, 500))
idle(A, 60 * M)
got, said = told(lambda: read(Tensor()))
check(marks(got) == ASKED and not world.asks and 'PyTorch holds 60 MiB idle' in said, f'4 60 MiB idle in all: {got}, asked {world.asks}, {said!r}')
# (a read with room: nothing of all this runs but _idle_lender, which looks at what belongs to the calling thread)
dev, A, lib = new(1088 * M, 600 * M)
wr._lend_env()
looks, were = [], {k: v for k, v in vars(wr).items() if k.startswith('_idle_') and callable(v)}
for k, v in were.items():
    setattr(wr, k, lambda *a, _k=k, _v=v: (looks.append(_k), _v(*a))[1])
got = [read(Tensor()) for _ in range(2)]
quiet = list(looks)
vars(wr).update(were)
check(quiet == ['_idle_lender', '_idle_read'] * 2 and [marks(g) for g in got] == [SILENT] * 2, f'6 a read with room looks at nothing: {quiet}')


# ---- The question itself
# L: Ctrl+C at each line of lend and of back, on the library's thread: the read goes on to its end, the block is back, and the interrupt is
# raised as the library returns; and an exception of each kind raised there: nothing left out, and the read goes on. Nothing imports, asks for
# current_thread() or writes to stderr there
def on_its_lines(f, at, out, pieces=(1024 * M,)):
    # (a read, with f() called at the at-th line of the wrapper's on the library's thread: whether it got there, and what the read did)
    dev, A, lib = new(64 * M + sum(pieces), 600 * M)
    idle(A, *pieces)
    before, n, came, keep = A.state(), 0, [], None

    def step(frame, event, arg):
        nonlocal n
        if frame.f_code.co_filename != wr.__file__:
            return None
        if event == 'line' and not came:
            n += 1
            if n == at:
                came.append((frame.f_code.co_name, frame.f_lineno))
                f()
        return step
    lib.meanwhile = {'ask': lambda: sys.settrace(step)}
    try:
        got = read(out)
    except Exception as e:
        got = list(lib.calls), f'{type(e).__name__}: {e}'
    state = len(A.used), gc.isenabled(), len(world.relaxed), len(hooks()), A.state() == before, len(wr._kept_after_lost_work), len(wr._lend_lost)
    gc.enable()
    return came, got, state


def raises(e):
    def f():
        raise e
    return f


for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    for what, f, pieces in (('Ctrl+C', _thread.interrupt_main, (1024 * M,)), ('Ctrl+C, a smaller piece', _thread.interrupt_main, (400 * M, 300 * M)),
                            ('OutOfMemoryError', raises(OutOfMemoryError('raised in it')), (1024 * M,)), ('KeyboardInterrupt itself', raises(KeyboardInterrupt('raised in it')), (1024 * M,)),
                            ('Ctrl+C, PyTorch 2.5 to 2.7', _thread.interrupt_main, (1024 * M,)))[:5 if name == 'PyTorch' and 't' not in (abi or '') else 4]:
        wrong, k = [], 0
        if '2.5' in what:
            torch._C._MemPoolContext, wr._idle_pools.refs = Binding, None
        for k in range(1, 5000):
            # (in each read PyTorch's own references are counted once more, with a trace function: Python before 3.13 has one more reference to each local variable then)
            wr._idle_pools.free = None
            came, got, state = on_its_lines(f, k, out, pieces)
            if not came:
                break
            # (at most of its lines the same answer; where back is cut short the stand-in, which calls it once, says so: python/lender.h calls it again, gpu_lender.py)
            error = 'KeyboardInterrupt' in got[1] if 'Ctrl' in what else not got[1] or 'raised in it' in got[1]
            if not error or (state != (0, True, 0, 0, True, 0, 0) and not ('Ctrl' not in what and 'raised in it' in got[1])):
                wrong.append((came, got, state))
        vars(torch._C).pop('_MemPoolContext', None)
        check(40 < k < 4999 and not wrong and marks(got) == LENT, f'L {name}, {what} at each of {k - 1} lines on the library\'s thread: not as wanted after {len(wrong)} {wrong[:3]}')
    # (what the library's thread calls; also with PyTorch 2.5 to 2.7, where it counts the references to PyTorch's class)
    import builtins
    for pools in (False, True)[:2 if name == 'PyTorch' and 't' not in (abi or '') else 1]:
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        if pools:
            torch._C._MemPoolContext, wr._idle_pools.refs, wr._idle_pools.free = Binding, None, None
        calls, whole, whole_current, err = [], builtins.__import__, threading.current_thread, io.StringIO()

        def of_that_thread(what, f):
            return lambda *a, **k: (threading.get_ident() != MAIN and calls.append(what), f(*a, **k))[1]
        builtins.__import__, threading.current_thread = of_that_thread('import', whole), of_that_thread('current_thread', whole_current)
        # (and a module looked for, as by importlib or a module's own __getattr__)
        search = types.SimpleNamespace(find_spec=lambda name, *a: threading.get_ident() != MAIN and calls.append(f'search for {name}') or None)
        sys.meta_path.insert(0, search)
        os.environ['CPPZARR_GPU_PROFILE'] = '1'
        try:
            with contextlib.redirect_stderr(err):
                lib.meanwhile = {'back': lambda: calls.append(err.getvalue())}
                got = read(out)
        finally:
            builtins.__import__, threading.current_thread = whole, whole_current
            sys.meta_path.remove(search)
            del os.environ['CPPZARR_GPU_PROFILE']
            vars(torch._C).pop('_MemPoolContext', None)
        check(marks(got) == LENT and calls == [''] and 'borrowed 600 MiB' in err.getvalue() and (not pools or wr._idle_pools.free is not None),
              f"L {name}{', PyTorch 2.5 to 2.7' if pools else ''}, imports, current_thread() and lines on stderr on the library's thread: {calls}"
              + (', the references NOT counted' if pools and wr._idle_pools.free is None else ''))


# ---- An allocator whose functions are not as known: the read goes as with 0, that allocator is not asked again, one warning a process and allocator, after the
# call and with everything back; where warnings are errors, none. Out of memory and the like: nothing lent, no warning, asked again
def not_known(what, out, where, name, e, error, quiet=False):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    before, was, seen = A.state(), getattr(where, name, None), []

    def shown(*a, **k):
        seen.append((str(a[0]), a[1].__name__, a[2], len(A.used), gc.isenabled(), threading.get_ident() == MAIN))
    if e is None:
        delattr(where, name)
    else:
        setattr(where, name, lambda *a: raises(e)())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error' if error else 'always')
            showwarning, warnings.showwarning = warnings.showwarning, shown
            got = [read(out), read(out)]
            asked = len(lib.asked)
            if hasattr(os, 'fork') and not error:
                # (a forked child: stays off, and is not warned of again)
                with warnings.catch_warnings():
                    # (Python's own, that a process with threads forks)
                    warnings.simplefilter('ignore')
                    pid = os.fork()
                if not pid:
                    del seen[:]
                    warnings.simplefilter('always')
                    os._exit(int(marks(read(out)) != (ASKED if quiet else SILENT) or bool(seen)))
                child = os.waitpid(pid, 0)[1]
            else:
                child = 0
            warnings.showwarning = showwarning
    finally:
        setattr(where, name, was)
    module = type(out).__module__
    after = read(out)
    # (and the other library's allocator, which goes on lending)
    hidden, sys.modules['cupy'] = sys.modules.get('cupy'), cupy
    other = read((Array if module == 'torch' else Tensor)())
    if hidden is None:
        del sys.modules['cupy']
    fine = [marks(g) for g in got] == ([ASKED, ASKED] if quiet else [ASKED, SILENT]) and not any(g[1] for g in got) and A.state()[1:] == before[1:] and not wr._idle_notes and child == 0
    warned = [] if quiet or error else [(f'cppzarr: borrowing idle GPU memory from {wr._IDLE_NAMES[module]} on GPU 0 failed (', 'RuntimeWarning', __file__, 0, True, True)]
    check(fine and [(s[0][:len(warned[0][0])], *s[1:]) for s in seen] == warned and asked == 1 + quiet and marks(after) == (LENT if quiet else SILENT) and marks(other) == LENT and
          (error or quiet or 'and is off for this process; reads go on without it.' in seen[0][0]), f"K {module}, {what}{', warnings are errors' if error else ''}: {got}, asked {asked} times, warned {seen}, "
          f'the child {child}, once it is mended {after}, the other library {other}')


for error in (False, True):
    sys.modules.pop('cupy', None)
    not_known('a private function missing', Tensor(), torch._C, '_cuda_memoryStats', None, error)
    not_known("one missing that is asked before the call", Tensor(), torch._C, '_current_autograd_node', None, error)
    not_known('one with other arguments', Tensor(), torch.cuda.memory, '_snapshot', TypeError('takes 2 positional arguments'), error)
    not_known('a snapshot without a field', Tensor(), torch.cuda.memory, '_snapshot', KeyError('segments'), error)
    not_known('one with other arguments, as the block is asked for', Tensor(), torch._C, '_cuda_cudaCachingAllocator_raw_alloc', TypeError('takes 3 positional arguments'), error)
    not_known('out of memory', Tensor(), torch.cuda.memory, '_snapshot', OutOfMemoryError('CUDA out of memory'), error, True)
    not_known('a RuntimeError of the allocator', Tensor(), torch._C, '_cuda_memoryStats', RuntimeError('not now'), error, True)
    sys.modules['cupy'] = cupy
    not_known('a function missing', Array(), MemoryPool, 'free_bytes', None, error)
    not_known('one with other arguments', Array(), MemoryPool, 'total_bytes', TypeError('takes 0 positional arguments'), error)
    not_known('out of memory', Array(), MemoryPool, 'malloc', OutOfMemory('out of memory'), error, True)
# (CPPZARR_GPU_LEND=1, a request before the call: of this wrapper's own lines the same; from the program's code, which runs on the calling thread, as ever)
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    for whose in ('ours', "the program's"):
        # (an output of CuPy's: PyTorch, which is loaded, then lends before the call)
        A, lib = lent('1', 1)
        where, attr = (torch._C, '_cuda_cudaCachingAllocator_raw_alloc') if name == 'PyTorch' else (cupy.cuda, 'alloc')
        was = getattr(where, attr)
        # (ours: a call that C code refuses, with no frame of its own)
        setattr(where, attr, functools.partial(int, 1, 2, 3) if whose == 'ours' else lambda *a, f=was: (raises(TypeError('in the program')) if threading.get_ident() == MAIN else f)(*a))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter('always')
            got = [read(out), read(out)]
        setattr(where, attr, was)
        after = read(out)
        check(len(seen) == (whose == 'ours') and list(wr._idle_shut) == [(type(out).__module__, 0)] * (whose == 'ours') and not A.used and
              after[0][-1][1] == (0 if whose == 'ours' and name == 'PyTorch' else 600 * M) and
              all((marks(g)[-1], g[0][-1][1]) == ((0, 600 * M) if name == 'CuPy' else ('lent', 600 * M) if whose != 'ours' else (-1, 0)) for g in got), f'K {name}, CPPZARR_GPU_LEND=1, a TypeError of a line of {whose}: {got}, warned {[str(s.message) for s in seen]}, then {after}')
        wr._idle_shut.clear()


# ---- W4: a forked child borrows, also where the parent has three threads that wait, which Python goes on counting in the child, and one of the parent's own
# that is there stops the parent
if hasattr(os, 'fork'):
    for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
        if name == 'CuPy':
            sys.modules['cupy'] = cupy
        else:
            sys.modules.pop('cupy', None)
        for threads in (0, 3):
            go, rest = threading.Event(), [threading.Thread(target=lambda: go.wait(20), daemon=True) for _ in range(threads)]
            for t in rest:
                t.start()
            dev, A, lib = new(1088 * M, 600 * M)
            idle(A, 1024 * M)
            wr._idle_off['cupy', 0], wr._lend_misfits[0], wr._idle_notes[:] = True, 1, ['a note of the parent']
            r, w = os.pipe()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                pid = os.fork()
            if not pid:
                try:
                    said = [wr._idle_off, wr._lend_misfits, wr._idle_notes] == [{}, {}, []]
                    # (as of this process, whose main thread it is)
                    first = marks(read(out))
                    t = threading.Thread(target=lambda: go.wait(20), daemon=True)
                    t.start()
                    beside = marks(read(out))
                    go.set()
                    t.join()
                    until = time.monotonic() + 5
                    while _thread._count() > wr._idle_gone and time.monotonic() < until:
                        os.sched_yield()
                    os.write(w, repr((said, first, beside, marks(read(out)))).encode())
                finally:
                    os._exit(0)
            os.close(w)
            with os.fdopen(r) as f:
                got = f.read()
            os.waitpid(pid, 0)
            wr._idle_off.clear()
            del wr._idle_notes[:]
            parent = marks(read(out))
            go.set()
            for t in rest:
                t.join()
            check(got == repr((True, LENT, ASKED, LENT)) and parent == (ASKED if threads else LENT), f'W4 {name}, a child forked beside {threads} waiting threads: at once, beside a thread of its own, '
                  f'and after it: {got}; the parent {parent}')

# ---- W6: which stream and GPU the block is asked for
for name, cls in (('PyTorch', Tensor), ('CuPy', Array)):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    dev, A, lib = new(1088 * M, 600 * M)
    world.gpu = 1
    current.context = 2
    idle(A, 1024 * M)
    current.context = 1
    before = A.state()
    x = cls()
    x.at, x.device = 2 << 30, types.SimpleNamespace(index=1) if cls is Tensor else CupyDevice(1)
    x.__cuda_array_interface__ = dict(Array.__cuda_array_interface__, data=(2 << 30, False))
    world.where.clear()
    was = current.state()
    got = read(x)
    check(marks(got) == LENT and world.where == {2} and A.state() == before and current.state() == was and lib.asked[0][1:3] == (2, 1),
          f'W6 {name}, an output on GPU 1, GPU 0 current: {got}, asked in the contexts {world.where}, the library named {lib.asked[0][:3]}')
own_current, torch.cuda.current_stream = torch.cuda.current_stream, lambda *a: types.SimpleNamespace(cuda_stream=OTHER)
sys.modules.pop('cupy', None)
for stream in (None, OTHER, 0):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    B = world.B.state()
    got = read(Tensor(), stream)
    on = OTHER if stream is None else stream
    check(marks(got) == LENT and lib.asked[0][0] == on and lib.out[-1][0] == int(on == 0) and world.B.state() == B, f'W6 PyTorch, inside "with stream(s)", stream={stream}: {got}, on {lib.asked[0][0]}')
torch.cuda.current_stream = own_current
sys.modules['cupy'] = cupy
for handle, want in ((0, LENT), (1, LENT), (2, ASKED), (0x77, ASKED)):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    Driver.streams[0x77] = 1
    mine = Stream(handle, 0).use()
    del world.asks[:]
    got = read(Array())
    same = current.streams[0] is mine
    Stream.null.use()
    Driver.streams.clear()
    check(marks(got) == want and same and lib.asked[0][0] == handle and (want == LENT or not world.asks), f'W6 CuPy, stream {handle:#x} current: {got}, the pool asked {world.asks}, on {lib.asked[0][0]:#x}')

# ---- B: a batch passes the lender as a single read: one library call for each order of its outputs, each short one asks once, the first one's block back
# before the second asks, and from the allocator of the call's own first output
for name, cls in (('PyTorch', Tensor), ('CuPy', Array)):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)

    class Turned(cls):
        # (an output in F order)
        __module__ = cls.__module__
        __cuda_array_interface__ = dict(Array.__cuda_array_interface__, strides=(1, 1, 8))

        def stride(self):
            return (1, 1, 8)
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, 'a.zarr')
    cppzarr.write_zarr(path, np.zeros((1, 8, 8), np.uint8), order='C')

    def batch(n, orders, act=None):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        before, lib.meanwhile = A.state(), act or {}
        outs = [(Turned if orders and i % 2 else cls)() for i in range(n)]
        try:
            got = cppzarr.read_zarr_batch([(path, None, None, x) for x in outs])
            error = '' if all(x is y for x, y in zip(got, outs)) else 'other outputs'
        except KeyboardInterrupt:
            error = 'KeyboardInterrupt'
        return [c[0] for c in lib.calls], error, A.state() == before and gc.isenabled() and not world.relaxed and not wr._kept_after_lost_work, [o[0] for o in lib.out], len(lib.asked), len(wr._idle_notes)
    for n in (1, 8, 64):
        for orders in (False, True)[:n]:
            got = batch(n, orders)
            check(got == (LENT * (1 + orders), '', True, [0, 1] * (1 + orders), 1 + orders, 0), f"B {name}, a batch of {n} regions, {'both orders' if orders else 'one order'}: calls {got[0]}, {got[1:]}")
            cut = [batch(n, orders, {at: _thread.interrupt_main}) for at in ('ask', 'lent', 'back')]
            check(cut == [(LENT, 'KeyboardInterrupt', True, [0, 1], 1, 0)] * 3, f"B {name}, a batch of {n} regions, {'both orders' if orders else 'one order'}, Ctrl+C before, with and after the block: {cut}")
    # (Ctrl+C at each line on the library's threads of its two calls: raised as that call returns, and no call after it)
    wrong, k = [], 0
    for k in range(1, 5000):
        came, n = [], 0

        def step(frame, event, arg):
            global n
            if frame.f_code.co_filename != wr.__file__:
                return None
            if event == 'line' and not came:
                n += 1
                if n == k:
                    came.append(frame.f_lineno)
                    _thread.interrupt_main()
            return step
        got = batch(8, True, {'ask': lambda: sys.settrace(step)})
        if not came:
            break
        if got[1:3] != ('KeyboardInterrupt', True) or (got[0], got[4]) not in ((LENT, 1), (LENT * 2, 2)):
            wrong.append((came, got))
    check(40 < k < 4999 and not wrong and got[0] == LENT * 2, f'B {name}, a batch in orders orders, Ctrl+C at each of {k - 1} lines on the library\'s thread: {len(wrong)} {wrong[:2]}')
    shutil.rmtree(folder, ignore_errors=True)
# (outputs of both libraries: the call's own first one says who is asked, though outs holds all, in the batch's order)
sys.modules['cupy'] = cupy
mixed = {}
for outs in ((Tensor(), Array()), (Array(), Tensor())):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    del world.asks[:]
    wr._read_gpu([('a.zarr', None, None, x) for x in outs], 'C', 1, None)
    mixed[type(outs[0]).__module__] = [c[0] for c in lib.calls], sorted(set(world.asks)), lib.asked[0][4], len(A.used)
check(mixed == {'torch': (LENT, ['block', 'snapshot'], 0, 0), 'cupy': (LENT, ['pool'], 1, 0)}, f'B a batch of outputs of both libraries, the first one {mixed}')


# ---- W8: CPPZARR_GPU_LEND=1, a read lent nothing before its call asks in the middle, wherever there is an offer (when: 1). 544 MiB needed, 64 for its smallest
# part, 24 free: from one idle piece of 504 MiB or of 300, the pool as it was and not emptied; 40 + 40 is of no use, nor is a pool with a limit: then the
# pool is emptied and the read made again, as ever, with nobody to ask. A write asks nothing
def full(kind, pieces, how='', cut=None):
    dev, A, _ = new((sum(pieces) + 24) * M, 544 * M, '1')
    lib = wr.pybind11_read_zarr_gpu = Lent(dev, 544 * M, 64 * M)
    for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_starved, wr._lend_vain, wr._lend_refused):
        d.clear()
    held = [A.malloc(p * M) for p in pieces]
    for a in held:
        A.free(a)
    pool.limit = 1 << 40 if how == 'limit' else 0
    undo = hooked(None)() if how == 'hook' else lambda: None
    before, lib.meanwhile = A.state(), {cut: _thread.interrupt_main} if cut else {}
    try:
        got = read(Tensor() if kind == 'PyTorch' else Array())
    finally:
        undo()
        pool.limit = 0
    return got, A.state() == before, A.emptied, len(A.used), [a[4:] for a in lib.asked]


for kind in ('PyTorch', 'CuPy'):
    if kind == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    for pieces, how, want in (((504,), '', 476), ((300, 300), '', 272), ((300, 300), 'hook', 272), ((40, 40), '', 0), ((504,), 'limit', 0)):
        if how and kind == 'PyTorch':
            continue
        got, same, emptied, used, asked = full(kind, pieces, how)
        borrowed = want and got[0][-1] == ('lent', want * M) and got[0][0] == (0, 0) and same and not emptied and not got[1]
        check((borrowed if want else 'lent' not in marks(got) and emptied and marks(got).count('no') == 1) and not used and asked == [(int(kind == 'CuPy'), 1)],
              f'W8 {kind}, {pieces} MiB idle {how}: {got}, the pool {"as before" if same else "CHANGED"}, emptied {emptied} times, blocks out {used}, asked {asked}')
        if want:
            cuts = [full(kind, pieces, how, cut) for cut in ('ask', 'lent', 'back')]
            check(all('KeyboardInterrupt' in c[0][1] and marks(c[0])[-1] == 'lent' and c[1:4] == (True, 0, 0) for c in cuts) and not any(len(t.flying) or len(t.queue) for t in wr._lend_turns.values()),
                  f'W8 {kind}, {pieces} MiB idle {how}, Ctrl+C before, with and after the block: {cuts}')
    # (beside a block nobody is asked: the lender is of the run without one)
    out = Tensor() if kind == 'PyTorch' else Array()
    A, lib = lent('1', 1)
    wr.pybind11_read_zarr_gpu, seen, whole = (lambda *a: (seen.append((a[4], a[6] >> 20, len(a) > 10 and a[10] is not None)), whole(*a))[1]), [], lib
    wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
    check(seen == [(0, 600, False)], f'W8 {kind}, a read lent a block before its call: (lend, MiB, asks) {seen}')
sys.modules['cupy'] = cupy


# 5
class Pending(Allocator):
    # (memory that another stream had used comes back as the allocator is asked)
    late = None

    def malloc(self, n):
        if self.late:
            self.free(self.late)
            self.late = None
        return super().malloc(n)


dev, A, lib = new(1064 * M, 900 * M, cls=Pending)
idle(A, 1000 * M)
A.late, err = A.malloc(300 * M), io.StringIO()
with contextlib.redirect_stderr(err):
    got = [read(Tensor()) for _ in range(2)]
check([marks(g) for g in got] == [LENT] * 2 and not A.used and not err.getvalue() and dev.asked == 1,
      f'5 memory of another stream that comes back meanwhile: {got} {err.getvalue()}')


# 5: PyTorch's cache switched off as the program runs: no idle memory, whether the device has room for the request or not, and
# borrowed from again once it is on
for served in (False, True):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    world.uncached, before, err, got = {}, A.state(), io.StringIO(), []
    if served:
        # (the device has room for the request by the time PyTorch makes it: another program's memory has come back)
        dev.alloc = lambda n: (setattr(dev, 'free', max(dev.free, 700 * M)), Device.alloc(dev, n))[1]
    with contextlib.redirect_stderr(err):
        got.append(read(Tensor()))
        out_now, asked = dict(world.uncached), dev.asked
        world.uncached, dev.free, lib.own = None, 64 * M, 0
        got.append(read(Tensor()))
    check([marks(g) for g in got] == [ASKED, LENT] and not any(g[1] for g in got) and not out_now and not err.getvalue() and A.state()[1:] == before[1:], f"5 PyTorch's cache switched off, the device {'serves' if served else 'refuses'} the request: {got}, the device asked {asked} times, blocks out {len(out_now)}, said {err.getvalue()!r}")

# 6: a damaged file, read while nvCOMP's start was short (its item 4 True, no seconds): the library's error, and no second read
dev, A, lib = new(4096 * M, 600 * M)
idle(A, 1024 * M)


def damaged(reqs, order, threads, handle, lend, ptr, nbytes, holder, keep, kept, *asks):
    lib.calls.append((lend, nbytes))
    holder.extend([None, False, ('GPU read: chunk 3 is damaged', 0, 0, 0, True, False) + NOBODY[:bool(asks)]])
    return holder[2]


damaged.calls, damaged.out, wr.pybind11_read_zarr_gpu = lib.calls, lib.out, damaged
got = read(Tensor())
check([c[0] for c in got[0]] == [-1] and 'chunk 3 is damaged' in got[1], f"6 a damaged file, nvCOMP's start short: {got}")

# 7: Ctrl+C at every point where Python raises one in the wrapper's own functions (one entered or left, a C function returned), one a read, the
# exception kept by the program, as an interactive session keeps its last one: no block is out. A block taken at once, one searched for among
# smaller pieces, one that the library finds too small, and with CPPZARR_GPU_LEND=1
def interrupted(k, out, pieces, fail, value):
    # (one read with an interrupt at its k-th point: where, the blocks still out, whether the rest is as before, whether it was raised, and
    # the binding's calls)
    dev, A, lib = new(1088 * M, 600 * M, value)
    idle(A, *pieces)
    if value:
        lib = wr.pybind11_read_zarr_gpu = Lent(dev, 600 * M)
    # (CuPy's current stream as use() sets it: one on which it lends)
    mine = Stream(77 if value else 0, 0).use()
    lib.fail, n, came, keep, before = fail, 0, [], None, (A.state()[1:], current.state())

    def prof(frame, event, arg):
        nonlocal n
        if came or event in ('c_call', 'c_exception') or frame.f_code.co_filename != wr.__file__:
            return
        n += 1
        if n == k:
            came.append((frame.f_code.co_name, event if event != 'c_return' else getattr(arg, '__name__', '')))
            raise KeyboardInterrupt(f'point {k}')
    # (Python drops an interrupt that comes as it closes a generator
    # that was not run to its end, as any()'s, with a line on stderr)
    hook, sys.unraisablehook = sys.unraisablehook, lambda u: None
    sys.setprofile(prof)
    try:
        wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
    except KeyboardInterrupt as e:
        keep = e
    finally:
        sys.setprofile(None)
        sys.unraisablehook = hook
    # (without the GIL, an object let go on another thread ends at this one's next call)
    time.sleep(0)
    fine = gc.isenabled() and not world.relaxed and (value or A.state()[1:] == before[0]) and current.state() == before[1] and current.streams[0] is mine
    Stream.null.use()
    gc.enable()
    del world.relaxed[:]
    return came, len(A.used), fine, keep is not None, list(lib.calls)


# (Lent is made below)
interrupted_cases = [('a block of the whole need', (1024 * M,), None, None), ('the size searched for', (520 * M, 300 * M), None, None),
                     ('a block of no use', (1024 * M,), 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free, for its smallest part)', None),
                     ('CPPZARR_GPU_LEND=1', (1024 * M,), None, '1')]


def left():
    return [(len(t.flying), len(t.queue)) for t in wr._lend_turns.values()]


def counted():
    # (without the GIL, a look at the threads' frames can keep what their functions hold)
    world.frames += 1
    return frames()


frames = sys._current_frames
world.leaving, entered, whole_leave, main = False, [], wr._Lend.leave, threading.get_ident()


def interrupted_leave(self):
    if world.leaving and threading.get_ident() == main:
        world.leaving = False
        entered.append(self.queued)
        raise KeyboardInterrupt('as leave() is entered')
    return whole_leave(self)


for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    for what, pieces, fail, value in interrupted_cases:
        wrong, points, raised = [], 0, 0
        for points in range(1000):
            came, blocks, fine, kept, calls = interrupted(points + 1, out, pieces, fail, value)
            if not came:
                break
            raised += kept
            if blocks or not fine:
                wrong.append((came[0], blocks, fine))
        # (calls: those of the last run, which no interrupt came to: it borrowed)
        lent_mb = max(n >> 20 for _, n in calls)
        check(20 < points < 999 and points - 10 <= raised and not wrong and (400 <= lent_mb < 600 if len(pieces) > 1 else lent_mb >= 600),
              f'7 {name}, {what} ({lent_mb} MiB): Ctrl+C at each of {points} points, the exception kept ({raised}): a block out, or not as before, after {len(wrong)} {wrong[:3]}')
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'PyTorch':
        sys.modules.pop('cupy', None)
    else:
        sys.modules['cupy'] = cupy
    # (no reads before: the library asks nobody, another call having the thread, and the block comes with the run once more, in line; or it is asked)
    for value, then, before, mute in ((None, None, 0, 0), (None, None, 1, 0), ('1', '1', 0, 6), ('1', '1', 0, 0), ('1', '1', 1, 0), ('1', None, 0, 6), ('1', None, 0, 0), ('1', None, 1, 0)):
        A, lib = lent(then, before + 1 if then else 0)
        want = read(out)
        A, lib = lent(value, before)
        wr._Lend.leave = interrupted_leave
        del entered[:]
        world.leaving = True
        lib.mute = [mute] if mute else []
        first = read(out)
        world.leaving = False
        now, stays = len(A.used), left()
        if value and not then:
            os.environ.pop('CPPZARR_GPU_LEND')
            wr._lend_off = None
        second = read(out)
        wr._Lend.leave = whole_leave
        came = ('KeyboardInterrupt' in first[1] and entered == [bool(mute)] and stays == [(0, 0)]) if value else not (entered or first[1] or stays)
        check(came and now == 0 and second == want and not want[1] and want[0][-1][1] == 600 * M and not A.used and gc.isenabled(),
              f"7 {name}, CPPZARR_GPU_LEND {value or 'unset'}, {before} reads before{', nobody asked' if mute else ''}, Ctrl+C as leave() is entered (it was {len(entered)} times): {first}, left "
              f"behind (under way, in line) {stays}, blocks out {now}; the next read, {then or 'unset'}: {second}, without an interrupt {want}")
    for before in (0, 1) * 5:
        A, lib = lent('1', before)
        lib.mute = [] if before else [6]
        wr._Lend.leave, wr.time = interrupted_leave, time
        del entered[:]
        got, took, waited = [], [], []

        def other():
            began, inside = time.monotonic(), (threading.get_ident(), dict(wr._lend_inside))
            try:
                wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
                got.append('')
            except BaseException as e:
                got.append(f'{type(e).__name__}: {e} (noted before it: {inside})')
            took.append(time.monotonic() - began)
        world.frames, sys._current_frames = 0, counted
        behind = threading.Thread(target=other, daemon=True)

        def meanwhile():
            # (inside the first read, which holds the block: the other one starts, and lines up)
            behind.start()
            until = time.monotonic() + 20
            while time.monotonic() < until and not any(c.owner is not wr._lend_me() for t in wr._lend_turns.values() for c in t.queue.copy()):
                time.sleep(0.001)
            waited.append(time.monotonic() < until)
            lib.calls.append('the other is in line')
            world.leaving = True
        if before:
            lib.meanwhile['block'] = meanwhile
        else:
            # (the first read of its kind holds its block in its second run)
            lib.meanwhile['block'] = lambda: lib.meanwhile.update(block=meanwhile)
        first = read(out)
        behind.join(20)
        world.leaving = False
        wr._Lend.leave, wr.time, sys._current_frames = whole_leave, clock, frames
        after = lib.calls[lib.calls.index('the other is in line') + 1:] if 'the other is in line' in lib.calls else None
        check('KeyboardInterrupt' in first[1] and entered == [before == 0] and waited == [True] and got == [''] and took[0] < 10 and after == [(0, 600 * M)] and
              not A.used and left() == [(0, 0)] and not world.frames,
              f"7 {name}, CPPZARR_GPU_LEND 1, {before} reads before, two threads, Ctrl+C as the first one's leave() is entered: {first[1]}, the other in line "
              f"{waited}, its calls {after}, its error {got}, {'at once' if took and took[0] < 10 else f'NOT DONE: {took}'}, left behind (under way, in line) {left()}, frames asked for {world.frames} times")


# 7: Ctrl+C, or an error, just as the end of a call whose work may still run pauses lending on its GPU, CPPZARR_GPU_LEND=1: the GPU is
# paused before the call leaves the line, since the next one in it then asks its allocator, whose frees would wait for that work; and
# where it cannot be paused at all, the block is kept and the call leaves the line all the same
class Ending:
    device, turn = 0, None

    def give(self, lost=False, said=False):
        ending.append(('block', lost, said))

    def leave(self):
        ending.append('left')


def loses(device):
    if raises:
        raise raises.pop()
    ending.append('paused')


ending, lose = [], wr._lend_lose
wr._lend_lose = loses
for raises in ([], [KeyboardInterrupt()], [MemoryError()], [MemoryError(), MemoryError()]):
    what, n = ', '.join(type(e).__name__ for e in raises) or 'nothing', len(raises)
    del ending[:]
    a = Ending(), [[f'GPU: {wr._WORK_MAY_RUN[0]}', 1, 0, False]], False, None, []
    try:
        wr._lent_end(*a)
    except BaseException:
        with contextlib.suppress(MemoryError):
            wr._lent_end(*a, True)
    check(ending == ['paused'] * (n < 2) + [('block', True, True), 'left'], f'7 the end of a call whose work may still run, {what} raised as its GPU is paused: {ending}')
wr._lend_lose = lose

# 7: a block of a class of CuPy's without a free() of its own goes back as it is let go
sys.modules['cupy'] = cupy
A, lib = lent(None, 1)
del sys.modules['cupy.cuda.memory'].PooledMemory
got = read(Array())
sys.modules['cupy.cuda.memory'].PooledMemory = PooledMemory
check(not got[1] and got[0][-1] == ('lent', 600 * M) and not A.used, f"7 CuPy, a block with no free() of its own: {got}, blocks out {len(A.used)}")


# 7: a read that an allocator's own work makes, as a program's memory hook can: it borrows nothing, and the read it came in goes on
A, lib = lent(None, 1)
whole_malloc, inner = MemoryPool.malloc, []


def malloc_reads(self, n):
    MemoryPool.malloc = whole_malloc
    at = len(world.lib.calls)
    wr._read_gpu([('a.zarr', None, None, Array())], 'C', 1, None)
    inner.extend(c[0] for c in world.lib.calls[at:])
    return self.malloc(n)


world.lib, MemoryPool.malloc = wr.pybind11_read_zarr_gpu, malloc_reads
got = read(Array())
MemoryPool.malloc = whole_malloc
check(inner == [-1] and not got[1] and not A.used and gc.isenabled(), f"7 CuPy, a read inside the pool's own work: {inner}; the read around it {got}")


# 7: CPPZARR_GPU_LEND=1, a read under way on a thread that the raw _thread module or C++ code started, whose block another read
# waits for: it is not taken for ended, however often the other looks; and an entry of such a thread that has ended is
def raw(f):
    done = threading.Event()
    _thread.start_new_thread(lambda: (f(), done.set()), ())
    return lambda: done.wait(20)


def native(f):
    thread, callback = ctypes.c_ulong(), ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)(lambda p: (f(), None)[1])
    lib = ctypes.CDLL(None)
    lib.pthread_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.pthread_join.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
    assert lib.pthread_create(ctypes.byref(thread), None, ctypes.cast(callback, ctypes.c_void_p), None) == 0
    return lambda: lib.pthread_join(thread, None) == 0 and callback is not None


out = Tensor()
for start in (raw,) if sys.platform == 'win32' else (raw, native):
    A, lib = lent('1', 1)
    t, wr.time, holds, looks = wr._lend_turn(0), time, threading.Event(), []
    real_prune = wr._lend_prune
    wr._lend_prune = lambda *a: (looks.append(threading.get_ident()), real_prune(*a))[1]

    def meanwhile():
        # (until the other read has looked 5 times)
        holds.set()
        until = time.monotonic() + 20
        while time.monotonic() < until and looks.count(main) < 5:
            time.sleep(0.001)
        lib.calls.append('the first ends')
    lib.meanwhile['block'] = meanwhile
    ended = start(lambda: wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None))
    holds.wait(20)
    wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
    ends, calls = ended(), lib.calls[lib.calls.index('the first ends') - 1:]
    check(ends and looks.count(main) >= 5 and calls == [(0, 600 * M), 'the first ends', (0, 600 * M)] and not A.used and left() == [(0, 0)],
          f'7 a read under way on a thread of {"_thread" if start is raw else "C++ code"}, another in line behind it: {calls}, looks {looks.count(main)}, left behind {left()}')

    class Entry:
        done, expires = False, None
    entry = Entry()
    start(lambda: (setattr(entry, 'owner', wr._lend_me()), t.queue.append(entry), t.flying.update({entry: None})))()
    until = time.monotonic() + 5
    while entry.owner() is not None and time.monotonic() < until:
        time.sleep(0.001)
    del lib.calls[:]
    began = time.monotonic()
    wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
    took, wr.time, wr._lend_prune = time.monotonic() - began, clock, real_prune
    check(lib.calls == [(0, 600 * M)] and took < 5 and not t.queue and not A.used,
          f'7 an entry left by a thread of {"_thread" if start is raw else "C++ code"} that has ended: the next read {lib.calls}, {"at once" if took < 5 else took}')

# 4: another thread of the program's makes tensors, hands them to a function and drops them, while reads on the main thread are
# short: each goes at once, as with CPPZARR_GPU_LEND=0
class Made:
    def __init__(self, ends):
        self.ends = ends

    def __del__(self):
        self.ends.append(threading.get_ident())


def step(batch):
    end = time.perf_counter() + 1e-4
    while time.perf_counter() < end:
        pass


late = {}
for value in ('0', None):
    dev, A, lib = new(1088 * M, 600 * M, value)
    idle(A, 1024 * M)
    stop, count, sys._current_frames = threading.Event(), [0, 0], counted
    world.frames = 0

    def program_():
        while not stop.is_set():
            ends = []
            tensor = Made(ends)
            step([tensor])
            del tensor
            count[0] += 1
            count[1] += not ends
    other = threading.Thread(target=program_)
    other.start()
    until, reads = time.monotonic() + 1.0, 0
    while time.monotonic() < until or count[0] < 200:
        got = read(Tensor())
        reads += 1
        assert not got[1] and 'lent' not in marks(got), got
    stop.set()
    other.join()
    sys._current_frames = frames
    late[value or 'unset'] = (count[1], world.frames)
check(all(v == (0, 0) for v in late.values()), f'4 tensors that another thread made and dropped as short reads went on, those that did not go at once and '
      f'the looks at the threads\' frames, by CPPZARR_GPU_LEND: {late}')


class Model:
    # The models of the allocator, the device and the library, as Real
    def __init__(self, name, keeps=False):
        self.name, self.keeps = name, keeps

    def step(self):
        # (as the step before left it: a CuPy piece goes back once the program's last reference to it is gone)
        self.log.append(self.A.dev.free)

    def start(self, cap, kind, value):
        self.log = []
        self.A = new(cap, (100, 300, 609, 1200, 2474)[kind] * M, value, keeps=self.keeps)[1]

    def end(self):
        self.step()

    def malloc(self, n):
        self.step()
        try:
            return self.A.malloc(n) if self.name == 'PyTorch' else pool.malloc(n)
        except OutOfMemoryError:
            self.log.append('refused')
            return None

    def free(self, held):
        # (CuPy's: the caller's was the last reference)
        self.step()
        if self.name == 'PyTorch':
            self.A.free(held)

    def empty_cache(self):
        self.step()
        self.A.empty_cache()

    def read(self):
        self.step()
        calls, error = read(Tensor() if self.name == 'PyTorch' else Array())
        return any(c[0] == 'lent' for c in calls), bool(error)


# 25: a CuPy whose blocks do not say what kind of memory they are: the driver is asked. And versions that are not asked at all
class Unnamed(PooledMemory):
    pass


def unnamed(managed, fails=0):
    def setup():
        def kind(value, what, ptr):
            assert what == 8, what
            asked.append(ptr)
            value._obj.value = managed
            return fails
        real, named = wr._idle_kind, Chunk.__init__

        def init(self, A, a):
            self.mem, self.ptr = Unnamed(A, a), a
        del PooledMemory.identity
        wr._idle_kind, Chunk.__init__ = lambda: kind, init

        def undo():
            wr._idle_kind, Chunk.__init__ = real, named
            PooledMemory.identity = 'Memory'
        return undo
    return setup


def version(module, v):
    def setup():
        real = module.__version__
        module.__version__ = v
        wr._idle_known.clear()

        def undo():
            module.__version__ = real
            wr._idle_known.clear()
        return undo
    return setup


# 25: beside other Python threads that wait, each in a way that is known, a short read borrows as it does alone, by a keeper that keeps them from running, and the allocator is
# afterwards what it was; beside one that computes, or that waits in a way that is not known, it borrows nothing
def beside(what, setup, out, want, keeps=True, size=600 * M, **how):
    dev, A, lib = new(size + 488 * M, 600 * M, keeps=keeps)
    idle(A, 1024 * M)
    vars(lib).update(how)
    before, gone, undo = A.state(), len(A.used), setup() or (lambda: None)
    try:
        # (the second read knows what the first one has learned)
        got = [read(out()) for _ in range(2)]
        why = wr._idle_alone(0)[:2]
    finally:
        undo()
    after = A.state()
    check(marks(got[1]) == want and not any(e for _, e in got) and after[1:] == before[1:] and len(A.used) == gone and not wr._idle_notes and gc.isenabled() and not world.relaxed and not world.hooked and
          any(k and k[-1] > 0 for k in lib.kept) is (want == LENT), f'25 {out.__module__}, {what}: {[marks(g) for g in got]}, by keepers {lib.kept}, {lib.wrong}, {why}')


# W8: a question that only looks says which offer a piece would serve, and leaves the allocators as they were: their bytes, their pieces, what they asked the device for. PyTorch's is not asked
# for a block at all, CuPy's gives the one that it has shown back at once, and one with no fitting piece neither grows nor lets go of what it has. The library is given nothing to give back
def looks(what, out, resting, two, fits):
    dev, A, lib = new(64 * M, 600 * M if fits else 2000 * M, keeps=True)
    pieces = (1024 * M, 100 * M) if fits else (300 * M, 300 * M)
    other = Allocator(Device(64 * M, 700))
    if two:
        pool.A = other
    asked = pool.A if out is Array else A
    for a in (A, other):
        a.dev.free += sum(pieces)
        idle(a, *pieces)
    lib.look, lib.worth = 1, 0 if fits else 400 * M

    def now():
        return [(a.state(), len(a.segs), a.new, a.gone, a.emptied, a.dev.asked, a.took - a.gave, a.took * (a is not asked or out is Tensor)) for a in (A, other)]
    was, undo = now(), resting and resting()
    try:
        got, said = told(lambda: [read(out()) for _ in range(2)])
    finally:
        undo and undo()
    kept = [k[-1] > 0 for k in lib.kept if k]
    check(now() == was and lib.looked[-1:] == [int(fits)] and not lib.backs and not lib.wrong and not any(e for _, e in got) and not said and not wr._idle_notes and gc.isenabled() and
          not world.relaxed and not world.hooked and any(kept) is bool(resting and fits),
          f"W8 only a look, {what}, {'another thread rests' if resting else 'alone'}, {'a piece fits' if fits else 'none fits'}: {lib.looked}, given back {lib.backs}, {lib.wrong}, by keepers {lib.kept}, "
          f"{said!r}, the allocators {'as before' if now() == was else f'CHANGED: {was} {now()}'}")


for what, out, two in (('PyTorch', Tensor, False), ('CuPy', Array, False), ("PyTorch's output, both loaded", Tensor, True), ("CuPy's output, both loaded", Array, True)):
    if what == 'PyTorch':
        sys.modules.pop('cupy', None)
    else:
        sys.modules['cupy'] = cupy
    for resting in (None, with_thread(lambda go: threading.Thread(target=go.wait, args=(5,))))[:1 + getattr(sys, '_is_gil_enabled', lambda: True)()]:
        for fits in (True, False):
            looks(what, out, resting, two, fits)


# 25: a thread that asked, or gave back, was left behind: said once, and nobody is asked any more
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'PyTorch':
        sys.modules.pop('cupy', None)
    else:
        sys.modules['cupy'] = cupy
    for late, first, last in ((1, 'that asked for idle memory waited longer than 1 s', f"Any memory that it had taken is {name}'s again once"), (2, 'giving back the idle memory', f"The memory is {name}'s again once"), (3, 'giving back the idle memory', '')):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        lib.late = late
        got, said = told(lambda: (read(out), read(out), read(out)))
        lines = [w for w in said.splitlines() if 'no longer borrow' in w]
        check([marks(g) for g in got] == [LENT, ASKED, ASKED] and len(lines) == 1 and first in lines[0] and last in lines[0] and ('again once' in lines[0]) is (late < 3) and
              said.count('a question took too long before') == 2, f'25 {name}, left behind {late}: {[marks(g) for g in got]}, {said}')
        got = read(out)
        check(marks(got) == SILENT and not got[1], f'25 {name}, left behind {late}, the profile off: {got}')


def sleeps(go):
    def run():
        while not go.is_set():
            time.sleep(0.05)
    return threading.Thread(target=run)


def computes(go):
    def run():
        while not go.is_set():
            pass
    return threading.Thread(target=run)


if getattr(sys, '_is_gil_enabled', lambda: True)():
    for out in (Tensor, Array):
        if out is Tensor:
            sys.modules.pop('cupy', None)
        else:
            sys.modules['cupy'] = cupy
        waits = with_thread(lambda go: threading.Thread(target=go.wait, args=(60,)))
        beside('a thread that waits for an event', waits, out, LENT)
        beside('one that sleeps', with_thread(sleeps), out, LENT)
        beside('two', both(waits, with_thread(sleeps)), out, LENT)
        beside("those and the library's own", both(waits, after_batch()), out, LENT)
        beside('a pool of the library with an idle thread too few', counted_low, out, LENT)
        beside('one not made with threading', raw_thread, out, ASKED)
        beside('one that computes', with_thread(computes), out, ASKED)
        beside('one that waits, once a read has kept the GIL for 2 s', waits, out, ASKED, keeps=False)
        beside('one that waits, a part still to be read', waits, out, ASKED, rest=1)
        beside('one that waits, the others need the time', waits, out, ASKED, still=0)
        if out is Array:
            for managed, fails, want in ((0, 0, LENT), (1, 0, ASKED), (0, 201, ASKED)):
                asked = []
                beside(f'blocks without a word on their kind, managed {managed}, error {fails}', both(waits, unnamed(managed, fails)), out, want)
                check(asked and set(asked) != {0}, f'25 the driver was asked about the block: {asked}')
            both_kinds = (cupy, '12.3.0', '13.0.0')
        else:
            both_kinds = (torch, '2.2.2', '2.3.0')
        beside(f'version {both_kinds[2]}', both(waits, version(both_kinds[0], both_kinds[2])), out, LENT)
        beside(f'version {both_kinds[1]}', both(waits, version(both_kinds[0], both_kinds[1])), out, SILENT)
        beside(f'version {both_kinds[1]}, alone', version(both_kinds[0], both_kinds[1]), out, SILENT)
        beside('one that waits, and PyQt5', both(waits, put(sys.modules, 'PyQt5', types.ModuleType('PyQt5'))), out, LENT)
        if out is Tensor:
            beside('one that waits, a memory history', both(waits, put(world, 'history', True)), out, ASKED)
        # (how much a read has for them to stand still: 64 MiB of values, and less than 200 ms)
        for what, n, ms, want in (('64 MiB', 64 * M, 9.0, LENT), ('one byte more', 64 * M + 1, 9.0, ASKED), ('8 bytes, 199 ms', 8, 199.0, LENT), ('8 bytes, 200 ms', 8, 200.0, ASKED)):
            was, out.nbytes = out.nbytes, n
            offers, Library.offers = Library.offers, lambda self, least, ms=ms: ((600 * M, 1, ms),)
            beside(f'one that waits, a read of {what}', waits, out, want)
            Library.offers, out.nbytes = offers, was
        # (that part still to be read: the question takes nothing, not for a moment. In each of its driver's calls, for which ctypes lets the GIL go, another thread asks for all that
        # one idle piece holds, and gets it from there)
        for step in (0, 1):
            dev, A, lib = new(1088 * M, 600 * M, keeps=True)
            idle(A, 1024 * M)
            lib.rest, segs, served, undo = 1, set(A.segs), [], waits()

            def asks(f, *a):
                got = f(*a)

                def other():
                    served.append(False)
                    try:
                        b = A.malloc(1024 * M)
                    except OutOfMemoryError:
                        return
                    served[-1] = set(A.segs) == segs
                    A.free(b)
                Driver.meanwhile, was = None, Driver.meanwhile
                t = threading.Thread(target=other)
                t.start()
                t.join()
                Driver.meanwhile = was
                return got

            def asked(question, *a):
                Driver.meanwhile = asks
                try:
                    return question(*a)
                finally:
                    Driver.meanwhile = None
            lenders = wr._IDLE_LENDERS
            wr._IDLE_LENDERS = {k: (functools.partial(asked, v[0]), *v[1:]) for k, v in lenders.items()}
            try:
                got = [read(out()) for _ in range(1 + step)]
            finally:
                wr._IDLE_LENDERS = lenders
                undo()
            check(marks(got[-1]) == ASKED and served and all(served), f'25 {out.__module__}, a thread that asks for memory in the question, a part still to be read: {marks(got[-1])}, served {served}')
    # (a tensor of a PyTorch without Tensor.nbytes)
    was = Tensor.nbytes
    del Tensor.nbytes
    Tensor.numel, Tensor.element_size = lambda self: 64, lambda self: 1
    sys.modules.pop('cupy', None)
    beside('one that waits, a tensor without nbytes', waits, Tensor, LENT)
    Tensor.nbytes = was
    # (a read off the main thread, which waits for it: nobody is asked as it is now, however short of memory the read is, and it borrows by a keeper where the switch is on)
    for switch, still, want in ((False, 1e9, SILENT), (False, float('inf'), SILENT), (True, 1e9, LENT)):
        dev, A, lib = new(1088 * M, 600 * M, keeps=True)
        idle(A, 1024 * M)
        lib.still = still
        before, gone, got = A.state(), len(A.used), []
        whys, refused = [], wr._idle_refused
        wr._idle_refused = lambda why, *a: (whys.append(why), refused(why, *a))[1]
        was, wr._IDLE_OFF_MAIN = wr._IDLE_OFF_MAIN, switch
        try:
            t = threading.Thread(target=lambda: (CALLER.__setitem__(0, threading.get_ident()), current.choose(0), got.extend(read(Tensor()) for _ in range(3))))
            t.start()
            t.join()
        finally:
            CALLER[0] = MAIN
            wr._IDLE_OFF_MAIN = was
            wr._idle_refused = refused
        after = A.state()
        check(len(got) == 3 and marks(got[2]) == want and not any(e for _, e in got) and after[1:] == before[1:] and len(A.used) == gone and not wr._idle_notes and gc.isenabled(),
              f'25 off the main thread, {switch}, {still}: {got}, by keepers {lib.kept}, {lib.wrong}, {whys}')
    # (random programs beside a thread that waits: as in 3)
    n = max(30, (int(sys.argv[1]) if len(sys.argv) > 1 else 300) // 3)
    for name in ('CuPy', 'PyTorch'):
        if name == 'PyTorch':
            sys.modules.pop('cupy', None)
        else:
            sys.modules['cupy'] = cupy
        end = with_thread(lambda go: threading.Thread(target=go.wait, args=(600,)))()
        runs, other = [], 0
        try:
            for seed in range(n):
                x, y = Model(name, True), Model(name, True)
                runs.append((program(seed, x, None), program(seed, y, '0')))
                other += other_memory(x.log, y.log)
        finally:
            end()
        some, worse = sum(a[1] > 0 for a, b in runs), sum(worse_than(a[0], b[0]) for a, b in runs)
        failed = [sum(r[i][2] for r in runs) for i in (0, 1)]
        check(not worse and not other and some > n // 6 and failed[0] <= failed[1] and not wr._idle_off, f'25 {name}, {n} random programs beside a thread that waits, {some} of them lent something: '
              f'{worse} had a request refused that CPPZARR_GPU_LEND=0 serves, {other} found other memory free; reads that failed {failed[0]}, with 0 {failed[1]}')
    sys.modules['cupy'] = cupy

# 9
gc.disable()
dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
out = Tensor()
ref = weakref.ref(out)
got = [[c[0] for c in read(out)[0]] for _ in range(3)]
del out
check(got == [LENT] * 3 and ref() is None, f'9 {got}: the output is {"gone" if ref() is None else "KEPT"} once the program lets it go')
gc.enable()


# ---- What is this wrapper's own
for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    # 11: read_zarr's read borrows, and batches; writes go as with 0
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, 'a.zarr')
    cppzarr.write_zarr(path, np.zeros((1, 8, 8), np.uint8), order='C')
    got = {}
    for what, call in (('read_zarr', lambda: cppzarr.read_zarr(path, out=out)),
                       ('a batch of one', lambda: cppzarr.read_zarr_batch([(path, None, None, out)])),
                       ('a batch of two', lambda: cppzarr.read_zarr_batch([(path, None, None, out), (path, None, None, type(out)())]))):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        del world.asks[:]
        try:
            call()
        except cppzarr.GpuError as e:
            lib.calls.append((str(e), 0))
        got[what] = [c[0] for c in lib.calls], len(world.asks) > 0, len(A.used)
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    del world.asks[:]
    # (the names of a write that look at its data stand in)
    writes, were = [], {k: getattr(wr, k) for k in ('pybind11_write_zarr_gpu', '_cuda_data', '_gpu_ready')}

    def write(*a):
        writes.append(a[19:22])
        a[22].extend([None, False])
        return '', 0, 0, 0, False, False
    wr.pybind11_write_zarr_gpu, wr._cuda_data = write, lambda data: (1 << 30, '|u1', (1, 8, 8), (64, 8, 1))
    wr._gpu_ready = lambda data, *a: data
    type(out).ndim, type(out).shape = 3, (1, 8, 8)
    cppzarr.write_zarr(os.path.join(folder, 'b.zarr'), out, order='C')
    vars(wr).update(were)
    shutil.rmtree(folder, ignore_errors=True)
    check(got == {k: (LENT, True, 0) for k in ('read_zarr', 'a batch of one', 'a batch of two')} and
          writes == [(-1, 0, 0)] and not world.asks, f'11 {name}, what borrows by itself: {got}; a write: {writes}, asked {world.asks}')
    # 11: the error that a read ends with is the one it ends with where nothing is borrowed, advice and class too
    errors = []
    for value, idle_now in (('0', 0), (None, 0), (None, 598)):
        dev, A, lib = new((30 + idle_now) * M, 600 * M, value)
        if idle_now:
            idle(A, idle_now * M)
        errors.append(read(out)[1])
    check(errors[0].startswith('GpuError: GPU: Not enough') and 'CPPZARR_GPU_LEND=1' in errors[0] and errors[1:] == errors[:1] * 2 and not A.used,
          f'11 {name}, the error of a read that finds no room: {"the same" if len(set(errors)) == 1 else errors}')
    # 11: after "may still run" the output and the block are kept once each and entered once each for their release
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    lib.fail, lib.set_aside = 'GPU: the GPU did not finish this read within CPPZARR_GPU_TIMEOUT (1 s); its work may still write into out', 1
    try:
        wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
        got = None
    except cppzarr.GpuError as e:
        got = e.work_may_still_run
    kept = [sum(k is out for k in wr._kept_after_lost_work), len(wr._kept_after_lost_work), sum(e[3] is out for e in wr._lend_kept), len(wr._lend_kept)]
    lib.fail, lib.set_aside = None, 0
    read(out)
    after = [len(wr._kept_after_lost_work), len(wr._lend_kept), len(wr._lend_lost), len(A.used)]
    check(got is True and kept == [1, 2, 1, 2] and after == [0, 0, 0, 0], f'11 {name}, kept after lost work, then once it has ended: {kept}, {after}')
    # 11: a thread that an interrupt left noted as inside an allocator's work: a pause ends all the same, with the first read, which asks nothing, and the next one borrows
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    wr._lend_lose(0)
    wr._lend_inside[threading.get_ident()] = 1
    got = [[c[0] for c in read(out)[0]] for _ in range(2)]
    check(got == [SILENT, LENT] and not wr._lend_lost and not wr._lend_inside, f'11 {name}, a note left behind and a pause to end: {got}, still paused {len(wr._lend_lost)}')

# 11: an error of PyTorch's own between its giving the block and the block's being stored: the address is in the read's list by then, so
# the block goes back, and the read goes without one
def leaving(*a):
    whole(*a)
    if A.used:
        leaves.append(1)
        raise ValueError('as the device is left')


dev, A, lib = new(1088 * M, 600 * M)
idle(A, 1024 * M)
whole, leaves, wr._on_torch = wr._on_torch, [], leaving
try:
    got = read(Tensor())
finally:
    wr._on_torch = whole
check(got == ([(-1, 0), ('no', 0)], '') and not A.used and leaves == [1] and gc.isenabled(), f'11 PyTorch, an error just after its allocator gave the block: {got}, blocks out {len(A.used)}')


# 11: in a Jupyter kernel, whose own threads (ipykernel's for its heartbeat and its output) stay as long as it runs
class Heartbeat(TMonitor):
    __module__ = 'ipykernel.heartbeat'


for name, out in (('PyTorch', Tensor), ('CuPy', Array)):
    forbidden(f"beside a Jupyter kernel's threads, {name}", both(with_thread(Heartbeat), with_thread(lambda go: threading.Thread(target=go.wait, args=(5,), name='IOPub'))), out)

# 12: with CPPZARR_GPU_LEND=1 PyTorch is asked for all of the GPU's memory so that it empties its cache (caches_back). Where it gives that after all
# it goes back at once, an interrupt at any point of it too, the exception kept
points, wrong, total = 0, [], wr._lend_total
wr._lend_total = lambda m, device: 512 * M
sys.modules.pop('cupy', None)
while points < 1000:
    dev, A, lib = new(1088 * M, 600 * M, '1')
    idle(A, 1024 * M)
    wr._lend_env()
    x, n, at, keep, taken = wr._Lend(Tensor(), 'r', 600 * M, 0), 0, [], None, len(world.asks)

    def prof(frame, event, arg):
        global n
        if event in ('c_call', 'c_exception') or at or frame.f_code.co_filename != wr.__file__:
            return
        n += 1
        if n == points + 1:
            at.append((frame.f_code.co_name, event if event != 'c_return' else getattr(arg, '__name__', '')))
            raise KeyboardInterrupt(f'point {n}')
    sys.setprofile(prof)
    try:
        x.caches_back()
    except KeyboardInterrupt as e:
        keep = e
    finally:
        sys.setprofile(None)
    if A.used:
        wrong.append((at, len(A.used)))
    del world.relaxed[:]
    if not at:
        break
    points += 1
asked = world.asks[taken:]
wr._lend_total = total
sys.modules['cupy'] = cupy
check(10 < points < 1000 and not wrong and 'block' in asked, f'12 PyTorch gives all that caches_back asks for, an interrupt at each of {points} points: a block out after {len(wrong)} {wrong[:3]}, asked {asked}')

# 13: Python 3.9 can raise an interrupt between any two instructions, unless the next one begins a try or a with: 3.10 and later only where a
# function is entered or left and as a loop goes round. So on 3.9 an interrupt at each such place of every finally of the wrapper's that a read
# comes through, and of what it runs, one a read, the exception kept: no block is out, garbage collection is on, the call is not in the
# line, and the next read borrows. (With "every" as a last argument at every such place of the whole read, minutes.)
if sys.version_info[:2] == (3, 9):
    import ast
    import dis
    # (the instructions after which 3.9 goes on without a look for an interrupt, and those before which it takes none)
    on = {dis.opmap[x] for x in ('NOP', 'LOAD_FAST', 'LOAD_CONST', 'STORE_FAST', 'POP_TOP', 'ROT_TWO', 'ROT_THREE', 'ROT_FOUR', 'DUP_TOP', 'DUP_TOP_TWO',
                                 'POP_JUMP_IF_FALSE', 'POP_JUMP_IF_TRUE', 'JUMP_IF_FALSE_OR_POP', 'JUMP_IF_TRUE_OR_POP', 'JUMP_FORWARD', 'JUMP_ABSOLUTE', 'IS_OP',
                                 'CONTAINS_OP')}
    never = {dis.opmap[x] for x in ('SETUP_FINALLY', 'SETUP_WITH', 'BEFORE_ASYNC_WITH', 'YIELD_FROM')}
    with open(wr.__file__) as f:
        lines = {i for t in ast.walk(ast.parse(f.read())) if isinstance(t, ast.Try) and t.finalbody for i in range(t.finalbody[0].lineno, t.finalbody[-1].end_lineno + 1)}

    def at_finally(k, out, pieces, fail, value):
        dev, A, lib = new(1088 * M, 600 * M, value)
        for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_inside):
            d.clear()
        idle(A, *pieces)
        if value:
            lib = wr.pybind11_read_zarr_gpu = Lent(dev, 600 * M)
        lib.fail, n, came, keep, last = fail, 0, [], None, {}

        def trace(frame, event, arg):
            nonlocal n
            code = frame.f_code
            if code.co_filename != wr.__file__ or came:
                return None
            frame.f_trace_opcodes = True
            if event == 'opcode':
                op, before = code.co_code[frame.f_lasti], last.get(id(frame))
                last[id(frame)] = op
                f = frame
                while f is not None and not (f.f_code.co_filename == wr.__file__ and f.f_lineno in lines):
                    f = f.f_back
                if (f is not None or sys.argv[-1] == 'every') and op not in never and before not in on:
                    n += 1
                    if n == k:
                        came.append((code.co_name, frame.f_lineno, dis.opname[op]))
                        raise KeyboardInterrupt(f'instruction {k}')
            elif event == 'return':
                last.pop(id(frame), None)
            return trace
        hook, sys.unraisablehook = sys.unraisablehook, lambda u: None
        sys.settrace(trace)
        try:
            wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
        except BaseException as e:
            keep = e
        finally:
            sys.settrace(None)
            sys.unraisablehook = hook
        state = len(A.used), gc.isenabled(), left() in ([], [(0, 0)])
        gc.enable()
        relaxed = len(world.relaxed)
        del world.relaxed[:]
        if came:
            lib.fail = None
            lib.own, dev.free = 0, 64 * M
            again = read(out)
            state += (again[0][-1][1] >= 400 * M and not again[1] and not A.used and not wr._lend_inside,)
        return came, state, relaxed, type(keep).__name__

    for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
        if name == 'CuPy':
            sys.modules['cupy'] = cupy
        else:
            sys.modules.pop('cupy', None)
        for what, pieces, fail, value in interrupted_cases:
            wrong, points, mode = [], 0, []
            for points in range(20000):
                came, state, relaxed, ended = at_finally(points + 1, out, pieces, fail, value)
                if not came:
                    break
                if state != (0, True, True, True):
                    wrong.append((came[0], state, ended))
                if relaxed:
                    mode.append(came[0])
            check(2 <= points < 19999 and not wrong and not mode, f'13 {name}, {what}, an interrupt at each of {points} places in what a finally runs, on Python 3.9: a block out, '
                  f'collections off, the call in the line, or the next read borrows nothing, after {len(wrong)} {wrong[:4]}; the capture mode left relaxed after {len(mode)} {mode[:3]}')
    sys.modules['cupy'] = cupy

# 14: the end of a call with CPPZARR_GPU_LEND=1 (_lent_over, and _lent_end in it), which is run again after an interrupt in it. Run twice it changes nothing the
# second time: one block freed, or kept and entered for its release once, other calls' entries in the line left there. And an interrupt at each
# step of its first run, of all that it calls too, the exception kept: then as without one. For a call that works, one that fails, one whose
# work may still run, and one that an interrupt ended already, as the library returned
class Ends(Library):
    how = 'works'

    def __call__(self, reqs, order, threads, handle, lend, ptr, nbytes, holder, keep, kept, *asks):
        self.calls.append((lend, nbytes))
        text = {'fails': 'GPU: a stand-in failed', 'may still run': 'GPU: the GPU did not finish this read within 1 s: its work may still write into out'}.get(self.how, '')
        if self.how == 'may still run':
            kept.extend(keep)
        holder.extend([None, self.how == 'may still run', (text, self.need, self.need, 0, False, False) + NOBODY[:bool(asks)]])
        if self.how == 'interrupted':
            raise KeyboardInterrupt('as the library returned')
        return holder[2]


whole_end, whole_leave = wr._lent_over, wr._Lend.leave
world.ran, early = 0, []


def leaving(self):
    if world.ending == 'may still run' and 0 not in wr._lend_lost:
        early.append('out of the line before its GPU was paused')
    whole_leave(self)


def ended(freed):
    t = wr._lend_turns.get(0)
    back = [(sorted(b.chunks), list(b.pieces)) for b in wr._lend_cupy_back.values()]
    return (len(freed), len(world.A.used), len(wr._kept_after_lost_work), len(wr._lend_kept), sorted({k[0] for k in wr._lend_lost}), back, gc.isenabled(),
            len(world.relaxed), dict(wr._lend_inside), t and [len(t.flying), len(t.queue)])


def lent_end(out, how, k=None, twice=None, raises=False):
    # (k: an interrupt at this step of the first run; twice: what is so after a first run and after a second; raises: noting the loss is an
    # ordinary error in every run)
    dev, A, _ = new(1088 * M, 600 * M, '1')
    for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_inside, wr._lend_cupy_back):
        d.clear()
    lib = wr.pybind11_read_zarr_gpu = Ends(dev, 600 * M)
    idle(A, 1024 * M)
    read(out)
    del early[:]
    # (counted where the allocator takes it back: this run's, which an object of an earlier one let go of only now is not)
    freed = []
    A.free = lambda a: (freed.append(a), Allocator.free(A, a))
    lib.how = world.ending = how
    lib.set_aside = int(how == 'may still run')
    n, came, keep, world.ran, other = 0, [], None, 0, wr._Lend(out, 'r', 600 * M, 0)

    def trace(frame, event, arg):
        nonlocal n
        if world.ran != 1 or came or frame.f_code.co_filename != wr.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode' and not passes(frame):
            n += 1
            if n == k:
                came.append((frame.f_code.co_name, frame.f_lineno))
                raise KeyboardInterrupt(f'step {k}')
        return trace

    def end(*a):
        world.ran += 1
        if world.ran == 1:
            t = wr._lend_turn(0)
            t.flying[other] = None
        if twice is not None:
            whole_end(*a)
            twice.append(ended(freed))
            whole_end(*a)
            twice.append(ended(freed))
            return
        if k is None or world.ran > 1:
            return whole_end(*a)
        sys._getframe().f_trace_opcodes = True
        sys.settrace(trace)
        try:
            whole_end(*a)
        finally:
            sys.settrace(None)
    def no_note(*a):
        noted.append(world.ran)
        raise MemoryError('noting the loss')
    noted, lose, lose_of = [], wr._lend_lose, wr._lend_lose_of
    wr._lent_over, wr._Lend.leave = end, leaving
    if raises:
        wr._lend_lose = wr._lend_lose_of = no_note
    try:
        wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
    except BaseException as e:
        keep = e
    finally:
        wr._lent_over, wr._Lend.leave = whole_end, whole_leave
        wr._lend_lose, wr._lend_lose_of = lose, lose_of
    got = ended(freed)
    del world.relaxed[:]
    return came, got + (list(early),), noted if raises else world.ran, type(keep).__name__


table = {}


def passes(frame):
    # Whether Python raises no interrupt before the frame's next instruction, and a trace could: 3.9's before a try or a with, and from 3.14 on a
    # NOT_TAKEN outside the exception table
    code = frame.f_code
    if code not in table:
        import dis
        no = {dis.opmap.get(x) for x in (('SETUP_FINALLY', 'SETUP_WITH') if sys.version_info[:2] == (3, 9) else ('NOT_TAKEN',))}
        inside = [(x.start, x.end) for x in getattr(dis.Bytecode(code), 'exception_entries', ())]
        table[code] = {i.offset for i in dis.get_instructions(code) if i.opcode in no and not any(a <= i.offset < b for a, b in inside)}
    return frame.f_lasti in table[code]


for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    # (noted once more after them by the read itself, _lend_escaped. The block kept and entered for its release, collections on, the capture mode put back, nobody but the other call in the line)
    _, got, runs, error = lent_end(out, 'may still run', raises=True)
    check(got[:4] == (0, 1, 2, 1) and got[6:10] == (True, 0, {}, [1, 0]) and runs[:2] == [1, 2] and error == 'MemoryError',
          f'14 {name}, a call that may still run, noting it an ordinary error in both runs of its end: {got}, noted in runs {runs}, {error}')
    for how in ('works', 'fails', 'may still run', 'interrupted'):
        twice = []
        lent_end(out, how, None, twice)
        kept = how == 'may still run'
        check(len(twice) == 2 and twice[0] == twice[1] and twice[0][:5] == ((0, 1, 2, 1, [0]) if kept else (1, 0, 0, 0, [])) and twice[0][-1] == [1, 0] and gc.isenabled(),
              f'14 {name}, a call that {how}, its end run twice (blocks freed, out, kept, entered for release, GPUs paused, CuPy chunks counted, collections, modes, inside, '
              f'the line with one other call): {twice}')
        _, want, _, without = lent_end(out, how)
        hook, sys.unraisablehook, dropped = sys.unraisablehook, lambda u: dropped.append(type(u.exc_value).__name__), []
        wrong, steps = [], 0
        for steps in range(5000):
            del dropped[:]
            came, got, ran, error = lent_end(out, how, steps + 1)
            if not came:
                break
            if dropped == ['KeyboardInterrupt']:
                # (Python itself drops an exception raised as it closes a generator, whose last instructions 3.13 and later show to a trace: the
                # call then ends as without one, in one run)
                if (got, ran, error) != (want, 1, without):
                    wrong.append((came[0], got, ran, error, 'dropped'))
                continue
            # (what CuPy gave back may be counted or not: an interrupt between its free and its count leaves it out, which costs a look)
            if got[:5] + got[6:] != want[:5] + want[6:] or ran != 2 or error != 'KeyboardInterrupt' or (got[5] != want[5] and got[5] not in ([], [([], [])])):
                wrong.append((came[0], got, ran, error))
        sys.unraisablehook = hook
        check(100 < steps < 4999 and not wrong, f'14 {name}, a call that {how}, an interrupt at each of {steps} steps of its end, the exception kept: not as without one, '
              f'{want}, after {len(wrong)} {wrong[:3]}')
sys.modules['cupy'] = cupy

# 3
# 15: the CuPy stream that the program chose stays current. Up to CuPy 14.2, "with stream:" sets the top of CuPy's own stack of streams back as
# it is left, the null stream or that of a "with" around it, not one chosen by s.use(): the program's next kernels would run there, with no
# error. A stand-in for that stack, and for 14.3's, which sets back what was current; the stream chosen by use(), by a "with", by a use()
# inside a "with", and none; after a block given, one refused, and Ctrl+C, the exception kept, at each point where Python raises one, and
# before each instruction of the wrapper's too (EVERY_5: Python 3.9 can raise one at most of them). CuPy's stack is as it was, and a block given is in the list
class OwnStream:
    stack, now, mended = [], None, False

    def __init__(self, ptr=0, own=False):
        self.ptr = ptr

    @classmethod
    def from_external(cls, x):
        return cls(x.__cuda_stream__()[1])

    def use(self):
        OwnStream.now = self
        return self

    def __enter__(self):
        OwnStream.stack.append(OwnStream.now if OwnStream.mended else self)
        OwnStream.now = self
        return self

    def __exit__(self, *a):
        top = OwnStream.stack.pop()
        OwnStream.now = top if OwnStream.mended else OwnStream.stack[-1]


OwnStream.null, OwnStream.ptds = OwnStream(0), OwnStream(2)
chosen_1, chosen_2, asked_on, given, listed = OwnStream(0x51), OwnStream(0x52), [], [], []


class PoolBlock:
    ptr = 0x7000


def on_stream(out, fail=None):
    asked_on.append(OwnStream.now.ptr)
    if fail:
        raise fail
    if isinstance(out, PoolBlock):
        given.append(out)
    return out


def used(run):
    chosen_1.use()
    run()


def in_a_with(run):
    with chosen_1:
        run()


def used_in_a_with(run):
    with chosen_2:
        chosen_1.use()
        run()


def stream_after(run, how, k=None, each=False):
    # (the stream that is current before run, and after it; the points where Python raises an interrupt (each: the wrapper's instructions), one
    # raised at the k-th; whether CuPy's stack is another, or a block that the pool gave is not in the list)
    del asked_on[:], given[:], listed[:]
    OwnStream.stack, OwnStream.now, n, seen, came, keep = [OwnStream.null], OwnStream.null, 0, [], [], []
    astray = []

    def prof(frame, event, arg):
        nonlocal n
        # (the wrapper's functions, and what they call directly, as those return; not __enter__ and the pool's alloc, which are C code in
        # CuPy, called by C code here: no interrupt comes between the work of either and what it is called for)
        ours = frame.f_code.co_filename == wr.__file__ or (event == 'return' and frame.f_code.co_name not in ('__enter__', '<lambda>') and frame.f_back is not None and frame.f_back.f_code.co_filename == wr.__file__)
        if ours and event != 'c_call' and not came:
            n += 1
            if n == k:
                came.append((frame.f_code.co_name, event))
                raise KeyboardInterrupt(f'point {k}')

    def trace(frame, event, arg):
        nonlocal n
        if frame.f_code.co_filename != wr.__file__ or came:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode' and not passes(frame):
            n += 1
            if n == k:
                came.append((frame.f_code.co_name, frame.f_lineno - frame.f_code.co_firstlineno))
                raise KeyboardInterrupt(f'instruction {k}')
        return trace

    def once():
        seen.append(OwnStream.now.ptr)
        stack = list(OwnStream.stack)
        (sys.settrace if each else sys.setprofile)(trace if each else prof)
        try:
            run()
        except BaseException as e:
            keep.append(e)
        finally:
            (sys.settrace if each else sys.setprofile)(None)
            seen.append(OwnStream.now.ptr)
            astray.extend(x for x, y in (('stack', OwnStream.stack != stack), ('block lost', len(given) > len(listed))) if y)
    how(once)
    return seen, astray, came, [type(e).__name__ for e in keep]


EVERY_5 = sys.version_info[:2] == (3, 9) or sys.argv[-1] == 'every'
sys.modules['cupy'], kept_cuda, had_empty = cupy, dict(vars(cupy.cuda)), getattr(cupy, 'empty', None)
wr._lend_cupy_streams.clear()
vars(cupy.cuda).update(Stream=OwnStream, get_current_stream=lambda device_id=-1: OwnStream.now)
try:
    for OwnStream.mended in (False, True):
        for refused in (None, OutOfMemoryError('Out of memory allocating')):
            cupy.cuda.alloc = lambda n: on_stream(PoolBlock(), refused)
            cupy.empty = lambda shape, dtype=None, order=None: on_stream('an array', refused)
            for what, run, on in (('a block of its pool', lambda: wr._lend_alloc('cupy', 1 << 20, 0, 0x61, listed), 0x61), ('a block on the null stream', lambda: wr._lend_alloc('cupy', 1 << 20, 0, 0, listed), 0),
                                  ('an output of read_zarr(gpu=True, stream=a handle)', lambda: wr._cupy_empty_on(cupy, 0x62, (4,), 'u2', 'C'), 0x62),
                                  ('an output of read_zarr(gpu=True, stream=a CuPy stream)', lambda: wr._cupy_empty_on(cupy, chosen_2, (4,), 'u2', 'C'), 0x52)):
                for how in (used, in_a_with, used_in_a_with, lambda run: run()):
                    seen, astray, _, error = stream_after(run, how)
                    on_which, asked, steps = [hex(x) for x in asked_on], asked_on == [on], []
                    right, wrong = seen[0] == seen[1] and asked and not astray and error == (['OutOfMemoryError'] if refused else []), []
                    for each in (False,) + (True,) * EVERY_5:
                        for k in range(1, 1000):
                            cut, astray, came, _ = stream_after(run, how, k, each)
                            if not came:
                                break
                            if cut[0] != cut[1] or astray:
                                wrong.append((came[0], [hex(x) for x in cut], astray))
                        steps.append(k - 1)
                    check(right and not wrong and all(1 < x < 900 for x in steps), f"15 CuPy's stack of streams as in {'14.3' if OwnStream.mended else '14.2'}, {what}{', refused' if refused else ''}, "
                          f"the program's stream {getattr(how, '__name__').replace('<lambda>', 'none')}: before and after {[hex(x) for x in seen]}, asked on {on_which}, {error}; "
                          f'Ctrl+C at each of {steps} points: another stream current, or a block lost, after {len(wrong)} {wrong[:3]}')
finally:
    vars(cupy.cuda).clear()
    vars(cupy.cuda).update(kept_cuda)
    if had_empty is None:
        del cupy.empty
    else:
        cupy.empty = had_empty
    wr._lend_cupy_streams.clear()


# 16: CuPy's current stream and device as the program chose them, on two devices, the output on either
class There(Array):
    __module__ = 'cupy'
    device = CupyDevice(1)
    __cuda_array_interface__ = dict(Array.__cuda_array_interface__, data=(2 << 30, False))


def chosen(device, *how):
    # (on each device its own streams: used, entered, or used inside an entered one; then device made current. What undoes it)
    undo = []
    for d in (1, 0):
        CupyDevice(d).use()
        for i, (kind, s) in enumerate(how):
            s = s if s is not None else Stream(100 * (d + 1) + i, d)
            kept.append(s)
            if kind == 'use':
                s.use()
            else:
                s.__enter__()
                undo.append(s)
    CupyDevice(device).use()

    def back():
        for s in reversed(undo):
            s.__exit__()
        for d in (1, 0):
            CupyDevice(d).use()
            Stream.null.use()
    return back


def refuses(n):
    raise OutOfMemory('the allocator failed')


@functools.lru_cache(None)
def unbroken(code):
    # (where Python raises no interrupt, while a trace function can raise one: before a try, whose place is one of these, and from 3.14 on
    # after a branch not taken. See finally in _idle_read)
    return {i.offset for i in dis.get_instructions(code) if i.opname in ('NOP', 'NOT_TAKEN', 'SETUP_FINALLY', 'SETUP_WITH')}


def at_each_step(f):
    # (f() with Ctrl+C before each instruction of the wrapper's own functions in turn, until it runs to its end: how many, and those
    # after which the streams or the device are not what they were)
    was, wrong = current.state(), []
    for k in range(5000):
        left, came = k, None

        def step(frame, event, arg):
            nonlocal left, came
            if frame.f_code.co_filename != wr.__file__:
                return None
            frame.f_trace_opcodes = True
            if event == 'opcode' and came is None and frame.f_lasti not in unbroken(frame.f_code):
                if left == 0:
                    came = frame.f_code.co_name, frame.f_lineno
                    raise KeyboardInterrupt('step')
                left -= 1
            return step
        sys.settrace(step)
        try:
            f()
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        if current.state() != was:
            wrong.append(came or ('at its end', 0))
        if came is None:
            return k, wrong


sys.modules['cupy'], kept, made_on, made_with = cupy, [], [], []
cupy.empty = lambda shape, dtype=None, order='C': (made_on.append((current.device, current.streams[current.device].ptr)), made_with.append(weakref.ref(current.streams[current.device]))) and 'array'
for what, how in (('no stream chosen', ()), ('s.use()', [('use', None)]), ('with s:', [('with', None)]), ('with s: t.use()', [('with', None), ('use', None)]),
                  ('s.use(); with t:', [('use', None), ('with', None)]), ('with s: with t:', [('with', None)] * 2), ('Stream.null.use()', [('use', Stream.null)]),
                  ('Stream.ptds.use()', [('use', Stream.ptds)]), ('with Stream.ptds:', [('with', Stream.ptds)]), ('with s: Stream.null.use()', [('with', None), ('use', Stream.null)])):
    # (not set, CuPy lends on its default streams alone)
    wrong, borrowed, steps, own_stream = [], 0, 0, bool(how) and how[-1][1] is not Stream.null
    for device in (0, 1):
        for out in (Array(), There()):
            for value, pieces in ((None, (1024 * M,)), (None, (520 * M, 300 * M)), (None, ()), ('1', (1024 * M,)), ('0', (1024 * M,))):
                # (the pool's memory is of the output's GPU)
                current.choose(out.device.id)
                A, lib = (lent(value, 0) if value == '1' else new(64 * M + sum(pieces), 600 * M, value)[1:])
                if value != '1':
                    idle(A, *pieces)
                back = chosen(device, *how)
                was = current.state()
                got = read(out)
                borrowed += any(n for _, n in got[0])
                if current.state() != was or got[1] or A.used:
                    wrong.append((device, out.device.id, value, pieces, got))
                back()
        for stream in (None, 0, 2, 77, Stream(78, device), types.SimpleNamespace(cuda_stream=79)):
            back = chosen(device, *how)
            was, own = current.state(), current.streams[device].ptr
            del made_on[:]
            CupyDevice.made_current = 0
            with warnings.catch_warnings():
                warnings.simplefilter('error')
                try:
                    wr._cupy_empty_on(cupy, stream, (1,), 'u1', 'C')
                except Warning as e:
                    wrong.append((device, 'a new array', stream, repr(e)))
            if (stream == 77 or hasattr(stream, 'cuda_stream')) and made_with[-1]() is not None:
                # (CuPy's MemoryAsync frees on that object while it lives, and the program's stream may be gone by then)
                wrong.append((device, 'a new array', stream, "the object made for the stream's handle is kept"))
            if CupyDevice.made_current:
                wrong.append((device, 'a new array', stream, 'the current device made current again'))
            want = own if stream is None else stream if isinstance(stream, int) else getattr(stream, 'cuda_stream', None) or stream.ptr
            if current.state() != was or made_on != [(device, want)]:
                wrong.append((device, 'a new array', stream, made_on[:]))
            back()
        # (an allocator that fails, and Ctrl+C at every step)
        A, lib = new(1088 * M, 600 * M)[1:]
        idle(A, 1024 * M)
        whole, whole_empty, back = cupy.cuda.alloc, cupy.empty, chosen(device, *how)
        was = current.state()
        for there in (0, 1):
            cupy.cuda.alloc, CupyDevice.made_current = refuses, 0
            try:
                wr._lend_alloc('cupy', 64 * M, there, 77)
                wrong.append('no error')
            except OutOfMemory:
                pass
            cupy.cuda.alloc = whole
            if there == device and CupyDevice.made_current:
                wrong.append((device, 'a block', 'the current device made current again'))
            if current.state() != was:
                wrong.append((device, there, 'after an error of the allocator'))
        cupy.empty = lambda *a, **k: refuses(1)
        try:
            wr._cupy_empty_on(cupy, 77, (1,), 'u1', 'C')
        except OutOfMemory:
            pass
        cupy.empty = whole_empty
        if current.state() != was:
            wrong.append((device, 'a new array, after an error of the allocator'))

        def borrow():
            grant = []
            try:
                wr._lend_alloc('cupy', 64 * M, 1 - device, 77, grant)
            finally:
                for held in grant:
                    held.mem.free()
        for f in (borrow, lambda: wr._cupy_empty_on(cupy, 77, (1,), 'u1', 'C')):
            k, at = at_each_step(f)
            steps += k
            wrong += [(device, 'Ctrl+C', *x) for x in at]
        if A.used:
            wrong.append('blocks out')
        if Driver.kept:
            wrong.append(f'{Driver.kept} primary contexts kept')
            Driver.kept = 0
        back()
    check(not wrong and borrowed == (4 if own_stream else 12) and steps > 200, f"16 CuPy, {what}: its current streams and device after reads ({borrowed} borrowed), new arrays, errors and Ctrl+C at "
          f"{steps} steps: {'as before' if not wrong else f'CHANGED in {len(wrong)}: {wrong[:4]}'}")
del cupy.empty


# 17: the program's own arrays, freed, are CuPy's idle memory, of which the wrapper knows nothing, with less free on the device than a read needs: borrowed
# all the same, at every read for as long as that lasts. From the first read on; after a read whose block the pool refused (a moment short of memory, in
# which its cache was emptied); and after reads that found nothing idle
def short_for_a_while(refused, looks, free=200 * M, reads=1000):
    dev, A, lib = new(free + 4096 * M, 600 * M)
    was, said_no = MemoryPool.malloc, 0
    arrays = [A.malloc(1024 * M) for _ in range(4)]
    if refused:
        def malloc(self, n):
            nonlocal said_no
            said_no += 1
            A.empty_cache()
            raise OutOfMemoryError('Out of memory allocating')
        A.free(arrays.pop())
        MemoryPool.malloc = malloc
        try:
            read(Array())
        finally:
            MemoryPool.malloc = was
        # (that read took its buffers from what the pool gave back: given up, and the program's array there again)
        dev.free, lib.own = dev.free + lib.own, 0
        arrays.append(A.malloc(1024 * M))
    for _ in range(looks):
        clock.sleep(0.07)
        read(Array())
    for a in arrays:
        A.free(a)
    began, got = clock.now, []
    asked, emptied = dev.asked, A.emptied
    for _ in range(reads):
        calls, error = read(Array())
        got.append((clock.now - began, any(c == ('lent', 600 * M) for c in calls) and not error))
        clock.sleep(0.07)
    first = next((t for t, lent in got if lent), None)
    return said_no, first, sum(lent for t, lent in got if first is not None and t >= first), sum(t >= (first or 0) for t, _ in got), len(A.used), dev.asked - asked, A.emptied - emptied


for what, refused, looks, within in (("the program's freed arrays", False, 0, 0), ('after a refused block', True, 0, 0), ('after reads with nothing idle', False, 3, 0),
                                     ('after both', True, 3, 0)):
    said_no, first, borrowed, of, used, asked, emptied = short_for_a_while(refused, looks)
    check(bool(said_no) == refused and first is not None and first <= within and borrowed == of > 900 and not used and not asked and not emptied,
          f'17 CuPy, {what} ({said_no} refused), the device short for 70 s: the first read that borrows after {first if first is None else round(first, 2)} s, then {borrowed} of {of}; blocks out {used}, the device asked {asked} times, '
          f'the cache emptied {emptied} times')


# 20: two GPUs. After a call on GPU 1 whose work may still run, a short read on GPU 0 borrows nothing; nor once that work has ended; one more call on
# GPU 1, and it borrows again. The same where the call was the sibling library's, whose wrapper says when that is
def on(cls, d):
    x = cls()
    x.device = types.SimpleNamespace(index=d) if cls is Tensor else CupyDevice(d)
    x.at = d + 1 << 30
    x.__cuda_array_interface__ = dict(Array.__cuda_array_interface__, data=(x.at, False))
    return x


for name, cls in (('PyTorch', Tensor), ('CuPy', Array)):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    for whose in ('ours', "cpp-tiff's"):
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        there, still, theirs = sys.modules.get('cpptiff.cpptiffwrappers'), [True], [False]
        sys.modules['cpptiff.cpptiffwrappers'] = types.SimpleNamespace(_gpu_lost_work=lambda device=None: theirs[0] and device in (None, 1))
        wr.pybind11_gpu_set_aside_on = lambda device: int(device == 1 and still[0])

        def short_read():
            lib.own, dev.free = 0, 64 * M
            return [c[0] for c in read(on(cls, 0))[0]]

        def call_on_1(ends):
            # (with room: not short)
            lib.own = lib.need
            whole, wr.pybind11_read_zarr_gpu = lib, (lambda *a: (a[9].extend(a[8]), a[7].extend([None, True, ('GPU: the GPU did not finish this read in time; its work may still write into out', 0, 0, 0, False, False, *NOBODY)]), a[7][2])[2]) if ends else lib
            try:
                wr._read_gpu([('a.zarr', None, None, on(cls, 1))], 'C', 1, None)
            except RuntimeError as e:
                return 'may still' in str(e)
            finally:
                wr.pybind11_read_zarr_gpu = whole
            return True
        got = [short_read()]
        theirs[0] = whose == "cpp-tiff's"
        fine = theirs[0] or call_on_1(True)
        got += [short_read() for _ in range(3)]
        still[0] = False
        got += [short_read() for _ in range(3)]
        # (cpp-tiff's: a call of its own there, after which its wrapper says no)
        theirs[0] = False
        fine = fine and (whose != 'ours' or call_on_1(False))
        got += [short_read() for _ in range(2)]
        if there is None:
            del sys.modules['cpptiff.cpptiffwrappers']
        else:
            sys.modules['cpptiff.cpptiffwrappers'] = there
        check(fine and got == [LENT] + ([SILENT] * 6 if whose == 'ours' else [ASKED] * 6) + [LENT] * 2 and not A.used,
              f'20 {name}, short reads on GPU 0, before, after a call of {whose} on GPU 1 timed out (3), its work ended (3), one more call on GPU 1 (2): {got}')
    # 21: an error of the read in the block that says both that memory was short and that its work may still run: the block is not given back, no other
    # call is made, and its GPU is paused
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    lib.fail, lib.set_aside = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free, for its smallest part); its work may still write into out', 1
    got = read(cls())
    check(marks(got) == LENT and len(A.used) == 1 and 0 in wr._lend_lost and 'may still' in got[1],
          f'21 {name}, short of memory and its work may still run: {got}, blocks out {len(A.used)}, paused {0 in wr._lend_lost}')
sys.modules['cupy'] = cupy


# 23: a CUDA context of the program's own (cuCtxCreate): borrowed only for memory in the GPU's primary context, while that, none or one of another GPU is
# current, also with CPPZARR_GPU_LEND=1 and for writes; else the allocator is not asked: the program's kernels may still use what it has freed,
# on the default stream of a context that the library does not wait for. The program's context is current afterwards, also after Ctrl+C at each step. Idle memory of another context, which the library refuses: two blocks in a row,
# then the allocator is asked for none for outputs of that context; an output of the memory's own borrows
def of(cls, c):
    x = cls()
    x.at, x.device = c << 30, types.SimpleNamespace(index=0) if cls is Tensor else CupyDevice(0)
    x.__cuda_array_interface__ = dict(Array.__cuda_array_interface__, data=(x.at, False))
    return x


def in_context(c, f):
    before, current.context = current.context, c
    try:
        return f()
    finally:
        current.context = before


for name, cls in (('PyTorch', Tensor), ('CuPy', Array)):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)

    def short_read(c):
        lib.own, dev.free = 0, 64 * M
        got = [x[0] for x in read(of(cls, c))[0]]
        return got, 'block' in world.asks or 'pool' in world.asks
    for now, mem in ((OWN, OWN), (OWN, 1), (1, OWN), (0, OWN), (0, 1), (2, OWN), (OWN + 1, 1), (1, 1)):
        def begin():
            global dev, A, lib
            dev, A, lib = new(1088 * M, 600 * M)
            in_context(mem, lambda: idle(A, 1024 * M))
            Driver.kept = 0
        begin()
        current.context = now
        was, one = current.state(), mem == 1 and now != OWN
        world.where.clear()
        got, where = short_read(mem)[0], set(world.where)
        same = current.state() == was
        steps, changed = at_each_step(lambda: short_read(mem))
        same = same and [c[0] for c in lib.calls] == (LENT if one else ASKED)
        check(got == (LENT if one else ASKED) and where == ({mem} if one else set()) and same and not changed and not A.used and not Driver.kept and gc.isenabled() and steps > 60,
              f"23 {name}, context {now} current, the output's {mem}: {got}, the allocator asked in {where}, contexts afterwards {'as before' if same else current.state()}, Ctrl+C at {steps} steps: changed after "
              f'{len(changed)} {changed[:3]}, blocks out {len(A.used)}, primary contexts kept {Driver.kept}')
    # (CPPZARR_GPU_LEND=1, reads and writes: a call that needs 300 MiB, its need learnt from one before; and a small one that has no room, made once more)
    def words(kind, start=''):
        return f"GPU: Not enough GPU memory for this {'read' if kind == 'r' else 'write'} (9 MiB more needed{start}, 1 MiB free, for its smallest part)"
    held = []
    for now, mem in ((OWN, OWN), (OWN, 1), (1, OWN), (0, OWN), (0, 1), (2, 1), (2, OWN), (OWN + 1, 1), (1, 1)):
        for kind in 'rw':
            for small in (False, True):
                dev, A, lib = new(1088 * M, 600 * M, '1')
                in_context(mem, lambda: idle(A, 1024 * M))
                for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_starved, wr._lend_vain, wr._lend_refused, wr._lend_misfits):
                    d.clear()
                calls = []

                def call(lend, ptr, n, holder=None):
                    # (a small one fails in the run that keeps the library's own buffers, once its kind is known)
                    calls.append((lend & 15 if lend >= 0 else lend, n >> 20))
                    r = (words(kind) if small and len(calls) == 2 else '', (8 if small else 300) * M, 0)
                    if holder is not None:
                        holder.extend((None, False, r))
                    return r
                for current.context, m in ((1, 1), (now, mem)):
                    wr._lent_call(call, of(cls, m), kind, 300 * M, 0)
                lent_it = calls[-1][0] == 0 and calls[-1][1] > 0
                ok = (calls[0] == (0, 0) and calls[1:-1] == [(1, 0)] * small and (lent_it if mem == 1 and now != OWN else calls[-1] == (-1, 0)) and
                      # (CuPy, asked on a thread without a context, makes the primary one current)
                      not A.used and not Driver.kept and current.context in (now, now or int(name == 'CuPy')))
                held.append((ok, now, mem, kind, small, calls, current.context, Driver.kept, len(A.used)))
    check(all(h[0] for h in held), f"23 {name}, CPPZARR_GPU_LEND=1, a block only where no context of the program's own is the memory's or current: {[h[1:] for h in held if not h[0]] or 'as wanted'}")
    dev, A, lib = new(1088 * M, 600 * M)
    in_context(OWN, lambda: idle(A, 1024 * M))
    got = []
    for _ in range(3):
        got.append(short_read(1))
    check([g[0] for g in got] == [IN_VAIN] * 2 + [SILENT] and [g[1] for g in got] == [True] * 2 + [False] and
          not wr._lend_unlendable and not A.used, f"23 {name}, idle memory of the program's context, outputs of the primary one: {got}, "
          f'types refused for good {len(wr._lend_unlendable)}, blocks out {len(A.used)}')
    # (one block that does not fit, then one that does, then one that does not: not two in a row)
    dev, A, lib = new(1088 * M, 600 * M)
    in_context(OWN, lambda: idle(A, 1024 * M))
    got = [short_read(1)[0]]
    contexts.update({a: 1 for a in A.segs})
    got.append(short_read(1)[0])
    contexts.update({a: OWN for a in A.segs})
    got += [short_read(1)[0] for _ in range(3)]
    check(got == [IN_VAIN, LENT, IN_VAIN, IN_VAIN, SILENT], f"23 {name}, a block of another context, one of the output's, then others' again: {got}")
    current.choose(0)
    if name == 'CuPy':
        # (CuPy's current stream of the output's context, and of another: that read is on the default stream, where CuPy lends. Not set, it lends on neither: a stream
        # above 1, and memory in a context of the program's own)
        for c, stream, of_, on in ((1, 0x77, 1, 0x77), (OWN, 0x77, 1, 0), (1, 0x77, OWN, 0), (1, 2, 1, 2), (1, 1, 1, 1)):
            dev, A, lib = new(1088 * M, 600 * M)
            in_context(c, lambda: idle(A, 1024 * M))
            Driver.streams[0x77], mine = of_, Stream(stream, 0)
            mine.use()
            del Driver.waited[:]
            got = short_read(c)[0], lib.handle, current.streams[0] is mine, Driver.waited == ([] if on else [0x77])
            Stream.null.use()
            lends = c == 1 and on <= 1
            check(got == (LENT if lends else ASKED, on, True, True), f"23 {name}, stream {stream:#x} of context {of_} current, the output's context {c}: {got[0]} on stream {got[1]:#x}, wanted {on:#x}, the stream as before {got[2]}, waited for where it is of another context {got[3]}")
        Driver.streams.clear()
        current.choose(0)
    # (CPPZARR_GPU_LEND=1, a small call that its caller made, and that failed for want of memory, handed on as write_zarr and _read_gpu do, nothing to
    # be lent: made once more as with 0, whose outcome it has, and whose error, with nothing about runs and waits that were none)
    held = []
    for kind in 'rw':
        for start in ('', " (600 MiB of it for nvCOMP's start on this GPU)"):
            for made in (False, True):
                for again in ('', words(kind, start)):
                    new(1088 * M, 600 * M, '1')
                    for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_starved, wr._lend_vain, wr._lend_refused, wr._lend_misfits):
                        d.clear()
                    calls = []

                    def call(lend, ptr, n, holder=None):
                        calls.append((lend & 15 if lend >= 0 else lend, n >> 20))
                        r = (again if lend < 0 else words(kind, start) if learnt else '', 8 * M, 0)
                        if holder is not None:
                            holder.extend((None, False, r))
                        return r
                    learnt, small, current.context = False, (kind, cls, (300 * M).bit_length()), 1
                    wr._lent_call(call, of(cls, 1), kind, 300 * M, 0, small=small)
                    learnt, current.context, failed, err = True, OWN, None, ''
                    del calls[:]
                    if made:
                        failed = call(1, 0, 0)[:2]
                        wr._lend_starve(small, 0)
                    try:
                        wr._lent_call(call, of(cls, 1), kind, 300 * M, 0, small=small, got=failed)
                    except wr._LibraryError as e:
                        err = str(e)
                    held.append((calls == [(1, 0), (-1, 0)] and err == again, kind, start, made, calls, err))
    check(all(h[0] for h in held), f"23 {name}, CPPZARR_GPU_LEND=1, a small call without room, nothing to be lent: {[h[1:] for h in held if not h[0]] or 'as with 0'}")
    current.choose(0)
    # (CPPZARR_GPU_LEND=1, a write whose data must be copied first: asked of the copy, not of the data given, which is in the primary context
    # throughout: lent for a copy there, not for one in a block of the program's context)
    dev, A, lib = new(1088 * M, 600 * M, '1')
    idle(A, 1024 * M)
    for d in (wr._lend_hints, wr._lend_small, wr._lend_turns, wr._lend_starved, wr._lend_vain, wr._lend_refused, wr._lend_misfits):
        d.clear()
    folder, writes, were = tempfile.mkdtemp(), [], {k: getattr(wr, k) for k in ('pybind11_write_zarr_gpu', '_cuda_data', '_gpu_ready')}

    def write(*a):
        writes.append((a[1] >> 30, a[19], a[21] >> 20))
        a[22].extend([None, False, ('', 300 * M, 300 * M, 0, False, False)])
        return a[22][2]
    wr.pybind11_write_zarr_gpu, wr._cuda_data = write, lambda data: (data.__cuda_array_interface__['data'][0], '|u1', (1, 8, 8), (64, 8, 1))
    cls.ndim, cls.shape = 3, (1, 8, 8)
    for i, c in enumerate((1, 1, OWN, 1)):
        wr._gpu_ready = lambda data, *a: of(cls, c)
        cppzarr.write_zarr(os.path.join(folder, f'{i}.zarr'), of(cls, 1), order='C')
    vars(wr).update(were)
    shutil.rmtree(folder, ignore_errors=True)
    check(writes == [(1, 0, 0), (1, 0, 300), (OWN, -1, 0), (1, 0, 300)] and not A.used,
          f'23 {name}, CPPZARR_GPU_LEND=1, writes of a copy, in the primary context, twice, in the program\'s, in the primary one (context, lend, MiB): {writes}')
    # (why, as CPPZARR_GPU_PROFILE says it)
    said = []
    for now, mem, stream in ((OWN, 1, 0), (1, OWN, 0), (OWN, OWN, 0)) + ((1, 1, 0x77),) * (name == 'CuPy'):
        dev, A, lib = new(1088 * M, 600 * M)
        in_context(mem, lambda: idle(A, 1024 * M))
        current.context = now
        Stream(stream, 0).use()
        os.environ['CPPZARR_GPU_PROFILE'] = '1'
        with contextlib.redirect_stderr(io.StringIO()) as err:
            short_read(mem)
        del os.environ['CPPZARR_GPU_PROFILE']
        Stream.null.use()
        current.choose(0)
        said.append(err.getvalue())
    check(all("nothing borrowed (a CUDA context of the program's own" in x for x in said[:3]) and all("a stream other than CuPy's default one" in x for x in said[3:]),
          f'23 {name}, nothing borrowed, and why: {said}')
sys.modules['cupy'] = cupy


# 5: CuPy's pool over managed memory, of CuPy 13's shape and 14's, CPPZARR_GPU_LEND not set and 1: its block goes back at once, one request a read (with 1 two in
# the first one, which is lent nothing before its call: in the middle of it, and for its run once more), no other sizes, and the calls are as with 0. The program changes its pool as it runs: the usual one lends, before and after, and so does PyTorch
sys.modules['cupy'] = cupy
usual_pool = pool
for old, value in itertools.product((False, True), (None, '1')):
    pools, got = {u: MemoryPool(None, u, old) for u in (malloc_plain, malloc_managed)}, []
    for under in (malloc_plain, malloc_managed, malloc_managed, malloc_plain, malloc_managed, None):
        pool = pools.get(under, usual_pool)
        A, lib = lent(value, 0)
        before, g, asks = A.state()[1:], [], 0
        for _ in range(2):
            g.append(read(Array() if under else Tensor()))
            asks += world.asks.count('pool')
        got.append((under.__name__ if under else 'PyTorch', any(n for calls, _ in g for _, n in calls), asks, {e[:40] for _, e in g}, A.state()[1:] == before and not A.used,
                    [[m for m, _ in calls] for calls, _ in g]))
    pool = MemoryPool(None, malloc_managed, old)
    A, lib = lent('0', 0)
    refused = {read(Array())[1][:40] for _ in range(2)}
    check([g[1] for g in got] == [True, False, False, True, False, True] and all(g[4] for g in got) and [g[3] for g in got] == [{''}, refused, refused, {''}, refused, {''}] and
          all(1 <= g[2] <= 2 + (value == '1') for g in got[1:3]),
          f"5 CuPy, CPPZARR_GPU_LEND={value}, pools as in {'13' if old else '14'} (memory, lent, requests, errors, all back, calls): {got}, with 0 {refused}")
pool = usual_pool


# 5: Ctrl+C just as the thread's capture mode has been relaxed for CuPy's or PyTorch's work before a read or write (_gpu_library_call), pending as a
# function of C returns, before what it returned is kept (on every Python): the mode is the thread's own afterwards. (The wrapper that relaxed it
# by one call and set it back by another left it relaxed)
modes, whole_relaxed = [], wr.pybind11_gpu_relaxed


def relax_in_c():
    # (one call of C that relaxes the mode and has Ctrl+C come before it returns)
    return functools.partial(collections.deque, map(functools.partial.__call__, (functools.partial(modes.append, 1), functools.partial(_thread.interrupt_main))), 0)


def relaxed_in_c(f):
    modes.append(1)
    try:
        _thread.interrupt_main()
        return f()
    finally:
        modes.clear()


wr.pybind11_gpu_relax_capture_mode, wr.pybind11_gpu_restore_capture_mode, wr.pybind11_gpu_relaxed = relax_in_c(), lambda mode: modes.clear(), relaxed_in_c
got = 'nothing raised'
try:
    wr._gpu_library_call('a copy', lambda: None, relaxed=True)
    time.sleep(0)
except KeyboardInterrupt:
    got = 'interrupted'
check(got == 'interrupted' and not modes, f"5 Ctrl+C as the capture mode has been relaxed: {got}, the mode {'LEFT RELAXED' if modes else 'as before'}")
del wr.pybind11_gpu_relax_capture_mode, wr.pybind11_gpu_restore_capture_mode
wr.pybind11_gpu_relaxed = whole_relaxed


# 5: a signal handler of the program's own that raises (a time limit by SIGALRM) while the read's block is out: raised to the caller as the library returns, everything back
if hasattr(signal, 'SIGALRM'):
    def limit(*a):
        raise TimeoutError("the program's time limit")
    before = signal.signal(signal.SIGALRM, limit)
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    lib.meanwhile = {'lent': lambda: os.kill(os.getpid(), signal.SIGALRM)}
    try:
        got = read(Tensor())
    except TimeoutError as e:
        got = str(e)
    signal.signal(signal.SIGALRM, before)
    check(got == "the program's time limit" and [c[0] for c in lib.calls] == LENT and not A.used and gc.isenabled(), f"5 a time limit of the program's, while a block is out: {got!r}")
    # (and as the wrapper looks, before the read, whether it may borrow: raised too, with nothing asked and nothing read. An error of PyTorch's there only keeps the read from borrowing)
    class Limit(Exception):
        pass

    def alarm():
        os.kill(os.getpid(), signal.SIGALRM)
        for _ in range(1000):
            pass
    for error in (TimeoutError("the program's time limit"), Limit("the program's time limit")):
        def limit(*a):
            raise error
        signal.signal(signal.SIGALRM, limit)
        dev, A, lib = new(1088 * M, 600 * M)
        idle(A, 1024 * M)
        node, torch._C._current_autograd_node = torch._C._current_autograd_node, alarm
        try:
            got = read(Tensor())
        except (TimeoutError, Limit) as e:
            got = e
        torch._C._current_autograd_node = node
        signal.signal(signal.SIGALRM, before)
        check(got is error and not lib.calls and not A.used and gc.isenabled(), f"5 a time limit of the program's ({type(error).__name__}), as the wrapper looks whether the read may borrow: {got!r}, library calls {len(lib.calls)}")


# 22: a read whose library call ends with its outcome not known (an exception with the marker alone in its holder), and Ctrl+C at each step from there to
# its end, both exceptions kept (Python 3.9: before each instruction too): its output, into which the GPU may still write, is kept for good, beside the
# entry that an earlier one left; its GPU is paused and garbage collection on. For the first call and for the
# one made once more after a failure for want of memory
def unknown(k, out, which, each):
    dev, A, lib = new(1088 * M, 600 * M)
    idle(A, 1024 * M)
    lib.mute = [6]
    wr._kept_after_lost_work.append(out)
    raised, n, came, keep = [], 0, [], None

    def call(*a):
        raised.append(True)
        a[7].append(None)
        raise KeyboardInterrupt('in the library')

    def step(frame, what):
        nonlocal n
        n += 1
        if n == k:
            came.append((frame.f_code.co_name, frame.f_lineno, what))
            raise KeyboardInterrupt(f'step {k}')

    def prof(frame, event, arg):
        if raised and not came and event not in ('c_call', 'c_exception') and frame.f_code.co_filename == wr.__file__:
            step(frame, event if event != 'c_return' else getattr(arg, '__name__', ''))

    def trace(frame, event, arg):
        if came or frame.f_code.co_filename != wr.__file__:
            return None
        frame.f_trace_opcodes = True
        if event == 'opcode' and raised and not passes(frame):
            step(frame, 'instruction')
        return trace
    wr.pybind11_read_zarr_gpu, wr.pybind11_gpu_set_aside_on = call, lambda device: 1
    hook, sys.unraisablehook = sys.unraisablehook, lambda u: None
    (sys.settrace if each else sys.setprofile)(trace if each else prof)
    try:
        wr._read_gpu([('a.zarr', None, None, out)], 'C', 1, None)
    except BaseException as e:
        keep = e
    finally:
        (sys.settrace if each else sys.setprofile)(None)
        sys.unraisablehook = hook
    state = len(raised), sum(x is out for x in wr._kept_after_lost_work) - 1, len(A.used), 0 in wr._lend_lost, gc.isenabled(), len(wr._lend_kept)
    gc.enable()
    del wr._kept_after_lost_work[:]
    return came, (state[0], min(state[1], 1), *state[2:]), type(keep).__name__


for name, out in (('PyTorch', Tensor()), ('CuPy', Array())):
    if name == 'CuPy':
        sys.modules['cupy'] = cupy
    else:
        sys.modules.pop('cupy', None)
    for which, what in (('first', 'the call'),):
        want, steps, wrong = (1, 1, 0, True, True, 0), [], []
        for each in (False,) + (True,) * (sys.version_info[:2] == (3, 9)):
            for k in range(1, 5000):
                came, state, ended = unknown(k, out, which, each)
                if state != want or ended != 'KeyboardInterrupt':
                    wrong.append((came, state, ended))
                if not came:
                    break
            steps.append(k - 1)
        check(not wrong and all(10 < x < 4999 for x in steps), f'22 {name}, {what}, the outcome not known, Ctrl+C at each of {steps} steps after it: (calls ended so, the output kept, blocks kept, the GPU '
              f'paused, collections on, entries) not {want} after {len(wrong)} {wrong[:4]}')
sys.modules['cupy'] = cupy


n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
for name in ('CuPy', 'PyTorch'):
    if name == 'PyTorch':
        del sys.modules['cupy']
    runs, other = [], 0
    for seed in range(n):
        x, y = Model(name), Model(name)
        runs.append((program(seed, x, None), program(seed, y, '0')))
        other += other_memory(x.log, y.log)
    lent, worse = sum(a[1] > 0 for a, b in runs), sum(worse_than(a[0], b[0]) for a, b in runs)
    more, failed = sum(len(b[0]) > len(a[0]) for a, b in runs), [sum(r[i][2] for r in runs) for i in (0, 1)]
    check(not worse and not other and lent > n // 6 and failed[0] <= failed[1], f'3 {name}, {n} random programs, {lent} of them lent something: {worse} had a request '
          f'refused that CPPZARR_GPU_LEND=0 serves, {more} had fewer refused, {other} found other memory free; reads that failed {failed[0]}, with 0 {failed[1]}')
print(f'idle threads that Python 3.12 had not counted: {sum(uncounted)}, at {sum(map(bool, uncounted))} of {len(uncounted)} looks')
print(f"new pools taken, as a pool's count of idle threads was too low: {len(renewed)} times{' (' + ', '.join(renewed) + ')' if renewed else ''}")
print('cppzarr idle memory tests', f'FAILED ({bad} checks)' if bad else 'PASSED')
sys.exit(bad > 0)
