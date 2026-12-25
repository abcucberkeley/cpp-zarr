# GPU reads and writes after one that timed out with its work still queued (Linux, an NVIDIA GPU, CuPy; run by hand:
# python gpu_lost_work.py <dir>; about 5 minutes). A kernel on a stream of its own fills every SM for SPIN seconds, so
# that a read's or write's GPU work cannot run:
# (i)   a read on a non-blocking stream S with CPPZARR_GPU_TIMEOUT=3 fails after about 3 s ("its work may still write
#       into out"); the caller's own copy on S right after it is done at once (the read's work is on the library's
#       streams); reads right after it, a small one, one bigger than it (whose buffers would have to grow) and one on
#       another non-blocking stream, fail within 0.1 s with "the GPU is still running the work of an earlier call
#       that timed out" and touch nothing; gpu_release_buffers() returns at once; once the kernel and the lost work
#       end, a read reads the array as the CPU does;
# (ii)  the same for a write ("its work may still read the data"), then a write that reads back right;
# (iii) reads right after a lost read on stream 0 and with stream=None (the legacy default stream);
# (iv)  two threads on one stream (S, then stream 0), the second's call started 0.5 s after the first's, before the
#       first times out: the second, already under way, ends on its own clock (its own limit of 3 s), never waiting
#       for the first's work; for reads and for writes;
# (v)   pinned buffers of reads decoded on the host from overlapping threads stay one per slot (see below);
# (vi)  with lending (CPPZARR_GPU_LEND=1; run it unset too; (vii) sets both itself): the GPU memory CuPy's pool lent the read of (i) is kept with its out, and
#       the pool gives another block for that size on S; nothing is lent until the library says the GPU is clear of
#       that work; the refused reads 2 release nothing; after read 3 worked the block is no longer kept and CuPy's pool
#       gives its pointer again for its size on S (the other block given for that size held until then, so that the
#       released block is the only free one of its size on S), and the next read on S is lent again; after (iv) the
#       pool's bytes are reported (to be compared with a CPPZARR_GPU_LEND=0 run's).
# Outs and data kept after such an error (lending and CPPZARR_GPU_LEND=0): read 1's out kept, still after the refused
# reads 2, let go once read 3 worked; a gpu=True read that times out: once a call worked, CuPy's pool uses less by at
# least its array; write 1's data kept, let go once write 3 worked; a write of a reversed view (the wrapper copies it,
# once; the spinner started only after that copy has ended, so that the library's own work, not the caller's copy,
# waits behind it: a wait for the caller's work keeps the default limit, not CPPZARR_GPU_TIMEOUT) that times out: once
# a write worked, the pool uses less by at least the copy.
# (viii) work lost in a CUDA context of its own, C2 (cuCtxCreate), on this GPU (needs PyTorch; skipped without): a
#       kernel of C2's own fills the GPU, and a read into interface-only memory of C2 times out (CPPZARR_GPU_TIMEOUT=1).
#       While that kernel runs, reads into PyTorch tensors of the primary context work (4 MiB ones, which are lent
#       nothing anyway, then a 128 MiB one of a kind lent a block before the kernel), and the GPU stays paused
#       (_gpu_lost_work) and nothing is asked of an allocator (no block lent, none refused); the library, asked in a loop
#       while another thread captures and replays a small CUDA graph on the primary context, answers 1 and the captures
#       work; once the kernel has ended it answers 0 beside such captures, and a later such read (one of at most 10, 0.2 s apart) ends the pause. Then the same with a PyTorch tensor made while C2 was current as the lost
#       read's out: kept, through the primary context's reads beside the kernel, and let go once the GPU is clear. (The
#       wrapper asks the library about every context of the GPU: PyTorch and CuPy allocate in the current context, so
#       their caches can hold C2's memory, whose frees wait for C2's work.)
# (ix)  a forked child (of a process that read on the CPU, so that its writes run on the child's helper thread, and
#       never used CUDA) loses a write's work (CPPZARR_GPU_TIMEOUT=1, a CuPy spinner): its GPU paused, the data kept; once
#       the kernel has ended, the next write ends the pause, lets the data go, and reads back right.
# (vii) with two GPUs visible (skipped with one), twice: as the process lends, then with CPPZARR_GPU_LEND=0: while a
#       read's work is set aside on GPU 0 (CPPZARR_GPU_TIMEOUT=3; lending: GPU 1's calls that work leave GPU 0's kept
#       block kept), reads and writes there fail at once, and those on
#       GPU 1 (zstd 4 MiB, 128 MiB and 192 MiB reads, an lz4 128 MiB read and a zstd 128 MiB write, into CuPy arrays,
#       and a zstd read into a PyTorch tensor where PyTorch is there) give the right data with the kernel still
#       running; GPU 1 is still lent to (its second 128 MiB read takes a block) while GPU 0 is not;
#       gpu_release_buffers() frees GPU 1's kept buffers (with CPPZARR_GPU_LEND=0: all but 100 MiB, under 2 s) and
#       leaves GPU 0's free memory as it was (within 2 MiB); the refused reads wrote nothing; once the kernel has ended
#       GPU 0 works again; GPU 1's warm calls take 0.7 to 1.3 times their time after the kernel. Every call runs on a
#       thread with its device current and 120 s to return. Work set aside holds up its own GPU (CUDA context) only.
# (iii) and (iv) run on slots that the phases before made: the caller's copy on the legacy default stream can wait
# behind the kernels of a slot's stream that the driver runs on that stream's hardware channel, as it did on an A100
# for a slot first used while another was in use (see README).
# The process's first GPU calls are made before the kernel: CUDA's setup (first allocations, and loading the kernels,
# which waits for any kernel then running) is not bounded by CPPZARR_GPU_TIMEOUT.
import os
import sys
import threading
import time

import numpy as np
import cupy
import cppzarr

SPIN = 40
d = sys.argv[1]
os.makedirs(d, exist_ok=True)
dev = cupy.cuda.Device()
sms = dev.attributes['MultiProcessorCount']
# (a kernel that spins for ns nanoseconds, as PTX for compute capability 7.0, which the driver compiles for any GPU
# since Volta: a CUDA 13 NVRTC no longer compiles for Volta)
with open(os.path.join(d, 'spin.ptx'), 'w') as f:
    f.write('.version 7.0\n.target sm_70\n.address_size 64\n'
            '.visible .entry spin(.param .u64 ns){\n'
            ' .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n'
            ' ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n'
            'L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n')
spin = cupy.RawModule(path=os.path.join(d, 'spin.ptx')).get_function('spin')
spin_stream = cupy.cuda.Stream(non_blocking=True)


def start_spinner(seconds=SPIN):
    # (64 threads a block, 32 blocks an SM: every resident slot of Volta and later GPUs)
    spin((sms * 32,), (64,), (np.uint64(int(seconds * 1e9)),), stream=spin_stream)
    time.sleep(0.3)


failures = 0


def check(cond, what):
    global failures
    print(('ok    ' if cond else 'FAIL  ') + what, flush=True)
    failures += not cond


def attempt(f):
    t = time.perf_counter()
    try:
        f()
        return time.perf_counter() - t, ''
    except RuntimeError as e:
        return time.perf_counter() - t, str(e)


LOST = 'GPU: the GPU is still running the work of an earlier call that timed out'


def until_free(f):
    # (retried while the lost work runs, at most 2 minutes)
    t = time.perf_counter()
    while True:
        dt, m = attempt(f)
        if LOST not in m or time.perf_counter() - t > 120:
            return dt, m
        time.sleep(0.5)


def timeout(seconds):
    if seconds is None:
        os.environ.pop('CPPZARR_GPU_TIMEOUT', None)
    else:
        os.environ['CPPZARR_GPU_TIMEOUT'] = str(seconds)


big = ((np.arange(256 * 256 * 1024, dtype=np.uint64) // 7) % 4093).astype(np.uint16).reshape(256, 256, 1024)      # 128 MiB
bigger = ((np.arange(256 * 256 * 1536, dtype=np.uint64) // 5) % 4091).astype(np.uint16).reshape(256, 256, 1536)   # 192 MiB
small = ((np.arange(128 ** 3, dtype=np.uint64) // 3) % 4093).astype(np.uint16).reshape(128, 128, 128)
pb, pg, ps = (os.path.join(d, n) for n in ('big.zarr', 'bigger.zarr', 'small.zarr'))
for p, a in ((pb, big), (pg, bigger), (ps, small)):
    cppzarr.write_zarr(p, a, cname='zstd', chunks=[64, 64, 64])
g_big = cupy.asarray(np.asfortranarray(big))
g_small = cupy.asarray(np.asfortranarray(small))
# (CUDA's setup and nvCOMP's first use, before the kernel)
cppzarr.read_zarr(pb, gpu=True)
cppzarr.write_zarr(os.path.join(d, 'warm.zarr'), g_big, cname='zstd', chunks=[64, 64, 64])
dev.synchronize()
S = cupy.cuda.Stream(non_blocking=True)
B = cupy.cuda.Stream(non_blocking=True)


def empty(shape, zero=False):
    return (cupy.zeros if zero else cupy.empty)(shape, dtype=cupy.uint16, order='F')


# (i) reads (the outputs made, and zeroed, before the kernel)
o1, o2, o3, o4 = empty(big.shape), empty(small.shape, True), empty(bigger.shape, True), empty(small.shape, True)
host_bytes = np.full(small.shape, 7, dtype=np.uint16)
dev.synchronize()
start_spinner()
timeout(3)
dt, m = attempt(lambda: cppzarr.read_zarr(pb, out=o1, stream=S))
timeout(None)
check(2.5 < dt < 6 and 'its work may still write into out' in m, f"(i) read 1 on S, timeout 3 s: {dt:.2f} s, {m[:100]}")
from cppzarr import cppzarrwrappers as _w
pool = cupy.get_default_memory_pool()


def is_kept(x):
    return any(y is x for y in _w._kept_after_lost_work)


check(is_kept(o1), f"(i) read 1's out kept: {is_kept(o1)}")
lending = os.environ.get('CPPZARR_GPU_LEND', '') == '1'
if lending:
    # (vi) the block lent to read 1: kept for the life of the process; the pool gives another for its size on S
    lent = [b for b in _w._kept_after_lost_work if isinstance(b, cupy.cuda.MemoryPointer)]
    other = None
    if lent:
        with S:
            other = cupy.cuda.alloc(lent[-1].mem.size)
    check(len(lent) == 1 and other is not None and other.ptr != lent[-1].ptr and o1.device.id in _w._lend_lost,
          f"(vi) read 1's lent block kept ({len(lent)} kept, {lent[-1].mem.size >> 20 if lent else 0} MiB); the pool gives "
          f"another for its size on S: {other is not None and bool(lent) and other.ptr != lent[-1].ptr}; no lending until a call "
          f"works: {o1.device.id in _w._lend_lost}")
    kept_ptr, kept_size = (lent[-1].ptr, lent[-1].mem.size) if lent else (0, 0)
    # (other held until the check after read 3: given back now, it would be a second free block of that size on S, and
    # the pool could give either)
    del lent

    def block_kept():
        return any(isinstance(b, cupy.cuda.MemoryPointer) and b.ptr == kept_ptr for b in _w._kept_after_lost_work)
t = time.perf_counter()
o4.set(host_bytes, stream=S)
S.synchronize()
dt = time.perf_counter() - t
check(dt < 0.5, f"(i) the caller's own copy on S right after: done in {dt:.3f} s")
dt, m = attempt(lambda: cppzarr.read_zarr(ps, out=o2, stream=S))
check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(i) read 2, small, right after: {dt:.3f} s, {m[:100]}")
dt, m = attempt(lambda: cppzarr.read_zarr(pg, out=o3, stream=S))
check(dt < 0.1 and m.startswith(LOST), f"(i) read 2, bigger than read 1, right after: {dt:.3f} s, {m[:100]}")
dt, m = attempt(lambda: cppzarr.read_zarr(pg, out=o3, stream=B))
check(dt < 0.1 and m.startswith(LOST), f"(i) read 2, bigger, on another non-blocking stream: {dt:.3f} s, {m[:100]}")
t = time.perf_counter()
cppzarr.gpu_release_buffers()
dt = time.perf_counter() - t
check(dt < 0.1, f"(i) gpu_release_buffers() while the lost work runs: {dt:.3f} s")
check(not o2.get(order='A').any() and not o3.get(order='A').any(), "(i) the refused reads wrote nothing")
check(is_kept(o1), f"(i) read 1's out still kept after the refused reads 2: {is_kept(o1)}")
if lending:
    check(block_kept() and o1.device.id in _w._lend_lost, f"(vi) the refused reads 2 released nothing: the block still kept "
          f"({block_kept()}), the GPU still paused ({o1.device.id in _w._lend_lost})")
spin_stream.synchronize()
dt, m = until_free(lambda: cppzarr.read_zarr(pg, out=o3, stream=S))
S.synchronize()
check(m == '' and np.array_equal(o3.get(order='A'), bigger), f"(i) read 3 once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'the data'}")
check(not is_kept(o1), f"(i) read 1's out let go once read 3 worked: {not is_kept(o1)}")
if lending:
    # (vi) read 3 got past the lost work: read 1's block goes back to CuPy's pool, which gives its pointer again on S
    gone = not block_kept()
    with S:
        back = cupy.cuda.alloc(kept_size)
    check(gone and back.ptr == kept_ptr and o1.device.id not in _w._lend_lost,
          f"(vi) after read 3 worked: the block no longer kept ({gone}), the pool gives its pointer again for its size on S "
          f"({back.ptr == kept_ptr}), the GPU no longer paused ({o1.device.id not in _w._lend_lost})")
    del back, other
    # (vi) lending again after read 3 worked: the next read of read 1's kind on S is lent a block
    takes = []
    _take = _w._Lend.take

    def _counted(self, n):
        r = _take(self, n)
        takes.append((n, r))
        return r
    _w._Lend.take = _counted
    try:
        cppzarr.read_zarr(pb, out=o1, stream=S)
    finally:
        _w._Lend.take = _take
    S.synchronize()
    check(o1.device.id not in _w._lend_lost and len(takes) == 1 and takes[0][1] and np.array_equal(o1.get(order='A'), big),
          f"(vi) after read 3, a read of read 1's kind on S is lent {takes[0][0] >> 20 if takes else 0} MiB again: {takes}")

# (i) a gpu=True read that times out: its array kept, let go once a call worked (CuPy's pool uses less by its size)
dev.synchronize()
start_spinner(8)
timeout(3)
u0 = pool.used_bytes()
dt, m = attempt(lambda: cppzarr.read_zarr(pb, gpu=True, stream=S))
timeout(None)
u1 = pool.used_bytes()
spin_stream.synchronize()
dt2, m2 = until_free(lambda: cppzarr.read_zarr(ps, out=o2, stream=S))
S.synchronize()
u2 = pool.used_bytes()
check('its work may still write into out' in m and m2 == '' and u1 - u0 >= big.nbytes and u1 - u2 >= big.nbytes,
      f"(i) a gpu=True read that timed out ({m[:60]}): CuPy's pool used {(u1 - u0) >> 20} MiB more, then {(u1 - u2) >> 20} MiB less "
      f"once a read worked ({m2[:60] or 'it did'})")

# (ii) writes
start_spinner()
timeout(3)
dt, m = attempt(lambda: cppzarr.write_zarr(os.path.join(d, 'w1.zarr'), g_big, cname='zstd', chunks=[64, 64, 64], stream=S))
timeout(None)
check(2.5 < dt < 8 and 'its work may still read the data' in m and is_kept(g_big),
      f"(ii) write 1, timeout 3 s: {dt:.2f} s, {m[:100]}; its data kept: {is_kept(g_big)}")
dt, m = attempt(lambda: cppzarr.write_zarr(os.path.join(d, 'w2.zarr'), g_small, cname='zstd', chunks=[64, 64, 64], stream=S))
check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(ii) write 2 right after: {dt:.3f} s, {m[:120]}")
dt, m = attempt(lambda: cppzarr.read_zarr(ps, out=o2, stream=S))
check(dt < 0.1 and m.startswith(LOST), f"(ii) a read right after: {dt:.3f} s, {m[:100]}")
t = time.perf_counter()
cppzarr.gpu_release_buffers()
dt = time.perf_counter() - t
check(dt < 0.1, f"(ii) gpu_release_buffers() while the lost work runs: {dt:.3f} s")
spin_stream.synchronize()
pw = os.path.join(d, 'w3.zarr')
dt, m = until_free(lambda: cppzarr.write_zarr(pw, g_big, cname='zstd', chunks=[64, 64, 64], stream=S))
check(m == '' and np.array_equal(cppzarr.read_zarr(pw), big), f"(ii) write 3 once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'reads back right'}")
check(not is_kept(g_big), f"(ii) write 1's data let go once write 3 worked: {not is_kept(g_big)}")
# (ii) a write of a reversed view (the wrapper copies it) that times out: the copy let go once a write worked. The
# wrapper's copy (cupy.ascontiguousarray) runs on CuPy's current stream, which S waits for: queued behind the spinner,
# it would be the caller's own work, whose wait keeps the default limit (30 s and 1 s per 50 MB), not
# CPPZARR_GPU_TIMEOUT, and the write would wait the spinner out and work. So the copy is made and finished first, and
# the spinner started then, from within the wrapper's call of cupy.ascontiguousarray (called exactly once)
dev.synchronize()
timeout(3)
rev = g_big[::-1]
u0 = pool.used_bytes()
_contiguous0 = cupy.ascontiguousarray
copies = []


def contiguous_then_spin(*a, **k):
    c = _contiguous0(*a, **k)
    copies.append(c.nbytes)
    dev.synchronize()
    start_spinner(8)
    return c


cupy.ascontiguousarray = contiguous_then_spin
try:
    dt, m = attempt(lambda: cppzarr.write_zarr(os.path.join(d, 'w_rev.zarr'), rev, cname='zstd', chunks=[64, 64, 64], stream=S))
finally:
    cupy.ascontiguousarray = _contiguous0
timeout(None)
check(len(copies) == 1, f"(ii) the reversed view's write copied it once, before the spinner: {len(copies)} copies {copies}, "
      f"{dt:.2f} s")
u1 = pool.used_bytes()
spin_stream.synchronize()
dt2, m2 = until_free(lambda: cppzarr.write_zarr(os.path.join(d, 'w_after.zarr'), g_small, cname='zstd', chunks=[64, 64, 64], stream=S))
u2 = pool.used_bytes()
check('its work may still read the data' in m and m2 == '' and u1 - u0 >= big.nbytes and u1 - u2 >= big.nbytes and not is_kept(rev),
      f"(ii) a write of a reversed view that timed out ({m[:50]}): CuPy's pool used {(u1 - u0) >> 20} MiB more (the copy), then "
      f"{(u1 - u2) >> 20} MiB less once a write worked ({m2[:60] or 'it did'}); the view let go: {not is_kept(rev)}")
del rev

# (iii) after a lost read: stream 0, and stream=None (the legacy default stream)
for name, kw in (('stream=0', {'stream': 0}), ('stream=None', {})):
    o1, o2 = empty(big.shape), empty(small.shape, True)
    dev.synchronize()
    start_spinner()
    timeout(3)
    dt, m = attempt(lambda: cppzarr.read_zarr(pb, out=o1, **kw))
    timeout(None)
    check(2.5 < dt < 6 and 'its work may still write into out' in m, f"(iii) {name}: read 1, timeout 3 s: {dt:.2f} s, {m[:80]}")
    t = time.perf_counter()
    o2.set(host_bytes, stream=cupy.cuda.Stream.null)
    cupy.cuda.Stream.null.synchronize()
    dt = time.perf_counter() - t
    check(dt < 0.5, f"(iii) {name}: the caller's own copy on the default stream right after: done in {dt:.3f} s")
    dt, m = attempt(lambda: cppzarr.read_zarr(ps, out=o2, **kw))
    check(dt < 0.1 and m.startswith(LOST), f"(iii) {name}: read 2 right after: {dt:.3f} s, {m[:80]}")
    spin_stream.synchronize()
    dt, m = until_free(lambda: cppzarr.read_zarr(ps, out=o2, **kw))
    dev.synchronize()
    check(m == '' and np.array_equal(o2.get(order='A'), small), f"(iii) {name}: read 3 once it ended: {dt:.2f} s, {m[:80] or 'the data'}")

# (iv) two threads on one stream: the second already under way when the first times out
for name, st in (('stream S', S), ('stream 0', 0)):
    for kind in ('read', 'write'):
        outs = [empty(big.shape) for _ in range(2)]
        dev.synchronize()
        res = [None, None]

        def call(k):
            if kind == 'read':
                res[k] = attempt(lambda: cppzarr.read_zarr(pb, out=outs[k], stream=st))
            else:
                res[k] = attempt(lambda: cppzarr.write_zarr(os.path.join(d, f'iv{k}.zarr'), g_big, cname='zstd', chunks=[64, 64, 64], stream=st))

        start_spinner()
        timeout(3)
        th = [threading.Thread(target=call, args=(k,)) for k in range(2)]
        th[0].start()
        time.sleep(0.5)
        th[1].start()
        th[0].join(SPIN + 60)
        th[1].join(SPIN + 60)
        timeout(None)
        if th[1].is_alive():
            check(False, f"(iv) {name}, {kind}s: the second still waits {SPIN + 60} s later")
            os._exit(1)
        phrase = 'its work may still write into out' if kind == 'read' else 'its work may still read the data'
        (dt1, m1), (dt2, m2) = res
        check(2.5 < dt1 < 8 and phrase in m1, f"(iv) {name}, {kind} 1: {dt1:.2f} s, {m1[:90]}")
        check(dt2 < 8 and m2 != '' and (phrase in m2 or m2.startswith(LOST)),
              f"(iv) {name}, {kind} 2, under way when {kind} 1 timed out: ended on its own clock, {dt2:.2f} s, {m2[:90]}")
        spin_stream.synchronize()
        if kind == 'read':
            dt, m = until_free(lambda: cppzarr.read_zarr(pb, out=outs[0], stream=st))
            dev.synchronize()
            ok = m == '' and np.array_equal(outs[0].get(order='A'), big)
        else:
            pw = os.path.join(d, 'iv_after.zarr')
            dt, m = until_free(lambda: cppzarr.write_zarr(pw, g_big, cname='zstd', chunks=[64, 64, 64], stream=st))
            ok = m == '' and np.array_equal(cppzarr.read_zarr(pw), big)
        check(ok, f"(iv) {name}, a {kind} once the kernel and the lost work ended: {dt:.2f} s, {m[:80] or 'right'}")

if lending:
    print(f"note  (vi) after (iv): CuPy's pool holds {cupy.get_default_memory_pool().total_bytes() >> 20} MiB "
          f"({cupy.get_default_memory_pool().free_bytes() >> 20} MiB of it free), {len(_w._kept_after_lost_work)} objects kept", flush=True)
else:
    print(f"note  after (iv): CuPy's pool holds {cupy.get_default_memory_pool().total_bytes() >> 20} MiB "
          f"({cupy.get_default_memory_pool().free_bytes() >> 20} MiB of it free), {len(_w._kept_after_lost_work)} objects kept", flush=True)

# (v) pinned buffers of reads decoded on the host, from threads that overlap, stay one per slot: a child process
# with CPPZARR_NVCOMP=0 and CPPZARR_KEEP_MB=64 (so that the slots' pinned buffers are above the half of the cap
# that a read keeps) reads a 32 MiB array 20 times from each of 1 and 2 threads; its resident memory may grow by
# less than 512 MiB from thread 0's 5th read to its 20th (a new buffer a slot each read grew it about 128 MiB a read). Not 256: with
# two threads the slots hold about 256 MiB until a read ends alone, which frees them (so what is left at the end would hide growth).
# The child drops CPPZARR_GPU_STRICT, which would fail its reads without nvCOMP
LEAK = r"""
import os, sys, threading
import numpy as np, cupy, cppzarr
p, nth = sys.argv[1], int(sys.argv[2])
def rss():
    with open('/proc/self/status') as f:
        return [int(l.split()[1]) >> 10 for l in f if l.startswith('VmRSS')][0]
a = cppzarr.read_zarr(p)
outs = [cupy.empty(a.shape, dtype=cupy.uint16, order='F') for _ in range(nth)]
cppzarr.read_zarr(p, out=outs[0]); cupy.cuda.Device().synchronize()
at = {}
def loop(k):
    for i in range(20):
        cppzarr.read_zarr(p, out=outs[k])
        if k == 0 and i + 1 in (5, 20): at[i + 1] = rss()
th = [threading.Thread(target=loop, args=(k,)) for k in range(nth)]
[t.start() for t in th]; [t.join() for t in th]
cupy.cuda.Device().synchronize()
print('RSS', at[5], at[20], int(np.array_equal(outs[-1].get(order='A'), a)))
"""
pl = os.path.join(d, 'leak.zarr')
cppzarr.write_zarr(pl, ((np.arange(256 ** 3, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(256, 256, 256),
                   cname='zstd', chunks=[64, 64, 64])
import subprocess
for nth in (1, 2):
    env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_GPU_STRICT'}
    env.update(CPPZARR_NVCOMP='0', CPPZARR_KEEP_MB='64')
    r = subprocess.run([sys.executable, '-c', LEAK, pl, str(nth)], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith('RSS')]
    if r.returncode or not line:
        check(False, f"(v) {nth} thread(s): the child failed: {r.stderr[-300:]}")
        continue
    r5, r20, right = (int(v) for v in line[0].split()[1:])
    check(r20 - r5 < 512 and right == 1, f"(v) reads decoded on the host from {nth} thread(s), CPPZARR_KEEP_MB=64: resident memory "
                                         f"{r5} MiB after the 5th read, {r20} MiB after the 20th, the data {'right' if right else 'wrong'}")

# (viii) work lost in a CUDA context of its own: the pause ends only once the library says the whole GPU is clear
try:
    import torch
    have_torch = torch.cuda.is_available()
except Exception:
    have_torch = False
if not have_torch:
    print('note  (viii) skipped: it needs PyTorch with CUDA', flush=True)
else:
    import ctypes
    cu = ctypes.CDLL('libcuda.so.1')
    dv = dev.id
    torch.zeros(1, device=f'cuda:{dv}')
    cdev, c2, popped = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p()
    mod2, fn2, st2, mem2 = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint64()
    # (C2's kernel spins until the host sets a flag, or for 60 s, so that it is still running however slow the calls
    # beside it are: a kernel of 8 s had ended before the library was asked on a busy machine, where one 128 MiB read
    # and its check took 11 s. It looks at the flag, in pinned host memory, every 50 ms)
    ptx = (b'.version 7.0\n.target sm_70\n.address_size 64\n'
           b'.visible .entry spinflag(.param .u64 ns, .param .u64 flag){\n'
           b' .reg .u64 %t0, %t1, %d, %n, %f, %x;\n .reg .u32 %v;\n .reg .pred %p, %q;\n'
           b' ld.param.u64 %n, [ns];\n ld.param.u64 %f, [flag];\n mov.u64 %x, 50000000;\n mov.u64 %t0, %globaltimer;\n'
           b'L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %x;\n @%p bra L;\n'
           b' add.u64 %x, %x, 50000000;\n ld.volatile.global.u32 %v, [%f];\n setp.ne.u32 %q, %v, 0;\n @%q bra E;\n'
           b' setp.lt.u64 %p, %d, %n;\n @%p bra L;\nE: ret;\n}\n\0')
    flag2 = ctypes.c_void_p()
    ok2 = (not cu.cuDeviceGet(ctypes.byref(cdev), dv) and not cu.cuCtxCreate_v2(ctypes.byref(c2), 0, cdev) and
           not cu.cuModuleLoadData(ctypes.byref(mod2), ptx) and not cu.cuModuleGetFunction(ctypes.byref(fn2), mod2, b'spinflag') and
           not cu.cuStreamCreate(ctypes.byref(st2), 1) and not cu.cuMemHostAlloc(ctypes.byref(flag2), ctypes.c_size_t(4), 0) and
           not cu.cuMemAlloc_v2(ctypes.byref(mem2), ctypes.c_size_t(big.nbytes)) and not cu.cuCtxPopCurrent_v2(ctypes.byref(popped)))

    def spin_c2(seconds=60):
        ctypes.c_uint32.from_address(flag2.value).value = 0
        ns, fl = ctypes.c_uint64(int(seconds * 1e9)), ctypes.c_uint64(flag2.value)
        params = (ctypes.c_void_p * 2)(ctypes.addressof(ns), ctypes.addressof(fl))
        cu.cuCtxPushCurrent_v2(c2)
        r = cu.cuLaunchKernel(fn2, sms * 32, 1, 1, 64, 1, 1, 0, st2, params, None)
        cu.cuCtxPopCurrent_v2(ctypes.byref(popped))
        time.sleep(0.3)
        return r

    def c2_runs():
        # (the driver's own word: 600, not ready, while C2's kernel or the lost work behind it has not ended)
        return cu.cuStreamQuery(st2) == 600

    def c2_done():
        ctypes.c_uint32.from_address(flag2.value).value = 1
        cu.cuCtxPushCurrent_v2(c2)
        cu.cuStreamSynchronize(st2)
        cu.cuCtxPopCurrent_v2(ctypes.byref(popped))

    class C2Mem:
        # (F-ordered uint16 memory of big's shape in C2, known only by its interface)
        def __init__(self):
            sh = big.shape
            self.__cuda_array_interface__ = {'shape': sh, 'typestr': '<u2', 'data': (mem2.value, False), 'version': 3,
                                             'strides': tuple(2 * int(np.prod(sh[:k])) for k in range(len(sh)))}
    asks8 = []
    _alloc8 = _w._lend_alloc

    def alloc8(m, n, device, stream, *grant):
        asks8.append((m, n >> 20))
        return _alloc8(m, n, device, stream, *grant)
    _w._lend_alloc = alloc8
    tp = torch.empty(small.shape[::-1], dtype=torch.uint16, device=f'cuda:{dv}').permute(2, 1, 0)

    def primary_read():
        tp.zero_()
        dt, m = attempt(lambda: cppzarr.read_zarr(ps, out=tp))
        torch.cuda.synchronize(dv)
        return m == '' and bool(np.array_equal(tp.cpu().numpy(), small)), m
    def beside_capture(seconds, until_zero=False):
        # (a thread captures a small graph and replays it, again and again for seconds, while this one asks the library
        # about the device; until_zero: asked until it answers 0. Returns the answers and the captures' result)
        cap = {}

        def captures():
            try:
                x = torch.arange(4096, device=f'cuda:{dv}', dtype=torch.float32)
                n, ok = 0, True
                end = time.monotonic() + seconds
                while time.monotonic() < end:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        y = x * 2 + 1
                    g.replay()
                    torch.cuda.synchronize(dv)
                    ok = ok and bool(torch.equal(y, x * 2 + 1))
                    n += 1
                cap.update(n=n, ok=ok)
            except Exception as e:
                cap.update(ok=False, error=f'{type(e).__name__}: {e}'[:200])
        th = threading.Thread(target=captures)
        th.start()
        answers = []
        while th.is_alive():
            r = _w.pybind11_gpu_set_aside_on(dv)
            answers.append(r)
            if until_zero and r == 0:
                break
            time.sleep(0.001)
        th.join(120)
        return answers, cap

    def after_c2():
        # (reads of the primary context after C2's kernel, until one finds the GPU clear: C2's lost work runs after the
        # kernel, briefly)
        for n in range(1, 11):
            right, m = primary_read()
            if not _w._gpu_lost_work(dv):
                break
            time.sleep(0.2)
        return right, m, n
    try:
        if not ok2:
            check(False, "(viii) the context C2 could not be set up (cuCtxCreate, the kernel, memory)")
        else:
            # (a) interface-only memory of C2 loses its work. (A read into C2's memory first, before the kernel: C2's setup
            # and nvCOMP's first use there wait for the work under way in C2, outside CPPZARR_GPU_TIMEOUT)
            for _ in range(2):
                primary_read()
            # (a 128 MiB read into a tensor of the primary context, of a kind the wrapper lends at admit: its kind's need
            # learnt by two reads before the kernel, the second lent a block)
            tbig = torch.empty(big.shape[::-1], dtype=torch.uint16, device=f'cuda:{dv}').permute(2, 1, 0)
            del asks8[:]
            for _ in range(2):
                cppzarr.read_zarr(pb, out=tbig)
            torch.cuda.synchronize(dv)
            lent_before = list(asks8)
            cppzarr.read_zarr(pb, out=C2Mem())
            c2_done()
            spin_c2()
            timeout(1)
            dt, m = attempt(lambda: cppzarr.read_zarr(pb, out=C2Mem()))
            timeout(None)
            paused = _w._gpu_lost_work(dv)
            del asks8[:]
            beside = [primary_read() for _ in range(3)]
            tbig.zero_()
            db, mb = attempt(lambda: cppzarr.read_zarr(pb, out=tbig))
            torch.cuda.synchronize(dv)
            bigright = mb == '' and bool(np.array_equal(tbig.cpu().numpy(), big))
            still, asked = _w._gpu_lost_work(dv), list(asks8)
            lending8 = os.environ.get('CPPZARR_GPU_LEND', '') == '1'
            check('may still write into out' in m and paused and all(b[0] for b in beside) and bigright and still and asked == [] and
                  (bool(lent_before) or not lending8),
                  f"(viii) a read into C2's memory timed out ({dt:.2f} s, {m[:50]}); beside C2's kernel, reads into tensors of "
                  f"the primary context: 4 MiB {[b[0] for b in beside]}, 128 MiB {bigright} ({mb[:60]}; its kind lent before the "
                  f"kernel: {lent_before}); the GPU still paused ({still}), asked of the allocators: {asked}")
            del tbig
            # (the library asked while another thread captures a CUDA graph on the primary context (PyTorch's default
            # global capture mode) and replays it: the question beside the capture's calls leaves it valid, as the
            # library relaxes its thread's capture mode before any driver call)
            asked_c, cap = beside_capture(1.5)
            runs = c2_runs()
            check(runs and cap.get('ok') and cap.get('n', 0) > 0 and set(asked_c) == {1},
                  f"(viii) while C2's work is set aside, the library asked {len(asked_c)} times beside a thread's CUDA graph "
                  f"captures on the primary context: answers {sorted(set(asked_c))}; captures {cap}; C2's kernel still "
                  f"running after it: {runs}")
            c2_done()
            # (C2's kernel ended: asked beside captures until the library answers 0, as C2's lost work drains)
            asked_z, cap = beside_capture(5.0, until_zero=True)
            check(cap.get('ok') and asked_z and asked_z[-1] == 0, f"(viii) once C2's kernel ended, the library answers 0 beside a "
                  f"thread's CUDA graph captures (after {len(asked_z)} questions, answers {sorted(set(asked_z))}); captures {cap}")
            right, m2, n = after_c2()
            check(right and not _w._gpu_lost_work(dv), f"(viii) once C2's kernel ended, a read ends the pause "
                  f"({not _w._gpu_lost_work(dv)}, read {n} of at most 10, 0.2 s apart, as C2's lost work drains): {m2[:80] or 'right'}")
            # (b) a tensor made while C2 was current, the lost read's out
            torch.cuda.synchronize(dv)
            torch.cuda.empty_cache()
            cu.cuCtxPushCurrent_v2(c2)
            try:
                t2 = torch.empty(big.shape[::-1], dtype=torch.uint16, device=f'cuda:{dv}').permute(2, 1, 0)
            finally:
                cu.cuCtxPopCurrent_v2(ctypes.byref(popped))
            owner = ctypes.c_void_p()
            cu.cuPointerGetAttribute(ctypes.byref(owner), 1, ctypes.c_uint64(t2.data_ptr()))
            if owner.value != c2.value:
                print(f"note  (viii) (b) skipped: PyTorch made the tensor in another context ({owner.value} != {c2.value})", flush=True)
            else:
                spin_c2()
                timeout(1)
                dt, m = attempt(lambda: cppzarr.read_zarr(pb, out=t2))
                timeout(None)
                kept_b = is_kept(t2) and any(e[3] is t2 for e in _w._lend_kept)
                del asks8[:]
                beside = [primary_read() for _ in range(3)]
                still = (_w._gpu_lost_work(dv), is_kept(t2), list(asks8))
                check('may still write into out' in m and kept_b and all(b[0] for b in beside) and still == (True, True, []),
                      f"(viii) a read into a tensor made in C2 timed out ({m[:40]}): kept and entered ({kept_b}); beside C2's "
                      f"kernel the primary context's reads {[b[0] for b in beside]} left (paused, kept, asked) = {still}")
                c2_done()
                right, m2, n = after_c2()
                check(right and not _w._gpu_lost_work(dv) and not is_kept(t2),
                      f"(viii) once C2's kernel ended, a read ends the pause ({not _w._gpu_lost_work(dv)}, read {n}) and lets "
                      f"the tensor go ({not is_kept(t2)}): {m2[:80] or 'right'}")
                del t2
    finally:
        _w._lend_alloc = _alloc8
        torch.cuda.synchronize(dv)
        # (PyTorch's cache, which can hold C2's memory, and the library's buffers in C2 freed now, with nothing set aside:
        # (vii) asks that GPU 0's free memory stay as it was)
        torch.cuda.empty_cache()
        cppzarr.gpu_release_buffers()

# (ix) a forked child: a write lost on its helper thread, then its pause ended by the next write once the GPU is clear
FORK = r'''
import json, os, sys, time
import numpy as np
import cppzarr
from cppzarr import cppzarrwrappers as wr
d = sys.argv[1]
a = ((np.arange(256 * 256 * 512, dtype=np.uint64) // 3) % 1000).astype(np.uint16).reshape(256, 256, 512)
p = os.path.join(d, 'fork_a.zarr')
cppzarr.write_zarr(p, a, chunks=[64, 64, 64])
cppzarr.read_zarr(p, num_threads=4)
pid = os.fork()
if pid == 0:
    res = {}
    try:
        import cupy
        dev = cupy.cuda.Device()
        sms = dev.attributes['MultiProcessorCount']
        spin = cupy.RawModule(path=os.path.join(sys.argv[2], 'spin.ptx')).get_function('spin')
        ss = cupy.cuda.Stream(non_blocking=True)
        g = cupy.asarray(np.asfortranarray(a))
        cppzarr.write_zarr(os.path.join(d, 'warm.zarr'), g, chunks=[64, 64, 64])
        dev.synchronize()
        spin((sms * 32,), (64,), (np.uint64(int(8e9)),), stream=ss)
        time.sleep(0.3)
        os.environ['CPPZARR_GPU_TIMEOUT'] = '1'
        try:
            cppzarr.write_zarr(os.path.join(d, 'lost.zarr'), g, chunks=[64, 64, 64])
            m = ''
        except Exception as e:
            m = str(e)
        os.environ.pop('CPPZARR_GPU_TIMEOUT')
        res['lost'] = m[:200]
        res['paused, kept'] = (wr._gpu_lost_work(dev.id), any(k is g for k in wr._kept_after_lost_work))
        ss.synchronize()
        q = os.path.join(d, 'after.zarr')
        for _ in range(240):
            try:
                cppzarr.write_zarr(q, g, chunks=[64, 64, 64])
                m2 = ''
                break
            except Exception as e:
                m2 = str(e)
                time.sleep(0.5)
        res['after'] = m2[:80]
        res['paused, kept after'] = (wr._gpu_lost_work(dev.id), any(k is g for k in wr._kept_after_lost_work))
        res['right'] = bool(np.array_equal(cppzarr.read_zarr(q), a))
    except BaseException as e:
        res = {'error': f'{type(e).__name__}: {e}'[:300]}
    with open(os.path.join(d, 'fork.json'), 'w') as fh:
        json.dump(res, fh)
    os._exit(0)
os.waitpid(pid, 0)
'''
import json
import subprocess
fd = os.path.join(d, 'fork')
os.makedirs(fd, exist_ok=True)
try:
    subprocess.run([sys.executable, '-c', FORK, fd, d], env=dict(os.environ, CPPZARR_FORK_DIRECT='0'), timeout=600, capture_output=True)
    with open(os.path.join(fd, 'fork.json')) as fh:
        fr = json.load(fh)
except Exception as e:
    fr = {'error': f'{type(e).__name__}: {e}'[:300]}
check('may still read the data' in fr.get('lost', '') and fr.get('paused, kept') == [True, True] and fr.get('after') == '' and
      fr.get('paused, kept after') == [False, False] and fr.get('right'),
      f"(ix) a forked child's write lost on its helper thread, then its pause ended by the next write: {fr}")

# (vii) two GPUs: work set aside on GPU 0 holds up GPU 0 only
if cupy.cuda.runtime.getDeviceCount() < 2:
    print('note  (vii) skipped: it needs two GPUs', flush=True)
else:
    import statistics
    try:
        import torch
        torch_on = torch.cuda.is_available() and torch.cuda.device_count() > 1
    except ImportError:
        torch_on = False
    MiB = 1 << 20
    D0, D1 = cupy.cuda.Device(0), cupy.cuda.Device(1)
    p4 = os.path.join(d, 'big_lz4.zarr')
    cppzarr.write_zarr(p4, big, cname='lz4', chunks=[64, 64, 64])

    def on(dev, f, limit=120):
        # f() on a thread with dev current: (seconds, error or ''); a call that does not return in limit s ends the test
        box = {}

        def run():
            with dev:
                box['dt'], box['m'] = attempt(f)
        th = threading.Thread(target=run, daemon=True)
        th.start()
        th.join(limit)
        if th.is_alive():
            check(False, f"(vii) a call did not return within {limit} s")
            os._exit(1)
        return box['dt'], box['m']

    def free_on(dev):
        with dev:
            return cupy.cuda.runtime.memGetInfo()[0]

    def gpu1_calls(tag, lend):
        # GPU 1's reads and writes: whether all were right, whether its second 128 MiB read was lent a block, the warm
        # calls' medians, and what a release gave back
        with D1:
            o_small = cupy.zeros(small.shape, small.dtype, order='F')
            o_big = cupy.zeros(big.shape, big.dtype, order='F')
            o_bigger = cupy.zeros(bigger.shape, bigger.dtype, order='F')
            g1 = cupy.asarray(np.asfortranarray(big))
            t1 = torch.empty(big.shape, dtype=torch.uint16, device='cuda:1') if torch_on else None
            D1.synchronize()
        pw = os.path.join(d, f'vii_{tag}.zarr')

        def same(o, a):
            return np.array_equal(o.get(order='A'), a)
        ok = True
        steps = [('zstd 4 MiB read', lambda: cppzarr.read_zarr(ps, out=o_small), lambda: same(o_small, small)),
                 ('zstd 128 MiB read', lambda: cppzarr.read_zarr(pb, out=o_big), lambda: same(o_big, big)),
                 ('lz4 128 MiB read', lambda: cppzarr.read_zarr(p4, out=o_big), lambda: same(o_big, big)),
                 ('zstd 128 MiB write', lambda: cppzarr.write_zarr(pw, g1, cname='zstd', chunks=[64, 64, 64]),
                  lambda: np.array_equal(cppzarr.read_zarr(pw), big)),
                 ('zstd 192 MiB read', lambda: cppzarr.read_zarr(pg, out=o_bigger), lambda: same(o_bigger, bigger))]
        if torch_on:
            steps.append(('zstd 128 MiB read into a tensor', lambda: cppzarr.read_zarr(pb, out=t1, order='C'),
                          lambda: np.array_equal(t1.cpu().numpy(), big)))
        for name, f, right in steps:
            dt, m = on(D1, f)
            with D1:
                D1.synchronize()
                good = m == '' and right()
            ok = ok and good
            print(f"      (vii) {tag}: GPU 1 {name}: {dt:.4f} s, {'right' if good else m[:100] or 'WRONG'}", flush=True)
        # (its second 128 MiB read: lent a block, when the process lends)
        takes = []
        _take = _w._Lend.take

        def _counted(self, n):
            r = _take(self, n)
            takes.append((n, r))
            return r
        _w._Lend.take = _counted
        try:
            dt, m = on(D1, lambda: cppzarr.read_zarr(pb, out=o_big))
        finally:
            _w._Lend.take = _take
        lent = m == '' and len(takes) >= 1 and all(r for _, r in takes)
        warm = []
        for f, n in ((lambda: cppzarr.read_zarr(ps, out=o_small), 20), (lambda: cppzarr.read_zarr(pb, out=o_big), 5),
                     (lambda: cppzarr.read_zarr(p4, out=o_big), 5),
                     (lambda: cppzarr.write_zarr(pw, g1, cname='zstd', chunks=[64, 64, 64]), 3)):
            runs = [on(D1, f) for _ in range(n)]
            ok = ok and all(m == '' for _, m in runs)
            warm.append(statistics.median(dt for dt, _ in runs))
        with D1:
            D1.synchronize()
        f_kept = free_on(D1)
        with D1:
            used = cupy.get_default_memory_pool().total_bytes()
        dt_rel, _ = on(D1, cppzarr.gpu_release_buffers)
        f_rel = free_on(D1)
        del o_small, o_big, o_bigger, g1, t1
        with D1:
            cupy.get_default_memory_pool().free_all_blocks()
        if torch_on:
            torch.cuda.empty_cache()
        return ok, lent, warm, (f_rel - f_kept, dt_rel, used)

    # (both, whatever the variable: with it unset, lending and off, not off twice)
    for lend in (True, False):
        tag = 'lending' if lend else 'CPPZARR_GPU_LEND=0'
        if lend:
            os.environ['CPPZARR_GPU_LEND'] = '1'
        else:
            os.environ['CPPZARR_GPU_LEND'] = '0'
        # (read once a process: read again)
        _w._lend_off = None
        # (GPU 1 at ease first, with GPU 0 working: what a release gives back with nothing stuck, and the warm times)
        with D0:
            o1 = cupy.empty(big.shape, big.dtype, order='F')
            o2 = cupy.zeros(small.shape, small.dtype, order='F')
            g0 = cupy.asarray(np.asfortranarray(small))
            D0.synchronize()
        # (a first call of its kind and size is lent nothing, and in a process started with the variable unset nothing was
        # lent before this part: so one such read with nothing stuck, that read 1 is lent the block that must stay kept)
        if lend:
            dt, m = on(D0, lambda: cppzarr.read_zarr(pb, out=o1))
            check(m == '', f"(vii) {tag}: GPU 0: the same read before, with nothing stuck: {m[:100] or 'worked'}")
        with D0:
            start_spinner()
        timeout(3)
        dt, m = on(D0, lambda: cppzarr.read_zarr(pb, out=o1))
        timeout(None)
        check(2.5 < dt < 6 and 'may still write into out' in m, f"(vii) {tag}: GPU 0: read 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
        dt, m = on(D0, lambda: cppzarr.read_zarr(ps, out=o2))
        check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(vii) {tag}: GPU 0: read 2 right after: {dt:.3f} s, {m[:100]}")
        f0 = free_on(D0)
        kept0 = [b.ptr for b in _w._kept_after_lost_work if isinstance(b, cupy.cuda.MemoryPointer) and b.device.id == 0]
        ok1, lent1, warm1, (back1, rel1, used1) = gpu1_calls('stuck', lend)
        if lend:
            still0 = [b.ptr for b in _w._kept_after_lost_work if isinstance(b, cupy.cuda.MemoryPointer) and b.device.id == 0]
            check(len(kept0) == 1 and still0 == kept0, f"(vii) {tag}: GPU 1's calls that worked left GPU 0's kept block kept "
                                                      f"({len(kept0)} kept before, {len(still0)} after)")
        with D0:
            still = not spin_stream.done
        check(ok1 and still, f"(vii) {tag}: GPU 1: its reads and writes, beside GPU 0's set-aside work, all gave the right data "
                             f"(the kernel still running after: {still})")
        if lend:
            check(lent1 and 1 not in _w._lend_lost and 0 in _w._lend_lost,
                  f"(vii) {tag}: GPU 1 is still lent to (its 128 MiB read took a block: {lent1}); GPU 0 is not: {sorted(_w._lend_lost)}")
        dt, m = on(D0, lambda: cppzarr.read_zarr(ps, out=o2))
        check(dt < 0.1 and m.startswith(LOST), f"(vii) {tag}: GPU 0: a read after GPU 1's calls still fails at once: {dt:.3f} s, {m[:100]}")
        dt, m = on(D0, lambda: cppzarr.write_zarr(os.path.join(d, 'vii_w0.zarr'), g0, cname='zstd', chunks=[64, 64, 64]))
        check(dt < 0.1 and m.startswith(LOST) and 'may still' not in m, f"(vii) {tag}: GPU 0: a write fails at once: {dt:.3f} s, {m[:120]}")
        f0_now = free_on(D0)
        check(abs(f0_now - f0) <= 2 * MiB, f"(vii) {tag}: GPU 0: GPU 1's calls and release left its memory alone ({f0 / MiB:.0f} MiB free "
                                           f"before, {f0_now / MiB:.0f} now)")
        with D0:
            spin_stream.synchronize()
        check(not bool(o2.any()), f"(vii) {tag}: GPU 0: the refused reads wrote nothing")
        # (retried while the lost work runs, at most 2 minutes)
        dt, m = on(D0, lambda: cppzarr.read_zarr(ps, out=o2))
        t = time.perf_counter()
        while m.startswith(LOST) and time.perf_counter() - t < 120:
            time.sleep(0.5)
            dt, m = on(D0, lambda: cppzarr.read_zarr(ps, out=o2))
        with D0:
            D0.synchronize()
            right0 = np.array_equal(o2.get(order='A'), small)
        check(m == '' and right0, f"(vii) {tag}: GPU 0: a read once the kernel and the lost work ended: {m[:100] or 'the data'}")
        ok2, lent2, warm2, (back2, rel2, used2) = gpu1_calls('after', lend)
        check(ok2, f"(vii) {tag}: GPU 1: the same calls with nothing stuck worked")
        check(all(0.7 < a / b < 1.3 for a, b in zip(warm1, warm2)),
              f"(vii) {tag}: GPU 1: its warm calls took their usual time beside the set-aside work (ms: " +
              ', '.join(f'{a * 1e3:.2f}/{b * 1e3:.2f}' for a, b in zip(warm1, warm2)) + ")")
        if not lend:
            check(back1 >= back2 - 100 * MiB and back2 > 100 * MiB and rel1 < 2,
                  f"(vii) {tag}: GPU 1: gpu_release_buffers() beside the set-aside work gave back {back1 / MiB:.0f} MiB in {rel1:.3f} s "
                  f"(after it: {back2 / MiB:.0f} MiB)")
        del o1, o2, g0
        with D0:
            cupy.get_default_memory_pool().free_all_blocks()
    os.environ['CPPZARR_GPU_LEND'] = '1' if lending else '0'
    _w._lend_off = None

print('GPU LOST WORK TESTS ' + ('PASSED' if not failures else f'FAILED ({failures})'), flush=True)
sys.stdout.flush()
os._exit(1 if failures else 0)
