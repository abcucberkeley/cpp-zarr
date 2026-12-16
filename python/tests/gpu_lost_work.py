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
# (vi)  with lending (CPPZARR_GPU_LEND not 0): the GPU memory CuPy's pool lent the read of (i) is kept with its out, and
#       the pool gives another block for that size on S; nothing is lent until a GPU call has worked again, and after
#       read 3 the next read on S is lent again.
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


def start_spinner():
    # (64 threads a block, 32 blocks an SM: every resident slot of Volta and later GPUs)
    spin((sms * 32,), (64,), (np.uint64(int(SPIN * 1e9)),), stream=spin_stream)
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
lending = os.environ.get('CPPZARR_GPU_LEND', '') != '0'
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
    del other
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
spin_stream.synchronize()
dt, m = until_free(lambda: cppzarr.read_zarr(pg, out=o3, stream=S))
S.synchronize()
check(m == '' and np.array_equal(o3.get(order='A'), bigger), f"(i) read 3 once the kernel and the lost work ended: {dt:.2f} s, {m[:100] or 'the data'}")
if lending:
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

# (ii) writes
start_spinner()
timeout(3)
dt, m = attempt(lambda: cppzarr.write_zarr(os.path.join(d, 'w1.zarr'), g_big, cname='zstd', chunks=[64, 64, 64], stream=S))
timeout(None)
check(2.5 < dt < 8 and 'its work may still read the data' in m, f"(ii) write 1, timeout 3 s: {dt:.2f} s, {m[:100]}")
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

# (v) pinned buffers of reads decoded on the host, from threads that overlap, stay one per slot: a child process
# with CPPZARR_NVCOMP=0 and CPPZARR_KEEP_MB=64 (so that the slots' pinned buffers are above the half of the cap
# that a read keeps) reads a 32 MiB array 20 times from each of 1 and 2 threads; its resident memory may grow by
# less than 256 MiB from thread 0's 5th read to its 20th (a new buffer a slot each read grew it about 128 MiB a read).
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
    check(r20 - r5 < 256 and right == 1, f"(v) reads decoded on the host from {nth} thread(s), CPPZARR_KEEP_MB=64: resident memory "
                                         f"{r5} MiB after the 5th read, {r20} MiB after the 20th, the data {'right' if right else 'wrong'}")

print('GPU LOST WORK TESTS ' + ('PASSED' if not failures else f'FAILED ({failures})'), flush=True)
sys.stdout.flush()
os._exit(1 if failures else 0)
