import atexit
import collections
import functools
import itertools
import json
import math
import operator
import numpy as np
import os
import re
import sys
import _thread
import threading
import time
import types
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor, wait
from . import _threads_at_rest
from .cppzarr import (pybind11_convert_to_v3, pybind11_default_threads, pybind11_gpu_available, pybind11_gpu_ended_text,
                      pybind11_gpu_asking,  # noqa: F401
                      pybind11_gpu_clocks,  # noqa: F401
                      pybind11_gpu_audited, pybind11_gpu_ends, pybind11_gpu_forked, pybind11_gpu_others,
                      pybind11_gpu_set_aside_any,
                      pybind11_gpu_set_aside_on, pybind11_threads_why_not,
                      pybind11_gpu_set_cufile, pybind11_gpu_set_nvcomp,
                      pybind11_last_read_times, pybind11_on_network, pybind11_open_zarrs, pybind11_read_times_available,
                      pybind11_read_zarr, pybind11_read_zarr_gpu, pybind11_read_zarr_opened, pybind11_region_info,
                      pybind11_release_buffers, pybind11_write_zarr, pybind11_write_zarr_gpu, pybind11_create_zarr,
                      pybind11_convert_values, pybind11_gpu_release_buffers, pybind11_gpu_nvcomp_version,
                      pybind11_gpu_relaxed)
try:
    import ctypes
except ImportError:
    # (a Python built without it: nothing is known of a GPU's contexts then)
    ctypes = None


def _default_chunks(ndim):
    # 256 along the last three axes (NumPy's usual spatial axes), 1 along any leading ones
    return [1] * max(ndim - 3, 0) + [256] * min(ndim, 3)


def _fit_coords(coords, ndim, is_end, name):
    # Extra trailing values are accepted when they describe singleton axes, so
    # 3-value coordinates keep working on 1D/2D arrays
    coords = [int(c) for c in coords]
    if len(coords) > ndim and all(c <= (1 if is_end else 0) for c in coords[ndim:]):
        coords = coords[:ndim]
    if len(coords) != ndim:
        raise Exception(f'{name} has {len(coords)} values but the array has {ndim} dimensions')
    return coords


def _threads(num_threads):
    # A call's number of threads: None (0 to the module) for the default, OpenMP's
    # (OMP_NUM_THREADS, or every CPU the process may run on)
    if num_threads is None:
        return 0
    if isinstance(num_threads, bool) or int(num_threads) != num_threads or num_threads < 1:
        raise Exception(f'num_threads must be a whole number of at least 1, not {num_threads!r}')
    return int(num_threads)


def read_zarr(file_name, start_coords=None, end_coords=None, order=None, num_threads=None, out=None, stream=None,
              gpu=False):
    # order is the memory layout of the returned array: 'F' (first axis
    # contiguous), 'C' (last axis contiguous), or None (the default) for the
    # file's own storage order, like zarr-python (or out's).
    # num_threads: the threads this call uses (by default OMP_NUM_THREADS, or every
    # CPU the process may run on). The GIL is released while reading, so reads from
    # several Python threads run at once: give each a share of the CPUs.
    # out: a NumPy array to read into instead of a new one (of the region's shape and
    # the array's data type, writeable: C- or F-contiguous, or with order None also a view of
    # any layout of positive strides, such as a plane for each channel or a region of a bigger
    # array, of which only its own elements are written); it is returned. Or GPU
    # memory: a CuPy array, a PyTorch tensor on a CUDA device, or another array with
    # __cuda_array_interface__ (C- or F-contiguous, in this machine's byte order: a big-endian CuPy view is refused
    # before any GPU work, as through 1.9.0 it could be filled with native values): the chunks are then decompressed on
    # the GPU (see read_zarr_batch), with the GPU work after the work on stream (a PyTorch or CuPy
    # stream, or a CUDA stream handle), done when this returns. By default stream is the current stream of
    # out's library: PyTorch's on the tensor's device, CuPy's on the array's device (and for gpu=True, on
    # the current device); for other GPU memory, the stream its __cuda_array_interface__ names (version 3:
    # 1 the legacy default stream, 2 the per-thread default stream, or a handle; 0 raises GpuError), or the
    # legacy default stream when it names none. (Through 1.9.0 the default was the legacy default stream.)
    # gpu=True reads into a new CuPy array on the current CUDA device instead of a NumPy array
    # (needs CuPy; CuPy has no bfloat16: read bfloat16 arrays into a PyTorch tensor with out=), made with
    # stream, when one is given, as CuPy's current stream (that stream checked first: GpuError, nothing made, when it is
    # being captured, or is the legacy default stream beside a capture of a stream that is not non-blocking).
    # A GPU read's error that says "its work may still write into out" (its GPU work did not finish
    # within CPPZARR_GPU_TIMEOUT, or the wait for it ended in a CUDA error) returns while that work may
    # still write into out: out (or the array made for gpu=True) is then kept, and must not be reused; so is any GPU
    # memory the read borrowed. A PyTorch tensor or CuPy array and the borrowed memory are kept until the library reports
    # no such work in any CUDA context of that GPU, asked after later calls there (then let go, the borrowed memory back
    # to its allocator);
    # other GPU memory, and what an interrupt leaves kept, for the life of the process. An interrupt (KeyboardInterrupt) as a GPU
    # read returns keeps nothing more when the read had ended; it keeps out and the memory borrowed when the read said
    # its work may still run, or when the interrupt came as the read began, before it could say how it ended. Until that work ends, GPU reads and writes on that GPU begun after it
    # fail at once (see GpuError), and those on other GPUs go on; the work is on the library's own streams, so other
    # work on stream goes on. Read such a file on the CPU, not on another GPU: data that made one GPU hang would hang
    # the next one as well.
    # A GPU read's GPU buffers are the library's own, kept between calls (gpu_release_buffers()). Where they have no room, a read
    # on the main thread with no other thread running, or a short one beside threads that wait, borrows memory that out's library
    # holds idle (not with CPPZARR_GPU_LEND=0: see _idle_lend and README.md). With CPPZARR_GPU_LEND=1
    # (read once a process, at its first GPU read or write) a read into a PyTorch tensor or a CuPy array borrows them from
    # that library's allocator for the length of the call instead: only for a program that allocates no GPU memory while
    # reads or writes run, as its own requests can fail beside them (see _Lend and README.md).
    # GPU reads run beside CUDA graph captures (torch.cuda.graph, CuPy's begin_capture) in any thread and leave
    # them valid; one whose stream (by default out's library's current stream) is being captured (inside
    # torch.cuda.graph on this thread, or CuPy's begin_capture on out's current stream), or is the legacy default
    # stream while a stream that is not non-blocking is being captured (a CuPy Stream()), raises GpuError before it
    # queues anything: pass stream= a non-blocking stream that is not being captured (README.md).
    file_name = _path(file_name)
    if order not in (None, 'F', 'C'):
        raise Exception(f"order must be 'F', 'C' or None, not {order!r}")
    if gpu and out is None:
        out = _new_gpu_arrays([(file_name, start_coords, end_coords)], order, stream is None, stream)[0]
    if out is not None and _is_gpu_memory(out):
        # (a missing array is reported when its metadata is read; _read_gpu looks at out whole, and raises its refusals)
        _read_gpu([(file_name, start_coords, end_coords, out)], order, num_threads, stream)
        return out
    if gpu:
        raise Exception('gpu=True reads into GPU memory: out must be GPU memory too (a CuPy array, or a PyTorch tensor on a '
                        'CUDA device), or None for a new CuPy array')
    if not (os.path.isfile(os.path.join(file_name, '.zarray')) or os.path.isfile(os.path.join(file_name, 'zarr.json'))):
        raise Exception(f'{file_name} does not exist. No .zarray or zarr.json metadata file was found')
    # All-zero coordinates mean the whole array, for any number of dimensions
    if start_coords is None:
        start_coords = [0, 0, 0]
    if end_coords is None:
        end_coords = [0, 0, 0]
    im = pybind11_read_zarr(file_name, list(start_coords), list(end_coords), order or '', _threads(num_threads), out)
    return im


def _cpus():
    # The CPUs this process may run on
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


# ---- GPU reads
# The data types of PyTorch tensors, as cpp-zarr names them (its unsigned types beyond uint8 are
# newer than some versions)
_TORCH_TYPES = {'uint8': '|u1', 'int8': '|i1', 'int16': '<i2', 'int32': '<i4', 'int64': '<i8', 'uint16': '<u2',
                'uint32': '<u4', 'uint64': '<u8', 'float16': '<f2', 'bfloat16': 'bfloat16', 'float32': '<f4',
                'float64': '<f8', 'complex64': '<c8', 'complex128': '<c16', 'bool': '|b1'}


def _marks(a):
    # (conjugated, negated): what PyTorch only notes on a tensor (z.conj(), z.conj().imag) and applies when it copies; its memory holds
    # the values without. (False, False) for other memory and for a PyTorch that has no such marks
    return getattr(a, 'is_conj', bool)(), getattr(a, 'is_neg', bool)()


def _resolved(t):
    # Tensor t with its marks applied: a copy, or t itself without marks
    return t.resolve_conj().resolve_neg() if any(_marks(t)) else t


def _contiguous(shape, strides):
    # (C-contiguous, F-contiguous) for element strides
    def ok(axes):
        expect = 1
        for d in axes:
            if shape[d] != 1 and strides[d] != expect:
                return False
            expect *= shape[d]
        return True
    n = len(shape)
    return ok(range(n - 1, -1, -1)), ok(range(n))


def _gpu_dtype(a, typestr):
    # The data type of GPU memory a whose __cuda_array_interface__ says typestr (of kind i, u, f, c or b): a's own dtype
    # when it has one NumPy can describe (CuPy's), else typestr's. Its byte order comes from the dtype: CuPy 14.2 was
    # seen to report the native type's string ('<i2') in the __cuda_array_interface__ of a '>i2' view (a CuPy array that
    # holds big-endian values, whose bytes stay big-endian) once the interface of any native CuPy array of that type had
    # been read in the process (by a GPU read or write of one, or any other consumer). A dtype of another type than
    # typestr's is refused
    iface = np.dtype(typestr)
    own = getattr(a, 'dtype', None)
    if own is None:
        return iface
    try:
        own = np.dtype(own)
    except TypeError:
        return iface
    if own.kind not in 'iufcb':
        return iface
    if own.newbyteorder('=') != iface.newbyteorder('='):
        raise Exception(f'The GPU memory has the data type {own}, but its __cuda_array_interface__ says {typestr}')
    return own


def _cuda_interface(a, what):
    # a's __cuda_array_interface__, or None when a has none. Reading it can call into CUDA (CuPy asks for its current
    # stream), which fails in a child made by fork() after the parent used CUDA: such failures of the GPU library are
    # raised as GpuError, as in _gpu_library_call
    return _gpu_library_call(f'{what} could not be read as GPU memory',
                             lambda: getattr(a, '__cuda_array_interface__', None))


def _cuda_array(a):
    # (device pointer, data type, shape, C-contiguous, F-contiguous) of GPU memory a (a PyTorch
    # tensor on a CUDA device, or anything with __cuda_array_interface__, such as a CuPy
    # array), or None when a is not GPU memory
    if type(a).__module__.split('.')[0] == 'torch' and getattr(a, 'is_cuda', False):
        name = str(a.dtype).replace('torch.', '')
        if name not in _TORCH_TYPES:
            raise Exception(f'out has the data type {a.dtype}, which cpp-zarr does not read')
        shape = tuple(int(v) for v in a.shape)
        if any(_marks(a)):
            raise Exception('out is a conjugated or negated view (PyTorch only notes that, and would apply it to the values read): '
                            'pass a tensor of its own, such as out.resolve_conj().resolve_neg()')
        c, f = _contiguous(shape, tuple(a.stride()))
        return int(a.data_ptr()), _TORCH_TYPES[name], shape, c, f
    cai = _cuda_interface(a, 'out')
    if cai is None:
        return None
    shape = tuple(int(v) for v in cai['shape'])
    typestr = cai['typestr']
    itemsize = np.dtype(typestr).itemsize if typestr[1] != 'V' else int(typestr[2:])
    strides = cai.get('strides')
    if strides is None:
        c, f = True, len([v for v in shape if v != 1]) <= 1
    else:
        if any(st % itemsize for st in strides):
            raise Exception('out must be C- or F-contiguous')
        c, f = _contiguous(shape, tuple(st // itemsize for st in strides))
    if typestr[1] in 'iufcb':
        dt = _gpu_dtype(a, typestr)
        if not dt.isnative:
            # (the library writes values in this machine's byte order; refused before any GPU work, out untouched)
            raise Exception(f"out has the data type {dt.str}, which is not in this machine's byte order: read into an "
                            f"array of the data type {dt.newbyteorder('=').str} (and swap its bytes after, if need be)")
        typestr = dt.str if dt.itemsize > 1 else '|' + dt.str[1:]
    if cai.get('readonly', False) or (len(cai['data']) > 1 and cai['data'][1]):
        raise Exception('out must be writeable')
    return int(cai['data'][0]), typestr, shape, c, f


def _is_gpu_memory(a):
    # Whether a is GPU memory as _cuda_array takes it (a PyTorch CUDA tensor, or anything with __cuda_array_interface__),
    # without its work: its refusals (a data type cpp-zarr does not read, strides, the byte order) are raised where
    # _cuda_array is called; reading the interface turns a forked child's CUDA failure into GpuError, as there
    if type(a).__module__.split('.')[0] == 'torch' and getattr(a, 'is_cuda', False):
        return True
    return _cuda_interface(a, 'out') is not None


def _cuda_data(a):
    # (device pointer, data type as cpp-zarr names it, shape, element strides) of GPU data to write (a
    # PyTorch tensor on a CUDA device, or anything with __cuda_array_interface__, such as a CuPy
    # array), or None when a is not GPU memory
    if type(a).__module__.split('.')[0] == 'torch' and getattr(a, 'is_cuda', False):
        name = str(a.dtype).replace('torch.', '')
        if name not in _TORCH_TYPES:
            raise Exception(f'The data has the data type {a.dtype}, which cpp-zarr does not write')
        return int(a.data_ptr()), _TORCH_TYPES[name], tuple(int(v) for v in a.shape), tuple(int(v) for v in a.stride())
    cai = _cuda_interface(a, 'the data')
    if cai is None:
        return None
    shape = tuple(int(v) for v in cai['shape'])
    typestr = cai['typestr']
    if typestr[1] not in 'iufcb':
        raise Exception(f'The data has the data type {typestr}, which cpp-zarr does not write from GPU memory')
    # (data in the other byte order is given as it is: _gpu_ready swaps CuPy's into a copy, and refuses other memory)
    dt = _gpu_dtype(a, typestr)
    strides = cai.get('strides')
    if strides is None:
        strides, acc = [0] * len(shape), 1
        for d in range(len(shape) - 1, -1, -1):
            strides[d] = acc
            acc *= shape[d]
    else:
        if any(st % dt.itemsize for st in strides):
            raise Exception('Unsupported memory layout: strides must be multiples of the element size')
        strides = [st // dt.itemsize for st in strides]
    return int(cai['data'][0]), dt.str if dt.itemsize > 1 else '|' + dt.str[1:], shape, tuple(strides)


def _gpu_dtype_name(a):
    # The NumPy name of GPU data's data type (bfloat16 for PyTorch's)
    if type(a).__module__.split('.')[0] == 'torch':
        return str(a.dtype).replace('torch.', '')
    return np.dtype(a.dtype).name


def _gpu_copies(cd, a=None):
    # Whether the writer takes GPU data a (cd: its _cuda_data) only as a copy: in the other byte order, reversed or repeated axes, or a
    # tensor that PyTorch has marked (_marks)
    return any(_marks(a)) or (cd[1] != 'bfloat16' and not np.dtype(cd[1]).isnative) or any(n > 1 and s <= 0 for s, n in zip(cd[3], cd[2]))


def _gpu_ready(a, refused=None, stream=None, cd=None):
    # GPU data the writer takes: in this machine's byte order, with positive strides (others are
    # copied on the GPU first, on the data's library's current stream on its device: CuPy arrays in the other byte order
    # swapped into a native copy, reversed or repeated axes, tensors marked conjugated or negated). refused: a GpuError raised before such a copy
    # (_check_current_stream). stream: the write's stream= given, or None: when it is another stream than the one the copy
    # goes on, it is checked first (GpuError, nothing queued, when it is being captured, or is the legacy default stream
    # beside a capture that forbids it: a wait queued there would invalidate the capture), waited for by the copy, and made to wait, on the GPU,
    # for the copy (an event recorded after it, waited for on stream; for the per-thread default stream without CuPy, on
    # the host). cd: _cuda_data(a), when the caller has it
    _, typestr, shape, strides = cd if cd is not None else _cuda_data(a)
    module = type(a).__module__.split('.')[0]
    swap = typestr != 'bfloat16' and not np.dtype(typestr).isnative
    reorder = any(n > 1 and s <= 0 for s, n in zip(strides, shape))
    if not (swap or reorder or any(_marks(a))):
        return a
    if swap and module != 'cupy':
        raise Exception("The GPU data is not in this machine's byte order: give a CuPy array (swapped on the GPU) or "
                        "data in this machine's byte order")
    if module not in ('torch', 'cupy'):
        raise Exception('Unsupported memory layout: GPU data with reversed or repeated axes (strides of 0 or less)')
    if refused is not None:
        raise refused
    given, waiter = a, None
    if stream is not None:
        waiter, copied_on = _stream_handle(stream), _stream_handle(_current_stream(a))
        if _same_stream(waiter, copied_on):
            waiter = None
        else:
            _check_named_stream(waiter, _device_of(a), 'write given')
            # (the work on it may be what fills the data: the copy goes after it, on the GPU; after that on the per-thread default stream
            # without CuPy on the host, as PyTorch has no stream for it)
            if waiter == 2 and _cupy_unless_torch() is None:
                _synchronize_handle(waiter, _device_of(a))
            else:
                _wait_on_gpu(copied_on, waiter, _device_of(a))
    if swap:
        a = _cupy_swapped(a)
    elif module == 'torch':
        import torch
        a = _on_torch(torch, a.device, lambda: _resolved(a).contiguous())
    else:
        import cupy
        a = _on_cupy(cupy, a.device.id, lambda: cupy.ascontiguousarray(a))
    if waiter is not None:
        if waiter == 2 and _cupy_unless_torch() is None:
            # (the per-thread default stream, which PyTorch has no stream for to wait on: the copy waited for on the host)
            _synchronize_stream(_current_stream(given), _device_of(given))
        else:
            _wait_on_gpu(waiter, copied_on, _device_of(a))
    if _copied_apart(a, given):
        _synchronize_stream(_current_stream(given), _device_of(given))
    return a


def _copied_apart(copy, a):
    # Whether copy, made of GPU data a, is in another CUDA context than the one the copying ran in (the thread's own on a's GPU, else the
    # GPU's primary one): the pool had a block from when that one was current. The library waits on a stream in the context of the memory it
    # is given, so not after that copy: it is waited for on the host. (Memory that the driver names no context for is the primary one's)
    device, (now, on) = _device_of(a), _driver_context()
    primary = _primary_context(device)
    return (_lend_context_of(copy) or primary) != (now if on == device else primary)


def _cupy_swapped(a):
    # A native C-contiguous copy of CuPy array a in the other byte order, its bytes swapped on the GPU (on CuPy's current
    # stream of a's device): the bytes of each element (of each component of a complex one) reversed through a uint8 view.
    # (CuPy's astype to the native type copies the bytes unswapped)
    import cupy
    dt = np.dtype(a.dtype)
    native = dt.newbyteorder('=')
    parts = 2 if dt.kind == 'c' else 1
    size = dt.itemsize // parts

    def swapped():
        if a.size == 0:
            return cupy.empty(a.shape, dtype=native)
        # (a's own memory, any strides, as bytes: the element's components along the last but one axis, its bytes along
        # the last)
        raw = cupy.ndarray(tuple(a.shape) + (parts, size), dtype=cupy.uint8, memptr=a.data,
                           strides=tuple(a.strides) + (size, 1))
        out = cupy.ascontiguousarray(raw[..., ::-1])
        return out.reshape(tuple(a.shape) + (dt.itemsize,)).view(native).reshape(a.shape)
    return _on_cupy(cupy, a.device.id, swapped)


def _current_stream(a):
    # The current stream of GPU data's library (PyTorch's on the tensor's device, or CuPy's on the array's device: CuPy
    # keeps a current stream for each device), which the work that made the data most likely went on; None (the default
    # stream) for other data
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        import torch
        # (by the device's number: PyTorch takes 8 us to make one of the device)
        return torch.cuda.current_stream(a.device.index)
    if module == 'cupy':
        import cupy
        return _on_cupy(cupy, a.device.id, cupy.cuda.get_current_stream, a)
    return None


def _check_current_stream(a, what):
    # Before a GPU read given no stream or a GPU write does any GPU work of the wrapper's own (looking up or waiting for
    # the streams of a read's outs, copying, converting or waiting for a write's data, all on out's or the data's
    # library's current stream, the call's default stream): GpuError (nothing queued: work_may_still_run False) when that
    # stream is being captured into a CUDA graph (inside torch.cuda.graph on this thread: a copy would be recorded into
    # the caller's graph instead of run, the write would write the unfilled copy, and a read's own event there would be
    # captured). When that stream is the legacy default stream while a stream that is not non-blocking is being captured
    # (which CUDA lets nobody use then), the GpuError is returned instead, for the caller to raise before the wrapper's
    # first GPU work on it, if it does any (a read given no stream always does; data written as it is, on a stream given,
    # needs none). what: 'read' or 'write'. Asking is allowed beside a capture and leaves it as it was. (The stream asked
    # about is the current one on the memory's device, the one _current_stream gives.) Other GPU memory than CuPy's and
    # PyTorch's: None (the library, or _read_gpu for the outs a read waits for, checks the stream its
    # __cuda_array_interface__ names).
    module = type(a).__module__.split('.')[0]
    if module not in ('torch', 'cupy'):
        return None
    return _check_library_stream(module, a.device, what, a)


def _check_library_stream(module, device, what, mem=None):
    # _check_current_stream for the current stream of library module ('torch' or 'cupy') on device (a PyTorch device or a
    # CuPy Device), asked for memory mem: also for gpu=True's array before CuPy makes it on its current stream
    whose = "the data's library" if what == 'write' else "out's library"
    # (invalidated: the stream's capture is one an earlier error has invalidated, which CuPy's is_capturing raises a plain
    # RuntimeError for, "the stream was capturing, but an error has invalidated the capture sequence"; PyTorch says
    # capturing; it is still being captured, until the capture is ended)
    invalidated = None
    try:
        if module == 'torch':
            import torch
            # (False with a PyTorch that cannot say, as for a CuPy without is_capturing)
            query = getattr(torch.cuda, 'is_current_stream_capturing', None)
            capturing = _on_torch(torch, device, query) if query is not None else False
        else:
            import cupy
            capturing = _on_cupy(cupy, device.id, lambda: _cupy_capturing(cupy), mem)
    except Exception as e:
        if 'invalidated the capture' in str(e):
            capturing, invalidated = True, e
        elif 'legacy stream' in str(e) or 'Implicit' in str(e):
            if what == 'write':
                return GpuError(f"{_GPU_ERROR_PREFIX}the current stream of the data's library ({module}), on which this write "
                                "would copy or wait for the data, is the legacy default stream, which CUDA lets nobody use while "
                                "a stream that is not non-blocking is being captured into a CUDA graph in the same context (CuPy's "
                                "Stream() is such a stream; PyTorch's streams are non-blocking). Nothing was queued, and the "
                                "capture is as it was: make a non-blocking stream current, or write once the capture has ended "
                                f"({type(e).__name__}: {e})")
            return GpuError(f"{_GPU_ERROR_PREFIX}the current stream of out's library ({module}), which is this read's default "
                            "stream, is the legacy default stream, which CUDA lets nobody use while a stream that is not "
                            "non-blocking is being captured into a CUDA graph in the same context (CuPy's Stream() is such a "
                            "stream; PyTorch's streams are non-blocking). Nothing was queued, and the capture is as it was: pass "
                            "stream= a non-blocking stream, make one current, or read once the capture has ended "
                            f"({type(e).__name__}: {e})")
        elif _from_gpu_library(e):
            raise _library_error(f'the current stream of {whose} could not be checked', e) from e
        else:
            raise
    if capturing:
        how = ("(cuStreamBeginCapture, torch.cuda.graph, CuPy's begin_capture)" +
               (", a capture that an earlier error has invalidated" if invalidated is not None else ''))
        said = f" ({type(invalidated).__name__}: {invalidated})" if invalidated is not None else ''
        if what == 'write':
            raise GpuError(f"{_GPU_ERROR_PREFIX}the current stream of the data's library ({module}), on which this write would "
                           f"copy or wait for the data and which is its default stream, is being captured into a CUDA graph {how}: "
                           "a GPU write runs at once and cannot be captured. Nothing was queued, and the capture is as it was: "
                           f"write once the capture has ended{said}")
        raise GpuError(f"{_GPU_ERROR_PREFIX}the current stream of out's library ({module}), which is this read's default stream, "
                       f"is being captured into a CUDA graph {how}: a GPU read runs at once and cannot be captured. Nothing was "
                       "queued, and the capture is as it was: pass stream= a non-blocking stream that is not being captured, or "
                       f"read once the capture has ended{said}")
    return None


def _cai_stream(a, what='out'):
    # The stream __cuda_array_interface__ (version 3 and later) names for GPU memory a, whose work a consumer must order
    # its own after: a handle (any integer, NumPy's too), 1 the legacy default stream, 2 the per-thread default stream
    # (which the driver takes as they are); None when it names none. 0, which version 3 forbids (it would not say which
    # default stream), and anything else (a bool among them) are refused. what: 'out' or 'the data'
    cai = _cuda_interface(a, what)
    if not cai or cai.get('version', 0) < 3:
        return None
    st = cai.get('stream')
    if st is None:
        return None
    try:
        h = None if isinstance(st, (bool, np.bool_)) else operator.index(st)
    except TypeError:
        h = None
    if h is None or h <= 0:
        whose = "out's" if what == 'out' else "the data's"
        raise GpuError(f"{_GPU_ERROR_PREFIX}{whose} __cuda_array_interface__ names the stream {st!r}, which is not None, 1 (the "
                       "legacy default stream), 2 (the per-thread default stream) or a stream's handle (0 and negative "
                       "numbers are not allowed): "
                       "nothing was queued; pass stream=")
    return h


def _stream_of(a, what='out'):
    # The stream a GPU read given no stream goes on for out a, or a write given no stream for its data: the current
    # stream of its library (PyTorch's on the tensor's device, CuPy's on the array's device), or the stream its
    # __cuda_array_interface__ names, or None (the legacy default stream)
    module = type(a).__module__.split('.')[0]
    if module in ('torch', 'cupy'):
        return _current_stream(a)
    return _cai_stream(a, what)


def _library_key(a):
    # (library, device) of a PyTorch tensor or CuPy array, whose current stream is one per pair; None for other memory
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        return module, a.device.index
    if module == 'cupy':
        return module, a.device.id
    return None


def _device_of(a):
    # The CUDA device of GPU memory a: a PyTorch tensor's or a CuPy array's, else the device its pointer is on (asked of
    # CuPy, or without CuPy of the driver: cuPointerGetAttribute)
    module = type(a).__module__.split('.')[0]
    if module == 'torch':
        import torch
        return a.device.index if a.device.index is not None else torch.cuda.current_device()
    if module == 'cupy':
        return a.device.id
    ptr = int(_cuda_interface(a, 'GPU memory')['data'][0])
    cupy = _cupy_unless_torch()
    if cupy is not None:
        return cupy.cuda.runtime.pointerGetAttributes(ptr).device
    ordinal = ctypes.c_int(-1)
    # (CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, 9)
    if ctypes.CDLL('libcuda.so.1').cuPointerGetAttribute(ctypes.byref(ordinal), 9, ctypes.c_uint64(ptr)) != 0:
        raise GpuError(f"{_GPU_ERROR_PREFIX}the GPU of memory known only by its __cuda_array_interface__ could not be found")
    return ordinal.value


def _same_stream(h1, h2):
    # (0 and 1 are both the legacy default stream)
    return (h1 or 1) == (h2 or 1)


def _check_named_stream(h, device, what='read'):
    # For a stream only a __cuda_array_interface__ names, that a read given no stream waits for or waits on (what 'read'),
    # or on which CuPy copies a write's data to host memory to convert it (what 'write'); or for a stream given as
    # stream=: a write's, on which it would wait for its copy of the data or, for data converted on the host, for the
    # data (what 'write given'), or gpu=True's, on which CuPy would make the array (what 'read given'): GpuError
    # (nothing queued) when it is being captured, or is the legacy default stream beside a capture that forbids it, as
    # _check_current_stream says for CuPy's and PyTorch's streams (asking leaves the capture as it was). Asked of CuPy's
    # runtime, else (without CuPy, or a CuPy without streamIsCapturing) of PyTorch; with neither, GpuError (nothing queued)
    given = what in ('read on given', 'write on given')
    if given:
        # (a read's or a write's stream given: asked of CuPy or PyTorch only when the process has loaded it, nothing
        # imported for it; with neither, the library checks the stream)
        cupy, torch = sys.modules.get('cupy'), sys.modules.get('torch')
        if cupy is None and torch is None:
            return
    else:
        cupy = _cupy_unless_torch() if what == 'write given' or h != 2 else _module('cupy')
    query = getattr(cupy.cuda.runtime, 'streamIsCapturing', None) if cupy is not None else None
    if not given:
        torch = _module('torch') if query is None else None
    try:
        if query is not None:
            # (cudaStreamCaptureStatus: 0 none, 1 active, 2 invalidated)
            status = _on_cupy(cupy, device, lambda: query(h))
            capturing = 'invalidated' if status == 2 else bool(status)
        elif torch is not None and not (h == 2 and what in ('write given', 'read given', 'read on given', 'write on given')):
            # (False with a PyTorch that cannot say, as for a CuPy without is_capturing. The per-thread default stream (2),
            # which PyTorch has no stream for, given to a write or to gpu=True's read with a CuPy that cannot say: not
            # asked, as with such a CuPy alone; a read's waits need PyTorch's stream for it and refuse it, _torch_stream)
            ask = getattr(torch.cuda, 'is_current_stream_capturing', None)
            capturing = _on_torch(torch, device, ask, lambda: _torch_stream(h, device)) if ask is not None else False
        elif cupy is not None or torch is not None:
            capturing = False
        else:
            raise GpuError(f"{_GPU_ERROR_PREFIX}{_no_gpu_library(what)}")
    except GpuError:
        raise
    except Exception as e:
        if 'legacy stream' in str(e) or 'Implicit' in str(e) or 'IMPLICIT' in str(e):
            capturing = 'legacy'
        elif 'invalidated the capture' in str(e) or 'Invalidated' in str(e) or 'INVALIDATED' in str(e):
            capturing = 'invalidated'
        else:
            raise
    if capturing and what in ('read on given', 'write on given'):
        # (the stream given to a read or a write, checked before anything is lent: the library's own words; the legacy
        # default stream beside a blocking capture is left to the library)
        if capturing == 'legacy':
            return
        w = what.split()[0]
        raise GpuError(f"{_GPU_ERROR_PREFIX}the stream given to this {w} is being captured into a CUDA graph (cuStreamBeginCapture, "
                       "torch.cuda.graph, CuPy's begin_capture)" + (", a capture that an earlier error has invalidated"
                                                                    if capturing == 'invalidated' else '') +
                       f": a GPU {w} runs at once and cannot be captured. Nothing was queued, and the capture is as it was: give "
                       f"the {w} a stream that is not being captured, or call it once the capture has ended")
    if capturing:
        how = ("is the legacy default stream, which CUDA lets nobody use while a stream that is not non-blocking is being "
               "captured into a CUDA graph in the same context" if capturing == 'legacy' else
               "is being captured into a CUDA graph (cuStreamBeginCapture, torch.cuda.graph, CuPy's begin_capture" +
               (", a capture that an earlier error has invalidated)" if capturing == 'invalidated' else ")"))
        whose = "an out's" if what == 'read' else "the data's"
        which = (f"the stream {h} that {whose} __cuda_array_interface__ names" if h not in (0, 1) else
                 f"the legacy default stream, {whose} stream as its __cuda_array_interface__ names no stream (or names 1)")
        if what in ('write given', 'read given'):
            which = f"the stream given (stream=, {h})" if h not in (0, 1) else "the stream given (stream=), the legacy default stream"
        if what == 'write given':
            raise GpuError(f"{_GPU_ERROR_PREFIX}{which}, on which this write would wait for its copy of the data (or for the data, "
                           f"to copy it to host memory and convert it), {how}. Nothing was queued or written, and the capture is as "
                           "it was: pass stream= a stream that is not being captured, or write once the capture has ended")
        if what == 'read given':
            raise GpuError(f"{_GPU_ERROR_PREFIX}{which}, on which gpu=True would make the array to read into and the read would "
                           f"run, {how}. Nothing was made or queued, and the capture is as it was: pass stream= a non-blocking "
                           "stream that is not being captured, or read once the capture has ended")
        if what == 'write':
            raise GpuError(f"{_GPU_ERROR_PREFIX}{which}, on which this write would copy the data to host memory to convert it, "
                           f"{how}. Nothing was queued or written, and the capture is as it was: write once the capture has ended")
        raise GpuError(f"{_GPU_ERROR_PREFIX}{which}, which this read given no stream would wait for or on, {how}. Nothing was "
                       "queued, and the capture is as it was: pass stream= a non-blocking stream that is not being captured, or "
                       "read once the capture has ended")


def _module(name):
    # The module (cupy or torch), or None when it cannot be imported
    try:
        return __import__(name)
    except ImportError:
        return None


def _cupy_unless_torch():
    # CuPy, or None: not imported where the process has loaded PyTorch alone, which can ask and wait as well
    return None if 'torch' in sys.modules and 'cupy' not in sys.modules else _module('cupy')


def _cupy_capturing(cupy):
    # Whether CuPy's current stream on the current device is being captured (False with a CuPy that cannot say)
    query = getattr(cupy.cuda.get_current_stream(), 'is_capturing', None)
    return bool(query()) if query is not None else False


def _cuda_context(cupy):
    # The CUDA context current on this thread (its address), 0 for none, or where it cannot be asked
    try:
        return cupy.cuda.driver.ctxGetCurrent()
    except Exception:
        # (CUDA not started yet)
        return 0


def _on_cupy(cupy, device, f, mem=None):
    # f(), with device (its ordinal) current for CuPy; the thread's device and CUDA context are afterwards what they were. f() alone
    # where the device and a context are current: cudaSetDevice, and with it CuPy's "with Device" and Device.mem_info, would put the
    # device's primary context in the place of the program's own (cuCtxCreate), in which its stream is ("cuEventRecord: invalid
    # resource handle"). mem: the call's memory, whose context is made current where the thread has none, or another GPU's: a plain read
    # or write makes no primary context beside the program's own
    context = _cuda_context(cupy)
    if not context or cupy.cuda.Device().id != device:
        if mem is not None:
            return _lend_in(_lend_context_of(mem), _on_cupy, cupy, device, f)
        return _cupy_on(cupy, device, None, f)
    # (after f all the same: CuPy asks for the GPU's architecture before the first kernel that it compiles, by cudaSetDevice. Twice: see
    # _cupy_on)
    try:
        try:
            return f()
        finally:
            _context_kept(cupy, device, context)
    finally:
        _context_kept(cupy, device, context)


def _primary_context(device):
    # device's primary CUDA context (its address), 0 for none or without the driver
    driver, context, flags, active = _lend_driver(), ctypes.c_void_p(), ctypes.c_uint(), ctypes.c_int()
    if driver is None or driver.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active)) or not active.value:
        return 0
    release = getattr(driver, 'cuDevicePrimaryCtxRelease_v2', None) or driver.cuDevicePrimaryCtxRelease
    # (kept, and if it was let go again, in one step of the interpreter: see _primary_current)
    kept = itertools.filterfalse(None, map(driver.cuDevicePrimaryCtxRetain, (ctypes.byref(context),), (device,)))
    list(map(release, map(device.__add__, kept)))
    return context.value or 0


def _host_copy(a, stream, cd):
    # GPU data a that a write must copy first (cd: _cuda_data(a)), as NumPy data, where a CUDA context other than the GPU's primary one is
    # a's, the thread's or that of the stream current for a's library; None elsewhere. CuPy and PyTorch keep kernels and blocks of memory
    # per device, of whichever context they were first used in, and fail, or give the program memory of the wrong one, in the other. So by
    # the driver alone: the work on the default stream of a's context, on its library's current one (or the one its interface names) and on
    # the write's stream waited for, then a's bytes copied
    if 0 in cd[2]:
        return None
    device, (now, on) = _device_of(a), _driver_context()
    primary = _primary_context(device)
    # (the driver names none for memory that PyTorch maps itself, its expandable segments: that is the primary one's)
    context = _lend_context_of(a) or primary
    driver, (ptr, typestr, shape, strides), of = _lend_driver(), cd, ctypes.c_void_p()
    if context == primary and (now == primary or on != device):
        h = _stream_handle(_stream_of(a, 'the data'))
        if h < 3 or driver is None or driver.cuStreamGetCtx(ctypes.c_void_p(h), ctypes.byref(of)) or of.value == primary:
            return None
    if typestr == 'bfloat16' and _module('ml_dtypes') is None:
        # (NumPy cannot hold it: PyTorch's way, as through 1.9.0)
        return None
    dt = _metadata_dtype({'dtype': typestr}) if typestr == 'bfloat16' else np.dtype(typestr)
    ends = [s * (n - 1) * dt.itemsize for s, n in zip(strides, shape)]
    low = sum(e for e in ends if e < 0)
    data = np.empty(sum(e for e in ends if e > 0) - low + dt.itemsize, np.uint8)
    named = {_stream_handle(_stream_of(a, 'the data')): 'write'}
    if stream is not None:
        named[_stream_handle(stream)] = 'write given'
    waits = {0: 'write', **named}

    # (the program may have filled a on the default stream of the context that is current here, or of the primary one, which CuPy makes current)
    others = dict.fromkeys(c for c in (now if on == device else primary, primary) if c not in (0, context))
    places = [(context, waits)] + [(c, {h: what for h, what in named.items() if h < 3}) for c in others]

    def checked(waits):
        for h, what in waits.items():
            _check_named_stream(h, device, what)

    def ended(h):
        # (an event first: the wait for a blocking stream takes in the default stream's work, which CUDA orders before its next one, only then)
        event = ctypes.c_void_p()
        made = [event]

        def dropped():
            list(map(driver.cuEventDestroy_v2, filter(None, map(made.pop, (0,) * len(made)))))
        try:
            try:
                code = (driver.cuEventCreate(ctypes.byref(event), 0) or driver.cuEventRecord(event, ctypes.c_void_p(h)) or
                        driver.cuStreamSynchronize(ctypes.c_void_p(h)))
            finally:
                dropped()
        finally:
            # (twice: see _cupy_on)
            dropped()
        return code

    def waited(waits):
        # (an event is of its stream's context, which can be another than the data's)
        for h in waits:
            of = ctypes.c_void_p()
            if h > 2 and driver.cuStreamGetCtx(ctypes.c_void_p(h), ctypes.byref(of)):
                of.value = None
            code = _lend_in(of.value, ended, h)
            if code:
                return code
        return 0

    def copied():
        return driver.cuMemcpyDtoH_v2(ctypes.c_void_p(data.ctypes.data), ctypes.c_uint64(ptr + low), ctypes.c_size_t(data.size))
    for c, w in places:
        _lend_in(c, checked, w)
    code = next(filter(None, (_lend_in(c, waited, w) for c, w in places)), 0) or _lend_in(context, copied)
    if code:
        raise GpuError(f'{_GPU_ERROR_PREFIX}the data, in a CUDA context of its own, could not be copied to host memory (CUDA error {code}){pybind11_gpu_ended_text(code, "")}')
    data = np.ndarray(shape, dt, data, -low, [s * dt.itemsize for s in strides])
    for marked, apply in zip(_marks(a), (np.conj, np.negative)):
        data = np.asarray(apply(data)) if marked else data
    return data if dt.isnative else data.astype(dt.newbyteorder('='))


def _context_kept(cupy, device, context):
    # context current again on this thread, if CuPy has made another one current
    if _cuda_context(cupy) != context:
        _context_back(device, context, [])


def _cupy_on(cupy, device, on, f):
    # f(), with CuPy's stream on (None: as it is) current on device (None: the current one); the thread's stream there, its device and
    # its CUDA context are afterwards what they were, whatever f raised and wherever Ctrl+C came. Not by "with", which an interrupt can
    # leave entered: "with on" ends with the stream of the program's innermost "with", not the one that use() had set (CuPy up to 14.2),
    # and "with device" with the primary context of the device before, made if need be. Another device's context alone is made current,
    # by which CuPy goes. A thread without a context whose device this is gets the primary one, and keeps it
    here = cupy.cuda.Device()
    there = here if device is None else cupy.cuda.Device(device)
    context, other = _cuda_context(cupy), there.id != here.id
    stream, held, done = None, [], False

    def enter():
        if not (_primary_current(there.id, held) and cupy.cuda.Device().id == there.id if other else context):
            there.use()

    def back():
        # (CuPy has a current stream for each device, set and asked for with that device current)
        nonlocal done
        if not done:
            if stream is not None:
                enter()
                stream.use()
            if other:
                _context_back(there.id, context, held)
                if cupy.cuda.Device().id != here.id:
                    # (after there.use() in a thread without a context, or without the driver)
                    here.use()
                    _context_back(there.id, context, held)
            elif context:
                _context_kept(cupy, there.id, context)
            done = True
    # (back() twice: an interrupt that keeps the first from its end does not keep the second from it)
    try:
        try:
            enter()
            if on is not None:
                stream = cupy.cuda.get_current_stream()
                on.use()
            return f()
        finally:
            back()
    finally:
        back()


def _primary_current(device, held):
    # Makes device's primary context current through the driver; False where it cannot (then CuPy's own way, and its error). The context is
    # kept (Retain) and let go for each switch, not once for good: after a reset of the device an old handle is no context any more.
    # held gets an item for each time it is kept, in one step of the interpreter, as it is let go in one: an interrupt between the two
    # would keep it for good, or let it go once for the program too. One that was not there yet stays, as cudaSetDevice leaves it: CuPy's
    # runtime knows it from now on
    driver, context, flags, active = _lend_driver(), ctypes.c_void_p(), ctypes.c_uint(), ctypes.c_int()
    if driver is None or driver.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active)):
        return False
    kept = held if active.value else []
    kept.extend(itertools.filterfalse(None, map(driver.cuDevicePrimaryCtxRetain, (ctypes.byref(context),), (device,))))
    return bool(context) and not driver.cuCtxSetCurrent(context)


def _context_back(device, context, held):
    # The thread's CUDA context (0: none) as it was, and what _primary_current kept of device's let go
    driver = _lend_driver()
    if driver is not None:
        driver.cuCtxSetCurrent(ctypes.c_void_p(context))
        release = getattr(driver, 'cuDevicePrimaryCtxRelease_v2', None) or driver.cuDevicePrimaryCtxRelease
        list(map(release, map(device.__add__, map(held.pop, (0,) * len(held)))))


def _on_torch(torch, device, f, stream=None):
    # f(), with device (a PyTorch device or its ordinal) current for PyTorch, and its stream stream() if given; the device, the stream and
    # the CUDA context are afterwards what they were (see _cupy_on). By PyTorch's own functions, which "with torch.cuda.device" calls
    # (_maybe_exchange_device makes no context on a GPU not used); they end with the primary context, so the thread's own is put back.
    # On a thread without a context through the driver, by which PyTorch goes while it has noted nothing: its functions would leave the
    # thread on the other GPU. f() alone where the device is current
    there = getattr(device, 'index', device)
    here, on = torch.cuda.current_device(), _driver_device()
    if there is None:
        there = here
    if stream is None and there == here == on:
        return f()
    context = _driver_context()[0]
    enter = getattr(torch.cuda, '_exchange_device', None) or torch.cuda.set_device
    leave = getattr(torch.cuda, '_maybe_exchange_device', None) or enter
    before, held, done = None, [], False

    def back():
        nonlocal before, done
        if done:
            return
        if before is not None:
            torch.cuda.set_stream(before)
            # (once the context is back this would make its GPU's current again)
            before = None
        _context_back(there, context, held)
        if torch.cuda.current_device() != here or on not in (here, -1):
            # (PyTorch had only noted its device: it notes it again)
            leave(here)
        done = True
    # (back() twice: see _cupy_on)
    try:
        try:
            if context or not _primary_current(there, held) or torch.cuda.current_device() != there:
                enter(there)
            if stream is not None:
                to, before = stream(), torch.cuda.current_stream(there)
                torch.cuda.set_stream(to)
            return f()
        finally:
            back()
    finally:
        back()


def _driver_device():
    # The device of the CUDA context current on this thread; -1 for none, or where it cannot be asked
    driver, device = _lend_driver(), ctypes.c_int(-1)
    return -1 if driver is None or driver.cuCtxGetDevice(ctypes.byref(device)) else device.value


def _driver_context():
    # The CUDA context current on this thread (its address) and its device; (0, -1) for none, or where it cannot be asked
    driver, context, device = _lend_driver(), ctypes.c_void_p(), ctypes.c_int(-1)
    if (driver is None or driver.cuCtxGetCurrent(ctypes.byref(context)) or not context.value or
            driver.cuCtxGetDevice(ctypes.byref(device))):
        return 0, -1
    return context.value, device.value


def _no_gpu_library(what):
    # What a GpuError says when a stream must be checked or waited for and neither CuPy nor PyTorch can be imported
    if what == 'read':
        return ("a GPU read given no stream of outs on different streams checks their streams and waits for them with CuPy "
                "or PyTorch, and neither can be imported: nothing was queued; install CuPy or PyTorch, or pass stream= (with "
                "the outs' work ordered before it)")
    return ("the stream this call would wait on can be checked for a CUDA graph capture only with CuPy or PyTorch, and "
            "neither can be imported: nothing was queued; install CuPy or PyTorch")


def _synchronize_handle(h, device):
    # Wait on the host for the work queued on stream handle h (on device): with CuPy's runtime, else PyTorch's streams
    cupy = _cupy_unless_torch()
    if cupy is not None:
        _on_cupy(cupy, device, lambda: cupy.cuda.runtime.streamSynchronize(h))
        return
    torch = _module('torch')
    if torch is None:
        raise GpuError(f"{_GPU_ERROR_PREFIX}{_no_gpu_library('write given')}")
    if h != 2:
        _on_torch(torch, device, lambda: _torch_stream(h, device).synchronize())
    elif _on_torch(torch, device, lambda: _lend_driver().cuStreamSynchronize(ctypes.c_void_p(h))):
        # (the per-thread default stream, for which PyTorch has none)
        raise GpuError(f'{_GPU_ERROR_PREFIX}the per-thread default stream could not be waited for')


def _synchronize_stream(stream, device):
    # Wait on the host for the work queued on stream, an object with synchronize(), for memory on device (its ordinal). PyTorch makes
    # the stream's device current for it, see _on_torch; CuPy's default stream is the current device's
    library = type(stream).__module__.split('.')[0]
    if library == 'torch':
        import torch
        _on_torch(torch, stream.device, stream.synchronize)
    elif library == 'cupy':
        import cupy
        _on_cupy(cupy, device, stream.synchronize)
    else:
        stream.synchronize()


def _torch_stream(h, device):
    # A PyTorch stream for handle h on device (PyTorch's ExternalStream refuses 1 and 2: 0 and 1, the legacy default
    # stream, are PyTorch's default stream; 2, the per-thread default stream, has none)
    import torch
    if h in (0, 1):
        return torch.cuda.default_stream(device)
    if h == 2:
        raise GpuError(f"{_GPU_ERROR_PREFIX}a __cuda_array_interface__ names the per-thread default stream (2), which cannot be "
                       "waited for here without CuPy (PyTorch has no handle for it): nothing was queued; install CuPy, or pass "
                       "stream= (with the memory's work ordered before it)")
    return torch.cuda.ExternalStream(h, device=device)


def _wait_on_gpu(waiter, waited, device):
    # Make the work queued on stream waiter from now on wait, on the GPU, for the work queued on stream waited so far
    # (handles; an event recorded on waited, waited for on waiter: nothing waits on the host). With CuPy's runtime when
    # CuPy is there (it takes any handle), else PyTorch's streams (_torch_stream). (An event may be destroyed while
    # waits for it are queued: CUDA lets it go once its work is done.)
    cupy = _module('cupy') if 2 in (waiter, waited) else _cupy_unless_torch()
    if cupy is not None:
        rt = cupy.cuda.runtime

        def wait_there():
            event = rt.eventCreateWithFlags(rt.eventDisableTiming)
            try:
                rt.eventRecord(event, waited)
                rt.streamWaitEvent(waiter, event, 0)
            finally:
                rt.eventDestroy(event)
        _on_cupy(cupy, device, wait_there)
        return
    try:
        import torch
    except ImportError:
        raise GpuError(f"{_GPU_ERROR_PREFIX}{_no_gpu_library('read')}") from None

    def wait_event():
        event = torch.cuda.Event()
        event.record(_torch_stream(waited, device))
        _torch_stream(waiter, device).wait_event(event)
    _on_torch(torch, device, wait_event)


def _read_stream(out, what='out'):
    # The handle of the stream that a read into out alone (or, what 'the data', a write from it) goes on when given none: _stream_of's; the
    # default stream, as through 1.9.0, where that is of another CUDA context than out, in which the library could not use it (its
    # work waited for here)
    h = _stream_handle(_stream_of(out, what))
    if h > 2:
        driver, context = _lend_driver(), ctypes.c_void_p()
        if (driver is not None and not driver.cuStreamGetCtx(ctypes.c_void_p(h), ctypes.byref(context)) and
                _lend_context_of(out) not in (0, context.value)):
            def waited():
                _check_named_stream(h, _device_of(out), 'read' if what == 'out' else 'write')
                if driver.cuStreamSynchronize(ctypes.c_void_p(h)):
                    raise GpuError(f"{_GPU_ERROR_PREFIX}the stream of {what}, of another CUDA context, could not be waited for")
            _gpu_library_call(f'the stream of {what} could not be waited for', waited, relaxed=True)
            return 0
    return h


def _default_read_stream(outs, keys=None):
    # The stream a GPU read given no stream goes on (a handle): the first out's (_read_stream), after the work queued on the
    # other outs' streams, waited for on the GPU. The outs' current streams must have been checked first
    # (_check_current_stream): this asks and queues on them. Outs on different GPUs: no waits, the first out's stream,
    # and the library refuses the read ("All outputs of one GPU read must be on the same GPU"). keys: the outs'
    # _library_key, when the caller has them
    seen = {}

    def handle(i, out):
        key = keys[i] if keys is not None else _library_key(out)
        if key is None:
            return _read_stream(out)
        if key not in seen:
            seen[key] = _read_stream(out)
        return seen[key]
    first = handle(0, outs[0])
    others = []
    for i, out in enumerate(outs[1:], 1):
        h = handle(i, out)
        if not _same_stream(h, first) and not any(_same_stream(h, o) for o, _ in others):
            others.append((h, out))
    if others:
        device = _device_of(outs[0])
        if any(_device_of(out) != device for out in outs[1:]):
            return first
        # (all in the context that the outs, and so their streams, are in)
        context = _lend_context_of(outs[0])
        # (streams that only __cuda_array_interface__ names, which _check_current_stream could not check)
        if _library_key(outs[0]) is None:
            _lend_in(context, _check_named_stream, first, device)
        for h, out in others:
            if _library_key(out) is None:
                _lend_in(context, _check_named_stream, h, device)
        for h, _ in others:
            _lend_in(context, _wait_on_gpu, first, h, device)
    return first


def _stream_handle(stream):
    # A CUDA stream's handle: of a PyTorch stream (cuda_stream), a CuPy stream (ptr), or an int
    if stream is None:
        return 0
    for attr in ('cuda_stream', 'ptr'):
        if hasattr(stream, attr):
            return int(getattr(stream, attr))
    if isinstance(stream, int):
        return stream
    raise Exception(f'stream must be a PyTorch or CuPy stream, or a CUDA stream handle, not {stream!r}')


# ---- GPU memory lent to GPU reads and writes (GpuZarrScratch in gpureadzarr.h)
# Off unless that is 1 (not set: what _idle_lend borrows, in the middle of a read, alone): the library's own buffers, kept between calls, as through 1.9.0. All of the below is with
# CPPZARR_GPU_LEND=1, which is read once a process, at its first GPU read or write (_lend_off): a read into a PyTorch
# tensor or a CuPy array (gpu=True's among them), or a write from one, then borrows its GPU buffers for the length of the
# call from the allocator of that memory's library and device (PyTorch's caching allocator, CuPy's memory pool), and
# gives them back before it returns, so that the library keeps no large GPU buffer between such calls: the memory stays
# in that allocator's cache, where the caller's own allocations reuse it, and which the allocator empties before it
# refuses a request. Not the default because a block comes out of what the allocator caches for the program: its own
# requests can fail while calls hold blocks (a PyTorch program with 2 GiB cached and 220 MiB free on an A100, four
# threads reading 32 MiB zstd arrays beside its steps: 3,375 of 3,375 steps refused, and 410 reads/s; with lending off 0 of
# 857 and 64 reads/s; with 1.9.0 no step refused, but every read failed). Memory with no allocator the wrapper knows borrows from another one: see "who lends", below.
# How much a call is lent: the most that the last 8 to 16 calls of its kind (read or write; a write's by its codec too),
# allocator, device and size of memory (a power of two) needed, which every call reports; or, where that cannot be had,
# the most one of their parts needed at its planned size (the library's least, also reported: see _lend_sizes), or
# nothing. A call of a kind whose calls needed less than _LEND_MIN
# keeps its buffers in the library's slots (small calls: a lent one-chunk read took 2-3% longer), which one lookup
# decides (_lend_small: by the kind (and a write's codec), the type of the memory's object and its size class, not its
# device: a size class found small on one GPU is small on the others until a call there needs _LEND_MIN or more; the
# device in its value is the GPU it was first found small on, not a later call's), before anything else but the memory's
# own device (_lend_device: whether the allocators cache anything is asked for that GPU, see _lend_nothing_cached) is
# looked for. Lending off, a small call, and memory no allocator could lend to (neither PyTorch's nor CuPy's, with no
# lender, torch or cupy in the process) are decided inline by _read_gpu and write_zarr, which call the binding
# themselves with no _Lend; anything else is _lent_call's (the slow path): a first call of its kind, a call lent a
# block, a small call that failed (its run once more). A small call reports what it needed only when that is _LEND_MIN
# or more (_lend_grew). A first call of a kind and size is lent nothing and frees the buffers it makes at its end. The block is taken on the
# stream the call runs on, after the wrapper's capture checks, before the GIL is let go, with the thread's capture mode
# relaxed: a block freed on that stream is handed out again by the allocator at once, while work queued there may still
# use it, and the library's work starts after that work. No block while the calling thread's current stream of that
# allocator's library is being captured, or after an error that said work may still run on that GPU (or an outcome not
# known), until the library says that no CUDA context of that GPU has such work any more (_lend_clear: it is asked
# after each later call there that ended without saying so, at admit and at the head of the line while the GPU is
# paused, and at the give-back's decision; meanwhile a call makes and frees its own buffers). Every context of the GPU
# is asked, not only the one a call ran in: PyTorch and CuPy allocate in whatever context is current, so their caches can
# hold memory of a context of its own, whose frees wait for that context's work.
# Kept after lost work. A block lent to a call whose error says its work may still run is kept, as the call's outs or
# data are, so that no pool hands it on while that work may use it: entered in _lend_kept, it goes back to its allocator
# once the library says that no context of that GPU has set-aside work any more (_lend_clear), which it says only once
# every slot set aside there, whose streams alone that work used, has ended, and while no call there ended saying its
# work may still run with nothing set aside ("cannot tell"). A block kept after an outcome that is not known (an
# interrupt, an exception that escaped the library) stays kept for the life of the process.
_LEND_MIN = 64 << 20
_lend_hints = {}
_lend_small = {}
# The kinds of small calls short of GPU memory on a GPU whose allocators cache some: (the kind's key in _lend_small, the
# memory's device). A small call there uses the library's own buffers, made of what the device has left, however little,
# and succeeds or is run once more, while the allocator's cache holds idle what a lent call would be given (a TITAN V
# with 11 MiB free and 152 MiB in CuPy's pool: 120 ms a read, one small part at a time, against 20 lent; with 8 to 48 MiB
# free beside 568 MiB cached, small reads run twice at every call, or in small parts: 1.3 to 2.2 times as long as with
# CPPZARR_GPU_LEND=0, whose slots hold what the first calls made). So a small call sent no bit (something is cached there:
# _lend_nothing_cached) that turned to the CPU for want of nvCOMP's start or failed "Not enough GPU memory" marks its kind
# there at once (_lend_starve), and one that only ran one part at a time (GpuZarrScratch's tight, the binding's sixth
# value) at its second such return in a row (_lend_tights: the kinds with one; _lend_was_tight): its calls on that GPU are
# lent what they need, small as it is, for as long as that works. The mark goes when a call there is sent the bit, or gets
# no block of its allocators (_Lend.learnt); and once 1 s has passed one call tries the small way again, which ends the
# mark when it is not short, else the next try is 2 s later, then 4, up to 60. {mark: [when the next try is due, how
# long after this one the next is]}. The device's free memory is not asked for any of it (cuMemGetInfo can stall)
_lend_starved = {}
_lend_tights = {}
# {a read's kind and device: [until when, how long, the bytes it needed, whether a block given back has ended one (_lend_vain_over), when
# the last read in vain that counts was noted]}: its reads there were lent nothing that helped, and are made as with CPPZARR_GPU_LEND=0
# at once meanwhile (_lend_in_vain): asking and the library's refused calls, which read the files first, cost up to a read each
_lend_vain = {}
_lend_refused = {}
# (allocator, device): the smallest block that allocator refused there and has not given since (no block of as much
# since). While it stands, a call that wants as much does not ask blind: it goes by the allocator's room (see admit). A
# refusal empties the allocator's cache, the block the call before gave back among it, so that a blind request once a
# second made the next block a new allocation of the driver's (1 GiB lz4 writes with 1.2 GB free on an A100: 280 ms
# against 233 for the calls between)
_lend_tight = {}
# (device, stream): what the wrapper gave back to CuPy's pool there (_CupyBack). CuPy's pool is asked for a block, on a
# call's first run and in the line, only when a chunk given back to it holds one, or the device itself has the room
# (_lend_cupy_askable): its free bytes can cover a block that no single chunk of it holds (split by smaller blocks),
# and then it asks the device, is refused, and runs the collector before it refuses (on a TITAN V 20 to 30 ms a
# request, 2 or 3 collections: a lent 256 MiB zstd read into CuPy memory with 98 MiB free was asked for its part's
# block and refused at every call, 1.11 to 1.12 times as long as with CPPZARR_GPU_LEND=0). The run once more and the
# give-back (caches_back) do not ask it either where it must refuse: they have the pool give its free blocks on that
# GPU back to the device (_lend_cupy_free_all), what a refusal does first, without its collections (the same read, the
# pool still asked for the call's whole need in its run once more and refused, 22 to 40 ms a request: 1.10 to 1.12
# times as long as with CPPZARR_GPU_LEND=0; given back so, 1.015 to 1.017; as the sibling library cpp-tiff does).
# Arrays held only by reference cycles are then left to Python's own collections. A call asks for what it needs, never
# for more: the pool splits a larger chunk, keeps the rest for others (the program's own arrays, other calls), and
# joins the pieces again as they come back (with 7 MiB free on a TITAN V and one idle chunk of 480: 31 MiB given in
# 0.03 ms, then 100 beside it, and 480 whole again after, with no driver allocation). It keeps its free chunks per
# stream, so a chunk serves only calls on the stream it was given back on (31 MiB asked on another stream made it empty
# the 480 first). What was given back on a device is forgotten when the wrapper has its pool emptied there or is
# refused by it, and is trusted only while the pool's free bytes there hold as much (the caller's own free_all_blocks()
# empties it too; while they do not it is passed over, not forgotten: a caller may hold a piece of that chunk for a
# moment). Where they hold as much in other chunks alone, the pool goes to the driver, which is seen (_CupyWatch), and
# all that was counted there is forgotten too. Chunks that only the program's own arrays left in the pool have no size
# to go by (the pool tells its free bytes alone), and asking for one it does not hold would empty it: they are not
# asked for, but by a call that failed for want of memory (its run once more asks where the room, the device's and the
# pool's bytes together, holds what it needed; that block then counts). (A program that calls free_all_blocks() itself
# before every step and fills its cache again can have it emptied once more in each, and one whose arrays are freed on
# another stream than the call's twice: what is counted cannot tell)
_lend_cupy_back = {}
# (each thread's own: key, for _lend_cupy_key; me, for _lend_me; got, for _lend_alloc)
_lend_thread = threading.local()


class _LendLost(set):
    # The losses that pause lending: (device, the loss's generation), so that the one that ends a pause takes out what it
    # read and never a loss noted since. "device in" it: whether that device is paused
    def __contains__(self, device):
        return bool(self) and any(k[0] == device for k in list(self))


# (each loss until the library says its device is clear: see _lend_clear)
_lend_lost = _LendLost()
# (the blocks kept after lost work, for their release (_lend_release): (generation, device, allocator, what holds it); and
# the generation of the last loss, for "no work lost since": each loss and each entry draws its own from _lend_gen)
_lend_kept = []
_lend_kept_gen = [0]
# (No lock is held for a change of these or of _kept_after_lost_work: GPU calls let go of the GIL and run on many threads, and an
# interrupt (Ctrl-C) can leave a lock held for good, also one taken by a with statement (CPython 3.9 and 3.14 can raise it
# after the block and before the lock's release), which every later call on a GPU with lost work would wait for. Each
# change is one step of C instead: an entry added, or one taken out by the one call that gets it (_lend_take))
# thread id: how many of the wrapper's own requests of an allocator (a block asked for or given back, a pool or cache
# emptied: _Lend.take, give and caches_back, line_up's _lend_cupy_free_all, _lend_release) that thread is inside, and
# nothing for one inside none. An allocator can run Python code there (PyTorch's out-of-memory observers, CuPy's memory
# hooks, a finalizer), and a GPU call made by that code (nested) lends nothing, waits in no line and asks no allocator
# anything: the allocator's own lock may be held by its thread, and a call of another thread that it waited for in the
# line then cannot give its block back (both waited out the whole limit, 30 s). See _Lend's nested. Each request puts
# back what was there before it in its finally, and a call that is not nested takes out what an interrupt left
# (_lent_end); one truth test while no thread is inside
_lend_inside = {}
_get_ident = threading.get_ident
_allocate_lock = threading.Lock
_lend_torch_native = []
_lend_cupy_streams = {}
# CPPZARR_GPU_LEND, read once a process, at its first GPU read or write (None: not read yet; True: lending is off, as it is
# unless the variable is 1). Tests set _lend_off = None to have it read again
_lend_off = None


def _lend_env():
    # (1: lending as described above; not set, or empty: only what _idle_lend borrows; anything else, as 0: none)
    global _lend_off, _idle_on, _idle_told
    how = os.environ.get('CPPZARR_GPU_LEND')
    _idle_on, _idle_told = not how, os.environ.get('CPPZARR_GPU_PROFILE', '') not in ('', '0')
    _lend_off = how != '1'
    return _lend_off


def _lend_lose(device):
    # Work that may still run lost on device: its lending paused, at a new generation
    g = next(_lend_gen)
    _lend_lost.add((device, g))
    _lend_kept_gen[0] = g


def _lend_take(items, x, into):
    # The first of list items that is x (by identity) out of it and into list into, in one step of C: neither another
    # thread nor an interrupt comes between finding it, taking it out and putting it down. Nothing when it is not there
    into.extend(map(items.pop, itertools.islice(itertools.compress(itertools.count(), map(operator.is_, items, itertools.repeat(x))), 1)))


def _lend_lose_of(mem):
    # _lend_lose for the device of GPU memory mem, when it can be found (never raises)
    try:
        d = _lend_device(mem)
        if d is not None:
            _lend_lose(d)
    except Exception:
        pass


def _gpu_lost_work(device=None):
    # True while a GPU read or write of this library may still have work running on device (a CUDA ordinal as this
    # process sees it; None: any GPU), lending on or off: from the moment a call ends with an error (or, interrupted as
    # its binding returned, a stored outcome) that says its work may still run, or with its outcome not known, until this
    # library reports no set-aside work in any CUDA context of that device and no "cannot tell" mark there (_lend_clear,
    # asked after later calls there and where lending would ask an allocator). While we hold a pause, the library's two
    # process-wide counts are read too (pybind11_gpu_set_aside_any: three atomic loads, no lock, the GIL held): when no slot
    # is set aside anywhere and no context is marked, False, the pause left as it is for _lend_clear. For the sibling
    # library cpp-tiff's wrapper, which asks it without importing this module before it asks an allocator for memory
    # that may be refused, as this wrapper asks cpp-tiff's (_lend_paused). It may be stale True only while the library
    # still counts work set aside somewhere; it never raises, imports, blocks or takes a lock
    try:
        if device is None:
            if not _lend_lost:
                return False
        elif device not in _lend_lost:
            return False
        return pybind11_gpu_set_aside_any() != 0
    except Exception:
        return False


def _sibling_lost_work(device):
    # cpp-tiff's _gpu_lost_work(device) (None: any GPU), when its wrapper is loaded (never imported here); False when it
    # is not, has no such function, or the call raises
    try:
        f = getattr(sys.modules.get('cpptiff.cpptiffwrappers'), '_gpu_lost_work', None)
        return f is not None and bool(f(device))
    except Exception:
        return False


def _lend_paused(device):
    # Lending paused on device: work of a call of this library, or of cpp-tiff's, may still run there (see "the line")
    return device in _lend_lost or _sibling_lost_work(device)


def _lend_any_paused():
    # Lending paused on any GPU, here or in cpp-tiff
    return bool(_lend_lost) or _sibling_lost_work(None)


def _lend_clear(device):
    # Asks the library whether any CUDA context of device still has GPU work of a read or write that may still run
    # (pybind11_gpu_set_aside_on: 1, 0, or -1 when it cannot tell); on 0 the device's losses read
    # before the question end (one noted meanwhile keeps its pause), and what was kept there up to a generation drawn before
    # the question goes back (_lend_release). On 1 or -1, or an exception (as -1), both stay. Returns whether the device is
    # clear of our pause after it. Never raises, but for an interrupt
    try:
        was = [k for k in list(_lend_lost) if k[0] == device]
        kept = next(_lend_gen)
        if pybind11_gpu_set_aside_on(device) != 0:
            return False
        for k in was:
            _lend_lost.discard(k)
        if _lend_kept:
            _lend_release(device, kept)
        return device not in _lend_lost
    except Exception:
        return False


def _lend_done(mem, device=None):
    # A GPU call on memory mem (device: its device, when known) ended without saying that its work may still run: when
    # that device has a pause or kept entries, the library is asked whether it is clear (_lend_clear). Its callers make
    # one truth test of _lend_lost and _lend_kept first, so that a call while nothing is paused or kept asks nothing.
    # Not from a nested call (_lend_inside): what is kept goes back to its allocator; a later call does it. Never raises,
    # but for an interrupt
    if _lend_inside and _get_ident() in _lend_inside:
        return
    try:
        if device is None:
            device = _lend_device(mem)
        if device is None:
            return
        if device in _lend_lost or any(e[1] == device for e in list(_lend_kept)):
            _lend_clear(device)
    except Exception:
        pass
    finally:
        # (not nested: what an interrupt in _lend_release left is taken out, or this thread's later calls would all look nested)
        if _lend_inside:
            _lend_inside.pop(_get_ident(), None)


def _lend_still_paused(device):
    # _lend_paused, after asking the library whether our pause there can end (_lend_clear) when there is one
    if device in _lend_lost:
        _lend_clear(device)
    return _lend_paused(device)


def _lend_clear_ours():
    # Our paused devices asked (_lend_clear), so that a stale pause of ours keeps nothing from going on
    for d in {k[0] for k in list(_lend_lost)}:
        _lend_clear(d)


def _lend_kept_memory(keep, last=None):
    # The outs or data (and the wrapper's copies) of a call whose error says its work may still run, which the binding
    # has kept: those of PyTorch or CuPy, in whatever context, entered for release as the blocks are (_lend_clear: once no
    # context of their device has work that may still run), let go then rather than freed; memory known only by its
    # interface stays kept for the life of the process. last[0], the call's holder, is taken away in the same step of C as
    # the entries are added, so that an interrupt never has them entered twice (_read_gpu's finally): the second would take out the keep of another call that lost
    # work on the same memory (None: from _lent_end, which has nothing here to keep). Never raises
    try:
        entries = []
        for obj in keep:
            if type(obj).__module__.split('.')[0] not in ('torch', 'cupy'):
                continue
            d = _lend_device(obj)
            if d is None:
                continue
            if any(k is obj for k in list(_kept_after_lost_work)):
                entries.append((next(_lend_gen), d, None, obj))
        _lend_kept.extend(itertools.chain(entries, filter(None, map((last or [None]).__setitem__, (0,), (None,)))))
    except Exception:
        pass


def _lend_release_entries(device, started):
    # _lend_release's work
    for entry in [e for e in list(_lend_kept) if e[1] == device and e[0] <= started]:
        mine = []
        _lend_take(_lend_kept, entry, mine)
        if mine:
            if entry[2] is not None:
                try:
                    _lend_free(entry[2], entry[3])
                except Exception:
                    if type(entry[3]) is list and entry[3]:
                        continue
            _lend_take(_kept_after_lost_work, entry[3], mine)
    # (the last references, which give CuPy's blocks back, go as this returns)


def _lend_release(device, started):
    # The blocks kept on device up to generation started (as drawn before the library was asked, see _lend_clear) back to
    # their allocators, and what else was kept there up to it let go (allocator None). Each entry goes back by the one
    # call that takes it out of _lend_kept (_lend_take), so never twice; then one keep of what holds it is taken out of
    # _kept_after_lost_work (the same object can be kept twice, as one tensor given to two calls that both lost work: the
    # other keep stays). An interrupt leaves a block kept (for good, if it comes once its entry is out) or freed, never
    # with nothing that holds it. The last references are let go at the end (never raises, but for an interrupt)
    me = _get_ident()
    was = _lend_inside.get(me, 0)
    try:
        # (a call, not the loop: from 3.13 on an interrupt as a loop jumps back can miss the finally around it)
        _lend_inside[me] = was + 1
        _lend_release_entries(device, started)
    finally:
        if was:
            _lend_inside[me] = was
        else:
            _lend_inside.pop(me, None)


def _lend_grew(small, needed, least=0):
    # A call of a kind kept small needed _LEND_MIN or more: learnt, and its kind is lent from the next call on
    key = _lend_small.get(small)
    if key is not None:
        _lend_learn(key, needed, small, least)


def _asks_caches(err):
    # Whether a call's error asks for its allocators' caches: the library's words, or its kernels having found no memory, which only what
    # is free on the device itself serves
    return _GIVE_BACK in err or err.startswith(_KERNELS_SHORT)


def _lend_short(err, start_short):
    # Whether a call's return says it was short of GPU memory: a turn to the CPU for want of nvCOMP's start (startShort),
    # or the sized error, but not one that asks for the give-back (its call is made again at once), nor lost work
    return start_short or (bool(err) and err.startswith(_GPU_ERROR_PREFIX + 'Not enough GPU memory') and
                           _GIVE_BACK not in err and not _work_may_run(err))


def _lend_starve(small, device, again=False):
    # A small kind's calls on device lent from now on (see _lend_starved); again: after a try of the small way that was
    # short, the next one twice as long after it, up to 60 s
    if len(_lend_starved) > 256:
        _lend_starved.clear()
    was = _lend_starved.get((small, device))
    wait = min(60.0, 2 * was[1]) if was is not None and again else was[1] if was is not None else 1.0
    _lend_starved[(small, device)] = [time.monotonic() + wait, wait]
    _lend_tights.pop((small, device), None)
    _lend_small.pop(small, None)


def _lend_in_vain(kind, spent=None, beside=False, needed=0, began=math.inf):
    # Whether a read of that kind is made as with CPPZARR_GPU_LEND=0 at once (_lend_vain). spent: the seconds that one has just spent
    # before it was made so: the next ones are, for 50 times as long, or twice as long as before up to 5 s after another in a row.
    # At most a minute, as the library may have waited for calls that the wrapper doesn't see; 5 s where it was beside other lent calls
    # (beside), whose memory it waited for. Reads in vain at the same moment are one: a read begun (began) before the last one counted was
    # noted doesn't double the pause, and lengthens it only if its own cost asks for more. Once the pause is over, usually one read tries
    # again, and the others go on as before meanwhile
    now, was = time.monotonic(), _lend_vain.get(kind)
    if spent is not None:
        if len(_lend_vain) > 256:
            _lend_vain.clear()
        wait = min(5.0 if beside else 60.0, 50 * spent)
        if was is None:
            _lend_vain[kind] = [now + wait, wait, needed, False, now]
        elif began >= was[4]:
            wait = max(wait, min(5.0, 2 * was[1]))
            _lend_vain[kind] = [now + wait, wait, needed, was[3], now]
        elif wait > was[1]:
            was[0], was[1] = max(was[0], now + wait), wait
        return True
    if was is None:
        return False
    if now < was[0]:
        return True
    was[0] = now + was[1]
    return False


def _lend_vain_over(device, n, mine):
    # A block of n bytes was given back on device, by a call of kind mine: the pauses of other kinds that need no more are over, each once,
    # until it has had a loan of its own: where the next question is in vain too, such blocks are no help to it
    for kind, was in list(_lend_vain.items()):
        if kind != mine and kind[1] == device and was[2] <= n and not was[3]:
            was[0], was[3] = 0.0, True


def _lend_was_tight(small, device):
    # A small call on device, sent no bit, ran one part at a time for want of GPU memory: its kind marked at the second
    # such return in a row (one alone may only have come beside other calls, or grown its buffers)
    if (small, device) in _lend_tights:
        _lend_starve(small, device)
        return
    if len(_lend_tights) > 256:
        _lend_tights.clear()
    _lend_tights[(small, device)] = True


def _loaded(name):
    # The module of that name, with no import where it is loaded: the library's thread that asks an allocator imports nothing (_idle_lend)
    return sys.modules.get(name) or __import__(name)


def _lend_standard_allocator(module):
    # Whether the library's allocator is the one lending knows: PyTorch's native caching allocator, CuPy's MemoryPool
    if module == 'torch':
        if not _lend_torch_native:
            torch = _loaded('torch')
            _lend_torch_native.append(torch.cuda.get_allocator_backend() == 'native')
        return _lend_torch_native[0]
    cupy = _loaded('cupy')
    # (an allocator that is no method, and the class that an object says it has, would be code of the program's)
    f = cupy.cuda.get_allocator()
    return type(f) in (types.MethodType, types.BuiltinMethodType) and issubclass(type(f.__self__), cupy.cuda.MemoryPool)


def _lend_managed(ptr):
    # Whether a block that CuPy's allocator gave is managed memory (a pool on malloc_managed), whose idle bytes are no room on the GPU
    # and which the library cannot tell from the GPU's own, or the driver cannot say. Asked for every block: a program can change its
    # allocator as it runs, and CuPy does not say what a pool takes its memory from
    driver, managed = _lend_driver(), ctypes.c_uint()
    # (CU_POINTER_ATTRIBUTE_IS_MANAGED, 8)
    return driver is None or driver.cuPointerGetAttribute(ctypes.byref(managed), 8, ctypes.c_uint64(ptr)) != 0 or managed.value != 0


def _lend_capturing(module, device):
    # Whether the calling thread's current stream of the library on device is being captured into a CUDA graph (a block
    # would come from the graph's pool, or be refused)
    try:
        return _lend_captures(module, device)
    except Exception:
        return True


def _lend_captures(module, device):
    # _lend_capturing, with the library's error where it cannot say
    if module == 'torch':
        import torch
        return bool(_on_torch(torch, device, torch.cuda.is_current_stream_capturing))
    import cupy
    return _on_cupy(cupy, device, lambda: _cupy_capturing(cupy))


class _CudaStreamHandle:
    # (a stream handle, for CuPy's Stream.from_external)
    __slots__ = ('h',)

    def __init__(self, h):
        self.h = h

    def __cuda_stream__(self):
        return (0, self.h)


def _cupy_external_stream(cupy, h):
    # A new CuPy stream object for handle h. (For a new array not one that is kept, as _lend_cupy_stream's: CuPy's MemoryAsync has a
    # weak reference to the stream and frees on it while the object lives, else on the current stream. An array that outlives the
    # program's stream would be freed on a destroyed handle)
    from_external = getattr(cupy.cuda.Stream, 'from_external', None)
    if from_external is not None:
        return from_external(_CudaStreamHandle(h))
    return cupy.cuda.ExternalStream(h)


def _lend_cupy_stream(cupy, h, device):
    # A CuPy stream for handle h on device, on which CuPy's pool hands out and takes back the block
    if h in (0, 1):
        return cupy.cuda.Stream.null
    if h == 2:
        return cupy.cuda.Stream.ptds
    key = (device, h)
    s = _lend_cupy_streams.get(key)
    if s is None:
        if len(_lend_cupy_streams) > 64:
            _lend_cupy_streams.clear()
        s = _lend_cupy_streams[key] = _cupy_external_stream(cupy, h)
    return s


def _lend_alloc(m, n, device, stream, grant=None):
    # A block of n bytes of allocator m ('torch' or 'cupy') on device, on stream (a handle): (what holds it, its pointer);
    # raises when the allocator refuses. (The wrapper's only requests of an allocator, with _lend_free, _lend_rooms,
    # _lend_cupy_free_all and _lend_capturing: a test puts stand-ins for them)
    # (into a list of the caller's, in one step of C: grant (_Idle's), or the call's (_Lend.take's got). An interrupt that comes
    # while the allocator works is raised as it returns, before a name has the block: PyTorch's, a bare address, would be lost for
    # the life of the process, and CuPy's left to this function's frame, which an exception that the program keeps holds. The
    # caller finds it with _lend_granted)
    got = _lend_thread.__dict__.pop('got', None) if grant is None else grant
    got = [] if got is None else got
    if m == 'torch':
        torch = _loaded('torch')
        raw = getattr(torch._C, '_cuda_cudaCachingAllocator_raw_alloc', None) if _lend_standard_allocator('torch') else None
        if raw is None or not hasattr(torch._C, '_cuda_cudaCachingAllocator_raw_delete'):
            block = []
            try:
                _on_torch(torch, device, lambda: block.extend(map(torch.cuda.caching_allocator_alloc, (n,), (device,), (stream,))))
            except BaseException:
                # (an interrupt on the way back)
                if block:
                    torch.cuda.caching_allocator_delete(block[0])
                raise
            p = int(block[0])
            return p, p
        # (the C function that caching_allocator_alloc calls. The list is what holds the block: _lend_free empties it the same way)
        _on_torch(torch, device, lambda: got.extend(map(raw, (n,), (int(stream),))))
        return got, got[0]
    cupy = _loaded('cupy')
    _cupy_on(cupy, device, _lend_cupy_stream(cupy, stream, device), lambda: got.extend(map(cupy.cuda.alloc, (n,))))
    return got[0], int(got[0].ptr)


def _lend_granted(m, grant):
    # What holds the block that _lend_alloc put into grant, for a caller that an interrupt kept from getting it; None: none there
    return None if not grant else _TorchBlock(grant) if m == 'torch' else grant[0]


def _lend_refusal(e):
    # Whether e, raised while an allocator or the driver was asked for something that can take long (a block, the caches
    # back, the device's free memory), is theirs, a refusal: the call goes on without. Any built-in class but Exception
    # itself and OSError's (a private function that a later PyTorch changed or deprecated falls back too, a warning turned
    # into an error among them), any MemoryError or OutOfMemoryError, or one of PyTorch's or CuPy's. Anything else is the
    # program's own, raised by a signal handler meanwhile (TimeoutError, an OSError, is what an alarm that limits a call's
    # time raises), and goes on to the caller as an interrupt does. (A handler's RuntimeError, or another of these, cannot
    # be told from an allocator's)
    return ((type(e).__module__ == 'builtins' and type(e) is not Exception and not isinstance(e, OSError)) or
            isinstance(e, MemoryError) or type(e).__name__ == 'OutOfMemoryError' or _from_gpu_library(e))


def _lend_total(m, device):
    # The bytes device holds in all, as allocator m's library says (caches_back asks for that much)
    if m == 'torch':
        import torch
        return int(_on_torch(torch, device, lambda: torch.cuda.mem_get_info(device))[1])
    import cupy
    return int(_on_cupy(cupy, device, cupy.cuda.runtime.memGetInfo)[1])


def _lend_free(m, held):
    # A block of _lend_alloc back to allocator m
    if m == 'torch':
        torch = _loaded('torch')
        if type(held) is list and held and not isinstance(held[0], int):
            # (a storage, _Idle.kept_torch's: back as it goes)
            del held[:]
        elif type(held) is list:
            # (out of the list and back in one step of C: never twice, and nothing the second time)
            collections.deque(map(torch._C._cuda_cudaCachingAllocator_raw_delete, map(held.pop, range(len(held)))), 0)
        else:
            torch.cuda.caching_allocator_delete(held)
    else:
        # (now, by its own free(), which does nothing the second time, nor when the object goes, so that whatever still refers to it,
        # an exception that the program keeps, or a list without the GIL, keeps no memory. Memory of another class goes back as
        # held is let go)
        pooled, mem = getattr(sys.modules.get('cupy.cuda.memory'), 'PooledMemory', None), getattr(held, 'mem', None)
        if pooled is not None and isinstance(mem, pooled):
            mem.free()


def _lend_cupy_free_all(device):
    # CuPy's pool (the allocator's, as _lend_rooms asks it) gives the free blocks it caches on device back to the device:
    # its free_all_blocks(), that device current, with the thread's capture mode relaxed as for a request. What a
    # request the pool must refuse does before it refuses, without the two collections of Python's garbage collector it
    # also runs (see _lend_cupy_back); the run once more and caches_back use it in place of such a request. Like a
    # refusal it waits for the GPU work under way in that device's context. CuPy as already imported, never imported
    # here; nothing when it cannot be done
    cupy = sys.modules.get('cupy')
    if cupy is None:
        return
    try:
        pybind11_gpu_relaxed(lambda: _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_all_blocks()))
    except Exception as e:
        if not _lend_refusal(e):
            raise
    finally:
        # (the pool's cache there has changed: its answer is looked for again, see _lend_nothing_cached; and the blocks
        # given back to it are gone, see _lend_cupy_back)
        _lend_nothing_stale(device)
        _lend_cupy_forget(device)


# Whether the allocators a call borrows from cache free GPU memory on its GPU (the sibling library cpp-tiff's design,
# its bit and meaning). device: (the bit, when, the allocators asked) of the wrapper's last answer; see
# _lend_nothing_cached. A fresh process whose GPU had less free than nvCOMP's start needs made every read beyond its
# first twice (the sized error with the give-back words, then the call again lending nothing) and asked its allocators
# for blocks the device could not give: lent reads took 1.12 to 1.64 times as long as with CPPZARR_GPU_LEND=0 at 64 and
# 98 MiB free on a TITAN V
_LEND_NOTHING_CACHED = 4
_lend_nothing = {}


def _lend_torch_cached(torch, device):
    # What PyTorch caches free on device that torch.cuda.empty_cache() would give back: its reserved memory less its
    # active blocks and less its inactive split ones (free parts of segments still in use, which empty_cache() keeps),
    # from one call (memory_reserved() and memory_allocated() each build and sort every statistic; see _lend_rooms).
    # Reserved less allocated alone counts those split parts: a process whose tensors leave part of a segment free
    # (PyTorch's 2 and 20 MiB segments) never says 0 there, though a give-back would free nothing
    st = torch.cuda.memory_stats_as_nested_dict(device)
    g = lambda k: st.get(k, {}).get('all', {}).get('current', 0)
    return max(0, g('reserved_bytes') - g('active_bytes') - g('inactive_split_bytes'))


def _lend_cached(m, device):
    # What allocator m caches free on device, as its library counts it, or None when it cannot say (its library not
    # loaded, or it raised): no driver call, nothing imported. (A test puts a stand-in for it)
    try:
        if m == 'torch':
            torch = sys.modules.get('torch')
            return _lend_torch_cached(torch, device) if torch is not None else None
        cupy = sys.modules.get('cupy')
        if cupy is None:
            return None
        return _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_bytes())
    except Exception:
        return None


def _lend_strict():
    # Whether CPPZARR_GPU_STRICT is on now, read as the library reads it (envOn in gpucommon.h: at each call; a number
    # other than 0, by C's atoi)
    e = os.environ.get('CPPZARR_GPU_STRICT')
    return bool(e) and re.match(r'\s*[+-]?0*[1-9]', e, re.ASCII) is not None


def _lend_nothing_cached(device, chain):
    # The bit that the lend of a small call, or of a lent call that holds no block (_Lend.sent), carries
    # (GpuZarrScratch::nothingCached): 4 when every allocator a call on device (its memory's own) may borrow from (chain:
    # a lent call's, a small call's kind's first; and the device's other lenders) is loaded and says it caches nothing
    # free there now, else 0 (one that cannot say counts as caching). The library then asks the call for no give-back
    # where nvCOMP's start or a setup is short of GPU memory, and treats it there as a call with no scratch. The answer
    # is kept for a second at most (PyTorch's statistics take about 0.1 ms), for calls whose whole chain it covers, is
    # "no" from the moment the wrapper gives a block back to an allocator there (_Lend.give), and is looked for again at
    # the next call after a refusal, a pool's free_all_blocks() or a give-back of the caches there
    # (_lend_nothing_stale), and at once after a call that turned to the CPU for want of nvCOMP's start
    # (_lend_nothing_refresh). A kept 4 may be out of date (the caller's own code freed memory into a cache since), which
    # costs a call the CPU route once, but with CPPZARR_GPU_STRICT on would fail it: there it is not used, and the
    # allocators are asked again (_lend_strict: read only on a kept 4). On a small call: the memory's device, one lookup
    # and one clock read
    e = _lend_nothing.get(device)
    now = time.monotonic()
    if e is not None and now - e[1] < 1.0 and all(m in e[2] for m in chain) and not (e[0] and _lend_strict()):
        return e[0]
    return _lend_nothing_look(device, chain, now)


def _lend_nothing_look(device, chain, now):
    # The answer of _lend_nothing_cached looked for now, and kept
    asked = tuple(chain) + tuple(m for m in (_lend_lenders.get(device) or ()) if m not in chain)
    bit = _LEND_NOTHING_CACHED if all(_lend_cached(m, device) == 0 for m in asked) else 0
    _lend_nothing[device] = (bit, now, asked)
    return bit


def _lend_nothing_stale(device):
    # The allocators' caches on device changed (a refusal emptied one, a pool freed its free blocks, the caches were
    # given back): the next call there looks again rather than going by an answer up to a second old
    _lend_nothing.pop(device, None)


def _lend_nothing_refresh(device, chain):
    # A call on device that did a codec's work on the CPU for want of GPU memory for nvCOMP's start (the binding's fifth
    # value, GpuZarrScratch's startShort): the kept answer dropped and the allocators asked again at once, so that an
    # answer kept from before the caller's own code filled a cache (up to a second) does not keep the next call from
    # being asked for the give-back (a delay of one call; the sibling library cpp-tiff's helper of the same name)
    _lend_nothing.pop(device, None)
    _lend_nothing_cached(device, chain)


def _lend_sizes(n, below=None, least=0):
    # The blocks asked for, in turn, for a call that needs n bytes: n, then least, what one of its parts needs at its
    # planned size as the library reported it (GpuZarrScratch's least; 0: not known, n alone), each rounded up to a MiB;
    # only those less than below, when it is given (a size the allocator just refused). Nothing between and nothing
    # smaller: a block that holds no part as planned makes the call cut its parts to fit it, or make its own buffers
    # from what the block left of the device, where with no block it has all of it (the halves of n down to 16 MiB,
    # asked before: a 256 MiB zstd write, whose smallest part needs 650 MiB on an A100, most of it nvCOMP's own work
    # memory, was lent 612 MiB with 870 to 1228 MiB free, failed, and ran once more)
    sizes = [(int(n) + (1 << 20) - 1) >> 20 << 20]
    m = (int(least) + (1 << 20) - 1) >> 20 << 20
    if 0 < m < sizes[0]:
        sizes.append(m)
    return [s for s in sizes if below is None or s < below]


# ---- Who lends, and the line of lent calls short of GPU memory
# Who lends. A call borrows from the allocator of its memory's library (PyTorch's native caching allocator for a
# tensor, CuPy's MemoryPool for an array). Memory with no allocator the wrapper knows (known only by its
# __cuda_array_interface__, or of a library whose allocator is not the standard one) borrows from the allocators that
# have lent on its GPU in this process, the last first (_lend_lenders); before any has: PyTorch's when torch is loaded,
# its CUDA initialized, its allocator the native one and memory of that GPU reserved by it, else CuPy's when cupy is
# loaded with its standard pool holding memory of that GPU (_lend_bootstrap); else it keeps the library's own buffers,
# as before. Nothing is imported for this: only modules already in sys.modules are asked. So the room lent calls leave
# in an allocator's cache serves every Python call on that GPU. A call's other allocators (the others that have lent on
# its GPU) are asked only by a call that has its turn alone (below). Such memory in a CUDA context of its own gets a
# block the library refuses before it queues anything: the call then runs on the library's own buffers, and so do the
# later ones of that type of object on that GPU (_lend_unlendable).
# The line. The allocators are the only ones that can reach their caches and the blocks other lent calls hold, so a call
# short of GPU memory waits for room here, before it takes a block, not in the library holding one. Per GPU: flying, the
# lent calls under way (with a block, or making their own buffers); queue, the calls that wait, in order of arrival. A
# call whose allocator refuses the block it needs while other lent calls are under way lines up; while any call is lined
# up, new ones line up behind it and take no block. The first in line asks again as the others give their blocks back
# (only when the GPU's free memory and its allocators' caches together hold the block: a request that must be refused
# empties the caller's cache for nothing). Where they hold it only together and neither alone, a small call is lent
# nothing and keeps to the library's own buffers in what is free, one part at a time, the cache left alone: as fast as
# with CPPZARR_GPU_LEND=0 (a 32 MiB zstd read on a TITAN V with 75 MiB free beside 80 cached: 13.2 to 13.4 ms against 14.1 to 15.6). While an allocator has refused a block and given none of as much since
# (_lend_tight), a call that wants as much lines up too, even with no other call in line, so that it asks only when the
# room holds its block (a blind request that must be refused would empty the cache, the block the call before gave
# back among it). Given its block, it leaves the line and runs beside the others. Refused with
# no other lent call under way, it asks its other allocators for the block, then takes the block of one of its parts
# as the library planned it (the library's least, _lend_sizes) if the allocator with the most room gives it, or none
# (never a block that holds no part: lent none, it runs as with CPPZARR_GPU_LEND=0), and keeps its place at the
# head of the line to its end: the calls behind it wait, so that the library's own ladder (smaller parts, its own
# buffers, its turn among the context's calls) has all the room there is. A call that still fails "Not enough GPU
# memory" with no work left running (a small call kept on the slots among them) runs once more: it waits at the head of
# the line until no other lent call is under way, asks each of its allocators for what it needed whole (a refusal gives
# that allocator's cache back to the GPU), and runs with that block or with none, the line held; given none where the
# error named nvCOMP's start (_START_SHORT), it runs lending nothing (lend -1, as CPPZARR_GPU_LEND=0 makes it: where
# only nvCOMP's start lacks room, that codec's work on the CPU). The give-back: a call the library asks, by its sized error and the words _GIVE_BACK (nvCOMP's start in its context short
# of GPU memory: once a part of nvCOMP and context; a setup short of it: once a second and context), to give its
# allocators' caches back is
# made again at once, every time, outside its run once more and never seen by its caller: when no GPU of the process is
# paused after lost work and the give-back was not made before for that GPU and part (a setup: not in the last second
# on that GPU), it first waits at the head of the line until no other lent call is under way and has each allocator of
# its chain empty its cache on that GPU (caches_back: PyTorch's asked for the device's whole memory, which it refuses
# after emptying its cache; CuPy's pool made to free its free blocks), then asks for its block whole (for nvCOMP's start: for none
# where the device then has room for the start and the call's own buffers, which a block would take from the start);
# else it is made
# again with no give-back, and the library does that work on the CPU. Work lost while a call waits: a refusal frees the allocator's cache, and freeing GPU memory waits for the
# work of its CUDA context, the set-aside work of a call whose error says its work may still run among it (for ever,
# if its kernel hangs). So at the head of the line, a call whose GPU is paused asks no allocator for anything, in every
# branch (its own buffers, as a call begun while its GPU is paused); the give-back is made only with no other lent call
# under way (not when the wait runs out beside one), no GPU of the process paused, and no work lost (_lend_kept_gen)
# since it was decided. The sibling library cpp-tiff's lost work counts as this library's: its wrapper's
# _gpu_lost_work, asked (never imported) where the pause is (admit, the head of the line, the give-back's decision and
# its caches_back), and it asks this one's. A known limit: a call outside the line (a small call on the library's slots,
# decided inline, or a call of cpp-tiff's) can lose its work just after that check, while the allocator is
# asked. Every wait has a limit (_lend_wait_seconds:
# never none); a call whose wait runs out goes on as it would have without the line. After a wait, the call's own
# stream and capture checks run again (recheck, from the call's site), and no block is asked of an allocator whose
# current stream is being captured. A call made by code the allocator runs inside one of the wrapper's own requests, on
# that request's thread (nested), is never in the line, waits for nothing in it and leaves the call it was made in its
# place: see _lend_inside. Nothing is added to a call when
# no call is lined up but a dict insert and delete. One line per GPU and process for cpp-zarr's calls: the sibling
# library cpp-tiff's wrapper keeps its own.
_lend_turns = {}
_lend_lenders = {}
_lend_boot = {}
_lend_unlendable = set()
# (device, type of memory, its CUDA context): blocks of another context that the library refused for it, in a row
_lend_misfits = {}
# (device, a part of nvCOMP): the give-backs made for its start there, once a process each; device: when the give-back
# for a setup, or for the library's own kernels, was last begun there (once a second). Keyed by device, while the library asks once per part and CUDA
# context: after a context reset, or for a second context on that device, the library asks again and the wrapper makes
# no give-back: the call made again does that part's work on the CPU or, with CPPZARR_GPU_STRICT=1, where that is an
# error, gives the caches back then (_lent_call's last run)
_lend_gave_back = set()
_lend_setup_gave = {}
_lend_cuda = []
_lend_gpus = []
_lend_gen = itertools.count(1)


# (the longest a call in line waits before it looks again, seconds)
_LEND_LOOK = 0.05


class _LendTurn:
    # One GPU's line. It has no lock: an interrupt (Ctrl-C) can leave any lock held that a thread takes with `with`, on
    # some Pythons a C lock too (3.9 and 3.14 look for signals between the block's end and the lock's release), and every
    # other thread's lent calls would then wait for good. Instead each change is one step of a deque or a dict (append,
    # popleft, remove, an item set or popped), which the GIL makes whole (it is on in every build: the module turns it on
    # in a free-threaded Python too), and what must not be missed is an order of two steps:
    # - a call that joins the line is in the queue before it looks at the calls under way (line_up), and one that goes on
    #   without the line is under way before it looks at the queue (admit): one of the two sees the other;
    # - a change is made before gen changes, and gen before the waiting calls are woken (wake); a call reads gen, then
    #   looks, then puts its waiter in, then reads gen again (wait): it is woken, or sees that gen has changed.
    __slots__ = ('queue', 'flying', 'gen', 'waiters')

    def __init__(self):
        self.queue = collections.deque()
        self.flying = {}
        # (gen: changes with every change the calls in line wait for; no value comes twice)
        self.gen = 0
        # (a lock for each call that waits now, its own, held from the start: released to wake it)
        self.waiters = collections.deque()

    def wake(self):
        # The calls that wait look again, after a change (an interrupt in here costs a call its wake-up: it looks again
        # by itself after _LEND_LOOK)
        self.gen = next(_lend_gen)
        # (those there now: a call that comes meanwhile has read the new gen, or sees that it changed)
        for _ in range(len(self.waiters)):
            try:
                w = self.waiters.popleft()
            except IndexError:
                break
            w.release()

    def first(self):
        # The entry at the head of the line, None when it is empty (in one step: other threads' pruning can empty it
        # between a look at whether it has entries and one at the first)
        try:
            return self.queue[0]
        except IndexError:
            return None

    def wait(self, g, seconds):
        # Until the next change after gen was g, or for seconds
        w = _allocate_lock()
        w.acquire()
        try:
            self.waiters.append(w)
            if self.gen == g:
                w.acquire(True, seconds)
        finally:
            try:
                self.waiters.remove(w)
            except ValueError:
                pass


def _lend_turn(device):
    t = _lend_turns.get(device)
    if t is None:
        t = _lend_turns.setdefault(device, _LendTurn())
    return t


def _lend_forked():
    # (a forked child has none of the parent's calls, and cannot use its CUDA)
    global _idle_gone
    pybind11_gpu_forked()
    # (nor its other threads, which Python goes on counting: see _idle_alone. What is off for the process, _idle_shut, stays off)
    _idle_gone = _thread._count()
    _idle_off.clear()
    _lend_misfits.clear()
    _lend_unlendable.clear()
    del _idle_notes[:]
    _lend_turns.clear()
    _lend_tight.clear()
    _lend_cupy_back.clear()
    _lend_lenders.clear()
    _lend_boot.clear()
    _lend_gave_back.clear()
    _lend_setup_gave.clear()
    _lend_nothing.clear()
    _lend_starved.clear()
    _lend_tights.clear()
    _lend_vain.clear()
    _lend_inside.clear()
    del _lend_kept[:]
    _lend_lost.clear()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_lend_forked)


def _lend_ends():
    # (a daemon thread's read may still be on as Python ends: the library's threads must not ask for the GIL once Python is gone)
    if not pybind11_gpu_ends() and _idle_told:
        _idle_say('cpp-zarr: a thread that lends memory to a GPU read was still waiting for the GIL 5 s after Python began to end')


atexit.register(_lend_ends)
if getattr(threading, '_SHUTTING_DOWN', True) and (threading.current_thread().daemon or threading.current_thread() is threading.main_thread()):
    # (first imported in a function of atexit's: too late for one more to be called, and nobody would wait for the library's threads as Python ends. So no read borrows. While a thread that is no daemon still
    # runs, atexit's functions are yet to come. A Python without that name does not say: W32 in tests/gpu_lender.py tells)
    pybind11_gpu_ends()


class _LendToken:
    __slots__ = ('__weakref__',)


def _lend_me():
    # The calling thread, as its calls note it (owner): a weak reference to a token that only the thread's own storage
    # holds, and so dead once the thread has ended, whatever started it. Not threading's is_alive(): on Python 3.9 to 3.12
    # an interrupt inside it can mark a thread that still runs as ended for good, for its join() too; nor
    # threading.enumerate(), which takes a lock; nor sys._current_frames(), which without the GIL can keep what another
    # thread's functions hold after they have returned (see _lend_free)
    try:
        return _lend_thread.me[1]
    except AttributeError:
        token = _LendToken()
        me = weakref.ref(token)
        _lend_thread.me = (token, me)
        return me


def _lend_prune(t, me):
    # Entries of GPU t's line and calls under way whose call has gone: it has left, its thread has ended or is this
    # call's (a thread makes one call at a time), or its expiry has passed (none with CPPZARR_GPU_TIMEOUT=0: three times
    # its wait in line and its GPU work's limit, and a minute; a call under way longer has returned). Such an entry is
    # left only by an interrupt at the start of leave()'s finally. A live call dropped at its expiry loses only its place
    # in the line: its block stays its own, kept or given by its own finally. (getattr: an entry without these is taken
    # as live)
    # (As Python ends, in a finalizer that its last garbage collection runs, no other thread goes on: every other call is gone)
    now = time.monotonic()
    here = _lend_me()
    ending = sys.is_finalizing()

    def gone(c):
        if c is me:
            return False
        if ending:
            return True
        owner, expires = getattr(c, 'owner', None), getattr(c, 'expires', None)
        return (getattr(c, 'done', False) or (owner is not None and (owner is here or owner() is None))
                or (expires is not None and now > expires))
    # (copy(): list() of a deque raises where another thread changes it meanwhile without the GIL)
    for c in [c for c in t.queue.copy() if gone(c)]:
        try:
            t.queue.remove(c)
        except ValueError:
            pass
    for c in [c for c in list(t.flying) if gone(c)]:
        t.flying.pop(c, None)


def _lend_expiry(kind, nbytes):
    # (when a call that counts from now has surely returned: three times its limits and a minute, its GPU work's limit
    # being CPPZARR_GPU_TIMEOUT or the library's default; None with CPPZARR_GPU_TIMEOUT=0, its GPU work's wait unbounded)
    e = os.environ.get('CPPZARR_GPU_TIMEOUT', '')
    try:
        v = float(e) if e else None
    except ValueError:
        v = None
    if v is not None and v <= 0:
        return None
    own = v if v is not None and v <= 1e9 else 30.0 + nbytes / 50e6
    return time.monotonic() + 3 * (own + _lend_wait_seconds(kind, nbytes)) + 60.0


def _lend_wait_seconds(kind, nbytes):
    # The most a call waits in line: CPPZARR_GPU_TIMEOUT when it is a number above 0, else a read 30 s, a write 30 s
    # and 1 s per 50 MB of its data; never without a limit (CPPZARR_GPU_TIMEOUT=0 leaves only the call's own GPU work
    # without one)
    dflt = 30.0 if kind == 'r' else 30.0 + nbytes / 50e6
    try:
        v = float(os.environ.get('CPPZARR_GPU_TIMEOUT', ''))
    except ValueError:
        return dflt
    return v if 0 < v <= 1e9 else dflt


def _lend_rooms(chain, device):
    # For each allocator of chain, the most GPU memory it could give in one block: the device's free memory and what it
    # caches itself (asked only by calls in line and after a refusal: a driver call); None for one that cannot say
    # (then it is asked)
    rooms, free = {}, None
    for m in chain:
        try:
            if m == 'torch':
                import torch
                if free is None:
                    free = _on_torch(torch, device, lambda: torch.cuda.mem_get_info(device))[0]
                # (the allocator's statistics asked once: memory_reserved and memory_allocated each build and sort all of
                # them; on an A100 the two took 169 us together against 14 us for this; cpp-tiff measured about 227 us
                # each)
                st = torch.cuda.memory_stats_as_nested_dict(device)
                rooms[m] = (free + st.get('reserved_bytes', {}).get('all', {}).get('current', 0) -
                            st.get('allocated_bytes', {}).get('all', {}).get('current', 0))
            else:
                import cupy
                if free is None:
                    free = _on_cupy(cupy, device, cupy.cuda.runtime.memGetInfo)[0]
                rooms[m] = free + _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.free_bytes())
        except Exception as e:
            if not _lend_refusal(e):
                raise
            rooms[m] = None
    return rooms


def _lend_device_free(device):
    # The device's free memory, by CuPy (only asked for CuPy's pool: see _lend_cupy_askable; CuPy as already imported,
    # never imported here); None when it cannot say
    cupy = sys.modules.get('cupy')
    if cupy is None:
        return None
    try:
        return _on_cupy(cupy, device, cupy.cuda.runtime.memGetInfo)[0]
    except Exception as e:
        if not _lend_refusal(e):
            raise
        return None


def _lend_free_memory(chain, device):
    # The device's free memory, by the first library of chain that is loaded and can say (a driver call; nothing
    # imported); None when none can
    for m in chain:
        try:
            if m == 'torch':
                torch = sys.modules.get('torch')
                if torch is not None:
                    return int(_on_torch(torch, device, lambda: torch.cuda.mem_get_info(device))[0])
            else:
                free = _lend_device_free(device)
                if free is not None:
                    return free
        except Exception as e:
            if not _lend_refusal(e):
                raise
    return None


class _CupyBack:
    # What the wrapper gave back to CuPy's pool on one device and stream and has not taken whole again: chunks, their
    # bytes; pieces, the bytes of each block that calls now hold cut from one of them (which one the pool does not say);
    # even: the size of every piece taken since none was out, 0 once two differed. (Lists: an append and a remove are one
    # step each under the GIL)
    __slots__ = ('chunks', 'pieces', 'even')

    def __init__(self):
        self.chunks, self.pieces, self.even = [], [], 0

    def holds(self, n, cached, mine=False):
        # Whether a chunk given back surely holds n bytes more in one piece, the pool caching cached bytes (None: it cannot
        # say, believed); chunks it cannot still have (more bytes than it caches and the pieces out together) are passed
        # over. mine: a piece of n is noted already, for the call that asks. Each piece out spoils one chunk at most, so
        # with more chunks of n and more than pieces one is whole; and k pieces of out bytes in all leave the largest a
        # gap of at least left / (k + 1) of the left bytes of it, or, all of n bytes, one wherever n bytes are left (each
        # then starts at a multiple of n)
        pieces = list(self.pieces)
        k, out = len(pieces), sum(pieces)
        if mine:
            k, out = k - 1, out - n
        fit = [c for c in list(self.chunks) if c >= n and (cached is None or c <= cached + out)]
        if k <= 0 or not fit:
            return bool(fit)
        left = max(fit) - out
        return (left >= n * (k + 1) or (self.even == n and left >= n) or
                (len(fit) > k and (cached is None or cached >= min(fit))))


class _CupyWatch:
    # A request of CuPy's pool watched: asked, whether the pool went to the driver for it, which it does when none of its
    # free chunks on that stream holds it (it empties its cache on that device, of every stream, when the device has no
    # room either, and may still grant the request). A CuPy memory hook of the calling thread's (its hooks are per thread),
    # on for that request alone: another thread's requests do not show, as they would in the pool's own byte counts.
    # Entered and left as a dict entry, so that one an interrupt left behind is replaced by the next
    __slots__ = ('n', 'asked', 'hooks')

    def __init__(self, n):
        self.n, self.asked, self.hooks = n, False, None

    def __enter__(self):
        self.hooks = _lend_cupy_hooks()
        if self.hooks is not None:
            self.hooks['cppzarr'] = self
        return self

    def __exit__(self, *e):
        if self.hooks is not None:
            self.hooks.pop('cppzarr', None)

    def alloc_preprocess(self, mem_size=0, **k):
        self.asked = self.asked or mem_size == self.n

    def _nothing(self, **k):
        pass

    alloc_postprocess = malloc_preprocess = malloc_postprocess = free_preprocess = free_postprocess = _nothing


def _lend_cupy_hooks():
    # The calling thread's CuPy memory hooks (a dict by name); None when they cannot be had
    try:
        return sys.modules['cupy'].cuda.memory_hook.get_memory_hooks()
    except Exception:
        return None


def _lend_cupy_key(device, stream):
    # The key of _lend_cupy_back: the device and the stream as CuPy's pool tells them apart (handle 1, the legacy default
    # stream, is the default one's cache; the per-thread default stream, 2, is each thread's own: known by an object of
    # the thread's, as Python gives a new thread the identifier of one that has ended)
    if stream != 2:
        return (device, 0) if stream in (0, 1) else (device, stream)
    if not hasattr(_lend_thread, 'key'):
        _lend_thread.key = object()
    return (device, 2, _lend_thread.key)


def _lend_cupy_forget(device):
    # What was given back to CuPy's pool on device forgotten, on every stream (its cache there emptied: a refusal, or its
    # free_all_blocks())
    for k in [k for k in list(_lend_cupy_back) if k[0] == device]:
        _lend_cupy_back.pop(k, None)


def _lend_cupy_askable(m, device, n, stream):
    # Whether allocator m may be asked for n bytes on stream on a call's first run or in the line (see _lend_cupy_back):
    # any but CuPy's; CuPy's when a chunk it was given back there on that stream holds them, or the device has n free.
    # (While another thread's request waits, the pool counts the block it is about to give as free: at worst a refusal)
    if m != 'cupy':
        return True
    back = _lend_cupy_back.get(_lend_cupy_key(device, stream))
    if back is not None and back.holds(n, _lend_cached(m, device)):
        return True
    free = _lend_device_free(device)
    return free is None or free >= n


def _lend_cupy_must_refuse(m, device, want, stream):
    # Whether allocator m is CuPy's pool and would refuse want bytes: it may not be asked (_lend_cupy_askable) and its
    # room (_lend_rooms) is less, 0 included (one that cannot say is asked)
    if m != 'cupy' or _lend_cupy_askable(m, device, want, stream):
        return False
    room = _lend_rooms((m,), device)[m]
    return room is not None and room < want


def _lend_refusals(m, device, want):
    # The blocks of no more than want bytes that allocator m refused in the last second, each with the room it had then
    # (_lend_refused: per allocator and device, {bytes: (when, room)}; room 0 when it was not measured)
    d = _lend_refused.get((m, device))
    if not d:
        return ()
    now = time.monotonic()
    return [(n, room) for n, (when, room) in list(d.items()) if n <= want and now - when < 1.0]


def _lend_refused_still(m, device, want, room):
    # Whether allocator m would refuse want bytes again: it refused no more than that in the last second with as much
    # room as it has now (its free device memory and its cache together, which emptying the cache does not change). A
    # cache can hold the bytes in pieces that give no such block, and every refusal empties it: such a request is not
    # made again until a block has come back, or a second has passed (then it is asked again, as without the line)
    return room is not None and any(room <= had + (1 << 20) for _, had in _lend_refusals(m, device, want))


def _lend_driver():
    # The NVIDIA driver's library (libcuda.so.1) for the lookups below, loaded once a process; None when it cannot be
    # (no driver, or a system that names it otherwise), and then not tried again: each ctypes.CDLL that fails leaves a
    # class it made in a reference cycle, garbage for the collector on every call of memory known only by its interface
    if not _lend_cuda:
        try:
            lib = ctypes.CDLL('libcuda.so.1')
        except OSError:
            lib = None
        _lend_cuda.append(lib)
    return _lend_cuda[0]


def _lend_one_gpu():
    # Whether the process sees one GPU (then memory known only by its interface is on device 0, with nothing asked); asked
    # once, of CuPy or PyTorch when loaded, else of the driver
    if not _lend_gpus:
        n = None
        try:
            cupy, torch = sys.modules.get('cupy'), sys.modules.get('torch')
            if cupy is not None:
                n = cupy.cuda.runtime.getDeviceCount()
            elif torch is not None and torch.cuda.is_initialized():
                n = torch.cuda.device_count()
            else:
                lib = _lend_driver()
                count = ctypes.c_int(0)
                if lib is not None and lib.cuDeviceGetCount(ctypes.byref(count)) == 0:
                    n = count.value
        except Exception:
            n = None
        if n is None:
            return False
        _lend_gpus.append(n == 1)
    return _lend_gpus[0]


def _lend_device_of(mem):
    # The device of memory known only by its __cuda_array_interface__, with nothing imported for it: 0 when the process
    # sees one GPU, else asked of CuPy when it is loaded, else of the driver (cuPointerGetAttribute); None when it cannot
    # be found
    try:
        if _lend_one_gpu():
            return 0
        ptr = int(mem.__cuda_array_interface__['data'][0])
        cupy = sys.modules.get('cupy')
        if cupy is not None:
            return int(cupy.cuda.runtime.pointerGetAttributes(ptr).device)
        lib = _lend_driver()
        if lib is None:
            return None
        ordinal = ctypes.c_int(-1)
        # (CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, 9)
        if lib.cuPointerGetAttribute(ctypes.byref(ordinal), 9, ctypes.c_uint64(ptr)) != 0 or ordinal.value < 0:
            return None
        return ordinal.value
    except Exception:
        return None


def _lend_context_of(mem):
    # The CUDA context that GPU memory mem lies in (its address), 0 where it cannot be found
    try:
        ptr = mem.data_ptr() if type(mem).__module__.split('.')[0] == 'torch' else mem.__cuda_array_interface__['data'][0]
        driver, context = _lend_driver(), ctypes.c_void_p()
        # (CU_POINTER_ATTRIBUTE_CONTEXT, 1)
        if driver is None or not ptr or driver.cuPointerGetAttribute(ctypes.byref(context), 1, ctypes.c_uint64(ptr)):
            return 0
        return context.value or 0
    except Exception:
        return 0


def _lend_in(context, f, *args):
    # f(*args), with the CUDA context of the call's memory current (0: not known), then the thread's own again: an allocator takes new
    # memory in the current one, and the library refuses a block of another context than its memory's
    before = _driver_context()[0]
    if not context or context == before:
        return f(*args)
    try:
        try:
            _context_back(0, context, [])
            return f(*args)
        finally:
            _context_back(0, before, [])
    finally:
        # (twice: see _cupy_on)
        _context_back(0, before, [])


def _lend_apart(context, device):
    # Whether nothing may be lent for memory in CUDA context (0: not named, as PyTorch's expandable segments: the primary one's) on device:
    # unless it lies in the device's primary context, and the thread's current one is that, none, or another device's. An allocator has a
    # block free again as soon as the program frees it, whatever its kernels still do with it: work that comes behind them on
    # their stream may use it, and the default stream is the current context's. The library waits for the one of the memory's
    # context: with two on a device, kernels queued on the other's could still use the block. (Another device: PyTorch and CuPy make this
    # one's primary context current for work here.) Asked on the calling thread: a new one has no context
    primary, (now, on) = _primary_context(device), _driver_context()
    return (context or primary) != primary or now not in (0, primary) and on == device


def _lend_stream_captured(h, device):
    # Whether stream h (a handle; 0 the legacy default stream) on device is being captured into a CUDA graph by any
    # thread, or cannot be used beside a capture (the legacy default stream beside a blocking stream's), or cannot be
    # asked: then no block is asked for on it. Asked of CuPy's runtime when CuPy is loaded, else of PyTorch, without
    # changing either's current stream; neither loaded: no allocator could lend
    try:
        cupy = sys.modules.get('cupy')
        query = getattr(cupy.cuda.runtime, 'streamIsCapturing', None) if cupy is not None else None
        if query is not None:
            return _on_cupy(cupy, device, lambda: query(h)) != 0
        torch = sys.modules.get('torch')
        if torch is not None:
            ask = getattr(torch.cuda, 'is_current_stream_capturing', None)
            if ask is None:
                return False
            return bool(_on_torch(torch, device, ask, lambda: _torch_stream(h, device)))
        return False
    except Exception:
        return True


def _lend_device(mem):
    # The device of any GPU memory of a call (None when it cannot be found)
    try:
        module = type(mem).__module__.split('.')[0]
        if module == 'torch':
            return mem.device.index
        if module == 'cupy':
            return mem.device.id
    except Exception:
        return None
    return _lend_device_of(mem)


def _lend_bootstrap(device):
    # The allocators that memory of no known allocator borrows from on device before any has lent there (see above),
    # PyTorch's first; () when the process uses neither there. Looked for at most once a second while there is none.
    now = time.monotonic()
    when, found = _lend_boot.get(device, (-10.0, ()))
    if now - when < 1.0:
        return found
    found = []
    torch = sys.modules.get('torch')
    try:
        if (torch is not None and torch.cuda.is_initialized() and _lend_standard_allocator('torch') and
                torch.cuda.memory_reserved(device) > 0):
            found.append('torch')
    except Exception:
        pass
    cupy = sys.modules.get('cupy')
    try:
        if cupy is not None and _lend_standard_allocator('cupy'):
            if _on_cupy(cupy, device, lambda: cupy.cuda.get_allocator().__self__.total_bytes()) > 0:
                found.append('cupy')
    except Exception:
        pass
    found = tuple(found)
    _lend_boot[device] = (now, found)
    return found


def _lend_learn(key, needed, small=None, least=0):
    # What a call of hint key needed, for the next calls of its kind: the most of the last 8 to 16, and the same of its
    # least (the smallest block worth lending it). small: the call's entry in _lend_small, dropped once its kind needs
    # _LEND_MIN or more
    if key is None or not needed:
        return
    hint = _lend_hints.get(key)
    if hint is None:
        hint = _lend_hints[key] = [0, 0, 0, 0, 0]
    hint[0] += 1
    if hint[0] % 8 == 0:
        hint[2], hint[1] = hint[1], 0
        hint[4], hint[3] = hint[3], 0
    hint[1] = max(hint[1], int(needed))
    hint[3] = max(hint[3], int(least or 0))
    if small is not None and max(hint[1], hint[2]) >= _LEND_MIN:
        _lend_small.pop(small, None)


def _lend_drop_old(refused, now):
    # An allocator's refusals of a second ago or more, forgotten (on its own, not in _Lend.take's try: see _lend_release)
    for n in [n for n, (when, _) in list(refused.items()) if now - when >= 1.0]:
        refused.pop(n, None)


class _Lend:
    # GPU memory lent to one library call (see above): mode -1 none (no GpuZarrScratch), 0 lent (keep false; ptr and
    # bytes the block, 0 for none), 1 keep (a small call: its buffers kept in the library's slots). asked: the blocks
    # asked for and whether the allocator gave them (for the call's error, see note); refusals: how many it refused.
    # own: the allocator of the memory's library (None: none the wrapper knows); chain: the allocators it may borrow
    # from, its first first; frm: the one take asks; by: the one that gave its block. want: the block a lent call asks
    # for (0: none, a first call of its kind); turn, queued: its GPU's line, and whether it is in it; waited: whether it
    # has waited in line (a capture may have begun since the wrapper's checks: recheck runs them again); small: its key
    # in _lend_small; give_back: its run once more first makes its allocators give their caches back (caches_back): the
    # generation of losses (_lend_kept_gen) when that was decided, None for none. kind_key: its kind's key in _lend_small
    # and its device, as in _lend_starved; trying: its kind marked there, it tries the small way again; wanted: a block is
    # asked for it (not for a first call of its kind); lent_as: the lend its last library call was sent. start_need: what
    # its last error made with no block said nvCOMP's start and its smallest part need together (0: not known); for_start: the
    # give-back is for that start; unblocked: it asked for no block after it, to leave the start its room. nested: the call
    # was made inside one of the wrapper's own requests of an allocator on its thread (_lend_inside): mode 5, the library's
    # own buffers (keep) and nothingCached, so that the library asks it for no give-back, which it cannot make (the
    # library's one ask for nvCOMP's start would be spent for the process): as with CPPZARR_GPU_LEND=0, but that what it
    # needed is reported, and learnt; with CPPZARR_GPU_STRICT=1 it too fails where nvCOMP's start lacks room. cut: its
    # block is a piece of a chunk CuPy's pool was given back ((that _CupyBack, its bytes), noted there until it is back).
    # more, late: how many times it was run once more, and whether a wait before one ran out beside other calls (note).
    # apart: a CUDA context of the program's own is its memory's, or the current one: it is lent nothing (see _lend_apart)
    __slots__ = ('mode', 'ptr', 'bytes', 'held', 'device', 'stream', 'key', 'asked', 'refusals', 'want', 'least', 'turn', 'queued',
                 'seconds', 'check_capture', 'recheck', 'own', 'chain', 'frm', 'by', 'waited', 'room', 'small', 'nbytes',
                 'owner', 'keeps', 'got', 'expires', 'done', 'give_back', 'failed', 'kind_key', 'lent_as', 'start_need', 'for_start', 'unblocked',
                 'nested', 'trying', 'wanted', 'cut', 'more', 'late', 'context', 'apart')

    def __init__(self, mem, kind, nbytes, stream, check_capture=False, recheck=None, small=None, codec=None, nested=False):
        # (small: the call's key in _lend_small, as its caller made it; CPPZARR_GPU_LEND=0 is the caller's to look at.
        # codec: a write's (cname), in its hint's key: a part's need depends on it, nvCOMP's zstd compressor alone
        # wanting about 630 MiB beside any part, so that an lz4 write's least would hold no part of a zstd write)
        self.mode, self.ptr, self.bytes, self.held, self.key, self.device, self.small = -1, 0, 0, None, None, None, None
        self.give_back, self.failed, self.nested, self.trying, self.wanted = None, None, nested, False, False
        self.kind_key, self.lent_as, self.start_need, self.for_start, self.unblocked = None, -1, 0, False, False
        self.asked, self.refusals, self.nbytes, self.stream, self.context = [], 0, nbytes, 0, 0
        self.cut, self.more, self.late, self.apart = None, 0, False, False
        self.want, self.least, self.turn, self.queued, self.seconds = 0, 0, None, False, None
        self.check_capture, self.recheck = check_capture, recheck
        self.own, self.chain, self.frm, self.by, self.waited, self.room = None, (), None, None, False, 0
        # (owner, its thread (_lend_me), and expires: for _lend_prune; done: the call has left; keeps: see give())
        self.owner, self.expires, self.done, self.keeps, self.got = _lend_me(), None, False, None, None
        module = type(mem).__module__.split('.')[0]
        own = device = None
        try:
            if module == 'torch':
                device = mem.device.index
                own = module if _lend_standard_allocator(module) else None
            elif module == 'cupy':
                device = mem.device.id
                own = module if _lend_standard_allocator(module) else None
            if own is None:
                if not _lend_lenders and 'torch' not in sys.modules and 'cupy' not in sys.modules:
                    return
                if device is None:
                    device = _lend_device_of(mem)
            # (memory of a type for which the library refused a block on that GPU: see _lend_refused_scratch)
            if (device is None or (device, type(mem)) in _lend_unlendable or
                    _lend_misfits and _lend_misfits.get((device, type(mem), _lend_context_of(mem)), 0) > 1):
                return
        except Exception:
            return
        lenders = _lend_lenders.get(device)
        if own is not None:
            chain = (own,) if not lenders or lenders == (own,) else (own,) + tuple(m for m in lenders if m != own)
        else:
            # (a nested call asks no allocator what it holds: with no lender yet, it lends nothing, -1)
            chain = lenders or (() if nested else _lend_bootstrap(device))
            if not chain:
                return
        # (handle 1, the legacy default stream as __cuda_array_interface__ names it, is the default stream's cache: 0)
        self.own, self.chain, self.frm, self.device = own, chain, chain[0], device
        self.stream = 0 if stream == 1 else stream
        bits = max(int(nbytes), 1).bit_length()
        self.key = (kind, chain[0], device, bits) + ((codec,) if codec else ())
        if nested:
            self.mode = self.lent_as = 1 | _LEND_NOTHING_CACHED
            return
        self.context = _lend_context_of(mem)
        self.apart = _lend_apart(self.context, device)
        hint = _lend_hints.get(self.key)
        want = max(hint[1], hint[2]) if hint else 0
        if small is None:
            small = (kind, type(mem), bits) + ((codec,) if codec else ())
        self.kind_key = (small, device)
        mark = _lend_starved.get(self.kind_key) if _lend_starved else None
        starved = mark is not None
        if starved and hint is not None and want < _LEND_MIN:
            now = time.monotonic()
            if now >= mark[0]:
                # (this call tries the small way; the others are lent meanwhile)
                mark[0] = now + mark[1]
                starved, self.trying = False, True
        if hint is not None and want < _LEND_MIN and not starved:
            self.mode = 1
            # (the next such call decided by one lookup, inline: _read_gpu, write_zarr)
            self.small = small
            if len(_lend_small) > 256:
                _lend_small.clear()
            _lend_small[self.small] = self.key
            return
        if self.apart:
            # (as a call that no allocator could lend to)
            self.key, self.device, self.chain, self.frm = None, None, (), None
            return
        self.mode = 0
        self.want = (want + (1 << 20) - 1) >> 20 << 20
        self.wanted = self.want > 0
        # (the smallest block worth lending it: see _lend_sizes)
        self.least = max(hint[3], hint[4]) if hint else 0
        if starved and self.want:
            # (what it needs and no more, but 2 MiB at least: PyTorch keeps blocks of up to 1 MiB in a pool of their own)
            self.want = max(self.want, 2 << 20)

    def capturing(self, m):
        # Whether no block may be asked of allocator m: the call's own stream (the stream given, the one an interface
        # names, or out's library's current one) is being captured, by any thread (an allocator gives a block on a
        # stream being captured from that capture's private pool); or the calling thread's current stream of that
        # library is, looked for when that stream is not known to be the call's own, checked by the wrapper before: an
        # allocator that is not the memory's own, a read given stream=, and after a wait in line (a capture may have
        # begun meanwhile)
        if _lend_stream_captured(self.stream, self.device):
            return True
        return (m != self.own or self.check_capture or self.waited) and _lend_capturing(m, self.device)

    def checked(self):
        # After a wait in line, before a block is asked for: the call's own stream and capture checks run again, so that a
        # capture begun meanwhile gives the error the call would have had without the wait (GpuError, nothing queued)
        if self.waited and self.recheck is not None:
            self.recheck()

    def admit(self):
        # A lent call's block, and its place among the lent calls on its GPU (see "the line", above); none while its GPU
        # is paused, here or in cpp-tiff (_lend_paused; ours asked of the library first, _lend_still_paused: on clear it goes on)
        if _lend_still_paused(self.device):
            return
        t = self.turn = _lend_turn(self.device)
        self.expires = _lend_expiry(self.key[0] if self.key else 'r', self.nbytes)
        want = self.want
        # (behind the calls in line, if any. If none: under way first, then the line looked at once more, while line_up
        # joins the line first and then looks at the calls under way: so that a call first in line, which goes by the
        # calls under way (alone, it takes its part's block or none), never misses one that found the line empty and is
        # about to ask for its block. Without it such a call could be given its block beside one lent nothing, which then
        # lacked that memory and ran once more. A call that finds the line no longer empty then is not under way after
        # all; the first in line may have seen it, and looks again at once)
        queued = bool(t.queue)
        if not queued:
            t.flying[self] = None
            if t.queue:
                queued = True
                t.flying.pop(self, None)
                t.wake()
        if queued:
            self.line_up(want)
            return
        try:
            if want and self.capturing(self.frm):
                want = 0
            if not want:
                return
            # (for a second after a refusal, the allocator is not asked for as much again at once: it emptied its cache
            # before it refused, and would again; the call lines up, where it asks only when there is more room than then)
            refused = _lend_refusals(self.frm, self.device, want)
            # (nor while the allocator has refused as much and given no such block since, _lend_tight: the call lines up,
            # where it asks only when the allocator's room holds the block, and else takes its part's block or none with
            # nothing refused)
            tight = _lend_tight.get((self.frm, self.device)) if not refused else None
            ok = (not refused and not (tight is not None and want >= tight) and
                  _lend_cupy_askable(self.frm, self.device, want, self.stream) and self.take(want))
        except BaseException:
            # (no longer under way: a call first in line does not wait for it)
            t.flying.pop(self, None)
            if t.queue:
                t.wake()
            raise
        if not ok and self.mode == 0:
            # (no longer under way, and in line: the head of the line looks again, as it may have waited for this call;
            # a refusal also gave the allocator's cache back to the device)
            t.flying.pop(self, None)
            if t.queue:
                t.wake()
            self.line_up(want, below=min(n for n, _ in refused) if refused else None)

    def take_from(self, m, n, room=0):
        # A block of n bytes of allocator m (not while its current stream is being captured); room: the room m had just
        # before, noted with a refusal
        if self.capturing(m):
            return False
        self.frm, self.room = m, room or 0
        try:
            return self.take(n)
        finally:
            self.frm, self.room = self.chain[0], 0

    def line_up(self, want, whole=False, below=None):
        # In line for GPU memory (see "the line", above). below: the ladder's blocks are smaller than this; whole: the run
        # once more after "Not enough GPU memory"
        t = self.turn
        if self.seconds is None:
            self.seconds = _lend_wait_seconds(self.key[0] if self.key else 'r', self.nbytes)
        start = time.monotonic()
        deadline = start + self.seconds
        # (its expiry counted from this wait: a call that waits again after a long first run is not taken for gone)
        self.expires = _lend_expiry(self.key[0] if self.key else 'r', self.nbytes)
        if not self.queued:
            # (before the calls under way are looked at: see admit)
            t.queue.append(self)
            self.queued = True
        first = self.chain[0]
        late = False
        while True:
            g = t.gen
            late = time.monotonic() >= deadline
            _lend_prune(t, self)
            if self.queued and self not in t.queue:
                # (dropped from the line while it waited, by another call's pruning (a call of its own thread made
                # meanwhile, from a finalizer or an out-of-memory observer, takes it for gone): back in line, at its end)
                t.queue.append(self)
            if late or t.first() is self:
                others = len(t.flying)
                self.checked()
                if want and _lend_still_paused(self.device):
                    # (work lost on its GPU while it waited, here or in cpp-tiff: nothing asked of an allocator, whose
                    # refusal would wait for that work; its own buffers, as a call begun while the GPU is paused)
                    want = 0
                if want and not whole and self.capturing(first):
                    # (no block may be asked for: as a first call of its kind)
                    want = 0
                if whole:
                    if not others or late:
                        self.late = self.late or bool(others)
                        gave, failed, self.give_back, self.failed = self.give_back, self.failed, None, None
                        if gave is not None and not others and _lend_kept_gen[0] == gave:
                            _lend_clear_ours()
                        if gave is not None and not others and not _lend_any_paused() and _lend_kept_gen[0] == gave and (
                                failed is None or _lend_setup_gave.get(self.device, failed - 1.0) <= failed - 1.0):
                            # (the library asked for the caches back, for nvCOMP's start or a setup: given back first, when
                            # no other lent call is under way and no work was lost since the give-back was decided. For a
                            # setup or the library's kernels (failed: when the call found no memory for them) only if none
                            # was begun since then or in the second before: looked at and noted here, where the calls that
                            # failed with it wait in line, so that one of them gives the caches back, whichever is first,
                            # and none runs once more before that but one whose wait ran out)
                            began = time.monotonic()
                            self.caches_back()
                            if failed is not None:
                                _lend_setup_gave[self.device] = began
                            if want and self.for_start:
                                # (nvCOMP's start takes its memory from the device, beside any block: no block now where
                                # the device has room for the start and the call's smallest part (start_need), which the
                                # library then makes itself, once: a block of all the call needs, taken again here, left
                                # the start short for good (a TITAN V: 163 MiB free after the give-back, a block of 152
                                # taken, 56 needed). Without that room, the block as before: the start stays short, and
                                # the codec's work goes to the CPU. Not known: no block, see _lend_give_back)
                                free = _lend_free_memory(self.chain, self.device)
                                if free is None or free >= self.start_need:
                                    want, self.unblocked = 0, True
                        # (what it needed, asked of each of its allocators: a refusal gives that one's cache back. Not
                        # CuPy's pool where it must refuse: the CuPy rule says so (_lend_cupy_askable: the device has
                        # less free and no chunk that holds as much came back to it) and its room, the device's free memory and
                        # the pool's free blocks (_lend_rooms), is less than that too (a pool that caches more may give
                        # it, from its own blocks; one that cannot say is asked). Its free blocks on that GPU are then
                        # given back without a request (_lend_cupy_free_all), which would run the collector twice before
                        # it refused (22 to 40 ms on a TITAN V), and the call goes on as after a refusal, with nothing
                        # noted)
                        if want:
                            for m in self.chain:
                                if _lend_cupy_must_refuse(m, self.device, want, self.stream):
                                    if not self.capturing(m):
                                        self.free_all()
                                    continue
                                if self.take_from(m, want) or self.mode < 0:
                                    break
                        break
                elif not want:
                    # (a first call of its kind: its own buffers, in its turn)
                    self.unqueue()
                    break
                else:
                    # (each of its allocators asked for the block whole, its own first, when the GPU's free memory and
                    # that allocator's cache together hold it and it has more room than a refusal of the last second
                    # left it: see _lend_refused_still)
                    rooms = _lend_rooms(self.chain, self.device)
                    given = False
                    for m in self.chain:
                        if ((rooms[m] is not None and (rooms[m] < want or _lend_refused_still(m, self.device, want, rooms[m])))
                                or not _lend_cupy_askable(m, self.device, want, self.stream)):
                            continue
                        # (or managed memory: the call goes on, lent nothing)
                        if self.take_from(m, want, rooms[m]) or self.mode < 0:
                            given = True
                            break
                        rooms = _lend_rooms(self.chain, self.device)
                    if given:
                        # (its block whole: under way, then the next in line has its turn at once)
                        self.unqueue()
                        break
                    if not others or late:
                        # (alone: its part's block (_lend_sizes), of the allocator with the most room, or none; the
                        # line held to its end)
                        m = max(self.chain, key=lambda k: rooms[k] if rooms[k] is not None else 1 << 62)
                        room = rooms[m]
                        sizes = [n for n in _lend_sizes(want, want if below is None else below, self.least)
                                 if (room is None or n <= room) and _lend_cupy_askable(m, self.device, n, self.stream)]
                        if sizes and not self.capturing(m):
                            self.frm, self.room = m, room or 0
                            try:
                                for n in sizes:
                                    if self.take(n) or self.mode < 0:
                                        break
                            finally:
                                self.frm, self.room = first, 0
                        break
            self.waited = True
            t.wait(g, min(_LEND_LOOK, max(0.001, deadline - time.monotonic())))
        if self.queued and t.first() is not self:
            # (out of time: on without its turn)
            self.unqueue()
        if self.waited and os.environ.get('CPPZARR_GPU_PROFILE', '') not in ('', '0'):
            sys.stderr.write(f"cppzarr GPU {'read' if not self.key or self.key[0] == 'r' else 'write'}: waited "
                             f"{time.monotonic() - start:.3f} s in line for GPU memory (other calls lent GPU memory under way"
                             f"{', its limit reached' if late else ''}), then lent {self.bytes >> 20} MiB\n")
        t.flying[self] = None

    def unqueue(self):
        # Out of the line (its turn passed on), and under way before that: the next in line does not miss it
        t = self.turn
        if not self.queued:
            return
        t.flying[self] = None
        self.queued = False
        try:
            t.queue.remove(self)
        except ValueError:
            pass
        if t.queue:
            t.wake()

    def leave(self):
        # The call's end: no longer under way, and out of the line (both before anything that can call into Python)
        t = self.turn
        if t is None:
            return
        # (each removal in a finally of the one before, so that an interrupt in one still lets the next run; an
        # interrupt at the very start of a finally can still leave an entry behind, as can one raised as this function is
        # entered: _lent_end then runs this again (after a whole run it changes nothing, and wakes only calls
        # that wait). An entry left all the same, by a second interrupt there, has done set before, and is dropped by
        # the next call that lines up (_lend_prune), not by one that finds the line empty)
        try:
            was, self.queued = self.queued, False
            if was:
                try:
                    t.queue.remove(self)
                except ValueError:
                    pass
        finally:
            try:
                t.flying.pop(self, None)
            finally:
                self.done = True
                if t.queue:
                    t.wake()

    def again(self, needed, give_back=None, for_start=False, failed=None):
        # After "Not enough GPU memory" with no work left running: the call's block given back, its turn waited for at
        # the head of the line until no other lent call is under way, then what it needed asked for whole of each of
        # its allocators (a refusal gives that allocator's cache back to the GPU, where the library's own buffers can
        # use it; CuPy's pool, where it must refuse, gives its free blocks back unasked: see line_up); it runs once more
        # with that block or with none, the line held to its end (given none after an error that named nvCOMP's start, _lent_call runs it lending nothing, lend -1, as CPPZARR_GPU_LEND=0 does). give_back (the generation of losses when the give-back was
        # decided): before that, at the head of the line, each allocator gives its cache on that GPU back to the device
        # (caches_back), unless work was lost meanwhile (see "the line", above); failed: it is for a setup or the library's
        # kernels, which found no memory then (time.monotonic()): not where one was begun since, or in the second before;
        # for_start: it is for nvCOMP's start, and no block is then asked for where the device has room for the start and the call's own buffers (see line_up)
        self.give()
        if self.apart:
            # (a small call kept on the slots: it runs once more as with CPPZARR_GPU_LEND=0)
            self.mode = -1
            return
        self.for_start, self.unblocked = for_start, False
        self.mode, self.asked, self.give_back, self.failed = 0, [], give_back, failed
        self.more += 1
        t = self.turn
        if t is None:
            t = self.turn = _lend_turn(self.device)
        t.flying.pop(self, None)
        if t.queue:
            t.wake()
        # (needed None: the library's kernels found no memory, which a block would take from them: none asked for)
        self.wanted = needed is not None and self.device not in _lend_lost
        self.line_up((max(int(needed), 1) + (1 << 20) - 1) >> 20 << 20 if self.wanted else 0, whole=True)

    def caches_back(self):
        # Each allocator the call borrows from gives what it caches on that GPU back to the device, where nvCOMP's start
        # (or a setup) finds it: PyTorch's asked once for as much as the device holds in all, which it must refuse,
        # emptying its cache first (one more out-of-memory event, num_ooms); CuPy's pool made to free its free blocks
        # there (_lend_cupy_free_all), which a request it must refuse would do too, besides two collections of Python's
        # garbage collector. Either frees that GPU's cache alone and waits for no other GPU's work (measured on A100s
        # and TITAN Vs). Not through take: nothing is noted in _lend_refused, so the block asked for next is not held
        # back
        for m in self.chain:
            if self.capturing(m):
                continue
            if m == 'cupy':
                self.free_all()
                continue
            me = _get_ident()
            was = _lend_inside.get(me, 0)
            got = []
            try:
                _lend_inside[me] = was + 1
                try:
                    _lend_thread.got = got
                    held, _ = pybind11_gpu_relaxed(lambda: _lend_alloc(m, _lend_total(m, self.device), self.device, self.stream))
                except Exception as e:
                    if not _lend_refusal(e):
                        raise
                    continue
                # (given after all: handed back at once)
                _lend_free(m, held)
                held = None
            finally:
                try:
                    if got:
                        # (an interrupt before it was)
                        _lend_free(m, _lend_granted(m, got))
                finally:
                    if was:
                        _lend_inside[me] = was
                    else:
                        _lend_inside.pop(me, None)
        # (the caches there emptied: see _lend_nothing_cached)
        _lend_nothing_stale(self.device)

    def free_all(self):
        # _lend_cupy_free_all on the call's GPU, its thread marked as inside a request (_lend_inside)
        me = _get_ident()
        was = _lend_inside.get(me, 0)
        try:
            _lend_inside[me] = was + 1
            _lend_cupy_free_all(self.device)
        finally:
            if was:
                _lend_inside[me] = was
            else:
                _lend_inside.pop(me, None)

    def take_any(self, sizes):
        # The first block of sizes the allocator gives, on the call's stream; False when it gives none
        if sizes and self.capturing(self.frm):
            return False
        for n in sizes:
            if self.take(n):
                return True
        return False

    def take(self, n):
        # A block of n bytes of the allocator frm, on the call's stream; False when it has none to give (a refusal:
        # noted, so that for a second it is not asked for as much again at once), or only managed memory
        # (the block given back, and the call lent nothing from then on: mode -1)
        return pybind11_gpu_relaxed(lambda: self._take(n))

    def _take(self, n):
        m = self.frm
        if _idle_shut and (m, self.device) in _idle_shut:
            return False
        me = _get_ident()
        was = _lend_inside.get(me, 0)
        back, whole = None, False
        try:
            _lend_inside[me] = was + 1
            if m == 'cupy':
                # (a chunk of exactly n bytes taken whole, when no piece of any is out; else a piece of one, noted before
                # it is asked for, so that two threads never count on the same room: the later one looks again, and is
                # given none when the other's piece leaves it none and the device has no n free. The run once more, alone,
                # asks all the same: line_up decided it)
                back = _lend_cupy_back.get(_lend_cupy_key(self.device, self.stream))
                if back is not None:
                    try:
                        if not back.pieces:
                            back.chunks.remove(n)
                            whole = True
                    except ValueError:
                        pass
                    if not whole:
                        self.cut = (back, n)
                        back.pieces.append(n)
                        back.even = n if len(back.pieces) == 1 or back.even == n else 0
                        if not back.holds(n, _lend_cached(m, self.device), mine=True):
                            self.uncut()
                            if back.pieces or not self.more:
                                free = _lend_device_free(self.device)
                                if free is not None and free < n:
                                    return False
            # (first: an interrupt once the block has come leaves give() what it needs; self.held: whether there is one;
            # got: the list it comes in, see _lend_alloc)
            self.bytes, self.by = n, m
            self.got = _lend_thread.got = []
            if whole or self.cut is not None:
                # (allowed by what was given back: a pool that goes to the driver for it no longer holds such a chunk (the
                # program's own arrays took of it, while other chunks made up the free bytes), and may have emptied its
                # cache: all that was counted there forgotten, so that this costs the cache once, and the block, no piece
                # of any, counted as a chunk of its own when it is given back)
                with _CupyWatch(n) as watch:
                    self.held, self.ptr = _lend_in(self.context, _lend_alloc, m, n, self.device, self.stream)
                if watch.asked:
                    _lend_cupy_forget(self.device)
                    _lend_nothing_stale(self.device)
            else:
                self.held, self.ptr = _lend_in(self.context, _lend_alloc, m, n, self.device, self.stream)
            if m == 'cupy' and _lend_managed(self.ptr):
                self.give()
                self.mode, self.key = -1, None
                return False
            self.asked.append((n, True))
            tight = _lend_tight.get((m, self.device))
            if tight is not None and n >= tight:
                _lend_tight.pop((m, self.device), None)
            lenders = _lend_lenders.get(self.device)
            if lenders is None or lenders[0] != m:
                _lend_lenders[self.device] = (m,) + tuple(x for x in (lenders or ()) if x != m)
            return True
        except Exception as e:
            if self.held is not None or self.got or not _lend_refusal(e):
                # (no refusal: a signal handler's of the program, also once the block had come; give() has what there is,
                # and counts the chunk again then. With no block the pool still holds the chunk taken whole, or has it back)
                if whole and self.held is None and not self.got:
                    back.chunks.append(n)
                raise
            if _idle_ours(e):
                _idle_shut_off(m, self.device, f'{type(e).__name__}: {e}')
            self.ptr, self.bytes, self.held, self.by = 0, 0, None, None
            self.uncut()
            if whole:
                back.chunks.append(n)
            self.asked.append((n, False))
            if 'out of memory' in str(e).lower() or type(e).__name__ == 'OutOfMemoryError':
                # (noted with the room it had when a call in line asked: see _lend_refused_still)
                d = _lend_refused.get((m, self.device))
                if d is None:
                    d = _lend_refused.setdefault((m, self.device), {})
                now = time.monotonic()
                _lend_drop_old(d, now)
                d[n] = (now, self.room)
                self.refusals += 1
                # (the refusal emptied that allocator's cache there: see _lend_nothing_cached)
                _lend_nothing_stale(self.device)
                if m == 'cupy':
                    _lend_cupy_forget(self.device)
                _lend_tight[(m, self.device)] = min(n, _lend_tight.get((m, self.device), n))
            return False
        finally:
            # (an interrupt just before this: _lent_over takes the mark out)
            if was:
                _lend_inside[me] = was
            else:
                _lend_inside.pop(me, None)

    def uncut(self):
        # The piece noted for the call's block (cut) no longer out; whether there was one, and what it was cut from still
        # counts (not forgotten since: _lend_cupy_forget)
        cut, self.cut = self.cut, None
        if cut is None:
            return False
        try:
            cut[0].pieces.remove(cut[1])
        except ValueError:
            pass
        return _lend_cupy_back.get(_lend_cupy_key(self.device, self.stream)) is cut[0]

    def note(self):
        # What the wrapper asked the allocators for in its run of the call once more, for the call's error
        refused = [n >> 20 for n, ok in self.asked if not ok]
        given = [n >> 20 for n, ok in self.asked if ok]
        t = f"; the Python wrapper ran it {'once' if self.more == 1 else f'{self.more} times'} more in its turn, having waited in line "
        t += ('up to its time limit, other calls lent GPU memory still under way on that GPU' if self.late else
              'until no other call lent GPU memory was under way on that GPU')
        if refused:
            who = ' and '.join("PyTorch's" if m == 'torch' else "CuPy's" for m in self.chain)
            t += f", {who} allocator having refused {', '.join(map(str, refused))} MiB (it frees what it caches before it refuses)"
        t += f', lent {given[-1]} MiB of it' if given else ', lent no GPU memory'
        return t

    def learn(self, needed, least=0):
        _lend_learn(self.key, needed, self.small, least)

    def sent(self):
        # The lend the binding is called with: the mode, and for a call with a scratch that holds no block the bit that
        # says the allocators it may borrow from cache nothing on its GPU (_lend_nothing_cached). None while it holds one:
        # a give-back returns the block first, and what was cached with it is given back too, which cannot be seen while
        # the block is out (one taken from PyTorch's only whole free segment splits it: the rest counts as inactive split
        # memory, so the measure says 0, though the segment is whole again once the block is back)
        self.lent_as = self.mode
        if self.mode >= 0 and self.device is not None and self.held is None:
            self.lent_as |= _lend_nothing_cached(self.device, self.chain)
        return self.lent_as

    def learnt(self, err, needed, state):
        # What a lent call's return teaches: its needed, unless its error carries the give-back words (the call is made
        # again at once, and that return is the one learnt: the first return's need is the GPU route's plan, which kept
        # the kind lent and its allocator asked for that block for the next 8 to 16 calls); and after a turn to the CPU
        # for want of nvCOMP's start, the allocators looked at again (_lend_nothing_refresh)
        if not (err and _asks_caches(err)):
            self.learn(needed, state[2])
        if state[3] and self.device is not None:
            _lend_nothing_refresh(self.device, self.chain)
        self.note_start(err)
        # (its kind short of GPU memory as a small one beside a cache: lent from now on, while that works; see
        # _lend_starved. The mark goes with the bit, a small call that was not short, or a call that got no block)
        if err and _asks_caches(err):
            return
        if self.lent_as == 1:
            if _lend_short(err, state[3]) or (state[4] and self.trying):
                _lend_starve(*self.kind_key, again=self.trying)
            elif state[4]:
                _lend_was_tight(*self.kind_key)
            else:
                _lend_tights.pop(self.kind_key, None)
                _lend_starved.pop(self.kind_key, None)
        elif (_lend_starved and self.held is None and
                ((self.wanted and not self.unblocked) or (self.lent_as >= 0 and self.lent_as & _LEND_NOTHING_CACHED))):
            _lend_starved.pop(self.kind_key, None)

    def note_start(self, err):
        # start_need, from an error of a call that held no block (with one, its text counts the start alone)
        m = _START_NEED.search(err) if err and self.held is None else None
        if m:
            self.start_need = int(m.group(1)) << 20

    def give(self, lost=False, said=False):
        # The block back to its allocator, or (lost: the call's work may still use it) kept: for the life of the process,
        # unless the library's own error said so (said), then entered for its release (see _lend_clear)
        held, me = self.held, _get_ident()
        if held is None and self.got:
            held = self.held = _lend_granted(self.by, self.got)
        was = _lend_inside.get(me, 0)
        if held is not None and lost:
            # (kept before the call lets go of it: an interrupt in between cannot hand it back. keeps: what is still to
            # be kept, and to be entered, each moved from there in one step, so that the give() _lent_end makes once more
            # after an interrupt in this one does only what is left, whatever another call has released meanwhile)
            if self.cut is not None:
                # (out for as long as its work may run: what it was cut from is not counted on meanwhile)
                _lend_cupy_back.pop(_lend_cupy_key(self.device, self.stream), None)
                self.uncut()
            if self.keeps is None:
                self.keeps = [held], [(next(_lend_gen), self.device, self.by, held)] if said else []
            for left, into in zip(self.keeps, (_kept_after_lost_work, _lend_kept)):
                into.extend(map(left.pop, range(len(left))))
        # (let go of after its free, which does nothing the second time: after an interrupt in between, this made again finds it)
        n, by = self.bytes, self.by
        if held is None or lost:
            self.held, self.got, self.ptr, self.bytes = None, None, 0, 0
        if held is not None and not lost:
            try:
                _lend_inside[me] = was + 1
                _lend_free(by, held)
                self.held, self.got, self.ptr, self.bytes = None, None, 0, 0
                # (that allocator caches a block there now: see _lend_nothing_cached)
                _lend_nothing[self.device] = (0, time.monotonic(), self.chain)
                # (the last reference, which gives CuPy's block back; then it is noted, so that no call counts on it before)
                held = None
                if _lend_vain:
                    _lend_vain_over(self.device, n, self.kind_key)
                if by == 'cupy' and n and not self.uncut():
                    key = _lend_cupy_key(self.device, self.stream)
                    back = _lend_cupy_back.get(key)
                    if back is None:
                        if len(_lend_cupy_back) > 64:
                            _lend_cupy_back.clear()
                        back = _lend_cupy_back.setdefault(key, _CupyBack())
                    if len(back.chunks) > 256:
                        del back.chunks[:]
                    back.chunks.append(n)
            finally:
                if was:
                    _lend_inside[me] = was
                else:
                    _lend_inside.pop(me, None)
        else:
            # (a piece noted and no block given: an interrupt)
            self.uncut()
        del held


class _LibraryError(RuntimeError):
    # (a GPU read's or write's own error, as the library returned it: _lent_call raises it; anything else that escapes
    # once the library call has begun leaves its outcome unknown, see _read_gpu and write_zarr)
    pass


def _work_may_run(err):
    return bool(err) and any(p in err for p in _WORK_MAY_RUN)


def _held_outcome(holder):
    # What a binding's holder says once the call has raised instead of returning: None, the library was not entered (the
    # binding refused its arguments, a read's taking its marker off again, or the call never began: nothing runs); True,
    # the library was entered and the outcome is not known (the marker alone: an error escaping the library, or the
    # binding's own after it), or the outcome the binding put after the marker (a bool) says its work may still run;
    # False, it says the work ended
    if not holder:
        return None
    if len(holder) < 2:
        return True
    return bool(holder[1])


def _lend_called(call, mode, ptr, nbytes, state):
    # One library call of _lent_call: call(mode, ptr, nbytes, holder) -> (error, needed, used), the binding putting a
    # marker (None) in holder (a list) before it enters the library (a read's before its arguments are checked, and off
    # again when one is refused), and the result after it, before it returns. state[0] (lost) is True while the call's
    # outcome is not known; once the call returns, whether its error says its work may still run. When the call raises
    # instead: lost as holder says (_held_outcome; not entered: False). state[1] (said): whether the library's own error
    # said so, for the block's release: a returned error, or the outcome the binding stored (holder[1], after the marker
    # and before the result: see endGpuCall in cppzarr.cpp) when an exception was raised as it returned (an interrupt
    # that came during the library call is raised at the interpreter's first check after the binding); not with the
    # marker alone (an exception that escaped the library: outcome not known)
    holder = []
    try:
        state[0], state[1], state[2], state[3], state[4] = True, False, 0, False, False
        r = call(mode, ptr, nbytes, holder)
        # (here, where an interrupt is answered by the outcome the binding stored: after the try, it would leave the block of
        # a call that worked kept for the life of the process)
        state[0] = state[1] = _work_may_run(r[0])
    except BaseException:
        state[0] = bool(_held_outcome(holder))
        state[1] = len(holder) >= 2 and bool(holder[1])
        raise
    # (state[2]: the call's least, GpuZarrScratch's, the binding's fourth value; 0 from one that gives three)
    state[2] = r[3] if len(r) > 3 else 0
    # (state[3]: whether it did a codec's work on the CPU for want of nvCOMP's start, GpuZarrScratch's startShort, the fifth value)
    state[3] = len(r) > 4 and bool(r[4])
    # (state[4]: whether it ran one part at a time for want of GPU memory, GpuZarrScratch's tight, the sixth value)
    state[4] = len(r) > 5 and bool(r[5])
    return r[0], r[1], r[2]


def _lent_call(call, mem, kind, nbytes, stream, check_capture=False, recheck=None, small=None, got=None, codec=None, ask=None):
    # The slow path of a GPU read or write with lending on (its callers decide CPPZARR_GPU_LEND=0 and the small calls
    # themselves, inline: see _read_gpu): call(lend, ptr, bytes, holder) -> (error, needed, used), one GPU read or write
    # of the library, lent GPU memory as above for GPU memory mem (a read's first output, or the data) of nbytes, on
    # stream (a handle); raises _LibraryError with the library's error. check_capture: the calling thread's current stream
    # may be being captured (a read given stream=). recheck: the wrapper's own stream and capture checks of the call, run
    # again after a wait in line (they raise). small: the call's key in _lend_small, as its caller made it. got: the
    # (error, needed) of a small call that failed, made by the caller (its run once more is this function's); (): a read that its caller
    # made as with CPPZARR_GPU_LEND=0, in a pause of its kind (_lend_vain), and that failed for want of GPU memory. codec: a
    # write's, in its hint's key (see _Lend). ask: a read's, called right before a first run that is lent nothing: that run may borrow
    # idle memory in the middle (_idle_lend); a run once more, for which the allocators' caches were emptied, may not. A call whose
    # outcome is not known (see _lend_called) keeps its block for the life of the process; after an error that says its
    # work may still run, until the library says its GPU is clear (_lend_clear). Either way its GPU is paused
    # (_lend_lose), as it ends (_lent_end): also when an exception (an interrupt) was raised as the binding returned such an
    # outcome; so is a run once more that lent nothing (lend -1). A call that ended otherwise, while its GPU has a pause or kept
    # entries, asks whether it is clear (_lend_done), as it ends
    # A nested call (_lend_inside) is one library call lending nothing: a second would be no other. But a write short of GPU
    # memory is made once more with no GpuZarrScratch, which the library then takes through host memory (_lend_no_more)
    state, lends, nested = [False, False, 0, False, False], [], bool(_lend_inside) and _get_ident() in _lend_inside
    try:
        _lent_call_once(state, lends, call, mem, kind, nbytes, stream, check_capture, recheck, small, got, codec, nested, ask)
    finally:
        # (all of it in a function, run once more when an interrupt came in it: Python 3.9 can raise one just before a try whose
        # code is longer than 255 bytes, and as a try ends, so that nothing may follow what must run)
        try:
            _lent_over(state, lends, mem, nested)
        except BaseException:
            _lent_over(state, lends, mem, nested, True)
            raise


def _lent_over(state, lends, mem, nested, again=False):
    # What _lent_call does as it ends: _lent_end, and what is this library's own. Run again (again), it does what is left to do
    if _lend_inside and not nested:
        # (a call that is not nested is inside no request now: what an interrupt left is taken out)
        _lend_inside.pop(_get_ident(), None)
    # (none: an interrupt came before the call had one)
    lend = lends[0] if lends else None
    # (state as a binding's holder says it, see _held_outcome. The outs or data are not entered for release here: _lent_call's callers do)
    _lent_end(lend, [[None, True] if state[0] and state[1] else [None] if state[0] else None], not state[0], mem, (), again)
    if lend is not None and not state[0] and (_lend_lost or _lend_kept):
        _lend_done(mem, lend.device)
    if _idle_notes and not nested:
        _idle_heard()


def _lent_end(lend, last, settled, mem, keep, again=False):
    # The end of a call of _lent_call: its GPU's lending paused where its work may still run, its block back, and the call out of the
    # line. Run again (again), it does what is left to do
    if lend is None:
        return
    if not settled and not again:
        # (before the try: where an interrupt comes here, all the rest is the second run's, so that the call never leaves the line, and
        # lets the next one ask its allocator for memory, before its GPU is paused)
        _lent_lost(lend, last, mem, keep)
    try:
        if not settled and again:
            # (inside it: whatever is raised here now, the block is kept and the call leaves the line)
            _lent_lost(lend, last, mem, keep)
    finally:
        try:
            lend.give(_outcome_lost(last[0]), _outcome_said(last[0]))
        finally:
            # (first: an interrupt as leave() begins leaves its entries, and it is run again)
            lend.done = True
            try:
                lend.leave()
            finally:
                t = lend.turn
                if t is not None and (lend in t.flying or lend in t.queue):
                    # (an interrupt as leave() was entered, or in it, left the call in the line: out of it now.
                    # "in" a deque that another thread changes cannot raise, as list() of one can, so long as
                    # _Lend has no __eq__ of its own)
                    lend.queued = True
                    lend.leave()


def _lent_lost(lend, last, mem, keep):
    # The lending of a call's GPU paused where its work may still run: an interrupt was raised as a call whose error says so returned,
    # or its outcome was not known yet, as cpp-tiff's wrapper does; the outs or data entered for release only where the library said so
    if _outcome_lost(last[0]):
        if lend.device is not None:
            _lend_lose(lend.device)
        else:
            _lend_lose_mem(mem)
        if _outcome_said(last[0]):
            _lend_kept_memory(keep)


def _lend_no_more(err, kind, lend):
    # Whether a call that lends is made a last time with no GpuZarrScratch (mode -1), as it ended short of GPU memory, with no work
    # running: a write that the library then takes through host memory, which it doesn't with CPPZARR_GPU_STRICT=1; or a read, which it
    # then makes in smaller parts or decompresses on the CPU (a nested one is made so from the start: no kind_key)
    if kind == 'r':
        return lend.mode >= 0 and lend.kind_key is not None and _lend_short(err, False)
    return (bool(err) and lend.mode >= 0 and err.startswith(_GPU_ERROR_PREFIX + 'Not enough GPU memory') and
            not _work_may_run(err) and not _lend_strict())


def _lent_call_once(state, lends, call, mem, kind, nbytes, stream, check_capture, recheck, small, got, codec, nested, ask=None):
    # _lent_call itself, but for its end; state: see _lend_called; lends: gets the call's _Lend
    lend = _Lend(mem, kind, nbytes, stream, check_capture, recheck, small, codec, nested)
    lends.append(lend)
    if nested:
        err, needed, _ = _lend_called(call, lend.mode, 0, 0, state)
        lend.learn(needed, state[2])
        if _lend_no_more(err, kind, lend):
            # (through host memory, as the last run below)
            lend.mode = -1
            err, needed, _ = _lend_called(call, -1, 0, 0, state)
        if err:
            raise _LibraryError(err)
        return
    start, vain = time.monotonic(), kind == 'r' and lend.mode >= 0 and lend.kind_key is not None
    if vain and (got is None or got and _lend_short(got[0], False)) and _lend_in_vain(lend.kind_key):
        err, _, _ = _lend_called(call, -1, 0, 0, state)
        if not _lend_short(err, False) and (not err or _work_may_run(err) or not (_START_STRICT in err and _STRICT in err)):
            lend.mode = -1
            if err:
                raise _LibraryError(err)
            return
        # (one that fails for want of GPU memory without any lent to it asks all the same)
        start = time.monotonic()
    # (a small call that failed for want of memory, and is lent nothing: made as with CPPZARR_GPU_LEND=0; see _lend_apart)
    if not got or lend.apart and lend.mode < 0 and not _work_may_run(got[0]) and (_lend_short(got[0], False) or _GIVE_BACK in got[0]):
        if lend.mode == 0:
            lend.admit()
            if ask is not None and lend.mode == 0 and not lend.bytes:
                ask()
        err, needed, _ = _lend_called(call, lend.sent(), lend.ptr, lend.bytes, state)
        lend.learnt(err, needed, state)
        err, needed = _lend_refused_scratch(call, lend, mem, err, needed, state)
    else:
        err, needed = got
        state[0] = state[1] = _work_may_run(err)
    # (the library's request for the caches back first: it is not the call's run once more)
    err, needed = _lend_give_back(call, lend, mem, err, needed, state)
    # (tries: its runs once more; named: whether the error before named nvCOMP's start)
    tries, named, unlent, most = 0, False, False, 0
    while (err and lend.mode >= 0 and err.startswith(_GPU_ERROR_PREFIX + 'Not enough GPU memory') and
            not _work_may_run(err) and (tries == 0 or (tries == 1 and not named and _START_SHORT in err))):
        # (what was kept on its GPU goes back first, as it may be what holds the device, and its pause ends, when the
        # library says the GPU is clear; then once more, in its turn: see "the line", above; a small call kept on the
        # slots is lent this time. And once again, a last time, when the run once more alone named nvCOMP's start: the
        # library looks for the start's room anew about once a second, and where that falls between the two runs the
        # first says what the CPU route lacked and the second, lent that, what the GPU route does: its need is another)
        tries += 1
        if _lend_lost or _lend_kept:
            _lend_done(mem, lend.device)
        start_short, most = _START_SHORT in err, max(most, int(needed))
        named = start_short
        lend.note_start(err)
        lend.again(needed)
        # (a call that may be lent nothing, _lend_apart, neither waited in line nor asked for a block: its error is the library's)
        unlent = not lend.apart and start_short and lend.bytes < max(int(needed), 1)
        if vain and not unlent and not lend.apart and not lend.bytes:
            # (a read that got no block, where the device has no room for what it needs either, could only be refused again: its last run
            # at once, below, out of the line)
            free = _lend_free_memory(lend.chain, lend.device)
            if free is not None and free < needed:
                break
        if unlent:
            # (nvCOMP's start in the call's context short of GPU memory beside its buffers, and no block, or less than
            # it needed: the run once more lends nothing at all (lend -1), as CPPZARR_GPU_LEND=0 makes it, its block
            # (if any) given back first. A lent call with no block would get the sized error again (GpuZarrScratch's
            # item 9 in gpureadzarr.h); the library's rules for a call that lends nothing decide instead: where only
            # nvCOMP's start lacks room, that codec's work on the CPU (with CPPZARR_GPU_STRICT=1 the strict error),
            # the sized error where the buffers do not fit alone. The library then keeps its own buffers after the
            # call, as with CPPZARR_GPU_LEND=0. Any other shortfall runs once more lent as before, with no block:
            # its buffers freed at its end (kept in a context marked "cannot tell"))
            lend.give()
            lend.mode, last = -1, time.monotonic() - start
        err, needed, _ = _lend_called(call, lend.sent(), lend.ptr, lend.bytes, state)
        lend.learnt(err, needed, state)
        err, needed = _lend_refused_scratch(call, lend, mem, err, needed, state)
        err, needed = _lend_give_back(call, lend, mem, err, needed, state, last=True)
    if err and lend.key is not None and not _work_may_run(err) and _START_STRICT in err and _STRICT in err:
        # (CPPZARR_GPU_STRICT=1, and nvCOMP's start short of GPU memory. The library asks for the caches once a part of
        # nvCOMP and context, whatever they held then: the ask may be spent (a first call with nothing cached yet), another
        # thread's, or made while another call held the block that would have served. So once a call, and only here:
        # when an allocator of its chain may cache something, the call holds a block, or another call lent memory is
        # under way, the caches given back and the call made a last time)
        if _lend_lost:
            _lend_clear_ours()
        gen, t = _lend_kept_gen[0], _lend_turns.get(lend.device)
        if (not _lend_any_paused() and not all(lend.capturing(m) for m in lend.chain) and
                (lend.held is not None or (t is not None and any(o is not lend for o in list(t.flying) + list(t.queue.copy()))) or
                 any(_lend_cached(m, lend.device) != 0 for m in lend.chain))):
            lend.again(needed, give_back=gen, for_start=True)
            lend.lent_as = lend.mode
            err, needed, _ = _lend_called(call, lend.mode, lend.ptr, lend.bytes, state)
            lend.learnt(err, needed, state)
            err, needed = _lend_refused_scratch(call, lend, mem, err, needed, state)
            err, needed = _lend_give_back(call, lend, mem, err, needed, state, last=True)
    spent = None if not vain else last if unlent and lend.mode < 0 else time.monotonic() - start if _lend_no_more(err, kind, lend) else None
    others, wanted = lend.waited or lend.turn is not None and len(lend.turn.flying) > 1, max(int(needed), lend.want, most)
    if _lend_no_more(err, kind, lend):
        # (a call that no allocator had the memory for, not even in its turn: made a last time lending nothing, as
        # CPPZARR_GPU_LEND=0 makes it. The library then takes a write through host memory and compresses it on the CPU, and makes a read
        # in smaller parts or decompresses it on the CPU, which it leaves to its caller while it is given a GpuZarrScratch. Its block
        # given back first, and its place in the line: it borrows no more, and the calls behind it need not wait for the CPU. Nothing is
        # learnt from it: the next write of its kind asks the allocators first, as this one did, and the next reads once a pause is over)
        lend.give()
        lend.leave()
        lend.mode, unlent = -1, True
        err, needed, _ = _lend_called(call, -1, 0, 0, state)
    if spent is not None:
        _lend_in_vain(lend.kind_key, spent, others, wanted, start)
    elif vain and not err and _lend_vain:
        _lend_vain.pop(lend.kind_key, None)
    # (what was asked of the allocators, also when it then ran lending nothing; not after a block the library
    # refused, _lend_refused_scratch)
    if err and tries and (lend.mode >= 0 or unlent):
        err += lend.note()
    if err:
        raise _LibraryError(err)


# The library's words asking a call that lends to give its allocators' caches back (nvCOMP's start short of GPU memory,
# or its setup: see GpuZarrScratch's item 9 in gpureadzarr.h; the sibling library cpp-tiff's words), and their parts of
# nvCOMP ("zstd decompressor", "lz4 compressor", ..., joined by " and "; none for a setup)
_GIVE_BACK = 'gives that back to the device and calls once more'
# The library's words in a sized error whose shortfall counts nvCOMP's start in the call's context ("(N MiB more needed (X
# MiB of it for nvCOMP's start on this GPU)"): a run once more given no block then lends nothing (see _lent_call)
_START_SHORT = " of it for nvCOMP's start"
# The library's words where CPPZARR_GPU_STRICT refuses the CPU route for nvCOMP's start, short of GPU memory
# (nvStartShortWhy in gpucommon.h): the caches given back once more, once a call (see _lent_call)
_STRICT = 'CPPZARR_GPU_STRICT is set'
_START_STRICT = "too short for nvCOMP's start"
# (N of that error: the start and the call's smallest part together, for a call lent no block)
_START_NEED = re.compile(r"\((\d+) MiB more needed \(\d+ MiB of it for nvCOMP's start")
_GIVE_BACK_KINDS = re.compile(r"; nvCOMP's ([a-z0-9 ]+) has not started on this GPU")


def _lend_give_back(call, lend, mem, err, needed, state, last=False):
    # The library's words asking the call to give its allocators' caches back, for nvCOMP's start (said once a part of
    # nvCOMP and GPU) or for its setup (once a second and GPU): the call made again at once, every time, not counted as
    # its run once more and never seen by its caller; the caches given back first when no GPU of the process is paused
    # after lost work and the give-back was not made for that GPU and part before (a setup: not in the last second on
    # that GPU), else none (the call made again then does that work on the CPU). After a give-back for the start the call
    # asks for no block where the device has room for both (see line_up); last (its run once more is spent): should that
    # end in the sized error after all, the call is made again with its block, as it was before. Returns the call's
    # (error, needed). A known limit: the kinds are noted as given back before the wait in line, so that an interrupt there
    # spends the process's one ask for them (that codec's work then stays on the CPU until its start finds the room)
    n = 0
    while err and lend.mode >= 0 and _asks_caches(err) and not _work_may_run(err) and n < 3:
        n += 1
        lend.note_start(err)
        m = _GIVE_BACK_KINDS.search(err)
        now = time.monotonic()
        kinds = [(lend.device, k) for k in m.group(1).split(' and ')] if m else []
        # (the kernels' error: one give-back a call, however long it took, and no block)
        kernels = _GIVE_BACK not in err
        need = None if kernels else needed
        # (a setup, the kernels: whether one was made meanwhile is looked at at the head of the line: see line_up)
        fresh = not m or any(k not in _lend_gave_back for k in kinds)
        # (our paused GPUs asked first, so that a stale pause of ours does not spend the library's one ask: _lend_clear)
        if _lend_lost:
            _lend_clear_ours()
        # (the generation of losses as the give-back is decided: checked again at the head of the line. No give-back while
        # a GPU is paused here or in cpp-tiff: the library's one ask for that part is then spent for the process, and the
        # call made again does that part's work on the CPU, as agreed with cpp-tiff)
        gen = _lend_kept_gen[0]
        able = not lend.apart and not _lend_any_paused()
        if kernels and (n > 1 or not able):
            # (nothing more to give back, and nothing else serves them)
            break
        if fresh and able:
            if m:
                _lend_gave_back.update(kinds)
            lend.again(need, give_back=gen, for_start=m is not None, failed=None if m else now)
        else:
            lend.again(need)
        # (the call made again is sent its mode without the bit (nothingCached): it was asked for the give-back, so it
        # plans nvCOMP's start as a lender's. The give-back has just emptied the allocators' caches, so that a fresh look
        # would say they cache nothing and send it the CPU route for the start (the sibling library cpp-tiff's finding))
        lend.lent_as = lend.mode
        err, needed, _ = _lend_called(call, lend.mode, lend.ptr, lend.bytes, state)
        lend.learnt(err, needed, state)
        err, needed = _lend_refused_scratch(call, lend, mem, err, needed, state)
        if last and lend.unblocked and lend.mode >= 0 and _lend_short(err, False):
            lend.again(needed)
            if not lend.bytes:
                # (no run after all)
                lend.more -= 1
            else:
                lend.lent_as = lend.mode
                err, needed, _ = _lend_called(call, lend.mode, lend.ptr, lend.bytes, state)
                lend.learnt(err, needed, state)
                err, needed = _lend_refused_scratch(call, lend, mem, err, needed, state)
    return err, needed


def _lend_refused_scratch(call, lend, mem, err, needed, state):
    # A block the library refused before it queued anything ("... (GpuZarrScratch) ...": not device memory of the call's
    # CUDA context, as memory of another context, or managed memory under a CuPy or PyTorch pool), whatever the memory's
    # allocator: the block given back, no block for memory of that type on that GPU from now on, and the call made once
    # more with no scratch (the library's own buffers, as before lending). Returns the call's (error, needed). (Memory of
    # another context may come from the allocator's cache in a program that has two, and the next block be the right one's: only after two
    # such blocks in a row, and for memory of that context alone)
    kind = (lend.device, type(mem), lend.context)
    if not (err and lend.bytes and '(GpuZarrScratch)' in err):
        if _lend_misfits and lend.bytes and not err:
            _lend_misfits.pop(kind, None)
        return err, needed
    if 'another CUDA context' in err:
        _lend_misfits[kind] = _lend_misfits.get(kind, 0) + 1
    else:
        _lend_unlendable.add((lend.device, type(mem)))
    try:
        lend.give()
    finally:
        lend.leave()
    lend.mode, lend.key = -1, None
    err, needed, _ = _lend_called(call, -1, 0, 0, state)
    return err, needed


# (the error's advice, the sibling library cpp-tiff's too: changed together)
_LEND_ADVICE = ("; if PyTorch or CuPy holds memory idle on this GPU, CPPZARR_GPU_LEND=1, set before the process's first GPU "
                "read or write, lets the library borrow it. Set it only if the program allocates no GPU memory while reads "
                "or writes run and leaves some free: see README.md")


def _lend_advice(err):
    # With lending off, what the error err of a GPU read or write gets added when it was short of GPU memory and PyTorch
    # or CuPy is loaded: fixed words. From err's text and sys.modules alone: how much an allocator holds idle is not
    # looked up, as PyTorch's figures take its allocator's lock with the GIL held, and so would wait, with every Python
    # thread, behind another thread's torch.cuda.empty_cache() for the GPU's work, for good if that hangs; and CuPy's, or
    # the device of other memory, could change the thread's CUDA context. Not for the kernels' own memory, which no block
    # serves, nor for a call whose work may still run, nor where the error says that other work is stuck (work set aside
    # in this or another CUDA context, or a context marked "cannot tell": noMemoryText's words, gpucommon.h)
    if (err.startswith(_GPU_ERROR_PREFIX + 'Not enough GPU memory') and "for the GPU kernels' own memory" not in err and
            not _work_may_run(err) and 'is stuck' not in err and 'until that work ends' not in err and
            ('torch' in sys.modules or 'cupy' in sys.modules)):
        return _LEND_ADVICE
    return ''


_nvcomp_looked = False


def _find_nvcomp():
    # nvCOMP from its pip package, for the library to load, found from pip's record of the files
    # it installed: importing the package failed where another package named nvidia hid it (as in
    # NVIDIA's PyTorch containers), and the older one loads its own nvCOMP when imported. The
    # CUDA 12 build first, which the gpu extra installs and which runs on every GPU from Volta on
    # (CUDA 13 builds need a Turing or newer one), then the CUDA 13 one and the older
    # nvidia-nvcomp layout. CPPZARR_NVCOMP_LIBRARY, when set, comes first.
    global _nvcomp_looked
    if _nvcomp_looked:
        return
    # (noted once the search has ended: another thread's first call meanwhile searches too, as the library, entered without
    # the path, would never load nvCOMP in this process; an interrupted search is made again, a failed one is not)
    try:
        _look_for_nvcomp()
    except Exception:
        _nvcomp_looked = True
        raise
    _nvcomp_looked = True


def _look_for_nvcomp():
    _find_cufile()
    if os.environ.get('CPPZARR_NVCOMP_LIBRARY'):
        return
    from importlib import metadata
    for name in ('nvidia-libnvcomp-cu12', 'nvidia-libnvcomp-cu13', 'nvidia-nvcomp-cu12', 'nvidia-nvcomp-cu13'):
        dist = None
        for spelling in (name, name.replace('-', '_')):
            try:
                dist = metadata.distribution(spelling)
                break
            except metadata.PackageNotFoundError:
                pass
        if dist is None:
            continue
        libs = sorted(str(dist.locate_file(f)) for f in (dist.files or [])
                      if (f.name.startswith('libnvcomp.so') or (f.name.startswith('nvcomp') and f.name.endswith('.dll')))
                      and 'cpu' not in f.name)
        libs = [p for p in libs if os.path.exists(p)]
        if libs:
            pybind11_gpu_set_nvcomp(libs[-1])
            return


def _find_cufile():
    # cuFile (GPUDirect Storage) from its pip package, found as nvCOMP is, for reads where GDS's
    # nvidia-fs driver is loaded: the CUDA 12 build first. CPPZARR_CUFILE_LIBRARY, when set, comes
    # first.
    if os.environ.get('CPPZARR_CUFILE_LIBRARY'):
        return
    from importlib import metadata
    for name in ('nvidia-cufile-cu12', 'nvidia-cufile-cu13', 'nvidia-cufile'):
        dist = None
        for spelling in (name, name.replace('-', '_')):
            try:
                dist = metadata.distribution(spelling)
                break
            except metadata.PackageNotFoundError:
                pass
        if dist is None:
            continue
        libs = sorted(str(dist.locate_file(f)) for f in (dist.files or []) if f.name.startswith('libcufile.so'))
        libs = [p for p in libs if os.path.exists(p)]
        if libs:
            pybind11_gpu_set_cufile(libs[0])
            return


def gpu_available():
    """(True, '') when reads into GPU memory and writes from it can run here: there is an NVIDIA GPU
    of compute capability 7.0 (Volta) or newer, any of the devices CUDA shows the process (a read or
    write on an older one fails with the same reason), and a driver that works (it is started, so a
    child made by fork() after this call cannot use the GPU); (False, why) when not. nvCOMP (pip install "cpp-zarr[gpu]") is not needed for this: GPU reads
    and writes load it when they first have chunks it decompresses or compresses, and without it (or
    with a version other than 5 or 6) do those on the CPU, which the first such read or write of a
    process says once on stderr (CPPZARR_GPU_STRICT=1 makes them fail instead, CPPZARR_GPU_PROFILE=1
    shows it); gpu_nvcomp_version() tells whether it is in use."""
    _find_nvcomp()
    return pybind11_gpu_available()


def gpu_nvcomp_version():
    """The nvCOMP that reads into GPU memory and writes from it use: (version, '') with its version
    as 'major.minor.patch' (from nvcompGetProperties, e.g. '6.1.0'), or (None, why) when there is
    none, with why saying which: no usable NVIDIA driver, nvCOMP not found, a version other than 5 or
    6, functions missing, turned off (CPPZARR_NVCOMP=0), a child made by fork() after the parent
    used CUDA, or a build for CUDA 13 that does not run on CUDA's device 0 (compute capability below
    7.5) or under the driver: "nvCOMP 6.1.0 (a CUDA 13 build) does not run on this GPU ..." (device 0
    under CUDA_VISIBLE_DEVICES, not necessarily CuPy's or PyTorch's current device; reads and writes
    check the device their memory is on). It finds and loads nvCOMP as a GPU read that needs it would (the gpu extra's
    nvidia-libnvcomp-cu12 package, or CPPZARR_NVCOMP_LIBRARY), and starts CUDA (see gpu_available());
    the load is tried once, so the answer stays the same for the process. With None, the chunks nvCOMP
    would decompress or compress (blosc's zstd, lz4, zlib and snappy streams, the zstd and gzip codecs)
    are decompressed and compressed on the CPU: GPU reads and writes still work, often much more
    slowly, and the first one in the process that does so prints one line saying so to stderr
    ("cpp-zarr: nvCOMP is not available (why), ..."); CPPZARR_GPU_STRICT=1 makes such reads and writes
    fail instead. With a version, a GPU's first read or write that finds too little GPU memory for nvCOMP's start
    there (16 MiB free beyond its buffers, 70 MiB on an A100 for zstd decompression; what PyTorch's or CuPy's cache
    holds does not count) does those chunks' work on the CPU and says so the same way, and nvCOMP starts at a
    later call that finds the room. (With CPPZARR_GPU_LEND=1, a read into or a write from a PyTorch tensor or a CuPy array
    borrows: its allocator then gives what it caches on that GPU back to the device, once for each nvCOMP codec, GPU and
    process, and nvCOMP starts; see README.md, "Borrow GPU memory from PyTorch or CuPy".)"""
    _find_nvcomp()
    return pybind11_gpu_nvcomp_version()


def _new_gpu_arrays(requests, order, check=False, stream=None):
    # New CuPy arrays on the current CUDA device for (file_name, start_coords, end_coords)
    # requests: of each region's shape and its array's data type, in order (by default the
    # array's storage order), as read_zarr makes NumPy arrays. check (a read given no stream, whose stream is then
    # CuPy's current one): CuPy's current stream checked first (_check_current_stream), before CuPy makes anything on
    # it (its stream-ordered pool, MemoryAsyncPool, would allocate into a capture of it). stream (a read's stream= given):
    # checked first in the same way (_check_named_stream), then the arrays made with that stream current, so that a
    # stream-ordered pool allocates on the read's stream
    try:
        import cupy
    except ImportError:
        raise Exception('gpu=True makes CuPy arrays, and CuPy is not installed (pip install "cupy-cuda12x[ctk]"); or pass '
                        'GPU memory to read into as out= (a PyTorch tensor on a CUDA device, for one)')
    if check:
        refused = _check_library_stream('cupy', _gpu_library_call("CuPy's current device could not be found", cupy.cuda.Device),
                                        'read')
        if refused is not None:
            raise refused
    elif stream is not None:
        # (the stream given, on which CuPy makes the arrays and the read runs, checked before CuPy makes anything on it:
        # its stream-ordered pool would allocate into a capture of it)
        h = _stream_handle(stream)
        device = _gpu_library_call("CuPy's current device could not be found", lambda: cupy.cuda.Device().id)
        _gpu_library_call('the stream given could not be checked', lambda: _check_named_stream(h, device, 'read given'),
                          relaxed=True)
    coords = lambda c: [int(v) for v in c] if c is not None else [0, 0, 0]
    info = pybind11_region_info([(f, coords(s), coords(e)) for f, s, e in requests])
    outs = []
    for (file_name, _, _), (shape, dtype, storage) in zip(requests, info):
        if dtype == 'bfloat16':
            raise Exception(f'{file_name} is a bfloat16 array, and CuPy has no bfloat16 type: read it into a PyTorch '
                            'bfloat16 tensor on a CUDA device with out= instead')
        outs.append(_gpu_library_call('the CuPy array to read into could not be made',
                                      lambda: _cupy_empty_on(cupy, stream, tuple(shape), dtype, order or storage), relaxed=True))
    return outs


def _cupy_empty_on(cupy, stream, shape, dtype, order):
    # cupy.empty, with stream (a read's stream= given: a CuPy or PyTorch stream, or a handle) current if one is given
    if stream is None:
        return cupy.empty(shape, dtype=dtype, order=order)
    if isinstance(stream, cupy.cuda.Stream):
        on = stream
    else:
        h = _stream_handle(stream)
        on = cupy.cuda.Stream.null if h in (0, 1) else cupy.cuda.Stream.ptds if h == 2 else _cupy_external_stream(cupy, h)
    return _cupy_on(cupy, None, on, lambda: cupy.empty(shape, dtype=dtype, order=order))


def _lost_unknown(holder, e):
    # Whether a GPU read's outs or a write's data must be kept here after e escaped: the last library call begun (its
    # holder; None: none began) entered the library and its outcome is not known (the marker alone). When the outcome is
    # known the binding has kept them itself if its work may still run (keep, kept: it does so before anything that can
    # raise, as an interrupt that came during the call is raised at the first function a handler here calls)
    return holder is not None and len(holder) == 1


def _lend_escaped(last, objs):
    # An exception (an interrupt) that escaped a GPU read or write once its last library call began (last[0], its holder): when that
    # call entered the library and its outcome is not known (the marker alone) or says its work may still run (an
    # interrupt raised as the binding returned), the GPUs of objs (the outs, or the data) are paused as after the
    # library's own error, lending on or off (_gpu_lost_work); when the outcome says so, what the binding kept is entered
    # for its release (_lend_kept_memory), as after that error. On the slow path _lent_call has paused the GPU already
    # (the second pause only moves the generation on). When the stored outcome says the work ended (holder[1] False),
    # the call ended without "may still run": the library is asked for objs' GPUs as after any such call (_lend_done).
    # Never raises, but for an interrupt
    try:
        holder = last[0]
        held = _held_outcome(holder)
        if held is False:
            if _lend_lost or _lend_kept:
                seen = set()
                for obj in objs:
                    d = _lend_device(obj)
                    if d is not None and d not in seen:
                        seen.add(d)
                        _lend_done(obj, d)
            return
        if not held:
            return
        seen = set()
        for obj in objs:
            d = _lend_device(obj)
            if d is not None and d not in seen:
                seen.add(d)
                _lend_lose(d)
        if len(holder) >= 2 and holder[1]:
            _lend_kept_memory(objs, last)
    except Exception:
        pass


def _check_outs(outs):
    # A GPU read given no stream: the current stream of each library and device among its outs checked (GpuError, see
    # _check_current_stream), before anything asks or queues on them; again after a wait in line for GPU memory
    checked = set()
    for out in outs:
        key = _library_key(out)
        if key is not None and key in checked:
            continue
        checked.add(key)
        refused = _check_current_stream(out, 'read')
        if refused is not None:
            raise refused


def _check_given(handle, mem, what):
    # The stream given to a GPU read or write that lends (what: 'read on given', 'write on given'), checked before anything
    # is lent or queued: one being captured by any thread raises GpuError as the library would, with nothing taken from
    # the capture's pool; again after a wait in line. With CPPZARR_GPU_LEND=0 the library alone checks it, as through
    # 1.9.0
    device = _lend_device(mem)
    if device is not None:
        _gpu_library_call('the stream given could not be checked', lambda: _check_named_stream(handle, device, what), relaxed=True)


# ---- The names that the part below, shared with the sibling library cpp-tiff, uses for what this wrapper calls or does otherwise
_NO_MEMORY = re.compile(r'GPU: Not enough GPU memory for this read \(')
_lend_lose_mem = _lend_lose_of


def _outcome_lost(holder):
    # Whether the work of the call that holder belongs to may still run, as far as is known
    return bool(_held_outcome(holder))


def _outcome_said(holder):
    # Whether the library's own error said so, and the binding has kept the call's memory
    return bool(holder) and len(holder) >= 2 and bool(holder[1])


def _TorchBlock(grant):
    # What holds a block of PyTorch's allocator: here the list itself that its address was put into (_lend_alloc)
    return grant


def _lend_noted(f):
    # f with its thread noted in _lend_inside for as long as it runs
    def noted(*a, **k):
        me = _get_ident()
        was = _lend_inside.get(me, 0)
        try:
            _lend_inside[me] = was + 1
            return f(*a, **k)
        finally:
            if was:
                _lend_inside[me] = was
            else:
                _lend_inside.pop(me, None)
    return noted


# (the code that notes its thread while CPPZARR_GPU_LEND is not set)
_lend_noted_codes = (_lend_noted(None).__code__, _lend_release.__code__)


def _lend_nested():
    # Whether this call is made inside another call's work with an allocator, on its thread (see _lend_inside)
    if not _lend_inside or _get_ident() not in _lend_inside:
        return False
    f = sys._getframe(1)
    while f is not None:
        if f.f_code in _lend_noted_codes:
            return True
        f = f.f_back
    # (an interrupt as noted ended left the thread there: none of its later calls would have borrowed)
    _lend_inside.pop(_get_ident(), None)
    return False


def _lend_check(mem, device):
    # _lend_done, after what an interrupt left noted is taken out: it would take this call for a nested one, and ask nothing
    _lend_nested()
    _lend_done(mem, device)


# ---- A read with too little GPU memory borrows what PyTorch or CuPy has idle, in the middle of its call
# (The rule is cpp-tiff's too.) With CPPZARR_GPU_LEND not set a read goes with the library's own buffers, as with 0, unless the library finds,
# before it changes or queues anything on the GPU, that the read's first part has too little room, and that lent memory would make it faster.
# Then it asks once, on a thread of its own (_idle_lend), goes on in what it gets, or as with 0, and hands the memory back before it returns
# (_idle_back). What is lent is an idle piece of PyTorch's allocator, for a tensor, or of CuPy's pool, for a CuPy array: they are never made to
# ask the device for memory or to empty their cache (but with PyTorch's cache switched off, which cannot be seen beforehand: that request goes
# back at once, see from_torch). A block cut from an idle piece leaves the piece as it was once it is back, so that only an allocation made
# during the call could miss it: none is where no other thread of the process can make one (_idle_alone), and the calling thread waits in the
# library, where it runs no Python, no signal handler of the program's either. After the call the library's own buffers are those it would have
# with 0, except for what depends on the time with 0 too: when nvCOMP found no GPU memory to start, the library tries again after a second.
# So a program has no allocation refused that it would have with 0. (C++ threads that allocate on the GPU by themselves cannot be seen:
# README says so.) With CPPZARR_GPU_LEND=1 a read asks the same way where it was lent nothing before its call.
# How long the reads pause after a question in vain is the library's to say.
# (the libraries whose idle memory is borrowed so: for an output of another one a short read goes as with 0)
_IDLE_FROM = ('torch', 'cupy')
# (errors of a question that say that an allocator's functions, or what they return, are not as this wrapper knows them)
_IDLE_NOT_KNOWN = (TypeError, AttributeError, NameError, LookupError)
_IDLE_NAMES = {'torch': 'PyTorch', 'cupy': 'CuPy'}
# (the first versions that are asked, and what is known of those loaded)
_IDLE_SINCE = {'torch': (2, 3), 'cupy': (13, 0)}
_idle_known = {}
_idle_kinds = []
# (CPPZARR_GPU_LEND not set: set by _lend_env)
_idle_on = False
# (whether CPPZARR_GPU_PROFILE is set: a read short of memory then says what it borrowed, or why nothing)
_idle_told = False
# The allocators and GPUs, (module, device), where a block came from elsewhere than an idle piece, or none came: no borrowing there any more (_idle_switch_off)
_idle_off = {}
# The same, where an allocator's functions are not as this wrapper knows them, as after an update: not asked again in this process, nor in a
# child of its (_idle_shut_off)
_idle_shut = {}
# (what there is to say once the call has returned: a line on stderr, or, in a tuple, a warning)
_idle_notes = []
# (of a forked child: the threads of its parent's that Python counts, _lend_forked)
_idle_gone = 0
# The threads that never allocate GPU memory, nor run the program's own code, by their class
_IDLE_THREADS = {('tqdm._monitor', 'TMonitor'), ('tensorboard.summary.writer.event_file_writer', '_AsyncWriterThread')}
# (what a thread of a ThreadPoolExecutor runs between two pieces of work)
_POOL_WAITS = getattr(getattr(sys.modules['concurrent.futures.thread'], '_worker', None), '__code__', None)
# What runs the program's Python code in a way that cannot be seen beforehand: Qt's threads, between two events, and greenlets. (A keeper keeps them out)
_IDLE_UNSEEN = ('PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'gevent', 'eventlet')
# (a question's states and reasons, and when it is asked: GpuZarrScratch's; and where the binding's result has them)
_IDLE_UNUSED, _IDLE_USED, _IDLE_AGAIN, _IDLE_MAY_RUN = 2, 3, 4, 5
_IDLE_OTHER_CONTEXT, _IDLE_NOT_GPU, _IDLE_TOO_SMALL, _IDLE_NEVER, _IDLE_OTHERS = 1, 2, 3, 9, 13
_IDLE_ALWAYS = 1
_IDLE_ASKED = 6
# Beside other Python threads: the most decoded bytes of a read that borrows, and the longest that it should take (milliseconds), as they stand still meanwhile
_IDLE_KEPT_BYTES, _IDLE_KEPT_MS = 64 << 20, 200
# (whether that is still done: not once a read has kept the GIL for 2 s, see lender.h)
_idle_keeps = True
# (whether a thread that asked was left behind, see ending in lender.h: then no read borrows any more)
_idle_given_up = False
# (the reason of a read that would borrow once it has read its part, and what a keeper's go answers besides an offer's number: see hold in lender.h)
_IDLE_UNREAD = 'a piece fits, but beside other threads only a part that has been read borrows'
_IDLE_OTHERS_RUN = 'not worth asking now: borrowing would save less than it costs the program (its other threads, or the question itself)'
_IDLE_GO = {-1: 'another thread runs, or waits in a way that is not known', -2: 'another thread used GPU memory meanwhile', -3: '',
            -4: 'another thread ran as the piece was taken', -5: 'a read had to wait too long before'}
# (what a block of an idle piece changes in PyTorch's counts, and what it does not, by how much)
_IDLE_TORCH_COUNTS = ((('num_alloc_retries',), 0), (('num_ooms',), 0), (('segment', 'all', 'allocated'), 0), (('segment', 'all', 'freed'), 0),
                      (('allocation', 'all', 'allocated'), 1), (('allocation', 'all', 'freed'), 0))
# (code objects of the program's functions in which threads were found to stand, for _threads_at_rest.learn; True: there were some)
_idle_strange = []
_IDLE_OWN_POOL = "PyTorch's requests go to a memory pool of the program's own"
# (for _idle_other_pool: a function that says how many references PyTorch's class MemPoolContext has, and a weak reference to it; their number when PyTorch's own were last shown to be all)
_idle_pools = types.SimpleNamespace(refs=None, of=None, free=None)
# Whether reads off the main thread borrow. While the main thread waits in the library no pending call and no signal handler can run, and Python cannot begin to end; beside a
# read of another thread it can: the library's thread then waits for the GIL for good, and the read goes on without it (ending in lender.h). Only the thread that ends Python is
# given a lender so far
_IDLE_OFF_MAIN = False


def _idle_alone(caller):
    # Whether no code of the program's is seen that can run, and so ask for GPU memory, while a block is out: (why not, or '', whether a keeper can keep it from running,
    # what lender.h's alone is to look at the harmless threads with, or None). On the library's thread, before anything else; caller: the calling thread, which waits in the library
    # (pybind11_gpu_others: every thread that runs Python code or may do so just now, those that C++ code started too, by Python's own list of their states;
    # _thread._count: those that Python started, without the threading module too, but the main one, daemon threads among them. Where the two differ, a thread
    # of C++ code runs a callback, or a thread starts or ends. threading._active read as it is, not with threading.enumerate, whose lock an
    # interrupt can leave held, and from which a debugger hides its threads)
    # (C++ threads that ran Python code once keep their state, PyTorch's for backward() too: one of those counts only while it does not sleep until it is
    # woken. So a C library's own thread is not seen that sleeps in C as this looks, and calls back into Python during the read: README says so. Another
    # interpreter in the process: lender.h's alone says no)
    # (A program's own promise that its other threads allocate no GPU memory would be asked here)
    # (ours: the library's own pools, of host batches' reads and openers, that have nothing queued and all their threads idle.
    # During a batch, and after one that an interrupt ended, they run code of the classes of the program's requests. The count of
    # idle ones can stay too high, after such a batch up to Python 3.11, and without the GIL after any: where they are is looked at
    # below. It can also be too low, on Python 3.12 after most batches and until the pool ends (a thread that ends its work takes the next
    # request, for which submit() struck a waiting one off), without the GIL seldom: they are threads like any others then)
    # (_idle_gone: a forked child has none of its parent's threads, but Python counts them for good. Should it be wrong, the two numbers differ)
    # (a tool of sys.monitoring runs at every line of this file on every thread. A trace or profile function, and a signal handler, are the
    # calling thread's, and none of them runs before the library returns)
    watched = getattr(sys, 'monitoring', None)
    if watched is not None and any(map(watched.get_tool, range(6))):
        return 'a tool of sys.monitoring is in use, as of a debugger or a profiler', False, None
    # (keeping the GIL stops nobody where there is none)
    kept = _idle_keeps and getattr(sys, '_is_gil_enabled', lambda: True)()
    n, ours = _thread._count() - _idle_gone, ()
    if n and _pools_pid == os.getpid():
        ours = [p for p in [*_pools.values(), _openers[1] == _pools_pid and _openers[0]] if p and p._work_queue.empty() and p._idle_semaphore._value >= len(p._threads)]
        n -= sum([len(p._threads) for p in ours])
    quiet = [t.ident for t in list(threading._active.values()) if (type(t).__module__, type(t).__qualname__) in _IDLE_THREADS] if n else ()
    if n > len(quiet):
        n -= len(quiet)
        return f"{n} other thread{'s' if n > 1 else ''} running", kept, None
    # (its threads idle where they wait for work, not in one of the program's requests)
    seen = pybind11_gpu_others(sys._current_frames, caller, tuple(quiet), tuple([t.ident for p in ours for t in list(p._threads)]), _POOL_WAITS)
    if seen == -1:
        return 'a thread of a batch read into host memory still runs', kept, None
    if seen != n:
        return 'a thread that Python did not start runs Python code, or one is starting or ending', kept, None
    for name in _IDLE_UNSEEN:
        if name in sys.modules:
            return f'{name} is loaded, whose work cannot be seen beforehand', kept, None
    # (the harmless ones by where they stand: a collection that runs one's finalizer of the program's can be under way there)
    question = _threads_at_rest.question(caller, _idle_gone) if ours or quiet else None
    if question is None and (ours or quiet):
        return 'a signal handler is no function of Python\'s', False, None
    return '', kept, question


def _idle_say(text):
    # (a line on stderr, which a program can have closed or replaced, or whose disk can be full, none of which makes a read fail:
    # never while a block is out)
    try:
        if sys.stderr is not None:
            print(text, file=sys.stderr, flush=True)
    except Exception:
        pass


def _idle_warn(text):
    # (a warning at the program's line that made the call. Where warnings are errors it is none: the read is done)
    try:
        f, n = sys._getframe(), 1
        while f.f_back is not None and f.f_globals is globals():
            f, n = f.f_back, n + 1
        warnings.warn(text, RuntimeWarning, stacklevel=n)
    except Exception:
        pass


def _idle_ours(e):
    # Whether e says that an allocator's function is not as this wrapper knows it: one of these kinds, raised in a line of this file. (With
    # CPPZARR_GPU_LEND=1 a request before the call runs on the calling thread, where a memory hook of the program's, its own allocator under
    # CuPy's pool or a signal handler can raise them too: there in a line of the program's)
    t = e.__traceback__
    while t is not None and t.tb_next is not None:
        t = t.tb_next
    return isinstance(e, (TypeError, AttributeError, NameError)) and (t is None or t.tb_frame.f_globals is globals())


def _idle_shut_off(module, device, error):
    # No more borrowing from this allocator on this GPU in this process, warned of once
    if (module, device) not in _idle_shut:
        _idle_shut[module, device] = True
        _idle_notes.append((f'cppzarr: borrowing idle GPU memory from {_IDLE_NAMES[module]} on GPU {device} failed ({error}) and is off for this '
                            'process; reads go on without it.',))


def _idle_switch_off(module, device):
    # A request that an idle piece should have served was not: no more there, and said once
    if (module, device) not in _idle_off:
        _idle_off[module, device] = True
        _idle_notes.append(f'cpp-zarr: reads on GPU {device} no longer borrow idle memory from {_IDLE_NAMES[module]}, whose allocator did not hand out an '
                           "idle piece as expected. They go on with the library's own buffers, with the same values. (Said once.)")


_gil_enabled, _idle_unlocked = getattr(sys, '_is_gil_enabled', None), []


def _idle_lender(mem, given, when=0):
    # Who lends a read into mem idle memory in the middle of its call: (lend, back, kind, when) for the binding; None: nobody. On the calling
    # thread, before every read: what belongs to that thread and cannot change while it waits in the library, in less than a microsecond. The rest is asked by
    # _idle_lend, once the read is short. given: a stream was given, so that the thread's current one has not been looked at
    if _gil_enabled is not None and not _gil_enabled():
        # (a free-threaded Python told to stay so, PYTHON_GIL=0: whether other threads are at rest cannot be seen, and lender.h counts under the GIL. No lender at
        # all then, not one that says why either)
        if _idle_told and not _idle_unlocked:
            _idle_unlocked.append(True)
            _idle_say('cpp-zarr: GPU reads borrow no idle memory, as this Python runs without the GIL (PYTHON_GIL=0 or -X gil=0). (Said once.)')
        return None
    module = type(mem).__module__.split('.')[0]
    if module not in _IDLE_FROM:
        why = f"memory is borrowed only for outputs of {' and '.join(_IDLE_FROM)}, and this one is {module}'s"
    elif not (_idle_known[module] if module in _idle_known else _idle_knows(module)):
        why = f"memory is borrowed from {_IDLE_NAMES[module]} {'.'.join(map(str, _IDLE_SINCE[module]))} on"
    elif not _IDLE_OFF_MAIN and _get_ident() != threading.main_thread().ident:
        why = 'the read was not made on the main thread'
    elif _idle_given_up or pybind11_gpu_audited():
        why = 'a question took too long before' if _idle_given_up else "the program has an audit hook (sys.addaudithook), which would run on the library's threads"
    elif _idle_shut and (module, _lend_device(mem)) in _idle_shut:
        why = f'borrowing from {_IDLE_NAMES[module]} is off for this process'
    elif _lend_lost or _lend_kept or _lend_inside and _lend_nested():
        # (After a call that timed out, reads in this process borrow nothing more on that GPU, and nothing on its other GPUs until the
        # work has ended and one more call has run on that GPU. The first half is the library's doing, a flag of each GPU's that is never
        # cleared; the second this one, which looks at every GPU's losses: ours end as a call there asks the library, _lend_done)
        why = 'work of an earlier call may still run on the GPU, or the read was made inside an allocator'
    else:
        try:
            # (a hook inside backward(), whose C++ threads go on meanwhile)
            torch = sys.modules.get('torch')
            if torch is not None and torch._C._current_autograd_node() is not None:
                why = 'the read was made inside backward()'
            elif 'torch._inductor.cudagraph_trees' in sys.modules and _idle_compiled():
                why = "PyTorch's requests go to a memory pool of a compiled graph's"
            elif given and _lend_captures(module, _lend_device(mem)):
                why = 'a CUDA graph is being captured'
            elif (_lend_unlendable or _lend_misfits) and _idle_unfit(mem):
                why = f"the library did not take {_IDLE_NAMES[module]}'s idle memory for such an output before"
            else:
                return _IDLE_LENDERS[module, when]
        except Exception as e:
            # (one that the program's signal handler raised meanwhile, as a time limit does, is the program's own)
            if not _lend_refusal(e):
                raise
            # (an answer to the library's question, which a read with room does not get)
            return functools.partial(_idle_failed, module, e.with_traceback(None)), _idle_back, _IDLE_FROM.index(module), when
    # (said only of a read that is short)
    return (functools.partial(_idle_refused, why), _idle_back, 0, when) if _idle_told else None


def _idle_knows(module):
    # Whether the library's version is one that is asked
    text = re.match(r'(\d+)\.(\d+)', str(getattr(sys.modules.get(module), '__version__', '')))
    _idle_known[module] = text is not None and tuple(map(int, text.groups())) >= _IDLE_SINCE[module]
    return _idle_known[module]


def _idle_kind():
    # The driver's cuPointerGetAttribute, for _lend_managed's question, called with the GIL kept; None without a driver. Made once: each ctypes.PyDLL leaves a class in a cycle
    if not _idle_kinds:
        driver = _lend_driver()
        if driver is None:
            return None
        kind = ctypes.PyDLL(None, handle=driver._handle).cuPointerGetAttribute
        kind.argtypes = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
        _idle_kinds.append(kind)
    return _idle_kinds[0]


def _idle_unfit(mem):
    # Whether blocks for mem's kind of output were not taken before: at all, or twice in a row as of another CUDA context
    kind = _lend_device(mem), type(mem)
    return kind in _lend_unlendable or _lend_misfits.get(kind + (_lend_context_of(mem),), 0) > 1


def _idle_pool_refs(torch):
    # How many references PyTorch's class MemPoolContext has, by a function in C that is made once, so that it counts the same wherever it is called; None: PyTorch
    # has no such class (before 2.5, and since 2.8). It keeps none itself: another library in this process that asks as this one does would take it for a pool. (`...` is what the
    # class is never equal to; None, as it is once the class has gone, would end the iterator)
    if '_MemPoolContext' not in torch._C.__dict__:
        return None
    if _idle_pools.refs is None:
        _idle_pools.of = weakref.ref(torch.cuda.memory.MemPoolContext)
        _idle_pools.refs = map(sys.getrefcount, iter(_idle_pools.of, ...)).__next__
    return _idle_pools.refs


def _idle_pool_alone(torch, refs):
    # How many references that class has, if they are PyTorch's own alone, so that there is no object of it; None: there are others. PyTorch has it in its __mro__, by name in two modules, and
    # in descriptors and methods of its own; each of these places is counted once, by what it tells the garbage collector it holds. refs() itself holds as many as the same
    # way says of an object that is nowhere else. It takes microseconds. The number is taken last, so that a pool that opens meanwhile is in it; and no local variable
    # has the class: a trace function would have one more reference to it
    import gc
    memory = torch.cuda.memory
    own = [memory.MemPoolContext.__mro__, vars(torch.cuda), vars(memory)]
    for x in list(vars(memory.MemPoolContext).values()):
        if type(x) is types.GetSetDescriptorType:
            own.append(x)
        elif type(x) is types.FunctionType:
            own.extend(x.__closure__ or ())
    own = {id(x): x for x in own}.values()
    known = sum(map(operator.is_, itertools.chain.from_iterable(map(gc.get_referents, own)), itertools.repeat(memory.MemPoolContext)))
    known += map(sys.getrefcount, iter(object, ...)).__next__()
    n = refs()
    return n if n == known else None


def _idle_other_pool(torch):
    # Whether PyTorch may send this process's requests to a memory pool of the program's own: from 2.5 to 2.7 it does so with every thread's while one thread is inside
    # torch.cuda.use_mem_pool (since 2.8 with that thread's alone, while the library's makes the read's request). active_pool() says so on that thread only, and is
    # never asked: 2.5 and 2.6 hand out the pool as if nobody else had it, so one that is gone already would be destroyed twice. But use_mem_pool holds an object of
    # the class MemPoolContext until it ends, and each object holds its class. So reads borrow only while the class has no references but PyTorch's own:
    # never where the program has it by a name of its own. (The graphs of torch.compile have pools too: _idle_compiled)
    refs = _idle_pool_refs(torch)
    if refs is None:
        return False
    if 't' in getattr(sys, 'abiflags', '') or _idle_pools.of() is not torch.cuda.memory.MemPoolContext:
        # (a free-threaded Python's references to a class are not exact. Another class in its place, as after a reload: a pool opened with an object of the
        # old one would not be seen)
        return True
    n = refs()
    if n != _idle_pools.free:
        _idle_pools.free = None
        _idle_pools.free = _idle_pool_alone(torch, refs)
    return _idle_pools.free is None


def _idle_compiled():
    # Whether a graph of torch.compile made the read, which runs what it compiled with a memory pool of its own. On the calling thread
    f = sys._getframe()
    while f is not None and f.f_globals.get('__name__') != 'torch._inductor.cudagraph_trees':
        f = f.f_back
    return f is not None


def _idle_pieces(segments, device, stream, expandable):
    # (address, bytes) of the pieces that PyTorch's allocator holds idle on device for work on stream, those of CUDA graphs'
    # and the program's own pools aside. segments: of its snapshot; expandable: whether it uses pieces of expandable segments
    got = []
    for s in segments:
        if (s['device'] != device or s['segment_type'] != 'large' or (s['stream'] ^ stream) & (2 ** 64 - 1) or
                tuple(s.get('segment_pool_id', (0, 0))) != (0, 0) or s.get('is_expandable') and not expandable):
            continue
        at = s['address']
        for b in s['blocks']:
            if b['state'] == 'inactive':
                got.append((at, b['size']))
            at += b['size']
    return got


def _idle_apart(context, device, caller):
    # _lend_apart, asked on the library's thread: caller, the context that was current on the calling thread as it entered the library
    primary = _primary_context(device)
    return (context or primary) != primary or caller not in (0, primary) and _lend_in(caller, _driver_context)[1] == device


class _IdleMiss(Exception):
    # (raised by _idle_hook inside CuPy's pool)
    pass


_idle_hooks = []


def _idle_hook(cupy):
    # A hook that ends a request of CuPy's pool that finds no idle piece before the pool asks the device: hooks are a thread's
    # own, here the library's, and the pool, told by an exception that is not the driver's, neither frees nor collects anything
    if not _idle_hooks:
        class NoNewMemory(cupy.cuda.MemoryHook):
            name = 'cpp-zarr: idle memory only'

            def alloc_preprocess(self, **kwargs):
                raise _IdleMiss()
            # (called for every request, with keywords: by a function in C, so that a keeper's take runs no line of Python)
            malloc_preprocess = malloc_postprocess = free_preprocess = free_postprocess = dict
        _idle_hooks.append(NoNewMemory)
    return _idle_hooks[0]()


class _Idle:
    # The block of one read: taken with take, given back with give. module: whose allocator is asked; stream, context: the read's
    # code: what a keeper's go answered
    __slots__ = ('module', 'device', 'stream', 'context', 'grant', 'held', 'ptr', 'bytes', 'code')

    def __init__(self, module, stream, context):
        self.module, self.device, self.stream, self.context = module, _driver_context()[1], 0 if stream == 1 else stream, context
        self.grant, self.held, self.ptr, self.bytes, self.code = [], None, 0, 0, 0

    def take(self, sizes, caller, callerContext, rest, look, why, kept):
        # why, kept: _idle_alone's. The first of sizes, whole pages of 2 MiB, that an idle piece holds, taken: 0 and '', or 1 and '', ...; or None and why none; or None and
        # None: a keeper is to take it, as other threads are there. rest: whether parts of the read are still to be read from storage; look: only
        # whether there is a piece, and where
        name = _IDLE_NAMES[self.module]
        if (self.module, self.device) in _idle_off:
            return None, f'{name} did not hand out an idle piece before'
        # (nothing of the sibling library that takes a lock or waits may be called here: this does neither)
        if _sibling_lost_work(None):
            return None, 'work of a cpp-tiff call may still run on the GPU'
        if self.module == 'cupy' and self.stream:
            # (CuPy destroys a stream without waiting for its work, and a new one can get the same handle, by which the pool keeps its
            # pieces: one that the old stream's work still uses would be handed out. PyTorch never destroys its own. And the per-thread default
            # stream, 2, is another one on this thread, for which the pool would make a new cache)
            return None, "the read is on a stream other than CuPy's default one"
        if _idle_apart(self.context, self.device, callerContext):
            return None, "a CUDA context of the program's own is the output's or the current one"
        if not _lend_standard_allocator(self.module):
            return None, f"{name}'s allocator is not its own"
        if why and not rest:
            return None, None
        # (beside other threads: whether a piece is there is all that is asked before the part has been read)
        which, no = self.from_torch(name, sizes, caller, look or bool(why)) if self.module == 'torch' else self.from_cupy(name, sizes, caller, look, bool(why))
        return (which, no) if which is None or not why else (None, _IDLE_UNREAD)

    def torch_choice(self, torch, name, sizes, caller):
        # Which of sizes PyTorch's allocator would serve from an idle piece, or None; why none; its idle pieces, and its segments
        # The allocator serves a request from the smallest idle piece of its stream that holds it, so a request that the
        # largest holds is served from one (get_free_block, PyTorch 2.4 to 2.16), but with the two settings below. The block
        # is looked up in the pieces all the same
        if torch._C._cuda_isHistoryEnabled():
            return None, 'PyTorch is recording its memory history', (), None
        # (called for every block, cached ones too, on the thread that asks: the program's code, or PyTorch's CUDA sanitizer. An observer of
        # refused requests, which PyTorch does not list, runs only after the device has refused one: not for an idle piece)
        trace = sys.modules.get('torch.cuda._gpu_trace')
        if trace is not None and (trace.MemoryAllocationCallbacks.callback_list or trace.MemoryDeallocationCallbacks.callback_list):
            return None, "a callback follows PyTorch's memory (torch.cuda._gpu_trace)", (), None
        # (what it holds at most: two numbers, where a snapshot of many pieces takes milliseconds)
        now = torch._C._cuda_memoryStats(self.device)
        most = now['reserved_bytes']['all']['current'] - now['allocated_bytes']['all']['current']
        if most < min(sizes):
            return None, f'PyTorch holds {max(most, 0) >> 20} MiB idle', (), None
        if _idle_other_pool(torch):
            return None, _IDLE_OWN_POOL, (), None
        # (memory_snapshot's segments, with the settings in force, which a program can change as it runs)
        snap = torch.cuda.memory._snapshot()
        now = snap.get('allocator_settings')
        if (any(w in os.environ.get(v, '') for v in ('PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF')
                for w in ('max_split_size_mb', 'roundup_power2_divisions')) if now is None else
                0 <= now['max_split_size'] < 1 << 62 or any(now['roundup_power2_divisions'].values())):
            return None, "PyTorch's allocator has max_split_size_mb or roundup_power2_divisions set", (), None
        pieces = _idle_pieces(snap['segments'], self.device, self.stream, now is None or now['expandable_segments'])
        largest = max((b for _, b in pieces), default=0)
        which = next((i for i, n in enumerate(sizes) if n <= largest), None)
        if which is None:
            return None, f"{name}'s largest idle piece has {largest >> 20} MiB, and less than {min(sizes) >> 20} is of no use", (), None
        return which, '', pieces, snap

    def from_torch(self, name, sizes, caller, look):
        torch = _loaded('torch')
        which, why, pieces, snap = self.torch_choice(torch, name, sizes, caller)
        if which is None:
            return None, why
        if look:
            self.ptr, self.bytes = self.torch_at(pieces, sizes[which]), sizes[which]
            return which, ''
        n, ptr, refused = sizes[which], 0, ''
        try:
            # (since 2.8 use_mem_pool sends the requests of the thread that opened it to the program's pool, where no idle
            # piece may be: this thread's go to the allocator's own)
            self.held, ptr = _lend_alloc('torch', n, self.device, self.stream, self.grant)
        except Exception as e:
            if isinstance(e, _IDLE_NOT_KNOWN):
                raise
            refused = f' ({type(e).__name__})'

        def segments(snap):
            return {(s['device'], s['address'], s['total_size']) for s in snap['segments']}
        # (from elsewhere than a piece that was idle: where the device was asked, or a cache emptied, a segment came or went. Else
        # it is of idle memory all the same: beside a piece, memory that another stream had used has come back meanwhile)
        if not any(a <= ptr and ptr + n <= a + b for a, b in pieces):
            held = segments(torch.cuda.memory._snapshot())
            if held != segments(snap):
                self.put_back()
                _idle_switch_off(self.module, self.device)
                return None, f'{name} did not hand out an idle piece{refused}'
            # (refused, or memory of no segment, and the cache untouched: as after caching_allocator_enable(False), which sends
            # requests past the cache to the device and which PyTorch cannot be asked about. The program can turn it on again, so
            # each look asks the device once, at the pauses that any look in vain has, and gives back what it got)
            if not ptr or not any(a <= ptr and ptr + n <= a + b for _, a, b in held):
                self.put_back()
                return None, f'{name} handed out no idle piece{refused}, as with its cache switched off'
        self.ptr, self.bytes = ptr, n
        return which, ''

    def torch_at(self, pieces, n):
        # Where n bytes come from: the smallest piece that holds them, the first of several
        return min([(b, a) for a, b in pieces if b >= n])[1]

    def keep_torch(self, name, sizes, caller, look, resting, go):
        # As from_torch, by a keeper's go. The request is made as the program's own are, on the stream that is current: the function of _lend_alloc lets the
        # GIL go. PyTorch counts its requests: what go compares says whether another one came between, or a pool of the program's own was opened (_idle_other_pool;
        # both asked by functions in C alone)
        torch = _loaded('torch')
        stats, refs, inside = functools.partial(torch._C._cuda_memoryStats, self.device), _idle_pool_refs(torch), ()
        if refs is not None:
            stats, inside = map(dict, map(zip, itertools.repeat(('stats', 'pools')), zip(iter(stats, None), iter(refs, None)))).__next__, ('stats',)
        before = stats()
        which, why, pieces, _ = self.torch_choice(torch, name, sizes, caller)
        if which is None:
            return None, why
        if refs is not None and before['pools'] != _idle_pools.free:
            # (a pool was open before the choice: another one that opens after it would not be seen)
            return None, _IDLE_OWN_POOL
        n, storage = sizes[which], torch.UntypedStorage
        take = None if look else functools.partial(storage.__new__, storage, n, device=torch.device('cuda', self.device))
        takes = ((which + 1, take, tuple([d for _, d in _IDLE_TORCH_COUNTS]), self.torch_at(pieces, n)),)

        def asked():
            self.go(go, takes, ((stats, tuple([(*inside, *path) for path, _ in _IDLE_TORCH_COUNTS])),), before, resting, storage.data_ptr, None, None, None)
        _on_torch(torch, self.device, asked, lambda: torch.cuda.ExternalStream(self.stream, device=self.device) if self.stream else torch.cuda.default_stream(self.device))
        return self.went(name, sizes)

    def keep_cupy(self, name, sizes, caller, look, resting, go):
        # As from_cupy, by a keeper's go. (With look too the piece is taken, and goes back at once: the pool does not say what it has)
        cupy = _loaded('cupy')

        def asked():
            pool, why = self.cupy_pool(cupy)
            if why:
                return None, why
            most = pool.free_bytes()
            takes = tuple([(i + 1, functools.partial(pool.malloc, n), (0, -n), 0) for i, n in enumerate(sizes) if n <= most])
            if not takes:
                self.code = -3
                return self.went(name, sizes)

            # (CuPy says what kind of memory a block is only since 13.5: else the driver does, by a call that keeps the GIL, as no Python may run then)
            at = operator.attrgetter('ptr', 'mem.identity')
            if not hasattr(sys.modules['cupy.cuda.memory'].PooledMemory, 'identity'):
                kind, managed = _idle_kind(), ctypes.c_uint()
                if kind is None:
                    return None, f"the kind of {name}'s memory cannot be asked"
                at = operator.attrgetter('ptr'), functools.partial(kind, ctypes.byref(managed), 8), managed

            def ask():
                # (the hook is for the request alone: with one the pool calls id() as a block comes back, an event for the interpreter's audit hooks. So it goes, by a function in
                # C, as soon as there is a block)
                hook, hooks = _idle_hook(cupy), cupy.cuda.memory_hook.get_memory_hooks()
                off = functools.partial(hooks.pop, hook.name, None)
                hook.__enter__()
                try:
                    self.go(go, takes, ((pool.total_bytes, ()), (pool.free_bytes, ())), None, resting, at,
                            operator.attrgetter('mem.free'), _IdleMiss, off)
                finally:
                    off()
            _cupy_on(cupy, self.device, _lend_cupy_stream(cupy, self.stream, self.device), ask)
            return self.went(name, sizes)
        return _on_cupy(cupy, self.device, asked)

    def go(self, go, takes, counts, before, resting, *how):
        self.code = go(takes, counts, before, resting, self.grant, *how)
        if self.code == -1:
            # (studied once the read is over, for the next one)
            _idle_strange.append(resting[1])

    def went(self, name, sizes):
        # go's answer, in from_torch's words. (That a request was disturbed cannot be, as far as is known: an alarm)
        if self.code == -4:
            _idle_switch_off(self.module, self.device)
        if self.code > 0:
            self.bytes = sizes[self.code - 1]
            return self.code - 1, ''
        said = self.code == -1 and pybind11_threads_why_not()
        return None, (f'nothing is borrowed beside other threads: {said}' if said else _IDLE_GO[self.code]) or f'{name} has no idle piece of {min(sizes) >> 20} MiB, and less is of no use'

    def cupy_pool(self, cupy):
        pool = cupy.cuda.get_allocator().__self__
        if type(pool) is not cupy.cuda.MemoryPool:
            # (its methods would be the program's code)
            return None, "CuPy's pool is of a class of the program's own"
        return pool, "CuPy's pool has a limit" if pool.get_limit() else ''

    def from_cupy(self, name, sizes, caller, look, beside=False):
        # The pool does not say how large its pieces are: asked for one size after the other, each request ended before the device is asked.
        # (Its hooks, and using_allocator, are a thread's own: here the process's own pool is asked, and the program's hooks do not run)
        cupy = _loaded('cupy')

        def asked():
            pool, no = self.cupy_pool(cupy)
            if no:
                return None, no
            total, most = pool.total_bytes(), pool.free_bytes()
            if beside:
                # (other threads run: nothing is taken, not for a moment. Whether one piece holds it, the keeper finds out)
                return next((i for i, n in enumerate(sizes) if n <= most), None), f'{name} has no idle piece of {min(sizes) >> 20} MiB, and less is of no use'
            which = None
            for i, n in enumerate(sizes):
                if n <= most:
                    try:
                        with _idle_hook(cupy):
                            self.held, self.ptr = _lend_alloc('cupy', n, self.device, self.stream, self.grant)
                        which, self.bytes = i, n
                        break
                    except _IdleMiss:
                        pass
            if pool.total_bytes() > total:
                self.put_back()
                _idle_switch_off(self.module, self.device)
                return None, f'{name} did not hand out an idle piece'
            if which is not None and _lend_managed(self.ptr):
                self.put_back()
                return None, "CuPy's pool holds managed memory"
            return which, '' if which is not None else f'{name} has no idle piece of {min(sizes) >> 20} MiB, and less is of no use'
        return _on_cupy(cupy, self.device, asked)

    def put_back(self):
        held = self.held if self.held is not None else _lend_granted(self.module, self.grant)
        if held is not None:
            _lend_free(self.module, held)
        # (let go of only now: put back once more after an error in the line above, it is found again)
        self.grant, self.held, self.ptr, self.bytes = [], None, 0, 0

    def give(self, lost, said):
        # Back to its allocator, or, where the read's work may still use it (lost; said: by the library's own error), kept as
        # _Lend.give keeps one
        if not lost:
            return self.put_back()
        held = self.held if self.held is not None else _lend_granted(self.module, self.grant)
        if held is None:
            return
        if not any(k is held for k in _kept_after_lost_work):
            _kept_after_lost_work.append(held)
        if said and not any(e[3] is held for e in list(_lend_kept)):
            _lend_kept.append((next(_lend_gen), self.device, self.module, held))


# The two functions with which a read borrows, called by the library on a thread of its own, on which Python runs no signal handler, with
# garbage collection off and the GPU's context of the read current (lender.h beside cppzarr.cpp, which catches what they raise).
# On that thread nothing here asks for threading.current_thread(), logs or imports: all three take locks that the calling thread may
# hold while it waits, and nothing is written to stderr: what there is to say goes into _idle_notes, for _idle_heard
@_lend_noted
def _idle_lend(module, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still, alone):
    # The first of offers, (bytes, pieces, milliseconds) with the fastest first, that an idle piece of the allocator holds: 0, or its number from 1
    # on and its pieces. What is taken is in box from before the allocator is asked. (outs: all of the call's; those of a batch
    # in the other order may come first, so module says whose allocator it is)
    why, kept, question = _idle_alone(caller)
    if not why and not alone(question):
        if question is not None:
            _idle_strange.append(question[1])
        why = 'a thread that is harmless as it waits was not seen to wait' if question is not None else 'another Python interpreter is there'
    if why and not kept:
        return _idle_refused(why, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still)
    block = _Idle(module, stream, context)
    box.append(block)
    # (one piece a read as yet)
    which, asked = [i for i, (n, pieces, ms) in enumerate(offers) if pieces == 1], (box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still)
    try:
        sizes = [offers[i][0] for i in which]
        got, why = block.take(sizes, caller, callerContext, restReads != 0, onlyLook, why, kept) if which else (None, 'more than one piece asked for')
        if got is None and why is None:
            # (the other threads stand still for as long as the block is out)
            which = [i for i in which if offers[i][2] < _IDLE_KEPT_MS]
            # (an output of another class than the library's own, as a later one of a batch can be, is asked nothing: that is the program's code, which may wait for
            # a lock that the calling thread holds. nbytes: a tensor has it since PyTorch 2.1)
            known = all([type(o).__module__.split('.')[0] in _IDLE_FROM for o in outs])
            short = known and which and sum([o.nbytes if hasattr(o, 'nbytes') else o.numel() * o.element_size() for o in outs]) <= _IDLE_KEPT_BYTES
            which = [i for i in which if offers[i][2] < still]
            if short and which:
                return functools.partial(_idle_keep, module, block, which, asked)
            why = (_IDLE_OTHERS_RUN if short else 'other threads are there, and ' +
                   ('the read is too long for them to stand still' if known else "an output is of a class of the program's own"))
        elif onlyLook:
            # (a piece of CuPy's was taken for it)
            at = block.ptr, block.bytes
            block.put_back()
            block.ptr, block.bytes = at
    except Exception as e:
        block.put_back()
        return _idle_failed(module, e, *asked)
    if got is None:
        return _idle_refused(why, *asked)
    return _idle_lent(module, block, which[got], *asked), ((block.ptr, block.bytes),)


@_lend_noted
def _idle_keep(module, block, which, asked, go):
    # What _idle_lend leaves to a keeper, on that thread (lender.h, which has the answer from go). The library made the GPU's context current, and the capture
    # mode relaxed, only on its own
    offers, look, caller = asked[5], asked[8], asked[9]
    resting = _threads_at_rest.question(caller, _idle_gone)
    if resting is None:
        return _idle_refused('a signal handler is no function of Python\'s', *asked)
    try:
        got, why = pybind11_gpu_relaxed(lambda: _lend_in(block.context, block.keep_torch if module == 'torch' else block.keep_cupy, _IDLE_NAMES[module],
                                                         [offers[i][0] for i in which], caller, look, resting, go))
    except Exception as e:
        if block.code > 0:
            raise
        block.put_back()
        _idle_failed(module, e, *asked)
    else:
        if got is None:
            _idle_refused(why, *asked)
        else:
            _idle_lent(module, block, which[got], *asked)


def _idle_lent(module, block, k, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still):
    # The answer yes: the number of the offer
    if onlyLook:
        del box[:]
    elif _idle_told:
        _idle_notes.append(f'cpp-zarr: a GPU read short of GPU memory (at best {offers[0][0] >> 20} MiB lent): borrowed {block.bytes >> 20} MiB that {_IDLE_NAMES[module]} held idle')
    return k + 1


def _idle_refused(why, box, outs, stream, context, callerContext, offers, part, restReads, onlyLook, caller, still, alone=None):
    # The answer no, and why. (alone: where it is the lender itself)
    del box[:]
    if _idle_told and not onlyLook and why not in (_IDLE_UNREAD, _IDLE_OTHERS_RUN):
        _idle_notes.append(f'cpp-zarr: a GPU read short of GPU memory (at best {offers[0][0] >> 20} MiB lent): nothing borrowed ({why})')
    return {_IDLE_UNREAD: -1, _IDLE_OTHERS_RUN: -2}.get(why, 0)


def _idle_failed(module, e, box, *asked):
    # The answer no where the question ended in an error: out of memory and the like, or a function of the allocator's that is not as known. (Any
    # line may raise it here, the library's own too: no code of the program's runs on this thread)
    if isinstance(e, _IDLE_NOT_KNOWN):
        _idle_shut_off(module, _driver_context()[1], f'{type(e).__name__}: {e}')
    return _idle_refused(f'{_IDLE_NAMES[module]} could not say what it holds idle ({type(e).__name__}: {e})', box, *asked)


@_lend_noted
def _idle_back(box, state, reason):
    # What lend took, back to its allocator, or, where the read's work may still use it, kept until the library says that this work has ended
    # (_Idle.give). Each block leaves box only once that is done. The state decides alone: the binding stores the call's outcome later
    while box:
        box[-1].give(state == _IDLE_MAY_RUN, True)
        del box[-1]


# (by allocator and when the library is to ask: kind, the pause of the reads that borrow from it, is the allocator's place in _IDLE_FROM)
_IDLE_LENDERS = {(m, when): (functools.partial(_idle_lend, m), _idle_back, i, when) for i, m in enumerate(_IDLE_FROM) for when in (0, _IDLE_ALWAYS)}


def _idle_read(call, mem, last):
    # A read whose library call may borrow: call(holder, box), its result as the binding gives it; last[0]: the holder of the call under way
    holder = last[0] = []
    got = call(holder, [])
    asked = got[_IDLE_ASKED]
    if asked[0] or _idle_notes:
        _idle_after(asked, mem)
        _idle_heard()
    return got


def _idle_after(asked, mem):
    # What became of a read's question noted (asked: PyLender::outcome in lender.h), for the next ones into memory such as mem
    global _idle_keeps, _idle_given_up
    if _idle_strange:
        _threads_at_rest.learn([c for codes in [_idle_strange.pop() for _ in range(len(_idle_strange))] for c in codes])
    state, reason, wrong, stuck, unknown, long = asked[0], asked[1], asked[6], asked[7], asked[8], asked[9]
    if asked[10] and not _idle_given_up:
        _idle_given_up = True
        name = _IDLE_NAMES[type(mem).__module__.split('.')[0]]
        late = {1: f". Any memory that it had taken is {name}'s again once that has ended", 2: f". The memory is {name}'s again once that has ended"}.get(asked[10], '')
        _idle_notes.append('cpp-zarr: a GPU read that asked for idle memory waited longer than 1 s for the answer' * (asked[10] == 1) +
                           'cpp-zarr: giving back the idle memory that a GPU read had borrowed took longer than 1 s' * (asked[10] > 1) +
                           ", probably because code of the program's (a finalizer, a hook) waited for the reading thread" + late +
                           '. Reads no longer borrow in this process. (Said once.)')
    if long:
        _idle_keeps = False
        _idle_notes.append('cpp-zarr: a GPU read that borrowed idle memory kept the other Python threads from running for 2 s, then let them run. Reads '
                           'beside other threads no longer borrow in this process. (Said once.)')
    if state == _IDLE_UNUSED and reason in (_IDLE_NOT_GPU, _IDLE_TOO_SMALL):
        _lend_unlendable.add((_lend_device(mem), type(mem)))
    elif state == _IDLE_UNUSED and reason == _IDLE_OTHER_CONTEXT or state in (_IDLE_USED, _IDLE_AGAIN) and _lend_misfits:
        # (from an allocator's cache in a program that has two: see _lend_refused_scratch)
        kind = _lend_device(mem), type(mem), _lend_context_of(mem)
        if state == _IDLE_UNUSED:
            _lend_misfits[kind] = _lend_misfits.get(kind, 0) + 1
        else:
            _lend_misfits.pop(kind, None)
    wrong = wrong or ''
    if unknown or stuck:
        # (else every further read that is short would lose a block)
        _idle_shut_off(type(mem).__module__.split('.')[0], _lend_device(mem),
                       wrong + ('; what the read had borrowed could not be given back, and stays in use until the process ends' if stuck else ''))
    elif _idle_told and wrong:
        _idle_notes.append(f'cpp-zarr: a GPU read short of GPU memory could not borrow idle memory ({wrong})')
    elif _idle_told and state in (_IDLE_UNUSED, _IDLE_AGAIN):
        _idle_notes.append(f"cpp-zarr: what a GPU read had borrowed was of no use to it (state {state}, reason {reason}: GpuZarrScratch's)")
    elif _idle_told and reason == _IDLE_OTHERS and '/proc/' in pybind11_threads_why_not():
        # (what the others lose is never known then, and no look at them says so)
        _idle_notes.append(f'cpp-zarr: a GPU read short of GPU memory: nothing is borrowed beside other threads: {pybind11_threads_why_not()}')


def _idle_heard():
    # On the calling thread, with nothing out: what is noted said
    while True:
        try:
            text = _idle_notes.pop(0)
        except IndexError:
            # (another thread's read said the last one)
            return
        if type(text) is tuple:
            _idle_warn(*text)
        else:
            _idle_say(text)


# ---- end of the part shared with cpp-tiff


def _read_gpu(requests, order, num_threads, stream):
    # requests: (file_name, start_coords, end_coords, out) with out GPU memory: one GPU batch for
    # each order the outputs have (C or F), each a call of the library's of its own. One that is short of GPU memory borrows idle memory
    # by itself in the middle of it where CPPZARR_GPU_LEND is not set (_idle_lend)
    _find_nvcomp()
    off = _lend_off
    if off is None:
        off = _lend_env()
    # (each order's group: its requests, its first output, which its GPU memory is lent for, and its outputs' bytes
    # (not counted for a batch with lending off))
    groups = {}
    for file_name, start, end, out in requests:
        ptr, typestr, shape, c, f = _cuda_array(out)
        if order == 'C' and not c or order == 'F' and not f:
            raise Exception(f"out must be {order}-contiguous for order '{order}'")
        if order is None and not (c or f):
            raise Exception('out must be C- or F-contiguous')
        o = order or ('C' if c else 'F')
        g = groups.get(o)
        if g is None:
            g = groups[o] = [[], out, 0]
        g[0].append((file_name, [int(v) for v in (start if start is not None else [0, 0, 0])],
                     [int(v) for v in (end if end is not None else [0, 0, 0])], ptr, typestr, list(shape)))
        if not off:
            g[2] += math.prod(shape) * (2 if typestr == 'bfloat16' else int(typestr[2:]))
    # (outs: what the binding keeps when the read's work may still write into the outs: all of them, the arrays made for
    # gpu=True included)
    outs = [out for _, _, _, out in requests]
    if stream is None:
        # (the first out's stream, its library's current one or what its __cuda_array_interface__ names; the others'
        # work waited for first, on the GPU. None of the outs' current streams may be being captured, nor be the legacy
        # default stream beside a capture that forbids it: checked before anything asks or queues on them; _check_outs,
        # written out here as it runs at every call)
        # (keys: each out's _library_key, asked once for the checks and the streams)
        keys = [_library_key(out) for out in outs]
        checked = set()
        for out, key in zip(outs, keys):
            if key is None or key in checked:
                continue
            checked.add(key)
            refused = _check_library_stream(key[0], out.device, 'read', out)
            if refused is not None:
                raise refused
        if len(outs) == 1:
            # (one out: its stream is only looked up, nothing is queued or allocated, so the thread's capture mode stays)
            try:
                handle = _read_stream(outs[0])
            except GpuError:
                raise
            except Exception as e:
                if _from_gpu_library(e):
                    raise _library_error('the stream to read on could not be found', e) from e
                raise
        else:
            handle = _gpu_library_call('the stream to read on could not be found', lambda: _default_read_stream(outs, keys),
                                       relaxed=True)
    else:
        handle = _stream_handle(stream)
        if not off:
            _check_given(handle, outs[0], 'read on given')
    # (last: the holder of the last library call begun, where the binding puts the marker before it enters the library
    # and the outcome after it: anything that escapes with the marker alone leaves the outs kept here (_lost_unknown);
    # with an outcome, the binding has kept them itself when it says the work may still run)
    last = [None]
    threads = _threads(num_threads)
    try:
        for o, (reqs, mem, nbytes) in groups.items():
            # GPU memory lent to the call (see "GPU memory lent to GPU reads and writes"), decided here with nothing else
            # looked for: off (CPPZARR_GPU_LEND=0: the binding called as through 1.9.0, lend -1), or a call of a kind known
            # to need less than _LEND_MIN (one lookup: lend 1, the library's own kept buffers). Anything else, and a small
            # call that failed, is the slow path's (_lent_call)
            small = failed = lender = None
            paused = False
            if off:
                # (not set: who lends it idle memory where it is short)
                lend = -1
                if _idle_on:
                    lender = _idle_lender(mem, stream is not None)
            else:
                small = ('r', type(mem), nbytes.bit_length())
                key = _lend_small.get(small)
                lend = 1 if key is not None else None
                if _lend_inside and _get_ident() in _lend_inside:
                    # (made inside one of the wrapper's own requests of an allocator: _lent_call's nested case)
                    lend = None
                elif (lend is None and not _lend_lenders and 'torch' not in sys.modules and 'cupy' not in sys.modules and
                        type(mem).__module__.split('.')[0] not in ('torch', 'cupy')):
                    # (memory no allocator could lend to: neither PyTorch's nor CuPy's, with no lender, torch or cupy in
                    # the process: the library's own buffers, lend -1, as _lent_call would make it)
                    lend = -1
            # (a small call: with the bit of _lend_nothing_cached, the kind's allocator as its key says, on the memory's
            # own device: the key's is where the kind was first found small. Not found: no bit)
            device = _lend_device(mem) if lend == 1 else None
            if _lend_starved and (small, device) in _lend_starved:
                # (short of GPU memory there beside a cache: lent, see _lend_starved)
                lend = None
            if _lend_vain and lend != -1 and not (_lend_inside and _get_ident() in _lend_inside):
                # (lent in vain, see _lend_vain: made here as with CPPZARR_GPU_LEND=0, without the slow path's 0.1 ms; once the pause is
                # over, or where it fails so for want of GPU memory, the slow path's)
                vain = _lend_vain.get((small, device if device is not None else _lend_device(mem)))
                if vain is not None:
                    paused = time.monotonic() < vain[0]
                    lend, device = -1 if paused else None, None
            if lend is not None:
                if device is not None:
                    lend |= _lend_nothing_cached(device, (key[1],))
                if lender is None:
                    holder = last[0] = []
                    got = pybind11_read_zarr_gpu(reqs, o, threads, handle, lend, 0, 0, holder, outs, _kept_after_lost_work)
                else:
                    got = _idle_read(lambda holder, box: pybind11_read_zarr_gpu(
                        reqs, o, threads, handle, lend, 0, 0, holder, outs, _kept_after_lost_work, lender, box), mem, last)
                err, needed = got[0], got[1]
                if device is not None and len(got) > 4 and got[4]:
                    _lend_nothing_refresh(device, (key[1],))
                    if lend == 1:
                        _lend_starve(small, device)
                elif lend == 1 and not err and device is not None and len(got) > 5 and got[5]:
                    _lend_was_tight(small, device)
                elif _lend_tights:
                    _lend_tights.pop((small, device), None)
                if not err:
                    if 0 < lend < 16 and needed >= _LEND_MIN:
                        _lend_grew(small, needed, got[3] if len(got) > 3 else 0)
                    # (one truth test while nothing is paused or kept: see _lend_done)
                    if _lend_lost or _lend_kept:
                        _lend_check(mem, None) if _idle_on else _lend_done(mem)
                    continue
                if off or lend < 0 and not (paused and not _work_may_run(err) and
                                            (_lend_short(err, False) or _START_STRICT in err and _STRICT in err)):
                    if (_lend_lost or _lend_kept) and not _work_may_run(err):
                        _lend_check(mem, None) if _idle_on else _lend_done(mem)
                    if _work_may_run(err):
                        # (its GPU paused, as _lent_call would, lending on or off: see _gpu_lost_work)
                        _lend_lose_of(mem)
                    raise _LibraryError(err + _lend_advice(err) if off else err)
                if lend == 1 and device is not None and _lend_short(err, False):
                    _lend_starve(small, device)
                failed = (err, needed) if not paused else ()
            _lent_slow_read(reqs, o, threads, handle, outs, mem, nbytes, small, failed, stream, last)
        last[0] = None
    except _LibraryError as e:
        # (when the read's GPU work may still write into the outs, the binding has kept them (outs), so that no pool hands
        # their memory on: those of PyTorch and CuPy until the library reports that GPU clear of such work, _lend_clear)
        if _work_may_run(str(e)):
            _lend_kept_memory(outs, last)
        last[0] = None
        _raise_gpu_error(e)
        raise RuntimeError(str(e)) from None
    except BaseException as e:
        if _lost_unknown(last[0], e):
            _kept_after_lost_work.extend(outs)
        _lend_escaped(last, outs)
        last[0] = None
        raise
    finally:
        # (the holder still there: an interrupt came before the handler above was done. One pending as the binding raises
        # comes at the handler's first step, and would leave the outs kept and their GPU not paused)
        if last[0]:
            if len(last[0]) == 1:
                _kept_after_lost_work.extend(outs)
            _lend_escaped(last, outs)


def _lent_slow_read(reqs, o, threads, handle, outs, mem, nbytes, small, failed, stream, last):
    # _read_gpu's slow path (_lent_call) for one order group. recheck: the wrapper's own stream and capture checks, run
    # again after a wait in line: given no stream, the current stream of each library among the outs; given one, that
    # stream
    if stream is None:
        def recheck():
            _check_outs(outs)
    else:
        def recheck():
            _check_given(handle, outs[0], 'read on given')

    lender = []

    def ask():
        lender.append(_idle_lender(mem, stream is not None, _IDLE_ALWAYS))

    def run(lend, ptr, nb, holder):
        last[0] = holder
        who = lender.pop() if lender else None
        if who is None:
            return pybind11_read_zarr_gpu(reqs, o, threads, handle, lend, ptr, nb, holder, outs, _kept_after_lost_work)
        got = pybind11_read_zarr_gpu(reqs, o, threads, handle, lend, ptr, nb, holder, outs, _kept_after_lost_work, who, [])
        _idle_after(got[_IDLE_ASKED], mem)
        return got
    _lent_call(run, mem, 'r', nbytes, handle, stream is not None, recheck, small, failed, ask=ask)


# The phrases of an error after which a GPU read's or write's work may still run (a timeout, or a CUDA error while
# waiting for it), and the memory that work may still use, kept for the life of the process
_WORK_MAY_RUN = ('its work may still write into out', 'its work may still read the data')
_kept_after_lost_work = []

# The start of the library's errors of a GPU read or write that failed because the GPU path could not run
# (CPPZARR_GPU_ERROR_PREFIX in gpureadzarr.h)
_GPU_ERROR_PREFIX = 'GPU: '
# The library's errors of a first GPU read or write on a GPU where the driver finds no memory for the library's kernels, and what is said
# with them. (It must be free on the device: no block of PyTorch's or CuPy's serves it, so that nothing is lent for it)
_KERNELS_SHORT = (_GPU_ERROR_PREFIX + 'cuModuleGetFunction: out of memory', _GPU_ERROR_PREFIX + 'The GPU kernels could not be loaded (out of memory')
_KERNELS_ADVICE = ("; the library's kernels, which a process loads once on each GPU, need memory that is free on the GPU itself: make the "
                   "process's first GPU read or write (a small one is enough) before the program fills the GPU, or have the memory that "
                   "PyTorch or CuPy cache given back before it (torch.cuda.empty_cache(), cupy.get_default_memory_pool().free_all_blocks())")


class GpuError(RuntimeError):
    """A GPU read or write (read_zarr, read_zarr_batch or write_zarr with GPU memory) that failed because the GPU
    path could not run: no NVIDIA driver or GPU, a GPU older than compute capability 7.0, a child made by fork()
    after the parent used CUDA, a CUDA error, too little GPU memory (a write then goes
    through host memory where it can) or pinned host memory, nvCOMP failing to run, its GPU work not finished within
    CPPZARR_GPU_TIMEOUT (or a wait for it that ended in a CUDA error), the work of an earlier
    call that timed out still running on that GPU ("the GPU is still running the work of an earlier call that timed
    out, so GPU reads and writes cannot run until it ends": such calls on that GPU fail at once, touching no GPU
    memory, until it ends, while those on other GPUs go on; if it never does, only a new process frees that GPU's
    path), CPPZARR_GPU_STRICT=1 with nvCOMP not usable (a CUDA 13 build on an unsupported GPU
    or driver among them), a stream that cannot be followed beside a CUDA graph capture (the stream being captured, or
    the legacy default stream while a stream that is not non-blocking is being captured, a read's default stream, out's
    library's current one, among them; for a write, also the data's library's current stream being captured, as inside
    torch.cuda.graph, or being the legacy default stream then when the write would copy the data on it: nothing was
    queued, and the capture is as it was), out's or the data's __cuda_array_interface__
    naming stream 0, a negative number or a bool (a read or write given no stream), a
    region beyond the GPU path's own size limits, or CuPy's or PyTorch's own failures in the
    wrapper (making the CuPy array for gpu=True, reading out's or the data's __cuda_array_interface__, finding or
    waiting for the outs' or the data's streams). The same data read or written on the CPU may well work. Errors about the data (a damaged chunk, a
    file that cannot be read) and the arguments stay plain RuntimeErrors or Exceptions, but damaged data that makes
    nvCOMP fail with a CUDA error or hang comes back as a GpuError. The message starts with 'GPU: '.
    work_may_still_run: True when the call returned while its GPU work may still run (the message says "its work
    may still write into out" or "its work may still read the data"): that work may still write into out (a read)
    or read the data (a write), which cppzarr then keeps alive (a PyTorch tensor or CuPy array until the library reports
    no such work left in any CUDA context of that GPU, asked after later calls there; other GPU memory, and after an
    interrupt, for the life of the process); a caller must not reuse that out or change that data, so that a retry on the CPU needs a new output.
    False otherwise.
    "GPU: Not enough GPU memory ..." ends with "if PyTorch or CuPy holds memory idle on this GPU, CPPZARR_GPU_LEND=1 ..."
    when either is loaded (whether it holds any is not looked up): see README.md before setting it.
    With CPPZARR_GPU_LEND=1, that error of a call that borrows GPU memory (a read into or a write from a PyTorch tensor or
    a CuPy array, or other GPU memory where the process uses PyTorch's or CuPy's allocator on that GPU; a small call kept
    on the library's own buffers too) comes after the call was run once more in its turn, once no other borrowing call
    was under way on that GPU, lent as much GPU memory as it needed, else none (an allocator that refuses gives back
    what it caches first); the message ends with what the allocators refused and what was lent. Such a call whose
    nvCOMP start (once for each nvCOMP codec, GPU and process) or setup (at most once a second for each GPU) the library
    found short of GPU memory is made again first, after its allocators gave what they cache on that GPU back to the
    device (unless a call's timed-out work may still run on a GPU of the process): that request is never raised. A call that
    found no memory on the GPU for the library's kernels is made again too, once, after such a give-back (at most one a second for each GPU)."""

    def __init__(self, message):
        super().__init__(message)
        self.work_may_still_run = any(p in message for p in _WORK_MAY_RUN)


def _from_gpu_library(e):
    # Whether an exception came from CuPy or PyTorch (or the CUDA they use): no GPU, out of GPU memory, a child made by
    # fork() after the parent used CUDA, ...
    return (type(e).__module__.split('.')[0] in ('cupy', 'cupy_backends', 'torch') or
            (isinstance(e, RuntimeError) and 'CUDA' in str(e)))


def _library_error(what, e):
    # The GpuError for an error e of CuPy or PyTorch (what: what could not be done); after one that ends the CUDA context it says, in the
    # library's own words, that only a new process can use the GPU (by the error's number, CuPy's status and PyTorch's error_code, or its text)
    code = getattr(e, 'status', getattr(e, 'error_code', None))
    ended = pybind11_gpu_ended_text(code if isinstance(code, int) and code > 0 else -1, str(e))
    return GpuError(f'{_GPU_ERROR_PREFIX}{what} ({type(e).__name__}: {e}){ended}')


def _gpu_library_call(what, call, relaxed=False):
    # call() (CuPy's or PyTorch's work before or around a GPU read or write), its failures from the GPU library
    # raised as GpuError (nothing of the library ran: work_may_still_run False), others as they are.
    # relaxed (for calls on GPU memory that allocate or wait: making gpu=True's array, copying or converting the
    # data to write): with the thread's CUDA stream capture mode relaxed, as the library's own CUDA calls run. While
    # another thread captures a CUDA graph in global mode (torch.cuda.graph's default), CUDA refuses a thread in the
    # default mode such calls and invalidates the capture; the call is part of this read or write, not of that graph.
    # (relaxed by C code around the whole: between a relax and a restore of Python's own, an interrupt could skip the second)
    try:
        return pybind11_gpu_relaxed(call) if relaxed else call()
    except GpuError:
        raise
    except Exception as e:
        if _from_gpu_library(e):
            raise _library_error(what, e) from e
        raise


def _raise_gpu_error(e):
    # e (a RuntimeError from the library) raised again as a GpuError when its message says the GPU path could not run
    message = str(e)
    if message.startswith(_GPU_ERROR_PREFIX):
        raise GpuError(message + (_KERNELS_ADVICE if message.startswith(_KERNELS_SHORT) else '')) from None


# The threads that run batches of reads, one pool per number of threads each read uses:
# a thread keeps its OpenMP team at one size (OpenMP runtimes end and recreate threads
# when a thread's team changes size, which made small reads several times slower)
_pools = {}
_pools_lock = threading.Lock()
_pools_pid = os.getpid()


def _pool(threads_per_read, workers):
    # A pool for reads of threads_per_read threads each, with at least workers threads (and as many
    # as the process has CPUs)
    global _pools_pid
    with _pools_lock:
        # (a forked child has the pools but none of their threads: it makes its own)
        if os.getpid() != _pools_pid:
            _pools.clear()
            _pools_pid = os.getpid()
        pool = _pools.get(threads_per_read)
        if pool is None or pool._max_workers < workers:
            # (a bigger one replaces it: the old one's threads end once no call holds it, so a call
            # still handing reads to it is not cut short)
            pool = _pools[threads_per_read] = ThreadPoolExecutor(max_workers=max(_cpus(), workers, 1),
                                                                 thread_name_prefix=f'cppzarr{threads_per_read}')
        return pool


_openers = [None, None]

# A batch's openers at once (see read_zarr_batch), each opening one array at a time
_OPENERS = 4

# An array's metadata that one of a batch's reads or openers is reading (in the batch's opened)
_OPENING = object()


class _OpenFailed:
    # The error an array's metadata could not be read with, for each of the batch's reads of it to raise
    __slots__ = ('error',)

    def __init__(self, error):
        self.error = error


def _opener():
    # The pool that opens a batch's arrays ahead of their reads, one for each process (a forked child
    # makes its own): _OPENERS threads, which mostly wait for the storage (with 16, batches of single time
    # points of many arrays read from the page cache were up to 1.12 times as slow, its threads taking
    # turns on the CPUs with the reads)
    with _pools_lock:
        if _openers[0] is None or _openers[1] != os.getpid():
            _openers[0], _openers[1] = ThreadPoolExecutor(max_workers=_OPENERS, thread_name_prefix='cppzarr_open'), os.getpid()
        return _openers[0]


# The wait for the storage of the process's last batch of reads of one thread each from network storage,
# as a share of their CPU time (None before the first): a batch starts with as many readers as that calls
# for, not with one a thread, whose first round of reads would wait (a batch of 64 at 16 threads, all of
# it); a batch that waits otherwise than the one before adds or ends readers as it goes
_wait_share = [None]


# Elements a read's thread works on in a batch: reads of up to this many use one thread each,
# and larger ones a thread per this many, so that a batch of many reads runs more of them at
# once, each with fewer threads (a read's own fixed costs, its files' opening and the wait for
# its first bytes, then overlap with the other reads'): cold batches of 32 and 128
# hypercubes (64M uint16 elements) read from an NFS server on 16 cores 2.0-2.2 times as fast
# with 2 threads a read (8 reads at once) as with 8 (2 at once), as fast as with 64 threads, in
# less CPU time
_ELEMENTS_PER_THREAD = 32 << 20

# Reads of more than one thread each run at most half of a batch at once (but two), so that the
# batch takes at least two rounds of them: in one, it waits for its slowest read (8 hypercubes from
# the page cache took 1.13 times as long with all 8 at once). Smaller reads, whose time goes more to
# waiting for the storage, all run at once as the threads allow. Only where all at once would give
# each read at most _LEAST_ROUNDS_THREADS threads: a read of more shares its own work out over them,
# and half the batch at once doubled its threads instead (4 hypercubes of 128 MiB read with 24 and 48
# threads, two at a time with 12 and 24 threads each, took 1.2-1.4 times as long as all four at once
# with 6 and 12 each, from NFS storage on 24- and 48-core nodes, cold and from the page cache).
_LEAST_ROUNDS = 2
_LEAST_ROUNDS_THREADS = 4


def _reads_per_thread():
    # CPPZARR_BATCH_READS_PER_THREAD (3 when unset or not a number; at least 1)
    v = os.environ.get('CPPZARR_BATCH_READS_PER_THREAD')
    try:
        return max(1, int(v)) if v else 3
    except ValueError:
        return 3


# Reads of one thread each (of up to _ELEMENTS_PER_THREAD elements, such as single time points) from
# network storage run up to this many at once for each of a batch's threads, as many as their waiting
# for the storage calls for: such a read waits for the server before its chunks arrive (over NFS about
# 1 ms for a shard's index, then for its first bytes), and meanwhile its thread has nothing to decode;
# from the page cache it hardly waits, and more reads than threads would only take turns on the CPUs.
# A batch starts with as many as the wait of the batch before called for (the first: one a thread) and,
# once as many reads as it has threads have ended, keeps threads x (CPU + 2 x wait) / CPU of them going
# (the reads' own time neither on a CPU nor waiting for one, as the library measures it: Linux), at most
# half the batch at once: cold batches of 512 single time points of training data read over NFS
# with 16 threads of a B200 node, 11 of an array as a training loader's batches are or each of another,
# 1.3-1.5 times as fast as one at once a thread (each array's metadata read once in both). Only in a
# batch that has had data fetched from the storage, and where more at once have read faster (see
# _trials). Elsewhere, and in batches of bigger reads, one at once a thread.
_READS_PER_THREAD = _reads_per_thread()


# Reads of one thread each from network storage wait for the storage at least this share of their CPU time
# before a batch runs more of them at once than it has threads (see _readers_wanted)
_LEAST_WAIT_SHARE = 0.5


def _process_read_bytes():
    # The bytes this process has had fetched from its storage so far (Linux: /proc/self/io; the NFS client
    # counts what it fetches from the server, and nothing for reads the page cache serves), or None where
    # that cannot be read
    try:
        fd = os.open('/proc/self/io', os.O_RDONLY)
        try:
            text = os.read(fd, 1024)
        finally:
            os.close(fd)
        for line in text.split(b'\n'):
            if line.startswith(b'read_bytes:'):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


# Whether more readers than threads help the process's batches, for each batch size (number of requests):
# a batch that runs them is compared, in bytes fetched from the storage a second, with the last batch of
# that size that did not (not the process's first of it, which also starts the pools' threads), and they
# are kept while it reads at least _EXTRA_GAIN times as fast; else they are left off for _EXTRA_OFF
# batches of that size and tried again, and kept, tried against a batch without them every _EXTRA_ON
# (cold batches only; where the bytes fetched cannot be read, they are not tried, only called for). Cold
# batches of 64 single time points of one array read with every core of a 24-core node, 32 at once (24
# threads), took 1.08-1.12 times as long as 24 at once, where on a B200 node's 16 cores 32-48 at once
# read batches of single time points of the training data 1.2-1.5 times as fast as 16.
_EXTRA_GAIN, _EXTRA_OFF, _EXTRA_ON = 1.1, 32, 64
_trials = {}
_trials_lock = threading.Lock()


def _batch_forked():
    # (a forked child has none of the parent's other threads: a lock that one of them held as the process forked would stay
    # held in the child, whose first batch would wait for it for good; new ones)
    global _pools_lock, _trials_lock
    _pools_lock = threading.Lock()
    _trials_lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_batch_forked)


def _extras_allowed(size):
    # Whether a batch of size requests may run more readers than threads (see _trials)
    with _trials_lock:
        t = _trials.get(size)
        if t is None:
            if len(_trials) >= 64:
                _trials.clear()
            t = _trials[size] = ['first', 0.0, 0]
        return t[0] in ('try', 'on')


def _extras_learn(size, used, rate):
    # A cold batch of size requests has ended, having run more readers than threads (used) or not, at
    # rate bytes fetched a second
    with _trials_lock:
        t = _trials.get(size)
        if t is None:
            return
        state = t[0]
        if state == 'first':
            t[0] = 'measure'
        elif state == 'measure':
            t[0], t[1] = 'try', rate
        elif state == 'try':
            if not used:
                # (its reads did not call for more: a later baseline)
                t[1] = rate
            elif rate >= _EXTRA_GAIN * t[1]:
                t[0], t[2] = 'on', _EXTRA_ON
            else:
                t[0], t[2] = 'off', _EXTRA_OFF
        else:
            if state == 'off':
                t[1] = rate
            t[2] -= 1
            if t[2] <= 0:
                t[0] = 'try' if state == 'off' else 'measure'


def _readers_wanted(threads, most, cpu, wait):
    # How many reads of one thread each to keep going, from the CPU time and the wait for the storage of
    # those done: one a thread while they wait less than half their CPU time (from the page cache, where
    # the NFS client still asks the server about each file it opens: more readers then only took turns
    # on the CPUs, a warm batch of clustered single time points 1.12 times as slow with 20 readers on 16
    # threads), else threads x (CPU + 2 x wait) / CPU, at most most (twice the wait: reads that wait the
    # same on average do not all wait at once, and as many as would just cover the average read cold
    # time points over NFS 1.15 times as slow as at 3 a thread)
    if wait < _LEAST_WAIT_SHARE * cpu:
        return threads
    return max(threads, min(most, math.ceil(threads * (cpu + 2 * wait) / max(cpu, 1e-9))))


def _read_ahead_threads():
    # CPPZARR_READ_AHEAD_THREADS, as the library reads it (64 when unset)
    v = os.environ.get('CPPZARR_READ_AHEAD_THREADS')
    if not v:
        return 64
    try:
        return max(0, int(v))
    except ValueError:
        return 0


# Batches of more threads than this split as 1.7.3's did: a thread per 8M elements, as many reads at
# once as the threads allow. Their reads do not read ahead (the library's reads do not while the
# process's reads have more threads than CPPZARR_READ_AHEAD_THREADS), and without it hypercubes read
# 2 threads at a time with a B200 node's 128 cores took 1.4 times as long as 8 at a time.
_READ_AHEAD_THREADS = _read_ahead_threads()
_ELEMENTS_PER_THREAD_MANY = 8 << 20


def _region_elements(file_name, start_coords, end_coords):
    # The number of elements a request reads (for the whole array, from its metadata)
    if start_coords is not None and end_coords is not None and any(end_coords):
        return int(np.prod([int(e) - int(s) for s, e in zip(start_coords, end_coords)], dtype=np.float64))
    for f in ('.zarray', 'zarr.json'):
        path = os.path.join(file_name, f)
        if os.path.isfile(path):
            with open(path) as h:
                shape = json.load(h)['shape']
            stop = [int(e) for e in end_coords] if end_coords is not None and any(end_coords) else shape
            begin = [int(s) for s in start_coords] if start_coords is not None else [0] * len(shape)
            return int(np.prod([e - s for s, e in zip(begin, stop)], dtype=np.float64))
    return 0


def read_zarr_batch(requests, order=None, num_threads=None, stream=None, gpu=False):
    # Read many regions at once, as reading them one after another with read_zarr does,
    # but with the reads overlapping (the GIL is released while reading): the way to
    # read a batch of regions, from one array or many, when each is small or the
    # storage is slow. requests: a list of (file_name, start_coords, end_coords) or
    # (file_name, start_coords, end_coords, out); start_coords and end_coords may be
    # None (the whole array) and out None (a new array). Returns the arrays, in the
    # order of the requests.
    # num_threads: the threads the batch uses (by default, as for read_zarr,
    # OMP_NUM_THREADS, or every CPU this process may run on). Each read gets a thread per
    # 32M elements it reads (at least one, at most all of them; with more threads than
    # CPPZARR_READ_AHEAD_THREADS, 64, a thread per 8M), and as many reads as the threads
    # allow run at once (with fewer reads than that, the threads are shared out among them;
    # reads of one thread each from network storage, up to CPPZARR_BATCH_READS_PER_THREAD, 3,
    # at once a thread, as their wait for the storage calls for). Each array's metadata is read
    # once for the batch, however many of its regions the batch reads.
    # Into GPU memory (every out a CuPy array, a PyTorch tensor on a CUDA device, or an array
    # with __cuda_array_interface__, all on one GPU): the chunks' stored bytes are read on the
    # host (files that wait on the storage with at least 128 threads at once, files in memory
    # with few; num_threads threads prepare them) and decompressed on the GPU (nvCOMP: pip install
    # "cpp-zarr[gpu]"; without it on the CPU, see gpu_nvcomp_version), all of the batch's at once, with the GPU work after the work on
    # stream (a PyTorch or CuPy stream, or a CUDA stream handle), done when this returns. By default stream
    # is the first out's stream as read_zarr picks it, and the work queued on the other outs' streams is
    # waited for first, on the GPU (an event on each). Bigger batches use the GPU better. gpu=True reads the requests without
    # an out into new CuPy arrays on the current CUDA device (see read_zarr).
    requests = [tuple(r) + (None,) * (4 - len(r)) for r in requests]
    if any(len(r) != 4 for r in requests):
        raise Exception('Each request is (file_name, start_coords, end_coords) or (file_name, start_coords, end_coords, out)')
    requests = [(_path(r[0]),) + r[1:] for r in requests]
    if not requests:
        return []
    if gpu:
        # (the outs given checked first, one in the other byte order refused, before CuPy makes any array)
        for r in requests:
            if r[3] is not None:
                _cuda_array(r[3])
        new = [i for i, r in enumerate(requests) if r[3] is None]
        for i, a in zip(new, _new_gpu_arrays([requests[i][:3] for i in new], order, stream is None, stream) if new else []):
            requests[i] = requests[i][:3] + (a,)
    on_gpu = [r[3] is not None and _is_gpu_memory(r[3]) for r in requests]
    if gpu or any(on_gpu):
        if not all(on_gpu):
            raise Exception('A batch reads into GPU memory or into host memory, not both: give every request a GPU out '
                            '(or none, with gpu=True)')
        # (a missing array is reported when its metadata is read, the batch's arrays' at once)
        _read_gpu(requests, order, num_threads, stream)
        return [r[3] for r in requests]
    total = _threads(num_threads) or pybind11_default_threads()
    sizes = sorted(_region_elements(r[0], r[1], r[2]) for r in requests)
    many = total > _READ_AHEAD_THREADS
    per_read = min(total, max(1, round(sizes[len(sizes) // 2] / (_ELEMENTS_PER_THREAD_MANY if many else _ELEMENTS_PER_THREAD))))
    at_once = max(1, min(len(requests), round(total / per_read)))
    if per_read > 1 and _LEAST_ROUNDS > 1 and not many and total // at_once <= _LEAST_ROUNDS_THREADS:
        at_once = min(at_once, max(2, -(-len(requests) // _LEAST_ROUNDS)))
    # (reads of more than one thread each share the threads evenly, or run one at a time: 4
    # hypercubes read 3 and 2 threads a read, two at a time, took 1.2 times as long with 5 threads as
    # one at a time, from the page cache and three NFS servers; the read with fewer threads
    # ends the batch)
    while per_read > 1 and at_once > 1 and total % at_once and not many:
        at_once -= 1
    # (the threads split as evenly as they go: some reads may get one more)
    threads = [total // at_once + (i < total % at_once) for i in range(at_once)]
    if order not in (None, 'F', 'C'):
        raise Exception(f"order must be 'F', 'C' or None, not {order!r}")
    # (reads of one thread each from network storage: up to _READS_PER_THREAD at once a thread, as
    # their waiting for the storage calls for)
    most = len(threads)
    if (per_read == 1 and not many and _READS_PER_THREAD > 1 and len(requests) > total
            and pybind11_read_times_available() and pybind11_on_network(requests[0][0])):
        # (and at most half the batch at once, but the threads: all of it at once, the batch waits for
        # its slowest read, which no other read overlaps any more, where more reads at once only shared
        # out the same bandwidth: 64 single time points read cold with 24 threads, all 64 at once, were
        # up to 1.18 times as slow)
        most = min(len(requests), total * _READS_PER_THREAD, max(total, -(-len(requests) // _LEAST_ROUNDS)))
    results = [None] * len(requests)
    taken = [0]
    lock = threading.Lock()
    failed = []
    # (each array's metadata read once for the batch, by whichever comes to it first: its first read, or
    # one of the batch's openers, which open the arrays of the next requests in their order, up to
    # `window` requests past the reads; the batch's other reads of it wait for that, and it is dropped
    # after its last read. All opened before the reads, a batch of many arrays waited for the slowest;
    # opened only by the reads, a batch's reads of one array, which come together, all waited for it at
    # once. An array that is not there fails the reads that need it. Kept in one dict and waited for on
    # one condition, so that a batch makes few objects: with a Future an array and a task a request,
    # each batch of 64 single time points of 64 arrays made Python's garbage collector run twice, and
    # in a process holding many objects a collection of its older generation took twice as long as a
    # batch)
    opened = {}
    left = {}
    for r in requests:
        left[r[0]] = left.get(r[0], 0) + 1
    asked = [0]
    openers = [0]
    window = 4 * most
    opener_tasks = []
    arrived = threading.Condition(lock)

    def open_one(path):
        try:
            v = pybind11_open_zarrs([path])[0]
        except BaseException as e:
            v = _OpenFailed(e)
        with lock:
            opened[path] = v
            arrived.notify_all()
        return v

    def opener():
        # (opens the arrays of the next requests that no read or opener has come to, until `window`
        # requests past the reads)
        while True:
            with lock:
                end = min(taken[0] + window, len(requests))
                while asked[0] < end and (requests[asked[0]][0] in opened or not left[requests[asked[0]][0]]):
                    asked[0] += 1
                if failed or asked[0] >= end:
                    openers[0] -= 1
                    return
                path = requests[asked[0]][0]
                asked[0] += 1
                opened[path] = _OPENING
            open_one(path)

    def start_openers(n):
        # (without the lock: a pool starting threads waits for each to start)
        for _ in range(n):
            opener_tasks.append(_opener().submit(opener))

    def metadata(path):
        with lock:
            # (the openers end a window past the reads, and start again once the reads are half a
            # window closer; a batch of one array needs none)
            more = 0
            if (openers[0] < _OPENERS and len(left) > 1 and not failed and asked[0] < len(requests)
                    and asked[0] - taken[0] < window // 2):
                more = _OPENERS - openers[0]
                openers[0] = _OPENERS
            v = opened.get(path)
            if v is None:
                opened[path] = _OPENING
        if v is None:
            # (its own array first, the openers after: their threads may still have to start)
            v = open_one(path)
            start_openers(more)
        else:
            start_openers(more)
            if v is _OPENING:
                with lock:
                    v = opened[path]
                    while v is _OPENING:
                        arrived.wait()
                        v = opened[path]
        if isinstance(v, _OpenFailed):
            raise v.error
        return v

    def finished(path):
        with lock:
            left[path] -= 1
            if left[path] == 0:
                opened.pop(path, None)
    # (reads of one thread each from network storage, as many at once as their wait for the storage
    # calls for: from the batches before's to begin with, then the batch's own, once as many reads as
    # it has threads have ended; readers are added, or end after a read, to keep that many going)
    adaptive = most > len(threads)
    done = [0.0, 0.0, 0]
    futures = []
    # (and only once the batch has had data fetched from the storage: reads the page cache serves still
    # wait, the NFS client asking the server about each file they open, and on a B200 node busy with other
    # jobs warm batches of 512 single time points measured waits of half their CPU time, where more readers
    # made them up to 1.27 times as slow; where the bytes fetched cannot be read, as before)
    fetched_before = _process_read_bytes() if adaptive else None
    cold = [fetched_before is None]
    # (and where they have helped batches of this size, see _trials)
    allowed = adaptive and (fetched_before is None or _extras_allowed(len(requests)))
    first = len(threads)
    if allowed and _wait_share[0] is not None:
        first = min(_readers_wanted(total, most, 1.0, _wait_share[0]), len(requests))
    running, peak = [first], [first]

    def fetched():
        # (whether the process has had bytes fetched from its storage since the batch began)
        now = _process_read_bytes()
        return now is None or now > fetched_before

    def reader(each):
        # (each task takes the next request until none are left, a read has failed, or fewer readers are
        # called for)
        while not failed:
            with lock:
                i = taken[0]
                taken[0] += 1
            if i >= len(requests):
                return
            file_name, start, end, out = requests[i]
            try:
                # (as read_zarr reads, from the array's metadata read once for the batch)
                results[i] = pybind11_read_zarr_opened(metadata(file_name), list(start) if start is not None else [0, 0, 0],
                                                       list(end) if end is not None else [0, 0, 0], order or '', each, out, adaptive)
            except BaseException:
                failed.append(True)
                raise
            finished(file_name)
            if adaptive:
                cpu, waited = pybind11_last_read_times()
                # (asked without the lock, until the batch has had data fetched)
                now_cold = cold[0] or (allowed and done[2] + 1 >= total and fetched())
                more = 0
                with lock:
                    if waited >= 0:
                        done[0] += cpu
                        done[1] += waited
                    done[2] += 1
                    cold[0] = cold[0] or now_cold
                    if done[2] >= total and not failed:
                        want = min(_readers_wanted(total, most, done[0], done[1]), running[0] + len(requests) - taken[0])
                        if not cold[0] or not allowed:
                            want = min(want, total)
                        if want > running[0]:
                            more = want - running[0]
                            running[0] = want
                            peak[0] = max(peak[0], want)
                        elif want < running[0]:
                            running[0] -= 1
                            return
                if more:
                    # (started without the lock, which the other readers need meanwhile; the batch waits for
                    # this reader, so it sees them)
                    added = [_pool(1, most).submit(reader, 1) for _ in range(more)]
                    with lock:
                        futures.extend(added)

    try:
        # (the readers submitted without the lock: a pool starting threads waits for each to start,
        # and the readers already started need the lock; a process's first batch of 64 single time points
        # with 24 threads read its first region 10 ms late)
        began = time.perf_counter()
        started = [_pool(each, most).submit(reader, each) for each in (threads if first == len(threads) else [1] * first)]
        with lock:
            futures.extend(started)
        # (a failed read's error is raised once the reads under way have ended; readers started on the
        # way are waited for too)
        while True:
            # (a copy, one step, not the lock: this is the caller's thread, and on Python 3.13 and 3.14 an interrupt
            # inside a comprehension under `with lock` leaves the lock held, for which the readers then wait for good.
            # A reader that starts others adds them before it ends, maybe after the copy: the list has then grown)
            seen = futures.copy()
            pending = [f for f in seen if not f.done()]
            if not pending and len(futures) == len(seen):
                break
            wait(pending)
        took = time.perf_counter() - began
        # (openers no read is left to need, after a failed one, are not started)
        with lock:
            for f in opener_tasks:
                f.cancel()
        for f in futures:
            f.result()
    finally:
        # (reader, which starts readers, holds itself: without this the batch's objects would stay until a
        # garbage collection)
        reader = None
    if adaptive:
        now = _process_read_bytes() if fetched_before is not None else None
        if done[0] > 0:
            # (a batch the page cache served starts the next with one reader a thread)
            _wait_share[0] = done[1] / done[0] if now is None or now > fetched_before else 0.0
        if now is not None and now > fetched_before:
            _extras_learn(len(requests), peak[0] > total, (now - fetched_before) / max(took, 1e-9))
    # (for tests and benchmarks: the last batch's most readers at once, and its measured reads' CPU time
    # and wait)
    global _last_batch
    _last_batch = (peak[0], done[0], done[1])
    return results


_last_batch = (0, 0.0, 0.0)


def _metadata_codec(meta):
    # The compressor of an array's metadata, as write_zarr's cname names it (blosc's cname, else the codec's id or name;
    # 'none' for none), for a lent write's hint key; None when it cannot be told
    try:
        if 'codecs' in meta:
            # (a loop: a function that names itself would be left to the collector, every write)
            codecs = meta['codecs']
            while True:
                c = next((c for c in codecs if c.get('name') not in ('bytes', 'transpose', 'crc32c', 'endian')), None)
                if c is None:
                    return 'none'
                name, conf = c.get('name'), c.get('configuration') or {}
                if name != 'sharding_indexed':
                    return str(conf.get('cname') if name == 'blosc' else name)
                codecs = conf.get('codecs', [])
        comp = meta.get('compressor')
        if comp is None:
            return 'none'
        return str(comp.get('cname') if comp.get('id') == 'blosc' else comp.get('id'))
    except Exception:
        return None


def _metadata_dtype(meta):
    # The element type of an array's metadata (.zarray dtype, or zarr.json
    # data_type), in native byte order; None if NumPy cannot describe it as a
    # number type. bfloat16 is ml_dtypes' type.
    name = meta['dtype'] if 'dtype' in meta else meta['data_type']
    if isinstance(name, str) and name.lstrip('<>|') == 'bfloat16':
        try:
            import ml_dtypes
        except ImportError:
            raise Exception('Writing into a bfloat16 array needs the ml_dtypes package (pip install ml_dtypes)')
        return np.dtype(ml_dtypes.bfloat16)
    try:
        dt = np.dtype(name)
    except Exception:
        return None
    return dt.newbyteorder('=') if dt.kind in 'buifc' else None


def _path(file_name):
    # file_name as the library takes it, for the checks here that look at the array's files before the library is
    # called: on Linux and macOS a leading ~ or ~name expanded to that home folder (as the library expands it, and
    # os.path.expanduser), any other path unchanged
    return file_name if os.name == 'nt' else os.path.expanduser(file_name)


def _existing_format(file_name):
    # The Zarr format of the array at file_name (2 or 3), or None if there is none
    if os.path.isfile(os.path.join(file_name, '.zarray')):
        return 2
    if os.path.isfile(os.path.join(file_name, 'zarr.json')):
        return 3
    return None


def _typestr(dt):
    # A NumPy data type as cpp-zarr names it ('|b1', '<u2', ..., and ml_dtypes' 'bfloat16')
    dt = np.dtype(dt)
    if dt.name == 'bfloat16':
        return 'bfloat16'
    if dt.kind == 'b':
        return '|b1'
    if dt.kind in 'iufc':
        return '<' + dt.kind + str(dt.itemsize)
    raise Exception(f'Unsupported data type: {dt}')


def _gpu_to_host(a):
    # GPU data copied into host memory as a NumPy array (PyTorch's bfloat16 as float32, which holds its values
    # exactly)
    if type(a).__module__.split('.')[0] == 'torch':
        import torch
        t = a.detach()
        if t.dtype == torch.bfloat16:
            t = _on_torch(torch, a.device, t.float)
        return _resolved(_on_torch(torch, a.device, t.cpu)).numpy()
    if type(a).__module__.split('.')[0] == 'cupy' and not np.dtype(a.dtype).isnative:
        # (CuPy copies a big-endian view only when contiguous: swapped on the GPU first)
        a = _cupy_swapped(a)
    if type(a).__module__.split('.')[0] != 'cupy' and hasattr(a, 'get'):
        return a.get()
    import cupy

    def copied():
        # (as a.get(), which makes the array's device current by cudaSetDevice, also when it is, and then the one before)
        c, on = cupy.ascontiguousarray(cupy.asarray(a)), cupy.cuda.get_current_stream()
        host = np.empty(c.shape, dtype=c.dtype)
        refused = False
        try:
            try:
                c.data.copy_to_host_async(host.ctypes.data, c.nbytes, on)
            except Exception:
                refused = True
                raise
        finally:
            # (an interrupt must not free host under the copy. Not for a copy refused beside a capture, which the wait would invalidate)
            if not refused:
                on.synchronize()
        return host
    return _on_cupy(cupy, _device_of(a), copied)


def _convert_values(data, dtype, num_threads=None):
    # Host data converted to the data type dtype as MATLAB converts between classes, as the MATLAB writer converts
    # the data it writes into an array of another type: into integer types rounded to the nearest integer (halves
    # away from zero) and saturated at the type's limits, NaN to 0 (NumPy's astype truncates and wraps around);
    # into bool any nonzero value true; into floating point types rounded to the nearest value. Complex data goes
    # only into complex arrays. (In cpp-zarr, with the call's threads.)
    data = np.asarray(data)
    if data.dtype.kind == 'c':
        if dtype.kind != 'c':
            raise Exception(f'Complex data can only be written into complex64 or complex128 arrays, not {dtype.name}')
        return data.astype(dtype)
    if data.dtype.name in ('float16', 'bfloat16'):
        data = data.astype(np.float32)   # (exactly)
    elif data.dtype.kind not in 'biuf':
        raise Exception(f'Data of the type {data.dtype} cannot be written into an array of {dtype.name}')
    if not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder('='))
    if not (data.flags['C_CONTIGUOUS'] or data.flags['F_CONTIGUOUS']):
        data = np.ascontiguousarray(data)
    out = pybind11_convert_values(data, _typestr(dtype), _threads(num_threads))
    return out.view(dtype) if dtype.name == 'bfloat16' else out


def create_zarr(file_name, shape, dtype, chunks=None, cname='zstd', clevel=1, order=None, dimension_separator=None,
                zarr_format=None, shards=None):
    # Writes only the metadata (.zarray or zarr.json) of a new array of this shape and data type (a NumPy data type
    # or its name; bfloat16 needs ml_dtypes), as write_zarr makes it for data of that shape and type, and no chunks:
    # regions written into it later (write_zarr with start_coords and end_coords) fill it, and what is never written
    # reads as zeros. The options, and their defaults, are write_zarr's. Chunk files already at file_name are left
    # as they are.
    file_name = _path(file_name)
    if zarr_format not in (None, 2, 3):
        raise Exception(f'zarr_format must be 2 or 3, not {zarr_format!r}')
    zarr_format = zarr_format or _existing_format(file_name) or 2
    if shards is not None and zarr_format != 3:
        raise Exception('shards needs zarr_format=3')
    if order is None:
        order = 'C' if zarr_format == 3 else 'F'
    if dimension_separator is None:
        dimension_separator = '/'
    shape = [int(n) for n in shape]
    ndim = len(shape)
    if any(n < 0 for n in shape):
        raise Exception(f'Invalid shape {shape}')
    dt = _metadata_dtype({'dtype': dtype}) if isinstance(dtype, str) else np.dtype(dtype)
    if dt is None:
        raise Exception(f'Unsupported data type: {dtype}')
    if chunks is None:
        chunks = _default_chunks(ndim)
    chunks = [int(c) for c in chunks]
    if len(chunks) < ndim:
        raise Exception(f'chunks has {len(chunks)} values but the array has {ndim} dimensions')
    chunks = chunks[:ndim]
    if shards is not None:
        shards = [int(v) for v in shards]
        if len(shards) < ndim:
            raise Exception(f'shards has {len(shards)} values but the array has {ndim} dimensions')
        shards = shards[:ndim]
        if any(c <= 0 or v % c for v, c in zip(shards, chunks)):
            raise Exception(f'shards {shards} must be a multiple of chunks {chunks} along each axis')
    pybind11_create_zarr(file_name, shape, _typestr(dt), cname, clevel, order, chunks, dimension_separator, zarr_format,
                         shards or [])


def write_zarr(file_name, data, start_coords=None, end_coords=None, cname='zstd', clevel=1, order=None, chunks=None,
               dimension_separator=None, zarr_format=None, shards=None, num_threads=None, stream=None, uuid=True, sparse=True):
    # zarr_format: 2 or 3. By default the format of the array already at file_name,
    # or 2 for a new one. Zarr v3 arrays default to C order and chunk files named
    # c/0/0/0 (order='C', dimension_separator='/'), v2 ones to F order and chunk
    # files in nested folders, 0/0/0 (dimension_separator='/'; '.' names them 0.0.0,
    # all in one folder, which writes much slower on network file systems).
    # shards (Zarr v3 only) is the shard shape: chunks then sets the inner chunks.
    # num_threads: the threads this call uses, as for read_zarr (the GIL is released
    # while writing).
    # data in GPU memory (a CuPy array, a PyTorch tensor on a CUDA device, or another array with
    # __cuda_array_interface__; with CPPZARR_GPU_LEND=1 a write from a tensor or a CuPy array borrows its GPU buffers from
    # that library's allocator, as a read does): the chunks are put together and compressed on the GPU (nvCOMP:
    # pip install "cpp-zarr[gpu]"; without it on the CPU, see gpu_nvcomp_version) and their files written here, with the GPU work after the work on stream
    # (a PyTorch or CuPy stream, or a CUDA stream handle; by default the data's library's current
    # stream, where the work that made the data most likely went, or for other GPU memory the stream its
    # __cuda_array_interface__ names, as for read_zarr; through 1.9.0 such memory was written on the legacy
    # default stream), done when this returns. An error
    # that says "its work may still read the data" (the write's GPU work did not finish within
    # CPPZARR_GPU_TIMEOUT, or the wait for it ended in a CUDA error) returns while that work may still
    # read the data: the data (and any copy made of it here) is then kept, and must not be changed or reused, and so is
    # any GPU memory the write borrowed: a PyTorch tensor's or CuPy array's (and the copy) until the library reports no
    # such work left in any CUDA context of that GPU (asked after later calls there), other GPU memory, and what an interrupt leaves kept, for the
    # life of the process. An interrupt (KeyboardInterrupt) as
    # a GPU write returns keeps them too only when the write said its work may still run, or when the interrupt came as
    # the write began, before it could say how it ended. The GPU compresses blosc's zstd and lz4 and the zstd codec at nvCOMP's one level
    # of each, whatever clevel says (the chunks decode the same, and are about as small as at clevel
    # 1); arrays of other compressors are written from a copy of the data in host memory.
    # GPU writes run beside CUDA graph captures as GPU reads do (read_zarr). While the data's library's current
    # stream is being captured (inside torch.cuda.graph on this thread), the write raises GpuError before it copies,
    # waits for or queues anything, whatever stream is given (the wrapper's own copies of the data go on that stream):
    # write once the capture has ended. When it is the legacy default stream while a stream that is not non-blocking
    # is being captured, a write that needs such a copy (data of another type than the array's, or with reversed or
    # repeated axes, or a CuPy array not in this machine's byte order, whose bytes are swapped into a native copy on the
    # GPU; through 1.9.0 such an array could be written unswapped) raises it in the same way. A write given stream= another
    # stream than the one such a copy goes on waits there, on the GPU, for the copy (given the per-thread default stream
    # without CuPy, on the host; through 1.9.0 nothing ordered the write after it), and raises GpuError before it copies or queues anything when the stream given is being captured,
    # or is the legacy default stream beside such a capture (a converted write too, before it waits for that stream).
    # A region written into an existing array of another data type is converted to it as the MATLAB writer
    # converts data (see _convert_values: integers rounded, halves away from zero, and saturated, NaN to 0),
    # in host memory, and written from there (GPU data too: waited for on its stream and copied to host memory with
    # no time limit, as CPPZARR_GPU_TIMEOUT bounds only the library's own GPU work).
    # uuid: each chunk file is written under a unique temporary name and then renamed into place, so that a
    # reader never sees a partly written file (False writes them in place: for a new array with one writer per
    # chunk). sparse: chunks whose values are all zero are left out (and an existing file of one deleted), as
    # missing chunks read as zeros; False writes them too.
    file_name = _path(file_name)
    given = data
    # (cd: the GPU data's interface, read once; again only for a copy _gpu_ready makes)
    cd = _cuda_data(data)
    gpu = cd is not None
    if gpu:
        # (raised before the wrapper's first GPU work, if it does any)
        legacy = _check_current_stream(data, 'write')
        _find_nvcomp()
    crop = start_coords is not None or end_coords is not None
    existing = _existing_format(file_name)
    if zarr_format not in (None, 2, 3):
        raise Exception(f'zarr_format must be 2 or 3, not {zarr_format!r}')
    if crop and existing is not None and zarr_format is not None and zarr_format != existing:
        raise Exception(f'{file_name} is a Zarr v{existing} array; writing a region keeps its format'
                        + (' (convert it with convert_to_v3 first)' if existing == 2 else ''))
    zarr_format = zarr_format or existing or 2
    if shards is not None and zarr_format != 3:
        raise Exception('shards needs zarr_format=3')
    if order is None:
        order = 'C' if zarr_format == 3 else 'F'
    if dimension_separator is None:
        dimension_separator = '/'

    # Writing into an existing array uses its number of dimensions (the data may
    # omit trailing singleton axes) and its data type: the data is converted to it,
    # as the MATLAB writer does
    ndim = data.ndim
    # (the codec a lent write's hint is kept by: cname, or for a region of an existing array, whose metadata the library
    # writes it with, the array's own)
    codec = str(cname)
    if crop and existing is not None:
        with open(os.path.join(file_name, '.zarray' if existing == 2 else 'zarr.json')) as f:
            meta = json.load(f)
        codec = _metadata_codec(meta) or codec
        ndim = len(meta['shape'])
        dtype = _metadata_dtype(meta)
        if gpu:
            if dtype is not None and _gpu_dtype_name(data) != dtype.name:
                # (converted in host memory and written from there, as the MATLAB writer converts GPU data of
                # another class; the data is waited for on its stream first, and these waits and the copy have no
                # time limit: CPPZARR_GPU_TIMEOUT bounds the library's own GPU work)
                if legacy is not None:
                    raise legacy
                copy = _gpu_library_call('the data could not be copied to host memory', lambda: _host_copy(data, stream, cd), relaxed=True)
                if copy is not None:
                    data, gpu = _convert_values(copy, dtype, num_threads), False
                elif stream is not None:
                    # (the stream given waited for on the host before the copy, a stream object or a handle; checked first:
                    # synchronizing a stream being captured invalidates the capture)
                    waited = _stream_handle(stream)
                    _gpu_library_call('the stream given could not be checked',
                                      lambda: _check_named_stream(waited, _device_of(data), 'write given'), relaxed=True)
                    _gpu_library_call('the stream could not be waited for',
                                      (lambda: _synchronize_stream(stream, _device_of(data))) if hasattr(stream, 'synchronize') else
                                      lambda: _synchronize_handle(waited, _device_of(data)), relaxed=True)
                elif _library_key(data) is None:
                    # (data known only by its __cuda_array_interface__: CuPy's copy to host memory waits on the stream it
                    # names, which must not be being captured, nor be the legacy default stream beside a blocking capture)
                    named = _stream_of(data, 'the data')
                    _gpu_library_call('the stream of the data could not be checked',
                                      lambda: _check_named_stream(named or 0, _device_of(data), 'write'), relaxed=True)
                    if named is None:
                        _gpu_library_call('the stream of the data could not be waited for',
                                          lambda: _synchronize_handle(0, _device_of(data)), relaxed=True)
                if gpu:
                    data, gpu = _convert_values(_gpu_library_call('the data could not be copied to host memory',
                                                                  lambda: _gpu_to_host(data), relaxed=True), dtype, num_threads), False
        elif dtype is not None and np.asarray(data).dtype != dtype:
            data = _convert_values(data, dtype, num_threads)
    # (the writer takes data in this machine's byte order; GPU data is copied, if need be, once the arguments are checked)
    if not gpu and not data.dtype.isnative:
        data = data.astype(data.dtype.newbyteorder('='))
    if data.ndim > ndim:
        raise Exception(f'The data has {data.ndim} dimensions but the array has {ndim}')
    data_shape = list(data.shape) + [1] * (ndim - data.ndim)

    if chunks is None:
        chunks = _default_chunks(ndim)
    chunks = [int(c) for c in chunks]
    if len(chunks) < ndim:
        raise Exception(f'chunks has {len(chunks)} values but the data has {ndim} dimensions')
    chunks = chunks[:ndim]
    if shards is not None:
        shards = [int(s) for s in shards]
        if len(shards) < ndim:
            raise Exception(f'shards has {len(shards)} values but the data has {ndim} dimensions')
        shards = shards[:ndim]
        if any(c <= 0 or s % c for s, c in zip(shards, chunks)):
            raise Exception(f'shards {shards} must be a multiple of chunks {chunks} along each axis')

    start_coords = [0] * ndim if start_coords is None else _fit_coords(start_coords, ndim, False, 'start_coords')
    if end_coords is None:
        end_coords = [s + n for s, n in zip(start_coords, data_shape)]
    else:
        end_coords = _fit_coords(end_coords, ndim, True, 'end_coords')
    if any(e - s <= 0 for s, e in zip(start_coords, end_coords)):
        raise Exception(f'Invalid start_coords or end_coords!')
    if [e - s for s, e in zip(start_coords, end_coords)] != data_shape:
        raise Exception(f'The region from start_coords to end_coords does not match the data shape {tuple(data.shape)}')
    if gpu and _gpu_copies(cd, data):
        if legacy is not None:
            raise legacy
        copy = _gpu_library_call('the data could not be copied to host memory', lambda: _host_copy(data, stream, cd), relaxed=True)
        if copy is not None:
            data, gpu = copy, False
    if gpu:
        # (the arguments checked, the data copied on the GPU if need be: swapped into this machine's byte order, or
        # with reversed or repeated axes; the copy has the data's shape)
        data = _gpu_library_call('the data could not be prepared on the GPU', lambda: _gpu_ready(data, legacy, stream, cd),
                                 relaxed=True)
        if data is not given:
            cd = _cuda_data(data)
        ptr, typestr, shape, strides = cd
        if typestr != 'bfloat16' and not np.dtype(typestr).isnative:
            raise Exception("The GPU data is not in this machine's byte order")
        handle = _gpu_library_call("the stream to write on could not be found",
                                   lambda: _stream_handle(stream) if stream is not None else _read_stream(data, 'the data'))
        off = _lend_off
        if off is None:
            off = _lend_env()
        if stream is not None and not off:
            # (the stream given, being captured by any thread: GpuError as the library would raise it, nothing lent; with
            # CPPZARR_GPU_LEND=0 the library alone checks it)
            _check_given(handle, data, 'write on given')
        # (a copy in another context has been waited for, and the library can't use a stream of the one it was made in there: on the default one)
        on = 0 if handle > 2 and data is not given and _copied_apart(data, given) else handle
        # (last: see _read_gpu; keep_data: what the binding keeps when the write's work may still read the data, the data
        # given and any copy made of it here)
        last = [None]
        keep_data = [given] if data is given else [given, data]
        threads = _threads(num_threads)
        nbytes = math.prod(shape) * (2 if typestr == 'bfloat16' else int(typestr[2:]))
        try:
            # (GPU memory lent to the write: off, or a small call, decided inline as in _read_gpu; else the slow path)
            small = failed = None
            if off:
                lend = -1
            else:
                small = ('w', type(data), nbytes.bit_length(), codec)
                key = _lend_small.get(small)
                lend = 1 if key is not None else None
                if _lend_inside and _get_ident() in _lend_inside:
                    lend = None
                elif (lend is None and not _lend_lenders and 'torch' not in sys.modules and 'cupy' not in sys.modules and
                        type(data).__module__.split('.')[0] not in ('torch', 'cupy')):
                    # (no allocator could lend: see _read_gpu)
                    lend = -1
            # (a small call's bit, and whether its kind is lent on the data's GPU: see _read_gpu)
            device = _lend_device(data) if lend == 1 else None
            if _lend_starved and (small, device) in _lend_starved:
                lend = None
            if lend is not None:
                if device is not None:
                    lend |= _lend_nothing_cached(device, (key[1],))
                holder = last[0] = []
                got = pybind11_write_zarr_gpu(file_name, ptr, typestr, list(shape), list(strides), start_coords, end_coords,
                                              cname, clevel, order, chunks, dimension_separator, crop, zarr_format,
                                              shards or [], threads, on, bool(uuid), bool(sparse),
                                              lend, 0, 0, holder, keep_data, _kept_after_lost_work)
                err, needed = got[0], got[1]
                if device is not None and len(got) > 4 and got[4]:
                    _lend_nothing_refresh(device, (key[1],))
                    if lend == 1:
                        _lend_starve(small, device)
                elif lend == 1 and not err and device is not None and len(got) > 5 and got[5]:
                    _lend_was_tight(small, device)
                elif _lend_tights:
                    _lend_tights.pop((small, device), None)
                if not err:
                    if lend > 0 and needed >= _LEND_MIN:
                        _lend_grew(small, needed, got[3] if len(got) > 3 else 0)
                    if _lend_lost or _lend_kept:
                        _lend_done(data)
                    last[0] = None
                    return
                if lend < 0:
                    if (_lend_lost or _lend_kept) and not _work_may_run(err):
                        _lend_done(data)
                    if _work_may_run(err):
                        _lend_lose_of(data)
                    raise _LibraryError(err + _lend_advice(err) if off else err)
                if lend == 1 and device is not None and _lend_short(err, False):
                    _lend_starve(small, device)
                failed = (err, needed)

            def recheck():
                _check_current_stream(given, 'write')
                if stream is not None:
                    _check_given(handle, data, 'write on given')

            def run(lend, lptr, nb, holder):
                last[0] = holder
                return pybind11_write_zarr_gpu(file_name, ptr, typestr, list(shape), list(strides), start_coords, end_coords, cname,
                                               clevel, order, chunks, dimension_separator, crop, zarr_format, shards or [], threads,
                                               on, bool(uuid), bool(sparse), lend, lptr, nb, holder, keep_data,
                                               _kept_after_lost_work)
            _lent_call(run, data, 'w', nbytes, on, recheck=recheck, small=small, got=failed, codec=codec)
            last[0] = None
        except _LibraryError as e:
            # (when the write's GPU work may still read the data, the binding has kept it (keep_data), so that no pool hands
            # its memory on: PyTorch's and CuPy's until the library reports that GPU clear of such work, _lend_clear)
            if _work_may_run(str(e)):
                _lend_kept_memory(keep_data, last)
            last[0] = None
            _raise_gpu_error(e)
            raise RuntimeError(str(e)) from None
        except BaseException as e:
            if _lost_unknown(last[0], e):
                _kept_after_lost_work.extend(keep_data)
            _lend_escaped(last, keep_data)
            last[0] = None
            raise
        finally:
            # (see _read_gpu)
            if last[0]:
                if len(last[0]) == 1:
                    _kept_after_lost_work.extend(keep_data)
                _lend_escaped(last, keep_data)
        return
    # The writer reads the array in place in any memory layout (C or F order, or a
    # strided view), so it is not converted. Only reversed or repeated axes
    # (negative or zero strides) and misaligned data need a copy first.
    if not data.flags['ALIGNED'] or any(n > 1 and (s <= 0 or s % data.itemsize)
                                        for s, n in zip(data.strides, data.shape)):
        data = np.array(data, order='K')
    pybind11_write_zarr(file_name, data, start_coords, end_coords, cname, clevel, order, chunks, dimension_separator, crop,
                        zarr_format, shards or [], _threads(num_threads), bool(uuid), bool(sparse))
    return


def release_buffers():
    # Free the buffers reads and writes keep between calls: those of chunks over 1 MB are kept
    # for later calls up to CPPZARR_KEEP_MB MB in all (by default 1024, or an eighth of the
    # memory the process may use if that is less), on Linux the memory of freed arrays of 4 MiB
    # up to 32 MiB that reads made is kept for later ones of their size (its pages within the
    # same cap), and the C library keeps memory freed by the calls' threads for their later use.
    # For a long-lived process that is done reading and writing for a while; the next call makes
    # new buffers.
    pybind11_release_buffers()


def gpu_release_buffers():
    # Free the GPU memory (and pinned host memory) that reads into GPU memory and writes from it
    # keep for the next call: the buffers of the parts a call has in flight, GB of GPU memory after
    # big reads and writes. (With CPPZARR_GPU_LEND=1, reads into and writes from PyTorch tensors and CuPy arrays borrow
    # their GPU buffers from that library's allocator instead (and calls on other GPU memory from PyTorch's or CuPy's when
    # the process uses one on that GPU), and keep only those of calls that need less than 64 MiB: what they borrowed is in
    # that allocator's cache, which torch.cuda.empty_cache() or cupy.get_default_memory_pool().free_all_blocks() gives back
    # to the device, and which the allocator empties itself before it raises an out-of-memory error.)
    # The next GPU read or write makes new ones; buffers of reads and writes
    # running in other threads are left to them. (After a reset of the GPU's context, as
    # cupy.cuda.runtime.deviceReset() resets it, the next call makes new ones by itself.) The buffers of a
    # call whose GPU work may still run (an error that says "its work may still write into out" or "read
    # the data") are not freed until that work has ended, and the outputs and data such a call used are
    # kept (PyTorch's and CuPy's until the library reports no such work left in any CUDA context of that GPU, other GPU
    # memory for the life of the process); while that work may run this leaves that context's buffers as they are (and
    # those of a context where a call's work may still run that the library cannot ask about, as after an exception
    # that escaped a call, until that context is reset) and frees the other contexts'; when another GPU read or write is under way in another thread as this is called, it frees
    # nothing and returns at once (a GPU read or write that starts while this frees waits for it).
    pybind11_gpu_release_buffers()


def convert_to_v3(file_name):
    # Turn the Zarr v2 array at file_name into a Zarr v3 array in place: a zarr.json
    # replaces its .zarray (and takes in its .zattrs attributes), and its chunk files
    # are kept as they are, so no data is rewritten
    file_name = _path(file_name)
    if _existing_format(file_name) != 2:
        raise Exception(f'{file_name} is not a Zarr v2 array (no .zarray metadata file was found)')
    pybind11_convert_to_v3(file_name)
