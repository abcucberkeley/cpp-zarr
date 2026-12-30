# cpp-zarr
An efficient parallel Zarr reader/writer that utilizes c-blosc/c-blosc2 and OpenMP.

Coding agents (and people) building, testing or changing cpp-zarr: see [AGENTS.md](AGENTS.md).

## Arrays of any dimension
Arrays with any number of dimensions, including 0D (a single value), can be read and written in F or C order. In Python the only limit is NumPy's (32 dimensions in NumPy 1.x, 64 in NumPy 2.x).
1. Per-axis arguments take one value per axis: `bbox` is `[starts ends]`, and `chunks`, `start_coords`, and `end_coords` have one value for each axis
2. The 3D-style arguments still work on 1D and 2D arrays (e.g. a 6-value `bbox` or 3-value `chunks`)
3. Default chunks are 256 along three axes (the first three in MATLAB, the last three in Python) and 1 along the rest
4. MATLAB reads 1D arrays as column vectors and 0D arrays as scalars

## Python

A Python version of cpp-zarr is available through pip

### Prerequisites

#### Python
1. Python version 3.9-3.15 (free-threaded: 3.14 and 3.15, not on Windows)

#### CPU
1. Linux and Windows: an x86-64 CPU with SSE2 or AVX2 (Almost all modern CPUs should be compatible). Mac: Apple silicon

#### OS
Linux: x86-64, with glibc 2.26 or newer (2018 and later: Ubuntu 18.04, RHEL 8, Debian 10). There are no wheels for ARM or for Alpine (musl)

Mac Apple Silicon (M1, M2, etc.): macOS 13 or newer is required

Mac Intel: Support has been discontinued as of v1.5.0

Windows: Windows 10 or newer is required (x86-64; no wheels for free-threaded Pythons)

### Installation

#### Standard
````
pip install cpp-zarr
````

#### With GPU reads and writes
Reading straight into GPU memory and writing from it need Linux, an NVIDIA GPU (Volta or newer) and its driver. The gpu extra also installs nvCOMP (version 5 or 6), which decompresses and compresses on the GPU and which cppzarr finds by itself; without it GPU reads and writes still work, decompressing and compressing on the CPU, which can be much slower (see "Read straight into GPU memory" and "Write from GPU memory" below).
````
pip install "cpp-zarr[gpu]"

# gpu=True returns CuPy arrays, so it also needs CuPy (reading into PyTorch tensors does not)
# (without [ctk] where the CUDA 12 toolkit is installed)
pip install "cupy-cuda12x[ctk]"
````

### Usage

The reader returns a numpy array for the given zarr file with optional arguments for reading a region

The writer takes an output filename and a numpy array with optional arguments for setting metadata

The following compressors are supported: blosclz, lz4, lz4hc, gzip, zlib, zstd, and none (uncompressed)

The following data types are supported: bool, uint8, int8, uint16, int16, uint32, int32, uint64, int64, float16, float32/single, float64/double, complex64, complex128, and bfloat16 (the Zarr extension data type; reading and writing it in Python needs the ml_dtypes package: `pip install ml_dtypes`)

zstd is recommended for when you want smaller file sizes or disk limited processing such as when using a cluster

lz4 is recommended for when file sizes are not a concern or cpu limited processing such as when only using a single machine

#### Read and Write a Zarr file
````
import cppzarr
im = cppzarr.read_zarr('filename.zarr')
# Do some processing here
cppzarr.write_zarr('outputFilename.zarr', im)

# Write a Zarr v3 file instead
cppzarr.write_zarr('outputFilename.zarr', im, zarr_format=3)

# On Linux and macOS a path that starts with ~ or ~name is in that home folder (as a shell expands it);
# nothing else in a path is expanded: spaces, parentheses, $ and a ~ further on are kept as they are
im = cppzarr.read_zarr('~/data/run (2).zarr')

# Paths are UTF-8 on every platform, so folders named in any script work on Windows too
# (the C++ functions take UTF-8 as well; there, a path whose bytes are not valid UTF-8 is read in
# Windows' ANSI code page, as before)
im = cppzarr.read_zarr('C:/data/café µm/a.zarr')
````

#### Read a region of a Zarr file
````
import cppzarr

# Optionally specify the start coordinates
im = cppzarr.read_zarr('filename.zarr', start_coords=[10, 10, 10])

# Optionally specify the end coordinates
im1 = cppzarr.read_zarr('filename.zarr', end_coords=[100, 100, 100])

# Optionally specify the start and end coordinates
im2 = cppzarr.read_zarr('filename.zarr', start_coords=[10, 10, 10], end_coords=[100, 100, 100])
````

#### Memory layout
read_zarr returns arrays in the file's own storage order by default, like zarr-python: C-order files as C-order arrays (the last axis is contiguous) and F-order files as F-order arrays (the first axis is contiguous). Pass order='C' or order='F' to choose the layout. write_zarr takes arrays in either order, and strided views, without copying them; its order argument sets the file's storage order (F by default, C for Zarr v3).
````
import cppzarr
im = cppzarr.read_zarr('filename.zarr', order='C')
````

#### Write a Zarr file with specific metadata
````
import numpy as np
import cppzarr
im = cppzarr.read_zarr('filename.zarr')

# Optionally specify specific metadata
cppzarr.write_zarr('outputFilename.zarr', im, cname='zstd', clevel=1, order='F', chunks=[256, 256, 256], dimension_separator='/')

# New Zarr v2 files put their chunk files in nested folders (dimension_separator='/', files named 0/0/0) by default.
# dimension_separator='.' names them 0.0.0 in one folder, which writes much slower on network file systems.

# Zarr v3 with 1024x1024x1024 shards made of 256x256x256 chunks (shards must be a multiple of chunks).
# Zarr v3 files default to order='C' and dimension_separator='/' (chunk files named c/0/0/0)
cppzarr.write_zarr('outputFilename.zarr', im, zarr_format=3, cname='zstd', clevel=1, chunks=[256, 256, 256], shards=[1024, 1024, 1024])

# Or create an array's metadata alone (with write_zarr's options), then write regions into it: what is
# never written reads as zeros
cppzarr.create_zarr('big.zarr', (4096, 4096, 2048), 'uint16', chunks=[256, 256, 256], zarr_format=3)
cppzarr.write_zarr('big.zarr', im, start_coords=[0, 0, 0], end_coords=list(im.shape))

# Data written into an array of another data type is converted as MATLAB converts between classes, as
# the MATLAB writer converts it: to integers rounded (halves away from zero) and saturated, NaN to 0
cppzarr.write_zarr('big.zarr', np.full((2, 2, 2), 70000.6), start_coords=[0, 0, 0], end_coords=[2, 2, 2])  # 65535

# Chunks whose values are all zero are not written (they read back as zeros); sparse=False writes them.
# uuid=False writes the chunk files in place instead of under temporary names (for a new array with one
# writer per chunk)
cppzarr.write_zarr('outputFilename.zarr', im, sparse=False, uuid=False)
````

#### Data types
````
import numpy as np
import cppzarr

# The array's data type is the numpy array's: float16, complex64 and bool arrays included
cppzarr.write_zarr('half.zarr', np.random.rand(256, 256, 64).astype(np.float16))

# bfloat16 arrays are ml_dtypes' bfloat16 type
import ml_dtypes
cppzarr.write_zarr('bf16.zarr', np.random.rand(256, 256, 64).astype(ml_dtypes.bfloat16), zarr_format=3)
````

#### Threads, reading into an array, and reading from several threads or processes
````
import numpy as np
import cppzarr

# A call uses every CPU by default (or OMP_NUM_THREADS); num_threads sets it for one call
im = cppzarr.read_zarr('filename.zarr', num_threads=4)

# Read a region into an existing array instead of a new one (of the region's shape and the
# array's data type), such as one slot of a batch buffer
batch = np.empty((8, 128, 128, 128), dtype=np.uint16)
cppzarr.read_zarr('filename.zarr', [0, 0, 0], [128, 128, 128], out=batch[0])

# out can be a view of any layout of positive strides too, such as a plane for each channel of
# (t, z, y, x, c) data, or a region of a bigger array: only its own elements are written
planes = np.empty((2, 2, 128, 1024, 1024), dtype=np.uint16)                        # (t, c, z, y, x)
cppzarr.read_zarr('tzyxc.zarr', [0] * 5, [2, 128, 1024, 1024, 2], out=np.moveaxis(planes, 1, -1))

# New arrays of 32 MiB or more that reads make are asked to be backed by huge pages on Linux where the
# system gives huge pages only to memory that asks for them (transparent huge pages "madvise", as Ubuntu
# has them), as NumPy asks for its own: there an output otherwise takes a page fault for every 4 KB, and
# reads and frees slower. Where it gives them to all memory ("always", as RHEL has them) they are left as
# they are: asked, their huge pages moved to another NUMA node where the reading thread's had few free
# 2 MB blocks. CPPZARR_MADVISE_HUGEPAGE=1 asks everywhere and 0 nowhere (set before the first read).
# Arrays given as out= are left as they are.

# On Linux, new arrays of 4 MiB up to 32 MiB that reads make (CPPZARR_OUTPUT_MIN_MB, 4, sets the
# least) are memory cpp-zarr maps itself, given back to it when the array is freed and kept for the
# next array of its size, rather than memory of the C library's malloc, which hands memory freed by
# earlier calls out again: cleared before the read, and on the NUMA node of whichever thread wrote it
# first, which made batches of such reads slower. Where these arrays are in huge pages, the pages go
# back to the system as the array is freed, and the next array gets new ones, of the node of the
# thread that reads into them. Where they are in 4 KB pages (the system gives the process huge pages
# only when asked, as Ubuntu's default "madvise" does, or had none free), which take long to give
# back and to get again, the pages are kept for the next array, within CPPZARR_KEEP_MB with the
# buffers below: they count in the process's memory until the system takes them back, when it or the
# job runs short of memory, or release_buffers() frees them. CPPZARR_OUTPUTS=drop always gives the
# pages back, keep keeps them whatever their size (within the same cap; with CPPZARR_OUTPUT_KEEP=hard
# the system does not take them back either), malloc makes these arrays with malloc as before, and
# auto (the default) decides by the size of the pages (set before the first read). The mappings kept
# hold at most 8 GiB of address space (no memory once their pages are given back) until
# release_buffers(). Where address space the process does not use counts against it, under an
# address-space limit (ulimit -v, RLIMIT_AS) or strict overcommit accounting (vm.overcommit_memory 2),
# none are made and these arrays are malloc's as before, unless CPPZARR_OUTPUTS is set to auto, drop
# or keep.

# Reads and writes release the GIL, so several Python threads can read at once: give each
# a share of the CPUs with num_threads. The same goes for several processes reading at once
# (a multiprocessing pool, a data loader's workers): give each process a share with
# num_threads (a bigger one to those with more to read), or OMP_NUM_THREADS set before
# cppzarr is imported. Processes that each use every CPU make one another's reads several
# times slower. With as many reading processes as CPUs, give each one thread (num_threads=1):
# with more threads each, single reads can take longer.
# Processes made by fork() (on Linux up to Python 3.13 the default of multiprocessing,
# and so of PyTorch's DataLoader workers) can read and write too, also after their parent did with
# several threads.
# On macOS, where multiprocessing starts processes by spawn by default, fork only while no other
# thread reads or writes: the system's C library can otherwise leave the child waiting for ever.
# On Windows, let running reads and writes finish before the program ends: ending it while the compiler's
# thread libraries start or end threads can hang the process.

# Or read a batch of regions at once (from one array or several), new arrays or into given ones:
# the reads overlap and share num_threads threads (by default, as for a call, OMP_NUM_THREADS
# or every CPU), each read getting more of them the larger it is (a thread per 32M elements,
# so that a batch of many reads runs many of them at once; with more than
# CPPZARR_READ_AHEAD_THREADS threads, see below, a thread per 8M). Each array's metadata is read
# once for the batch, ahead of its reads. On network storage (Linux), reads of one thread each
# (single time points and other small regions) wait for the server before their data arrives,
# so up to CPPZARR_BATCH_READS_PER_THREAD (3) of them run at once for each thread, as many as
# their measured wait calls for (none more while they wait less than half their CPU time, nor
# in a batch that has had no data fetched from the storage, as from the page cache), where
# that has read faster: a process tries it for each batch size, from its third batch of it
regions = [('filename.zarr', [0, 0, 128*i], [128, 128, 128*(i+1)]) for i in range(8)]
arrays = cppzarr.read_zarr_batch(regions, num_threads=8)
cppzarr.read_zarr_batch([r + (batch[i],) for i, r in enumerate(regions)], num_threads=8)

# On network storage (NFS and the like), reads keep more reads of the storage in flight than
# they have threads (Linux): in calls of 2 to 5 threads, once a thread finds its shard's
# chunks come from the server, it asks for its next ones ahead, and in calls of up to 8 threads
# a pool of threads opens and reads the next chunk files of arrays without shards (a thread whose
# files come from the page cache reads them itself, the pool only opening them, while the
# process's reads have lately had threads for three quarters or more of the CPUs it may use, and
# in calls of several threads, of chunks of 256 KB or more, with fewer than 64 files and 16 MB of
# them a thread). A chunk file or shard that the system reports as not there (it, or a folder on
# its path) reads as the fill value; one that cannot be opened for another reason (no permission,
# too many open files) fails the read, or a crop write that keeps part of it, with an error. (On
# Windows the C runtime also reports some network and path-length errors as a file not there.)
# CPPZARR_READ_AHEAD_MB (4) sets how far a thread reads ahead (0: not at all; in shards half as
# far while the process's reads have more than 16 threads), CPPZARR_READS the most threads the
# pool uses: by default 64 for a process that may use all of its machine's CPUs, and fewer for
# one that may use fewer (its share of 64, as its CPU binding and cgroup limit it, as a job of a
# few of a node's CPUs is; at least two for each of the call's threads), since processes that
# share a node share its storage too. Neither reads ahead while the process's reads have more than
# CPPZARR_READ_AHEAD_THREADS (64) threads in all, where reading ahead slowed reads down.
````

#### Read straight into GPU memory
GPU reads are supported on Linux for now: Windows builds include them, but they have not been
tested on a Windows GPU yet, and macOS has no NVIDIA GPUs (`gpu_available()` says why a machine
cannot read). `pip install "cpp-zarr[gpu]"` also installs nvCOMP (the CUDA 12 build of version 5 or 6),
which cppzarr finds by itself and loads when a read first has chunks for it; the NVIDIA driver has to be
installed already.
````
import cupy
import torch
import cppzarr

# gpu=True returns a CuPy array instead of a NumPy array: the chunks' compressed bytes are
# read, copied to the GPU and decompressed there with nvCOMP. For data needed on the GPU anyway,
# that is much less CPU work than decompressing on the CPU and copying the result. Needs an
# NVIDIA GPU (Volta or newer), CuPy (pip install "cupy-cuda12x[ctk]"), and nvCOMP (pip install "cpp-zarr[gpu]")
im = cppzarr.read_zarr('filename.zarr', [0, 0, 0], [128, 128, 128], gpu=True)

# Or read into GPU memory you have (a CuPy array, a PyTorch CUDA tensor, or anything with
# __cuda_array_interface__); bfloat16 arrays need a PyTorch tensor, since CuPy has no bfloat16.
# It must be in this machine's byte order: a big-endian CuPy view (.view('>u2')) is refused
out = cupy.empty((128, 128, 128), dtype=cupy.uint16)
cppzarr.read_zarr('filename.zarr', [0, 0, 0], [128, 128, 128], out=out)

# A batch goes to the GPU together (one decompression for all of its chunks, which is what GPUs
# do fast), here into the slots of a batch tensor. The GPU work goes after the work on stream= (by
# default out's library's current stream: PyTorch's on the tensor's device, CuPy's on the array's,
# gpu=True's too; for other memory the stream its __cuda_array_interface__ names, else the legacy
# default stream; with gpu=True, CuPy's MemoryAsyncPool and stream= a handle or a PyTorch stream, let go of the array only
# when that stream's work is done, or pass a CuPy stream; a batch goes on its first out's, after the work on the other outs' streams, waited
# for on the GPU; through 1.9.0 the legacy default stream); the call returns once the data is in place
batch = torch.empty((8, 128, 128, 128), dtype=torch.uint16, device='cuda')
regions = [('filename.zarr', [0, 0, 128*i], [128, 128, 128*(i+1)]) for i in range(8)]
cppzarr.read_zarr_batch([r + (batch[i],) for i, r in enumerate(regions)])

# Whether GPU reads and writes can run here (a GPU of compute capability 7.0, Volta, or newer and a driver that works:
# nvCOMP is not needed), and if not, why
ok, why = cppzarr.gpu_available()
# The nvCOMP they use, e.g. ('6.1.0', ''), or (None, why)
version, why = cppzarr.gpu_nvcomp_version()
````
Without nvCOMP (not installed, a version other than 5 or 6, or a build for CUDA 13 on a GPU older than
compute capability 7.5 or under a driver for CUDA 12) the chunks it would decompress are
decompressed on the CPU too and copied to the GPU, and GPU writes compress on the CPU: the values and
the arrays are the same, often much more slowly. The first read or write of a process that does so
says it once on stderr ("cpp-zarr: nvCOMP is not available (why), ..."), CPPZARR_GPU_PROFILE=1 shows it
for each read, and CPPZARR_GPU_STRICT=1 makes such reads and writes fail instead, with the reason (so it does for
chunks that go to the CPU because nvCOMP's start has no room on that GPU, or could not start there: see "nvCOMP's
start" below; and for reads that would go there for want of GPU memory).
CPPZARR_NVCOMP=0 keeps nvCOMP from being loaded. Such a read decodes the chunks into pinned host memory
before it copies them to the GPU: it works in parts of about CPPZARR_GPU_PART_MAX_MB (64) MB of stored
and decoded bytes (a part ends once it holds that much, so it holds up to one chunk more), and after the
read keeps a part's pinned memory for the next one only when it is at most half of CPPZARR_KEEP_MB (by
default 1024 MB, or an eighth of the memory the process may use; `gpu_release_buffers()` frees what is
kept; while such reads overlap in threads, each slot keeps its buffer for the next read, and a read that
ends with no other call under way lets go of every idle slot's buffer above that); such a write copies the
whole region to host memory first.

The GPU decompresses blosc's zstd, lz4, zlib and snappy streams (byte shuffle or none) and Zarr's zstd and
gzip codecs; other chunks (blosclz, bitshuffle, ...) are decompressed on the CPU in the same call.
The values are the same as `read_zarr`'s, missing chunks the fill value. The reader checks
each zstd stream's structure first and follows the sequences of some;
one that fails is decoded on the CPU, which reports damage, and so is a sound one of so many
tiny blocks that nvCOMP would need more than 16 times its decoded size of GPU memory for it. Where nvCOMP reports an error
for a chunk, or a check of its output fails, the whole read is made again on the CPU: the values are those of a read on the CPU (the first such read
of a process says so on stderr; with CPPZARR_GPU_STRICT=1 the read fails instead), or the chunk is
damaged and the read fails with the CPU's reason. A chunk whose frame decodes to another size than the chunk's is an error
of the file, as on the CPU. (Some writers' frames don't tell their size: one is decoded on the GPU only where its blocks can't hold more than 4
chunks, or than one in Blosc's chunks, and where the GPU memory for that is free, else on the CPU.) But damage can
also make nvCOMP fail with a GPU error that ends the read.

A damaged zstd chunk can make a GPU read wait for its time limit before it reports the error, and later GPU reads of
that program on that GPU then fail until that work has ended, which can be only when the program ends, as in 1.9.0. The limit is
CPPZARR_GPU_TIMEOUT seconds of the call's own GPU work, timed from when the work queued on its stream before the call is
done: 30 plus 1 per 50 MB of its outputs by default; 0: no limit. The time limit cannot end a read whose nvCOMP work is
the process's first. After a read that the limit ended, the process may not end by itself either: end it with
`os._exit()` in Python, or stop it with SIGTERM. Programs on the machine's other GPUs can hold up the driver's calls, in
rare cases for seconds at a time.

An error that says "its work may still write into out" (after "the GPU did not finish this read within CPPZARR_GPU_TIMEOUT (n s)" or, when
waiting ended in a CUDA error, "could not confirm that the GPU finished this read (error)" or "this read
ended with a CUDA error (error) after which nothing in this process can use the GPU any more, ...") returns while
the read's GPU work may still write into the outputs: they must be kept alive and not reused (the MATLAB GPU functions
keep the arrays they were given or made for the life of the process; the Python wrapper keeps them, and any GPU memory
it lent the read, until the library reports that no CUDA context of that GPU has work of a GPU read or write that may
still run (asked after each later call on that GPU, of any memory, and before lending there; a call whose error said so
with none of its work set aside where the library can ask, which it does not expect, or from which an exception escaped
once it had its context, keeps that GPU's answer "cannot tell", and that context's buffers, until that context is reset
or destroyed; its later calls lent no room then grow and keep the library's own buffers there, as unlent calls do, and
no call there lets them go, short of GPU memory or not: its error then says so, and advises no free, which there could
wait for that work), for PyTorch tensors and CuPy arrays (other GPU memory: for the life of the process), and keeps them
for the life of the process when an interrupt (KeyboardInterrupt) comes as a read begins, before it can say how it
ended; an interrupt once a read has ended cleanly keeps nothing).
That work runs on the library's own streams: a call queues nothing on the caller's stream but an event,
so the caller's other work there goes on. (Measured on an A100: the driver runs the legacy default stream's
work on one of its hardware channels, and after some sequences of first uses of streams, the caller's and the
library's, it ran one of the library's streams on that channel too. While that stream had two or more kernels or
memsets queued that could not start, as a read or a write with nvCOMP has behind a kernel that fills the GPU, the
caller's copies on the legacy default stream waited until that kernel ended, whether the call timed out or not;
with one such kernel queued, as for a read without nvCOMP that makes no GPU buffer anew, they did not wait, nor did
copies on other streams. A read without nvCOMP that does make one, such as the first, now queues a second kernel before
its own, one that does nothing (see "nvCOMP's start" below), and so has two, as one with nvCOMP.
Afterwards the driver ran that stream's work on another channel, and later calls did not hold the legacy default
stream up. A program that makes only CUDA driver calls behaves the same; the CUDA driver API (12.9) has no call to
see or choose the channel, and which sequences lead to it is not established.) After such an error, GPU reads and
writes on that GPU (in its CUDA context: PyTorch, CuPy and MATLAB use one for each GPU) begun after the failed call
returned fail at once, touching no GPU memory,
with a message containing "the GPU is still running the work of an earlier call that timed out, so GPU reads
and writes cannot run until it ends" until that work ends, and then work again (and `gpu_release_buffers()`
frees nothing on that GPU meanwhile); if that work never ends (a hung kernel) only restarting the process frees that
GPU's path again: a reset of the GPU's context waits for that work as well (so MATLAB's `reset(gpuDevice)` does not
return while a kernel hangs; the sibling library cpp-tiff measured it returning 0.2 s after kernels of 8, 25 and 60 s
ended). Reads and writes on the process's other GPUs go on meanwhile: they set their GPU up, free their buffers and
take their usual time; so do calls in another CUDA context of the same GPU, about half as fast, as the two share it
(measured on two A100s with NVIDIA's driver 580.95: no CUDA call of a read or write waited there). Through 1.9.0 they
failed too. What does wait for that work, whoever asks, is a free of that GPU's own memory (memory PyTorch's or CuPy's
pools give back to the driver included) and the tearing down of a CUDA context, on any GPU; cpp-zarr does neither.
So `torch.cuda.empty_cache()`, which gives back every GPU's cache, waits as well (cpp-tiff measured 96 s, until a
kernel on the other GPU ended, and `torch.cuda.memory_reserved()` waited behind it): while a GPU is stuck, use
`cupy.get_default_memory_pool().free_all_blocks()` with the device you need current, or free nothing. Read a file
that led to such an error on the CPU. The time
limit bounds the wait for the call's own GPU work, not the caller's work queued on the stream before the
call, CUDA's setup on a process's first GPU call (first allocations, and loading the kernels, which waits for
any kernel then running in that CUDA context: on an A100, CUDA calls of the process's other threads, copies on any
stream, did not return until it had), nor, with
GPUDirect Storage (nvidia-fs, or CPPZARR_GDS=1), the library's own copies, which can wait while other work
fills the GPU, nor freeing, at a call's end, the buffers it outgrew, which waits for the other GPU work in its
CUDA context (for PyTorch's, CuPy's and MATLAB's memory: on its GPU), the caller's own on other streams included
(it is not done while another call is under way on that GPU, or the work of a call that timed out may run on
it: the buffers are then kept for later; calls on that GPU that start meanwhile wait for it, those on other
GPUs do not). Each of a call's waits for its GPU work has a limit
of its own (a check that the library makes once a process on each GPU counts toward the wait
that follows it), the host's work between them is not timed, and after an error the call waits for its GPU work
once more, up to the limit.
A C or C++ program should end or join its threads that read or write GPU memory before `main` returns: nvCOMP can't be used
any more once the program is exiting, and a call still in it can crash. The same holds for daemon threads in Python: join them
before the program ends.
As Python ends, the library waits for its own threads that are just asking for Python's lock to borrow memory: as a rule
not noticeably, at most 5 seconds (10 with cpp-tiff in the same process). A read that asks later goes on without
borrowed memory.

A GPU read or write that failed because the GPU path could not run (no NVIDIA driver or GPU, a GPU older
than compute capability 7.0, a CUDA error, too little GPU memory (a read then mostly works on the CPU, a write
through host memory), a timeout, the work of an earlier call
that timed out still running on that GPU, CPPZARR_GPU_STRICT=1 without a usable nvCOMP (or its start on that GPU), a child made by fork() after the parent used CUDA,
a stream that cannot be followed beside a CUDA graph capture (below), a region beyond the GPU path's own size
limits) raises `cppzarr.GpuError`, a RuntimeError whose message
starts with "GPU: " (in MATLAB, the identifier zarr:gpuError): the same data may well read or write on the
CPU. Errors about the data, such as a damaged chunk, stay RuntimeErrors, but damaged data that makes nvCOMP
fail with a CUDA error or hang comes back as a GpuError (a timeout, or a CUDA error), which a read on the
CPU then reports as the damage it is. Damaged data can end a GPU read with a CUDA error after which the process can't
use the GPU any more; the error then says so. Where data may be damaged, read it on the CPU, or set CPPZARR_NVCOMP=0
before the process's first GPU read or write.

A damaged zstd chunk without a checksum often gives wrong values without an error, on the CPU too, and on the GPU
somewhat more often still; the wrong values can differ between the two. Sound chunks are not affected. A damaged Blosc
chunk itself can still read as other values (Blosc has no checksum); the healthy chunks around it are right. cpp-zarr
writes no checksum into its zstd chunks (Zarr v3's zstd codec with `checksum: false`), but compares those that other
writers put there, as below.

Where finding damage matters more than speed, give a Zarr v3 array the crc32c codec, whatever its compressor: each chunk is
then stored with a checksum, which reads on the CPU and the GPU compare before they decompress it (a difference is a
RuntimeError). It costs CPU time, about 2 ms a thread for each MB of stored data: with 4 threads and the files already in memory,
CPU reads of 64 MiB took 1.5 to 1.8 times as long with zstd and 2 to 2.6 times with lz4, writes 1.3 to 1.8 and 2.6 to 3.2
times. There is no option for it yet: add it to the new array's metadata, then write with start and end coordinates, which
keeps the metadata:

```python
import json
cppzarr.create_zarr("checked.zarr", im.shape, im.dtype, chunks=[64, 64, 64], zarr_format=3)
with open("checked.zarr/zarr.json") as f:
    meta = json.load(f)
meta["codecs"].append({"name": "crc32c"})  # with shards: meta["codecs"][0]["configuration"]["codecs"]
with open("checked.zarr/zarr.json", "w") as f:
    json.dump(meta, f)
cppzarr.write_zarr("checked.zarr", im, [0, 0, 0], im.shape)
```

A GpuError's `work_may_still_run` is True when the call's GPU work may still
use the memory, as above: then `out` must not be reused, even for a read on the CPU. The chunks of arrays with checksums (Zarr v3's
crc32c codec) are checked on the CPU before the GPU decompresses them. nvCOMP does not compare the checksums that some codecs keep
themselves: chunks whose zstd frames carry one (Zarr v3's zstd codec with `checksum: true`) are decoded on the CPU, which compares
it; those of the gzip and zlib codecs, and of blosc's zlib, are not compared on the GPU.

For GPU reads, num_threads
sets the threads that prepare the chunks and decompress those that the CPU decompresses (with two threads or more for each
of these, several share the blocks of a large blosc chunk of zstd or zlib; other chunks take one thread each, as do those
stored in less than a twelfth of their size, such as ones that are mostly zeros); the
files are read with at least 128 threads at once (CPPZARR_GPU_READS), since reading mostly waits on the storage.
With CPPZARR_GPU_READS unset, on Linux, files that are
already in memory are read by 7 threads for all of the process's GPU reads together, beside the threads that call
them: they are read as fast (zstd, lz4 and uncompressed ones, on an A100), and the CPUs are left to the program, such
as a training step beside them. The process's first reads, and those that wait on the storage, have all 128; so do
files in memory on NFS, where every open asks the server. This goes by the reads just before: a program that reads
files in memory and from the storage in turn mostly keeps all the threads. CPPZARR_GPU_READS=128 has them read by 128
always.

GPU reads and writes run beside CUDA graph captures (`torch.cuda.graph`, CuPy's `Stream.begin_capture`,
cuStreamBeginCapture) and leave them valid: a reader thread can feed a training loop that captures and replays graphs.
While a stream is captured in global mode (CUDA's default, and `torch.cuda.graph`'s), CUDA refuses the process's other
threads the calls it holds unsafe beside a capture (allocating and freeing GPU memory, asking whether a stream's or an
event's work is done) and invalidates the capture when one is tried; cpp-zarr makes its CUDA calls, and `gpu=True`'s
CuPy array, with the calling thread's capture mode set to relaxed, and sets the thread's mode back before it returns.
Its GPU work is on its own streams and never becomes part of a graph: a call made while its own thread captures runs
at once too. Two things CUDA forbids in every mode make a call fail before it queues anything, with a `GpuError`
whose `work_may_still_run` is False and the capture left as it was. A call given the stream that is being captured
("the stream given to this read is being captured into a CUDA graph ..."): inside `torch.cuda.graph` that is the
default stream of a read and a write, out's or the data's library's current one. And a call given the legacy default
stream while a stream that is not non-blocking is being captured ("this read was given the legacy default stream
(or none), which CUDA lets nobody use while ..."): a CuPy `Stream()` is such a stream, PyTorch's streams are
non-blocking. The legacy default stream is PyTorch's and CuPy's current stream until another is made current (with
CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1, CuPy's is the per-thread default stream instead). The Python wrapper checks
a read's default streams, out's library's current one for each out, before it asks or queues anything on them (and,
for `gpu=True`, before CuPy makes the array on its current stream), and refuses such a read itself ("the current stream of out's library ... is being captured into a
CUDA graph ..." or "... is the legacy default stream, which CUDA lets nobody use while ..."); so a read given no
stream inside `torch.cuda.graph` on the calling thread, or inside CuPy's `begin_capture` on its current stream,
raises `GpuError` (through 1.9.0 it ran on the legacy default stream).
Give such a call a non-blocking stream that is not being captured (`stream=torch.cuda.Stream()`,
`stream=cupy.cuda.Stream(non_blocking=True)`), or make it once the capture has ended. The Python wrapper copies
or converts some data to write before the library sees it (data with repeated or reversed axes, of another type than
the array's, or not in this machine's byte order), on the data's library's current stream. So a GPU write whose data's
library's current stream is being captured (inside `torch.cuda.graph` on the calling thread) raises `GpuError` before
it copies, waits for or queues anything, whatever stream it is given ("the current stream of the data's library ...
is being captured into a CUDA graph ..."): such a copy would be recorded into the caller's graph instead of run. A
write that needs such a copy while its current stream is the legacy default stream and a blocking stream is being
captured raises `GpuError` in the same way. A write given `stream=` another stream waits there, on the GPU, for
such a copy (given the per-thread default stream without CuPy, on the host), which itself goes after the work on that stream, and checks that stream first; `gpu=True` given `stream=` checks it before CuPy makes the array: one
being captured (or the legacy default stream beside a blocking capture) raises `GpuError`, nothing queued. `gpu=True`'s CuPy array is allocated with the thread's capture mode relaxed
too: should CuPy's memory pool free its cached blocks to retry after running out of memory while another thread
captures, CUDA no longer refuses that. Memory the caller allocates itself beside a capture (a tensor for `out=`) is its
own library's business.

#### Programs with a CUDA context of their own
A program can make a CUDA context of its own (`cuCtxCreate`) beside the GPU's primary one, which PyTorch and CuPy use.
GPU reads and writes leave it current. Data that must be copied before it is written (see above) goes to host memory if
it is in such a context, or if the calling thread is in one on the data's GPU. The copy is made once the work on the
data's streams is done, and it's compressed on the CPU. It takes the data's whole span: `a[::-1, :, 5]` of a large array
needs host memory for nearly all of it.

With `CPPZARR_GPU_LEND=1`, a call with CuPy data on a thread that has no current CUDA context can leave the GPU's primary
one current, as CuPy's own calls do.

In a program with a CUDA context of its own, a read or write isn't sure to wait for work on the default stream of another
context than its memory's, as in earlier versions. Wait for that work first.

In a program with a CUDA context of its own, a write that must copy its data first (reversed, repeated or converted, for
example) can raise `GpuError` while a graph is being captured in one of the contexts, since it can't tell whether work on
the data is still pending.

#### Write from GPU memory
Data in GPU memory (a CuPy array, a PyTorch CUDA tensor, or anything with
`__cuda_array_interface__`, in any memory layout) is written from there, on Linux as GPU reads
are: the chunks are put together and compressed on the GPU with nvCOMP, and only the compressed
chunks come back to host memory, where the call's threads write their files as for data in host
memory (shards, writes into existing arrays, all-zero chunks left out). A CuPy array in the other
byte order (a view such as `.view('>u2')`) is swapped into a native copy on the GPU first (through
1.9.0 it could be written with its bytes unswapped). A tensor that PyTorch only marks as conjugated or
negated (`z.conj()`, `z.conj().imag`) is written with the mark applied (through 1.9.0 without it); as
`out=` of a read it is refused. For data on the GPU anyway,
that is much faster than copying it to host memory and writing it from there, and takes less of
the CPU.
````
import cupy
import cppzarr

im = cupy.random.randint(0, 1000, (512, 512, 512), dtype=cupy.uint16)
cppzarr.write_zarr('filename.zarr', im, zarr_format=3, chunks=[64, 64, 64], shards=[256, 256, 256])

# The GPU work goes after the work on stream= (a PyTorch or CuPy stream, or a CUDA stream handle; by
# default the data's library's current stream, where the work that made the data most likely went, or
# for other memory the stream its __cuda_array_interface__ names; through 1.9.0 such memory was written
# on the legacy default stream); the call returns once the files are written
cppzarr.write_zarr('filename.zarr', im, stream=cupy.cuda.Stream.null)
````
The GPU compresses blosc's zstd and lz4 streams (byte shuffle or none) and Zarr's zstd codec, at
nvCOMP's one level of each whatever clevel says (blosc's block size still follows clevel, or a Zarr
v3 array's blocksize): the chunks decode to the same values as the CPU writer's, with other bytes.
Arrays of other compressors (blosclz, zlib, gzip, bitshuffle) are written from a copy of the data in
host memory, and without nvCOMP every compressed array is, with the bytes `write_zarr` writes from host
memory. Several writes from as many threads at once overlap: the files of one are written while
the GPU compresses another's. CPPZARR_GPU_WRITE_PART_MB (256) sets the most of a write the GPU works
on at once (a bigger write goes in parts, the files of one written while the GPU works on the next).
CPPZARR_GPU_TIMEOUT limits a write's wait for its own GPU work as a read's (30 s plus 1 s per 50 MB of
the data by default); an error that says "its work may still read the data" returns while that work may
still read the data, which must then be kept alive and not changed or reused (the Python wrapper keeps
it, and any copy it made, as it keeps a read's outputs: PyTorch's and CuPy's until the library reports no such work
left on that GPU, other GPU memory for the life of the process).

A GPU read works in parts of about 64 MB of stored data. A read of more than 256 MB of zstd, Blosc zstd or gzip chunks goes in
parts of a quarter of it, at most 256 MB, which is usually faster, where the GPU has room for the buffers of two such parts and
about a quarter more, pinned host memory for them can be had, and no other GPU read or write of the program is under way on
that GPU; not in borrowed memory, nor with GPUDirect Storage. After such a read met another call or found too little room, the
next 15 such reads on that GPU go in parts of 64 MB too. So several such reads at once stay at 64 MB: two of 1 GiB at once took
1.8 times as long as in the larger parts with gzip, and 1.1 times with zstd (an A100). CPPZARR_GPU_PART_MAX_MB=256 lets
them all go in the larger parts, which take more memory and are slower for uncompressed and lz4 chunks.

The library keeps the GPU buffers (and pinned host memory) of GPU reads and writes for the next call, where PyTorch's
and CuPy's allocators cannot use them: on an A100 with nvCOMP 6.1, uint16 data in blosc zstd chunks of 128^3, 1.75 GiB of
GPU memory after a read of 1 GiB in parts of 64 MB, 2.3 GiB after one in larger parts (see above), and
3.1 GiB after such a write (two thirds of it nvCOMP's own work memory, which grows with the number of compressed blocks in a part); a lower CPPZARR_GPU_PART_MAX_MB or CPPZARR_GPU_WRITE_PART_MB makes it
smaller. To decompress zstd, nvCOMP needs about 3 times a part's decoded bytes for most data, for data of high levels up to 6.4
times in a writer's ordinary output. An nvCOMP that cpp-zarr was not compared with, such as one newer than 6.1, gets 1.5 times
what the newest known one needs, up to 9.7 times: of 11 kinds of data, reads took no more GPU memory for it at level 1, at most
8 % more at level 5, and typically a third more at level 19. A chunk whose frame doesn't tell its size takes, and keeps,
room for what its blocks can hold, up to 4 times its decoded bytes. A zstd part's buffers are a little larger than these figures, and
zstd reads can keep spare blocks of GPU memory beside them, which all calls on that GPU share: one of 16 MiB, or of 4 MiB
where little is free, or of 64 MiB beside buffers of 192 MiB and more (at most 84 MiB for the blocks together), until
`gpu_release_buffers()` or a read that is short of GPU memory. How large the buffers themselves are depends on which reads
run at once and on how much GPU memory is free. They are for each call running at once: N threads that read or write at once keep about N times as much. (With
CPPZARR_GPU_LEND=1, Python's calls borrow them from PyTorch's or CuPy's allocator instead: see "Borrow GPU memory from
PyTorch or CuPy" below.) They are made in whatever GPU memory is free at that moment: a program that gives its cache
back between its steps (`torch.cuda.empty_cache()`), or asks for more than it caches, while other threads read or write
can find that memory taken at its next step, as through 1.9.0. CPPZARR_KEEP_MB does not limit them (it is about host
memory). `cppzarr.gpu_release_buffers()` frees them (in C++ gpuReleaseBuffers(), in MATLAB clearing parallelReadZarrGPU
and parallelWriteZarrGPU), and the next call makes new ones; when another GPU read or write is under way in another
thread as it is called, it frees nothing and returns at once, and it leaves the buffers of a GPU on which the work of a
call that timed out may still run as they are, freeing those of the other GPUs (its frees wait for the other GPU work in
their own CUDA context; a call that starts while it frees waits for it).
After a reset of the GPU's context (MATLAB's reset(gpuDevice), cudaDeviceReset, CuPy's cupy.cuda.runtime.deviceReset()),
which frees them itself, the next call makes new ones too. (Some buffers of zstd reads stay taken until
that call, or `gpu_release_buffers()`.)
A warm call, whose kept buffers are big enough (or whose borrowed memory holds its buffers), does not, once nvCOMP has
started on that GPU, ask the driver for its free memory, a query that waits behind other processes' driver calls, nor
allocates or frees GPU memory. A process's first calls, calls whose buffers grow, calls that run short of GPU memory
(below), a few zstd reads that make their buffers anew and calls after `gpu_release_buffers()` do: beside a process that frees and allocates tens of GB of GPU memory,
on any GPU of the machine, they can wait for seconds. Warm up with the largest region first, and don't release the
buffers in a loop.

When the GPU is short of memory, a read or a write does not fail at once. A call whose next part has
no room for its GPU buffers first lets its GPU work so far end, then goes on with one part in flight
instead of two, frees the library's own kept buffers that no
call is using (when no other GPU read or write is under way on that GPU: a free waits for the GPU work in its
context), and
cuts its parts down to what the free memory holds: for a read down to a quarter of CPPZARR_GPU_PART_MB
(8 MB of stored bytes) and, before it fails, to one chunk, for a write down to 8 MB of chunk data, and never below one chunk (one shard,
in a write into part of a sharded array). A read that has the GPU to itself keeps the part and does it in rounds where
it can: the files are read once, then a few chunks at a time are copied, decompressed and placed in one set of GPU
buffers, which the next read uses again. The values and the files are the same, more slowly
(CPPZARR_GPU_PROFILE=1 says when a call did so). A call's setup (the streams and events of its slots, made the first time) short of
memory makes room in the same way, its own buffers and the idle ones freed or, beside other calls, once after a wait
for them, and is tried once more; then the call fails "GPU: Not enough GPU memory for this read (N MiB of GPU memory
free, for its setup): ..." (or "Not enough pinned host memory ...", for a read's small pinned buffer). If its smallest part still has no room while other
GPU reads or writes are under way on that GPU, it waits for them to end, all its waits together up to its time limit
(CPPZARR_GPU_TIMEOUT), and tries once more at each part that falls short, the rest of it in parts of their planned size again (GPU reads and writes that other threads start
on that GPU meanwhile wait at their start until it has made the buffers of a part after its turn, so that it is left alone to free
the library's idle buffers and they do not take that memory first: a read up to CPPZARR_GPU_TIMEOUT if set above 0,
else 30 s, as its size is not known yet; a write up to its own time limit, by default 30 s and 1 s per 50 MB of its
data, and that also where CPPZARR_GPU_TIMEOUT is 0: the gate always has a limit; then each goes on as before, its
stream checked again for a capture begun meanwhile, so the wait never fails a call. Calls on other GPUs are neither
waited for nor held: a free waits for the GPU work of its own CUDA context alone, measured on a V100 and a TITAN V.
On one GPU, two calls short of memory go one after the other, and new calls wait at its gate through both turns;
CPPZARR_GPU_PROFILE=1 says how long a call waited there).
Then a read goes on without GPU buffers: its chunks are decompressed on the CPU into pinned host memory, about 64 MB at a
time, and the GPU places the values from there. So does at once a read that has the GPU to itself where even the smallest
part has no room and rounds would have it for one chunk at a time only, or where the GPU would have to decompress eight
times or more for less than 512 KiB of values each, which takes it longer than the CPU. (The first such read of a process
pins that memory, about 0.5 ms a MiB, and it is kept for the next. Not with CPPZARR_GPU_STRICT=1, unless its chunks are uncompressed, nor in a
call that borrows from PyTorch's or CuPy's allocator, which asks that first.) A write goes through host memory (below).
Such a read, and a write that cannot, fails with a `cppzarr.GpuError`, "GPU: Not enough GPU memory for this read
(57 MiB more needed, 17 MiB free, for its smallest part): ...", with no GPU work left running
(`work_may_still_run` False) and none of its GPU buffers kept (while other GPU reads or writes are under way,
they are freed later). The library cannot free what other code
holds. Memory that PyTorch's or CuPy's allocator caches counts as used until
`torch.cuda.empty_cache()` or `cupy.get_default_memory_pool().free_all_blocks()` gives it back (in MATLAB, clearing
gpuArrays that are no longer needed), which the error says (while the work of a call that timed out may still run it
leaves torch.cuda.empty_cache() out, and on that work's own GPU both: see "its work may still write into out" above; the
same for a CUDA context marked "cannot tell": in that context it advises no free, and in any other it leaves
torch.cuda.empty_cache() out). In a Python process that has loaded PyTorch or CuPy, the error ends with the setting that
lets the call borrow what they hold idle (CPPZARR_GPU_LEND=1, below), unless it says that other work is stuck or that
the kernels' own memory is short; how much they hold, it does not look up or say.

Beside another program on the same GPU that takes the free memory while reads run, until less is left than a read needs,
reads continue on the CPU until memory is free again; with `CPPZARR_GPU_STRICT=1` they end in the error. With only about 8 to 16
MiB of GPU memory free, reads of small chunks (64 KiB) can take up to about 4 times as long as on the CPU with 4 CPU threads,
and up to about 5 times with 16 (reads of 64 MiB on an A100). In 1.9.0 they failed.

After several threads have read at the same time with little GPU memory free, a single reading thread can go on reading
one part at a time instead of two. `gpu_release_buffers()`, called while no other GPU read or write is under way, ends
that. (1.9.0 ended most such readers with an out-of-memory error; where it did not, they read to the end.)

`gpu=True` reads also need the output array's memory,
which CuPy makes before the read. The memory the driver keeps for the kernels themselves (about 3 MiB a multiprocessor:
250 MiB on a TITAN V, 338 on an A100) is lost for a moment when the driver fails to enlarge it, for any code of the
process, and a kernel launched before it is back finds no memory: the library then launches once more, and where other
code has taken that room, the call fails with the same error, "(... MiB more needed, ... MiB free, for the GPU kernels'
own memory)", keeping no GPU buffer.

A write needs more GPU memory than a read, because nvCOMP's zstd compressor takes about 0.65 GiB on an
A100 however small the part. A write that finds less for its smallest part copies its data to host memory and
compresses it there: the files are those of a write from a NumPy array. It is slower, and keeps no GPU buffer.
It says so once on stderr ("cpp-zarr: GPU memory is too short for this write's smallest part (...), so this GPU write
copies its data to host memory and compresses it on the CPU ..."). The copy takes no GPU memory where the data has no
gaps, in any order of its axes; a view with gaps (`t[:, ::2]`) needs room for one plane, the data's size over the length
of its last axis, and fails with the sized error where that is not free either. The data, and two buffers of a chunk's
size for each thread, must fit in host memory beside what the program already holds and what the machine and its job have
left; else the write fails with the sized error too.
What still fails: with CPPZARR_GPU_STRICT=1 every such write; a process's first GPU call where the GPU has no room for
the library's kernels and streams; and a write the kernels' own memory is lost for once its work is queued. With
CPPZARR_GPU_LEND=1 a write borrows first, and goes through host memory only where no allocator had what it needed in its
turn. In C++ a write given a `GpuZarrScratch` gets the sized error: lend it more, or call again without one.

PyTorch loads its own GPU kernels at the first operation that needs them, which takes up to about 75 MiB of GPU memory
outside its allocator. If less is free at that moment, it fails with "CUDA error: out of memory", and its kernels stay
unusable in that process, even after memory is freed. So run one GPU operation before the memory fills up, for example
`torch.zeros(1, device='cuda').add_(1)`, or leave about 80 MiB free.

The library's own kernels need the same, though much less: a process's first GPU read or write on a GPU loads them, for
which the driver takes a few MiB that must be free on the device itself. What PyTorch or CuPy keeps idle does not count, and
lending a block of it does not help. On a full GPU that first call fails with "GPU: cuModuleGetFunction: out of memory",
as in 1.9.0; in Python the error also says what to do: make one small GPU read before the program fills the GPU,
or have the caches given back before the first call (`torch.cuda.empty_cache()`,
`cupy.get_default_memory_pool().free_all_blocks()`). With CPPZARR_GPU_LEND=1 a Python call has the allocator of its
output (a write: of its data) give back what it caches, at most once a second for each GPU, and tries again; that is
PyTorch's or CuPy's, not the other one.

nvCOMP's start: the first time a GPU (a CUDA context) decompresses or compresses with nvCOMP, the driver takes GPU
memory for it that is never given back: 2 MiB, and for zstd decompression about 0.45 MiB for each of the GPU's
multiprocessors more (38 MiB on a TITAN V, 50 on an A100, 70 on a B200), unless other kernels of the process have made it take that
already (after ordinary PyTorch operations it took none). Through 1.9.0 a start that found less failed with "nvCOMP
could not start decompressing (status 1000, ...)" (nvCOMP 5 and 6 then keep failing in that process, whatever is freed),
and could make the caller's own kernels fail to launch. Now cpp-zarr starts nvCOMP only with 16 MiB free beyond the
call's buffers (for zstd decompression 16 MiB and half a MiB a multiprocessor: 70 MiB on an A100, 90 on a B200; where
the driver loads modules eagerly, as with CUDA_MODULE_LOADING=EAGER, 24 MiB more, and the multiprocessors' share for
every codec). That is enough in a GPU's primary context, the one PyTorch, CuPy and MATLAB work in; in a context that a
C++ program made with cuCtxCreate, zstd's decompressor can take more (nvCOMP 6.1 on a TITAN V: 38 MiB with a primary
context active in the process, 346 with none; with eager loading 116 and 424, against 58 in the primary context), and a
start that finds less fails there: that codec's work in that context then stays on the CPU. One call at a time on each GPU grows its GPU buffers or starts nvCOMP, so that no other call of the
library takes the memory just found free; the others wait for it, within the one time limit of all a call's waits
(CPPZARR_GPU_TIMEOUT; its default where that is 0). A call whose wait for that ends with nvCOMP still to start does the
codec's work on the CPU ("another GPU call's first use of nvCOMP on this GPU was still under way after ..."), and the
next call tries again. Before zstd's decompressor starts with less than 1 GiB free beyond all that, the library loads a
small module of its own that makes the driver take the multiprocessors' share then (that load waits for the GPU work
under way too, so such a first read beside other GPU work takes longer): other code that takes the free memory after
that no longer makes the start fail, and where the load finds no room it is simply tried again, which nvCOMP's own start
does not allow. With more free it loads nothing: the start is then as in 1.9.0, and fails for the process's life if other
code takes all of that memory while nvCOMP waits. A call that
finds less frees the library's own kept buffers, and if its buffers then fit and the start's room beside them does not,
reads or writes those chunks on the CPU for that call (a
write: all of it, through host memory), saying so once on stderr ("cpp-zarr: nvCOMP is not available (GPU memory is
too short for nvCOMP's start on this GPU ...") and trying again at a later call; with CPPZARR_GPU_STRICT=1 it fails
instead. For a second after a call made room in vain where the start alone had none, calls on that GPU make none for it: they only ask
the free memory, and start nvCOMP if it is there. A call whose buffers do not fit even without the start is short of
GPU memory as described above. The memory must be free on the device: what
PyTorch's or CuPy's allocator caches does not count. So make a process's first GPU read and first GPU write of each codec before
the program fills the GPU, or give the cache back once before it (`torch.cuda.empty_cache()`,
`cupy.get_default_memory_pool().free_all_blocks()`): until nvCOMP has started, every such call uses the CPU (one
that finds no room for the library's own kernels fails, as above). A start that fails all the same is tried once
more; then this call and that GPU's later ones do that codec's work on the CPU (strict: they fail, this one with
"nvCOMP's zstd decompressor could not start on this GPU ...").
The stderr note is the process's (and so is the reason C++'s
gpuZarrNvcompVersion(..., false) and MATLAB's zarr:noNvcomp warning give): it then names that reason although other
GPUs still use nvCOMP. A first use waits for the GPU work under way on that GPU, the caller's own
included, inside nvCOMP and outside CPPZARR_GPU_TIMEOUT (5.7 s behind a kernel of 6 s on an A100).

#### Borrow GPU memory from PyTorch or CuPy
GPU reads and writes use the library's own buffers (above). CPPZARR_GPU_LEND says when Python's borrow memory from
PyTorch's or CuPy's allocator instead. It is read once a process, at its first GPU read or write:
- not set, or empty: a read that is short of GPU memory borrows what that allocator holds idle, and nothing else changes (next paragraphs)
- `1`: reads, batches and writes borrow their buffers wherever they can, also where the GPU has room (further below)
- `0`, or any other value: nothing is borrowed

By default memory is borrowed from PyTorch 2.3 and CuPy 13.0 on, not from older versions.
Memory is borrowed only for arrays in the GPU's primary CUDA context, and not while a context of the program's own is current on that GPU.
With CuPy, memory is borrowed by default only on the legacy default stream (so not with CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1); with `CPPZARR_GPU_LEND=1` on the others too, so delete no CuPy stream whose work still runs.
As with any request to the pool, free no array that work on another stream or in another context still uses (PyTorch: `record_stream`): the pool
counts its memory as free at once, and a read may borrow it.
C++ callers can lend memory themselves (`GpuZarrScratch` in `gpureadzarr.h`), and the MATLAB functions never borrow.

With the variable not set, `read_zarr` and `read_zarr_batch` into PyTorch tensors or CuPy arrays (`gpu=True`'s too) borrow where the free GPU
memory holds only a part of its buffers and PyTorch (for a tensor) or CuPy (for a CuPy array; in a batch the first output of each order decides) has a piece idle that
holds all of them (or all that the read needs in fewer rounds): memory of arrays that the program has let go. The allocator is not made to ask the GPU
for memory or to empty its cache, and has the piece back before the read returns, except after a time-out, when it stays out until that work has ended. While a read has it, the piece counts in
PyTorch's `memory_allocated()`, and can raise `max_memory_allocated()`. The GPU's free memory and the buffers that the library keeps are afterwards
what they are with `0` (pinned host memory too, which is never borrowed), except for what depends on the time with `0` too: when nvCOMP found
no GPU memory to start, the library tries again after a second. The values are those of `0`; some reads that fail with `0` for want of GPU memory work.
Pinned host memory takes GPU memory too: nothing up to about 880 MiB in the whole process, then 2 MiB for each further GiB (measured with one driver).

**Beside other Python threads**, as those of a PyTorch DataLoader with workers and Jupyter's own, only a short read borrows: one on the main thread, of
at most 64 MiB of decompressed and about 32 MB of stored data, that is expected to take less than 200 ms in the borrowed memory. No other thread runs Python code while it has the
memory, and so none can need it: the read keeps the GIL (Python's lock) for that long. It does so only where
- each of them waits in a way that is known to run nothing meanwhile: in `queue.get`, `Event.wait`, a lock, a socket, a selector, `time.sleep` and other
  functions of Python's, or in one of a library that this version knows (as ZeroMQ's in Jupyter). Else, and after a look at a thread that it did not know, nothing is borrowed.
  Of your own functions only those that wait in `time.sleep` are known, not one that calls a lock's `acquire` or a socket's `recv` itself.
  A generator that calls `time.sleep` in its own body counts as working (Python 3.11 on)
- none of them that Python's `threading` module did not start (Qt's, `_thread`'s, a C library's) is inside a Python function. After one was ended there from outside, as by
  `QThread.terminate()`, the process can borrow beside other threads no more. A C library's thread that calls Python only now and then is not known before a read has held it up once
- Python's garbage collection is on, or has run once since the program's first GPU read
- the system lets it look. In containers whose filter does not let a process read its own memory by process_vm_readv (Docker before 23.0 and containerd before 1.7, by default),
  a program with other Python threads borrows only with `CPPZARR_GPU_LEND=1`; `CPPZARR_GPU_PROFILE=1` says so
- the read gains more than the others lose, by the CPU time that they used for each of the last twenty reads of about that size. So nothing is borrowed beside a thread that
  computes about as long as a read takes, nor by the first such read of a program. Nor beside a library that starts and ends threads of its own for each step, whose time cannot be told from theirs

Other Python threads stand still while a borrowed read runs, by the forecast at most 0.2 seconds at a time. A program that then waits for one of them can take longer by up to
that read's time. After a stretch in which borrowing held up the program's other threads, it can take some hundred reads,
in rare cases more than a thousand, until the library borrows again. Beside a thread that uses much CPU time, some runs of a program borrow in most reads and others hardly at all.
`CPPZARR_GPU_LEND=0` turns borrowing off. A program that imports `cppzarr` for the first time in a function that runs as Python ends (`atexit`) should set
`CPPZARR_GPU_LEND=0` before that import.

A thread that waits a millisecond or two at a time (one that polls, or fetches many small things) then gets about half as many turns a second, if
one such read follows the other. Should a read's work take more than 2 s, the others run again, a message says so once, and
the process borrows beside other threads no more. A Python told to run without the GIL (`PYTHON_GIL=0`) borrows nothing.

Borrowing by default is for programs that read and compute in turn on one thread. Nothing is borrowed where something else could need that memory meanwhile, or where that cannot be told:
- while another thread of the program's is there, but for the short reads above. Reads made on another thread than the main one borrow only with `CPPZARR_GPU_LEND=1`. (The threads of tqdm and of TensorBoard's writer do not count, nor do the library's own that a
  `read_zarr_batch` into host memory leaves, once all its reads have ended.)
- for writes
- where borrowing would not make the read faster. A zstd read borrows where a forecast from the headers of its chunks, corrected by this process's own
  reads, tells that it would be: with chunks of 128 KiB to 4 MiB decompressed, with Blosc up to 32 MiB (in blocks of 32 to 256 KiB). A read with other chunks or another
  compressor (lz4, gzip, ...) borrows only where the GPU has no room even for its smallest part, so that the CPU would decompress it or it would fail.
  What is borrowed is one idle piece that holds all the GPU buffers of the read, done whole or in rounds. A zstd read of several parts asks first for a piece for two parts
  at once, about twice as large as for one (574 instead of 280 MiB for 805 MB in chunks of 64^3 on a TITAN V)
- for arrays that are not compressed or whose chunks nvCOMP does not decompress, without nvCOMP, with GPUDirect Storage, and where a part of the read mixes codecs
- for other GPU memory than PyTorch tensors and CuPy arrays, and for idle memory of another CUDA context than the output's
- for an output on another GPU than the calling thread's current one: make that GPU current first (`torch.cuda.set_device`, `cupy.cuda.Device(n).use()`)
- while a CUDA graph is being captured, inside `backward()`, under a tool of `sys.monitoring` (some debuggers, profilers and coverage), or, but for the short reads above,
  with Qt, gevent or eventlet loaded; while the process has another Python interpreter (`concurrent.interpreters`)
- with an allocator that is not the library's usual one, CuPy's pool with a limit or managed memory (the latter whatever CPPZARR_GPU_LEND is), or PyTorch's
  `max_split_size_mb` or `roundup_power2_divisions`; while PyTorch records its memory history or a callback of the program's follows its memory.
  (A CuPy memory hook of the program's does not hear of what a read borrows)
- in PyTorch 2.5 to 2.7: while any thread of the program is inside `torch.cuda.use_mem_pool`; in a program that has PyTorch's class `MemPoolContext` under a name of its own, or a
  class made from it; and in a free-threaded Python
- after an error that shows an allocator to be other than this version knows it, as after an update of PyTorch or CuPy: a `RuntimeWarning` says so once,
  and reads go on without its memory for the rest of the process
- in a program with an audit hook (`sys.addaudithook`), which would run in the middle of the read
- once asking for the memory, or giving it back, has taken longer than 1 s, as when a finalizer of the program's waits for a lock that the reading thread holds: the read goes on
  without the memory, a line on stderr says so once, and reads borrow nothing for the rest of the process
- before nvCOMP has started for the array's codec. A program that fills the GPU before its first compressed read borrows nothing; make one read first.
- after a time-out. After a call that timed out, reads in this process borrow nothing more on that GPU, and nothing on its other GPUs until the work has ended and one more call has run on that GPU.

Two kinds of threads cannot be seen: C++ threads that allocate GPU memory by themselves, and a C library's own thread that sleeps in C
and calls back into Python during the read. A program that has one, and needs its
cached memory to the last piece, sets CPPZARR_GPU_LEND=0. A C thread that keeps its Python state while it waits, works briefly in Python and ends between two
reads isn't counted in full.

The same GPU in another computer can be a few milliseconds faster or slower, mostly because the file is read at another speed; the library corrects its
forecast from the first read that goes each way. After a look that found nothing to borrow, the next reads of about that size on that GPU
do not look again for a while, at most 5 seconds; one that could do with a much smaller block still does. The same goes for reads of any size after two in a
row found other threads busy. A read that borrows ends this. Without CPPZARR_GPU_LEND=1 it can take longer: looks in vain and loans that did not pay may
together cost 2 % of the time spent reading, or 20 ms where that is more.
With CPPZARR_GPU_LEND=1 too, the library waits a while before it asks again after a question in vain; only a read that would fail without the memory always asks.
But it does not ask whether borrowing pays: a read that asks borrows what there is, also where its own way would be as fast, and while other Python threads work.
With CPPZARR_GPU_PROFILE=1 every read that is short says on stderr what it borrowed, or why nothing.

Set CPPZARR_GPU_LEND=1 only for a program that allocates no GPU memory while reads or writes run and leaves some free on the device
beside what it caches (60 MiB were enough in our test, 24 were not), or for a process that only loads data. What a call
borrows comes out of the memory that PyTorch or CuPy cache for the program's own next requests, so a training step
beside reading threads can fail with an out-of-memory error, although it had the room without them: on an A100 with 2
GiB cached by PyTorch and 220 MiB free, beside four threads reading 32 MiB zstd arrays, all of 3,375 steps failed, and
none of 857 without borrowing. It helps where that allocator holds idle what the calls lack
(`torch.cuda.memory_reserved()` less `torch.cuda.memory_allocated()`, about): there, on that A100, the four threads'
reads were about six times as fast as without borrowing. (One reading thread made no step fail there, and borrowing
gained nothing; with 24 MiB free instead of 220, one was enough to fail every step. On a TITAN V borrowing gained
nothing with four reading threads either.) A program that reads, then computes, in one thread read with 60 to 140 MiB
free where without borrowing its reads were slower or failed, and no step of its failed; with 24 MiB free beside 2.4 GiB
cached, though, every step failed, probably because a borrowed block stays in the cache after the read, and the
program's own requests may not fit into it without a remainder.

With CPPZARR_GPU_LEND=1 a GPU read into a PyTorch tensor or a CuPy array (`gpu=True`'s among them), and a GPU write from one, borrows
its GPU buffers for the length of the call from that library's allocator (PyTorch's caching allocator, CuPy's
memory pool) and gives them back before it returns: cpp-zarr keeps no big GPU buffer of its own between such
calls. Memory known only by its `__cuda_array_interface__` (or under another allocator) borrows from PyTorch's or
CuPy's allocator when the process already uses one on that GPU (the ones that have lent there, the last first, else
PyTorch's, then CuPy's; nothing is imported for it), and keeps the library's own buffers otherwise. The memory stays in that allocator's cache, where your own allocations reuse it, which the allocator
empties before it raises an out-of-memory error, and which `torch.cuda.empty_cache()` or
`cupy.get_default_memory_pool().free_all_blocks()` gives back to the device; PyTorch's and CuPy's memory
statistics count it (reserved between calls, allocated during one). (Right after GBs go back to the device, the
driver clears them, and copies from host memory, a GPU read's first step, run at half speed meanwhile: on an A100
for about 2 s after 76 GB were freed, which made reads of 64 MiB take 1.3 times as long.) It is about
what the library keeps for such a call otherwise: 0.3 GiB for a read of 64 MiB and 1.75 GiB for one of 1 GiB in parts of
64 MB (borrowing reads always use those), 0.9 and 3.1 GiB for such writes (the arrays above). A call borrows what the last calls of its kind (read or write) and size needed, on the stream
it runs on: the first call of a new kind or size borrows nothing and makes and frees its buffers itself (once
slower), and so does the part of a call that needs more than it was lent. It is taken as the call starts and
given back as it ends, also while another thread captures a CUDA graph (the allocator is asked with the thread's
capture mode relaxed); a call whose own thread's current stream is being captured borrows nothing. A small call whose
need only the free memory and the cache together would hold borrows nothing either: it works in what is free, one part at
a time, about as fast as without borrowing, and leaves the cache as it is. When the GPU is
short of memory, calls that borrow wait for one another in the order they came, each up to its time limit, so that
every call gets the memory in its turn: a call whose allocator cannot give it what it needs waits in the Python
wrapper, one line per GPU, and calls that start while one waits take nothing and wait behind it; the first in line
asks again (its own allocator, then the GPU's other one that has lent) as the others give their memory back. A call
that cannot have it even alone takes the memory one of its parts needs as the library planned it (which every call
reports: GpuZarrScratch's least), or nothing, never less (a smaller block would hold none of its parts and take memory
its own buffers then lack), keeps its place at the head of the line to its end, and works in parts as planned (one at
a time in what it got, the next one in buffers of its own when there is room beside it), or, lent nothing, as without
borrowing (in smaller parts that fit the free memory, above). The wait has a limit:
CPPZARR_GPU_TIMEOUT if set above 0, else (also where it is 0) 30 s for a read and 30 s plus 1 s per 50 MB for a write;
then the call goes on as it would have. Once the allocator has refused a block (it empties its cache first), it
is not asked for as much again until its room (the free memory and its cache) holds it, or it has given a block of as
much since; under an artificial cap
(`torch.cuda.set_per_process_memory_fraction`) calls can so be slower: leave borrowing off there. So can
many large lz4 writes made at once from several threads on a GPU short of memory (8 of 1 GiB on an A100 with 12 to
13 GB free took 1.04 to 1.13 times as long as without borrowing): leave it off there as well. Emptying the allocator's
cache (`torch.cuda.empty_cache()`, `free_all_blocks()`) right before several large zstd writes at once makes them start
later when they borrow: each borrows one large block, and the driver is slow to give memory again that was freed a moment
ago. With the cache emptied before each of several bursts of 8 zstd writes of 256 MiB on an A100, the bursts from the
second on took about 1.2 times (PyTorch) and 1.3 times (CuPy) as long as without borrowing; with 3 s between the two, or
the cache left alone, no longer. So with borrowing on, leave the cache to the allocator, which empties it itself when it
needs to. A request
of the wrapper's that PyTorch's allocator refuses counts there as an out-of-memory event: it adds to
`torch.cuda.memory_stats()['num_ooms']`, runs the OOM observers registered with PyTorch, and PyTorch empties its own
cache before it refuses (CuPy's pool frees its free blocks). A read or write made by code that runs inside such a
request (an OOM observer, a CuPy memory hook, a finalizer) borrows nothing and does not wait in the line: it uses the
library's own buffers. The line is
cpp-zarr's own: the calls of its sibling library cpp-tiff in the same process wait in a line of their own, so a call
of one can be refused memory a call of the other holds (it then runs once more, below). While a call of either may
still have timed-out work running on a GPU, neither wrapper asks an allocator there for memory it may refuse (a
refusal frees the cache, which waits for that work): each asks the other's `_gpu_lost_work`, without importing it.

With CPPZARR_GPU_LEND=1 the library still keeps its own GPU buffers for calls that need less than 64 MiB (a few chunks),
calls on other GPU memory where the process uses neither allocator on that GPU, a call that the allocator gives cached
memory of another CUDA context than its array's (after two in a row, it is not asked for such arrays again), C++ calls that lend it no memory, and the MATLAB functions; pinned host memory is kept in every case. Those C++
calls and MATLAB functions, in a process whose Python calls borrow, cannot use what these leave in PyTorch's or CuPy's
cache and can fail for want of GPU memory sooner: leave borrowing off in such a process, or lend the C++ calls memory of
the same allocator (`GpuZarrScratch`).

A call that borrows and fails for want of GPU memory, a small call kept on the
library's buffers among them, is run once more in its turn: it waits at the head of the line until no other
borrowing call is under way on that GPU, asks the allocators it borrows from for as much memory as it needed, and
runs with it, the line held: the allocator hands over what it caches (other calls' borrowed memory
among it), and gives back to the device what it caches when it must refuse (CuPy's pool, where the device has less
free and no block that holds as much came back to the pool, is not asked: it is made to give back its free blocks on that
GPU, as below); given none, it runs with none. Where the
error counted nvCOMP's start ("N MiB of it for nvCOMP's start") and it gets none, it runs borrowing nothing:
where only nvCOMP's start lacks room, that codec's work on the CPU, and where
the buffers do not fit alone the call is made as without borrowing; the library then keeps its own buffers after the call, as such calls do. A call that borrows whose setup (the
streams and events a slot makes at its first use) finds no GPU memory is first made again after its allocators gave
what they cache on that GPU back to the device, at most once a second for each GPU (see below). A read that is
still short of GPU memory then, no allocator having enough to lend, is made a last time as without borrowing (in smaller parts, or
decompressed on the CPU, with the same errors), and for 50 times as long as was spent in vain (at most a minute; or twice as long as the
last time up to 5 s, whichever is longer) the reads of its kind and size on that GPU begin so, and ask again only where that fails
or, once, when a larger block has been given back. The error of a call that fails all the same says what the Python wrapper asked that library's allocator for, and
what it got, when it ran the call once more.

nvCOMP's start takes its memory from the device, beside any memory a call borrows, which cannot hold it. A Python call that borrows (a small one kept on the
library's buffers too) and finds it short has its allocators (PyTorch's caching allocator or CuPy's pool, the ones it
borrows from) give what they cache on that GPU back to the device, and runs once more, where nvCOMP starts: once for
each nvCOMP codec (its decompressor, its compressor), GPU and process, and never while a call's timed-out work may
still run on any GPU of the process (cpp-zarr's, or the sibling library cpp-tiff's, whose wrapper says so), nor while
any CUDA context of the process is marked "cannot tell" (above): then the codec's work goes to the CPU. Here, and for a
call's setup, cpp-zarr makes an allocator empty its cache on that GPU only, on purpose (the run once more above
can do so too): it asks PyTorch's for the device's whole memory, which it refuses after emptying its cache (on an A100
0.04 s with 1 GiB cached, 0.7 s with 24 GiB), and this counts as one more out-of-memory event in
`torch.cuda.memory_stats()['num_ooms']` and runs the out-of-memory observers registered with PyTorch; CuPy's pool it
makes free its free blocks there (its `free_all_blocks()` with that GPU current), with no request it must refuse (which
would also run Python's garbage collector twice: on a TITAN V 22 to 40 ms). Either waits for the GPU work under way on
that GPU, not on others. The call made again after a give-back for the start borrows no block where the device then has
room for the start and the call's own buffers, so that a block does not take the start's room. Where memory that other
code holds still leaves too little, the call does the codec's work on the CPU as above; where the device has the start's
room but not the call's buffers beside it, the run once more lends it those (or, when its allocators have none to give,
borrows nothing, as without borrowing: where only nvCOMP's start lacks room, that codec's work on the CPU, and
where the buffers do not fit alone the call is made as without borrowing).
Where every allocator the call may borrow from says it caches nothing free on that GPU (PyTorch's reserved memory less
its active and inactive split blocks, what `torch.cuda.empty_cache()` would free; CuPy's pool's free bytes; one that
cannot say counts as caching) and the call holds no block of theirs, there is nothing to give back: the wrapper says so
to the library (`GpuZarrScratch`'s `nothingCached`, the same field and binding bit, 4, as the sibling library
cpp-tiff's), which then does that call as one that borrows nothing does (the CPU route at once, no run once more, no
allocator asked). A call that holds a block says nothing of the kind: its block goes back before a give-back, which can
then free the memory cached around it too. The wrapper keeps an answer for a GPU for a second at most, drops it when it
gives a block back to an allocator there, and looks again at the next call after an allocator there refused, freed its
cache or gave it back, and at once after a call that took the CPU route for want of the start (`startShort`): an
allocator found caching then makes the next call ask. With `CPPZARR_GPU_STRICT=1`, where the CPU route is an error, a
kept "nothing cached" is not used: the allocators are asked at each call; and a call that would fail there for want of the
start, the library's one request spent or gone to another call, gives the caches back once more and is made a last time
(when one of its allocators may cache something, or another borrowing call is under way). A call that took the CPU route for the start
reports what that route needed, not the GPU route's plan, so that the next calls are not lent a block that cannot help
the start. A small call (one kept on the library's own buffers) that takes the CPU route for want of the start, or lacks
GPU memory, or runs one part at a time for want of it twice in a row, while an allocator it can borrow from caches some
there has its kind lent from then on for that GPU, what it needs and no more, until nothing is cached there, the
allocators have no block for it, or such a call, tried again on the library's own buffers after 1 s, then 2, 4 and up to
60, is no longer short. CuPy's pool tells how much it caches, not in what pieces, and empties its cache before it refuses
a request: it is asked only for what the device has free, or what a block that an earlier call borrowed and gave back on
the same stream still holds beside the pieces other calls have of it (several calls share one, and the rest stays free for
the program's own arrays). So a call that works is lent nothing of memory that only the program's own CuPy arrays left in
the pool: it runs on the library's own buffers. That memory is not used while the GPU has less free than the read needs, and
this can last; `cupy.get_default_memory_pool().free_all_blocks()` ends it, as that memory then goes back to the GPU. One that fails for want of memory is run once
more with what the pool gives it, and that memory then serves the next calls. A borrowing call that runs once more for want of memory and
only then finds the start short, as the library looks for the start's room again about once a second, runs a last time,
lent what it then needs or, where no allocator has it, nothing.
The same give-back is made for a call whose setup (the streams and events a slot makes at its first use)
finds no GPU memory, at most once a second for each GPU. A C++ caller that
passes lent memory (`GpuZarrScratch`) gets the request as an error, once a codec and GPU (a setup's: once a second):
see `gpureadzarr.h`. (A call that borrows, with that room free but not its buffers'
beside it, fails "Not enough GPU memory ... (N MiB of it for nvCOMP's start on this GPU)", and the wrapper runs it once
more as above.)

#### Write a region to an existing Zarr file
````
import cppzarr
im = cppzarr.read_zarr('filename.zarr')

# Write the zarr file out normally
cppzarr.write_zarr('filename.zarr', im)

# Write to a specified region with different data (the file keeps its Zarr version)
cppzarr.write_zarr('filename.zarr', im[100:200,100:200,100:200], start_coords=[0,0,0], end_coords=[100,100,100])

# A write into an existing array compresses as its metadata says: a Zarr v3 array's blosc shuffle
# and blocksize included (v2 arrays get byte shuffle and blosc's own block size, as cpp-zarr has
# always written them)

# Writes keep the buffers of chunks over 1 MB for later calls, and so do reads for the chunk files
# over 1 MB they read ahead from network storage, up to CPPZARR_KEEP_MB MB in all (0: none; by
# default 1024, or an eighth of the memory the process may use if that is less: its job's memory
# limit, its address-space limit or the machine's memory; writes' first), so that a big array
# written or read a few chunks at a time does not allocate them again every call. On Linux the
# system may take them back while they are idle, when it or the job runs short of memory. Not
# counted there: the zstd context each writer thread keeps, with cname='zstd' about 0.2 MB at
# clevel 1 and 3 MB at 4 and 5. With
# fewer chunks of 4 MB or more than threads, every thread helps put the chunks together. A
# long-lived process that is done reading and writing for a while can free them, and the memory
# kept for the new arrays reads make (see "Threads, reading into an array" above):
cppzarr.release_buffers()
````

#### Convert a Zarr v2 file to Zarr v3
````
import cppzarr

# Only the metadata is rewritten (.zarray and .zattrs become zarr.json); the chunk files are kept.
# Files with subfolders or numcodecs zlib compression cannot be converted
cppzarr.convert_to_v3('filename.zarr')
````

#### Environment variables
Set them before the program starts, since most are read once. [AGENTS.md](AGENTS.md) lists the others.

| Name | What it does |
|---|---|
| `CPPZARR_KEEP_MB` | host memory kept between calls, in MB (1024, or an eighth of the memory the process may use; `0`: none) |
| `CPPZARR_GPU_LEND` | when GPU calls from Python borrow idle GPU memory of PyTorch or CuPy: not set, a read that is short of GPU memory, where that is faster; `1`: every call that can; `0`: none (see "Borrow GPU memory from PyTorch or CuPy") |
| `CPPZARR_NVCOMP`, `CPPZARR_NVCOMP_LIBRARY` | `0`: do not use nvCOMP, so the CPU decompresses and compresses; the nvCOMP library file to load |
| `CPPZARR_GPU_STRICT` | `1`: GPU calls fail where they would use the CPU for want of nvCOMP or of GPU memory, or because nvCOMP failed |
| `CPPZARR_GPU_TIMEOUT` | seconds a GPU call waits for its own GPU work (30 plus 1 per 50 MB; `0`: no limit) |
| `CPPZARR_GPU_READS` | threads that read files for a GPU read (128, and 7 for files already in memory) |
| `CPPZARR_CUFILE_LIBRARY` | the libcufile file to load for GPUDirect Storage, used where its nvidia-fs driver is loaded (`CPPZARR_GDS=0`: never) |
| `CPPZARR_FORK_DIRECT` | `0`: in a child made by `fork()`, calls of one thread run on a helper thread too, as those of several do |
| `CPPZARR_GPU_PROFILE` | `1`: each GPU call prints its times and buffer sizes on stderr |

#### Errors
````
# A missing array and most arguments that cannot be right raise a plain Exception; an out that does not fit, damaged
# data, a region out of range and unsupported codecs a RuntimeError; what went wrong with the GPU cppzarr.GpuError,
# a RuntimeError
try:
    im = cppzarr.read_zarr('filename.zarr')
except Exception as e:
    print(e)
````

## CMake

The C++ library can be compiled using the CMakeLists.txt file

In a program that calls `parallelReadZarr` from several threads at once, pass `useCtx=true`. With `false`, its default, all
calls share one blosc2 context, and overlapping calls can hang or crash.

### Prerequisites
1. c-blosc, c-blosc2, zstd and nlohmann/json are fetched automatically at configure time via CMake FetchContent (each from GitHub, with two mirrors), so an internet connection is required for the first configure. zlib is the zlib-ng that c-blosc2 bundles, built as a static library of cpp-zarr's own (`zlibngstaticCPPZARR`). On Linux/Mac, libuuid is built in the build folder from the tarball in the dependencies folder.
2. Currently the only officially supported compiler is gcc (9 or newer; gcc 8 builds the library, but not its tests) on Linux and Mac and MinGW on Windows but others may work
3. In a project that builds cpp-zarr inside its own build (`add_subdirectory`, FetchContent) and has a zlib or a zstd of its own: cpp-zarr makes no target named `zlib`, `zlibstatic` or after zstd (its own are `zlibngstaticCPPZARR` and `zstdstaticCPPZARR`), makes no CMake cache entry named after zlib or zstd but FetchContent's own for its zstd download, which it fetches under the name `cppzarr_zstd` (it neither reads nor changes `ZLIB_INCLUDE_DIR`, `ZLIB_LIBRARY`, `PREFER_EXTERNAL_ZLIB`, `ZSTD_INCLUDE_DIR`, `ZSTD_LIBRARY`, `ZSTD_DIR`, `PREFER_EXTERNAL_ZSTD` or `DEACTIVATE_ZSTD`), calls no `find_package` for a zlib or a zstd, and neither reads nor changes the cache entries `BUILD_SHARED`, `BUILD_STATIC`, `BUILD_TESTS`, `BUILD_BENCHMARKS`, `BUILD_FUZZERS` and `BUILD_EXAMPLES` (c-blosc's and c-blosc2's options, which it sets for them alone; its own tests are `CPPZARR_BUILD_TESTS`). It can be added before or after such a project's own zlib and zstd. `tests/parent_project` is such a project, built and tested in CI.

### Download and Install
````
git clone https://github.com/abcucberkeley/cpp-zarr
cd cpp-zarr
mkdir build
cd build
cmake ..
make -j
make install # into /usr/local, or the folder given to cmake as -DCMAKE_INSTALL_PREFIX=<folder>
````

### Reading into GPU memory
gpureadzarr.h reads regions of arrays straight into GPU memory, decompressing on the GPU (see the
Python section; Linux only for now). Building needs nothing more: the library loads the NVIDIA driver when it
first reads on a GPU, and nvCOMP (5 or 6; set CPPZARR_NVCOMP_LIBRARY to its libnvcomp file, or put it on the
library path) when a read first has chunks for it. Without nvCOMP those chunks are decompressed on the CPU
(gpuZarrNvcompVersion tells which nvCOMP is in use, gpuReadAvailable whether the GPU can be used).
````
#include "gpureadzarr.h"
zarr z("filename.zarr");
// out: device memory for 128x128x128 uint16s (cudaMalloc, or a framework's tensor)
std::vector<GpuRegion> regions{{&z, {0, 0, 0}, {128, 128, 128}, out}};
std::string err;
if(gpuReadZarr(regions, true /* C order */, stream /* or nullptr */, 0 /* threads: the default */, err))
    printf("%s\n", err.c_str());
````

### Writing from GPU memory
gpuwritezarr.h writes a region of an array from GPU memory, compressing on the GPU (see the Python
section; Linux only for now), as parallelWriteZarr writes one from host memory.
````
#include "gpuwritezarr.h"
// (the array's metadata written, or an existing one opened for a crop write, as for parallelWriteZarr)
zarr z("filename.zarr");
z.set_chunkInfo({0, 0, 0}, {128, 128, 128});
// data: device memory holding 128x128x128 uint16s in F order (element strides 1, 128, 128*128)
if(gpuWriteZarr(z, data, {0, 0, 0}, {128, 128, 128}, {128, 128, 128}, {1, 128, 128*128}, 16, true /* uuid */,
                false /* crop */, true /* sparse */, stream /* or nullptr */))
    printf("%s\n", z.get_errString().c_str());
````

## MATLAB

### Prerequisites
1. All necessary libraries are included for the Linux, Mac, and Windows versions. The releases hold `parallelReadZarr`, `parallelWriteZarr`, `createZarrFile` and `convertZarrToV3`; the two GPU functions (Linux) are not in them and are built from source: see "Build" in [AGENTS.md](AGENTS.md).
2. For Linux and Windows, a CPU with AVX/SSE support is required for the reader (Almost all modern CPUs should be compatible)

### Download and Install
1. Download the latest release for your OS from here: https://github.com/abcucberkeley/cpp-zarr/releases
2. Unzip the folder
3. You can now put the folders wherever you'd like and add them to your path if needed. Keep the mex files with their associated library files so the mex function can always run.
4. Note for Mac Users: You may need to restart Matlab before using the Mex files if you have an open session
5. Note for Windows Users: the library the mex files use (libcppZarr.dll) stays loaded until Matlab exits, so restart Matlab after updating cpp-zarr

### Usage

#### createZarrFile - Create a custom .zarray metadata file
````
% Note the created .zarray file is probably hidden by default on your system
createZarrFile('path/to/file.zarr');

% Zarr v3 metadata (zarr.json) instead, with 1024x1024x1024 shards made of 256x256x256 chunks
createZarrFile('path/to/file.zarr','shape',[2048 2048 1024],'dtype','<u2','chunks',[1024 1024 1024],'chunk_shape',[256 256 256],'zarr_format',3);
````

#### parallelReadZarr - Read a Zarr image into an array
````
im = parallelReadZarr('path/to/file.zarr');

% Read a region: [starts ends] with one start and one end per axis (1-based, inclusive)
im = parallelReadZarr('path/to/file.zarr', 'bbox', [1 1 1 100 100 50]);

% Read with 4 threads. By default a call uses OpenMP's thread count for MATLAB, which on Linux
% follows maxNumCompThreads (OMP_NUM_THREADS has no effect there). parallelWriteZarr,
% parallelReadZarrGPU and parallelWriteZarrGPU take 'threads' too.
im = parallelReadZarr('path/to/file.zarr', 'threads', 4);
````

#### parallelWriteZarr - Write an array out as a Zarr image
````
im = rand(100,100,100);
parallelWriteZarr('path/to/file.zarr',im);

% Write with a chunk size (one value per axis)
parallelWriteZarr('path/to/file.zarr',im,'chunks',[64 64 64]);

% Write with a compressor and compression level (blosc's lz4 at level 5 by default; levels go from 0 to 9)
parallelWriteZarr('path/to/file.zarr',im,'cname','zstd','clevel',1);

% Write a new array of another data type than the data's (here float16; also 'bfloat16', 'uint16', 'single', '<u2', ...).
% MATLAB has no 16-bit float class: float16 and bfloat16 arrays read as single. Logical arrays are written as bool,
% complex single and double as complex64 and complex128, and data written into an existing array is converted to its
% data type as MATLAB converts between classes.
parallelWriteZarr('path/to/file.zarr',single(im),'dtype','float16');

% Write into a region of an existing Zarr file ([starts ends] as in parallelReadZarr); the file keeps its Zarr version
parallelWriteZarr('path/to/file.zarr',im(1:50,:,:),'bbox',[1 1 1 50 100 100]);

% Write a Zarr v3 file (C order and chunk files named c/0/0/0 by default; 'order','F' still works)
parallelWriteZarr('path/to/file.zarr',im,'zarr_format',3);

% New Zarr v2 files put their chunk files in nested folders (files named 0/0/0) by default. '.' names them
% 0.0.0 in one folder, which writes much slower on network file systems.
parallelWriteZarr('path/to/file.zarr',im,'dimension_separator','.');

% Write each chunk file directly. By default each one is written to a temporary file that is then
% renamed into place, so readers never see a partly written chunk and a write that fails keeps the
% old one. Skipping that writes faster on network file systems. It is safe for a new array that
% nothing reads until the write is done (for example one written under a temporary name and renamed
% after), as long as no two writers write the same chunk.
parallelWriteZarr('path/to/file.zarr',im,'uuid',false);

% Zarr v3 with shards: 'chunks' is then the size of a shard, 'chunk_shape' that of the chunks in it
parallelWriteZarr('path/to/file.zarr',im,'zarr_format',3,'chunks',[64 64 64],'chunk_shape',[32 32 32]);

% Chunks whose values are all zero are not written (they read back as zeros); 'sparse',false writes them.
parallelWriteZarr('path/to/file.zarr',im,'sparse',false);

% Sparse matrices are refused: pass full(im). Errors have the identifiers zarr:inputError (an option or the
% data), zarr:zarrayError (a missing array, a bad compressor), zarr:dataTypeError, zarr:readError,
% zarr:writeError and zarr:gpuError.

% Writes keep the buffers of chunks over 1 MB for later calls, and so do reads for the chunk files over
% 1 MB they read ahead from network storage (up to CPPZARR_KEEP_MB MB in all: by default 1024, or an
% eighth of the memory the job may use if that is less). clear mex frees them (not on macOS: there
% they stay until MATLAB ends).
clear mex
````

#### parallelReadZarrGPU - Read a Zarr image into a gpuArray
````
% (Not in the releases: built from source, see "Prerequisites".)
% As parallelReadZarr, decompressing on the GPU (Linux; needs the Parallel Computing Toolbox and an
% NVIDIA GPU, and to decompress on the GPU nvCOMP 5 or 6: setenv('CPPZARR_NVCOMP_LIBRARY',
% 'path/to/libnvcomp.so.6') before the first read, or put it next to libcppZarr.so. Without nvCOMP the
% chunks are decompressed on the CPU and copied to the GPU, which the first such read or write of a
% MATLAB session says once with the warning zarr:noNvcomp (and on stderr);
% setenv('CPPZARR_GPU_STRICT', '1') makes such reads and writes an error instead)
im = parallelReadZarrGPU('path/to/file.zarr', 'bbox', [1 1 1 100 100 50]);
````

#### parallelWriteZarrGPU - Write a gpuArray out as a Zarr image
````
% As parallelWriteZarr, with the same options, compressing on the GPU (Linux; needs the Parallel
% Computing Toolbox and an NVIDIA GPU, and to compress on the GPU nvCOMP, as parallelReadZarrGPU:
% without it the data is copied to host memory and written as parallelWriteZarr writes it; so is a write that lacks the
% GPU memory for its smallest part, which only stderr says, once). Data of another class than
% the array's data type is converted on the host and written from there: cast it on the GPU first,
% as uint16(im), to keep the write on the GPU.
im = gpuArray(uint16(randi(1000, 512, 512, 512)));
parallelWriteZarrGPU('path/to/file.zarr', im, 'cname', 'zstd', 'clevel', 1, 'zarr_format', 3);
````

#### convertZarrToV3 - Convert a Zarr v2 file to Zarr v3
````
% Only the metadata is rewritten (.zarray and .zattrs become zarr.json); the chunk files are kept.
% Files with subfolders or numcodecs zlib compression cannot be converted
convertZarrToV3('path/to/file.zarr');
````

## Reference

Please cite our software if you find it useful in your work:

Xiongtao Ruan, Matthew Mueller, Gaoxiang Liu, Frederik Görlitz, Tian-Ming Fu, Daniel E. Milkie, Joshua L. Lillvis, Alexander Kuhn, Chu Yi Aaron Herr, Wilmene Hercule, Marc Nienhaus, Alison N. Killilea, Eric Betzig, Srigokul Upadhyayula. Image processing tools for petabyte-scale light sheet microscopy data. Nature Methods (2024). https://doi.org/10.1038/s41592-024-02475-4
