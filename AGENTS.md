# cpp-zarr: instructions for coding agents

> **Keep this file current.** It describes the branch or tag it is on. A change that alters
> anything stated here (an install step, a command or option, an environment variable, a supported system or
> version, a build, test or release step) updates this file in the same commit, and
> `python3 .github/scripts/check_agents_md.py` must pass. If something here is wrong, fix it; do not work around it.
>
> Checked against release `1.10.0`.

## What this is

A parallel Zarr v2 and v3 reader and writer (c-blosc, c-blosc2, zstd, OpenMP): any number of dimensions, shards, F or
C order, NumPy's data types and bfloat16; GPU memory reads and writes on Linux. Python and MATLAB bindings.

- Ships: the PyPI package `cpp-zarr` (import `cppzarr`); the C++ library `libcppZarr` with its headers; the MATLAB MEX
  functions `parallelReadZarr`, `parallelWriteZarr`, `createZarrFile`, `convertZarrToV3` (release archives), and
  `parallelReadZarrGPU`, `parallelWriteZarrGPU` (built from source only).
- Runs on: Python 3.9-3.15; Linux x86-64 (glibc 2.26+), macOS 13+ on Apple silicon, Windows 10+. MATLAB for
  the MEX files; a GPU is optional.
- License: BSD-3-Clause (`LICENSE`; bundled: `THIRD_PARTY_NOTICES.md`, `licenses/`). Docs: `README.md`. TIFF sibling: `cpp-tiff`.

## Use it

### Install and check

```sh
python -m pip install "cpp-zarr>=1.10" # wheels only: Linux x86-64, macOS arm64, Windows x86-64
python -m pip install "cpp-zarr[gpu]>=1.10" # adds nvCOMP; gpu=True also needs CuPy: pip install "cupy-cuda12x[ctk]"
python -c "import importlib.metadata as m, cppzarr; print(m.version('cpp-zarr'))" # 1.10.0
```

bfloat16 needs `ml_dtypes`. MATLAB: a GitHub release's `linuxMatlab.tar.gz`, `macArmMatlab.tar.gz`, `windowsMatlab.zip`
(or `allMatlab.tar.gz`, all three) holds the MEX files and library; unpack, `addpath` it. C++: "Build".

### Main entry points

#### Python

```python
import numpy as np
import cppzarr
im = np.arange(64 * 32 * 10, dtype=np.uint16).reshape(64, 32, 10)
cppzarr.write_zarr("a.zarr", im, chunks=[32, 32, 10])  # defaults: Zarr v2, F order, cname='zstd', clevel=1
cppzarr.write_zarr("b.zarr", im, zarr_format=3, chunks=[16, 16, 10], shards=[32, 32, 10])  # v3, C order
r = cppzarr.read_zarr("a.zarr", [0, 0, 2], [10, 20, 5], num_threads=4)  # 0-based, end excluded: (10, 20, 3)
c = cppzarr.read_zarr("a.zarr", order="C")  # default: the file's own storage order (here F)
```

- `out=`: the region's shape and dtype, any positive strides (NumPy, `order=None`) or contiguous in `order` (GPU: C or F).
  `write_zarr` takes `order`; `cname`: blosc's `lz4`, `lz4hc`, `blosclz`, `zlib`, `zstd`, or `gzip`, `none`. More: `create_zarr`, `read_zarr_batch`, `convert_to_v3`, `release_buffers` (`README.md`).

#### MATLAB

```matlab
im = uint16(randi(1000, 200, 200, 60));
parallelWriteZarr('a.zarr', im, 'cname', 'zstd', 'clevel', 1); % default lz4, level 5; 'zarr_format', 3
im = parallelReadZarr('a.zarr', 'bbox', [1 1 1 100 100 50]); % [starts ends]: 1-based, inclusive
convertZarrToV3('a.zarr'); % rewrites the metadata, keeps the chunks
```

- Name-value options (`'threads'`, `'chunks'`, `'uuid'`, ...); `clear mex` frees kept buffers (not on macOS). Errors: `zarr:inputError`,
  `zarr:zarrayError` (missing array, bad compressor), `zarr:dataTypeError`, `zarr:readError`, `zarr:writeError`, `zarr:gpuError`.

#### C++

Headers (`src/`; installed with nlohmann/json in `include`): `zarr.h`, `parallelreadzarr.h`,
`parallelwritezarr.h`, `helperfunctions.h`, `gpureadzarr.h` (`gpuReadZarr`, `GpuZarrScratch`), `gpuwritezarr.h` (`gpuWriteZarr`). Reads and
writes return 0, or set `get_errString()` (`gpuReadZarr`: `errString`); `zarr(path)`, `write_zarray`, `set_chunkInfo`,
`set_chunk_shape` throw `std::string`. Several threads calling
`parallelReadZarr` at once: `useCtx=true` (after `bits`), else it can hang. Build against "Build"'s `install`:
`g++ -std=c++17 <file>.cpp -Iinstall/include -Linstall/lib -lcppZarr -Wl,-rpath,$PWD/install/lib` (no `-fopenmp`).

```cpp
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
int main(){
    const std::vector<uint64_t> shape{32, 64, 5};  // F order: the first axis is contiguous
    std::vector<uint16_t> a(32 * 64 * 5, 7), b(a.size());
    zarr w; w.set_fileName("a.zarr"); w.set_shape(shape); w.set_chunks({16, 16, 5});  // default: "<u2", lz4
    w.write_zarray(); w.set_chunkInfo({0, 0, 0}, shape);
    // start, end (0-based, end excluded), shape, bits, uuid, crop
    if(parallelWriteZarr(w, a.data(), {0, 0, 0}, shape, shape, 16, true, false)) return 1;
    zarr r("a.zarr"); r.set_chunkInfo({0, 0, 0}, shape);
    if(parallelReadZarr(r, b.data(), {0, 0, 0}, shape, shape, 16)) return 1;
    return a != b;
}
```

### Environment variables and settings

| Name | Effect |
|---|---|
| `CPPZARR_KEEP_MB` | host buffers kept between calls (1024, or 1/8 of the process's memory; `0`: none), freed by `release_buffers()`; GPU ones by `gpu_release_buffers()` (uncapped) |
| `CPPZARR_MADVISE_HUGEPAGE`, `CPPZARR_OUTPUTS`, `CPPZARR_OUTPUT_MIN_MB`, `CPPZARR_OUTPUT_KEEP`; `CPPZARR_READ_AHEAD_MB`, `CPPZARR_READS`, `CPPZARR_READ_AHEAD_THREADS`, `CPPZARR_BATCH_READS_PER_THREAD` | huge pages, mapping and keeping of new read outputs; read-ahead on network storage (Linux; `README.md`) |
| `CPPZARR_FORK_DIRECT` | `0`: in a forked child, 1-thread calls also go to the child's helper thread |
| `CPPZARR_NVCOMP_LIBRARY`, `CPPZARR_NVCOMP` | the libnvcomp file to load (else the `gpu` extra's); `0`: never load nvCOMP |
| `CPPZARR_GPU_STRICT` | `1`: GPU calls fail rather than use the CPU for want of nvCOMP or GPU memory, or where nvCOMP fails |
| `CPPZARR_GPU_TIMEOUT` | seconds a GPU call waits for its work, but not inside nvCOMP (default 30 + 1 per 50 MB; `0`: none, turn waits too; other waits keep the default) |
| `CPPZARR_GPU_PART_MB`, `CPPZARR_GPU_PART_MAX_MB`, `CPPZARR_GPU_WRITE_PART_MB` | GPU read parts: at least 32 MB, about 64 (big zstd and gzip reads where there is room: up to 256); write parts 256; smaller when memory is short |
| `CPPZARR_GPU_READS`, `CPPZARR_GDS`, `CPPZARR_CUFILE_LIBRARY` | GPU file readers (cold: 128+); GPUDirect Storage (`src/gpureadzarr.h`) |
| `CPPZARR_GPU_LEND` | not set: reads short of GPU memory borrow from PyTorch or CuPy; `1`: all calls; `0`: none (see GPU; read at first call) |
| `CPPZARR_GPU_PROFILE` | `1`: each GPU call's times and buffer sizes (stderr) |

Others in `src/` and the tests are for tests only.

### GPU

- Optional, Linux only (Python, C++, MATLAB's `*GPU` functions): an NVIDIA GPU (compute capability 7.0+), its driver, no
  CUDA toolkit. nvCOMP 5 or 6 (`gpu` extra) (de)compresses on the GPU, else the CPU, said once on stderr (MATLAB:
  `zarr:noNvcomp`). `read_zarr(f, out=t)`, `write_zarr(f, t)`: `t` a CUDA tensor (`torch.uint16` too; no CuPy needed) or a CuPy array.
- Check: `python -c "import cppzarr; print(cppzarr.gpu_available(), cppzarr.gpu_nvcomp_version())"`: `(True, '')` or
  `(False, why)`, then `(version, '')` or `(None, why)`. No GPU: `cppzarr.GpuError`; `gpu=True` without CuPy: `Exception`.
- The device is the memory's (`out=`, the data), or CuPy's current one for `gpu=True`. After a `GpuError` ("GPU: ...") with
  `work_may_still_run` true, never reuse `out` or the data. A child forked after its parent used CUDA (`gpu_available()`
  too) cannot use the GPU: spawn or forkserver workers.
- End or join threads (Python: daemon ones too) that read or write GPU memory before the program ends: nvCOMP can crash then.
- GPU calls run beside CUDA graph captures (`torch.cuda.graph`) and leave them valid; on the captured stream (the default
  one there) they raise `GpuError`: `README.md`.
- A first GPU call on a full GPU fails ("cuModuleGetFunction: out of memory") whatever PyTorch keeps idle: make a small one early.
- Calls keep their GPU buffers. Short of memory, they wait, use smaller parts, then the CPU; before that, reads on the
  main thread (short ones, beside other threads) borrow PyTorch's or CuPy's idle memory.
  With `CPPZARR_GPU_LEND=1` the program's own requests meanwhile can fail (`README.md`).

### Threads and memory

- A call uses `num_threads` (Python), else `OMP_NUM_THREADS`, else every CPU the process may use; MATLAB on Linux
  `maxNumCompThreads`. `read_zarr_batch` shares one thread budget.
- Python calls release the GIL; forked children (DataLoader) read and write too (macOS: fork only while no thread
  reads or writes). On Windows, let calls finish before the program ends, or it can hang. Give each thread or process a
  share of the CPUs (all on every CPU is far slower). Free-threaded Pythons: the GIL comes on.

### Limits and pitfalls

- Damaged zstd or Blosc chunks without a checksum often read as wrong values without an error (`README.md`: storing one).
- Python raises `RuntimeError` from the library (damaged data, coordinates out of range, unsupported codecs), plain
  `Exception` for a missing array and arguments the wrapper checks (a read's `order`, too few `chunks`, `shards`, `zarr_format`): catch `Exception`.
- `uuid=False` writes chunks in place (one writer per chunk). No wheels for free-threaded Pythons on Windows.

## Work on it

### Layout

```text
src/    the library; src/gpu/: GPU code (CUDA driver API, kernels)
python/ setup.py, pyproject.toml (cibuildwheel), module cppzarr.cpp, gilrelease.h, package, tests
mexSrc/ MEX sources, compile_<name>.m (release builds)
tests/  C++ tests (CTest), test_matlab.m, make_test_arrays.py; parent_project/: cpp-zarr inside a project
```

After a change to `src/gpu/kernels.cu`: `python3 src/gpu/gen_kernels_ptx.py` remakes `kernels_ptx.h` (no GPU; with
`pip install "nvidia-cuda-nvrtc-cu12==12.8.*"`).
`python/LICENSE`, `python/THIRD_PARTY_NOTICES.md`, `python/licenses/` copy the root's (CI checks).

### Build

GCC 9+ with OpenMP (Linux; macOS: Homebrew `gcc@13`, as CI: Apple Clang has no OpenMP) or MinGW-w64 (Windows,
MSYS2 UCRT64 in CI). CMake 3.16.3+ (`ctest --test-dir`: 3.20+; older ones run no test, exit 0).
The first configure fetches c-blosc, c-blosc2, zstd and nlohmann/json.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCPPZARR_BUILD_TESTS=ON -DCMAKE_INSTALL_LIBDIR=lib # 10-30 s, downloads
cmake --build build --parallel 8 # ~80 s
cmake --install build --prefix install
```

`pip install python/` fails in a Linux clone. Build the module as CI does, against `install` (Linux; macOS, Windows:
tests.yml), in a fresh venv, the clone not under `/tmp` or `$TMPDIR` (the RPATH fails the check);
import it with `PYTHONPATH=python`:

```sh
python -m pip install numpy pybind11 ml_dtypes
EXT=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
mapfile -t MAPS < <(python .github/scripts/module_prefix_maps.py python/setup.py)
g++ -O2 -std=c++17 -shared -fPIC $(python -m pybind11 --includes) python/cppzarr.cpp -o python/cppzarr/cppzarr$EXT \
    -Iinstall/include -Linstall/lib -lcppZarr -Wl,-rpath,$PWD/install/lib -static-libstdc++ -Wl,--exclude-libs,ALL "${MAPS[@]}"
bash .github/scripts/check_module_paths.sh python/setup.py python/cppzarr/cppzarr$EXT
```

MEX files: `.github/scripts/build_mex.m` (MATLAB line under "Test") builds all six against `install`. `mexSrc/compile_<name>.m` are the release's (their first lines say what they need).

### Test

```sh
# other writers' arrays, CI's pins (Python 3.11+, network)
python -m pip install $(grep -m1 -o '"zarr==.*numpy' .github/workflows/tests.yml | tr -d '"') && python tests/make_test_arrays.py
export CPPZARR_REQUIRE_TEST_ARRAYS=1 # as CI: fail, not skip, without them
ctest --test-dir build --output-on-failure # ~29 min on 4 cores; writes 3.7 GB in build/
PYTHONPATH=python python python/tests/test_python.py # ~15 min on 4 cores; ends "cppzarr Python round-trip tests PASSED"
# (Linux: it also runs gpu_idle.py, gpu_lender.py, threads_walk.py, no GPU; they need g++ with OpenMP, Python's headers, else: NOT RUN or skipped)
matlab -batch "addpath('.github/scripts', 'tests'); build_mex(fullfile(pwd, 'install'), fullfile(pwd, 'mex')); test_matlab(fullfile(pwd, 'mex'))"
```

- `roundtrip`, `blosczctx`, `atend` (not on Windows), `lenderform`, `steptimes`, `gpuask*`, `gpuslots*`, on Linux `nothrow`, `firstfork`, `gpuagain`, `gpurounds*`, `gpulimit`, `gpuroom*`, `gpulent*` (no GPU); `gpu`, `gpucapture`, `gpulend`, `gpuwrite`, on Linux
  `gpulost`, `nvcomp_*` (no GPU: they print "skipped" and count as passed; not `nvcomp_forkfailed`); `winhandles`, `winextended` (Windows). MATLAB (licence; CI R2024b): ~35 s, 2.8 GB; ends "... PASSED".
  Before a release also with `CPPZARR_TEST_LONG=1` (all cases of the no-GPU `gpu*` ones), and with `CPPZARR_TEST_TIMES=1` on a quiet machine: then `gpuaskread` and `gpulent` also fail on times.
- No linter/formatter. Before a commit: C++ and Python tests pass, MATLAB's for changes under `mexSrc/`.

### Tests that CI does not run

They need Linux, an NVIDIA GPU (7.0+), its driver, and in a clone:

```sh
python -m pip install "nvidia-libnvcomp-cu12>=5,<7" "cupy-cuda12x[ctk]" "torch>=2.3" # unpinned: torch 2.0 (CUDA 11.7)
export CPPZARR_NVCOMP_LIBRARY=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/libnvcomp/lib64/libnvcomp.so.6
export CPPZARR_TEST_NVCOMP_VERSION=6.1 CPPZARR_GPU_STRICT=1 # 6.1: the major.minor pip installed; fails what went to the CPU
# without nvCOMP instead: unset CPPZARR_GPU_STRICT; export CPPZARR_NVCOMP=0 CPPZARR_TEST_NVCOMP_VERSION=none
```

| Tests | Need | Run |
|---|---|---|
| C++ GPU reads and writes, nvCOMP loading | the build above | `ctest --test-dir build -V -R gpu`, then `-R nvcomp` (~30 min; look for `skipped`) |
| Python GPU part of the suite | CuPy; PyTorch (CUDA), else its checks are skipped | the Python test line above; again with `CPPZARR_GPU_LEND=1`, `=0`; `CPPZARR_TEST_QUIET=1` where nothing else runs: counts borrowed reads too |
| GPU work set aside after timeouts (~6 min) | CuPy; `<dir>`: a folder it makes | `PYTHONPATH=python python python/tests/gpu_lost_work.py <dir>`; likewise |
| random programs that borrow (~15 min) | PyTorch; CuPy (FAIL: see its top) | so too `gpu_idle.py real torch`; `real cupy` |
| test_matlab.m's GPU sections | Parallel Computing Toolbox | the MATLAB line under "Test" |
| release archives: paths, symbol versions, shared names | the archives | `check_release_paths.py`, `check_release_abi.py`, `check_shared_exports.sh` in `.github/scripts/` (usage: first lines) |

Run them after a change to GPU code (`src/gpu*`, `mexSrc/*gpumex.cpp`, `cppzarrwrappers.py`), and before a release.

### CI

- `.github/workflows/tests.yml`: every push, pull requests, by hand; 20-35 min. Jobs: this file's check; C++ and Python on
  ubuntu-24.04, macos-15, windows-2025 (build, tests, the checks below; Linux: also license copies, its Python tests one
  job each for 3.11, 3.12, 3.15, 3.14t, 3.15t); `tests/parent_project`; MATLAB R2024b on the three, the Windows MEX files as artifact
  `mex-windows` (14 days). Every job gates; none builds a release or publishes.

### Conventions

- The library exports its API only (no C++ runtime, zlib, zstd, or name cpp-tiff's library exports), and the MEX
  files run no OpenMP of their own: the `check_*` scripts in `.github/scripts/` fail otherwise. Run them as tests.yml
  does. MEX files and library change together.
- The Linux wheel image pinned in `python/pyproject.toml` changes only with cpp-tiff's (one shared libgomp).
- Commit messages: what, why, how it was checked, with numbers. Branches: `main` (latest release), `dev`.

### Releases

- The version is in `CMakeLists.txt` (`project(... VERSION ...)`), `python/setup.py` (`version=`), the pybind11 line
  of both `THIRD_PARTY_NOTICES.md` copies (add the release) and "Checked against release" above; `tests.yml`'s `cpp-tiff==` pin follows its releases.
- A release: a tag `vX.Y.Z`, a GitHub release (notes, MATLAB archives), wheels on PyPI. Agents prepare it ("Never").

## Never

- Never commit data files, test arrays, credentials, or a site's host names, paths, user or dataset names.
- Never tag, publish or upload without a maintainer's go for that release; never force-push.
- Never add a `CLAUDE.md` (but a root one whose first line is `@AGENTS.md`), `.claude/CLAUDE.md`,
  `CLAUDE.local.md` or `AGENTS.override.md`: tools would read it in place of this file.

<!-- agents-md: template 1; modules: gpu compute -->
