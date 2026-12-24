#ifndef GPUWRITEZARR_H
#define GPUWRITEZARR_H
#include <cstdint>
#include <string>
#include <vector>
#include "zarr.h"
#include "gpureadzarr.h"

// Writing regions of Zarr arrays from GPU memory (NVIDIA GPUs, CUDA): parallelWriteZarr's write,
// with the chunks put together and compressed on the GPU and stored on the host as
// parallelWriteZarr stores them (chunk files and shards, crop writes into existing arrays, sparse
// writes, checksums). The GPU compresses blosc's zstd and lz4 streams (with byte shuffle or none)
// and the zstd codec with nvCOMP, at its one level of each whatever the array's clevel (which
// still sets blosc's block size): the chunks decode as the CPU writer's do, with other bytes.
// Arrays of other codecs (blosclz, zlib, gzip, bitshuffle) are written from a copy of the region
// in host memory by parallelWriteZarr, and so is every compressed array without nvCOMP (not found,
// or a version other than 5 or 6: see gpureadzarr.h), with the bytes parallelWriteZarr writes: the
// first read or write of a process to go to the host for want of nvCOMP says so once on stderr, and
// with CPPZARR_GPU_STRICT=1 such a write fails instead. So does a write whose compressor has not started
// in the data's CUDA context while the GPU lacks the room for its start (16 MiB free, after the library's
// idle buffers were freed), and one whose compressor could not start there (see gpureadzarr.h); a write given lent
// memory (GpuZarrScratch) is first asked, once a compressor and context, to have its caller's allocator give its cache
// back (item 9 there).
//
// Needs, at run time only, what GPU reads need (gpureadzarr.h): an NVIDIA GPU and its driver, and
// to compress on the GPU nvCOMP 5 or 6, loaded when a write would first compress with it. Linux for
// now. Environment variables: CPPZARR_GPU_WRITE_PART_MB (a write goes to the GPU
// in parts of at most this many MB of chunks, 256 by default, so that writing one part's files
// overlaps the GPU's work on the next and the GPU's buffers stay small); CPPZARR_GPU_TIMEOUT
// (seconds a write waits for its own GPU work before it fails, timed from when the work queued on its
// stream before the call is done; 0 for no limit; by default 30 plus 1 per 50 MB of the write's data);
// CPPZARR_GPU_PROFILE (each write prints where its time went to stderr).

// Whether GPU writes can run here (as gpuReadAvailable: an NVIDIA GPU of compute capability 7.0 or newer
// and a driver that works; nvCOMP is not needed for this); if not, why
bool gpuWriteAvailable(std::string &why);

// Writes the region [startCoords, endCoords) of Zarr from data, GPU memory holding the region
// (writeShape elements along each axis, inStrides elements apart along each axis), with the GPU
// work after the work on stream (a CUstream / cudaStream_t; nullptr for the legacy default stream),
// and returns once the files are written: 0, or 1 with the reason in Zarr's errString. As for parallelWriteZarr:
// Zarr's metadata is written (or read, for a crop write into an existing array) and
// set_chunkInfo(startCoords, endCoords) called before, bits is the element size in bits, and
// useUuid, crop and sparse mean what they mean there; the files are written with the call's
// threads (OpenMP's, as for parallelWriteZarr). An error that says "its work may still read the data"
// (its GPU work did not finish within CPPZARR_GPU_TIMEOUT, "the GPU did not finish this write within
// ...", or the wait for it ended in a CUDA error, "could not confirm that the GPU finished this write
// ...", or, after one that ends the CUDA context for the whole process, "this write ended with a CUDA
// error ...") returns while that work may still read data: keep it alive and do not change or reuse it (the
// write's GPU buffers in use are set aside until it has ended; until then GPU reads and writes in that
// CUDA context fail at once, as after a read's, see gpureadzarr.h). After any other error the write's GPU work has
// finished (each wait for it has a limit of its own, and after an error the write waits for it once
// more, up to the limit).
// CUDA graphs: as for reads (gpureadzarr.h). A write runs beside a stream capture in any thread and leaves it valid;
// one given a stream that is being captured, or the legacy default stream while a stream that synchronizes with it is
// being captured, fails before it queues anything ("the stream given to this write is being captured into a CUDA
// graph ...", "this write was given the legacy default stream ..."), with the capture as it was.
// The GPU work goes after the work on stream (nullptr: the legacy default stream), on the library's
// own streams (on an A100 the caller's copies on the legacy default stream at times waited behind a
// write's kernels that could not start, as behind a read's: gpureadzarr.h, README.md). Freeing the
// buffers a write outgrew, at its end, waits for the device's other GPU work, as for reads
// (gpureadzarr.h); in a CUDA context marked "cannot tell" (gpureadzarr.h, gpuReleaseBuffers) nothing is freed, and
// its slots keep their buffers, short of GPU memory or not.
// A write short of GPU memory goes on as a read does (gpureadzarr.h, "GPU memory"): one part in flight,
// the library's idle buffers freed, parts cut down to 8 MB of chunk data (a quarter of
// CPPZARR_GPU_WRITE_PART_MB when that is less) or one chunk, or one shard in a crop write of a sharded array;
// through host memory, thinner slabs. nvCOMP's compressor takes its own memory however small the part (0.65 GiB for
// zstd on an A100 with nvCOMP 6.1), so a write lacks memory where a read does not. One whose smallest part has no room,
// after its wait for the other calls, goes through host memory: its data copied there (as it lies, with no GPU memory, when
// it has no gaps; else in slabs of one plane at the least) and written by parallelWriteZarr, all of it again when parts
// before were written; it says so once on stderr and keeps no GPU buffer. It fails instead, "GPU: Not enough GPU memory for
// this write (...)", with CPPZARR_GPU_STRICT=1, when given a GpuZarrScratch (its caller lends it more, or calls again
// with none), and where there is no room for a slab either.
uint8_t gpuWriteZarr(zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                     const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                     const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                     const bool crop, const bool sparse = true, void* stream = nullptr);

// gpuWriteZarr with GPU memory lent for its GPU buffers (scratch, of the data's context; nullptr: none, as the call
// above): see GpuZarrScratch (gpureadzarr.h) for the contract. A write's parts in flight are its two slots' (one in
// each); a write through host memory (other codecs, or without nvCOMP) lays its slabs' buffers out in the block too.
uint8_t gpuWriteZarr(zarr &Zarr, const void* data, const std::vector<uint64_t> &startCoords,
                     const std::vector<uint64_t> &endCoords, const std::vector<uint64_t> &writeShape,
                     const std::vector<uint64_t> &inStrides, const uint64_t bits, const bool useUuid,
                     const bool crop, const bool sparse, void* stream, GpuZarrScratch* scratch);
#endif
