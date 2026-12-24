#ifndef PARALLELREADZARR_H
#define PARALLELREADZARR_H
#include <cstdint>
#include "zarr.h"
uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords, 
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx=false,
                         const bool sparse=false);

// Same as above, with the output in C order (last axis contiguous) when cOrder
// is true instead of F order (first axis contiguous)
uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords,
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse,
                         const bool cOrder);

// Same as above, for an output that does not already hold the fill value (memory
// the caller reads into, as it is): the chunks that are missing (and the inner chunks
// missing from their shards) get the element at fillMissing (as fillValueElement
// makes it), and the others their data. With fillMissing NULL, the output is taken
// to hold the fill value already, as above.
uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords,
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse,
                         const bool cOrder,
                         const void* fillMissing);

// Same as above, into an output of any memory layout: outStrides gives, for each axis of the region, the
// distance in elements between neighboring elements of the output along it (as parallelWriteZarr's inStrides),
// so that, for example, each channel of an image goes to a plane of its own, or a region to its place in a
// bigger array. The strides along axes the region is more than one element long must be positive and place no
// two elements in one place (returns 1 otherwise, with the reason in Zarr's errString); only the output's own
// elements are written.
uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords,
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse,
                         const std::vector<uint64_t> &outStrides,
                         const void* fillMissing);

void* parallelReadZarrWriteWrapper(zarr Zarr, const bool &crop,
                              std::vector<uint64_t> startCoords,
                              std::vector<uint64_t> endCoords);

// Same as above, returning the array in C order when cOrder is true
void* parallelReadZarrWriteWrapper(zarr Zarr, const bool &crop,
                              std::vector<uint64_t> startCoords,
                              std::vector<uint64_t> endCoords,
                              const bool cOrder);

// Same as above, for a caller that gives the array back to the library instead of freeing it: with owned
// not NULL, an array of 4 MiB up to 32 MiB may be made in a mapping of the library's own (Linux; see
// OutputMaps in parallelreadzarr.cpp), or be one whose freeing the library wants to see. *owned is then not
// NULL, and the array is given back with freeReadOutput(*owned) and must not be freed with free; with
// *owned NULL it is malloc's, freed with free, as above.
void* parallelReadZarrWriteWrapper(zarr Zarr, const bool &crop,
                              std::vector<uint64_t> startCoords,
                              std::vector<uint64_t> endCoords,
                              const bool cOrder,
                              void** owned);
// Gives back an array that parallelReadZarrWriteWrapper made with *owned not NULL (owned: that value). From
// any thread; it does not throw; the array's memory must not be used after it.
void freeReadOutput(void* owned);

// Decode one stored chunk into dst (exactly dstLen bytes): check and drop the
// crc32c checksum after it when chunkChecksum, then decompress with compressor
// ("none", "blosc", "gzip" for gzip or zlib streams, or "zstd"). Returns 0, or 1
// with the reason in why.
uint8_t decodeChunk(const std::string &compressor, const bool chunkChecksum,
                    const void* src, uint64_t srcLen, void* dst, const uint64_t dstLen,
                    std::string &why);

// Several threads can decode one blosc chunk of zlib or zstd, each some of its blocks. chunkBlockBytes: the
// size of a chunk's blocks (the last can be shorter), or 0 for a chunk that one thread decodes whole with
// decodeChunk: other compressors' (a zstd frame or a gzip stream has no parts to start from), blosc's quick
// codecs' and those it stored as they are (gpu/hostthreads.h says why), one stored in less than a twelfth of
// its size, one of a single block, blosc2's own chunks and those of the delta filter, one whose header does
// not fit dstLen or srcLen, and any with BLOSC_NTHREADS above 1 in the environment.
// decodeChunkBlocks decodes the blocks [from, to) of such a chunk into their places in dst (the whole chunk's
// dstLen bytes) and writes nothing else there; false if it cannot: decodeChunk then says why.
uint64_t chunkBlockBytes(const std::string &compressor, const void* src, uint64_t srcLen, uint64_t dstLen);
bool decodeChunkBlocks(const void* src, uint64_t srcLen, void* dst, uint64_t dstLen, uint64_t from, uint64_t to);

void* readZarrParallelHelper(const char* folderName, 
							 uint64_t startX, uint64_t startY, uint64_t startZ,
							 uint64_t endX, uint64_t endY, uint64_t endZ,
							 uint8_t imageJIm);

// Whether the array in folder is read from network storage (Linux, found once per folder as the
// readers find it; false elsewhere)
bool readsFromNetwork(const std::string &folder);

// Frees the buffers the readers keep between calls, and unmaps the mappings kept for later
// outputs (see parallelReadZarrWriteWrapper; releaseBuffers in parallelwritezarr.h)
void releaseReadBuffers();
// Frees the read-ahead's buffers for chunks over 1 MB that the readers keep between calls,
// and gives back the pages kept in mappings for later outputs, to make room for a writer's
// (see keepBuffers in helperfunctions.h)
void freeKeptReadBuffers();
#endif
