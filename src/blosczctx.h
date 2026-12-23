#ifndef CPPZARR_BLOSCZCTX_H
#define CPPZARR_BLOSCZCTX_H
// The zstd context c-blosc compresses its blocks with (blosczctx.c, compiled into c-blosc's library). c-blosc calls
// ZSTD_compress for every block, which makes a context and frees it again: 3.1 MB a block at blosc levels 4 and 5.
// CMakeLists.txt gives it cppzarrBloscZstdCompress in that call's place, which uses the context the calling thread was
// given here, and calls ZSTD_compress where there is none: in blosc's own threads, and in any other program that links
// the library. The bytes are the same: ZSTD_compress is ZSTD_compressCCtx with a new context, and ZSTD_compressCCtx
// takes nothing from the context but its memory (its parameters come from the level and the block's size alone).
#include "zstd.h"
#ifdef __cplusplus
extern "C" {
#endif
// (the library's own, not among its exports; on Windows CMakeLists.txt keeps them out of the DLL's by name)
#if defined(__GNUC__) && !defined(_WIN32)
#define CPPZARR_BLOSCZCTX_LOCAL __attribute__((visibility("hidden")))
#else
#define CPPZARR_BLOSCZCTX_LOCAL
#endif
// The context the calling thread's blosc calls use from now on (NULL: none). The caller keeps it, and takes it back
// (NULL) before the context is freed or used by another thread.
CPPZARR_BLOSCZCTX_LOCAL void cppzarrSetBloscZctx(ZSTD_CCtx* zctx);
CPPZARR_BLOSCZCTX_LOCAL size_t cppzarrBloscZstdCompress(void* dst, size_t dstCapacity, const void* src, size_t srcSize, int level);
#ifdef __cplusplus
}
// A context given to blosc for as long as this lives, taken back however its scope is left. (In an unnamed namespace:
// not among the library's exports)
namespace {
struct BloscZctx {
    explicit BloscZctx(ZSTD_CCtx* zctx){ cppzarrSetBloscZctx(zctx); }
    ~BloscZctx(){ cppzarrSetBloscZctx(nullptr); }
    BloscZctx(const BloscZctx&) = delete;
    BloscZctx& operator=(const BloscZctx&) = delete;
};
}
#endif
#endif
