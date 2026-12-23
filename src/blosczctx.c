// The ZSTD_compress that c-blosc's blosc.c calls (see blosczctx.h). This file is part of c-blosc's library, so that the
// library is whole for any program that links it, and is compiled with its definitions: ZSTD_compress is zstd's own here.
#undef ZSTD_compress
#include "blosczctx.h"

// (a plain pointer, with nothing to run when its thread ends)
static __thread ZSTD_CCtx* bloscZctx = NULL;

void cppzarrSetBloscZctx(ZSTD_CCtx* zctx){
    bloscZctx = zctx;
}

size_t cppzarrBloscZstdCompress(void* dst, size_t dstCapacity, const void* src, size_t srcSize, int level){
    ZSTD_CCtx* const zctx = bloscZctx;
    return zctx ? ZSTD_compressCCtx(zctx, dst, dstCapacity, src, srcSize, level) : ZSTD_compress(dst, dstCapacity, src, srcSize, level);
}
