// The calls of tests/atend.cpp, in a module linked to the library that is loaded and unloaded, as a MEX file is
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <string>
#include <vector>

extern "C" __attribute__((visibility("default"))) int use(const char* what, const char* path, int threads, int clear){
    try{
        const std::vector<uint64_t> shape{128, 128, 64};
        std::vector<uint16_t> a(128*128*64, 7);
        omp_set_num_threads(threads);
        if(!std::strcmp(what, "write")){
            zarr w;
            w.set_fileName(path);
            w.set_shape(shape);
            w.set_chunks({32, 32, 32});
            w.write_zarray();
            w.set_chunkInfo({0, 0, 0}, shape);
            if(parallelWriteZarr(w, a.data(), {0, 0, 0}, shape, shape, 16, true, false)) return 1;
        }
        else{
            a.assign(a.size(), 0);
            zarr r(path);
            r.set_chunkInfo({0, 0, 0}, shape);
            // (useCtx: a decompression context for each thread. Without, a read uses blosc's global state, which is for one
            // read at a time)
            if(parallelReadZarr(r, a.data(), {0, 0, 0}, shape, shape, 16, true)) return 1;
            for(const uint16_t v : a) if(v != 7) return 2;
        }
        if(clear) releaseBuffers();
        return 0;
    }
    catch(...){
        return 3;
    }
}
