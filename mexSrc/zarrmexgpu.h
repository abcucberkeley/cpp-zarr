#ifndef CPPZARR_ZARRMEXGPU_H
#define CPPZARR_ZARRMEXGPU_H
// For the GPU mex files (parallelReadZarrGPU, parallelWriteZarrGPU): after a call, a MATLAB warning
// (zarr:noNvcomp) when the process's GPU reads and writes have decompressed or compressed chunks on
// the CPU for want of nvCOMP, once in a MATLAB session (the library's own line goes to stderr, which the
// MATLAB desktop does not show). Asks the library without loading anything (gpuZarrNvcompVersion with
// load false); the session's flag is kept in the root object's application data, which clear mex keeps.
#include <string>
#include "mex.h"
#include "../src/gpureadzarr.h"

static inline void mexWarnNoNvcompOnce(){
    std::string version, why;
    if(gpuZarrNvcompVersion(version, why, false) || why.empty()) return;
    static const char* const key = "cppzarrNoNvcompWarned";
    mxArray* in[3] = {mxCreateDoubleScalar(0), mxCreateString(key), nullptr};
    mxArray* out = nullptr;
    const bool warned = mexCallMATLAB(1, &out, 2, in, "isappdata") == 0 && out && mxIsLogicalScalarTrue(out);
    if(out) mxDestroyArray(out);
    if(!warned){
        in[2] = mxCreateLogicalScalar(true);
        mexCallMATLAB(0, nullptr, 3, in, "setappdata");
        mxDestroyArray(in[2]);
    }
    mxDestroyArray(in[0]);
    mxDestroyArray(in[1]);
    if(warned) return;
    mexWarnMsgIdAndTxt("zarr:noNvcomp", "nvCOMP is not available (%s), so GPU reads and writes of compressed arrays "
                       "decompress and compress them on the CPU, which can be much slower", why.c_str());
}
#endif
