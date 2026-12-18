#ifndef CPPZARR_ZARRMEXGPU_H
#define CPPZARR_ZARRMEXGPU_H
// For the GPU mex files (parallelReadZarrGPU, parallelWriteZarrGPU): after a call, a MATLAB warning
// (zarr:noNvcomp) when the process's GPU reads and writes have decompressed or compressed chunks on
// the CPU for want of nvCOMP (or of GPU memory for its start), once in a MATLAB session (the library's own line goes to stderr, which the
// MATLAB desktop does not show). Asks the library without loading anything (gpuZarrNvcompVersion with
// load false); the session's flag is kept in the root object's application data, which clear mex keeps.
#include <exception>
#include <string>
#if defined(__GLIBCXX__)
#include <cxxabi.h>
#endif
#include "mex.h"
#include "../src/gpureadzarr.h"

// The identifier of a MATLAB error of a GPU read or write that failed because the GPU path could not run (an error
// that starts with CPPZARR_GPU_ERROR_PREFIX, see gpureadzarr.h): the one the GPU functions have given since they came
// for no GPU MATLAB can use and GPU reads or writes not available; others keep theirs (other)
#define CPPZARR_MEX_GPU_ERROR_ID "zarr:gpuError"

// The error of a GPU read or write whose call an exception escaped, when host memory is too short to build the one that
// names the exception (mexGpuCall): literals, which need no memory
#define CPPZARR_MEX_GPU_LOST_READ CPPZARR_GPU_ERROR_PREFIX "The GPU read failed with an unexpected error: its work may still write into out"
#define CPPZARR_MEX_GPU_LOST_WRITE CPPZARR_GPU_ERROR_PREFIX "The GPU write failed with an unexpected error: its work may still read the data"

// A GPU read's or write's library call f() (true: it failed), with a C++ exception that escaped the library's own error
// handling turned into a failure: err then says that the call's work may still run (uses: "write into out", "read the
// data"), as the library itself takes such an exception (its context marked "cannot tell", see gpureadzarr.cpp), so
// that the caller keeps out or the data as after such an error, and the MEX function ends with zarr:gpuError rather
// than with an exception MATLAB did not expect. (A thread cancelled while in the call unwinds through it as it is.)
// lost is set, before anything is built, when an exception escaped; text is the error to give: err's, or, when host
// memory is too short to build err (std::bad_alloc, the likeliest such exception, may come again there), the literal
// lostText (CPPZARR_MEX_GPU_LOST_READ or _WRITE), so that the caller keeps out or the data and locks the MEX file with
// nothing more to allocate.
template <typename F>
static inline bool mexGpuCall(F f, std::string &err, const char* what, const char* uses, const char* lostText, bool &lost,
                              const char* &text){
    lost = false;
    text = lostText;
    try{
        const bool failed = f();
        text = err.c_str();
        return failed;
    }
#if defined(__GLIBCXX__)
    catch(abi::__forced_unwind &){ throw; }
#endif
    catch(const std::exception &e){
        lost = true;
        try{ err = std::string(CPPZARR_GPU_ERROR_PREFIX)+"The GPU "+what+" failed with an unexpected error ("+e.what()+"): its work may still "+uses; text = err.c_str(); }
        catch(...){}
    }
    catch(const std::string &s){
        lost = true;
        try{ err = std::string(CPPZARR_GPU_ERROR_PREFIX)+"The GPU "+what+" failed with an unexpected error ("+s+"): its work may still "+uses; text = err.c_str(); }
        catch(...){}
    }
    catch(...){
        lost = true;
        try{ err = std::string(CPPZARR_GPU_ERROR_PREFIX)+"The GPU "+what+" failed with an unexpected error: its work may still "+uses; text = err.c_str(); }
        catch(...){}
    }
    return true;
}
static inline const char* mexErrorId(const std::string &err, const char* other){
    return err.rfind(CPPZARR_GPU_ERROR_PREFIX, 0) == 0 ? CPPZARR_MEX_GPU_ERROR_ID : other;
}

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
