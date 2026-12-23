#ifndef CPPZARR_ZARRMEXHELPERS_H
#define CPPZARR_ZARRMEXHELPERS_H
// Argument handling shared by the MEX functions for arrays of any number of
// dimensions. Existing 3D calls behave exactly as before; lower-dimensional
// arrays also accept the old 3D-style forms (extra trailing singleton axes).
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>
#include "mex.h"
#include "../src/helperfunctions.h"
#include "../src/parallelwritezarr.h"

// At clear mex (or when MATLAB exits), the buffers reads and writes keep between calls are
// freed (releaseBuffers): the library itself stays loaded (on Linux the statics of its inline
// functions are unique symbols, which keep it; on Windows it keeps itself loaded, see
// helperfunctions.cpp), so that writes' kept buffers (up to CPPZARR_KEEP_MB) were never freed.
// (Not on macOS, where the mex files stay loaded until MATLAB exits.) also names what else to
// free then: the GPU mex files free the GPU memory that GPU reads and writes keep
// (gpuReleaseBuffers; after reset(gpuDevice), which freed it all, the next call makes new buffers).
static void (*mexAlsoAtClear)() = nullptr;
static inline void mexReleaseBuffersAtClear(void (*also)() = nullptr){
#if !defined(__APPLE__)
    static bool registered = false;
    if(!registered){
        mexAlsoAtClear = also;
        mexAtExit([](){
            if(mexAlsoAtClear) mexAlsoAtClear();
            releaseBuffers();
        });
        registered = true;
    }
#else
    (void)also;
#endif
}

// A numeric vector option (bbox, chunks, shape, ...): its values as whole numbers, each read in the array's
// own class (read through mxGetPr as doubles, the values of an integer, single or logical array were garbage,
// and those of a smaller class took the bytes after them along). An empty value of any class is no values.
// A sparse array is refused: its data is its nonzero values only, fewer than its elements. So is a value that
// is not finite, negative or beyond 2^53, which as a whole number would be any number; fractions are cut off.
template <typename T> static void mexValuesOf(const mxArray* a, std::vector<uint64_t> &v, const char* name){
    const T* p = (const T*)mxGetData(a);
    for(size_t i = 0; i < v.size(); i++){
        // (NaN fails every comparison)
        if(!((double)p[i] >= 0 && (double)p[i] <= 9007199254740992.0)){
            mexErrMsgIdAndTxt("zarr:inputError","%s must be finite numbers from 0 to 2^53 (value %d is %g)\n",name,(int)(i+1),(double)p[i]);
        }
        v[i] = (uint64_t)p[i];
    }
}
static std::vector<uint64_t> mexVector(const mxArray* a, const char* name){
    std::vector<uint64_t> v(mxGetNumberOfElements(a));
    if(v.empty()) return v;
    if(mxIsSparse(a)) mexErrMsgIdAndTxt("zarr:inputError","%s cannot be a sparse array: pass full(%s)\n",name,name);
    if(mxIsComplex(a)) mexErrMsgIdAndTxt("zarr:inputError","%s must be real numbers\n",name);
    switch(mxGetClassID(a)){
        case mxDOUBLE_CLASS: mexValuesOf<double>(a, v, name); break;
        case mxSINGLE_CLASS: mexValuesOf<float>(a, v, name); break;
        case mxINT8_CLASS:   mexValuesOf<int8_t>(a, v, name); break;
        case mxUINT8_CLASS:  mexValuesOf<uint8_t>(a, v, name); break;
        case mxINT16_CLASS:  mexValuesOf<int16_t>(a, v, name); break;
        case mxUINT16_CLASS: mexValuesOf<uint16_t>(a, v, name); break;
        case mxINT32_CLASS:  mexValuesOf<int32_t>(a, v, name); break;
        case mxUINT32_CLASS: mexValuesOf<uint32_t>(a, v, name); break;
        case mxINT64_CLASS:  mexValuesOf<int64_t>(a, v, name); break;
        case mxUINT64_CLASS: mexValuesOf<uint64_t>(a, v, name); break;
        case mxLOGICAL_CLASS: mexValuesOf<mxLogical>(a, v, name); break;
        default: mexErrMsgIdAndTxt("zarr:inputError","%s must be numbers\n",name);
    }
    return v;
}

// Fit a per-axis option (chunks, subfolders, chunk_shape) to nDims axes. Fewer
// values are fine (the library fills in its defaults for the remaining axes); 3
// values are accepted for 1D/2D arrays (the old 3D form); otherwise more values
// than axes is an error.
static std::vector<uint64_t> mexFitAxes(const std::vector<uint64_t> &v, const uint64_t nDims, const char* name){
    if(v.size() <= nDims) return v;
    if(v.size() == 3 && nDims < 3) return std::vector<uint64_t>(v.begin(), v.begin()+nDims);
    mexErrMsgIdAndTxt("zarr:inputError","%s has %d values but the array has %d dimensions\n",
                      name, (int)v.size(), (int)nDims);
    return v;
}

// mexFitAxes for the sizes of chunks (chunks, chunk_shape, and bbox when it gives the chunk size), none of which is 0
static std::vector<uint64_t> mexChunkSizes(const std::vector<uint64_t> &v, const uint64_t nDims, const char* name){
    const std::vector<uint64_t> sizes = mexFitAxes(v, nDims, name);
    for(size_t i = 0; i < sizes.size(); i++){
        if(!sizes[i]) mexErrMsgIdAndTxt("zarr:inputError","%s must be at least 1 along each axis (value %d is 0)\n",name,(int)(i+1));
    }
    return sizes;
}

// Parse a region given as [starts ends] (1-based starts, inclusive ends) for an
// array with nDims axes: 2*nDims values; or 2*M values with M > nDims whose extra
// axes are singleton (start 1, end 1); or, when the array's shape is given, 2*M
// values with M < nDims if the array's remaining axes have size 1 (e.g. a 2D
// region on a [m n 1] array). Returns false if the length does not fit.
static bool mexParseRegion(const std::vector<uint64_t> &b, const uint64_t nDims,
                           std::vector<uint64_t> &start, std::vector<uint64_t> &end,
                           const std::vector<uint64_t> &shape = std::vector<uint64_t>()){
    if(b.empty() || b.size()%2) return false;
    const uint64_t m = b.size()/2;
    for(uint64_t d = nDims; d < m; d++){
        if(b[d] != 1 || b[m+d] != 1) return false;
    }
    for(uint64_t d = m; d < nDims; d++){
        if(d >= shape.size() || shape[d] != 1) return false;
    }
    start.assign(nDims,0);
    end.assign(nDims,1);
    for(uint64_t d = 0; d < nDims && d < m; d++){
        if(b[d] < 1) mexErrMsgIdAndTxt("zarr:inputError","Lower bounds must be at least 1");
        start[d] = b[d]-1;
        end[d] = b[m+d];
    }
    return true;
}
// The order option: "F" or "C" (either case)
static std::string mexOrder(const mxArray* a){
    if(!mxIsChar(a)) mexErrMsgIdAndTxt("zarr:inputError","order must be a string\n");
    const std::string order(mxArrayToString(a));
    if(order == "F" || order == "f") return "F";
    if(order == "C" || order == "c") return "C";
    mexErrMsgIdAndTxt("zarr:inputError","order must be \"F\" or \"C\"\n");
    return order;
}

// A true/false option: one logical, or one real number of any class (nonzero is true). (Read as a double
// from the array's data, a 1-byte logical took its 7 neighboring bytes along, so that false could read true.)
static bool mexBool(const mxArray* a, const char* name){
    if(!(mxIsLogical(a) || (mxIsNumeric(a) && !mxIsComplex(a))) || mxGetNumberOfElements(a) != 1){
        mexErrMsgIdAndTxt("zarr:inputError","%s must be true or false (one logical or number)\n",name);
    }
    // (a sparse false stores no value: what its data held read as true at times)
    if(mxIsSparse(a)) return mxGetJc(a)[1] != 0;
    if(mxIsLogical(a)) return mxGetLogicals(a)[0];
    return mxGetScalar(a) != 0;
}

// The zarr_format option: 2 or 3
static uint64_t mexZarrFormat(const mxArray* a){
    if(!mxIsNumeric(a) || mxGetNumberOfElements(a) != 1) mexErrMsgIdAndTxt("zarr:inputError","zarr_format must be 2 or 3\n");
    const double v = mxGetScalar(a);
    if(v != 2 && v != 3) mexErrMsgIdAndTxt("zarr:inputError","zarr_format must be 2 or 3\n");
    return (uint64_t)v;
}

// The clevel option: a whole number from 0 to 9 (the levels of blosc's compressors
// and of gzip)
static uint64_t mexClevel(const mxArray* a){
    if(!mxIsNumeric(a) || mxGetNumberOfElements(a) != 1) mexErrMsgIdAndTxt("zarr:inputError","clevel must be a whole number from 0 to 9\n");
    const double v = mxGetScalar(a);
    if(!(v >= 0 && v <= 9) || v != (double)(uint64_t)v) mexErrMsgIdAndTxt("zarr:inputError","clevel must be a whole number from 0 to 9\n");
    return (uint64_t)v;
}

// The threads option: how many threads a call uses, a whole number (0 or [] for the
// default: OpenMP's setting for MATLAB's thread, which on Linux is maxNumCompThreads)
static int mexThreads(const mxArray* a){
    if(mxIsEmpty(a)) return 0;
    if(!mxIsNumeric(a) || mxGetNumberOfElements(a) != 1) mexErrMsgIdAndTxt("zarr:inputError","threads must be a whole number (0 for the default)\n");
    const double v = mxGetScalar(a);
    if(!(v >= 0 && v <= 65536) || v != (double)(uint64_t)v) mexErrMsgIdAndTxt("zarr:inputError","threads must be a whole number (0 for the default)\n");
    return (int)v;
}

// A call's threads (none for 0), set for MATLAB's thread for the whole call and then
// restored, also when the call ends in an error (MATLAB runs destructors then), so
// MATLAB's own setting is left as it was
struct MexCallThreads {
    int prev = 0;
    explicit MexCallThreads(const int threads){
        if(threads > 0){
            prev = cppzarrCallThreads();
            cppzarrSetCallThreads(threads);
        }
    }
    ~MexCallThreads(){
        if(prev > 0) cppzarrSetCallThreads(prev);
    }
    MexCallThreads(const MexCallThreads&) = delete;
    MexCallThreads& operator=(const MexCallThreads&) = delete;
};

// The dtype option: a NumPy typestr ("<u2", "f4", "|b1", ...; little-endian when
// it has no byte order mark), a type name ("uint16", "single", "float16", "half",
// "complex64", "logical", ...), or "bfloat16"
static std::string mexDtype(const mxArray* a){
    if(!mxIsChar(a)) mexErrMsgIdAndTxt("zarr:inputError","dtype must be a string\n");
    std::string s = mxArrayToString(a);
    static const char* const names[][2] = {
        {"bool", "|b1"}, {"logical", "|b1"}, {"b1", "|b1"},
        {"int8", "<i1"}, {"uint8", "<u1"}, {"int16", "<i2"}, {"uint16", "<u2"},
        {"int32", "<i4"}, {"uint32", "<u4"}, {"int64", "<i8"}, {"uint64", "<u8"},
        {"float16", "<f2"}, {"half", "<f2"}, {"float32", "<f4"}, {"single", "<f4"},
        {"float64", "<f8"}, {"double", "<f8"}, {"complex64", "<c8"}, {"complex128", "<c16"}};
    for(const auto &n : names){
        if(s == n[0]){
            s = n[1];
            break;
        }
    }
    if(!s.empty() && s[0] != '<' && s[0] != '>' && s[0] != '|' && s != "bfloat16") s.insert(0, 1, '<');
    if(!dtypeInfo(s).kind){
        mexErrMsgIdAndTxt("zarr:inputError","dtype \"%s\" is not supported. Supported: bool (b1), int8 to int64 (i1 to i8), "
                          "uint8 to uint64 (u1 to u8), float16 (f2), single (f4), double (f8), bfloat16, complex64 (c8) "
                          "and complex128 (c16)\n",mxArrayToString(a));
    }
    return s;
}

// The data type of a MATLAB array's own class: logical is bool, complex single and
// double are complex64 and complex128. Empty for a class Zarr has no type for.
static std::string mexClassDtype(const mxArray* a){
    const bool cplx = mxIsComplex(a);
    switch(mxGetClassID(a)){
        case mxLOGICAL_CLASS: return "|b1";
        case mxUINT8_CLASS:  return cplx ? "" : "<u1";
        case mxINT8_CLASS:   return cplx ? "" : "<i1";
        case mxUINT16_CLASS: return cplx ? "" : "<u2";
        case mxINT16_CLASS:  return cplx ? "" : "<i2";
        case mxUINT32_CLASS: return cplx ? "" : "<u4";
        case mxINT32_CLASS:  return cplx ? "" : "<i4";
        case mxUINT64_CLASS: return cplx ? "" : "<u8";
        case mxINT64_CLASS:  return cplx ? "" : "<i8";
        case mxSINGLE_CLASS: return cplx ? "<c8" : "<f4";
        case mxDOUBLE_CLASS: return cplx ? "<c16" : "<f8";
        default: return "";
    }
}

// A MATLAB array's n elements as the data type (a malloc'd buffer the caller
// frees), converted as MATLAB converts between classes, by the library
// (convertValueParts: the mex files run no OpenMP of their own, see
// helperfunctions.h). NULL for classes Zarr has no type for.
static void* mexConvertToDtype(const mxArray* a, const std::string &dtype, const uint64_t n){
    const DtypeInfo t = dtypeInfo(dtype);
    if(!t.kind) return NULL;
    // (the type of the array's values, or of their real and imaginary parts)
    std::string part;
    uint64_t partBytes = 0;
    switch(mxGetClassID(a)){
        case mxLOGICAL_CLASS: part = "|b1"; partBytes = sizeof(mxLogical); break;
        case mxUINT8_CLASS:   part = "<u1"; partBytes = 1; break;
        case mxINT8_CLASS:    part = "<i1"; partBytes = 1; break;
        case mxUINT16_CLASS:  part = "<u2"; partBytes = 2; break;
        case mxINT16_CLASS:   part = "<i2"; partBytes = 2; break;
        case mxUINT32_CLASS:  part = "<u4"; partBytes = 4; break;
        case mxINT32_CLASS:   part = "<i4"; partBytes = 4; break;
        case mxUINT64_CLASS:  part = "<u8"; partBytes = 8; break;
        case mxINT64_CLASS:   part = "<i8"; partBytes = 8; break;
        case mxSINGLE_CLASS:  part = "<f4"; partBytes = 4; break;
        case mxDOUBLE_CLASS:  part = "<f8"; partBytes = 8; break;
        default: return NULL;
    }
    const void* re = mxGetData(a);
    const void* im = NULL;
    uint64_t stride = 1;
    if(mxIsComplex(a)){
#if (MX_HAS_INTERLEAVED_COMPLEX)
        // (real and imaginary parts alternate)
        im = (const uint8_t*)re+partBytes;
        stride = 2;
#else
        im = mxGetImagData(a);
#endif
    }
    // (into the type's values in little-endian order, as the mex files have always converted: a write into
    // an array stored big-endian is then refused for its byte order)
    std::string littleEndian = dtype;
    if(!littleEndian.empty() && littleEndian[0] == '>') littleEndian[0] = '<';
    void* out = malloc(n*t.bytes ? n*t.bytes : 1);
    if(!out) return NULL;
    if(!convertValueParts(re, im, stride, part, out, littleEndian, n)){
        free(out);
        return NULL;
    }
    return out;
}

// Report an error the zarr class threw (as a string) that the caller does not
// handle itself
static void mexZarrError(const std::string &e){
    const std::string detail = e.substr(e.find(':')+1);
    if(e.rfind("metadataUnsupported:", 0) == 0){
        mexErrMsgIdAndTxt("zarr:zarrayError","This zarr array cannot be read: %s\n",detail.c_str());
    }
    if(e.rfind("chunksInvalid:", 0) == 0){
        mexErrMsgIdAndTxt("zarr:inputError","This array cannot be written: %s\n",detail.c_str());
    }
    if(e.rfind("zarrV3NotWritable:", 0) == 0){
        mexErrMsgIdAndTxt("zarr:zarrayError","%s is a Zarr v3 array. Write it with 'zarr_format', 3, or delete it first\n",detail.c_str());
    }
    if(e.rfind("v3Unsupported:", 0) == 0){
        mexErrMsgIdAndTxt("zarr:zarrayError","This array cannot be written as Zarr v3: %s\n",detail.c_str());
    }
    mexErrMsgIdAndTxt("zarr:zarrayError","Unknown error occurred (%s)\n",e.c_str());
}
#endif
