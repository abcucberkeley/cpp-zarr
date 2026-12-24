#ifdef _WIN32
// (rand_s, which stdlib.h declares only when asked)
#define _CRT_RAND_S
#include <stdlib.h>
#include <stdarg.h> 
#include <sys/time.h>
#include <process.h>
#include <chrono>
// For std::replace
#include <algorithm>
#else
#include <uuid/uuid.h>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/random.h>
#endif
#endif
#include <sys/stat.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "helperfunctions.h"
#include "convertvalues.h"
#include "pathutil.h"
#include "parallelwork.h"
#include "zarr.h"

#ifndef _WIN32
#include <pwd.h>
#include <unistd.h>
// Expands a leading ~ to a home folder on Mac and Linux, as a shell and Python's os.path.expanduser
// do: ~ and ~/... to $HOME (when HOME is not set, the user's home folder from the user database),
// ~name and ~name/... to that user's home folder. The rest of the path is kept as it is, and a path
// that does not start with ~, or names a user who does not exist, is returned unchanged. (wordexp,
// used before, expanded the whole path as a shell word whenever it held a ~ anywhere: it cut the
// path at spaces, failed on characters such as parentheses, and substituted variables and commands.)
std::string cppzarrExpandTilde(const std::string &path){
    if(path.empty() || path[0] != '~') return path;
    const size_t end = std::min(path.find('/'), path.size());
    std::string home;
    const char* env = end == 1 ? getenv("HOME") : nullptr;
    if(env) home = env;
    else{
        const long hint = sysconf(_SC_GETPW_R_SIZE_MAX);
        std::vector<char> buf(hint > 0 ? (size_t)hint : 16384);
        struct passwd pw;
        struct passwd* found = nullptr;
        int err;
        while(true){
            err = end == 1 ? getpwuid_r(getuid(), &pw, buf.data(), buf.size(), &found)
                           : getpwnam_r(path.substr(1, end - 1).c_str(), &pw, buf.data(), buf.size(), &found);
            if(err != ERANGE || buf.size() >= (size_t(1) << 20)) break;
            buf.resize(buf.size() * 2);
        }
        if(err || !found || !found->pw_dir) return path;
        home = found->pw_dir;
    }
    while(!home.empty() && home.back() == '/') home.pop_back();
    const std::string out = home + path.substr(end);
    return out.empty() ? std::string("/") : out;
}
#endif
    
#ifdef _WIN32
char* strndup (const char *s, size_t n)
{
  size_t len = strnlen (s, n);
  char *newS = (char *) malloc (len + 1);
  if (newS == NULL)
    return NULL;
  newS[len] = '\0';
  return (char *) memcpy (newS, s, len);
}
int _vscprintf_so(const char * format, va_list pargs) {
    int retval;
    va_list argcopy;
    va_copy(argcopy, pargs);
    retval = vsnprintf(NULL, 0, format, argcopy);
    va_end(argcopy);
    return retval;
}

int vasprintf(char **strp, const char *fmt, va_list ap) {
    int len = _vscprintf_so(fmt, ap);
    if (len == -1) return -1;
    char *str = (char*)malloc((size_t) len + 1);
    if (!str) return -1;
    int r = vsnprintf(str, len + 1, fmt, ap); /* "secure" version of vsprintf */
    if (r == -1) return free(str), -1;
    *strp = str;
    return r;
}

int asprintf(char *strp[], const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vasprintf(strp, fmt, ap);
    va_end(ap);
    return r;
}
#endif

std::string generateUUID(){
    #ifdef _WIN32
    // On Windows, 5 characters from the system's random numbers (rand_s: it has no seed, and leaves the caller's
    // rand() alone): a letter a-z, then 4 of 0-9 and a-z (26*36^4, some 43.7 million names, about 25.4 bits). As
    // short as 1.8.1's names, for Windows' limit on a path's length, which paths without the \\?\ prefix are held
    // to. The first is a letter because the name is put right after a chunk's key: a name of digits alone made
    // another chunk's key (0.0.1 and 23456 make 0.0.123456, and so with / and c/ keys), so that in an array with
    // that many chunks along its last axis a write of chunk 1 wrote into chunk 123456's file and moved it onto
    // chunk 1's, and chunk 123456 was lost with no error. (Until 1.8.1: 5 digits from rand(), seeded at every
    // call from the clock's digits read in base 9, which stops at the first 9: one of at most 32768 names, the
    // same for every call until the digits read changed, so that two writers of one file at a time could write
    // the same temporary file.)
    static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    static std::atomic<unsigned int> calls{0};
    char uuidC[6];
    unsigned int v = 0;
    if(rand_s(&v) != 0){
        // (no random number from the system: the time, the process, the thread's stack and the call, which
        // differ between writers)
        v = (unsigned int)std::chrono::steady_clock::now().time_since_epoch().count()*2654435761u;
        v ^= (unsigned int)_getpid()*40503u ^ (unsigned int)(reinterpret_cast<uintptr_t>(&v) >> 4) ^ (calls++*0x9E3779B9u);
    }
    uuidC[0] = digits[10+v%26];
    v /= 26;
    for(int k = 1; k < 5; k++){
        uuidC[k] = digits[v%36];
        v /= 36;
    }
    uuidC[5] = '\0';
    #else
    // A random UUID (version 4) of the system's random bytes. libuuid's own takes them only where the system has no
    // getentropy: it calls srandom() each time, which starts the program's own random() anew, and whose lock a child
    // forked while another thread made a name found taken, and waited for it for ever
    uuid_t binuuid;
    bool made = false;
    #if defined(__APPLE__) || (defined(__GLIBC__) && (__GLIBC__ > 2 || __GLIBC_MINOR__ >= 25))
    made = getentropy(binuuid, sizeof(binuuid)) == 0;
    if(made){
        binuuid[6] = (binuuid[6] & 0x0f) | 0x40;
        binuuid[8] = (binuuid[8] & 0x3f) | 0x80;
    }
    #endif
    if(!made) uuid_generate_random(binuuid);
    char uuidC[37];
    uuid_unparse(binuuid, uuidC);
    #endif
    return std::string(uuidC);
}

// Make one directory (its parent has to exist)
static int makeOneDir(const std::string &dir){
    return mkdirPath(dir);
}

// Make a directory and any of its parents that are missing ("mkdir -p"). The
// directory itself is tried first, so an existing one, or a new one whose parent
// exists, takes a single call: on network file systems every call on an existing
// parent locks that parent, which made creating an array's chunk folders up to 7x
// slower on NFS. The parents are only walked when one of them is missing.
void mkdirRecursive(const char *dir) {
    std::string dirPath(dir ? dir : "");

    // Convert all \\ to / if on Windows
    #ifdef _WIN32
    std::replace(dirPath.begin(), dirPath.end(), '\\', '/');
    #endif

    // Without trailing slashes
    while(dirPath.size() > 1 && dirPath.back() == '/') dirPath.pop_back();
    if(dirPath.empty()) return;

    if(makeOneDir(dirPath) == 0 || errno == EEXIST) return;
    if(errno != ENOENT) return;
    const size_t slash = dirPath.find_last_of('/');
    if(slash == std::string::npos || slash == 0) return;
    mkdirRecursive(dirPath.substr(0, slash).c_str());
    makeOneDir(dirPath);
}

bool fileExists(const std::string &fileName){
    if (FILE *file = fopenPath(fileName, "r")){
        fclose(file);
        return true;
    }
    else return false;
}

void makeDimensionFolders(const std::string &fileName){
    size_t lastSlash = fileName.find_last_of("/");
    mkdirRecursive(fileName.substr(0,lastSlash).c_str());
}

int cppzarrCallThreads(){
    return omp_get_max_threads();
}

void cppzarrSetCallThreads(int n){
    if(n > 0) omp_set_num_threads(n);
}

bool isLittleEndian(){
    uint16_t number = 1;
    return *reinterpret_cast<uint8_t*>(&number) == 1;
}

DtypeInfo dtypeInfo(const std::string &dtype){
    DtypeInfo t;
    // A byte order mark ('<', '>', or '|' where it does not apply), then the type
    const bool mark = !dtype.empty() && (dtype[0] == '<' || dtype[0] == '>' || dtype[0] == '|');
    const std::string rest = mark ? dtype.substr(1) : dtype;
    const bool big = mark && dtype[0] == '>';
    if(rest == "bfloat16"){
        t.kind = 'f';
        t.bytes = 2;
        t.bfloat16 = true;
        t.bigEndian = big;
        return t;
    }
    // (NumPy's typestr: a kind and a size in bytes, after a mark)
    if(!mark || rest.size() < 2 || rest.size() > 3) return t;
    for(size_t i = 1; i < rest.size(); i++) if(rest[i] < '0' || rest[i] > '9') return t;
    const char kind = rest[0];
    const uint64_t bytes = std::stoull(rest.substr(1));
    bool ok = false;
    if(kind == 'b') ok = bytes == 1;
    else if(kind == 'i' || kind == 'u') ok = bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8;
    else if(kind == 'f') ok = bytes == 2 || bytes == 4 || bytes == 8;
    else if(kind == 'c') ok = bytes == 8 || bytes == 16;
    if(!ok) return t;
    t.kind = kind;
    t.bytes = bytes;
    t.bigEndian = big && bytes > 1;
    return t;
}

bool oppositeEndianness(const std::string &dtype){
    const DtypeInfo t = dtypeInfo(dtype);
    if(t.kind) return t.bytes > 1 && t.bigEndian == isLittleEndian();
    // (other dtypes, as their byte order mark says; '|' means byte order does not
    // apply)
    if(dtype.empty() || dtype[0] == '|') return false;
    if(isLittleEndian()){
        if(dtype[0] == '<') return false;
    }
    else{
        if(dtype[0] == '>') return false;
    }
    return true;
}

// Float to float16, as NumPy converts (npy_floatbits_to_halfbits): overflow gives
// infinity, NaNs stay NaNs with the top bits of their payload
uint16_t floatToHalf(float v){
    uint32_t f;
    memcpy(&f, &v, 4);
    const uint16_t sign = (uint16_t)((f & 0x80000000u) >> 16);
    uint32_t fExp = f & 0x7f800000u;
    uint32_t fSig;
    if(fExp >= 0x47800000u){
        if(fExp == 0x7f800000u && (f & 0x007fffffu)){
            uint16_t r = (uint16_t)(0x7c00u+((f & 0x007fffffu) >> 13));
            if(r == 0x7c00u) r++;
            return (uint16_t)(sign+r);
        }
        return (uint16_t)(sign+0x7c00u);
    }
    if(fExp <= 0x38000000u){
        // Subnormal float16 or zero
        if(fExp < 0x33000000u) return sign;
        fExp >>= 23;
        fSig = 0x00800000u+(f & 0x007fffffu);
        fSig >>= (113-fExp);
        if((fSig & 0x00003fffu) != 0x00001000u || (f & 0x000007ffu)) fSig += 0x00001000u;
        return (uint16_t)(sign+(uint16_t)(fSig >> 13));
    }
    const uint16_t hExp = (uint16_t)((fExp-0x38000000u) >> 13);
    fSig = f & 0x007fffffu;
    if((fSig & 0x00003fffu) != 0x00001000u) fSig += 0x00001000u;
    // (a carry out of the significand increments the exponent, up to infinity)
    return (uint16_t)(sign+hExp+(uint16_t)(fSig >> 13));
}

bool convertValues(const void* src, const std::string &srcDtype, void* dst, const std::string &dstDtype, const uint64_t n){
    return convertValueParts(src, nullptr, 1, srcDtype, dst, dstDtype, n);
}

bool convertValueParts(const void* re, const void* im, const uint64_t stride, const std::string &partDtype,
                       void* dst, const std::string &dstDtype, const uint64_t n){
    const DtypeInfo s = dtypeInfo(partDtype), t = dtypeInfo(dstDtype);
    if(!s.kind || !t.kind || s.bigEndian || t.bigEndian || !stride || (im && t.kind != 'c')) return false;
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        bool ok = false;
        ForkSafety::get().onRegionThread([&]{ ok = convertValueParts(re, im, stride, partDtype, dst, dstDtype, n); });
        return ok;
    }
    if(s.kind == 'b' && s.bytes == 1) czConvertValues((const uint8_t*)re, (const uint8_t*)im, stride, n, t, dst);
    else if(s.kind == 'u' && s.bytes == 1) czConvertValues((const uint8_t*)re, (const uint8_t*)im, stride, n, t, dst);
    else if(s.kind == 'u' && s.bytes == 2) czConvertValues((const uint16_t*)re, (const uint16_t*)im, stride, n, t, dst);
    else if(s.kind == 'u' && s.bytes == 4) czConvertValues((const uint32_t*)re, (const uint32_t*)im, stride, n, t, dst);
    else if(s.kind == 'u' && s.bytes == 8) czConvertValues((const uint64_t*)re, (const uint64_t*)im, stride, n, t, dst);
    else if(s.kind == 'i' && s.bytes == 1) czConvertValues((const int8_t*)re, (const int8_t*)im, stride, n, t, dst);
    else if(s.kind == 'i' && s.bytes == 2) czConvertValues((const int16_t*)re, (const int16_t*)im, stride, n, t, dst);
    else if(s.kind == 'i' && s.bytes == 4) czConvertValues((const int32_t*)re, (const int32_t*)im, stride, n, t, dst);
    else if(s.kind == 'i' && s.bytes == 8) czConvertValues((const int64_t*)re, (const int64_t*)im, stride, n, t, dst);
    else if(s.kind == 'f' && s.bytes == 4 && !s.bfloat16) czConvertValues((const float*)re, (const float*)im, stride, n, t, dst);
    else if(s.kind == 'f' && s.bytes == 8) czConvertValues((const double*)re, (const double*)im, stride, n, t, dst);
    else return false;
    return true;
}

void widenToFloat(const uint16_t* src, const bool bfloat16, float* dst, const uint64_t n){
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        ForkSafety::get().onRegionThread([&]{ widenToFloat(src, bfloat16, dst, n); });
        return;
    }
    const int64_t N = (int64_t)n;
    if(bfloat16){
        #pragma omp parallel for
        for(int64_t i = 0; i < N; i++) dst[i] = bfloat16ToFloat(src[i]);
    }
    else{
        #pragma omp parallel for
        for(int64_t i = 0; i < N; i++) dst[i] = halfToFloat(src[i]);
    }
}

template <typename T>
static void czSplitComplex(const T* src, T* re, T* im, const uint64_t n){
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        ForkSafety::get().onRegionThread([&]{ czSplitComplex(src, re, im, n); });
        return;
    }
    const int64_t N = (int64_t)n;
    #pragma omp parallel for
    for(int64_t i = 0; i < N; i++){
        re[i] = src[2*i];
        im[i] = src[2*i+1];
    }
}
void splitComplex(const float* src, float* re, float* im, const uint64_t n){ czSplitComplex(src, re, im, n); }
void splitComplex(const double* src, double* re, double* im, const uint64_t n){ czSplitComplex(src, re, im, n); }

void adviseOutputHugePages(void* p, const uint64_t n){ adviseHugePages(p, n); }

// Double to float16 directly, as NumPy converts (npy_doublebits_to_halfbits), with
// no rounding to float first
uint16_t doubleToHalf(double v){
    uint64_t d;
    memcpy(&d, &v, 8);
    const uint16_t sign = (uint16_t)((d & 0x8000000000000000ULL) >> 48);
    uint64_t dExp = d & 0x7ff0000000000000ULL;
    uint64_t dSig;
    if(dExp >= 0x40f0000000000000ULL){
        if(dExp == 0x7ff0000000000000ULL && (d & 0x000fffffffffffffULL)){
            uint16_t r = (uint16_t)(0x7c00u+((d & 0x000fffffffffffffULL) >> 42));
            if(r == 0x7c00u) r++;
            return (uint16_t)(sign+r);
        }
        return (uint16_t)(sign+0x7c00u);
    }
    if(dExp <= 0x3f00000000000000ULL){
        if(dExp < 0x3e60000000000000ULL) return sign;
        dExp >>= 52;
        dSig = 0x0010000000000000ULL+(d & 0x000fffffffffffffULL);
        dSig <<= (dExp-998);
        if((dSig & 0x003fffffffffffffULL) != 0x0010000000000000ULL) dSig += 0x0010000000000000ULL;
        return (uint16_t)(sign+(uint16_t)(dSig >> 53));
    }
    const uint16_t hExp = (uint16_t)((dExp-0x3f00000000000000ULL) >> 42);
    dSig = d & 0x000fffffffffffffULL;
    if((dSig & 0x000007ffffffffffULL) != 0x0000020000000000ULL) dSig += 0x0000020000000000ULL;
    return (uint16_t)(sign+hExp+(uint16_t)(dSig >> 42));
}

float halfToFloat(uint16_t h){
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint16_t hExp = h & 0x7c00u;
    uint32_t f;
    if(hExp == 0){
        uint16_t sig = h & 0x03ffu;
        if(!sig) f = sign;
        else{
            // Subnormal: normalize it
            int e = 0;
            sig <<= 1;
            while(!(sig & 0x0400u)){
                sig <<= 1;
                e++;
            }
            f = sign+((uint32_t)(127-15-e) << 23)+((uint32_t)(sig & 0x03ffu) << 13);
        }
    }
    else if(hExp == 0x7c00u) f = sign+0x7f800000u+((uint32_t)(h & 0x03ffu) << 13);
    else f = sign+(((uint32_t)(h & 0x7fffu)+0x1c000u) << 13);
    float v;
    memcpy(&v, &f, 4);
    return v;
}

// Float to bfloat16 as ml_dtypes (Eigen) converts: NaNs become the quiet NaN of
// their sign
uint16_t floatToBfloat16(float v){
    uint32_t f;
    memcpy(&f, &v, 4);
    if((f & 0x7f800000u) == 0x7f800000u && (f & 0x007fffffu)) return (f & 0x80000000u) ? 0xffc0u : 0x7fc0u;
    f += 0x7fffu+((f >> 16) & 1u);
    return (uint16_t)(f >> 16);
}

float bfloat16ToFloat(uint16_t b){
    const uint32_t f = (uint32_t)b << 16;
    float v;
    memcpy(&v, &f, 4);
    return v;
}

int fillValueToInt(const std::string &fillValue){
    errno = 0;
    char* end = NULL;
    const long v = strtol(fillValue.c_str(), &end, 10);
    if(errno || end == fillValue.c_str() || v > INT_MAX || v < INT_MIN) return 0;
    return (int)v;
}

// CRC32C lookup table (reflected Castagnoli polynomial 0x82F63B78), one byte at a
// time. A constant array, not a table built on first use: a function-local static
// built at run time needs thread-safe initialization, which crashes on Windows
// (MinGW, static libstdc++ in the DLL) when OpenMP threads reach it at once.
static const uint32_t crc32cTable[256] = {
    0x00000000, 0xF26B8303, 0xE13B70F7, 0x1350F3F4, 0xC79A971F, 0x35F1141C, 0x26A1E7E8, 0xD4CA64EB,
    0x8AD958CF, 0x78B2DBCC, 0x6BE22838, 0x9989AB3B, 0x4D43CFD0, 0xBF284CD3, 0xAC78BF27, 0x5E133C24,
    0x105EC76F, 0xE235446C, 0xF165B798, 0x030E349B, 0xD7C45070, 0x25AFD373, 0x36FF2087, 0xC494A384,
    0x9A879FA0, 0x68EC1CA3, 0x7BBCEF57, 0x89D76C54, 0x5D1D08BF, 0xAF768BBC, 0xBC267848, 0x4E4DFB4B,
    0x20BD8EDE, 0xD2D60DDD, 0xC186FE29, 0x33ED7D2A, 0xE72719C1, 0x154C9AC2, 0x061C6936, 0xF477EA35,
    0xAA64D611, 0x580F5512, 0x4B5FA6E6, 0xB93425E5, 0x6DFE410E, 0x9F95C20D, 0x8CC531F9, 0x7EAEB2FA,
    0x30E349B1, 0xC288CAB2, 0xD1D83946, 0x23B3BA45, 0xF779DEAE, 0x05125DAD, 0x1642AE59, 0xE4292D5A,
    0xBA3A117E, 0x4851927D, 0x5B016189, 0xA96AE28A, 0x7DA08661, 0x8FCB0562, 0x9C9BF696, 0x6EF07595,
    0x417B1DBC, 0xB3109EBF, 0xA0406D4B, 0x522BEE48, 0x86E18AA3, 0x748A09A0, 0x67DAFA54, 0x95B17957,
    0xCBA24573, 0x39C9C670, 0x2A993584, 0xD8F2B687, 0x0C38D26C, 0xFE53516F, 0xED03A29B, 0x1F682198,
    0x5125DAD3, 0xA34E59D0, 0xB01EAA24, 0x42752927, 0x96BF4DCC, 0x64D4CECF, 0x77843D3B, 0x85EFBE38,
    0xDBFC821C, 0x2997011F, 0x3AC7F2EB, 0xC8AC71E8, 0x1C661503, 0xEE0D9600, 0xFD5D65F4, 0x0F36E6F7,
    0x61C69362, 0x93AD1061, 0x80FDE395, 0x72966096, 0xA65C047D, 0x5437877E, 0x4767748A, 0xB50CF789,
    0xEB1FCBAD, 0x197448AE, 0x0A24BB5A, 0xF84F3859, 0x2C855CB2, 0xDEEEDFB1, 0xCDBE2C45, 0x3FD5AF46,
    0x7198540D, 0x83F3D70E, 0x90A324FA, 0x62C8A7F9, 0xB602C312, 0x44694011, 0x5739B3E5, 0xA55230E6,
    0xFB410CC2, 0x092A8FC1, 0x1A7A7C35, 0xE811FF36, 0x3CDB9BDD, 0xCEB018DE, 0xDDE0EB2A, 0x2F8B6829,
    0x82F63B78, 0x709DB87B, 0x63CD4B8F, 0x91A6C88C, 0x456CAC67, 0xB7072F64, 0xA457DC90, 0x563C5F93,
    0x082F63B7, 0xFA44E0B4, 0xE9141340, 0x1B7F9043, 0xCFB5F4A8, 0x3DDE77AB, 0x2E8E845F, 0xDCE5075C,
    0x92A8FC17, 0x60C37F14, 0x73938CE0, 0x81F80FE3, 0x55326B08, 0xA759E80B, 0xB4091BFF, 0x466298FC,
    0x1871A4D8, 0xEA1A27DB, 0xF94AD42F, 0x0B21572C, 0xDFEB33C7, 0x2D80B0C4, 0x3ED04330, 0xCCBBC033,
    0xA24BB5A6, 0x502036A5, 0x4370C551, 0xB11B4652, 0x65D122B9, 0x97BAA1BA, 0x84EA524E, 0x7681D14D,
    0x2892ED69, 0xDAF96E6A, 0xC9A99D9E, 0x3BC21E9D, 0xEF087A76, 0x1D63F975, 0x0E330A81, 0xFC588982,
    0xB21572C9, 0x407EF1CA, 0x532E023E, 0xA145813D, 0x758FE5D6, 0x87E466D5, 0x94B49521, 0x66DF1622,
    0x38CC2A06, 0xCAA7A905, 0xD9F75AF1, 0x2B9CD9F2, 0xFF56BD19, 0x0D3D3E1A, 0x1E6DCDEE, 0xEC064EED,
    0xC38D26C4, 0x31E6A5C7, 0x22B65633, 0xD0DDD530, 0x0417B1DB, 0xF67C32D8, 0xE52CC12C, 0x1747422F,
    0x49547E0B, 0xBB3FFD08, 0xA86F0EFC, 0x5A048DFF, 0x8ECEE914, 0x7CA56A17, 0x6FF599E3, 0x9D9E1AE0,
    0xD3D3E1AB, 0x21B862A8, 0x32E8915C, 0xC083125F, 0x144976B4, 0xE622F5B7, 0xF5720643, 0x07198540,
    0x590AB964, 0xAB613A67, 0xB831C993, 0x4A5A4A90, 0x9E902E7B, 0x6CFBAD78, 0x7FAB5E8C, 0x8DC0DD8F,
    0xE330A81A, 0x115B2B19, 0x020BD8ED, 0xF0605BEE, 0x24AA3F05, 0xD6C1BC06, 0xC5914FF2, 0x37FACCF1,
    0x69E9F0D5, 0x9B8273D6, 0x88D28022, 0x7AB90321, 0xAE7367CA, 0x5C18E4C9, 0x4F48173D, 0xBD23943E,
    0xF36E6F75, 0x0105EC76, 0x12551F82, 0xE03E9C81, 0x34F4F86A, 0xC69F7B69, 0xD5CF889D, 0x27A40B9E,
    0x79B737BA, 0x8BDCB4B9, 0x988C474D, 0x6AE7C44E, 0xBE2DA0A5, 0x4C4623A6, 0x5F16D052, 0xAD7D5351
};

uint32_t crc32c(const uint8_t* data, size_t length){
    uint32_t crc = 0xFFFFFFFF;
    for(size_t i = 0; i < length; i++) crc = (crc >> 8) ^ crc32cTable[(crc ^ data[i]) & 0xFF];
    return ~crc;
}

// One float of a fill value, in this machine's byte order: a number, "NaN",
// "Infinity", "-Infinity" or a "0x..." bit pattern; bytes 2 (float16, or bfloat16),
// 4 or 8
static void floatFillElement(const std::string &s, const uint64_t bytes, const bool bfloat16, uint8_t* out){
    if(s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')){
        const uint64_t bits = strtoull(s.c_str()+2, NULL, 16);
        if(bytes == 8) memcpy(out, &bits, 8);
        else if(bytes == 4){ const uint32_t v = (uint32_t)bits; memcpy(out, &v, 4); }
        else{ const uint16_t v = (uint16_t)bits; memcpy(out, &v, 2); }
        return;
    }
    double v = 0;
    if(s == "NaN") v = std::numeric_limits<double>::quiet_NaN();
    else if(s == "Infinity") v = std::numeric_limits<double>::infinity();
    else if(s == "-Infinity") v = -std::numeric_limits<double>::infinity();
    else{
        char* end = NULL;
        v = strtod(s.c_str(), &end);
        if(end == s.c_str()) v = 0;
    }
    if(bytes == 8) memcpy(out, &v, 8);
    else if(bytes == 4){ const float f = (float)v; memcpy(out, &f, 4); }
    else{ const uint16_t h = bfloat16 ? floatToBfloat16((float)v) : doubleToHalf(v); memcpy(out, &h, 2); }
}

// The two parts of a complex fill value, [real, imaginary] as JSON keeps it (each
// a number or a quoted string), or one number for the real part alone
static void complexFillParts(const std::string &s, std::string &re, std::string &im){
    auto unquote = [](std::string v){
        const size_t a = v.find_first_not_of(" \t\r\n"), b = v.find_last_not_of(" \t\r\n");
        v = a == std::string::npos ? "" : v.substr(a, b-a+1);
        if(v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size()-2);
        return v;
    };
    const size_t open = s.find('['), close = s.rfind(']');
    if(open == std::string::npos || close == std::string::npos || close < open){
        re = unquote(s);
        im = "0";
        return;
    }
    const std::string inner = s.substr(open+1, close-open-1);
    const size_t comma = inner.find(',');
    re = unquote(inner.substr(0, comma));
    im = comma == std::string::npos ? "0" : unquote(inner.substr(comma+1));
}

void fillValueElement(const std::string &fillValue, const std::string &dtype, uint8_t elem[16]){
    memset(elem, 0, 16);
    const DtypeInfo t = dtypeInfo(dtype);
    if(!t.kind) return;
    const uint64_t bytes = t.bytes;
    const std::string &s = fillValue;
    const bool inf = s == "Infinity", negInf = s == "-Infinity";
    if(t.kind == 'c'){
        std::string re, im;
        complexFillParts(s, re, im);
        floatFillElement(re, bytes/2, false, elem);
        floatFillElement(im, bytes/2, false, elem+bytes/2);
    }
    else if(s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')){
        // A bit pattern (Zarr v3 floats), most significant digit first
        const uint64_t bits = strtoull(s.c_str()+2, NULL, 16);
        if(bytes == 8) memcpy(elem, &bits, 8);
        else if(bytes == 4){ const uint32_t v = (uint32_t)bits; memcpy(elem, &v, 4); }
        else if(bytes == 2){ const uint16_t v = (uint16_t)bits; memcpy(elem, &v, 2); }
        else elem[0] = (uint8_t)bits;
    }
    else if(t.kind == 'f') floatFillElement(s, bytes, t.bfloat16, elem);
    else if(t.kind == 'b') elem[0] = (s == "1" || s == "true") ? 1 : 0;
    else{
        // Infinity and -Infinity (from older metadata) are the type's limits
        uint64_t v = 0;
        if(inf || negInf){
            const uint64_t umax = bytes == 8 ? UINT64_MAX : (1ULL << (8*bytes))-1;
            if(t.kind == 'u') v = inf ? umax : 0;
            else v = inf ? umax >> 1 : ~(umax >> 1);
        }
        else if(!s.empty() && s[0] == '-') v = (uint64_t)strtoll(s.c_str(), NULL, 10);
        else v = strtoull(s.c_str(), NULL, 10);
        if(bytes == 8) memcpy(elem, &v, 8);
        else if(bytes == 4){ const uint32_t x = (uint32_t)v; memcpy(elem, &x, 4); }
        else if(bytes == 2){ const uint16_t x = (uint16_t)v; memcpy(elem, &x, 2); }
        else elem[0] = (uint8_t)v;
    }
    if(oppositeEndianness(dtype)){
        for(uint64_t p = 0; p < bytes; p += t.swapBytes()) std::reverse(elem+p, elem+p+t.swapBytes());
    }
}

bool fillValueIsZero(const std::string &fillValue){
    char* end = NULL;
    const double v = strtod(fillValue.c_str(), &end);
    return end != fillValue.c_str() && *end == '\0' && v == 0.0;
}

bool fillValueIsZero(const std::string &fillValue, const std::string &dtype){
    const DtypeInfo t = dtypeInfo(dtype);
    if(!t.kind) return fillValueIsZero(fillValue);
    uint8_t elem[16];
    fillValueElement(fillValue, dtype, elem);
    return std::all_of(elem, elem+t.bytes, [](uint8_t b){ return b == 0; });
}

void swapDtypeEndianness(void* array, const DtypeInfo &dtype, const size_t n){
    swapArrayEndianness(array, dtype.swapBytes(), n*(dtype.bytes/dtype.swapBytes()));
}

void swapArrayEndianness(void* array, const size_t elementSize, const size_t numElements){
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        ForkSafety::get().onRegionThread([&]{ swapArrayEndianness(array, elementSize, numElements); });
        return;
    }
    uint8_t* data = reinterpret_cast<uint8_t*>(array); // Cast array to byte pointer

    #pragma omp parallel for
    for (size_t i = 0; i < numElements; ++i) {
        uint8_t* elementPtr = data + i * elementSize; // Pointer to the current element
        std::reverse(elementPtr, elementPtr + elementSize); // Reverse bytes within the element
    }
}

// In-register transposes of small square blocks with portable vector extensions
// (SSE2 on x86, NEON on ARM); compilers without __builtin_shufflevector use the
// scalar path in copyBoxTiled.
#if defined(__has_builtin)
#if __has_builtin(__builtin_shufflevector)
#define CPPZARR_VECTOR_TRANSPOSE 1
#endif
#endif

#ifdef CPPZARR_VECTOR_TRANSPOSE
typedef uint8_t  czV16u8 __attribute__((vector_size(16)));
typedef uint16_t czV8u16 __attribute__((vector_size(16)));
typedef uint32_t czV4u32 __attribute__((vector_size(16)));
typedef uint64_t czV2u64 __attribute__((vector_size(16)));

// Interleave G-byte lanes from the low (Lo) or high (Hi) halves of a and b.
template <int G> static inline czV16u8 czUnpLo(czV16u8 a, czV16u8 b);
template <int G> static inline czV16u8 czUnpHi(czV16u8 a, czV16u8 b);
template <> inline czV16u8 czUnpLo<1>(czV16u8 a, czV16u8 b){ return __builtin_shufflevector(a, b, 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23); }
template <> inline czV16u8 czUnpHi<1>(czV16u8 a, czV16u8 b){ return __builtin_shufflevector(a, b, 8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31); }
template <> inline czV16u8 czUnpLo<2>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV8u16)a, (czV8u16)b, 0,8,1,9,2,10,3,11); }
template <> inline czV16u8 czUnpHi<2>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV8u16)a, (czV8u16)b, 4,12,5,13,6,14,7,15); }
template <> inline czV16u8 czUnpLo<4>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV4u32)a, (czV4u32)b, 0,4,1,5); }
template <> inline czV16u8 czUnpHi<4>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV4u32)a, (czV4u32)b, 2,6,3,7); }
template <> inline czV16u8 czUnpLo<8>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV2u64)a, (czV2u64)b, 0,2); }
template <> inline czV16u8 czUnpHi<8>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV2u64)a, (czV2u64)b, 1,3); }

// One butterfly stage over N rows: pair rows (2p, 2p+1), low halves go to p and
// high halves to p+N/2. Stages at G = element size, 2x, ... up to 8 bytes leave
// column c of the block in row bitreverse(c).
template <int G, int N> static inline void czStage(czV16u8* r){
    czV16u8 t[N];
#pragma GCC unroll 16
    for(int p = 0; p < N/2; p++){
        t[p] = czUnpLo<G>(r[2*p], r[2*p+1]);
        t[p+N/2] = czUnpHi<G>(r[2*p], r[2*p+1]);
    }
#pragma GCC unroll 16
    for(int q = 0; q < N; q++) r[q] = t[q];
}

static constexpr int czBitRev(int v, int bits){ return bits == 0 ? 0 : ((v & 1) << (bits-1)) | czBitRev(v >> 1, bits-1); }

// Transpose one N x N block (N = 16/SZ elements of SZ bytes): rows of src (16
// contiguous bytes each, srcStride bytes apart) become rows of dst.
template <int SZ> static inline void czTransposeBlock(const uint8_t* src, const uint64_t srcStride,
                                                     uint8_t* dst, const uint64_t dstStride){
    constexpr int N = 16/SZ;
    constexpr int BITS = (N == 16) ? 4 : (N == 8) ? 3 : (N == 4) ? 2 : 1;
    czV16u8 r[N];
#pragma GCC unroll 16
    for(int q = 0; q < N; q++) memcpy(&r[q], src+q*srcStride, 16);
    czStage<SZ, N>(r);
    if(2*SZ <= 8) czStage<(2*SZ <= 8) ? 2*SZ : 8, N>(r);
    if(4*SZ <= 8) czStage<(4*SZ <= 8) ? 4*SZ : 8, N>(r);
    if(8*SZ <= 8) czStage<8, N>(r);
#pragma GCC unroll 16
    for(int q = 0; q < N; q++) memcpy(dst+czBitRev(q, BITS)*dstStride, &r[q], 16);
}

// The register transpose for elements of SZ bytes; 16-byte elements (complex128)
// fill a whole register row and are moved one by one
template <int SZ> struct CzBlockTranspose {
    static const bool available = true;
    static inline void run(const uint8_t* src, const uint64_t srcStride, uint8_t* dst, const uint64_t dstStride){
        czTransposeBlock<SZ>(src, srcStride, dst, dstStride);
    }
};
template <> struct CzBlockTranspose<16> {
    static const bool available = false;
    static inline void run(const uint8_t*, const uint64_t, uint8_t*, const uint64_t){}
};

// The even and the odd G-byte lanes of the 32 bytes of a and b.
template <int G> static inline czV16u8 czEven(czV16u8 a, czV16u8 b);
template <int G> static inline czV16u8 czOdd(czV16u8 a, czV16u8 b);
template <> inline czV16u8 czEven<1>(czV16u8 a, czV16u8 b){ return __builtin_shufflevector(a, b, 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30); }
template <> inline czV16u8 czOdd<1>(czV16u8 a, czV16u8 b){ return __builtin_shufflevector(a, b, 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31); }
template <> inline czV16u8 czEven<2>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV8u16)a, (czV8u16)b, 0,2,4,6,8,10,12,14); }
template <> inline czV16u8 czOdd<2>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV8u16)a, (czV8u16)b, 1,3,5,7,9,11,13,15); }
template <> inline czV16u8 czEven<4>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV4u32)a, (czV4u32)b, 0,2,4,6); }
template <> inline czV16u8 czOdd<4>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV4u32)a, (czV4u32)b, 1,3,5,7); }
template <> inline czV16u8 czEven<8>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV2u64)a, (czV2u64)b, 0,2); }
template <> inline czV16u8 czOdd<8>(czV16u8 a, czV16u8 b){ return (czV16u8)__builtin_shufflevector((czV2u64)a, (czV2u64)b, 1,3); }

// Two rows of n elements of SZ bytes into one, side by side (zip), and one such row back into two (unzip), a
// register at a time: the elements done (the rest are left to the caller). 16-byte elements are left whole.
template <int SZ> struct CzPairs {
    static inline uint64_t zip(const uint8_t* a, const uint8_t* b, uint8_t* d, const uint64_t n){
        uint64_t k = 0;
        for(; k+16/SZ <= n; k += 16/SZ){
            czV16u8 x, y;
            memcpy(&x, a+k*SZ, 16);
            memcpy(&y, b+k*SZ, 16);
            const czV16u8 lo = czUnpLo<SZ>(x, y), hi = czUnpHi<SZ>(x, y);
            memcpy(d+2*k*SZ, &lo, 16);
            memcpy(d+2*k*SZ+16, &hi, 16);
        }
        return k;
    }
    static inline uint64_t unzip(const uint8_t* s, uint8_t* a, uint8_t* b, const uint64_t n){
        uint64_t i = 0;
        for(; i+16/SZ <= n; i += 16/SZ){
            czV16u8 x, y;
            memcpy(&x, s+2*i*SZ, 16);
            memcpy(&y, s+2*i*SZ+16, 16);
            const czV16u8 e = czEven<SZ>(x, y), o = czOdd<SZ>(x, y);
            memcpy(a+i*SZ, &e, 16);
            memcpy(b+i*SZ, &o, 16);
        }
        return i;
    }
};
template <> struct CzPairs<16> {
    static inline uint64_t zip(const uint8_t*, const uint8_t*, uint8_t*, const uint64_t){ return 0; }
    static inline uint64_t unzip(const uint8_t*, uint8_t*, uint8_t*, const uint64_t){ return 0; }
};
#endif

// A 16-byte element (complex128), moved as a whole
struct CzElem16 { uint64_t lo, hi; };

template <typename T>
static void copyBoxTiled(const T* __restrict src, T* __restrict dst,
                         const uint64_t n0, const uint64_t n1, const uint64_t n2,
                         const uint64_t s0, const uint64_t s1, const uint64_t s2,
                         const uint64_t d0, const uint64_t d1, const uint64_t d2){
    // Tile edge: four 64-byte cache lines of elements (two for 1-byte types, so
    // the tile buffer stays within L1)
    constexpr uint64_t TB = (sizeof(T) == 1) ? 128 : 256/sizeof(T);

    // Common case (all F<->C conversions): source contiguous along k, destination
    // contiguous along i. Each tile is staged through a small buffer so every
    // source and destination cache line is touched once, in a single burst.
    // Chunk strides are usually powers of two, which map a tile's rows onto the
    // same cache sets; working on them directly makes the rows evict each other.
    if(s2 == 1 && d0 == 1){
        // A few elements along i (n0 at most 8, such as an image's channels) that go side by side: the
        // destination's rows are n0 x n2 elements, contiguous (element (i, k) at k*n0 + i), each n0 rows of the
        // source interleaved, as reads of arrays whose chunks keep the channels apart need (TZYXC arrays with
        // Zarr v3's transpose codec storing their chunks as TCZYX); and the reverse, n2 at most 8 elements along
        // k, for writes of them. Through the tiles, every tile was a partial one, copied an element at a time:
        // warm reads of TZYXC arrays stored so (2 channels, chunks of 32^3 and 64^3) on 16 cores of a 24-core
        // node took 1.32-1.42 times as long as of the same arrays stored as TZYXC chunks for whole windows of
        // 16 time points and 1.35-1.42 times for single time points (1.36-1.43 times with one thread), and
        // writes of them 1.41-1.48 times as long
        if(n0 <= 8 && d2 == n0){
            for(uint64_t j = 0; j < n1; j++){
                const T* sj = src + j*s1;
                T* dj = dst + j*d1;
                uint64_t k = 0;
#ifdef CPPZARR_VECTOR_TRANSPOSE
                if(n0 == 2) k = CzPairs<sizeof(T)>::zip((const uint8_t*)sj, (const uint8_t*)(sj+s0), (uint8_t*)dj, n2);
#endif
                for(; k < n2; k++){
                    for(uint64_t i = 0; i < n0; i++) dj[k*n0+i] = sj[i*s0+k];
                }
            }
            return;
        }
        if(n2 <= 8 && s0 == n2){
            for(uint64_t j = 0; j < n1; j++){
                const T* sj = src + j*s1;
                T* dj = dst + j*d1;
                uint64_t i = 0;
#ifdef CPPZARR_VECTOR_TRANSPOSE
                if(n2 == 2) i = CzPairs<sizeof(T)>::unzip((const uint8_t*)sj, (uint8_t*)dj, (uint8_t*)(dj+d2), n0);
#endif
                for(; i < n0; i++){
                    for(uint64_t k = 0; k < n2; k++) dj[k*d2+i] = sj[i*n2+k];
                }
            }
            return;
        }
        T buf[TB*TB];
        for(uint64_t j = 0; j < n1; j++){
            const T* sj = src + j*s1;
            T* dj = dst + j*d1;
            for(uint64_t it = 0; it < n0; it += TB){
                const uint64_t in = (it+TB < n0) ? TB : n0-it;
                for(uint64_t kt = 0; kt < n2; kt += TB){
                    const uint64_t kn = (kt+TB < n2) ? TB : n2-kt;
                    if(kn == TB){
                        for(uint64_t ii = 0; ii < in; ii++) memcpy(buf+ii*TB, sj+(it+ii)*s0+kt, TB*sizeof(T));
                    }
                    else{
                        for(uint64_t ii = 0; ii < in; ii++) memcpy(buf+ii*TB, sj+(it+ii)*s0+kt, kn*sizeof(T));
                    }
#ifdef CPPZARR_VECTOR_TRANSPOSE
                    if(CzBlockTranspose<sizeof(T)>::available && in == TB && kn == TB){
                        // Full tile: blocks of N x N elements (16 bytes per block row),
                        // each transposed in registers; a block row of destination
                        // lines is finished before moving on, so each line is
                        // written in one burst.
                        constexpr uint64_t N = 16/sizeof(T);
                        for(uint64_t kb = 0; kb < TB; kb += N){
                            for(uint64_t ib = 0; ib < TB; ib += N){
                                CzBlockTranspose<sizeof(T)>::run((const uint8_t*)(buf+ib*TB+kb), TB*sizeof(T),
                                                                 (uint8_t*)(dj+(kt+kb)*d2+it+ib), d2*sizeof(T));
                            }
                        }
                        continue;
                    }
#endif
                    for(uint64_t kk = 0; kk < kn; kk++){
                        T* d = dj+(kt+kk)*d2+it;
                        for(uint64_t ii = 0; ii < in; ii++) d[ii] = buf[ii*TB+kk];
                    }
                }
            }
        }
        return;
    }

    for(uint64_t j = 0; j < n1; j++){
        const T* sj = src + j*s1;
        T* dj = dst + j*d1;
        for(uint64_t kt = 0; kt < n2; kt += TB){
            const uint64_t ke = (kt+TB < n2) ? kt+TB : n2;
            for(uint64_t it = 0; it < n0; it += TB){
                const uint64_t ie = (it+TB < n0) ? it+TB : n0;
                for(uint64_t k = kt; k < ke; k++){
                    const T* s = sj + k*s2;
                    T* d = dj + k*d2;
                    for(uint64_t i = it; i < ie; i++) d[i*d0] = s[i*s0];
                }
            }
        }
    }
}

void copyBoxTransposed(const uint64_t bytes, const void* src, void* dst,
                       const uint64_t n0, const uint64_t n1, const uint64_t n2,
                       const uint64_t s0, const uint64_t s1, const uint64_t s2,
                       const uint64_t d0, const uint64_t d1, const uint64_t d2){
    switch(bytes){
        case 1: copyBoxTiled((const uint8_t*)src, (uint8_t*)dst, n0, n1, n2, s0, s1, s2, d0, d1, d2); break;
        case 2: copyBoxTiled((const uint16_t*)src, (uint16_t*)dst, n0, n1, n2, s0, s1, s2, d0, d1, d2); break;
        case 4: copyBoxTiled((const uint32_t*)src, (uint32_t*)dst, n0, n1, n2, s0, s1, s2, d0, d1, d2); break;
        case 8: copyBoxTiled((const uint64_t*)src, (uint64_t*)dst, n0, n1, n2, s0, s1, s2, d0, d1, d2); break;
        case 16: copyBoxTiled((const CzElem16*)src, (CzElem16*)dst, n0, n1, n2, s0, s1, s2, d0, d1, d2); break;
    }
}

template <typename T>
static void fillTyped(void* dst, const uint64_t n, const void* elem){
    T v;
    memcpy(&v, elem, sizeof(T));
    std::fill_n((T*)dst, n, v);
}

bool allZeroBytes(const void* p, const uint64_t n){
    const uint8_t* b = (const uint8_t*)p;
    uint64_t i = 0;
    // (to an 8-byte boundary, then 256 bytes at a time, then the rest)
    for(; i < n && ((uintptr_t)(b+i) & 7); i++) if(b[i]) return false;
    for(; i+256 <= n; i += 256){
        uint64_t acc = 0;
        for(int k = 0; k < 32; k++){
            uint64_t v;
            memcpy(&v, b+i+8*k, 8);
            acc |= v;
        }
        if(acc) return false;
    }
    for(; i < n; i++) if(b[i]) return false;
    return true;
}

void fillElements(const uint64_t bytes, void* dst, const uint64_t n, const void* elem){
    // Elements whose bytes are all equal (e.g. 0) are a plain memset
    const uint8_t* e = (const uint8_t*)elem;
    bool uniform = true;
    for(uint64_t b = 1; b < bytes; b++) uniform = uniform && e[b] == e[0];
    if(uniform){
        memset(dst, e[0], n*bytes);
        return;
    }
    switch(bytes){
        case 1: fillTyped<uint8_t>(dst, n, elem); break;
        case 2: fillTyped<uint16_t>(dst, n, elem); break;
        case 4: fillTyped<uint32_t>(dst, n, elem); break;
        case 8: fillTyped<uint64_t>(dst, n, elem); break;
        case 16: fillTyped<CzElem16>(dst, n, elem); break;
    }
}

// Zarr puts no limit on the number of dimensions. The N-D routines keep their
// per-axis scratch arrays on the stack for up to CZ_FAST_DIMS dimensions and on
// the heap beyond that.
#define CZ_FAST_DIMS 64
struct CzScratch {
    uint64_t local[CZ_FAST_DIMS*12];
    std::vector<uint64_t> heap;
    // count arrays of n values each, zero-initialized
    uint64_t* get(const uint64_t n, const uint64_t count){
        uint64_t* p = local;
        if(n > CZ_FAST_DIMS){
            heap.assign(n*count, 0);
            p = heap.data();
        }
        else std::fill(local, local+n*count, 0);
        return p;
    }
};

// One row of n elements, sr and dr elements apart in the source and the destination
template <typename T>
static inline void copyRowStrided(const T* src, T* dst, const uint64_t n, const uint64_t sr, const uint64_t dr){
    if(sr == 1) for(uint64_t k = 0; k < n; k++) dst[k*dr] = src[k];
    else for(uint64_t k = 0; k < n; k++) dst[k*dr] = src[k*sr];
}

// Copy a box by rows along axis r, where neither side is contiguous along another axis to transpose with:
// r contiguous in the source and the destination's smallest stride but not contiguous there (an axis the
// destination interleaves with one the source holds one element of, as reads of chunks of one channel each
// into channels-last output), or one axis alone. The other axes are stepped through with the destination's
// smallest stride innermost. (Copied an element at a time over every axis, such reads, of a 17 GB TZYXC array in
// chunks of 1x128x256x256x1 on a 24-core node, took 18-44 times as long.)
static void copyBoxRows(const uint64_t bytes, const uint8_t* src, uint8_t* dst, const uint64_t m,
                        const uint64_t* ext, const uint64_t* ss, const uint64_t* ds, const uint64_t r){
    CzScratch scratch;
    uint64_t* buf = scratch.get(m, 4);
    uint64_t *idx = buf, *oe = buf+m, *os = buf+2*m, *od = buf+3*m;
    uint64_t k = 0;
    for(uint64_t d = 0; d < m; d++){
        if(d == r) continue;
        uint64_t p = k++;
        while(p > 0 && od[p-1] > ds[d]){ oe[p] = oe[p-1]; os[p] = os[p-1]; od[p] = od[p-1]; p--; }
        oe[p] = ext[d]; os[p] = ss[d]; od[p] = ds[d];
    }
    const uint64_t n = ext[r], sr = ss[r], dr = ds[r];
    uint64_t sOff = 0, dOff = 0;
    while(true){
        switch(bytes){
            case 1: copyRowStrided((const uint8_t*)src+sOff, (uint8_t*)dst+dOff, n, sr, dr); break;
            case 2: copyRowStrided((const uint16_t*)src+sOff, (uint16_t*)dst+dOff, n, sr, dr); break;
            case 4: copyRowStrided((const uint32_t*)src+sOff, (uint32_t*)dst+dOff, n, sr, dr); break;
            case 8: copyRowStrided((const uint64_t*)src+sOff, (uint64_t*)dst+dOff, n, sr, dr); break;
            case 16: copyRowStrided((const CzElem16*)src+sOff, (CzElem16*)dst+dOff, n, sr, dr); break;
            default: for(uint64_t e = 0; e < n; e++) memcpy(dst+(dOff+e*dr)*bytes, src+(sOff+e*sr)*bytes, bytes);
        }
        uint64_t l = 0;
        for(; l < k; l++){
            idx[l]++; sOff += os[l]; dOff += od[l];
            if(idx[l] < oe[l]) break;
            sOff -= oe[l]*os[l]; dOff -= oe[l]*od[l]; idx[l] = 0;
        }
        if(l == k) return;
    }
}

void copyBoxGroup(const uint64_t bytes, const uint8_t* const* srcs, uint8_t* const* dsts, const uint64_t k,
                  const std::vector<uint64_t> &extents, const std::vector<uint64_t> &srcStrides,
                  const std::vector<uint64_t> &dstStrides, const uint64_t r){
    const uint64_t n = extents.size();
    for(uint64_t d = 0; d < n; d++) if(extents[d] == 0) return;
    CzScratch scratch;
    uint64_t* buf = scratch.get(n, 4);
    uint64_t *idx = buf, *oe = buf+n, *os = buf+2*n, *od = buf+3*n;
    // The other axes that move, the smallest destination stride innermost
    uint64_t m = 0;
    for(uint64_t d = 0; d < n; d++){
        if(d == r || extents[d] == 1) continue;
        uint64_t p = m++;
        while(p > 0 && od[p-1] > dstStrides[d]){ oe[p] = oe[p-1]; os[p] = os[p-1]; od[p] = od[p-1]; p--; }
        oe[p] = extents[d]; os[p] = srcStrides[d]; od[p] = dstStrides[d];
    }
    const uint64_t len = extents[r], sr = srcStrides[r], dr = dstStrides[r];
    uint64_t sOff = 0, dOff = 0;
    while(true){
        for(uint64_t j = 0; j < k; j++){
            const uint8_t* s = srcs[j];
            uint8_t* t = dsts[j];
            switch(bytes){
                case 1: copyRowStrided(s+sOff, t+dOff, len, sr, dr); break;
                case 2: copyRowStrided((const uint16_t*)s+sOff, (uint16_t*)t+dOff, len, sr, dr); break;
                case 4: copyRowStrided((const uint32_t*)s+sOff, (uint32_t*)t+dOff, len, sr, dr); break;
                case 8: copyRowStrided((const uint64_t*)s+sOff, (uint64_t*)t+dOff, len, sr, dr); break;
                case 16: copyRowStrided((const CzElem16*)s+sOff, (CzElem16*)t+dOff, len, sr, dr); break;
                default: for(uint64_t e = 0; e < len; e++) memcpy(t+(dOff+e*dr)*bytes, s+(sOff+e*sr)*bytes, bytes);
            }
        }
        uint64_t l = 0;
        for(; l < m; l++){
            idx[l]++; sOff += os[l]; dOff += od[l];
            if(idx[l] < oe[l]) break;
            sOff -= oe[l]*os[l]; dOff -= oe[l]*od[l]; idx[l] = 0;
        }
        if(l == m) return;
    }
}

void copyBoxND(const uint64_t bytes, const void* src, void* dst,
               const std::vector<uint64_t> &extents,
               const std::vector<uint64_t> &srcStrides,
               const std::vector<uint64_t> &dstStrides,
               const bool spreadWrites){
    // Per-axis scratch: extents and strides of the axes that move, then the
    // loop bookkeeping below
    const uint64_t n = extents.size();
    CzScratch scratch;
    uint64_t* buf = scratch.get(n, 11);
    uint64_t *ext = buf, *ss = buf+n, *ds = buf+2*n, *used = buf+3*n, *idx = buf+4*n;
    uint64_t *oe = buf+5*n, *os = buf+6*n, *od = buf+7*n;
    uint64_t *me = buf+8*n, *ms = buf+9*n, *md = buf+10*n;

    // Axes of extent 1 do not move either pointer, so drop them (remaining axes
    // stay in their original order)
    uint64_t m = 0;
    for(uint64_t d = 0; d < n; d++){
        if(extents[d] == 0) return;
        if(extents[d] == 1) continue;
        ext[m] = extents[d]; ss[m] = srcStrides[d]; ds[m] = dstStrides[d]; m++;
    }
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* dp = (uint8_t*)dst;
    if(m == 0){
        memcpy(dp, s, bytes);
        return;
    }

    // Axes that are contiguous in the source (a) and in the destination (b)
    int64_t a = -1, b = -1;
    for(uint64_t d = 0; d < m; d++){
        if(a < 0 && ss[d] == 1) a = d;
        if(b < 0 && ds[d] == 1) b = d;
    }

    if(a >= 0 && a == b){
        // Same contiguous axis on both sides: copy contiguous runs, growing the
        // run with any axis that continues it on both sides
        used[a] = 1;
        uint64_t run = ext[a];
        for(bool merged = true; merged;){
            merged = false;
            for(uint64_t d = 0; d < m; d++){
                if(!used[d] && ss[d] == run && ds[d] == run){
                    run *= ext[d];
                    used[d] = 1;
                    merged = true;
                }
            }
        }
        // Remaining axes, innermost first: the smallest destination stride, or
        // with spreadWrites the largest
        uint64_t k = 0;
        for(uint64_t d = 0; d < m; d++){
            if(used[d]) continue;
            uint64_t p = k++;
            if(spreadWrites){
                while(p > 0 && od[p-1] < ds[d]){ oe[p] = oe[p-1]; os[p] = os[p-1]; od[p] = od[p-1]; p--; }
            }
            else{
                while(p > 0 && od[p-1] > ds[d]){ oe[p] = oe[p-1]; os[p] = os[p-1]; od[p] = od[p-1]; p--; }
            }
            oe[p] = ext[d]; os[p] = ss[d]; od[p] = ds[d];
        }
        const uint64_t runBytes = run*bytes;
        if(k == 0){
            memcpy(dp, s, runBytes);
            return;
        }
        uint64_t sOff = 0, dOff = 0;
        while(true){
            const uint8_t* sp = s+sOff*bytes;
            uint8_t* dq = dp+dOff*bytes;
            for(uint64_t i = 0; i < oe[0]; i++){
                memcpy(dq, sp, runBytes);
                sp += os[0]*bytes;
                dq += od[0]*bytes;
            }
            uint64_t l = 1;
            for(; l < k; l++){
                idx[l]++; sOff += os[l]; dOff += od[l];
                if(idx[l] < oe[l]) break;
                sOff -= oe[l]*os[l]; dOff -= oe[l]*od[l]; idx[l] = 0;
            }
            if(l == k) return;
        }
    }

    // Different layouts (F <-> C): transpose tiles of the plane spanned by the
    // destination-contiguous axis (i) and the source-contiguous axis (k). Without
    // a contiguous axis on a side, use that side's smallest stride instead.
    uint64_t i = 0, kk = 0;
    if(b >= 0) i = b;
    else for(uint64_t d = 1; d < m; d++) if(ds[d] < ds[i]) i = d;
    if(a >= 0) kk = a;
    else{
        kk = (i == 0 && m > 1) ? 1 : 0;
        for(uint64_t d = 0; d < m; d++) if(d != i && ss[d] < ss[kk]) kk = d;
    }
    if(i == kk || m == 1){
        copyBoxRows(bytes, s, dp, m, ext, ss, ds, i);
        return;
    }
    // Middle axes: the one with the smallest destination stride is the kernel's
    // plane loop (j); any others are iterated here
    uint64_t k = 0;
    for(uint64_t d = 0; d < m; d++){
        if(d == i || d == kk) continue;
        uint64_t p = k++;
        while(p > 0 && md[p-1] > ds[d]){ me[p] = me[p-1]; ms[p] = ms[p-1]; md[p] = md[p-1]; p--; }
        me[p] = ext[d]; ms[p] = ss[d]; md[p] = ds[d];
    }
    const uint64_t n1 = k ? me[0] : 1, s1 = k ? ms[0] : 0, d1 = k ? md[0] : 0;
    uint64_t sOff = 0, dOff = 0;
    while(true){
        copyBoxTransposed(bytes, s+sOff*bytes, dp+dOff*bytes, ext[i], n1, ext[kk],
                          ss[i], s1, ss[kk], ds[i], d1, ds[kk]);
        uint64_t l = 1;
        for(; l < k; l++){
            idx[l]++; sOff += ms[l]; dOff += md[l];
            if(idx[l] < me[l]) break;
            sOff -= me[l]*ms[l]; dOff -= me[l]*md[l]; idx[l] = 0;
        }
        if(l >= k) return;
    }
}

// Fill the part of a packed buffer outside [lo, hi), from the outermost axis in:
// the slabs before and after the box along axis order[level] are contiguous
// blocks, and inside the box range the next axis is handled the same way.
static void fillOutsideRec(const uint64_t bytes, uint8_t* base, const uint64_t level, const uint64_t m,
                           const uint64_t* order, const std::vector<uint64_t> &full,
                           const std::vector<uint64_t> &strides, const std::vector<uint64_t> &lo,
                           const std::vector<uint64_t> &hi, const void* elem){
    const uint64_t d = order[level];
    const uint64_t blk = strides[d];
    if(lo[d] > 0) fillElements(bytes, base, lo[d]*blk, elem);
    if(hi[d] < full[d]) fillElements(bytes, base+hi[d]*blk*bytes, (full[d]-hi[d])*blk, elem);
    if(level+1 < m){
        for(uint64_t i = lo[d]; i < hi[d]; i++){
            fillOutsideRec(bytes, base+i*blk*bytes, level+1, m, order, full, strides, lo, hi, elem);
        }
    }
}

void fillBoxND(const uint64_t bytes, void* dst,
               const std::vector<uint64_t> &extents,
               const std::vector<uint64_t> &strides,
               const void* elem){
    // Contiguous runs as long as the layout allows: from the axis of stride 1, each
    // axis whose stride continues the run joins it (a missing inner chunk of a
    // channel-last array is runs of all its channels and x, not of its 2 channels);
    // the other axes are iterated, innermost first
    const uint64_t n = extents.size();
    std::vector<std::pair<uint64_t, uint64_t>> axes;   // (stride, extent)
    for(uint64_t d = 0; d < n; d++){
        if(extents[d] == 0) return;
        if(extents[d] > 1) axes.push_back({strides[d], extents[d]});
    }
    std::sort(axes.begin(), axes.end());
    uint64_t run = 1, k = 0;
    while(k < axes.size() && axes[k].first == run){
        run *= axes[k].second;
        k++;
    }
    const uint64_t m = axes.size()-k;
    std::vector<uint64_t> idx(m, 0);
    uint8_t* base = (uint8_t*)dst;
    uint64_t off = 0;
    while(true){
        fillElements(bytes, base+off*bytes, run, elem);
        uint64_t l = 0;
        for(; l < m; l++){
            const uint64_t s = axes[k+l].first, e = axes[k+l].second;
            idx[l]++;
            off += s;
            if(idx[l] < e) break;
            off -= e*s;
            idx[l] = 0;
        }
        if(l == m) return;
    }
}

void fillOutsideBoxND(const uint64_t bytes, void* buf,
                      const std::vector<uint64_t> &full,
                      const std::vector<uint64_t> &strides,
                      const std::vector<uint64_t> &lo,
                      const std::vector<uint64_t> &hi,
                      const void* elem){
    const uint64_t m = full.size();
    if(!m) return;
    // Axes from the largest stride (outermost) to the smallest
    CzScratch scratch;
    uint64_t* order = scratch.get(m, 1);
    for(uint64_t d = 0; d < m; d++){
        uint64_t p = d;
        while(p > 0 && strides[order[p-1]] < strides[d]){ order[p] = order[p-1]; p--; }
        order[p] = d;
    }
    fillOutsideRec(bytes, (uint8_t*)buf, 0, m, order, full, strides, lo, hi, elem);
}

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include "winretry.h"

// The library stays loaded until the process ends, and with it the MinGW runtime DLLs it loads (libgomp-1.dll,
// libgcc_s_seh-1.dll and libwinpthread-1.dll): GCC's emulated thread-local storage (the library's own, which its
// static C++ runtime's exception state uses, and libgcc_s_seh-1.dll's, which libgomp-1.dll's uses) gives each
// thread that uses it a destructor among libwinpthread-1.dll's keys, which outlive the DLL that holds the
// destructor's code, so that once MATLAB had unloaded the mex files at exit, and with them the library and those
// DLLs, a thread that ended after them called code no longer there (an access violation in libgcc_s_seh-1.dll's
// emutls_destroy as MATLAB exited, in PetaKit5D's Windows tests). The mex files still unload at clear mex, and
// can then be replaced.
namespace {
struct KeepLoaded {
    KeepLoaded(){
        // (the module that holds this object: the library)
        HMODULE self = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           reinterpret_cast<LPCWSTR>(this), &self);
    }
} keepLoaded;
}
#endif

#ifdef __APPLE__
#include <dlfcn.h>

// The library stays loaded until the process ends here too: macOS keeps the handlers a library gave pthread_atfork (see
// ForkSafety in parallelwork.h, and others) after the library is unloaded, where glibc drops them, so that the next fork()
// of a program that had unloaded it called code no longer there (a segmentation fault). dlopen counts one more use of the
// library, which is never given back (no dlclose here), and so it is never unloaded; RTLD_NOLOAD: the one that is being
// loaded, never a second copy. (tests/atend.cpp looks for this)
namespace {
struct KeepLoaded {
    KeepLoaded(){
        // (the file that holds this object: the library, whatever its name)
        Dl_info self;
        if(dladdr(this, &self) && self.dli_fname) dlopen(self.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    }
} keepLoaded;
}
#endif

bool renameReplace(const std::string &src, const std::string &dst){
#ifdef _WIN32
    // rename() on Windows fails when dst exists, which silently kept the old
    // chunk/.zarray whenever an existing array was rewritten (and the paths by
    // their wide-character names: see pathutil.h)
    const std::wstring wideSrc = widePath(src), wideDst = widePath(dst);
    if(wideSrc.empty() || wideDst.empty()) return MoveFileExA(src.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
    // (waiting for a handle that is in the way of either file: see winretry.h)
    const DWORD e = cppzarrUntilLetGo([&]{ return MoveFileExW(wideSrc.c_str(), wideDst.c_str(), MOVEFILE_REPLACE_EXISTING) != 0; },
                                      wideDst.c_str());
    if(e) SetLastError(e);
    return e == 0;
#else
    return rename(src.c_str(), dst.c_str()) == 0;
#endif
}

#ifdef __linux__
#include <fstream>
#include <sched.h>
#include <strings.h>
#include <sys/resource.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#ifdef __linux__
namespace {
// The folders of the process's cgroup and of its parents, innermost first: cgroup v2's, or
// for v1 those of the given controller's hierarchy
std::vector<std::string> cgroupFolders(const std::string &controller){
    std::vector<std::string> out;
    std::ifstream f("/proc/self/cgroup");
    std::string line;
    while(std::getline(f, line)){
        // (hierarchy:controllers:path; v2's controllers are empty)
        const size_t a = line.find(':');
        const size_t b = a == std::string::npos ? a : line.find(':', a+1);
        if(b == std::string::npos) continue;
        const std::string ctl = line.substr(a+1, b-a-1);
        std::string base;
        if(ctl.empty()) base = "/sys/fs/cgroup";
        else if((","+ctl+",").find(","+controller+",") != std::string::npos) base = "/sys/fs/cgroup/"+controller;
        else continue;
        for(std::string path = line.substr(b+1); ; ){
            out.push_back(base+path);
            if(path.empty() || path == "/") break;
            const size_t s = path.find_last_of('/');
            path = s == 0 || s == std::string::npos ? "/" : path.substr(0, s);
        }
    }
    return out;
}

// The first number of a file; false if it has none (no file, or "max": no limit)
bool firstNumber(const std::string &file, double &v){
    std::ifstream f(file);
    std::string s;
    if(!(f >> s) || s == "max") return false;
    char* end = nullptr;
    v = std::strtod(s.c_str(), &end);
    return end != s.c_str();
}

// The number of CPUs in a list such as "0-3,8,10-11" (cpuset files); 0 for none
int cpuListCount(const std::string &list){
    int n = 0;
    size_t i = 0;
    while(i < list.size()){
        char* end = nullptr;
        const long a = std::strtol(list.c_str()+i, &end, 10);
        if(end == list.c_str()+i) break;
        long b = a;
        i = end-list.c_str();
        if(i < list.size() && list[i] == '-'){
            b = std::strtol(list.c_str()+i+1, &end, 10);
            i = end-list.c_str();
        }
        if(b >= a) n += (int)(b-a+1);
        while(i < list.size() && (list[i] == ',' || list[i] == '\n' || list[i] == ' ')) i++;
    }
    return n;
}

// The CPUs the process was bound to when the library loaded (later the calling thread may be
// bound to fewer: OpenMP binds its threads to places with OMP_PROC_BIND). 0 if OpenMP's
// settings bind threads: GCC's OpenMP then binds the thread that loads it to the first place
// before this library's own start runs.
const int cpusAtLoad = [](){
    const char* bind = std::getenv("OMP_PROC_BIND");
    if((bind && *bind && strcasecmp(bind, "false") != 0) || std::getenv("OMP_PLACES") || std::getenv("GOMP_CPU_AFFINITY")) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    return sched_getaffinity(0, sizeof(set), &set) == 0 ? CPU_COUNT(&set) : 0;
}();
}
#endif

int processCpus(){
    int n = omp_get_num_procs();
#ifdef __linux__
    // (processCpuShare is a share of the machine's; the quota of a container is in it alone)
    // (the machine's CPUs asked once: it reads a file)
    const long online = foundOnce([](){ return sysconf(_SC_NPROCESSORS_ONLN); });
    n = std::min(n, (int)std::ceil(processCpuShare()*(double)online-1e-6));
#endif
    return std::max(1, n);
}

double processCpuShare(){
#ifdef __linux__
    const double share = foundOnce([](){
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        if(online <= 0) return 1.0;
        double cpus = cpusAtLoad > 0 ? cpusAtLoad : (double)online;
        // (the CPUs of the process's cgroup: Slurm puts a job's on its cgroup, cgroup v2's
        // cpuset.cpus.effective or v1's cpuset.effective_cpus; the innermost has the fewest)
        for(const std::string &d : cgroupFolders("cpuset")){
            std::ifstream f(d+"/cpuset.cpus.effective"), g(d+"/cpuset.effective_cpus");
            std::string list;
            if((std::getline(f, list) || std::getline(g, list)) && cpuListCount(list) > 0){
                cpus = std::min(cpus, (double)cpuListCount(list));
                break;
            }
        }
        // (and its CPU time quota: cgroup v2's cpu.max is "quota period", "max period" for
        // none; v1's cpu.cfs_quota_us is -1 for none)
        for(const std::string &d : cgroupFolders("cpu")){
            std::ifstream f(d+"/cpu.max");
            std::string q, p;
            if(f >> q >> p && q != "max"){
                const double c = std::atof(q.c_str())/std::max(1.0, std::atof(p.c_str()));
                if(c > 0) cpus = std::min(cpus, c);
            }
            double quota, period;
            if(firstNumber(d+"/cpu.cfs_quota_us", quota) && quota > 0 && firstNumber(d+"/cpu.cfs_period_us", period) && period > 0)
                cpus = std::min(cpus, quota/period);
        }
        return std::min(1.0, std::max(cpus, 1.0)/(double)online);
    });
    return share;
#else
    return 1.0;
#endif
}

uint64_t processMemoryBudget(){
    const uint64_t budget = foundOnce([](){
        uint64_t b = std::numeric_limits<uint64_t>::max();
#ifdef __linux__
        const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGE_SIZE);
        if(pages > 0 && page > 0) b = (uint64_t)pages*(uint64_t)page;
        double v;
        for(const std::string &d : cgroupFolders("memory")){
            // (v2's memory.max; v1's memory.limit_in_bytes, a huge number for no limit)
            if(firstNumber(d+"/memory.max", v) && v > 0) b = std::min(b, (uint64_t)v);
            if(firstNumber(d+"/memory.limit_in_bytes", v) && v > 0 && v < 1e18) b = std::min(b, (uint64_t)v);
        }
        struct rlimit r;
        if(getrlimit(RLIMIT_AS, &r) == 0 && r.rlim_cur != RLIM_INFINITY) b = std::min(b, (uint64_t)r.rlim_cur);
#elif defined(__APPLE__)
        uint64_t mem = 0;
        size_t len = sizeof(mem);
        if(sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) b = mem;
#elif defined(_WIN32)
        MEMORYSTATUSEX st;
        st.dwLength = sizeof(st);
        if(GlobalMemoryStatusEx(&st)) b = (uint64_t)st.ullTotalPhys;
#endif
        return b;
    });
    return budget;
}

#ifdef __linux__
namespace {
// The number after a name at the start of a line of a file ("MemAvailable: 123 kB"); false where there is none
bool namedNumber(const std::string &file, const std::string &name, double &v){
    std::ifstream f(file);
    std::string line;
    while(std::getline(f, line)) if(line.size() > name.size() && line.compare(0, name.size(), name) == 0 && (line[name.size()] == ' ' || line[name.size()] == ':')){
        v = std::strtod(line.c_str()+name.size()+1, nullptr);
        return true;
    }
    return false;
}
}
#endif

uint64_t hostMemoryLeft(const std::string &proc, const std::vector<std::string>* cgroups){
    uint64_t left = processMemoryBudget();
#ifdef __linux__
    const auto atMost = [&](const double have, const double held){ left = (uint64_t)std::min((double)left, std::max(0.0, have-held)); };
    const double page = (double)sysconf(_SC_PAGE_SIZE);
    double space, resident, available;
    std::ifstream f(proc+"/self/statm");
    if(f >> space >> resident){
        atMost((double)left, resident*page);
        struct rlimit r;
        if(getrlimit(RLIMIT_AS, &r) == 0 && r.rlim_cur != RLIM_INFINITY) atMost((double)r.rlim_cur, space*page);
    }
    if(namedNumber(proc+"/meminfo", "MemAvailable", available)) atMost(available*1024, 0);
    for(const std::string &d : cgroups ? *cgroups : cgroupFolders("memory")){
        // (v2's names, then v1's, whose total_ counts are those with the folders below, as its use is. Not the cache's whole
        // size: that has the files of /dev/shm in it, which the system cannot drop)
        double limit, used, active, inactive;
        const std::string stat = d+"/memory.stat";
        if(firstNumber(d+"/memory.max", limit) && firstNumber(d+"/memory.current", used) &&
           namedNumber(stat, "active_file", active) && namedNumber(stat, "inactive_file", inactive)) atMost(limit, used-active-inactive);
        if(firstNumber(d+"/memory.limit_in_bytes", limit) && limit < 1e18 && firstNumber(d+"/memory.usage_in_bytes", used) &&
           namedNumber(stat, "total_active_file", active) && namedNumber(stat, "total_inactive_file", inactive)) atMost(limit, used-active-inactive);
    }
#else
    (void)proc;
    (void)cgroups;
#endif
    const char* e = std::getenv("CPPZARR_HOST_LEFT_MB");
    if(e && *e) left = std::min(left, envBytes(std::atof(e), 1 << 20));
    return left;
}

namespace {
std::atomic<uint64_t> keptAll{0}, keptReads{0};
}

uint64_t keptBufferBytes(){ return keptAll.load(); }
uint64_t keptReadBufferBytes(){ return keptReads.load(); }

uint64_t keptBufferCap(){
    const uint64_t cap = foundOnce([](){
        const char* e = std::getenv("CPPZARR_KEEP_MB");
        if(e && *e) return envBytes(std::atof(e), 1 << 20);
        return std::min<uint64_t>(uint64_t(1024) << 20, processMemoryBudget()/8);
    });
    return cap;
}

bool keepBuffers(uint64_t &kept, const uint64_t mine, const bool reads){
    uint64_t total = keptAll.load();
    while(mine > 0 && total-kept+mine <= keptBufferCap()){
        if(keptAll.compare_exchange_weak(total, total-kept+mine)){
            if(reads){
                keptReads.fetch_add(mine);
                keptReads.fetch_sub(kept);
            }
            kept = mine;
            return true;
        }
    }
    unkeepBuffers(kept, reads);
    return mine == 0;
}

void unkeepBuffers(uint64_t &kept, const bool reads){
    if(!kept) return;
    keptAll.fetch_sub(kept);
    if(reads) keptReads.fetch_sub(kept);
    kept = 0;
}
