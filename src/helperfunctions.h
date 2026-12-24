#ifndef CPPZARR_HELPERFUNCTIONS_H
#define CPPZARR_HELPERFUNCTIONS_H
#include <cstdint>
#include <string>
#include <vector>

#ifndef _WIN32
// The path with a leading ~ or ~name expanded to that home folder; any other path unchanged
std::string cppzarrExpandTilde(const std::string &path);
#endif
    
#ifdef _WIN32
char* strndup (const char *s, size_t n);

int _vscprintf_so(const char * format, va_list pargs);

int vasprintf(char **strp, const char *fmt, va_list ap);

int asprintf(char *strp[], const char *fmt, ...);
#endif

// A size given in an environment variable as a number of units (MB: 1 << 20 or 1e6 bytes) in bytes: 0 for a number
// of 0 or less and for NaN (atof's 0 for one that is not a number), and at most 1e18 bytes, so that "inf" or 1e20
// converts to an integer (a double above the largest uint64_t has none: undefined behaviour)
static inline uint64_t envBytes(const double units, const double unitBytes){
    const double b = units*unitBytes;
    if(!(b > 0)) return 0;
    return b < 1e18 ? (uint64_t)b : (uint64_t)1e18;
}

std::string generateUUID();

bool fileExists(const std::string &fileName);

// Move src onto dst, replacing dst if it already exists (the POSIX rename()
// behavior; on Windows rename() fails instead when dst exists). Returns true on
// success.
bool renameReplace(const std::string &src, const std::string &dst);

void makeDimensionFolders(const std::string &fileName);

bool isLittleEndian();

// The number of threads the calling thread's reads and writes use (OpenMP's setting
// for that thread: OMP_NUM_THREADS, or the CPUs it may run on), and setting it for
// the calling thread only. (The library's own OpenMP runtime: the Python and MATLAB
// bindings need not link one.)
int cppzarrCallThreads();
void cppzarrSetCallThreads(int n);

// The share of its node's CPUs (0 to 1) this process may use: of the CPUs online, those it
// was bound to when the library loaded (Slurm and other schedulers bind a job's processes to
// its CPUs) or its cgroup's CPU quota, whichever is fewer. 1 where neither is known (macOS,
// Windows).
double processCpuShare();
// The CPUs the process may use, at least 1: those the calling thread may run on now, and no more than processCpuShare's part of the machine's
int processCpus();
// The memory this process may use, in bytes: the least of its cgroup's memory limit (the
// least of its cgroup's and their parents': Slurm sets a job's on a parent), its
// address-space limit (ulimit -v) and the machine's physical memory, of those it can find
uint64_t processMemoryBudget();
// How much of it is left now, beside what is held (read anew at each call): the least of that budget less the process's
// resident memory, its address-space limit less its address space, the memory the machine has available, and each memory
// limit of its cgroup and their parents less what is used there, whose page cache counts as free (but not /dev/shm's
// files). A number that cannot be read is left out. CPPZARR_HOST_LEFT_MB, for tests: no more than that. (proc and cgroups,
// for tests too: folders to read in place of /proc and of the cgroup's)
uint64_t hostMemoryLeft(const std::string &proc = "/proc", const std::vector<std::string>* cgroups = nullptr);

// The buffers for chunks over 1 MB that reads and writes keep between calls, so that later
// calls need not map and fault in new ones, counted together: the bytes kept now, those of
// the readers (their read-ahead's buffers, counted as the bytes read into them), and the most
// there may be: CPPZARR_KEEP_MB MB (0: none), by default 1024 MB or an eighth of
// processMemoryBudget(), whichever is less
uint64_t keptBufferBytes();
uint64_t keptReadBufferBytes();
uint64_t keptBufferCap();
// A scratch's buffers kept between calls, counted as kept bytes so far (reads: a reader's),
// counted as mine bytes instead if all kept buffers then stay within keptBufferCap() (true);
// if not, they are no longer counted (kept 0) and the scratch frees them
bool keepBuffers(uint64_t &kept, uint64_t mine, bool reads);
// A scratch's kept buffers no longer counted (it frees them)
void unkeepBuffers(uint64_t &kept, bool reads);

// A data type as cpp-zarr keeps it: the dtype string of a Zarr v2 .zarray ("<u2",
// "|b1", "<f2", "<c16", ...), or "bfloat16", the name Zarr metadata gives that type
// (">bfloat16" for a Zarr v3 array stored big-endian)
struct DtypeInfo {
    // 'b' bool, 'i' signed and 'u' unsigned integers, 'f' floats, 'c' complex
    // numbers; 0 for a data type cpp-zarr does not support
    char kind = 0;
    // Bytes per element: 1 (bool, 8-bit integers), 2, 4 or 8; complex numbers are
    // 8 or 16 (both parts)
    uint64_t bytes = 0;
    // Stored most significant byte first (each part of a complex number)
    bool bigEndian = false;
    // A 2-byte float that is bfloat16 instead of IEEE half precision (float16)
    bool bfloat16 = false;
    // Bytes of each value whose byte order is swapped: a complex number's parts
    uint64_t swapBytes() const { return kind == 'c' ? bytes/2 : bytes; }
};
DtypeInfo dtypeInfo(const std::string &dtype);

// Whether data of the dtype is stored in the other byte order than this machine's
bool oppositeEndianness(const std::string &dtype);

// IEEE half precision (float16) and bfloat16 values, as their bits, from and to
// float or double, rounding to the nearest value (ties to even). A double becomes
// float16 directly, as NumPy converts, and bfloat16 through float, as ml_dtypes
// does.
uint16_t floatToHalf(float v);
uint16_t doubleToHalf(double v);
float halfToFloat(uint16_t h);
uint16_t floatToBfloat16(float v);
float bfloat16ToFloat(uint16_t b);

// n values of the data type srcDtype at src converted to the data type dstDtype at dst (both typestrs, as
// dtypeInfo reads them), as MATLAB converts between classes and the MATLAB writer converts the data it writes
// into an array of another type: into integer types rounded to the nearest integer (halves away from zero) and
// saturated at the type's limits, NaN to 0; into bool any nonzero value true; into floating point and complex
// types rounded to the nearest value (float16 directly from double, bfloat16 through float). Sources of the
// types MATLAB has: bool, integers of 1 to 8 bytes, float32 and float64. Returns false for other types.
bool convertValues(const void* src, const std::string &srcDtype, void* dst, const std::string &dstDtype, const uint64_t n);

// convertValues for n values held as their real parts at re and their imaginary parts at im (NULL for real
// values), each stride values of the parts' type partDtype (a source type of convertValues) after the one
// before: 1 for parts kept apart, as MATLAB's separate complex API keeps them, and 2 for complex numbers kept
// whole, as Zarr and MATLAB's interleaved complex API keep them (im then one part after re). Values with
// imaginary parts convert only into complex types. Returns false for other types.
bool convertValueParts(const void* re, const void* im, const uint64_t stride, const std::string &partDtype,
                       void* dst, const std::string &dstDtype, const uint64_t n);

// n float16 values at src (bfloat16 ones, when bfloat16 is true), as their bits, as float32 values at dst
// (exactly), as MATLAB reads arrays of those types
void widenToFloat(const uint16_t* src, const bool bfloat16, float* dst, const uint64_t n);

// n complex numbers at src (each its real part, then its imaginary part) as their real parts at re and their
// imaginary parts at im, as MATLAB's separate complex API keeps them
void splitComplex(const float* src, float* re, float* im, const uint64_t n);
void splitComplex(const double* src, double* re, double* im, const uint64_t n);
// (These and convertValues run on the calling thread's OpenMP threads, as cppzarrSetCallThreads sets them. The mex
// files call them rather than converting with OpenMP of their own: on Windows each mex file has a private
// OpenMP runtime, whose threads, once started, kept the mex file loaded after MATLAB released it, and the last
// of them to end unloaded it, holding the loader lock, which hung MATLAB as it exited.)

// Memory of n bytes that the caller is about to fill, an output it makes for a read (as the mex files make
// MATLAB's arrays), asked to be backed by huge pages as the library asks for the outputs it makes itself: on
// Linux, outputs of 32 MiB or more, on their whole huge pages (madvise MADV_HUGEPAGE), where the system gives
// transparent huge pages only to memory that asks for them (enabled "madvise"; unset CPPZARR_MADVISE_HUGEPAGE,
// on Linux 4.6 and later), or with CPPZARR_MADVISE_HUGEPAGE=1, and not with 0. Elsewhere it does nothing.
void adviseOutputHugePages(void* p, const uint64_t n);

// Parse a zarr fill_value string for memset-style fills. Returns 0 for anything
// unparsable or outside int range (e.g. the int64 min/max strings that
// Infinity/-Infinity fill values normalize to), instead of throwing like stoi.
// Note: memset-based fills are only exact for 0 (and -1) on multi-byte dtypes;
// any other nonzero fill repeats its low byte across the element.
int fillValueToInt(const std::string &fillValue);

void swapArrayEndianness(void* array, const size_t elementSize, const size_t numElements);

// The same for n elements of a dtype: each part of a complex number is swapped
void swapDtypeEndianness(void* array, const DtypeInfo &dtype, const size_t n);

// Copy an n0 x n1 x n2 box of elements between two strided layouts (strides in
// elements, element size `bytes` = 1, 2, 4, 8 or 16):
//     dst[i*d0 + j*d1 + k*d2] = src[i*s0 + j*s1 + k*s2]
// Used to convert between F-order (x fastest) and C-order (z fastest) data: i and
// k are processed in small tiles so each tile's source and destination cache lines
// stay in L1, instead of striding through memory one element at a time.
void copyBoxTransposed(const uint64_t bytes, const void* src, void* dst,
                       const uint64_t n0, const uint64_t n1, const uint64_t n2,
                       const uint64_t s0, const uint64_t s1, const uint64_t s2,
                       const uint64_t d0, const uint64_t d1, const uint64_t d2);

// Set n elements of size `bytes` to the element whose bytes are at `elem`.
void fillElements(const uint64_t bytes, void* dst, const uint64_t n, const void* elem);

// Whether the n bytes at p are all zero (stops at the first 256 bytes that are not)
bool allZeroBytes(const void* p, const uint64_t n);

// CRC32C (Castagnoli) checksum, as Zarr v3 uses for shard indexes.
uint32_t crc32c(const uint8_t* data, size_t length);

// The fill_value string as one element of the dtype ("<u2", ">f4", "|b1", "<c8",
// "bfloat16", ...), in the dtype's own byte order: a number, "NaN", "Infinity",
// "-Infinity" or a "0x..." bit pattern (Zarr v3), or for complex numbers a JSON pair
// of those, [real, imaginary]. Writes 1 to 16 bytes; unparsable values give 0.
void fillValueElement(const std::string &fillValue, const std::string &dtype, uint8_t elem[16]);

// True when the fill_value string is a numeric zero ("0", "0.0", ...): chunks of
// zeros can then be left unwritten, since every reader fills a missing chunk with
// zeros. ("NaN", null and nonzero fill values are not.)
bool fillValueIsZero(const std::string &fillValue);

// True when the fill value is an element whose bytes are all zero in the dtype
// (not -0.0, nor a complex number with a nonzero part)
bool fillValueIsZero(const std::string &fillValue, const std::string &dtype);

// Copy an N-dimensional box of elements between two strided layouts (strides in
// elements, element size `bytes` = 1, 2, 4, 8 or 16):
//     dst[sum_d i_d*dstStrides[d]] = src[sum_d i_d*srcStrides[d]],  0 <= i_d < extents[d]
// When both sides are contiguous along the same axis (e.g. F to F) the box is
// copied as contiguous runs; when they differ (F <-> C order) it uses the tiled
// transpose of copyBoxTransposed, one plane at a time. The runs are visited with
// the smallest destination stride innermost, or with spreadWrites the largest
// destination stride innermost (spreads consecutive writes across pages, which
// is faster when the destination is freshly allocated memory).
void copyBoxND(const uint64_t bytes, const void* src, void* dst,
               const std::vector<uint64_t> &extents,
               const std::vector<uint64_t> &srcStrides,
               const std::vector<uint64_t> &dstStrides,
               const bool spreadWrites = false);

// Copy k boxes of the same extents, from k sources of the same strides into k destinations of the same strides
// (strides in elements), a row along axis r of each in turn: for boxes whose destinations interleave (chunks of
// one channel each read into channels-last output, side by side along the channel axis), each row of the
// destination is written whole while it is in the cache, where copied a box at a time every box's pass wrote all
// of the destination's cache lines again
void copyBoxGroup(const uint64_t bytes, const uint8_t* const* srcs, uint8_t* const* dsts, const uint64_t k,
                  const std::vector<uint64_t> &extents, const std::vector<uint64_t> &srcStrides,
                  const std::vector<uint64_t> &dstStrides, const uint64_t r);

// Set every element of an N-dimensional box (extents, strides in elements) of dst
// to the element whose bytes are at `elem`
void fillBoxND(const uint64_t bytes, void* dst,
               const std::vector<uint64_t> &extents,
               const std::vector<uint64_t> &strides,
               const void* elem);

// Set every element of a packed N-dimensional buffer (full extents `full`,
// layout `strides`, F or C order) that lies outside the box [lo, hi) to the
// element whose bytes are at `elem`.
void fillOutsideBoxND(const uint64_t bytes, void* buf,
                      const std::vector<uint64_t> &full,
                      const std::vector<uint64_t> &strides,
                      const std::vector<uint64_t> &lo,
                      const std::vector<uint64_t> &hi,
                      const void* elem);

#endif
