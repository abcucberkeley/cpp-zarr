#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <limits>
#include <atomic>
#include <fstream>
#include <functional>
#include <cstdint>
#include <cstdlib>
#include <omp.h>
#include "parallelreadzarr.h"
#include "blosc2.h"
#include "zarr.h"
#include "helperfunctions.h"
#include "parallelwork.h"
#include "pathutil.h"
#include "zlib.h"
// (cpp-zarr's zlib is zlib-ng built to stand in for zlib, the one copy the library links: see CMakeLists.txt)
#ifndef ZLIBNG_VERSION
#error "cpp-zarr is built against zlib-ng's zlib.h (c-blosc2's bundled zlib-ng), not another zlib's"
#endif
#include "zstd.h"
// (1.6.0 fixes CVE-2026-124851, which the reader's streaming decode of the zstd codec reached)
#if ZSTD_VERSION_NUMBER < 10600
#error "cpp-zarr is built with zstd 1.6.0 or later (CVE-2026-124851)"
#endif
#include <cerrno>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <dirent.h>
#include <mutex>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
// preadv2 (Linux 4.6), which the page-cache probe below uses, where the system headers
// predate it (as the 3.10 headers of manylinux2014, which Python wheels can be built on);
// a kernel without it fails the call, and the probe then has no answer
#ifndef SYS_preadv2
#if defined(__x86_64__)
#define SYS_preadv2 327
#elif defined(__aarch64__)
#define SYS_preadv2 286
#endif
#endif
#endif

#if defined(__GNUC__)
#define CPPZARR_NOINLINE __attribute__((noinline))
#else
#define CPPZARR_NOINLINE
#endif

namespace {
// A shard file a thread keeps open while it reads from it: read at offsets with pread, one
// system call a read (a seek and a read with a stream), and its descriptor can be given
// read-ahead advice; a stream on Windows, which has no pread
class ShardFile {
#ifdef _WIN32
    std::ifstream f;
#else
    int fd = -1;
#endif
    // (the errno of its last open that failed, else 0)
    int openErr = 0;
public:
    ShardFile(){}
    ShardFile(const ShardFile&) = delete;
    ShardFile& operator=(const ShardFile&) = delete;
    ~ShardFile(){ close(); }
    bool open(const std::string &path){
        close();
        errno = 0;
    #ifdef _WIN32
        openPath(f, path, std::ios::binary);
        openErr = f.is_open() ? 0 : errno;
        return f.is_open();
    #else
        fd = openRetrying(path.c_str(), O_RDONLY | O_CLOEXEC);
        openErr = fd >= 0 ? 0 : errno;
        return fd >= 0;
    #endif
    }
    // Why its last open failed (its errno; see missingOnOpen)
    int openError() const { return openErr; }
    void close(){
    #ifdef _WIN32
        if(f.is_open()) f.close();
        f.clear();
    #else
        if(fd >= 0) ::close(fd);
        fd = -1;
    #endif
    }
    // Its size in bytes, or -1
    int64_t size(){
    #ifdef _WIN32
        f.clear();
        f.seekg(0, std::ios::end);
        return f ? (int64_t)f.tellg() : -1;
    #else
        struct stat st;
        return fstat(fd, &st) == 0 ? (int64_t)st.st_size : -1;
    #endif
    }
    // Read n bytes at offset off into buf; false if they could not all be read
    bool readAt(uint64_t off, void* buf, uint64_t n){
    #ifdef _WIN32
        f.clear();
        f.seekg((std::streamoff)off, std::ios::beg);
        f.read(static_cast<char*>(buf), (std::streamsize)n);
        return (bool)f;
    #else
        uint8_t* p = static_cast<uint8_t*>(buf);
        while(n > 0){
            const ssize_t r = pread(fd, p, n, (off_t)off);
            if(r < 0 && errno == EINTR) continue;
            if(r <= 0) return false;
            p += r;
            off += (uint64_t)r;
            n -= (uint64_t)r;
        }
        return true;
    #endif
    }
    // Its descriptor (-1 on Windows)
    int handle() const {
    #ifdef _WIN32
        return -1;
    #else
        return fd;
    #endif
    }
};

#ifdef __linux__
// What reading ahead needs to know of a file system's block device, found once per device:
// whether it is an NVMe drive, or a device-mapper or md device (LVM, RAID) on NVMe drives
// only (its sysfs path, or those of the devices under it, name an NVMe controller); and the
// most one read-ahead call reads, the larger of its largest request and its read-ahead
// (max_sectors_kb and read_ahead_kb, a partition's those of its disk), 0 if not known.
// (128 KB on many NVMe drives: asked in 512 KB steps, such a drive read a quarter.)
struct BlockDevice {
    bool nvme = false;
    uint64_t readAheadMax = 0;
};
struct Devices : Known<std::vector<std::pair<dev_t, BlockDevice>>> {};
Devices &devices = lasting<Devices>();
BlockDevice blockDevice(const dev_t dev){
    {
        std::lock_guard<std::mutex> g(devices.m);
        for(const auto &k : devices.known) if(k.first == dev) return k.second;
    }
    std::function<bool(const std::string&, int)> nvme = [&](const std::string &path, const int depth) -> bool {
        char* real = realpath(path.c_str(), nullptr);
        if(!real) return false;
        const std::string r(real);
        free(real);
        if(r.find("/nvme") != std::string::npos) return true;
        DIR* d = depth < 4 ? opendir((r+"/slaves").c_str()) : nullptr;
        if(!d) return false;
        bool any = false, all = true;
        while(const struct dirent* e = readdir(d)){
            if(e->d_name[0] == '.') continue;
            any = true;
            all = all && nvme("/sys/class/block/"+std::string(e->d_name), depth+1);
        }
        closedir(d);
        return any && all;
    };
    const std::string sys = "/sys/dev/block/"+std::to_string(major(dev))+":"+std::to_string(minor(dev));
    BlockDevice v;
    v.nvme = nvme(sys, 0);
    auto kb = [](const std::string &path) -> uint64_t {
        std::ifstream f(path);
        uint64_t n = 0;
        return (f >> n) ? n : 0;
    };
    char* real = realpath(sys.c_str(), nullptr);
    if(real){
        const std::string r(real);
        free(real);
        for(const std::string &q : {r+"/queue/", r+"/../queue/"}){
            const uint64_t most = std::max(kb(q+"max_sectors_kb"), kb(q+"read_ahead_kb"));
            if(most){
                v.readAheadMax = most << 10;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> g(devices.m);
    devices.known.push_back({dev, v});
    return v;
}
#endif

#ifdef __linux__
struct Systems : Known<std::vector<std::pair<dev_t, bool>>> {};
Systems &systems = lasting<Systems>();
// Whether a file system without a block device (a major number of 0) is reached over the
// network, from its type in /proc/self/mountinfo (looked up once per file system): not tmpfs,
// ramfs and the like, whose files are in memory, nor btrfs and ZFS, whose devices have no
// major number either. (statfs would ask an NFS server, which made small reads up to 65%
// slower.)
bool networkFs(const dev_t dev){
    {
        std::lock_guard<std::mutex> g(systems.m);
        for(const auto &k : systems.known) if(k.first == dev) return k.second;
    }
    bool net = true;
    std::ifstream f("/proc/self/mountinfo");
    const std::string id = std::to_string(major(dev))+":"+std::to_string(minor(dev));
    std::string line;
    while(std::getline(f, line)){
        // (mount ID, parent ID, major:minor, ..., " - " and the file system's type)
        const size_t a = line.find(' '), b = a == std::string::npos ? a : line.find(' ', a+1);
        const size_t c = b == std::string::npos ? b : line.find(' ', b+1);
        if(c == std::string::npos || line.compare(b+1, c-b-1, id) != 0) continue;
        const size_t dash = line.find(" - ");
        if(dash == std::string::npos) continue;
        const size_t t = dash+3, e = line.find(' ', t);
        const std::string type = line.substr(t, e == std::string::npos ? std::string::npos : e-t);
        for(const char* local : {"tmpfs", "ramfs", "devtmpfs", "hugetlbfs", "overlay", "squashfs", "btrfs", "zfs", "proc", "sysfs"}){
            if(type == local) net = false;
        }
        break;
    }
    std::lock_guard<std::mutex> g(systems.m);
    systems.known.push_back({dev, net});
    return net;
}

// The threads in the process's reads now, all calls' (see the main reads' reading ahead)
std::atomic<int64_t> activeReadThreads{0};

// The threads that read files for the process's reads (see IoPool), started when needed. At the end they go with the library
// unless a read is under way, whose files they may be reading
struct ReadPool {
    IoPool io;
    void atEnd(){ io.end([]{ return activeReadThreads.load() > 0; }); }
};
ReadPool &readPool = lasting<ReadPool>();
IoPool& ioPool(){
    // (a child made by fork() has none of the parent's threads: it gets a pool of its own in the place of the parent's,
    // whose lock a thread may have held at the fork)
    return readPool.io;
}

// The most threads the process's reads may have at once for them to read ahead
// (CPPZARR_READ_AHEAD_THREADS, 64: see the main reads)
int64_t readAheadThreads(){
    const int64_t most = foundOnce([](){
        const char* e = std::getenv("CPPZARR_READ_AHEAD_THREADS");
        return (int64_t)(e && *e ? std::max(0, std::atoi(e)) : 64);
    });
    return most;
}

// Whether the process's reads have few enough threads now to read ahead
bool fewReadThreads(){
    return activeReadThreads.load(std::memory_order_relaxed) <= readAheadThreads();
}

struct Folders : Known<std::map<std::string, bool>> {};
Folders &folders = lasting<Folders>();
// Whether the array in folder is on network storage (found once per folder: a stat of it can
// ask an NFS server)
bool arrayOnNetwork(const std::string &folder){
    {
        std::lock_guard<std::mutex> g(folders.m);
        const auto f = folders.known.find(folder);
        if(f != folders.known.end()) return f->second;
    }
    struct stat st;
    const bool net = stat(folder.c_str(), &st) == 0 && major(st.st_dev) == 0 && networkFs(st.st_dev);
    std::lock_guard<std::mutex> g(folders.m);
    folders.known[folder] = net;
    return net;
}

// Descriptors the read pool holds open for the threads that read their files themselves (runs it
// only opens, see readFilesAhead), across the process's reads
std::atomic<int64_t> parkedFds{0};
// The most it may hold: a quarter of the process's limit on open files (the soft RLIMIT_NOFILE, read
// again for every run), and at most 1024. Past it the pool leaves a file to its thread, which opens
// it when it comes to it. (Each run held a descriptor for each of its files, up to 16, until its
// thread came to them, so that 36-64 one-thread reads at once could run out of descriptors under the
// usual limit of 1024.)
int64_t parkedFdsCap(){
    struct rlimit rl;
    if(getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) return 1024;
    return std::min<int64_t>(1024, (int64_t)(rl.rlim_cur/4));
}

// A file descriptor, closed with it (parked: one the pool holds for a thread, counted in parkedFds)
struct FdCloser {
    int fd;
    bool parked = false;
    explicit FdCloser(const int f) : fd(f) {}
    FdCloser(const FdCloser&) = delete;
    FdCloser& operator=(const FdCloser&) = delete;
    ~FdCloser(){
        if(fd >= 0) ::close(fd);
        if(parked) parkedFds.fetch_sub(1, std::memory_order_relaxed);
    }
};

// Read n bytes at offset off into buf; false if they could not all be read
bool readFully(const int fd, void* buf, uint64_t n, uint64_t off){
    uint8_t* p = static_cast<uint8_t*>(buf);
    while(n > 0){
        const ssize_t r = pread(fd, p, n, (off_t)off);
        if(r < 0 && errno == EINTR) continue;
        if(r <= 0) return false;
        p += r;
        off += (uint64_t)r;
        n -= (uint64_t)r;
    }
    return true;
}

// The calling thread's voluntary context switches so far: a read that waited for its data (from a
// server or a disk) made some, a read the page cache served made none
long threadWaits(){
    struct rusage ru;
    return getrusage(RUSAGE_THREAD, &ru) == 0 ? (long)ru.ru_nvcsw : 0;
}

// The most threads the process's reads had at once lately (in the last 50 ms), noted as calls start
// (see the main reads' reading ahead): the threads of many one-thread calls at once (a pool of
// threads, read_zarr_batch) are often between calls (Python's wait for its lock to start the next),
// so that the count of the moment was often less than they keep busy
inline uint64_t nowNs(){
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
const uint64_t recentWindowNs = 50000000;
std::atomic<int64_t> recentReadThreads{0};
std::atomic<uint64_t> recentReadAt{0};
inline void noteReadThreads(const int64_t now){
    const uint64_t t = nowNs();
    if(now >= recentReadThreads.load(std::memory_order_relaxed) || t-recentReadAt.load(std::memory_order_relaxed) > recentWindowNs){
        recentReadThreads.store(now, std::memory_order_relaxed);
        recentReadAt.store(t, std::memory_order_relaxed);
    }
}
inline int64_t recentReads(){
    const int64_t now = activeReadThreads.load(std::memory_order_relaxed);
    if(nowNs()-recentReadAt.load(std::memory_order_relaxed) > recentWindowNs) return now;
    return std::max(now, recentReadThreads.load(std::memory_order_relaxed));
}

// When the read pool last ran out of descriptors (an open of the pool's, or of a thread whose files the
// pool reads, failed with EMFILE or ENFILE; nowNs), and whether that was less than a second ago: then the
// pool opens no files and new calls take the reads without it, so that a process near its limit on open
// files reads as without the pool (whose opens took the descriptors its threads' own opens then lacked:
// one-thread reads of arrays of chunk files from NFS storage, with 4 to 16 descriptors to spare, failed
// every time, where 1.7.3's read right)
std::atomic<uint64_t> fdsShortAt{0};
inline bool fdsShort(){
    const uint64_t t = fdsShortAt.load(std::memory_order_relaxed);
    return t != 0 && nowNs()-t < 1000000000ull;
}

// A child process made by fork() has none of the parent's other threads, so none of their reads, nor
// the descriptors the pool held for them (their scratches, in use at the fork, are never given back
// there): its counts of them start at 0. (A read in progress at the fork was on another thread: the
// library itself never forks.)
struct ReadCountsAcrossFork {
    ReadCountsAcrossFork(){
        pthread_atfork(nullptr, nullptr, []{
            activeReadThreads.store(0, std::memory_order_relaxed);
            recentReadThreads.store(0, std::memory_order_relaxed);
            recentReadAt.store(0, std::memory_order_relaxed);
            parkedFds.store(0, std::memory_order_relaxed);
            fdsShortAt.store(0, std::memory_order_relaxed);
        });
    }
} readCountsAcrossFork;
#endif

// A run of a reader thread's chunk files read ahead by the read pool (see readFilesAhead): the
// items [first, first+count) of the call's work (up to 16), each one's indices, name and file, and
// its bytes, read whole into a buffer of its own (len -1: a file that was never written), whether
// its reading has started (by the pool, or by the thread when it got to the item first), the reads
// of it still to end and whether they all went well; and every read of the run, which must have
// ended before the run is used again. The vectors do not change while the run's reads are in flight.
struct FileRun {
    static const int most = 16;
    int64_t first = 0, count = 0;
    std::atomic<bool> taken[most];
    std::vector<std::vector<uint64_t>> cav;
    std::vector<const std::string*> name;
    std::vector<std::string> path;
    std::vector<std::unique_ptr<uint8_t[]>> buf;
    // (each buffer's size, the most bytes read into it since it was made, and whether bytes were read
    // into it since it was last given back lazily: see freeBigLazily)
    std::vector<uint64_t> cap, filled;
    std::vector<uint8_t> written;
    std::vector<int64_t> len;
    std::atomic<int> left[most];
    std::atomic<bool> good[most];
    // Whether a read of item k waited for its data; and a run whose files the pool only opens, each
    // one's descriptor, for the thread to read it itself (see readFilesAhead)
    std::atomic<bool> waited[most];
    // (the errno of item k's open, where it failed for another reason than the file's not being there;
    // and whether the pool could not open it for want of descriptors, so that the thread opens it)
    std::atomic<int> openErr[most];
    std::atomic<bool> again[most];
    bool openOnly = false;
#ifdef __linux__
    std::vector<std::shared_ptr<FdCloser>> fds;
#endif
    std::mutex m;
    std::condition_variable cv;
    Pending pend;
    FileRun(){
        for(int k = 0; k < most; k++){
            taken[k].store(false, std::memory_order_relaxed);
            left[k].store(0, std::memory_order_relaxed);
            good[k].store(true, std::memory_order_relaxed);
            waited[k].store(false, std::memory_order_relaxed);
            openErr[k].store(0, std::memory_order_relaxed);
            again[k].store(false, std::memory_order_relaxed);
        }
    }
    // Whether the caller is the first to start item k's reading (and so reads it)
    bool take(const int64_t k){
        bool was = false;
        return taken[k].compare_exchange_strong(was, true, std::memory_order_acq_rel);
    }
    FileRun(const FileRun&) = delete;
    FileRun& operator=(const FileRun&) = delete;
    // A read of item k ended (a read of the pool: the thread may be waiting for it)
    void ended(const int64_t k, const bool ok){
        if(!ok) good[k].store(false, std::memory_order_relaxed);
        bool last;
        {
            std::lock_guard<std::mutex> g(m);
            last = left[k].fetch_sub(1, std::memory_order_acq_rel) == 1;
        }
        if(last) cv.notify_one();
    }
    // Wait until item k's reads have ended
    void await(const int64_t k){
        if(left[k].load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&]{ return left[k].load(std::memory_order_acquire) == 0; });
    }
    // Item k's place, made first if the run has none for it yet
    void make(const int64_t k){
        if((int64_t)cav.size() <= k){
            cav.emplace_back();
            name.push_back(nullptr);
            path.emplace_back();
            len.push_back(-1);
#ifdef __linux__
            fds.emplace_back();
#endif
        }
        if((int64_t)buf.size() <= k){
            buf.emplace_back();
            cap.push_back(0);
            filled.push_back(0);
            written.push_back(0);
        }
    }
    // Room for at least n bytes of item k, made if it has less
    void reserve(const int64_t k, const uint64_t n){
        if(cap[k] < n || !buf[k]){
            buf[k].reset();
            buf[k].reset(new uint8_t[std::max<uint64_t>(n, 1)]);
            cap[k] = std::max<uint64_t>(n, 1);
            filled[k] = 0;
        }
    }
    // Room for item k's n bytes, which are read into it
    uint8_t* room(const int64_t k, const uint64_t n){
        reserve(k, n);
        filled[k] = std::max(filled[k], n);
        written[k] = 1;
        return buf[k].get();
    }
    // The bytes of its buffers over least kept between calls, as counted (see ReadScratch)
    uint64_t bigBytes(const uint64_t least) const {
        uint64_t b = 0;
        for(size_t k = 0; k < buf.size(); k++) if(cap[k] > least) b += std::min(cap[k], filled[k]+(2 << 20));
        return b;
    }
    // Its buffers over least, kept, given back lazily while idle (see freeLazily): those read into since
    // they were last given back (the others are still free to take: given back again in every call, each
    // a madvise that interrupts every CPU the process's threads run on, they made reads of small regions of
    // shards from NFS with 4 and 12 threads about 0.1 ms longer, 1.1-1.3 times as long, in processes that had
    // read arrays of chunk files of 1 MB with up to 8 threads before)
    void freeBigLazily(const uint64_t least){
        for(size_t k = 0; k < buf.size(); k++){
            if(cap[k] > least && written[k]){
                freeLazily(buf[k].get(), filled[k]);
                written[k] = 0;
            }
        }
    }
    // Its buffers over least freed
    void dropBig(const uint64_t least){
        for(size_t k = 0; k < buf.size(); k++){
            if(cap[k] > least){
                buf[k].reset();
                cap[k] = filled[k] = 0;
                written[k] = 0;
            }
        }
    }
};

// blosc2 (2.23.1) picks its shuffle functions at their first use without synchronization: it stores four pointers,
// then a plain flag. On ARM another thread can see the flag before the pointers, and the first read of a process,
// with several threads, could call a null one. So the first use is here, by the one thread that loads the library.
const bool blosc2ShuffleReady = [](){
    const uint8_t from[4] = {0, 0, 0, 0};
    uint8_t to[4];
    return blosc2_unshuffle(2, (int32_t)sizeof(from), from, to) == (int32_t)sizeof(from);
}();

// blosc2 (2.23.1) carries state in a decoding context from a chunk with its own 32-byte header (both shuffle bits
// set) to the chunks after it, whose 16-byte headers do not set it again: that the chunk was special (all zeros, one
// repeated value: parts of the next chunks read as those), the filters' settings (the next shuffled chunks, whole ones
// too, came out unshuffled by another item size) and the dictionary. A chunk with one flipped bit can have such a
// header. So a context that decodes one chunk after another (the readers', which lie in a pool of the process and
// serve any thread, and blosc2's global one) is given chunks with the 16-byte header only (all that c-blosc writes),
// and each other chunk a context of its own.
inline bool bloscExtended(const uint8_t* src, const int64_t len){
    return len >= BLOSC_MIN_HEADER_LENGTH && (src[BLOSC2_CHUNK_FLAGS] & 0x5) == 0x5;
}
// The delta filter's blocks need the chunk's first: such a chunk is decoded whole, by one thread
inline bool bloscDelta(const uint8_t* src, const int64_t len){
    if(!bloscExtended(src, len)) return len >= BLOSC_MIN_HEADER_LENGTH && (src[BLOSC2_CHUNK_FLAGS] & BLOSC_DODELTA) != 0;
    return len >= BLOSC_EXTENDED_HEADER_LENGTH &&
           memchr(src+BLOSC2_CHUNK_FILTER_CODES, BLOSC_DELTA, BLOSC2_MAX_FILTERS) != nullptr;
}
// blosc2's special chunk without values: it decodes to nothing, and blosc2 says it made a whole chunk
inline bool bloscUnset(const uint8_t* src, const int64_t len){
    return bloscExtended(src, len) && len >= BLOSC_EXTENDED_HEADER_LENGTH &&
           ((src[BLOSC2_CHUNK_BLOSC2_FLAGS] >> 4) & BLOSC2_SPECIAL_MASK) == BLOSC2_SPECIAL_UNINIT;
}
// A chunk that blosc2 must not be given: an error as those it reports. First, one whose header does not fit its len
// stored bytes in a way that blosc2 (2.23.1) does not look for, so that it would read outside them: a decoded size
// below zero (the number of blocks is then below zero too, and the size of a dictionary, after 4 bytes for each
// block, is read from before the chunk); more stored bytes than there are, in a chunk marked as left on disk (its one
// repeated value is read from after the chunk's end); and a table of blocks, 4 bytes each, longer than the chunk
// (blosc2 counts its bytes in 32 bits, too few from 2^29 blocks on). No writer makes such a chunk: a sound one holds
// the bytes and the table that its header says. Second, one of a codec other than blosc's own five. blosc2 has some
// more, which it knows once a read without contexts has set it up: one copies from places that the chunk gives,
// without a check, others are loaded from other packages by running Python, which a file must not bring about, and
// the rest need more than a chunk. (With contexts alone, such chunks always were an error.)
inline bool bloscMisfit(const uint8_t* src, const int64_t len){
    int32_t nbytes = 0, cbytes = 0, blocksize = 0;
    if(len < BLOSC_MIN_HEADER_LENGTH || blosc2_cbuffer_sizes(src, &nbytes, &cbytes, &blocksize) < 0) return false;
    if(nbytes < 0 || cbytes > len) return true;
    // (chunks without a table: stored as they are, and special ones)
    const bool extended = bloscExtended(src, len);
    if((src[BLOSC2_CHUNK_FLAGS] & BLOSC_MEMCPYED) || (extended && (len < BLOSC_EXTENDED_HEADER_LENGTH ||
       ((src[BLOSC2_CHUNK_BLOSC2_FLAGS] >> 4) & BLOSC2_SPECIAL_MASK) != 0))) return false;
    if((src[BLOSC2_CHUNK_FLAGS] >> 5) == BLOSC_UDCODEC_FORMAT) return true;
    const int64_t nBlocks = ((int64_t)nbytes+blocksize-1)/blocksize;
    return (extended ? BLOSC_EXTENDED_HEADER_LENGTH : BLOSC_MIN_HEADER_LENGTH)+4*nBlocks > len;
}
const char* const bloscUnsetWhy = "holds no values (a blosc2 chunk marked as not initialized)";

// A reader thread's buffers and decoders, kept in a pool between calls (see
// ScratchPool). Buffers over 1 MB (and the decoder used with them) are not kept, but for the
// read-ahead's (see shrink).
struct ReadScratch {
    std::unique_ptr<uint8_t[]> stored, decoded;
    uint64_t storedCap = 0, decodedCap = 0;
    std::vector<uint64_t> shardIndex;
    // The blocks of a blosc chunk to leave out when decoding part of it, and a part of a
    // chunk decoded on its own (up to 1 MB)
    std::unique_ptr<bool[]> skip;
    uint64_t skipCap = 0;
    std::unique_ptr<uint8_t[]> part;
    uint64_t partCap = 0;
    // The largest blocks dctx has decoded parts of chunks in (its buffers grow with them)
    uint64_t largestBlock = 0;
    // A one-thread blosc decoder and a zstd decoder
    blosc2_context* dctx = nullptr;
    ZSTD_DCtx* zctx = nullptr;
    // The run of chunk files being decoded and the one after it, read ahead
    FileRun ahead[2];
    // The buffer the thread reads the files of a run into when it reads them itself, one after another
    // (and whether it was read into since it was last given back lazily: see shrink); and whether the
    // thread's last run's files all came from the page cache (none of their reads waited for its data,
    // see readFilesAhead)
    std::unique_ptr<uint8_t[]> own;
    uint64_t ownCap = 0, ownFilled = 0;
    bool ownWritten = false, warm = false;
    // (the bytes of the runs' buffers over 1 MB counted as kept: see keepBuffers)
    uint64_t kept = 0;
    ReadScratch(){}
    ReadScratch(const ReadScratch&) = delete;
    ReadScratch& operator=(const ReadScratch&) = delete;
    ~ReadScratch(){
        unkeepBuffers(kept, true);
        if(dctx) blosc2_free_ctx(dctx);
        if(zctx) ZSTD_freeDCtx(zctx);
    }
    // The runs' buffers over 1 MB freed, and no longer counted as kept
    void dropBigRuns(){
        unkeepBuffers(kept, true);
        for(FileRun &r : ahead) r.dropBig(1 << 20);
        if(ownCap > (1 << 20)){
            own.reset();
            ownCap = ownFilled = 0;
        }
    }
    // Room for a file of n bytes the thread reads itself; when it has to grow it takes least at once
    uint8_t* ownBuffer(const uint64_t n, const uint64_t least){
        if(ownCap < n || !own){
            const uint64_t cap = std::max<uint64_t>(std::max(n, least), 1);
            own.reset();
            own.reset(new uint8_t[cap]);
            ownCap = cap;
            ownFilled = 0;
        }
        ownFilled = std::max(ownFilled, n);
        ownWritten = true;
        return own.get();
    }
    // Room for at least n bytes; when it has to grow it takes least at once (as much as
    // any chunk of the array can need): a buffer that grows from call to call is mapped
    // and unmapped again each time, which stalls every thread of the process
    // (While a buffer is made anew there is none, and no room: should the new one not be had (no memory),
    // the room the old one had must not be taken for a buffer by the thread's next read, which gets this
    // ReadScratch again: that read wrote a chunk's stored bytes through a null pointer.)
    uint8_t* storedBuffer(const uint64_t n, const uint64_t least){
        if(storedCap < n){
            const uint64_t cap = std::max(n, least);
            stored.reset();
            storedCap = 0;
            stored.reset(new uint8_t[cap]);
            storedCap = cap;
        }
        return stored.get();
    }
    uint8_t* decodedBuffer(const uint64_t n){
        if(decodedCap < n){
            decoded.reset();
            decodedCap = 0;
            decoded.reset(new uint8_t[n]);
            decodedCap = n;
        }
        return decoded.get();
    }
    uint8_t* partBuffer(const uint64_t n){
        if(partCap < n){
            part.reset();
            partCap = 0;
            part.reset(new uint8_t[n]);
            partCap = n;
        }
        return part.get();
    }
    // A group's chunks (chunks copied together: see the main reads): room for at least n bytes in
    // buffer slot (3 a chunk: its stored bytes, its bytes decoded, a part of it decoded on its own);
    // when it has to grow it takes least at once
    std::vector<std::unique_ptr<uint8_t[]>> group;
    std::vector<uint64_t> groupCap;
    uint8_t* groupBuffer(const size_t slot, const uint64_t n, const uint64_t least){
        if(group.size() <= slot){
            group.resize(slot+1);
            groupCap.resize(slot+1, 0);
        }
        if(groupCap[slot] < n || !group[slot]){
            const uint64_t cap = std::max<uint64_t>(std::max(n, least), 1);
            group[slot].reset();
            group[slot].reset(new uint8_t[cap]);
            groupCap[slot] = cap;
        }
        return group[slot].get();
    }
    void shrink(){
        const uint64_t keep = 1 << 20;
        if(storedCap > keep){
            stored.reset();
            storedCap = 0;
        }
        // (blosc's buffers grow with the blocks of the chunks it decodes)
        if(decodedCap > keep || largestBlock > keep/4){
            decoded.reset();
            decodedCap = 0;
            if(dctx) blosc2_free_ctx(dctx);
            dctx = nullptr;
        }
        largestBlock = 0;
        for(size_t i = 0; i < group.size(); i++){
            if(groupCap[i] > keep){
                group[i].reset();
                groupCap[i] = 0;
            }
        }
        if(shardIndex.capacity()*sizeof(uint64_t) > keep) std::vector<uint64_t>().swap(shardIndex);
        // Chunk files read ahead: buffers of up to 1 MB, as many as a run has files, and bigger
        // ones while all kept buffers stay within keptBufferCap() (writes' first: see
        // WriteScratch), each counted as the bytes read into it and 2 MiB more (a huge page the
        // last of them may be in): they are as big as a chunk file can be (see readFilesAhead),
        // so that once kept they need not grow. Made new every call, they were mapped and their
        // pages faulted in again every call: warm reads of 27-36 chunk files of 256^3 a call with
        // 4 threads from NFS took 1.02-1.04 times as long as when the read pool's threads made
        // them (and kept them, in their malloc arenas).
        uint64_t mine = ownCap > keep ? std::min(ownCap, ownFilled+(2 << 20)) : 0;
        for(FileRun &r : ahead){
#ifdef __linux__
            for(auto &f : r.fds) f.reset();
#endif
            if(r.buf.size() > (size_t)FileRun::most){
                r.buf.resize(FileRun::most);
                r.cap.resize(FileRun::most);
                r.filled.resize(FileRun::most);
                r.written.resize(FileRun::most);
            }
            mine += r.bigBytes(keep);
        }
        if(!keepBuffers(kept, mine, true)) dropBigRuns();
        else{
            for(FileRun &r : ahead) r.freeBigLazily(keep);
            if(ownCap > keep && ownWritten){
                freeLazily(own.get(), ownFilled);
                ownWritten = false;
            }
        }
    }
};
Room<ScratchPool<ReadScratch>> readScratchRoom;
ScratchPool<ReadScratch> &readScratchPool = *new (readScratchRoom.bytes) ScratchPool<ReadScratch>();
const AtEnd<ScratchPool<ReadScratch>> readScratchEnd(readScratchPool);
// (ends a child's thread for parallel regions with the library: see ForkSafety)
const AtEnd<ForkSafety> forkSafetyEnd(ForkSafety::get());

#ifdef __linux__
// Outputs of 4 MiB up to 32 MiB that the library makes for a caller that gives them back to it (Python's
// arrays: see parallelReadZarrWriteWrapper's owned and freeReadOutput) are mappings of the library's own,
// not memory of the C library's malloc. Made with calloc on the threads of a batch (one output a read,
// 16 MiB each), they came from each thread's malloc arena, which hands freed memory out again, cleared by
// calloc, where it does not give it back to the system. Once the read pool had read chunk files in the
// process, batches of 64 such outputs of a sharded array took 1.04-1.13 times as long as 1.7.3's on 24-
// and 48-core nodes: most of the outputs' memory stayed with the arenas (a batch's outputs were freed in
// about 1 ms instead of 5-10), about a third of its pages lay on another NUMA node than the thread that
// wrote them next (a tenth with 1.7.3; one node, where the readers changed nodes during the batches of
// chunk files), and all of it was cleared before the read wrote it, where a new page is cleared by the
// system as the read first touches it (that this costs too is inferred: on that node, batches into new
// pages took 0.24 s less CPU time than into kept pages of the readers' node with 6 readers a socket, and
// 0.09 s less with 12, where they were the slower ones). From mappings of the library's own, given back to
// the system with the array, the same batches took 0.92-0.96 times as long as 1.7.3's on 24-core nodes
// (0.99-1.03 after batches of every kind) and 0.95-0.98 on 48-core nodes; and batches of 128 MiB outputs
// after them (malloc's either way), which took 1.05-1.14 times as long with the arenas' memory kept (on
// three 48-core nodes; on two of them those outputs were then freed in 9-19 ms instead of 1.5), 0.97-1.03
// times.
// A mapping holds one output, in whole huge pages (so that an output's huge pages are its own, and what is
// done to its pages touches no other memory), and is not filled before the read, which sets every element
// (those of missing chunks to the fill value: fillMissing; but in a mapping known to be all zero, with a
// zero fill value, missing chunks are left as they are, as in calloc's memory, whose pages the read of a
// sparse array then never touches: with them filled, batches of 16 MiB outputs of arrays with most chunks
// missing took 1.03-1.34 times as long as 1.7.3's, and 0.73-1.06 times left). Given back, a mapping is
// kept for the next output of its size, with or without its pages (CPPZARR_OUTPUTS):
// - without them ("drop"): they go back to the system at once (MADV_DONTNEED), and the next output in the
//   mapping starts as new zero pages of the NUMA node of the thread that first writes them, with no mmap
//   or munmap call once the process has mappings of that size (with a mapping made and unmapped for every
//   output, batches of 64 one-thread reads with 48 threads took 1.02-1.11 times as long as 1.7.3's; from
//   mappings kept for the next output, 0.95-0.98 times).
// - with them ("keep"): counted among the buffers kept between calls and kept while those stay within
//   their cap (CPPZARR_KEEP_MB; release_buffers() frees them), and given back to the system lazily
//   (MADV_FREE: the system takes them when it or the job's memory limit needs the memory; for 64 outputs
//   of 16 MiB in 4 KB pages that took 13-22 ms, about as long as the C library's frees of them took;
//   CPPZARR_OUTPUT_KEEP=hard: not given back at all, 0.05 ms). A thread takes one that a thread of its own
//   NUMA node took last (in a read of one thread, the one that filled it), and writes memory of its node
//   again with no page faults; one of another node is taken only when there is no other, its pages given
//   back first.
// - by the size of its pages ("auto", the default): without them where they are huge pages, with them
//   where they are 4 KB pages (the system gives no huge pages, to this process or at all, or had none
//   free when the output was written). Giving back 4 KB pages takes long (67-80 ms for 64 outputs of 16
//   MiB, on the thread that frees them, against 2-3 ms in huge pages), and so does getting them again:
//   without huge pages, such batches and their freeing took 1.01-1.20 times as long as 1.7.3's with the
//   pages given back, and 0.63-0.90 times with them kept (12 and 24 threads, 24-core nodes). In huge pages
//   it is the other way round: batches into new pages took 0.93-0.97 times as long as 1.7.3's, into kept
//   ones 0.98-1.05 times in the same jobs (and batches of bigger outputs after them were slower with
//   memory kept: see above). A mapping's pages are taken for 4 KB pages when a read of one thread into it,
//   taken without pages, faulted in half of them or more one by one (the thread's page faults; a read of
//   more threads shares its faults with their other memory), or when giving them back took 13 us a MiB or
//   more (about 2.5 for huge pages and 65 for 4 KB pages, as measured). On a node short of free 2 MB
//   blocks the page faults found 4 KB pages in 30-39 of a batch's 64 mappings at their first use, and the
//   time in 2 of 192 more. One kept for that is unmapped at its 16th such use, so that a mapping the
//   system could give huge pages again is not kept for good; on such a node that use and the next, in a
//   new mapping whose pages are given back lazily for the first time, each took a slow free (42-54 ms for
//   a batch instead of about 20).
// - "malloc": no mappings: outputs as before, from malloc.
// Outputs of 32 MiB or more stay malloc's (which maps and unmaps each): in mappings of the library's own,
// which start on a huge page, whole reads of 128 MiB arrays of 64^3 chunks took 1.08-1.12 times as long as
// 1.7.3's with 12 and 24 threads on 24-core nodes (not without huge pages, and not on 48-core nodes; why
// is not established), and 0.96-1.00 times from malloc. And the first outputs of a size stay malloc's
// until one of them has been freed (CPPZARR_OUTPUT_MALLOC_FIRST=0: not): glibc's malloc raises its
// thresholds for mapping and for trimming memory to the size of the largest mapped block freed and twice
// that, as it did for every output of every release so far. With no output passing through malloc they
// stayed low, and batches of 512 outputs of 512 KB of a sharded array after bigger ones took 1.03-1.06
// times as long as before (as long as before with the thresholds set where a freed 16 MiB output leaves
// them, by a tunable, on one node); with the first outputs malloc's, 0.95-1.03 times.
// The address space of the mappings. A mapping not in use costs no memory once its pages are given back,
// but it stays mapped, and only the library can use it again, where memory that malloc keeps goes to any
// later allocation. So:
// - Where address space the process does not use counts against it, there are no mappings, and outputs
//   are malloc's as before (outputsSpaceCounted: an address-space limit, RLIMIT_AS, or strict overcommit
//   accounting, vm.overcommit_memory 2, where a writable private mapping is charged in full when it is
//   mapped and giving its pages back does not take the charge off). No bound above zero would do there:
//   the library does not see another allocator fail, a mapping in use takes a huge page more than its
//   output (6 MiB for one of 4 MiB), and with a mapping made and unmapped for every output the batches
//   took about as long as with malloc's (see "drop" above). With 19.5 GiB of idle mappings left after
//   3,000 outputs of 4 MiB and 600 of 16 MiB were freed, an allocation of 6 GiB failed under a limit
//   8 GiB above what the process had started with, where it succeeded with malloc's outputs. A limit set
//   later is seen at the next read of such an output and at the next output given back, which unmap
//   what is idle. CPPZARR_OUTPUTS said ("auto", "drop", "keep") asks for mappings there too.
// - Elsewhere the mappings not in use are held to 8 GiB of address space, each counted whole, with its
//   extra huge page (mostIdleBytes): the batches measured leave at most 128 mappings of 16 MiB (2,304
//   MiB) and 512 of 4 MiB (3,072 MiB), so that 8 GiB holds both sizes at once and a third, with no mmap
//   or munmap call inside the batches; past it the oldest are unmapped. (There are never more idle than
//   the process had in use at once.)
// - When no memory can be mapped for an output, the idle mappings are unmapped and it is tried once more
//   (for a mapping, and then for malloc's memory).
// And a mapping is taken as all zero after its pages were given back only where MADV_DONTNEED is seen to
// do that (dropsToZero, tried once on two pages: an emulator may accept the call and do nothing). Where
// it does not, a mapping is never kept without its pages (it is unmapped instead), so that only a new one
// is taken as zero. (CPPZARR_OUTPUT_DONTNEED=0 has the library take it so, for tests.)
// The kept pages share the cap of the buffers kept between calls with the read pool's (see ReadScratch),
// first come, first kept, each mapping counted whole whether its read touched all of it or not: 64
// outputs of 16 MiB are the whole default cap. Left so: a share set aside for either taxes the other
// where it runs alone (with a quarter of the cap set aside, 16 of 64 outputs given back and faulted in
// again every batch), and kept outputs are what made such batches, with their freeing, take 0.81-0.98
// times as long as with malloc's in 4 KB pages; and in 4 KB pages, 4-thread reads of chunk files of
// 256^3 after such batches had filled the cap took 0.97 times as long as with malloc's outputs (and as
// long as before the batches), with the outputs holding the cap.
// (CPPZARR_OUTPUTS, read once: "auto", unset or any other value; "drop"; "keep", or "lazy"; "malloc", or "0")
enum { outputsMalloc = 0, outputsDrop = 1, outputsKeep = 2, outputsAuto = 3 };
int outputsMode(){
    const int mode = foundOnce([](){
        const char* e = std::getenv("CPPZARR_OUTPUTS");
        if(!e || !*e) return (int)outputsAuto;
        if(!std::strcmp(e, "malloc") || !std::strcmp(e, "0")) return (int)outputsMalloc;
        if(!std::strcmp(e, "drop")) return (int)outputsDrop;
        if(!std::strcmp(e, "keep") || !std::strcmp(e, "lazy")) return (int)outputsKeep;
        return (int)outputsAuto;
    });
    return mode;
}
// (whether CPPZARR_OUTPUTS itself asks for mappings: said, not left unset)
bool outputsAsked(){
    const bool asked = foundOnce([](){
        const char* e = std::getenv("CPPZARR_OUTPUTS");
        return e && (!std::strcmp(e, "auto") || !std::strcmp(e, "drop") || !std::strcmp(e, "keep") || !std::strcmp(e, "lazy"));
    });
    return asked;
}
// Whether address space the process maps but does not use counts against it (see above): strict
// overcommit accounting, read once, or an address-space limit, asked every time (a process may set one
// late; one call)
bool outputsSpaceCounted(){
    const bool strict = foundOnce([](){
        int mode = 0;
        if(FILE* f = std::fopen("/proc/sys/vm/overcommit_memory", "r")){
            if(std::fscanf(f, "%d", &mode) != 1) mode = 0;
            std::fclose(f);
        }
        return mode == 2;
    });
    if(strict) return true;
    struct rlimit r;
    return getrlimit(RLIMIT_AS, &r) == 0 && r.rlim_cur != RLIM_INFINITY;
}
// (CPPZARR_OUTPUT_KEEP=hard: pages kept are not given back lazily)
bool outputsKeepHard(){
    const bool hard = foundOnce([](){
        const char* e = std::getenv("CPPZARR_OUTPUT_KEEP");
        return e && !std::strcmp(e, "hard");
    });
    return hard;
}
// (CPPZARR_OUTPUT_MIN_MB: the least size of an output that gets a mapping, 4 MiB unless set to a number; at
// least 2, and at most 64, which is none: outputs of 32 MiB or more get no mapping)
uint64_t outputsLeast(){
    const uint64_t least = foundOnce([](){
        double mb = 4.0;
        const char* e = std::getenv("CPPZARR_OUTPUT_MIN_MB");
        if(e && *e){
            char* end = nullptr;
            const double v = std::strtod(e, &end);
            // (not a number, or NaN: as unset)
            if(end != e && v == v) mb = v;
        }
        mb = std::min(std::max(mb, 2.0), 64.0);
        return (uint64_t)(mb*(1 << 20));
    });
    return least;
}
const uint64_t outputBig = uint64_t(32) << 20;
// Whether the first outputs of a size are malloc's until one has been freed (see above; glibc only), and
// the size of the largest such output freed so far
bool outputsMallocFirst(){
#ifdef __GLIBC__
    const bool first = foundOnce([](){
        const char* e = std::getenv("CPPZARR_OUTPUT_MALLOC_FIRST");
        return !(e && *e) || std::atoi(e) != 0;
    });
    return first;
#else
    return false;
#endif
}
std::atomic<uint64_t> mallocShown{0};
// CPPZARR_OUTPUT_HUGE (-1: unset): 1 takes huge pages as possible for the mappings whatever the system
// says (the page faults then tell, see judge), 0 as not, and has the mappings made without them
// (MADV_NOHUGEPAGE): for tests, and to try outputs in 4 KB pages where the system has huge ones
int outputsHugeSetting(){
    const int setting = foundOnce([](){
        const char* e = std::getenv("CPPZARR_OUTPUT_HUGE");
        return e && *e ? (std::atoi(e) != 0 ? 1 : 0) : -1;
    });
    return setting;
}
// Whether the system gives transparent huge pages to memory that does not ask for them, and to this
// process (enabled "always", and not turned off for the process: PR_GET_THP_DISABLE, 42): the library's
// mappings do not ask (adviseHugePages asks for outputs of 32 MiB or more, which are malloc's)
bool outputsHugePossible(){
    const bool possible = foundOnce([](){
        if(outputsHugeSetting() >= 0) return outputsHugeSetting() == 1;
        char mode[128] = {0};
        FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
        if(!f) return false;
        const bool got = std::fgets(mode, sizeof(mode), f) != nullptr;
        std::fclose(f);
        if(!got || !std::strstr(mode, "[always]")) return false;
        return prctl(42 /* PR_GET_THP_DISABLE */, 0, 0, 0, 0) == 0;
    });
    return possible;
}
// Whether a mapping's page size is also told from its reads' page faults and the time giving its pages
// back takes (see judge and give; CPPZARR_OUTPUT_JUDGE=0: only from what the system says it gives)
bool outputsJudged(){
    const bool judged = foundOnce([](){
        const char* e = std::getenv("CPPZARR_OUTPUT_JUDGE");
        return !(e && *e) || std::atoi(e) != 0;
    });
    return judged;
}
// The minor page faults so far of the calling thread (-1: not known)
long outputFaults(){
    struct rusage ru;
    return getrusage(RUSAGE_THREAD, &ru) == 0 ? (long)ru.ru_minflt : -1;
}
class OutputMaps {
public:
    // A mapping (base, total bytes) and the part of it an output is made in (data, n bytes: whole huge
    // pages); the NUMA node of the thread that took it last (-1: not known); while it is not in use,
    // whether it may still hold the pages of its last use; as take gives it out, whether every byte of it
    // is zero (new, or without the pages of its last use); whether its pages are taken for 4 KB pages
    // (see judge), and how often it was kept for that since it was mapped. Or (mallocd) an output made with
    // malloc or calloc: base is its memory and n its size (see outputsMallocFirst).
    struct Map {
        void* base;
        uint64_t total;
        void* data;
        uint64_t n;
        int node;
        bool pages;
        bool zero;
        bool small;
        bool mallocd;
        uint8_t keeps;
    };
private:
    std::mutex m;
    // (those not in use, the last given back last; the address space of them all, each one's whole mapping,
    // and the bytes of those with pages, which are counted among the kept buffers as kept)
    std::deque<Map> idle;
    uint64_t idleBytes, lazyBytes, kept;
    const uint64_t align, page;
    // (whether a mapping reads as zeros once its pages were given back: see dropsToZero)
    const bool zeroes;
    // The most mappings kept, and address space of them (see "The address space of the mappings" above):
    // the oldest are unmapped
    enum { mostIdle = 2048 };
    static uint64_t mostIdleBytes(){ return uint64_t(8) << 30; }
    // A mapping kept for its 4 KB pages where the system can give huge pages is unmapped at this many such
    // keeps (see place)
    enum { mostKeeps = 16 };
    // Mappings to unmap once the lock is let go, in room of its own (no memory is asked for where an
    // output is given back): a mapping kept pushes out few; more than there is room for are unmapped at once
    struct Gone {
        enum { most = 16 };
        Map maps[most];
        int n;
        Gone() : n(0) {}
        void add(const Map &o){
            if(n < (int)most) maps[n++] = o;
            else munmap(o.base, o.total);
        }
        void unmap(){
            for(int i = 0; i < n; i++) munmap(maps[i].base, maps[i].total);
            n = 0;
        }
    };
    // The size of a transparent huge page (2 MiB where the system does not say, or says more than 32 MiB)
    static uint64_t hugeSize(){
        unsigned long long huge = 0;
        if(FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size", "r")){
            if(std::fscanf(f, "%llu", &huge) != 1) huge = 0;
            std::fclose(f);
        }
        const unsigned long long page = (unsigned long long)std::max(4096L, sysconf(_SC_PAGESIZE));
        return huge >= page && huge <= outputBig && !(huge & (huge-1)) ? (uint64_t)huge : uint64_t(2) << 20;
    }
    // Whether MADV_DONTNEED gives the pages of a private mapping back, so that it reads as zeros after:
    // tried once, on two pages written first. What a mapping taken without its pages is known to hold
    // rests on it, and an emulator may accept the call and do nothing. (CPPZARR_OUTPUT_DONTNEED=0: taken
    // as not, for tests.)
    static bool dropsToZero(){
        const char* e = std::getenv("CPPZARR_OUTPUT_DONTNEED");
        if(e && !std::strcmp(e, "0")) return false;
        const size_t len = 2*(size_t)std::max(4096L, sysconf(_SC_PAGESIZE));
        void* const p = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if(p == MAP_FAILED) return false;
        volatile unsigned char* const b = static_cast<unsigned char*>(p);
        b[0] = 0xA5;
        b[len-1] = 0x5A;
        const bool zero = madvise(p, len, MADV_DONTNEED) == 0 && b[0] == 0 && b[len-1] == 0;
        munmap(p, len);
        return zero;
    }
    // The NUMA node the calling thread runs on now (-1: not known)
    static int node(){
#ifdef SYS_getcpu
        unsigned cpu = 0, nd = 0;
        if(syscall(SYS_getcpu, &cpu, &nd, nullptr) == 0) return (int)nd;
#endif
        return -1;
    }
    // e's pages given back to the system now, so that it reads as zeros (true); where that cannot be
    // done, or is not known to do that (false), the caller unmaps e
    bool dropPages(const Map &e) const { return zeroes && madvise(e.data, e.n, MADV_DONTNEED) == 0; }
    // The pages kept counted among the buffers kept between calls as want bytes, if all kept buffers then
    // stay within their cap (true; see keepBuffers); if not, they stay counted as they were, or, where
    // those no longer fit either (other buffers were kept meanwhile), are given back
    bool count(const uint64_t want){
        if(keepBuffers(kept, want, true)) return true;
        if(!keepBuffers(kept, lazyBytes, true)) dropKeptLocked();
        return false;
    }
    void dropKeptLocked(){
        for(size_t i = 0; i < idle.size();){
            Map &e = idle[i];
            if(!e.pages){
                i++;
                continue;
            }
            if(!dropPages(e)){
                munmap(e.base, e.total);
                idleBytes -= e.total;
                idle.erase(idle.begin()+(std::ptrdiff_t)i);
                continue;
            }
            e.pages = false;
            i++;
        }
        lazyBytes = 0;
        unkeepBuffers(kept, true);
    }
    // Room among the pages kept for those of e: the pages of mappings of another size, or filled on
    // another node, are given back, the oldest first, until e's fit (true), so that mappings no thread
    // takes any more do not hold the room of those in use
    bool roomLocked(const Map &e){
        for(size_t i = 0; i < idle.size();){
            Map &o = idle[i];
            if(!o.pages || (o.n == e.n && (o.node == e.node || o.node < 0 || e.node < 0))){
                i++;
                continue;
            }
            lazyBytes -= o.n;
            if(!dropPages(o)){
                munmap(o.base, o.total);
                idleBytes -= o.total;
                idle.erase(idle.begin()+(std::ptrdiff_t)i);
            }
            else{
                o.pages = false;
                i++;
            }
            if(count(lazyBytes+e.n)) return true;
        }
        return false;
    }
    // e, not in use, put among the idle ones (false: there was no memory to note it, and nothing is
    // changed: the caller unmaps it); the oldest past the most kept go into gone, to unmap without the lock
    bool keepLocked(const Map &e, Gone &gone){
        try{
            idle.push_back(e);
        }
        catch(...){
            return false;
        }
        idleBytes += e.total;
        bool fewer = false;
        while(idle.size() > (size_t)mostIdle || idleBytes > mostIdleBytes()){
            const Map o = idle.front();
            idle.pop_front();
            idleBytes -= o.total;
            if(o.pages){
                lazyBytes -= o.n;
                fewer = true;
            }
            gone.add(o);
        }
        if(fewer) count(lazyBytes);
        return true;
    }
    // A mapping given back, kept among the idle ones (true) or to be unmapped by the caller (false). If
    // this throws (taking the lock), e is not among them.
    bool place(Map &e, Gone &gone){
        // (where address space counts against the process, none stays idle: see outputsSpaceCounted)
        if(!outputsAsked() && outputsSpaceCounted()){
            clear();
            return false;
        }
        const int mode = outputsMode();
        bool keep = (mode == outputsKeep || (mode == outputsAuto && e.small)) && e.n <= keptBufferCap();
        // (kept for its 4 KB pages: unmapped now and then, so that the system may give its successor huge
        // pages; a mapping whose pages were given back keeps its page tables, and gets 4 KB pages again)
        if(keep && mode == outputsAuto && outputsHugePossible() && ++e.keeps >= mostKeeps) return false;
        if(keep && !outputsKeepHard()) keep = madvise(e.data, e.n, MADV_FREE) == 0;
        if(keep){
            std::lock_guard<std::mutex> g(m);
            if(count(lazyBytes+e.n) || roomLocked(e)){
                e.pages = true;
                lazyBytes += e.n;
                if(keepLocked(e, gone)) return true;
                lazyBytes -= e.n;
                count(lazyBytes);
                return false;
            }
        }
        // (without its pages; a kernel without MADV_FREE, before 4.5, has refused it above. Timed where its
        // pages are taken for huge pages: 13 us a MiB or more, and 200 us at least, is what 4 KB pages take)
        const bool timed = outputsHugePossible() && outputsJudged() && !e.small;
        const uint64_t t0 = timed ? nowNs() : 0;
        if(!dropPages(e)) return false;
        const uint64_t took = timed ? nowNs()-t0 : 0;
        if(took >= 200000 && took*80 >= e.n) e.small = true;
        e.pages = false;
        std::lock_guard<std::mutex> g(m);
        return keepLocked(e, gone);
    }
public:
    OutputMaps() : idleBytes(0), lazyBytes(0), kept(0), align(hugeSize()),
                   page((uint64_t)std::max(4096L, sysconf(_SC_PAGESIZE))), zeroes(dropsToZero()) { ForkSafety::get().guardAcrossFork(m); }
    OutputMaps(const OutputMaps&) = delete;
    OutputMaps& operator=(const OutputMaps&) = delete;
    // A mapping for an output of bytes bytes (see above), or nullptr where none can be made. Its memory is
    // as its last use left it, or (zero) all zero.
    Map* take(const uint64_t bytes){
        const uint64_t n = (bytes+align-1)/align*align;
        const int here = node();
        Map got = Map();
        // (3: its pages are of this thread's node; 2: it has none; 1: its pages are of another node; 0: a
        // new one)
        int rank = 0;
        {
            std::lock_guard<std::mutex> g(m);
            std::ptrdiff_t best = -1;
            for(std::ptrdiff_t i = (std::ptrdiff_t)idle.size()-1; i >= 0; i--){
                const Map &e = idle[(size_t)i];
                if(e.n != n) continue;
                const int r = !e.pages ? 2 : here < 0 || e.node < 0 || e.node == here ? 3 : 1;
                if(r > rank){
                    rank = r;
                    best = i;
                    // (none is better; where no pages are kept, none than one without)
                    if(r == 3 || (r == 2 && lazyBytes == 0)) break;
                }
            }
            if(best >= 0){
                got = idle[(size_t)best];
                idle.erase(idle.begin()+best);
                idleBytes -= got.total;
                if(got.pages){
                    lazyBytes -= n;
                    count(lazyBytes);
                }
            }
        }
        if(rank == 1 && !dropPages(got)){
            munmap(got.base, got.total);
            rank = 0;
        }
        if(rank == 0){
            // (a huge page more than the output's, so that data starts on one; where there is no address
            // space for it, once more with the idle mappings unmapped)
            const uint64_t total = n+align;
            void* p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if(p == MAP_FAILED && clear() > 0) p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if(p == MAP_FAILED) return nullptr;
            got.base = p;
            got.total = total;
            got.data = reinterpret_cast<void*>(((uintptr_t)p+align-1) & ~(uintptr_t)(align-1));
            got.n = n;
            got.small = !outputsHugePossible();
            got.keeps = 0;
#ifdef MADV_NOHUGEPAGE
            if(outputsHugeSetting() == 0) madvise(got.data, n, MADV_NOHUGEPAGE);
#endif
        }
        got.node = here;
        got.pages = false;
        got.mallocd = false;
        // (a new one is all zero, and so is one without the pages of its last use, where giving them back is
        // known to leave zeros; one kept with its pages, of this thread's node, holds what its last use left)
        got.zero = rank == 0 || (rank != 3 && zeroes);
        Map* const h = new (std::nothrow) Map(got);
        if(!h) munmap(got.base, got.total);
        return h;
    }
    // An output made with malloc or calloc (p, bytes bytes), given back as a mapping is (nullptr: free it
    // with free)
    Map* ofMalloc(void* const p, const uint64_t bytes){
        Map* const h = new (std::nothrow) Map();
        if(!h) return nullptr;
        h->base = h->data = p;
        h->n = bytes;
        h->node = -1;
        h->mallocd = true;
        return h;
    }
    // Whether map's pages are 4 KB pages, from the reading thread's minor page faults before and after
    // the read of one thread that has just filled it with an output of bytes bytes (-1: not known): a
    // mapping taken without pages had every page the read wrote faulted in by it, so that half of the
    // output's 4 KB pages or more faulted in one by one means few huge pages or none (a read that leaves
    // missing chunks as they are faults in fewer, and gives back as few); in one taken with its pages, as
    // many faults mean that the system had taken them meanwhile, and gave 4 KB pages again; fewer tell
    // nothing new. Where the system gives this process no huge pages it stays so. (See also place, which
    // goes by the time it takes to give the pages back.) An output of 4 MiB in 4 KB pages faults 1024
    // times, one of 16 MiB in huge pages 8 times. (Against the output's bytes, not the mapping's whole
    // huge pages: with those, an output of 4.5 MiB, in a mapping of 6, was never taken for 4 KB pages,
    // and given back and faulted in again every time.)
    void judge(Map* const map, const long before, const long after, const uint64_t bytes) const {
        if(!outputsHugePossible() || !outputsJudged() || before < 0 || after < before) return;
        // (512 faults aside: the read's own buffers, which a thread's first reads fault in too)
        const uint64_t faults = (uint64_t)(after-before);
        const bool many = faults > 512 && (faults-512)*page*2 >= bytes;
        if(map->zero) map->small = many;
        else if(many) map->small = true;
    }
    // A mapping given back (see above). It does not throw (arrays are freed where nothing can catch it):
    // a mapping that cannot be kept is unmapped.
    void give(Map* const h) noexcept {
        Map e = *h;
        delete h;
        if(e.mallocd){
            // (malloc's: freed, and malloc has now been shown its size)
            free(e.base);
            uint64_t shown = mallocShown.load(std::memory_order_relaxed);
            while(e.n > shown && !mallocShown.compare_exchange_weak(shown, e.n, std::memory_order_relaxed)){}
            return;
        }
        Gone gone;
        bool placed = false;
        try{
            placed = place(e, gone);
        }
        catch(...){
            placed = false;
        }
        if(!placed) munmap(e.base, e.total);
        gone.unmap();
    }
    // The pages kept given back to the system (the mappings stay)
    void dropKept(){
        std::lock_guard<std::mutex> g(m);
        dropKeptLocked();
    }
    // The mappings not in use unmapped (as many as there are when it is called), a few at a time without
    // the lock; how many. It asks for no memory.
    size_t clear(){
        size_t left = 0, all = 0;
        {
            std::lock_guard<std::mutex> g(m);
            left = idle.size();
        }
        while(left > 0){
            Gone gone;
            {
                std::lock_guard<std::mutex> g(m);
                bool fewer = false;
                while(left > 0 && !idle.empty() && gone.n < (int)Gone::most){
                    const Map o = idle.front();
                    idle.pop_front();
                    idleBytes -= o.total;
                    if(o.pages){
                        lazyBytes -= o.n;
                        fewer = true;
                    }
                    gone.add(o);
                    left--;
                }
                if(idle.empty()) left = 0;
                if(fewer) count(lazyBytes);
            }
            all += (size_t)gone.n;
            gone.unmap();
        }
        return all;
    }
    // Whether address space the process does not use counts against it now (see outputsSpaceCounted):
    // then the mappings not in use are unmapped, and the caller makes none
    bool spaceCounted(){
        if(!outputsSpaceCounted()) return false;
        clear();
        return true;
    }
};
// (made with the library and never destroyed: arrays may be given back until the process ends)
OutputMaps* const outputMaps = new OutputMaps();
#endif

// Chunks of this many bytes or more are decoded in pieces or a part at a time (a test
// build sets it lower, to take those ways with small arrays)
#ifndef CPPZARR_BIG_CHUNK
#define CPPZARR_BIG_CHUNK (1 << 20)
#endif
const uint64_t bigChunk = CPPZARR_BIG_CHUNK;
}

bool readsFromNetwork(const std::string &folder){
#ifdef __linux__
    return arrayOnNetwork(folder);
#else
    (void)folder;
    return false;
#endif
}

void releaseReadBuffers(){
    readScratchPool.clear();
#ifdef __linux__
    outputMaps->clear();
#endif
}
void freeKeptReadBuffers(){
    if(keptReadBufferBytes() > 0){
        readScratchPool.forEach([](ReadScratch &s){ s.dropBigRuns(); });
#ifdef __linux__
        outputMaps->dropKept();
#endif
    }
}

// zarrArr should be initialized to all zeros if you have empty chunks
uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords, 
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse)
{
    return parallelReadZarr(Zarr, zarrArr, startCoords, endCoords, readShape, bits, useCtx, sparse, false);
}

uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords,
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse,
                         const bool cOrder)
{
    return parallelReadZarr(Zarr, zarrArr, startCoords, endCoords, readShape, bits, useCtx, sparse, cOrder, nullptr);
}

// The read into an output in F or C order (cOrder), or with the element strides outStridesIn when given
static uint8_t readZarrInto(zarr &Zarr, void* zarrArr,
                            const std::vector<uint64_t> &startCoords,
                            const std::vector<uint64_t> &endCoords,
                            const std::vector<uint64_t> &readShape,
                            const uint64_t bits,
                            const bool useCtx,
                            const bool sparse,
                            const bool cOrder,
                            const void* fillMissing,
                            const std::vector<uint64_t>* outStridesIn)
{
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        uint8_t r = 1;
        ForkSafety::get().onRegionThread([&]{
            r = readZarrInto(Zarr, zarrArr, startCoords, endCoords, readShape, bits, useCtx, sparse, cOrder, fillMissing, outStridesIn);
        });
        return r;
    }
    // Linux's automatic NUMA balancing is kept off the threads that read, for the call (see
    // LocalMemoryPolicy): the calling thread for all of it, and every thread of each
    // parallel region, also those with nothing to do (any thread can mark the process's
    // pages for it). Without huge pages, its hinting faults made reads of big arrays up to
    // 5% slower; kept off only the threads with work, reads of one chunk took up to 1.5
    // times as long.
    const LocalMemoryPolicy memoryPolicy;
    // A 0-dimensional array is a single element: sharding does not apply
    if(Zarr.get_ndims() == 0 && Zarr.get_shard()){
        Zarr.set_errString("Sharding is not supported for 0-dimensional arrays\n");
        return 1;
    }
    const uint64_t bytes = (bits/8);
    const int32_t numWorkers = omp_get_max_threads();

    // Without contexts, blosc decompresses with its global state and as many threads
    if(!useCtx){
        blosc2_init();
        blosc2_set_nthreads(numWorkers);
    }

    // A sharded array is read with its inner chunk shape (the shard shape is
    // restored on return). Each shard's index is at the start or, by default, the
    // end of its file, optionally followed by a CRC32C of it.
    const uint64_t nDims = Zarr.get_ndims();
    std::vector<uint64_t> shardChunks;
    if(Zarr.get_shard()){
        std::vector<uint64_t> innerChunks(nDims);
        for(uint64_t d = 0; d < nDims; d++){
            shardChunks.push_back(Zarr.get_chunks(d));
            innerChunks[d] = Zarr.get_chunk_shape(d);
        }
        Zarr.set_chunks(innerChunks);
    }
    struct RestoreChunks {
        zarr &z;
        const std::vector<uint64_t> chunks;
        ~RestoreChunks(){ if(!chunks.empty()) z.set_chunks(chunks); }
    } restoreChunks{Zarr, shardChunks};
    const uint64_t nInner = Zarr.get_shard() ? Zarr.get_numChunksPerShard() : 0;
    const bool indexAtStart = Zarr.get_shardIndexAtStart();
    const bool indexChecksum = Zarr.get_shardIndexChecksum();
    const uint64_t emptyEntry = std::numeric_limits<uint64_t>::max();
    // How each stored chunk is encoded: a compressor (v2's, or a Zarr v3 codec),
    // and a CRC32C checksum after it (Zarr v3 crc32c codec)
    const std::string compressor = Zarr.get_compressor();
    const bool chunkChecksum = Zarr.get_chunkChecksum();
    if(compressor != "none" && compressor != "blosc" && compressor != "gzip" && compressor != "zstd"){
        Zarr.set_errString("The \""+compressor+"\" compressor is not supported\n");
        return 1;
    }

    uint64_t s = 1;
    for(uint64_t d = 0; d < nDims; d++) s *= Zarr.get_chunks(d);
    const uint64_t sB = s*bytes;

    // Element strides of a decompressed chunk (its stored axes, slowest first: C or
    // F order, or a Zarr v3 transpose) and of the output (F or C order, or the caller's)
    std::vector<uint64_t> chunkStrides(nDims), outStrides(nDims);
    {
        const std::vector<uint64_t> axes = Zarr.get_chunkAxisOrder();
        uint64_t acc = 1;
        for(int64_t i = (int64_t)nDims-1; i >= 0; i--){ chunkStrides[axes[i]] = acc; acc *= Zarr.get_chunks(axes[i]); }
        acc = 1;
        if(outStridesIn) outStrides = *outStridesIn;
        else if(cOrder){
            for(int64_t d = (int64_t)nDims-1; d >= 0; d--){ outStrides[d] = acc; acc *= readShape[d]; }
        }
        else{
            for(uint64_t d = 0; d < nDims; d++){ outStrides[d] = acc; acc *= readShape[d]; }
        }
    }
    // The output's axes from its fastest (smallest stride) to its slowest; of equal strides
    // (axes the region is one element thick along) the later axis first, as in C order
    std::vector<uint64_t> outOrder(nDims);
    for(uint64_t d = 0; d < nDims; d++) outOrder[d] = nDims-1-d;
    std::stable_sort(outOrder.begin(), outOrder.end(), [&](uint64_t a, uint64_t b){ return outStrides[a] < outStrides[b]; });
    // The chunks a thread of the main reads takes at once, side by side along axis groupAxis, and copies a row
    // (along groupRow) of each in turn: 1 but for chunks of one channel each read into channels-last output (see
    // the main reads)
    int64_t groupK = 1;
    uint64_t groupAxis = 0, groupRow = 0;

    // Sparse reads skip all-zero chunks, which the output already holds when the
    // fill value is zero
    void* zeroChunkUnc = NULL;
    if(sparse && !fillMissing && fillValueIsZero(Zarr.get_fill_value(), Zarr.get_dtype())){
        zeroChunkUnc = calloc(s,bytes);
    }

    std::atomic<int> err{0};
    std::string errString;
    auto fail = [&](const std::string &message){
        #pragma omp critical
        {
            err = 1;
            errString = message;
        }
    };

    // Chunks are handed out in the output's memory order (first axis fastest for an
    // F-order output), so each thread's block of chunks fills a part of the output of
    // its own. The chunk list runs last axis fastest: for an F-order output the chunks
    // that share each page of it were far apart in the list, and with some thread
    // counts several threads started on the same rows and raced to fault in the same
    // new pages (up to 3x slower, with most huge pages lost). The list is a grid of
    // chunks, or of shards that each hold a grid of inner chunks (shard by shard),
    // both last axis fastest.
    const int64_t listed = (int64_t)Zarr.get_numChunks();
    std::vector<uint64_t> outerFirst(nDims), outerCount(nDims), outerStride(nDims), innerCount(nDims, 1), innerStride(nDims, 1);
    uint64_t nOuter = 1, nPer = 1;
    for(uint64_t d = 0; d < nDims; d++){
        if(Zarr.get_shard()) innerCount[d] = (shardChunks[d]+Zarr.get_chunks(d)-1)/Zarr.get_chunks(d);
        const uint64_t extent = innerCount[d]*Zarr.get_chunks(d);
        const uint64_t first = startCoords[d]/extent, last = endCoords[d]/extent+(endCoords[d]%extent ? 1 : 0);
        outerFirst[d] = first;
        outerCount[d] = last > first ? last-first : 0;
        nOuter *= outerCount[d];
        nPer *= innerCount[d];
    }
    for(int64_t d = (int64_t)nDims-1; d >= 0; d--){
        outerStride[d] = d+1 < (int64_t)nDims ? outerStride[d+1]*outerCount[d+1] : 1;
        innerStride[d] = d+1 < (int64_t)nDims ? innerStride[d+1]*innerCount[d+1] : 1;
    }
    const bool regular = nOuter*nPer == (uint64_t)listed;
    // (the list's order, last axis fastest, is the output's when its axes that are more than
    // one element thick go from fast to slow last to first)
    bool listInOrder = true;
    for(uint64_t j = 0, prev = nDims; j < nDims; j++){
        const uint64_t d = outOrder[j];
        if(readShape[d] <= 1) continue;
        if(prev < nDims && d > prev) listInOrder = false;
        prev = d;
    }
    bool reorder = !listInOrder && nDims > 1 && regular;
    // The list position of the chunk at position q of the output's order
    auto listIndex = [&](uint64_t q) -> int64_t {
        if(!reorder) return (int64_t)q;
        uint64_t o = q/nPer, c = q%nPer, f = 0, g = 0;
        for(uint64_t j = 0; j < nDims; j++){
            const uint64_t d = outOrder[j];
            f += (o%outerCount[d])*outerStride[d];
            o /= outerCount[d];
            g += (c%innerCount[d])*innerStride[d];
            c /= innerCount[d];
        }
        return (int64_t)(f*nPer+g);
    };

    // The chunks to read: the whole list, or for a sharded array (whose list has every
    // inner chunk of the shards the region touches) the inner chunks the region
    // touches. (Inner chunks just past a region that ends on their boundary used to be
    // read and decoded too.) An inner chunk's indices follow from its place in the list,
    // without parsing its name; a parallel pass over the names made small reads wait
    // for any thread the system had paused.
    std::vector<int64_t> items;
    if(Zarr.get_shard()){
        for(int64_t q = 0; q < listed && !err; q++){
            const int64_t f = listIndex(q);
            bool in = true;
            if(regular){
                uint64_t o = (uint64_t)f/nPer, c = (uint64_t)f%nPer;
                for(int64_t d = (int64_t)nDims-1; d >= 0 && in; d--){
                    const uint64_t idx = (outerFirst[d]+o%outerCount[d])*innerCount[d]+c%innerCount[d];
                    o /= outerCount[d];
                    c /= innerCount[d];
                    const uint64_t cs = Zarr.get_chunk_shape(d);
                    in = idx*cs < endCoords[d] && (idx+1)*cs > startCoords[d];
                }
            }
            else{
                try{
                    const std::vector<uint64_t> cAV = Zarr.get_chunkAxisVals(Zarr.get_chunkNames(f));
                    in = cAV.size() == nDims;
                    for(uint64_t d = 0; d < nDims && in; d++){
                        const uint64_t cs = Zarr.get_chunk_shape(d);
                        in = cAV[d]*cs < endCoords[d] && (cAV[d]+1)*cs > startCoords[d];
                    }
                }
                catch(const std::exception &e){
                    fail(std::string("Read error: ")+e.what()+"\n");
                }
            }
            if(in) items.push_back(f);
        }
    }
    const int64_t nItems = Zarr.get_shard() ? (int64_t)items.size() : listed;

    // A chunk's slowest stored slices (along its slowest axis more than one element
    // thick): a blosc chunk is decoded only for the slices inside the region, a range
    // of its bytes
    uint64_t sliceAxis = 0, sliceBytes = sB;
    {
        const std::vector<uint64_t> axes = Zarr.get_chunkAxisOrder();
        for(uint64_t i = 0; i < nDims; i++){
            if(Zarr.get_chunks(axes[i]) > 1){
                sliceAxis = axes[i];
                sliceBytes = chunkStrides[sliceAxis]*bytes;
                break;
            }
        }
    }
    // The bytes [from, to) of chunk cAV's decoded form that hold its slices inside the
    // region
    auto bytesInRegion = [&](const std::vector<uint64_t> &cAV, uint64_t &from, uint64_t &to){
        from = 0;
        to = sB;
        if(sliceBytes == sB) return;
        const uint64_t c = Zarr.get_chunks(sliceAxis), b = cAV[sliceAxis]*c;
        from = (std::max(b, startCoords[sliceAxis])-b)*sliceBytes;
        to = (std::min(b+c, endCoords[sliceAxis])-b)*sliceBytes;
    };

    // Reading ahead (Linux): the kernel is asked to read parts of the files into the page
    // cache in the background, so that more reads are in flight and they are bigger. On a
    // local disk (a file system on a block device, whose device number has a major number;
    // NFS, tmpfs and FUSE have 0) a shard's parts are; and on NVMe drives also each thread's
    // next chunk file (on a SATA SSD that made cold reads up to 2.5% slower). NFS clients
    // read ahead well themselves while a call's threads keep enough reads going: reading
    // ahead whole chunk files or big parts of shards there made cold reads with 6 threads or
    // more up to 3.3 times as long. Calls of up to 5 threads read ahead the parts of shards
    // they need there too (see readAheadShard). (Found out when a read first needs to
    // know: stat can ask an NFS server, and statfs always does, which made small reads up
    // to 65% slower.) 0: not a local disk, 1: a local disk, 2: an NVMe drive
    // (Reading ahead is asked for in steps of the most a call reads, the larger of the
    // device's largest request and its read-ahead, up to 2 MB: 1.25 MB on the cluster's
    // disks, where 512 KB steps made cold reads of a whole sharded array on a SATA SSD 3%
    // slower, and 128 KB on many NVMe drives. On NFS, where a call reads 1 MB or more, 512 KB
    // steps were faster than 1 MB ones.)
    std::atomic<int> diskKind{-1};
    std::atomic<uint64_t> readAheadStep{512 << 10};
    auto disk = [&]() -> int {
        int v = diskKind.load(std::memory_order_acquire);
        if(v < 0){
            v = 0;
            #ifdef __linux__
            struct stat st;
            if(stat(Zarr.get_fileName().c_str(), &st) == 0 && major(st.st_dev) != 0){
                const BlockDevice b = blockDevice(st.st_dev);
                v = b.nvme ? 2 : 1;
                if(b.readAheadMax) readAheadStep.store(std::max<uint64_t>(4096, std::min<uint64_t>(2 << 20, b.readAheadMax)), std::memory_order_relaxed);
            }
            #endif
            diskKind.store(v, std::memory_order_release);
        }
        return v;
    };
    // Ask for the byte ranges [first, second) of an open file
    auto readAhead = [&](const int fd, const std::vector<std::pair<uint64_t, uint64_t>> &ranges){
    #ifdef __linux__
        const uint64_t step = readAheadStep.load(std::memory_order_relaxed);
        for(const auto &r : ranges){
            for(uint64_t at = r.first; at < r.second; at += step){
                posix_fadvise(fd, (off_t)at, (off_t)std::min(step, r.second-at), POSIX_FADV_WILLNEED);
            }
        }
    #else
        (void)fd;
        (void)ranges;
    #endif
    };
    // Ask for a whole file
    auto readAheadFile = [&](const std::string &fileName){
    #ifdef __linux__
        const int fd = openRetrying(fileName.c_str(), O_RDONLY | O_CLOEXEC);
        if(fd < 0) return;
        struct stat st;
        if(fstat(fd, &st) == 0 && st.st_size > 0) readAhead(fd, {{0, (uint64_t)st.st_size}});
        close(fd);
    #else
        (void)fileName;
    #endif
    };
    // Whether the page cache holds the start of chunk files across the list (four of them),
    // asked with one-byte reads that may not wait for the disk; true where that cannot be
    // asked
    auto filesCached = [&]() -> bool {
    #if defined(__linux__) && defined(SYS_preadv2)
        try{
            for(int64_t k = 0; k < 4; k++){
                const std::string &name = Zarr.get_chunkNames((listed-1)*k/3);
                const std::string fileName = Zarr.get_fileName()+"/"+Zarr.get_subfoldersString(Zarr.get_chunkAxisVals(name))+"/"+
                                             Zarr.chunkKey(name);
                const int fd = openRetrying(fileName.c_str(), O_RDONLY | O_CLOEXEC);
                if(fd < 0) continue;
                uint8_t b = 0;
                struct iovec v = {&b, 1};
                const long n = syscall(SYS_preadv2, fd, &v, 1, 0L, 0L, 8 /* RWF_NOWAIT */);
                const int e = errno;
                close(fd);
                if(n < 0 && e == EAGAIN) return false;
            }
        }
        catch(const std::exception&){}
    #endif
        return true;
    };
    // On a local disk other than an NVMe drive, chunk files the page cache does not hold are
    // handed out in the list's order instead (the order they were written in, so mostly the
    // disk's), so that each thread reads files that lie together: in the output's order the
    // threads jumped across the disk, and cold F-order reads of the 16,384 files of an array
    // of 64^3 chunks from a SATA SSD took 1.2-1.4 times as long (as long as in v1.6.0).
    // Only reads of at least 8 chunk files a thread, which count as cold if any of four
    // files across the list is not in the page cache.
    if(reorder && !Zarr.get_shard() && listed >= 8*(int64_t)numWorkers && disk() == 1 && !filesCached()) reorder = false;
    // Shards (by their place in the region's grid of shards) a thread has read ahead in this call
    std::unique_ptr<std::atomic<uint8_t>[]> shardOpened;
    if(Zarr.get_shard() && regular && nOuter > 0){
        shardOpened.reset(new std::atomic<uint8_t>[nOuter]);
        for(uint64_t o = 0; o < nOuter; o++) shardOpened[o].store(0, std::memory_order_relaxed);
    }

    // A thread's shard being read: kept open, with its index loaded (firstReadTimed: whether
    // the thread's first read of its chunks' bytes was timed, see readChunk; on network storage,
    // cold: whether its bytes come from the server, and the thread's next chunks of it asked to be
    // read ahead, see aheadInShard)
    struct ShardState {
        ShardFile file;
        std::string path;
        bool open = false, missing = false, indexRead = false, firstReadTimed = false, cold = false;
        uint64_t* index = nullptr;
        int64_t aheadNext = 0, lastItem = -2;
        std::deque<std::pair<int64_t, uint64_t>> asked;
    };
    // Reading a thread's next chunks of a shard ahead on network storage (see the main reads):
    // the threads' blocks of work, and how many bytes past its chunk a thread has asked for
    WorkRanges* aheadWork = nullptr;
    uint64_t aheadBudget = 0;
    // Calls of up to 5 threads on network storage read ahead a shard's parts whatever their size
    // (see readAheadShard), also once a thread's first read of its chunks' bytes is slow
    #ifdef __linux__
    const bool fewThreads = numWorkers <= 5 && shardOpened;
    #else
    const bool fewThreads = false;
    #endif
    // A thread that opens the shard asks to read ahead the inner chunks of it the
    // region needs (once for each shard), neighbors (less than 256 KB apart)
    // together: each read their own as threads came to them, the inner chunks of a
    // shard read whole from a cold SATA SSD 2.1 times as long as with this, and a
    // timepoint of a few inner chunks of each of four shards up to 1.4 times as
    // long from NFS. Shards that need at most 8 MB only when the thread's index
    // read took long, so came from the disk or the server (from the page cache it
    // takes under 25 us, over NFS over 700 us and from an NVMe drive about 100):
    // asked for data already in the page cache, NFS made such reads up to 19%
    // slower. (A thread whose index came from the page cache, which another thread
    // may just have read it into, leaves them to one whose index did not.) Bigger
    // ones only on local disks (see above), and on network storage in calls of up to 5
    // threads, which keep too few reads going to hide the server's delay: there they
    // are read ahead whatever their size when the index read took long, or when a
    // thread's first read of the shard's chunks did (its index may have been cached
    // while its chunks were not). That read 128^3 x 2 hypercubes of 16 time points or one
    // cold over NFS through a training loader 1.5-1.8 times as fast (1 or 2 loader processes
    // a GPU, at 5 or 3 threads), and big shard regions with 1-4 threads up to 1.6 times as
    // fast; with 6 or more, regions over big shards were up to 3.3 times as slow.
    // (Not inlined: inlined in readChunk, it made one-chunk reads at 8 threads 6% slower, though
    // they never came here.)
    auto readAheadShard = [&](const ShardFile &file, const uint64_t* index, const std::vector<uint64_t> &cAV,
                              const double indexTook, const uint64_t indexBytes) CPPZARR_NOINLINE {
        uint64_t o = 0;
        for(uint64_t d = 0; d < nDims; d++) o += (cAV[d]/innerCount[d]-outerFirst[d])*outerStride[d];
        const int kind = o < nOuter && shardOpened[o].load(std::memory_order_relaxed) == 0 ? disk() : -1;
        const bool slow = indexTook > (kind > 0 ? 40e-6 : 300e-6)+indexBytes/2e9;
        if(kind >= 0 && (slow || kind > 0)){
            // (the shard's inner chunks inside the region, last axis fastest)
            std::vector<uint64_t> lo(nDims), hi(nDims), at(nDims);
            bool any = true;
            for(uint64_t d = 0; d < nDims; d++){
                const uint64_t cs = Zarr.get_chunk_shape(d), first = (cAV[d]/innerCount[d])*innerCount[d];
                lo[d] = std::max(first, startCoords[d]/cs);
                hi[d] = std::min(first+innerCount[d], (endCoords[d]+cs-1)/cs);
                any = any && hi[d] > lo[d];
                at[d] = lo[d];
            }
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            uint64_t total = 0;
            while(any){
                const uint64_t p = Zarr.get_chunkShardPosition(at);
                const uint64_t off = index[2*p], n = index[(2*p)+1];
                if(!(off == emptyEntry && n == emptyEntry) && n > 0){
                    ranges.push_back({off, off+n});
                    total += n;
                }
                int64_t d = (int64_t)nDims-1;
                for(; d >= 0; d--){
                    if(++at[d] < hi[d]) break;
                    at[d] = lo[d];
                }
                any = d >= 0;
            }
            uint8_t opened = 0;
            if(ranges.size() > 1 && (total <= (8 << 20) || (fewThreads && kind == 0) ? slow : kind > 0) &&
               shardOpened[o].compare_exchange_strong(opened, 1)){
                std::sort(ranges.begin(), ranges.end());
                std::vector<std::pair<uint64_t, uint64_t>> runs;
                for(const auto &r : ranges){
                    if(!runs.empty() && r.first <= runs.back().second+(256 << 10)) runs.back().second = std::max(runs.back().second, r.second);
                    else runs.push_back(r);
                }
                readAhead(file.handle(), runs);
            }
        }
    };
    // A thread's chunks of its shard from item it on in its block (it included: the chunk it reads
    // next comes first), until their stored bytes reach its budget, asked to be read ahead, neighbors
    // less than 256 KB apart together (as readAheadShard asks for a shard's); asked for again once
    // less than half of that is left, so that the server gets reads of several chunks, not one at a
    // time
    auto aheadInShard = [&](ShardState &ss, const int w, const int64_t it, const std::vector<uint64_t> &cAV){
    #ifdef __linux__
        // (none while the process's reads have many threads, and half as far while they have more
        // than 16: see the main reads)
        const int64_t active = activeReadThreads.load(std::memory_order_relaxed);
        if(w < 0 || !aheadWork || active > readAheadThreads()) return;
        const uint64_t budget = active > 16 ? aheadBudget/2 : aheadBudget;
        // (after a jump to chunks taken from another thread, from there; chunks other threads took
        // from this one are no longer waited for)
        const int64_t end = aheadWork->ownEnd(w);
        if(it != ss.lastItem+1){
            ss.asked.clear();
            ss.aheadNext = it;
        }
        ss.lastItem = it;
        while(!ss.asked.empty() && ss.asked.front().first < it) ss.asked.pop_front();
        while(!ss.asked.empty() && ss.asked.back().first >= end) ss.asked.pop_back();
        uint64_t pending = 0;
        for(const auto &a : ss.asked) pending += a.second;
        if(!ss.asked.empty() && pending > budget/2) return;
        const bool fresh = ss.asked.empty();
        if(ss.aheadNext < it) ss.aheadNext = it;
        uint64_t o = 0;
        for(uint64_t d = 0; d < nDims; d++) o += (cAV[d]/innerCount[d]-outerFirst[d])*outerStride[d];
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        while(pending < budget && ss.aheadNext < end){
            const std::vector<uint64_t> next = Zarr.get_chunkAxisVals(Zarr.get_chunkNames(items[ss.aheadNext]));
            uint64_t on = 0;
            for(uint64_t d = 0; d < nDims; d++) on += (next[d]/innerCount[d]-outerFirst[d])*outerStride[d];
            // (a chunk of another shard: read ahead once the thread opens it)
            if(on != o) break;
            const uint64_t pos = Zarr.get_chunkShardPosition(next);
            const uint64_t off = ss.index[2*pos], n = ss.index[(2*pos)+1];
            if(!(off == emptyEntry && n == emptyEntry) && n > 0){
                ranges.push_back({off, off+n});
                ss.asked.push_back({ss.aheadNext, n});
                pending += n;
            }
            ss.aheadNext++;
        }
        if(ranges.empty()) return;
        // (on a fresh start, the chunk the thread reads next is asked for on its own, first: the bytes
        // of a read the kernel asks the server for come all at once)
        if(fresh && !ss.asked.empty() && ss.asked.front().first == it){
            posix_fadvise(ss.file.handle(), (off_t)ranges.front().first, (off_t)(ranges.front().second-ranges.front().first), POSIX_FADV_WILLNEED);
            ranges.erase(ranges.begin());
            if(ranges.empty()) return;
        }
        std::sort(ranges.begin(), ranges.end());
        std::vector<std::pair<uint64_t, uint64_t>> runs;
        for(const auto &r : ranges){
            if(!runs.empty() && r.first <= runs.back().second+(256 << 10)) runs.back().second = std::max(runs.back().second, r.second);
            else runs.push_back(r);
        }
        readAhead(ss.file.handle(), runs);
    #else
        (void)ss;
        (void)w;
        (void)it;
        (void)cAV;
    #endif
    };
    // Read a chunk's stored bytes (the chunk named name, at indices cAV) into the buffer
    // alloc(n) gives, and check the checksum after them if it has one. Returns their
    // length (without the checksum), -1 for a chunk that was never written (it reads as
    // the fill value, which the output already holds), or -2 after an error.
    auto readChunk = [&](ShardState &ss, const std::string &name, const std::vector<uint64_t> &cAV,
                         const std::string &subfolderName, const std::function<uint8_t*(uint64_t)> &alloc,
                         uint8_t* &data, const int w, const int64_t it) -> int64_t {
        std::string fileName;
        int64_t fileLen = 0;
        if(!Zarr.get_shard()){
            fileName = Zarr.get_fileName()+"/"+subfolderName+"/"+Zarr.chunkKey(name);
            std::ifstream file;
            errno = 0;
            openPath(file, fileName, std::ios::binary);
            // A chunk that was never written reads as the fill value; a file that is there but cannot
            // be opened is an error (see missingOnOpen)
            if(!file.is_open()){
                const int e = errno;
                if(missingOnOpen(fileName, e)) return -1;
                fail("The chunk file "+fileName+" could not be opened ("+openFailure(e)+")\n");
                return -2;
            }
            file.seekg(0, std::ios::end);
            fileLen = (int64_t)file.tellg();
            // A file whose size cannot be told, whose bytes there is no memory for, or that cannot be read
            // to its end is an error that names it. (A folder in the chunk file's place is such a file: Linux
            // and macOS open one for reading, where Windows refuses. It has no size (-1 here, on tmpfs and
            // NFS), a huge one, or a small one of which nothing can be read. The first two ended the read
            // with "Read error: std::bad_alloc" and left the thread's buffer as storedBuffer tells; after
            // the last the bytes the buffer held before, another chunk's, went to the decoder.)
            bool got = fileLen >= 0, memory = true;
            if(got){
                try{
                    data = alloc((uint64_t)fileLen);
                }
                // (all it throws is new's std::bad_alloc; caught as anything, as a catch by that type makes
                // the Windows DLL export the type's information, two names more)
                catch(...){
                    got = memory = false;
                }
            }
            if(got){
                file.seekg(0, std::ios::beg);
                file.read(reinterpret_cast<char*>(data), fileLen);
                got = !file.fail();
            }
            if(!got){
            #ifndef _WIN32
                struct stat st;
                const bool folder = stat(fileName.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
            #else
                const bool folder = false;
            #endif
                if(folder) fail("The chunk file "+fileName+" could not be opened ("+openFailure(EISDIR)+")\n");
                else if(!memory) fail("The chunk file "+fileName+" could not be read (no memory for its "+std::to_string(fileLen)+" bytes)\n");
                else fail("The chunk file "+fileName+" could not be read (it may be damaged, or not match the array's metadata)\n");
                return -2;
            }
        }
        else{
            fileName = Zarr.get_fileName()+"/"+subfolderName+"/"+Zarr.chunkKey(Zarr.chunkNameToShardName(name));
            if(fileName != ss.path){
                ss.open = ss.file.open(fileName);
                ss.missing = !ss.open && missingOnOpen(fileName, ss.file.openError());
                ss.path = fileName;
                ss.indexRead = false;
                ss.firstReadTimed = false;
                ss.cold = false;
                ss.aheadNext = 0;
                ss.lastItem = -2;
                ss.asked.clear();
            }
            // A shard that was never written reads as the fill value; one that is there but cannot be
            // opened is an error (see missingOnOpen)
            if(!ss.open){
                if(ss.missing) return -1;
                const int e = ss.file.openError();
                ss.path.clear();
                fail("The shard "+fileName+" could not be opened ("+openFailure(e)+")\n");
                return -2;
            }
            // Its index, checked: its checksum, and every entry inside the file
            if(!ss.indexRead){
                const auto indexStart = std::chrono::steady_clock::now();
                const int64_t size = ss.file.size();
                const uint64_t shardLen = size > 0 ? (uint64_t)size : 0;
                const uint64_t entryBytes = 2*nInner*sizeof(uint64_t);
                const uint64_t indexBytes = entryBytes+(indexChecksum ? 4 : 0);
                std::string problem;
                if(shardLen < indexBytes) problem = "is smaller than its index";
                else{
                    // (the entries and their checksum in one read: the buffer has room for both)
                    uint32_t crc = 0;
                    const bool got = ss.file.readAt(indexAtStart ? 0 : shardLen-indexBytes, ss.index, indexBytes);
                    if(got && indexChecksum) memcpy(&crc, reinterpret_cast<const uint8_t*>(ss.index)+entryBytes, sizeof(crc));
                    if(!got) problem = "could not be read";
                    else if(indexChecksum && crc != crc32c(reinterpret_cast<const uint8_t*>(ss.index), entryBytes)){
                        problem = "has an index that does not match its checksum";
                    }
                    else{
                        // chunk data lies after the index when it is at the start, else before it
                        const uint64_t lo = indexAtStart ? indexBytes : 0;
                        const uint64_t hi = indexAtStart ? shardLen : shardLen-indexBytes;
                        for(uint64_t i = 0; i < nInner && problem.empty(); i++){
                            const uint64_t off = ss.index[2*i], n = ss.index[(2*i)+1];
                            if(off == emptyEntry && n == emptyEntry) continue;
                            if(off < lo || off > hi || n > hi-off) problem = "has an index entry outside the file";
                        }
                    }
                }
                if(!problem.empty()){
                    ss.path.clear();
                    fail("The shard "+fileName+" "+problem+" (it may be damaged, or not match the array's metadata)\n");
                    return -2;
                }
                ss.indexRead = true;
                const double indexTook = std::chrono::duration<double>(std::chrono::steady_clock::now()-indexStart).count();
                // (from the page cache an index read takes under 25 us, from the server over 300; tests
                // take every shard as cold with CPPZARR_READ_COLD=1)
                const bool allCold = foundOnce([](){
                    const char* e = std::getenv("CPPZARR_READ_COLD");
                    return e && *e == '1';
                });
                // (while the process's reads have many threads, as without reading a thread's chunks
                // ahead: see the main reads)
                #ifdef __linux__
                if(aheadWork && fewReadThreads()) ss.cold = allCold || indexTook > 300e-6+indexBytes/2e9;
                else
                #endif
                if(shardOpened) readAheadShard(ss.file, ss.index, cAV, allCold ? 1.0 : indexTook, indexBytes);
            }
            if(ss.cold) aheadInShard(ss, w, it, cAV);
            const uint64_t pos = Zarr.get_chunkShardPosition(cAV);
            const uint64_t offset = ss.index[2*pos], nbytes = ss.index[(2*pos)+1];
            // An inner chunk that was never written reads as the fill value
            if(offset == emptyEntry && nbytes == emptyEntry) return -1;
            fileLen = (int64_t)nbytes;
            data = alloc(nbytes);
            // (in calls of few threads, and on network storage when reading ahead, a thread's first
            // read of the shard's chunks is timed: if it came from the server, the shard is read
            // ahead as after a slow index read)
            const bool timeIt = (fewThreads || aheadWork) && !ss.firstReadTimed && !ss.cold;
            const auto readStart = timeIt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
            if(!ss.file.readAt(offset, data, nbytes)){
                ss.path.clear();
                fail("The shard "+fileName+" could not be read (it may be damaged, or not match the array's metadata)\n");
                return -2;
            }
            if(timeIt){
                ss.firstReadTimed = true;
                const double took = std::chrono::duration<double>(std::chrono::steady_clock::now()-readStart).count();
                if(took > 300e-6+nbytes/2e9){
                    #ifdef __linux__
                    if(aheadWork && fewReadThreads()){
                        ss.cold = true;
                        aheadInShard(ss, w, it, cAV);
                    }
                    else
                    #endif
                    if(fewThreads && disk() == 0) readAheadShard(ss.file, ss.index, cAV, 1.0, 0);
                }
            }
        }
        // A crc32c codec's checksum follows the chunk's bytes
        if(chunkChecksum){
            uint32_t storedCrc = 0;
            if(fileLen >= 4) memcpy(&storedCrc, data+fileLen-4, 4);
            if(fileLen < 4 || storedCrc != crc32c(data, (size_t)fileLen-4)){
                fail("The chunk "+fileName+" does not match its checksum (it may be damaged)\n");
                return -2;
            }
            fileLen -= 4;
        }
        if(compressor == "none" && fileLen != (int64_t)sB){
            fail("Uncompressed chunk is "+std::to_string(fileLen)+" bytes instead of "+std::to_string(sB)+
                 ". ChunkName: "+Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
            return -2;
        }
        return fileLen;
    };
    // Decode the bytes [from, to) of a chunk (len stored bytes at src) into the same
    // place of dst, which has room for all of it: blosc decodes only the blocks they
    // are in (with contexts; straight into dst, with a mask of the blocks to leave out),
    // the other codecs all of the chunk. Reports an error and returns false if it cannot
    // be decoded, or decodes to fewer bytes than a chunk (the rest of dst would keep what
    // the buffer held before, such as another chunk's elements).
    auto decodeChunkRange = [&](ReadScratch &sc, blosc2_context* dctx, const uint8_t* src, const int64_t len,
                                uint8_t* dst, const uint64_t from, const uint64_t to,
                                const std::string &subfolderName, const std::string &name) -> bool {
        bool decodedOk = true;
        int uncErr = 0;
        // The bytes it decoded to, where the codec reports no error
        uint64_t made = sB;
        if(compressor == "zstd"){
            const size_t n = ZSTD_decompressDCtx(sc.zctx, dst, sB, src, (size_t)len);
            decodedOk = !ZSTD_isError(n);
            if(decodedOk) made = n;
        }
        else if(compressor == "blosc"){
            if(bloscUnset(src, len)){
                fail(std::string("Decompression error: the chunk ")+bloscUnsetWhy+". ChunkName: "+
                     Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
                return false;
            }
            // (a chunk that blosc2 must not be given)
            bool done = bloscMisfit(src, len);
            decodedOk = !done;
            // (see bloscExtended; with one thread, without contexts too: the chunks are read in parallel already)
            std::unique_ptr<blosc2_context, void (*)(blosc2_context*)> own(nullptr, blosc2_free_ctx);
            const bool delta = bloscDelta(src, len);
            if(delta || bloscExtended(src, len)){
                own.reset(blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS));
                if(!own) throw std::bad_alloc();
                dctx = own.get();
            }
            if(!done && useCtx && !delta && (from > 0 || to < sB) && len >= BLOSC_MIN_HEADER_LENGTH){
                int32_t nbytes = 0, blocksize = 0;
                if(blosc2_cbuffer_sizes(src, &nbytes, nullptr, &blocksize) >= 0 && (uint64_t)nbytes == sB && blocksize > 0){
                    const uint64_t bs = (uint64_t)blocksize, nBlocks = (sB+bs-1)/bs;
                    const uint64_t first = from/bs, last = (to+bs-1)/bs;
                    if(last-first < nBlocks){
                        if(sc.skipCap < nBlocks){
                            sc.skip.reset(new bool[nBlocks]);
                            sc.skipCap = nBlocks;
                        }
                        for(uint64_t k = 0; k < nBlocks; k++) sc.skip[k] = k < first || k >= last;
                        // (a chunk the mask does not fit is decoded whole below)
                        if(blosc2_set_maskout(dctx, sc.skip.get(), (int)nBlocks) == 0){
                            done = blosc2_decompress_ctx(dctx, src, (int32_t)len, dst, (int32_t)sB) == (int)sB;
                        }
                    }
                }
            }
            if(!done){
                const int n = useCtx || own ? blosc2_decompress_ctx(dctx, src, (int32_t)len, dst, (int32_t)sB)
                                            : blosc2_decompress(src, (int32_t)len, dst, (int32_t)sB);
                decodedOk = n >= 0;
                if(decodedOk) made = (uint64_t)n;
            }
        }
        else if(compressor == "gzip"){
            // gzip or zlib streams (header detected), possibly several gzip members
            uint64_t used = 0;
            made = 0;
            decodedOk = len > 0;
            while(decodedOk && used < (uint64_t)len){
                z_stream stream;
                memset(&stream, 0, sizeof(stream));
                uncErr = inflateInit2(&stream, 32);
                if(uncErr != Z_OK){
                    decodedOk = false;
                    break;
                }
                stream.next_in = const_cast<uint8_t*>(src)+used;
                stream.avail_in = (uInt)(len-used);
                stream.next_out = dst+made;
                stream.avail_out = (uInt)(sB-made);
                uncErr = inflate(&stream, Z_NO_FLUSH);
                used = (uint64_t)len-stream.avail_in;
                made = sB-stream.avail_out;
                inflateEnd(&stream);
                decodedOk = uncErr == Z_STREAM_END;
            }
        }
        if(!decodedOk){
            fail("Decompression error. Error code: "+std::to_string(uncErr)+" ChunkName: "+
                 Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
        }
        else if(made != sB){
            fail("Decompression error: the chunk decompressed to "+std::to_string(made)+" bytes instead of "+std::to_string(sB)+
                 ". ChunkName: "+Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
            return false;
        }
        return decodedOk;
    };
    // Copy the part of a decoded chunk inside the read region (and inside [lo, hi) of
    // the output's axis sAxis, when given) into the output: contiguous runs for chunks
    // in the output's order, a tiled transpose otherwise. chunkData holds the chunk's
    // decoded bytes from byte offset on.
    auto copyChunkAt = [&](const uint8_t* chunkData, const uint64_t offset, const std::vector<uint64_t> &cAV,
                           std::vector<uint64_t> &boxExt, const int64_t sAxis, const uint64_t sLo, const uint64_t sHi){
        uint64_t srcOff = 0, dstOff = 0;
        for(uint64_t d = 0; d < nDims; d++){
            const uint64_t b = cAV[d]*Zarr.get_chunks(d);
            uint64_t lo = std::max(b, startCoords[d]);
            uint64_t hi = std::min(b+Zarr.get_chunks(d), endCoords[d]);
            if((int64_t)d == sAxis){
                lo = std::max(lo, startCoords[d]+sLo);
                hi = std::min(hi, startCoords[d]+sHi);
            }
            if(hi <= lo) return;
            boxExt[d] = hi-lo;
            srcOff += (lo-b)*chunkStrides[d];
            dstOff += (lo-startCoords[d])*outStrides[d];
        }
        copyBoxND(bytes, chunkData+(srcOff*bytes-offset), (uint8_t*)zarrArr+dstOff*bytes,
                  boxExt, chunkStrides, outStrides, true);
    };
    auto copyChunk = [&](const uint8_t* chunkData, const std::vector<uint64_t> &cAV, std::vector<uint64_t> &boxExt,
                         const int64_t sAxis, const uint64_t sLo, const uint64_t sHi){
        copyChunkAt(chunkData, 0, cAV, boxExt, sAxis, sLo, sHi);
    };
    // When the output does not hold the fill value already (fillMissing), the chunks
    // found missing are noted, and their part of the output set to it after the read
    std::mutex missingMutex;
    std::vector<std::vector<uint64_t>> missing;
    auto noteMissing = [&](const std::vector<uint64_t> &cAV){
        if(!fillMissing) return;
        std::lock_guard<std::mutex> g(missingMutex);
        missing.push_back(cAV);
    };
    auto fillChunk = [&](const std::vector<uint64_t> &cAV, std::vector<uint64_t> &boxExt){
        uint64_t dstOff = 0;
        for(uint64_t d = 0; d < nDims; d++){
            const uint64_t b = cAV[d]*Zarr.get_chunks(d);
            const uint64_t lo = std::max(b, startCoords[d]);
            const uint64_t hi = std::min(b+Zarr.get_chunks(d), endCoords[d]);
            if(hi <= lo) return;
            boxExt[d] = hi-lo;
            dstOff += (lo-startCoords[d])*outStrides[d];
        }
        fillBoxND(bytes, (uint8_t*)zarrArr+dstOff*bytes, boxExt, outStrides, fillMissing);
    };
    // A chunk's stored bytes: at most its decoded size and a codec's overhead (when that
    // is small enough for the pool to keep)
    const uint64_t storedRoom = sB+sB/128+4096 <= (1 << 20) ? sB+sB/128+4096 : 0;
    // A thread's buffers and decoders from the pool: a one-thread blosc decoder (with
    // contexts) and a zstd decoder as the array needs
    auto takeScratch = [&]() -> std::unique_ptr<ReadScratch> {
        std::unique_ptr<ReadScratch> sc = readScratchPool.take(omp_get_thread_num());
        sc->shardIndex.resize(2*nInner+1);
        if(compressor == "blosc" && useCtx && !sc->dctx) sc->dctx = blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS);
        if(compressor == "zstd" && !sc->zctx) sc->zctx = ZSTD_createDCtx();
        return sc;
    };

    // The output's slowest axis (more than one element thick)
    int64_t outSlow = 0;
    for(int64_t j = (int64_t)nDims-1; j >= 0; j--) if(readShape[outOrder[j]] > 1){ outSlow = (int64_t)outOrder[j]; break; }
    // Big blosc chunks whose slices run along the output's slowest axis are decoded a part
    // (a few blocks, whole slices) at a time into a small buffer, and each part copied out
    // while it is in the cache. Decoded whole, they went through memory twice more, into
    // buffers of their size that every call faulted in again, which made reads take up to
    // 1.9 times as long (reads of a few chunks up to 3 times). (A chunk whose slices run
    // along a faster axis of the output is copied with a tiled transpose, which a part at
    // a time would spread over every page of its box.)
    const bool fusable = compressor == "blosc" && useCtx && sB >= bigChunk && nDims > 0 &&
                         sliceBytes < sB && (int64_t)sliceAxis == outSlow;
    // The unit a fusable chunk (len stored bytes at src) is decoded in: whole blocks that
    // hold whole slices, at most 1 MB, and blosc's item size, which ranges are counted in.
    // Returns 0 for a chunk that is to be decoded whole, among them one with blosc2's own header (see
    // bloscExtended), one stored as it is (memcpyed) whose size is not a chunk's and the header's, and one too short
    // for the table of its blocks: blosc2 checks those only when it decodes whole (the table's for shuffled chunks),
    // and parts of them were read from past the end of the chunk's bytes.
    auto fusedUnit = [&](const uint8_t* src, const int64_t len, uint64_t &typesize) -> uint64_t {
        int32_t nbytes = 0, cbytes = 0, blocksize = 0;
        size_t ts = 0;
        int flags = 0;
        if(len < BLOSC_MIN_HEADER_LENGTH || blosc2_cbuffer_sizes(src, &nbytes, &cbytes, &blocksize) < 0 ||
           (uint64_t)nbytes != sB || blocksize <= 0) return 0;
        if(bloscExtended(src, len) || bloscDelta(src, len) ||
           ((src[BLOSC2_CHUNK_FLAGS] & BLOSC_MEMCPYED) && (uint64_t)cbytes != sB+BLOSC_MIN_HEADER_LENGTH)) return 0;
        if(!(src[BLOSC2_CHUNK_FLAGS] & BLOSC_MEMCPYED) &&
           (uint64_t)len < BLOSC_MIN_HEADER_LENGTH+4*((sB+(uint64_t)blocksize-1)/(uint64_t)blocksize)) return 0;
        blosc1_cbuffer_metainfo(src, &ts, &flags);
        const uint64_t bs = (uint64_t)blocksize;
        uint64_t a = bs, b = sliceBytes;
        while(b){
            const uint64_t t = a%b;
            a = b;
            b = t;
        }
        const uint64_t unit = bs/a*sliceBytes;
        if(ts == 0 || bs%ts != 0 || sB%ts != 0 || unit > (1 << 20)) return 0;
        typesize = ts;
        return unit;
    };
    // Decode a fusable chunk's slices [s0, s1) a part at a time (about 256 KB of whole
    // units) and copy each part into the output; a sparse read leaves out parts that are
    // all zeros. The parts start on blocks: blosc (2.23 to at least 3.3.6) returns the
    // next block for a range that starts inside a block and is one block long. With spread,
    // the first part depends on it, so that threads reading chunks that share output pages
    // fault in different pages at a time (from the same part on, they raced to fault them
    // in, which made reads take up to twice as long).
    auto copyFused = [&](ReadScratch &sc, const uint8_t* src, const int64_t len, const uint64_t unit, const uint64_t typesize,
                         const std::vector<uint64_t> &cAV, std::vector<uint64_t> &boxExt, const uint64_t s0, const uint64_t s1,
                         const uint64_t spread, const std::string &subfolderName, const std::string &name) -> bool {
        const uint64_t partBytes = std::max<uint64_t>(1, (256 << 10)/unit)*unit;
        uint8_t* buf = sc.partBuffer(partBytes);
        int32_t nbytes = 0, blocksize = 0;
        blosc2_cbuffer_sizes(src, &nbytes, nullptr, &blocksize);
        sc.largestBlock = std::max<uint64_t>(sc.largestBlock, (uint64_t)blocksize);
        const uint64_t ra = s0*sliceBytes, rb = s1*sliceBytes;
        const uint64_t pa = (ra/unit)*unit, pb = std::min(sB, ((rb+unit-1)/unit)*unit);
        const uint64_t nParts = (pb-pa+partBytes-1)/partBytes;
        const uint64_t first = (((spread*0x9E3779B97F4A7C15ULL) >> 32)*nParts) >> 32;
        const uint64_t b = cAV[sliceAxis]*Zarr.get_chunks(sliceAxis);
        for(uint64_t q = 0; q < nParts; q++){
            const uint64_t ga = pa+((first+q)%nParts)*partBytes, ge = std::min(pb, ga+partBytes);
            const int n = blosc2_getitem_ctx(sc.dctx, src, (int32_t)len, (int)(ga/typesize), (int)((ge-ga)/typesize), buf, (int32_t)(ge-ga));
            if(n != (int)(ge-ga)){
                fail("Decompression error. Error code: "+std::to_string(n)+" ChunkName: "+
                     Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
                return false;
            }
            const uint64_t za = std::max(ga, ra), zb = std::min(ge, rb);
            if(zeroChunkUnc && !memcmp(zeroChunkUnc, buf+(za-ga), zb-za)) continue;
            copyChunkAt(buf, ga, cAV, boxExt, sliceAxis, b+za/sliceBytes-startCoords[sliceAxis], b+zb/sliceBytes-startCoords[sliceAxis]);
        }
        return true;
    };

    // Copy a group's chunks (groupK of them, side by side along groupAxis: decoded bytes from byte offset
    // on, at indices cAVs) into the output, a row of each in turn (and inside [lo, hi) of the output's axis
    // sAxis, when given)
    auto copyGroupAt = [&](const uint8_t* const* data, const uint64_t offset, const std::vector<uint64_t>* cAVs,
                           std::vector<uint64_t> &boxExt, const int64_t sAxis, const uint64_t sLo, const uint64_t sHi){
        const uint8_t* srcs[8];
        uint8_t* dsts[8];
        for(int64_t j = 0; j < groupK; j++){
            uint64_t srcOff = 0, dstOff = 0;
            for(uint64_t d = 0; d < nDims; d++){
                const uint64_t b = cAVs[j][d]*Zarr.get_chunks(d);
                uint64_t lo = std::max(b, startCoords[d]);
                uint64_t hi = std::min(b+Zarr.get_chunks(d), endCoords[d]);
                if((int64_t)d == sAxis){
                    lo = std::max(lo, startCoords[d]+sLo);
                    hi = std::min(hi, startCoords[d]+sHi);
                }
                if(hi <= lo) return;
                // (the same for each chunk of the group: they differ only along groupAxis, one element thick)
                boxExt[d] = hi-lo;
                srcOff += (lo-b)*chunkStrides[d];
                dstOff += (lo-startCoords[d])*outStrides[d];
            }
            srcs[j] = data[j]+(srcOff*bytes-offset);
            dsts[j] = (uint8_t*)zarrArr+dstOff*bytes;
        }
        copyBoxGroup(bytes, srcs, dsts, (uint64_t)groupK, boxExt, chunkStrides, outStrides, groupRow);
    };
    // A group of fusable chunks (stored bytes src, len of them, all decoded in units of unit bytes with
    // item size typesize), as copyFused copies one: the same part of each decoded in turn, then the parts
    // copied together
    auto copyFusedGroup = [&](ReadScratch &sc, const uint8_t* const* src, const int64_t* len, const uint64_t unit,
                              const uint64_t typesize, const std::vector<uint64_t>* cAVs, std::vector<uint64_t> &boxExt,
                              const uint64_t s0, const uint64_t s1, const uint64_t spread, const std::string* subs,
                              const std::string* const* names) -> bool {
        const uint64_t partBytes = std::max<uint64_t>(1, (256 << 10)/unit)*unit;
        const uint8_t* parts[8];
        uint8_t* bufs[8];
        for(int64_t j = 0; j < groupK; j++){
            bufs[j] = sc.groupBuffer(3*(size_t)j+2, partBytes, partBytes);
            parts[j] = bufs[j];
            int32_t nbytes = 0, blocksize = 0;
            blosc2_cbuffer_sizes(src[j], &nbytes, nullptr, &blocksize);
            sc.largestBlock = std::max<uint64_t>(sc.largestBlock, (uint64_t)blocksize);
        }
        const uint64_t ra = s0*sliceBytes, rb = s1*sliceBytes;
        const uint64_t pa = (ra/unit)*unit, pb = std::min(sB, ((rb+unit-1)/unit)*unit);
        const uint64_t nParts = (pb-pa+partBytes-1)/partBytes;
        const uint64_t first = (((spread*0x9E3779B97F4A7C15ULL) >> 32)*nParts) >> 32;
        const uint64_t b = cAVs[0][sliceAxis]*Zarr.get_chunks(sliceAxis);
        for(uint64_t q = 0; q < nParts; q++){
            const uint64_t ga = pa+((first+q)%nParts)*partBytes, ge = std::min(pb, ga+partBytes);
            const uint64_t za = std::max(ga, ra), zb = std::min(ge, rb);
            bool allZero = zeroChunkUnc != nullptr;
            for(int64_t j = 0; j < groupK; j++){
                const int n = blosc2_getitem_ctx(sc.dctx, src[j], (int32_t)len[j], (int)(ga/typesize), (int)((ge-ga)/typesize),
                                                 bufs[j], (int32_t)(ge-ga));
                if(n != (int)(ge-ga)){
                    fail("Decompression error. Error code: "+std::to_string(n)+" ChunkName: "+
                         Zarr.get_fileName()+"/"+subs[j]+"/"+*names[j]+"\n");
                    return false;
                }
                if(allZero && memcmp(zeroChunkUnc, bufs[j]+(za-ga), zb-za)) allZero = false;
            }
            if(allZero) continue;
            copyGroupAt(parts, ga, cAVs, boxExt, sliceAxis, b+za/sliceBytes-startCoords[sliceAxis], b+zb/sliceBytes-startCoords[sliceAxis]);
        }
        return true;
    };

    // Big zstd chunks (the zstd codec itself) whose slices run along the output's slowest
    // axis are decoded a part (whole slices, about 256 KB) at a time with zstd's streaming
    // decoder, up to the last slice the region needs, and each part copied out while it is
    // in the cache. Decoded whole, they went through memory twice more, into buffers of
    // their size that every call faulted in again, which made region reads up to 1.2 times
    // as long, and the buffers held them to fewer threads. Only a chunk of one frame (all of
    // its bytes) that says it decodes to a chunk's bytes, as cpp-zarr and other Zarr writers
    // write them; one that does not say is decoded to its end, and others whole
    // (which reports any that do not decode to a chunk's bytes, as before). A chunk decoded
    // to its end is checked as one decoded whole is: its size, and its checksum if it has
    // one; past a region's last slice it is not decoded.
    const bool zstdFusable = compressor == "zstd" && sB >= bigChunk && nDims > 0 && sliceBytes < sB && (int64_t)sliceAxis == outSlow;
    // How a chunk (len stored bytes at src) is decoded: 0 whole, 1 a part at a time up to the
    // region's last slice, 2 a part at a time to its end
    auto zstdStreamed = [&](const uint8_t* src, const int64_t len) -> int {
        if(ZSTD_findFrameCompressedSize(src, (size_t)len) != (size_t)len) return 0;
        const unsigned long long n = ZSTD_getFrameContentSize(src, (size_t)len);
        return n == sB ? 1 : n == ZSTD_CONTENTSIZE_UNKNOWN ? 2 : 0;
    };
    auto copyZstdStream = [&](ReadScratch &sc, const uint8_t* src, const int64_t len, const bool toEnd,
                              const std::vector<uint64_t> &cAV, std::vector<uint64_t> &boxExt, const uint64_t s0, const uint64_t s1,
                              const std::string &subfolderName, const std::string &name) -> bool {
        auto bad = [&](const std::string &why){
            fail("Decompression error ("+why+"). ChunkName: "+Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
            return false;
        };
        const uint64_t partBytes = std::max<uint64_t>(1, (256 << 10)/sliceBytes)*sliceBytes;
        uint8_t* buf = sc.partBuffer(partBytes);
        ZSTD_DCtx_reset(sc.zctx, ZSTD_reset_session_only);
        ZSTD_inBuffer in = {src, (size_t)len, 0};
        const uint64_t ra = s0*sliceBytes, rb = s1*sliceBytes, until = toEnd ? sB : rb;
        const uint64_t b = cAV[sliceAxis]*Zarr.get_chunks(sliceAxis);
        size_t r = 1;
        for(uint64_t ga = 0; ga < until; ga += partBytes){
            const uint64_t ge = std::min(sB, ga+partBytes);
            ZSTD_outBuffer out = {buf, (size_t)(ge-ga), 0};
            while(out.pos < out.size){
                const size_t inBefore = in.pos, outBefore = out.pos;
                r = ZSTD_decompressStream(sc.zctx, &out, &in);
                if(ZSTD_isError(r)) return bad(ZSTD_getErrorName(r));
                if(in.pos == inBefore && out.pos == outBefore) return bad("the chunk ends early");
            }
            const uint64_t za = std::max(ga, ra), zb = std::min(ge, rb);
            if(zb <= za) continue;
            if(zeroChunkUnc && !memcmp(zeroChunkUnc, buf+(za-ga), zb-za)) continue;
            copyChunkAt(buf, ga, cAV, boxExt, sliceAxis, b+za/sliceBytes-startCoords[sliceAxis], b+zb/sliceBytes-startCoords[sliceAxis]);
        }
        // Decoded to its end, the frame must end there (and its checksum match)
        if(until == sB){
            uint8_t more = 0;
            while(r != 0){
                ZSTD_outBuffer out = {&more, 1, 0};
                const size_t inBefore = in.pos;
                r = ZSTD_decompressStream(sc.zctx, &out, &in);
                if(ZSTD_isError(r)) return bad(ZSTD_getErrorName(r));
                if(out.pos > 0) return bad("the chunk decodes to more than a chunk's bytes");
                if(r != 0 && in.pos == inBefore) return bad("the chunk ends early");
            }
        }
        return true;
    };

    // Reading ahead on network storage. A thread reads one chunk at a time, and there its reads
    // mostly wait for the server (the kernel itself reads ahead 128 KB a file), so a call keeps
    // about as many reads in flight as it has threads. Both ways below read ahead up to
    // CPPZARR_READ_AHEAD_MB (4) MB a thread (0: neither reads ahead; shards half as far while the
    // process's reads have more than 16 threads, see below): of a shard's stored bytes, or of chunk
    // files, counted at their chunks' size.
    // - Shards, in calls of 2 to 5 threads (see aheadInShard): once a thread finds its shard's
    //   bytes come from the server (its index read, or its first read of the shard's chunks, took
    //   long), it asks the kernel to read its next chunks of the shard ahead, and reads and decodes
    //   them one at a time as before. This takes the place of the read-ahead of whole shards there,
    //   but for inner chunks of 1 MiB or more: there a thread's few chunks in flight kept fewer reads
    //   going than the whole shard's, and cold regions of shards of 4 MiB inner chunks read from
    //   three NFS servers with 1-4 threads took 1.14-1.41 times as long. (A call of one thread,
    //   whose next chunks are its region's part of the shard, still asks for that whole part: a
    //   6x64x140x400x2 region read with one thread, its shards' indexes cached and their chunks not,
    //   took 1.06-1.16 times as long from three NFS servers asking a thread's 4 MB at a
    //   time. Calls of more threads keep enough reads going: a hypercube read cold from two
    //   NFS servers with 6-8 threads took 1.04-1.08 times as long reading ahead, and from a third as
    //   long.)
    // - Chunk files (unsharded arrays, in calls of up to 8 threads with at least 8 chunks a thread,
    //   see readFilesAhead): the read pool opens and reads a thread's next files, in
    //   pieces of up to CPPZARR_READ_PIECE_MB (1) MB, while the thread decodes the ones before:
    //   up to CPPZARR_READS of the process's reads at once (0: none read ahead). By default 64
    //   for a process that may use all of its node's CPUs, and its share of 64 for one that may
    //   use fewer (see processCpuShare), but at least two for each of the call's threads:
    //   processes that share a node share its storage too. 48 one-CPU PetaKit5D tasks reading
    //   from one NFS server with 64 reads each wrote 1.12 times as slow as with 1.7.3 (with 2
    //   reads each 1.04 times) and read as fast either way; and a process with 1 to 8 of a
    //   24-core node's CPUs read arrays of chunk files from three NFS servers as fast
    //   with its share (3 to 21 reads) as with 64. With more threads, calls already kept enough
    //   reads going: reading ahead made them up to 1.4 times as slow.
    // Batches of 32 and 128 random hypercubes (1024 inner chunks of 128 KiB in a
    // shard each) read cold from an NFS server on a B200's 16 cores, 2 threads a read (read_zarr_batch),
    // took 1.6-2.1 times less time than without reading ahead (17-22 GiB/s, more than at 64
    // threads), batches of single time points as long. Cold reads of a 1536x1536x512 array of zstd
    // chunks of 64^3 (files) from three NFS servers took 1.9-3.1 times less time at 1
    // thread and 1.3-1.6 at 8 (256^3: 1.4-1.8 at 1), and with the files in the page cache 1.2-1.8
    // times less (the pool's opens of them, each asking the server, overlap).
    // Neither reads ahead while the process's reads (this one's and others' at the same time) have
    // more than CPPZARR_READ_AHEAD_THREADS (64) threads: then a thread that finds its shard cold
    // reads it as without this (see readAheadShard), and threads already reading ahead stop asking
    // (read_zarr_batch then also splits a batch as 1.7.3 did, into reads of more threads each). One
    // process reading those hypercubes from that server in batches of 32 (16 reads at once) with a B200
    // node's cores, reading ahead, read them 2.0-2.8 times as fast as 1.7.3's reads with 32-48
    // threads and 1.45 times with 64, but 0.57-0.85 times as fast with 72-128; with every core of
    // 24- and 48-core nodes 1.7-2.6 times as fast. And shards are read ahead half as far while the
    // process's reads have more than 16 threads: two processes of 64 threads on a B200 node read
    // them in batches of 32 0.85 times as fast as without reading ahead (0.76-1.13 times, run to
    // run) and 1.18 times with half as far, where one process of 16 threads read them 3.4-4.0 times
    // as fast as 1.7.3's reads, and 3.2-3.6 with half as far.
    int readThreads = 0;
    #ifdef __linux__
    // (this call's threads counted among the process's reads' while it reads)
    struct ActiveReads {
        const int64_t n;
        explicit ActiveReads(const int64_t k) : n(k) { noteReadThreads(activeReadThreads.fetch_add(n)+n); }
        ~ActiveReads(){ activeReadThreads.fetch_sub(n); }
    } activeReads(numWorkers);
    const uint64_t readAheadBytes = foundOnce([](){
        const char* e = std::getenv("CPPZARR_READ_AHEAD_MB");
        return envBytes(e && *e ? std::atof(e) : 4.0, 1 << 20);
    });
    if(!Zarr.get_shard() && numWorkers <= 8 && nItems >= 8*(int64_t)numWorkers && readAheadBytes > 0 && fewReadThreads() && !fdsShort()){
        const int asked = foundOnce([](){
            const char* e = std::getenv("CPPZARR_READS");
            return e && *e ? std::max(0, std::atoi(e)) : -1;
        });
        const int wanted = asked >= 0 ? asked : std::min(64, std::max(2*(int)numWorkers, (int)std::lround(64.0*processCpuShare())));
        if(wanted > 0 && arrayOnNetwork(Zarr.get_fileName())) readThreads = wanted;
    }
    if(fewThreads && numWorkers >= 2 && sB < (1 << 20) && readAheadBytes > 0 && arrayOnNetwork(Zarr.get_fileName()))
        aheadBudget = readAheadBytes;
    #endif
    auto readFilesAhead = [&](const int32_t team, WorkRanges &work){
    #ifdef __linux__
        const uint64_t aheadBytes = std::max<uint64_t>(4096, readAheadBytes);
        const uint64_t piece = foundOnce([](){
            const char* e = std::getenv("CPPZARR_READ_PIECE_MB");
            return std::max<uint64_t>(4096, envBytes(e && *e ? std::atof(e) : 1.0, 1 << 20));
        });
        // The buffer of each file of a run the pool reads is made on the reading thread (see start), as
        // big as a chunk file of the array can be (as storedRoom), so that the pool's threads only
        // read into it: glibc gives each thread its own malloc
        // arena, and the arenas kept the buffers the pool's threads had made and freed. A process
        // of 8 threads that read an array of 256^3 chunk files 20 times from one of three NFS
        // servers then peaked at 4.1-4.3 GB, against 1.7 GB with 1.7.3 (now 1.8 GB), and a 4-CPU
        // PetaKit5D task at 2.9-3.0 GB instead of 2.3 GB. The buffers are kept for later calls,
        // within a cap (see ReadScratch). (A file bigger than that, not one a Zarr writer makes,
        // still gets a buffer its size from whichever thread reads it.)
        const uint64_t fileRoom = sB+sB/128+4096;
        // Whether the pool reads a thread's next run of files (true) or only opens them (which on NFS
        // asks the server) while the thread reads them itself, one after another into one buffer: the
        // pool reads them while they come from the server (a read of the thread's last run waited for
        // its data, or it has had none), and from the page cache only while the process's reads leave
        // CPUs to spare (fewer threads lately than three quarters of the CPUs it may use), in a call of
        // one thread, where a thread has much to read (64 or more of the call's files, or 16 MB or more
        // of them, as counted) or where the files are small (chunks under 256 KB, which take less time
        // to decode than to open): the pool's copies then run on CPUs that would otherwise wait. Copied
        // ahead by the pool on the CPUs that decode, the copies took longer, and the files had left the
        // CPU's caches by the time they were decoded: warm reads of 256^3 chunk files from NFS with one
        // thread on one CPU took 1.05 times as long as without reading ahead (on two CPUs 0.85 times);
        // with every CPU busy, 24 and 48 one-thread reads at once of 1x64^3 regions of an array of 64^3
        // chunk files (read_zarr_batch, or a pool of threads; 8 files a read) took 1.07-1.20 times as
        // long as 1.7.3's from NFS storage read by the pool, and 0.82-1.06 times opened by it; and with
        // CPUs to spare, reads of 128x256x256 regions of it with 4 and 8 threads (about 19 and 10 files
        // a thread) took 1.13-1.37 times as long from two NFS servers read by the pool, and 0.88-1.11
        // times opened by it in runs half as long.
        // (The count of threads of the moment missed most busy CPUs: see recentReads.) A read that waits
        // for its data has the thread read ahead again.
        const int64_t allowedCpus = foundOnce([]() -> int64_t { return std::max<int64_t>(1, std::llround(processCpuShare()*std::max(1u, std::thread::hardware_concurrency()))); });
        const double threadFiles = (double)nItems/(double)std::max<int32_t>(1, team);
        const bool much = team <= 1 || sB < (256 << 10) || threadFiles >= 64 || threadFiles*(double)std::max<uint64_t>(sB, 4096) >= (16 << 20);
        auto poolReads = [&](const ReadScratch &sc) -> bool {
            return !sc.warm || (much && 4*recentReads() < 3*allowedCpus);
        };
        // A thread's next run (false when it has no files left): its next file and those after it in
        // its block, up to aheadBytes (as counted; half as many for a run the pool only opens) or 16
        // files, and in a call of several threads, of chunks of 256 KB or more, at most half of what is
        // left of the thread's block, so that threads that run out of work can still take some of it
        // (the files of a run cannot be taken by others: claimed whole, the 8-thread reads of such
        // regions took 1.2 times as long from the page cache, on NFS storage). A run the pool only opens,
        // in such a call with fewer than 16 files a thread, is one file: the pool opens a thread's next
        // file while it reads and decodes the one before, and others can take the rest of its block. (In
        // runs of up to 4 files, 8-thread reads of 128x256x256 regions of an array of 64^3 lz4 chunk
        // files from the page cache, 9-10 files a thread, took 1.06-1.09 times as long as 1.7.3's from an
        // NFS server: each open asks the server, and with more of them at once each took about 250 us
        // instead of 80, while threads that had run out of work waited for the others' runs.)
        const bool fewEach = team > 1 && sB >= (256 << 10) && threadFiles < 16;
        auto claim = [&](FileRun &r, const int w, const bool openOnly) -> bool {
            const uint64_t budget = openOnly ? std::max<uint64_t>(4096, aheadBytes/2) : aheadBytes;
            r.count = 0;
            int64_t it = work.next(w);
            if(it < 0) return false;
            int64_t mostHere = FileRun::most;
            if(team > 1 && sB >= (256 << 10)) mostHere = std::min<int64_t>(mostHere, std::max<int64_t>(1, (work.ownEnd(w)-it+1)/2));
            if(openOnly && fewEach) mostHere = 1;
            r.first = it;
            uint64_t bytes = 0;
            while(true){
                const int64_t k = r.count;
                r.make(k);
                const std::string &name = Zarr.get_chunkNames(listIndex(it));
                r.cav[k] = Zarr.get_chunkAxisVals(name);
                r.name[k] = &name;
                r.path[k] = Zarr.get_fileName()+"/"+Zarr.get_subfoldersString(r.cav[k])+"/"+Zarr.chunkKey(name);
                r.len[k] = -1;
                r.fds[k].reset();
                r.waited[k].store(false, std::memory_order_relaxed);
                r.count++;
                bytes += std::max<uint64_t>(sB, 4096);
                if(bytes >= budget || r.count >= mostHere) break;
                it = work.nextOwn(w);
                if(it < 0) break;
            }
            return true;
        };
        // A run's files read by the pool: each opened, and read whole into its own buffer (a big one
        // in pieces at once, closed after the last); a file that is not there was never written (as in
        // the other reads), one that cannot be opened for another reason is an error (see
        // missingOnOpen). A file whose reading the thread started first (see useRun) is left
        // to it. Or only opened by the pool (openOnly), but for the first file of a call's first run,
        // which the thread opens itself at once rather than wait for the pool to come to it: with every
        // CPU busy, the pool's opens of those made 24 one-thread reads at once of 8 files each (see
        // poolReads) take 1.05-1.24 times as long from NFS storage. The files of the runs after it the
        // pool opens while the thread decodes the run before (opened by the thread, the first of each
        // made warm reads of whole arrays with one thread on one CPU take up to 1.27 times as long).
        // (The descriptors it holds for the threads are capped: see parkedFdsCap.)
        auto start = [&](FileRun &r, const bool openOnly, const bool first){
            r.openOnly = openOnly;
            const int64_t parkCap = openOnly ? parkedFdsCap() : 0;
            if(!openOnly) for(int64_t k = 0; k < r.count; k++) r.reserve(k, fileRoom);
            for(int64_t k = 0; k < r.count; k++){
                r.taken[k].store(false, std::memory_order_relaxed);
                r.good[k].store(true, std::memory_order_relaxed);
                r.left[k].store(1, std::memory_order_relaxed);
                r.openErr[k].store(0, std::memory_order_relaxed);
                r.again[k].store(false, std::memory_order_relaxed);
            }
            for(int64_t k = fdsShort() ? r.count : openOnly && first ? 1 : 0; k < r.count; k++){
                FileRun* const rp = &r;
                Pending* const pend = &r.pend;
                const std::string* const path = &r.path[k];
                const uint64_t pc = piece;
                const int threads = readThreads;
                // (each read ends twice: for the item, and for the run)
                rp->pend.add(1);
                auto job = [rp, pend, k, path, pc, threads, openOnly, parkCap]{
                    // (while descriptors are short, and past the cap on those it holds, the file is left to
                    // the thread)
                    if(fdsShort()){
                        pend->done(true);
                        return;
                    }
                    if(openOnly && parkedFds.fetch_add(1, std::memory_order_relaxed) >= parkCap){
                        parkedFds.fetch_sub(1, std::memory_order_relaxed);
                        pend->done(true);
                        return;
                    }
                    if(!rp->take(k)){
                        if(openOnly) parkedFds.fetch_sub(1, std::memory_order_relaxed);
                        pend->done(true);
                        return;
                    }
                    bool ok = false;
                    try{
                        errno = 0;
                        const int fd = openRetrying(path->c_str(), O_RDONLY | O_CLOEXEC);
                        const int e = fd >= 0 ? 0 : errno;
                        std::shared_ptr<FdCloser> f;
                        try{
                            f = std::make_shared<FdCloser>(fd);
                        }
                        catch(...){
                            if(fd >= 0) ::close(fd);
                            if(openOnly) parkedFds.fetch_sub(1, std::memory_order_relaxed);
                            throw;
                        }
                        if(openOnly){
                            if(fd >= 0) f->parked = true;
                            else parkedFds.fetch_sub(1, std::memory_order_relaxed);
                        }
                        struct stat st;
                        if(f->fd < 0){
                            // (out of descriptors, the process's or the system's: the thread opens the file
                            // itself, see useRun)
                            if(e == EMFILE || e == ENFILE){
                                fdsShortAt.store(nowNs(), std::memory_order_relaxed);
                                rp->again[k].store(true, std::memory_order_relaxed);
                                ok = true;
                            }
                            else{
                                ok = missingOnOpen(*path, e);
                                if(!ok) rp->openErr[k].store(e ? e : EIO, std::memory_order_relaxed);
                            }
                        }
                        else if(fstat(f->fd, &st) == 0){
                            const uint64_t n = st.st_size > 0 ? (uint64_t)st.st_size : 0;
                            rp->len[k] = (int64_t)n;
                            ok = true;
                            if(openOnly) rp->fds[k] = f;
                            else{
                                uint8_t* const dst = rp->room(k, n);
                                for(uint64_t p = pc; p < n && ok; p += pc){
                                    const uint64_t m = std::min(pc, n-p);
                                    rp->left[k].fetch_add(1, std::memory_order_relaxed);
                                    pend->add(1);
                                    try{
                                        ioPool().run(threads, [f, dst, p, m, pend, rp, k]{
                                            const long w0 = threadWaits();
                                            const bool good = readFully(f->fd, dst+p, m, p);
                                            if(threadWaits() != w0) rp->waited[k].store(true, std::memory_order_relaxed);
                                            rp->ended(k, good);
                                            pend->done(good);
                                        });
                                    }
                                    catch(...){
                                        rp->ended(k, false);
                                        pend->done(false);
                                        ok = false;
                                    }
                                }
                                const long w0 = threadWaits();
                                ok = readFully(f->fd, dst, std::min(pc, n), 0) && ok;
                                if(threadWaits() != w0) rp->waited[k].store(true, std::memory_order_relaxed);
                            }
                        }
                    }
                    catch(...){
                        ok = false;
                    }
                    rp->ended(k, ok);
                    pend->done(ok);
                };
                try{
                    ioPool().run(readThreads, std::move(job));
                }
                catch(...){
                    // (never queued: the thread reads the file when it gets to it)
                    r.pend.done(true);
                }
            }
        };
        // A file of a run read by the thread itself, whole (into its own buffer, for a run whose files
        // the pool only opens: fd, the descriptor the pool opened, or -1); false if it could not be read
        auto readHere = [&](FileRun &r, ReadScratch &sc, const int64_t k, const int fd) -> bool {
            errno = 0;
            FdCloser f(fd >= 0 ? -1 : openRetrying(r.path[k].c_str(), O_RDONLY | O_CLOEXEC));
            int e = f.fd >= 0 ? 0 : errno;
            // (out of descriptors: the pool opens no more files (see fdsShort), and once this thread's runs
            // have no reads of the pool left, the file is opened again, up to 10 times 1 ms apart, as the
            // pool's reads of other threads end)
            for(int tries = 0; fd < 0 && f.fd < 0 && (e == EMFILE || e == ENFILE) && tries < 10; tries++){
                fdsShortAt.store(nowNs(), std::memory_order_relaxed);
                for(FileRun &x : sc.ahead) waitFor([&]{ return x.pend.idle(); }, []{ return false; });
                if(tries) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                errno = 0;
                f.fd = openRetrying(r.path[k].c_str(), O_RDONLY | O_CLOEXEC);
                e = f.fd >= 0 ? 0 : errno;
            }
            const int d = fd >= 0 ? fd : f.fd;
            if(d < 0){
                if(missingOnOpen(r.path[k], e)) return true;
                r.openErr[k].store(e ? e : EIO, std::memory_order_relaxed);
                return false;
            }
            uint64_t n = (uint64_t)std::max<int64_t>(0, r.len[k]);
            if(fd < 0){
                struct stat st;
                if(fstat(d, &st) != 0) return false;
                n = st.st_size > 0 ? (uint64_t)st.st_size : 0;
            }
            uint8_t* const dst = r.openOnly ? sc.ownBuffer(n, fileRoom) : r.room(k, n);
            r.len[k] = (int64_t)n;
            const long w0 = threadWaits();
            const bool ok = readFully(d, dst, n, 0);
            if(threadWaits() != w0) r.waited[k].store(true, std::memory_order_relaxed);
            return ok;
        };
        // A run's chunks decoded and copied in turn, each once its file has been read, as the other
        // reads do (see below): a file the pool has not started reading by then the thread reads
        // itself rather than wait for a thread of the pool to come to it (which for files the page
        // cache holds, each opened soon, took longer than reading them one after another); false
        // after an error
        auto useRun = [&](FileRun &r, ReadScratch &sc, uint8_t* &decoded, std::vector<uint64_t> &boxExt) -> bool {
            for(int64_t k = 0; k < r.count && !err; k++){
                if(r.take(k)) r.ended(k, readHere(r, sc, k, -1));
                r.await(k);
                // (a file the pool could not open for want of descriptors: opened here, an error only if
                // this open fails too, so that a process near its limit reads as without the pool)
                if(r.again[k].load(std::memory_order_relaxed)){
                    r.again[k].store(false, std::memory_order_relaxed);
                    if(!readHere(r, sc, k, -1)) r.good[k].store(false, std::memory_order_relaxed);
                }
                // (a file the pool only opened)
                if(r.fds[k]){
                    const std::shared_ptr<FdCloser> f = std::move(r.fds[k]);
                    if(r.good[k].load(std::memory_order_relaxed) && !readHere(r, sc, k, f->fd)) r.good[k].store(false, std::memory_order_relaxed);
                }
                if(!r.good[k].load(std::memory_order_relaxed)){
                    const int e = r.openErr[k].load(std::memory_order_relaxed);
                    if(e) fail("The chunk file "+r.path[k]+" could not be opened ("+openFailure(e)+")\n");
                    else fail("The chunk file "+r.path[k]+" could not be read (it may be damaged, or not match the array's metadata)\n");
                    return false;
                }
                const std::vector<uint64_t> &cAV = r.cav[k];
                if(r.len[k] < 0){
                    noteMissing(cAV);
                    continue;
                }
                const std::string &name = *r.name[k];
                const std::string subfolderName = Zarr.get_subfoldersString(cAV);
                const uint8_t* stored = r.openOnly ? sc.own.get() : r.buf[k].get();
                int64_t fileLen = r.len[k];
                // A crc32c codec's checksum follows the chunk's bytes
                if(chunkChecksum){
                    uint32_t storedCrc = 0;
                    if(fileLen >= 4) memcpy(&storedCrc, stored+fileLen-4, 4);
                    if(fileLen < 4 || storedCrc != crc32c(stored, (size_t)fileLen-4)){
                        fail("The chunk "+r.path[k]+" does not match its checksum (it may be damaged)\n");
                        return false;
                    }
                    fileLen -= 4;
                }
                if(compressor == "none" && fileLen != (int64_t)sB){
                    fail("Uncompressed chunk is "+std::to_string(fileLen)+" bytes instead of "+std::to_string(sB)+
                         ". ChunkName: "+Zarr.get_fileName()+"/"+subfolderName+"/"+name+"\n");
                    return false;
                }
                uint64_t from = 0, to = sB, typesize = 0;
                bytesInRegion(cAV, from, to);
                const uint64_t unit = fusable ? fusedUnit(stored, fileLen, typesize) : 0;
                if(unit){
                    if(!copyFused(sc, stored, fileLen, unit, typesize, cAV, boxExt, from/sliceBytes, to/sliceBytes, (uint64_t)(r.first+k),
                                  subfolderName, name)) return false;
                    continue;
                }
                const int streamed = zstdFusable ? zstdStreamed(stored, fileLen) : 0;
                if(streamed){
                    if(!copyZstdStream(sc, stored, fileLen, streamed == 2, cAV, boxExt, from/sliceBytes, to/sliceBytes,
                                       subfolderName, name)) return false;
                    continue;
                }
                const uint8_t* chunkData = stored;
                if(compressor != "none"){
                    if(!decoded) decoded = sc.decodedBuffer(sB);
                    if(!decodeChunkRange(sc, sc.dctx, stored, fileLen, decoded, from, to, subfolderName, name)) return false;
                    chunkData = decoded;
                }
                if(zeroChunkUnc && !memcmp(zeroChunkUnc, chunkData+from, to-from)) continue;
                copyChunk(chunkData, cAV, boxExt, -1, 0, 0);
            }
            return true;
        };
        #pragma omp parallel num_threads(numWorkers)
        {
            const LocalMemoryPolicy memoryPolicy;
            if(omp_get_thread_num() < team)
            {
                const int w = omp_get_thread_num();
                std::unique_ptr<ReadScratch> scratch;
                uint8_t* decoded = nullptr;
                std::vector<uint64_t> boxExt(nDims);
                try{
                    scratch = takeScratch();
                }
                catch(const std::exception &e){
                    fail(std::string("Read error: ")+e.what()+"\n");
                }
                if(scratch){
                    // (the pool reads a thread's next run while it decodes the one before, and the
                    // rest of a run while it decodes its first files)
                    FileRun* cur = &scratch->ahead[0];
                    FileRun* next = &scratch->ahead[1];
                    try{
                        bool own = !poolReads(*scratch);
                        bool have = !err && claim(*cur, w, own);
                        if(have) start(*cur, own, true);
                        while(have && !err){
                            own = !poolReads(*scratch);
                            const bool more = !err && claim(*next, w, own);
                            if(more) start(*next, own, false);
                            if(!useRun(*cur, *scratch, decoded, boxExt)) break;
                            // (its buffers are used again once every read of it has ended)
                            waitFor([&]{ return cur->pend.idle(); }, []{ return false; });
                            bool waited = false;
                            for(int64_t k = 0; k < cur->count; k++) waited = waited || cur->waited[k].load(std::memory_order_relaxed);
                            scratch->warm = !waited;
                            std::swap(cur, next);
                            have = more;
                        }
                    }
                    catch(const std::exception &e){
                        fail(std::string("Read error: ")+e.what()+"\n");
                    }
                    // (no read of the pool may still be writing to the buffers once they go back; and the
                    // descriptors it holds for files the thread did not come to, after an error, are closed)
                    for(FileRun &r : scratch->ahead){
                        waitFor([&]{ return r.pend.idle(); }, []{ return false; });
                        for(auto &f : r.fds) f.reset();
                    }
                    try{
                        readScratchPool.give(omp_get_thread_num(), std::move(scratch));
                    }
                    catch(const std::exception&){}
                }
            }
        }
    #else
        (void)team;
        (void)work;
    #endif
    };

    // Chunks of 1 MB or more that do not spread evenly over the threads (with contexts):
    // fewer chunks than threads, or so few more that handing out whole chunks would leave
    // threads idle for more than a fifth of the call (say 65 chunks for 48 threads, where
    // a few threads read two while the rest wait). Then every thread takes part in all of
    // the work, a group of chunks at a time. Each chunk is read by one thread, and the
    // output is copied a slab at a time (along its slowest axis), each slab from every
    // chunk in it, so that no two threads write the same pages. Fusable chunks are decoded
    // by the copies, each the parts that hold its slab; others are first decoded in pieces
    // (a blosc chunk a range of its blocks at a time). (One blosc decoder of several
    // threads per chunk started its threads in every call, which made reads of a few
    // chunks up to 27% slower, and threads that copied whole chunks raced to fault in the
    // output pages that neighboring chunks share.) Chunks that only decode whole (other
    // codecs than blosc), one thread each, take this way only when at most a quarter of
    // the threads would have one: they share out just their copies, which with more of
    // them took longer than they saved (16 zstd chunks on 48 threads 13% slower without
    // huge pages). Otherwise a chunk at a time per thread overlaps reading, decoding and
    // copying across the threads: with more chunks, and with small ones, whose uneven
    // share costs less than the threads' waiting for each other's chunks.
    const int64_t perThread = nItems > 0 ? (nItems+numWorkers-1)/numWorkers : 0;
    if(useCtx && nItems > 0 && sB >= bigChunk &&
       (compressor == "blosc" ? nItems < numWorkers || 4*perThread*(int64_t)numWorkers > 5*nItems : 4*nItems <= numWorkers)){
        // The output's slabs: whole numbers of 2 MB (huge pages) of it where possible,
        // about two per thread
        const int64_t sAxis = outSlow;
        const uint64_t extent = nDims ? readShape[sAxis] : 1;
        const uint64_t planeBytes = (nDims ? outStrides[sAxis] : 1)*bytes;
        const uint64_t planesPerPage = std::max<uint64_t>(1, ((2 << 20)+planeBytes-1)/planeBytes);
        uint64_t slab = std::max<uint64_t>(planesPerPage, (extent+2*numWorkers-1)/(2*numWorkers));
        slab = ((slab+planesPerPage-1)/planesPerPage)*planesPerPage;
        const uint64_t nSlabs = (extent+slab-1)/slab;

        // Each chunk's place in the list and its indices, in the output's order
        std::vector<int64_t> chunkF(nItems);
        std::vector<std::vector<uint64_t>> chunkAV(nItems);
        for(int64_t i = 0; i < nItems && !err; i++){
            try{
                chunkF[i] = Zarr.get_shard() ? items[i] : listIndex(i);
                chunkAV[i] = Zarr.get_chunkAxisVals(Zarr.get_chunkNames(chunkF[i]));
            }
            catch(const std::exception &e){
                fail(std::string("Read error: ")+e.what()+"\n");
            }
        }

        // A group's chunks are in slots: buffers from the pool (small chunks' buffers are
        // kept between calls), as many as the chunks of the fewest rounds of one chunk per
        // thread (33 for 65 chunks on 48 threads): more would take as long, and fault in
        // more fresh memory, which made reads up to 30% slower
        const int64_t group = (nItems+perThread-1)/perThread;
        const int64_t nGroups = (nItems+group-1)/group;
        std::vector<std::unique_ptr<ReadScratch>> slots(group);
        try{
            for(auto &sl : slots) sl = readScratchPool.take(-1);
        }
        catch(const std::exception &e){
            fail(std::string("Read error: ")+e.what()+"\n");
        }
        std::vector<uint8_t*> storedOf(nItems, nullptr), decodedOf(nItems, nullptr);
        std::vector<int64_t> storedLen(nItems, -1);
        // A chunk's pieces: its bytes in the region, [pieceFrom, pieceTo), in runs of
        // pieceStep bytes (whole blosc blocks) from pieceBase, the start of the block
        // pieceFrom is in; or all of them in one piece, for a pieceStep of 0. About two
        // pieces per thread in all.
        std::vector<uint64_t> pieceFrom(nItems, 0), pieceTo(nItems, 0), pieceBase(nItems, 0), pieceStep(nItems, 0);
        std::vector<int64_t> perChunk(nGroups);
        // Each group's reads and copies (every slab, each from the chunks in it; a copy from
        // a chunk that was never written does nothing) are handed out in contiguous blocks,
        // its pieces from a shared counter. A thread waits only for the chunks it needs:
        // read before decoding a piece of it, decoded before copying from it, and copied out
        // before reading the next group's chunk into its slot. (Waiting for all of the threads
        // between the steps also waited for any of them the system had paused, which made
        // reads under other load up to 20% slower.)
        std::vector<std::unique_ptr<WorkRanges>> readWork(nGroups), copyWork(nGroups);
        std::vector<std::vector<std::pair<uint64_t, int64_t>>> copies(nGroups);
        std::unique_ptr<std::atomic<int64_t>[]> nextPiece(new std::atomic<int64_t>[nGroups]);
        std::unique_ptr<std::atomic<int>[]> readDone(new std::atomic<int>[nItems]);
        std::unique_ptr<std::atomic<int64_t>[]> piecesLeft(new std::atomic<int64_t>[nItems]);
        std::unique_ptr<std::atomic<int64_t>[]> copiesLeft(new std::atomic<int64_t>[nItems]);
        // (in a sparse read, the pieces of a chunk that are not all zeros)
        std::unique_ptr<std::atomic<int64_t>[]> nonZero(new std::atomic<int64_t>[nItems]);
        try{
            for(int64_t g = 0; g < nGroups; g++){
                const int64_t g0 = g*group, n = std::min(group, nItems-g0);
                perChunk[g] = std::max<int64_t>(1, (2*(int64_t)numWorkers+n-1)/n);
                for(int64_t i = g0; i < g0+n; i++){
                    readDone[i].store(0);
                    piecesLeft[i].store(perChunk[g]);
                    copiesLeft[i].store(0);
                    nonZero[i].store(0);
                }
                for(uint64_t sl = 0; sl < nSlabs; sl++){
                    const uint64_t lo = startCoords.empty() ? 0 : startCoords[sAxis]+sl*slab;
                    const uint64_t hi = startCoords.empty() ? 1 : std::min(endCoords[sAxis], lo+slab);
                    for(int64_t i = g0; i < g0+n; i++){
                        if(nDims){
                            const uint64_t c = Zarr.get_chunks(sAxis), b = chunkAV[i][sAxis]*c;
                            if(b >= hi || b+c <= lo) continue;
                        }
                        copies[g].push_back({sl, i});
                        copiesLeft[i].fetch_add(1);
                    }
                }
                readWork[g].reset(new WorkRanges(numWorkers, (err || !slots.back()) ? 0 : n));
                copyWork[g].reset(new WorkRanges(numWorkers, (err || !slots.back()) ? 0 : (int64_t)copies[g].size()));
                nextPiece[g].store((err || !slots.back()) ? n*perChunk[g] : 0);
            }
        }
        catch(const std::exception &e){
            fail(std::string("Read error: ")+e.what()+"\n");
        }
        auto failed = [&]{ return err != 0; };
        // A chunk's pieces, as the chunk's read finds them: its bytes in the region, in runs
        // of whole blocks of a blosc chunk (as decodeChunkRange decodes them)
        auto setPieces = [&](const int64_t g, const int64_t i, const uint8_t* data, const int64_t len){
            uint64_t from = 0, to = sB;
            bytesInRegion(chunkAV[i], from, to);
            pieceFrom[i] = from;
            pieceTo[i] = to;
            int32_t nbytes = 0, blocksize = 0;
            if(compressor == "blosc" && len >= BLOSC_MIN_HEADER_LENGTH && !bloscDelta(data, len) &&
               blosc2_cbuffer_sizes(data, &nbytes, nullptr, &blocksize) >= 0 && (uint64_t)nbytes == sB && blocksize > 0){
                const uint64_t bs = (uint64_t)blocksize;
                const uint64_t blocks = (to+bs-1)/bs-from/bs;
                pieceBase[i] = (from/bs)*bs;
                pieceStep[i] = std::max<uint64_t>(1, (blocks+perChunk[g]-1)/perChunk[g])*bs;
            }
        };
        // Decode piece p of group g's chunks once its chunk is read (a chunk with no pieces
        // set has nothing to decode), and count it done. Returns false after an error.
        auto decodePiece = [&](ReadScratch &sc, const int64_t g, const int64_t p) -> bool {
            const int64_t i = g*group+p/perChunk[g], j = p%perChunk[g];
            if(!waitFor([&]{ return readDone[i].load(std::memory_order_acquire) != 0; }, failed)) return false;
            uint64_t a = 0, e = 0;
            if(storedLen[i] >= 0){
                if(pieceStep[i]){
                    a = std::max(pieceFrom[i], pieceBase[i]+j*pieceStep[i]);
                    e = std::min(pieceTo[i], pieceBase[i]+(j+1)*pieceStep[i]);
                }
                else if(j == 0){
                    a = pieceFrom[i];
                    e = pieceTo[i];
                }
            }
            if(e > a){
                const uint8_t* chunkData = storedOf[i];
                if(compressor != "none"){
                    if(!decodeChunkRange(sc, sc.dctx, storedOf[i], storedLen[i], decodedOf[i], a, e,
                                         Zarr.get_subfoldersString(chunkAV[i]), Zarr.get_chunkNames(chunkF[i]))) return false;
                    chunkData = decodedOf[i];
                }
                if(zeroChunkUnc && memcmp(zeroChunkUnc, chunkData+a, e-a)) nonZero[i].fetch_add(1, std::memory_order_relaxed);
            }
            piecesLeft[i].fetch_sub(1, std::memory_order_acq_rel);
            return true;
        };
        // Fusable chunks: each copy decodes the parts of its chunk that hold its slab (and
        // waits only for the chunk to be read). A chunk that cannot be decoded in parts
        // (blocks that do not hold whole slices, as with slices of 500x500 elements) is
        // decoded in pieces by the copies that need it, which until it is decoded take the
        // group's next pieces, its own or other such chunks'. (Decoded whole by the first
        // copy that needed it, while the others waited, reads of a few such chunks took up
        // to 9 times as long as of chunks that decode in parts.)
        if(fusable){
            std::vector<uint64_t> fUnit(nItems, 0), fType(nItems, 0);
            auto decodeFor = [&](ReadScratch &sc, const int64_t g, const int64_t i) -> bool {
                const int64_t nPieces = std::min(group, nItems-g*group)*perChunk[g];
                while(piecesLeft[i].load(std::memory_order_acquire) != 0){
                    const int64_t p = nextPiece[g].fetch_add(1);
                    if(p >= nPieces) return waitFor([&]{ return piecesLeft[i].load(std::memory_order_acquire) == 0; }, failed);
                    if(!decodePiece(sc, g, p)) return false;
                }
                return true;
            };
            #pragma omp parallel num_threads(numWorkers)
            {
                const LocalMemoryPolicy memoryPolicy;
                const int w = omp_get_thread_num();
                std::unique_ptr<ReadScratch> scratch;
                ShardState ss;
                std::vector<uint64_t> boxExt(nDims);
                try{
                    scratch = takeScratch();
                    ss.index = scratch->shardIndex.data();
                }
                catch(const std::exception &e){
                    fail(std::string("Read error: ")+e.what()+"\n");
                }
                for(int64_t g = 0; g < nGroups && scratch && !err; g++){
                    const int64_t g0 = g*group;
                    // 1: read the group's chunks, each into its slot once the chunk before it
                    // there has been copied out
                    for(int64_t k = readWork[g]->next(w); k >= 0 && !err; k = readWork[g]->next(w)){
                        const int64_t i = g0+k;
                        try{
                            if(g > 0 && !waitFor([&]{ return copiesLeft[i-group].load(std::memory_order_acquire) == 0; }, failed)) break;
                            const std::string &name = Zarr.get_chunkNames(chunkF[i]);
                            const std::string subfolderName = Zarr.get_subfoldersString(Zarr.get_shard() ? Zarr.chunkToShard(chunkAV[i]) : chunkAV[i]);
                            uint8_t* data = nullptr;
                            const int64_t len = readChunk(ss, name, chunkAV[i], subfolderName, [&](const uint64_t m){
                                return slots[k]->storedBuffer(m ? m : 1, storedRoom);
                            }, data, -1, -1);
                            if(len == -2) break;
                            if(len == -1) noteMissing(chunkAV[i]);
                            storedOf[i] = data;
                            storedLen[i] = len;
                            fUnit[i] = len >= 0 ? fusedUnit(data, len, fType[i]) : 0;
                            if(len >= 0 && !fUnit[i]){
                                decodedOf[i] = slots[k]->decodedBuffer(sB);
                                setPieces(g, i, data, len);
                            }
                            readDone[i].store(1, std::memory_order_release);
                        }
                        catch(const std::exception &e){
                            fail(std::string("Read error: ")+e.what()+"\n");
                            break;
                        }
                    }
                    // 2: copy the output, a slab at a time, decoding what each copy needs
                    for(int64_t k = err ? -1 : copyWork[g]->next(w); k >= 0 && !err; k = err ? -1 : copyWork[g]->next(w)){
                        const uint64_t sl = copies[g][k].first;
                        const int64_t i = copies[g][k].second;
                        try{
                            if(!waitFor([&]{ return readDone[i].load(std::memory_order_acquire) != 0; }, failed)) break;
                            if(storedLen[i] >= 0 && fUnit[i]){
                                // (the slab's slices of the chunk)
                                const uint64_t c = Zarr.get_chunks(sAxis), b = chunkAV[i][sAxis]*c;
                                const uint64_t lo = std::max(b, startCoords[sAxis]+sl*slab);
                                const uint64_t hi = std::min(std::min(b+c, endCoords[sAxis]), startCoords[sAxis]+(sl+1)*slab);
                                if(hi > lo && !copyFused(*scratch, storedOf[i], storedLen[i], fUnit[i], fType[i], chunkAV[i], boxExt, lo-b, hi-b, 0,
                                                         Zarr.get_subfoldersString(chunkAV[i]), Zarr.get_chunkNames(chunkF[i]))) break;
                            }
                            else if(storedLen[i] >= 0){
                                if(!decodeFor(*scratch, g, i)) break;
                                // (a sparse read leaves out chunks that are all zeros)
                                if(!(zeroChunkUnc && nonZero[i].load(std::memory_order_relaxed) == 0)){
                                    copyChunk(decodedOf[i], chunkAV[i], boxExt, sAxis, sl*slab, std::min(extent, (sl+1)*slab));
                                }
                            }
                            copiesLeft[i].fetch_sub(1, std::memory_order_release);
                        }
                        catch(const std::exception &e){
                            fail(std::string("Read error: ")+e.what()+"\n");
                            break;
                        }
                    }
                }
                try{
                    readScratchPool.give(omp_get_thread_num(), std::move(scratch));
                }
                catch(const std::exception&){}
            }
        }
        else{
            #pragma omp parallel num_threads(numWorkers)
            {
                const LocalMemoryPolicy memoryPolicy;
                const int w = omp_get_thread_num();
                std::unique_ptr<ReadScratch> scratch;
                ShardState ss;
                std::vector<uint64_t> boxExt(nDims);
                try{
                    scratch = takeScratch();
                    ss.index = scratch->shardIndex.data();
                }
                catch(const std::exception &e){
                    fail(std::string("Read error: ")+e.what()+"\n");
                }
                for(int64_t g = 0; g < nGroups && scratch && !err; g++){
                    const int64_t g0 = g*group, n = std::min(group, nItems-g0);
                    // 1: read the group's chunks, each into its slot once the chunk before it
                    // there has been copied out
                    for(int64_t k = readWork[g]->next(w); k >= 0 && !err; k = readWork[g]->next(w)){
                        const int64_t i = g0+k;
                        try{
                            if(g > 0 && !waitFor([&]{ return piecesLeft[i-group].load(std::memory_order_acquire) == 0 &&
                                                             copiesLeft[i-group].load(std::memory_order_acquire) == 0; }, failed)) break;
                            const std::string &name = Zarr.get_chunkNames(chunkF[i]);
                            const std::string subfolderName = Zarr.get_subfoldersString(Zarr.get_shard() ? Zarr.chunkToShard(chunkAV[i]) : chunkAV[i]);
                            uint8_t* data = nullptr;
                            const int64_t len = readChunk(ss, name, chunkAV[i], subfolderName, [&](const uint64_t m){
                                return slots[k]->storedBuffer(m ? m : 1, storedRoom);
                            }, data, -1, -1);
                            if(len == -2) break;
                            if(len == -1) noteMissing(chunkAV[i]);
                            storedOf[i] = data;
                            storedLen[i] = len;
                            if(len >= 0){
                                if(compressor != "none") decodedOf[i] = slots[k]->decodedBuffer(sB);
                                // Its pieces: in runs of whole blocks of a blosc chunk (as
                                // decodeChunkRange decodes them)
                                uint64_t from = 0, to = sB;
                                bytesInRegion(chunkAV[i], from, to);
                                pieceFrom[i] = from;
                                pieceTo[i] = to;
                                int32_t nbytes = 0, blocksize = 0;
                                if(compressor == "blosc" && len >= BLOSC_MIN_HEADER_LENGTH && !bloscDelta(data, len) &&
                                   blosc2_cbuffer_sizes(data, &nbytes, nullptr, &blocksize) >= 0 && (uint64_t)nbytes == sB && blocksize > 0){
                                    const uint64_t bs = (uint64_t)blocksize;
                                    const uint64_t blocks = (to+bs-1)/bs-from/bs;
                                    pieceBase[i] = (from/bs)*bs;
                                    pieceStep[i] = std::max<uint64_t>(1, (blocks+perChunk[g]-1)/perChunk[g])*bs;
                                }
                            }
                            readDone[i].store(1, std::memory_order_release);
                        }
                        catch(const std::exception &e){
                            fail(std::string("Read error: ")+e.what()+"\n");
                            break;
                        }
                    }
                    // 2: decode them, a piece at a time (each chunk's pieces in turn)
                    const int64_t nPieces = n*perChunk[g];
                    for(int64_t p = err ? nPieces : nextPiece[g].fetch_add(1); p < nPieces && !err; p = nextPiece[g].fetch_add(1)){
                        const int64_t i = g0+p/perChunk[g], j = p%perChunk[g];
                        try{
                            if(!waitFor([&]{ return readDone[i].load(std::memory_order_acquire) != 0; }, failed)) break;
                            uint64_t a = 0, e = 0;
                            if(storedLen[i] >= 0){
                                if(pieceStep[i]){
                                    a = std::max(pieceFrom[i], pieceBase[i]+j*pieceStep[i]);
                                    e = std::min(pieceTo[i], pieceBase[i]+(j+1)*pieceStep[i]);
                                }
                                else if(j == 0){
                                    a = pieceFrom[i];
                                    e = pieceTo[i];
                                }
                            }
                            if(e > a){
                                const uint8_t* chunkData = storedOf[i];
                                if(compressor != "none"){
                                    if(!decodeChunkRange(*scratch, scratch->dctx, storedOf[i], storedLen[i], decodedOf[i], a, e,
                                                         Zarr.get_subfoldersString(chunkAV[i]), Zarr.get_chunkNames(chunkF[i]))) break;
                                    chunkData = decodedOf[i];
                                }
                                if(zeroChunkUnc && memcmp(zeroChunkUnc, chunkData+a, e-a)) nonZero[i].fetch_add(1, std::memory_order_relaxed);
                            }
                            piecesLeft[i].fetch_sub(1, std::memory_order_acq_rel);
                        }
                        catch(const std::exception &e){
                            fail(std::string("Read error: ")+e.what()+"\n");
                            break;
                        }
                    }
                    // 3: copy the output, a slab at a time, from each chunk once it is decoded
                    for(int64_t k = err ? -1 : copyWork[g]->next(w); k >= 0 && !err; k = err ? -1 : copyWork[g]->next(w)){
                        const uint64_t sl = copies[g][k].first;
                        const int64_t i = copies[g][k].second;
                        try{
                            if(!waitFor([&]{ return piecesLeft[i].load(std::memory_order_acquire) == 0; }, failed)) break;
                            // (a sparse read leaves out chunks that are all zeros)
                            if(storedLen[i] >= 0 && !(zeroChunkUnc && nonZero[i].load(std::memory_order_relaxed) == 0)){
                                const uint8_t* chunkData = compressor == "none" ? storedOf[i] : decodedOf[i];
                                copyChunk(chunkData, chunkAV[i], boxExt, sAxis, sl*slab, std::min(extent, (sl+1)*slab));
                            }
                            copiesLeft[i].fetch_sub(1, std::memory_order_release);
                        }
                        catch(const std::exception &e){
                            fail(std::string("Read error: ")+e.what()+"\n");
                            break;
                        }
                    }
                }
                try{
                    readScratchPool.give(omp_get_thread_num(), std::move(scratch));
                }
                catch(const std::exception&){}
            }
        }
        try{
            for(auto &sl : slots) readScratchPool.give(-1, std::move(sl));
        }
        catch(const std::exception&){}
    }
    // Otherwise a chunk at a time per thread: read, decoded and copied. Chunks of 1 MB or
    // more that are decoded whole get as many threads as the fewest rounds of one chunk per
    // thread need (22 for 65 chunks on 24 threads): more would take as long, and fault in
    // more fresh buffers of their size (which the pool does not keep), which made reads
    // without huge pages up to 11% slower.
    //
    // Chunks one element thick along the output's fastest axis, side by side along it, fill each of
    // its rows together: chunks of one channel each read into channels-last output, 2 to 8 channels.
    // There a thread takes the chunks side by side at once (the next ones in the output's order: in
    // a sharded array those of one shard), reads and decodes each, and copies a row of each in turn
    // (copyBoxGroup), so that each row of the output is written whole while it is in the cache; fusable
    // ones a part at a time, the same part of each. Copied a chunk at a time, each chunk's pass wrote
    // all of the output's cache lines again.
    else{
        if(nDims >= 2 && readThreads == 0 && aheadBudget == 0 && regular){
            const uint64_t a0 = outOrder[0], a1 = outOrder[1], k = readShape[a0];
            bool together = k >= 2 && k <= 8 && Zarr.get_chunks(a0) == 1 && outStrides[a0] == 1 && outStrides[a1] == k &&
                            chunkStrides[a1] == 1 && readShape[a1] > 1 && nItems%(int64_t)k == 0;
            if(together && Zarr.get_shard()){
                const uint64_t shardExtent = innerCount[a0]*Zarr.get_chunks(a0);
                together = startCoords[a0]/shardExtent == (endCoords[a0]-1)/shardExtent;
            }
            if(together){
                groupK = (int64_t)k;
                groupAxis = a0;
                groupRow = a1;
            }
        }
        const int64_t nWork = nItems/groupK, perWork = nWork > 0 ? (nWork+numWorkers-1)/numWorkers : 0;
        const int32_t team = (int32_t)std::max<int64_t>(1, sB >= bigChunk && !fusable && !zstdFusable && perWork > 0 ?
                                                           (nWork+perWork-1)/perWork : std::min<int64_t>(numWorkers, nWork));
        WorkRanges work(team, nWork);
        // (in a region of all of the threads, those past the team doing nothing: OpenMP ends
        // the threads a smaller region leaves out, and starts them again for the next bigger
        // one, which made reads of small regions of changing sizes up to 8 times slower)
        if(aheadBudget > 0) aheadWork = &work;
        if(readThreads > 0) readFilesAhead(team, work);
        else
        #pragma omp parallel num_threads(numWorkers)
        {
            const LocalMemoryPolicy memoryPolicy;
            if(omp_get_thread_num() < team)
            {
                const int w = omp_get_thread_num();
                // This thread's buffers (a chunk's stored bytes and the chunk decoded) and
                // decoders, from the pool, and the shard it is reading
                std::unique_ptr<ReadScratch> scratch;
                ShardState ss;
                uint8_t* decoded = nullptr;
                std::vector<uint64_t> boxExt(nDims);
                try{
                    scratch = takeScratch();
                    ss.index = scratch->shardIndex.data();
                }
                catch(const std::exception &e){
                    fail(std::string("Read error: ")+e.what()+"\n");
                }
                // A chunk's stored bytes (len of them) decoded and copied into the output; false after an error
                auto finishChunk = [&](const uint8_t* stored, const int64_t fileLen, const std::vector<uint64_t> &cAV,
                                       const std::string &subfolderName, const std::string &name, const int64_t it) -> bool {
                    // A fusable chunk a part at a time, from a part that depends on its place
                    // in the list
                    uint64_t from = 0, to = sB, typesize = 0;
                    bytesInRegion(cAV, from, to);
                    const uint64_t unit = fusable ? fusedUnit(stored, fileLen, typesize) : 0;
                    if(unit) return copyFused(*scratch, stored, fileLen, unit, typesize, cAV, boxExt, from/sliceBytes, to/sliceBytes,
                                              (uint64_t)it, subfolderName, name);
                    const int streamed = zstdFusable ? zstdStreamed(stored, fileLen) : 0;
                    if(streamed) return copyZstdStream(*scratch, stored, fileLen, streamed == 2, cAV, boxExt, from/sliceBytes,
                                                       to/sliceBytes, subfolderName, name);
                    // Otherwise decompressed (a blosc chunk only for its slices inside the
                    // region); uncompressed chunks are used straight from the file buffer
                    const uint8_t* chunkData = stored;
                    if(compressor != "none"){
                        if(!decoded) decoded = scratch->decodedBuffer(sB);
                        if(!decodeChunkRange(*scratch, scratch->dctx, stored, fileLen, decoded, from, to, subfolderName, name)) return false;
                        chunkData = decoded;
                    }

                    // If the chunk is all zeros (in the region's slices), skip it
                    if(zeroChunkUnc && !memcmp(zeroChunkUnc, chunkData+from, to-from)) return true;

                    copyChunk(chunkData, cAV, boxExt, -1, 0, 0);
                    return true;
                };
                // Chunk it (its place in the output's order) read, decoded and copied; false after an error
                auto oneChunk = [&](const int64_t it) -> bool {
                    const int64_t f = Zarr.get_shard() ? items[it] : listIndex(it);
                    const std::string &name = Zarr.get_chunkNames(f);
                    const std::vector<uint64_t> cAV = Zarr.get_chunkAxisVals(name);
                    // (a shard's subfolder comes from the shard's own indices)
                    const std::string subfolderName = Zarr.get_subfoldersString(Zarr.get_shard() ? Zarr.chunkToShard(cAV) : cAV);
                    uint8_t* stored = nullptr;
                    const int64_t fileLen = readChunk(ss, name, cAV, subfolderName, [&](const uint64_t n){
                        return scratch->storedBuffer(n, storedRoom);
                    }, stored, w, it);
                    if(fileLen == -2) return false;
                    // On an NVMe drive, the thread's next chunk file is read ahead while this one
                    // is decoded, which keeps more reads in flight: cold whole-array reads took
                    // up to 6% longer without it
                    if(!Zarr.get_shard() && groupK == 1){
                        const int64_t nx = work.peek(w);
                        if(nx >= 0 && disk() == 2){
                            const std::string &nextName = Zarr.get_chunkNames(listIndex(nx));
                            readAheadFile(Zarr.get_fileName()+"/"+Zarr.get_subfoldersString(Zarr.get_chunkAxisVals(nextName))+"/"+Zarr.chunkKey(nextName));
                        }
                    }
                    if(fileLen == -1){
                        noteMissing(cAV);
                        return true;
                    }
                    return finishChunk(stored, fileLen, cAV, subfolderName, name, it);
                };
                // Group g's chunks (groupK of them, side by side along groupAxis) read, decoded and copied
                // together; false after an error. Chunks that are not side by side are copied one at a
                // time, and so are a group's chunks when one of them was never written.
                auto oneGroup = [&](const int64_t g) -> bool {
                    std::vector<uint64_t> cAVs[8];
                    const std::string* names[8];
                    std::string subs[8];
                    const uint8_t* stored[8];
                    int64_t lens[8];
                    bool sideBySide = true;
                    for(int64_t j = 0; j < groupK; j++){
                        const int64_t f = Zarr.get_shard() ? items[g*groupK+j] : listIndex(g*groupK+j);
                        names[j] = &Zarr.get_chunkNames(f);
                        cAVs[j] = Zarr.get_chunkAxisVals(*names[j]);
                        for(uint64_t d = 0; d < nDims && j > 0 && sideBySide; d++){
                            sideBySide = cAVs[j].size() == nDims && cAVs[j][d] == cAVs[0][d]+(d == groupAxis ? (uint64_t)j : 0);
                        }
                    }
                    if(!sideBySide){
                        for(int64_t j = 0; j < groupK; j++) if(!oneChunk(g*groupK+j)) return false;
                        return true;
                    }
                    bool anyMissing = false;
                    for(int64_t j = 0; j < groupK; j++){
                        subs[j] = Zarr.get_subfoldersString(Zarr.get_shard() ? Zarr.chunkToShard(cAVs[j]) : cAVs[j]);
                        uint8_t* got = nullptr;
                        lens[j] = readChunk(ss, *names[j], cAVs[j], subs[j], [&](const uint64_t n){
                            return scratch->groupBuffer(3*(size_t)j, n, storedRoom);
                        }, got, w, g*groupK+j);
                        if(lens[j] == -2) return false;
                        stored[j] = got;
                        if(lens[j] == -1) anyMissing = true;
                    }
                    // (a chunk that was never written reads as the fill value)
                    if(anyMissing){
                        for(int64_t j = 0; j < groupK; j++){
                            if(lens[j] == -1) noteMissing(cAVs[j]);
                            else if(!finishChunk(stored[j], lens[j], cAVs[j], subs[j], *names[j], g*groupK+j)) return false;
                        }
                        return true;
                    }
                    // (the same slices of each: they differ only along groupAxis)
                    uint64_t from = 0, to = sB;
                    bytesInRegion(cAVs[0], from, to);
                    if(fusable){
                        uint64_t unit = 0, typesize = 0;
                        bool same = true;
                        for(int64_t j = 0; j < groupK && same; j++){
                            uint64_t ts = 0;
                            const uint64_t u = fusedUnit(stored[j], lens[j], ts);
                            if(j == 0){
                                unit = u;
                                typesize = ts;
                            }
                            same = u && u == unit && ts == typesize;
                        }
                        if(same) return copyFusedGroup(*scratch, stored, lens, unit, typesize, cAVs, boxExt, from/sliceBytes,
                                                       to/sliceBytes, (uint64_t)g, subs, names);
                    }
                    // (the zstd codec's chunks are decoded whole here: decoded a part at a time, each would be
                    // copied on its own)
                    const uint8_t* data[8];
                    for(int64_t j = 0; j < groupK; j++){
                        if(compressor == "none") data[j] = stored[j];
                        else{
                            uint8_t* d = scratch->groupBuffer(3*(size_t)j+1, sB, sB);
                            if(!decodeChunkRange(*scratch, scratch->dctx, stored[j], lens[j], d, from, to, subs[j], *names[j])) return false;
                            data[j] = d;
                        }
                    }
                    // (all zeros in the region's slices, in a sparse read: the output holds them already)
                    if(zeroChunkUnc){
                        bool allZero = true;
                        for(int64_t j = 0; j < groupK && allZero; j++) allZero = !memcmp(zeroChunkUnc, data[j]+from, to-from);
                        if(allZero) return true;
                    }
                    copyGroupAt(data, 0, cAVs, boxExt, -1, 0, 0);
                    return true;
                };
                // An exception cannot leave the parallel region: report it as an error
                for(int64_t it = (err || !scratch) ? -1 : work.next(w); it >= 0; it = err ? -1 : work.next(w)){
                    try{
                        if(!(groupK > 1 ? oneGroup(it) : oneChunk(it))) break;
                    }
                    catch(const std::exception &e){
                        fail(std::string("Read error: ")+e.what()+"\n");
                        break;
                    }
                }
                try{
                    readScratchPool.give(omp_get_thread_num(), std::move(scratch));
                }
                catch(const std::exception&){}
            }
        }
    }
    aheadWork = nullptr;
    // The missing chunks' part of an output that did not hold the fill value
    if(fillMissing && !err && !missing.empty()){
        const int64_t nMissing = (int64_t)missing.size();
        #pragma omp parallel num_threads(numWorkers)
        {
            const LocalMemoryPolicy memoryPolicy;
            std::vector<uint64_t> boxExt(nDims);
            #pragma omp for schedule(dynamic)
            for(int64_t i = 0; i < nMissing; i++) fillChunk(missing[i], boxExt);
        }
    }
    if(!useCtx){
        blosc2_destroy();
    }
    free(zeroChunkUnc);

    if(err){
        Zarr.set_errString(errString);
        return 1;
    }
    uint64_t readSize = 1;
    for(uint64_t d = 0; d < nDims; d++) readSize *= readShape[d];
    // (each part of a complex number on its own; in an output with the caller's strides, element by element)
    if(oppositeEndianness(Zarr.get_dtype())){
        const DtypeInfo t = dtypeInfo(Zarr.get_dtype());
        if(!outStridesIn) swapDtypeEndianness(zarrArr, t, readSize);
        else if(readSize){
            std::vector<uint64_t> idx(nDims, 0);
            uint64_t off = 0;
            while(true){
                swapDtypeEndianness((uint8_t*)zarrArr+off*bytes, t, 1);
                uint64_t l = 0;
                for(; l < nDims; l++){
                    idx[l]++; off += outStrides[l];
                    if(idx[l] < readShape[l]) break;
                    off -= readShape[l]*outStrides[l]; idx[l] = 0;
                }
                if(l == nDims) break;
            }
        }
    }
    return 0;
}

uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords,
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse,
                         const bool cOrder,
                         const void* fillMissing)
{
    return readZarrInto(Zarr, zarrArr, startCoords, endCoords, readShape, bits, useCtx, sparse, cOrder, fillMissing, nullptr);
}

uint8_t parallelReadZarr(zarr &Zarr, void* zarrArr,
                         const std::vector<uint64_t> &startCoords,
                         const std::vector<uint64_t> &endCoords,
                         const std::vector<uint64_t> &readShape,
                         const uint64_t bits,
                         const bool useCtx,
                         const bool sparse,
                         const std::vector<uint64_t> &outStrides,
                         const void* fillMissing)
{
    // One stride for each axis, positive along the axes the region is more than one element long, and no two
    // elements in one place: sorted by stride, each axis's stride at least the span of the ones before it
    if(outStrides.size() != readShape.size()){
        Zarr.set_errString("outStrides has "+std::to_string(outStrides.size())+" values but the region has "+
                           std::to_string(readShape.size())+" dimensions\n");
        return 1;
    }
    std::vector<uint64_t> axes;
    for(uint64_t d = 0; d < readShape.size(); d++) if(readShape[d] > 1) axes.push_back(d);
    std::stable_sort(axes.begin(), axes.end(), [&](uint64_t a, uint64_t b){ return outStrides[a] < outStrides[b]; });
    uint64_t span = 1;
    for(const uint64_t d : axes){
        if(outStrides[d] < span){
            Zarr.set_errString(outStrides[d] ? "outStrides places two of the output's elements in one place\n"
                                             : "outStrides must be positive along every axis longer than 1\n");
            return 1;
        }
        span = outStrides[d]*readShape[d];
    }
    return readZarrInto(Zarr, zarrArr, startCoords, endCoords, readShape, bits, useCtx, sparse, false, fillMissing, &outStrides);
}

uint8_t decodeChunk(const std::string &compressor, const bool chunkChecksum,
                    const void* src, uint64_t srcLen, void* dst, const uint64_t dstLen,
                    std::string &why){
    const uint8_t* in = static_cast<const uint8_t*>(src);
    if(chunkChecksum){
        uint32_t stored = 0;
        if(srcLen >= 4) memcpy(&stored, in+srcLen-4, 4);
        if(srcLen < 4 || stored != crc32c(in, (size_t)srcLen-4)){
            why = "does not match its checksum (it may be damaged)";
            return 1;
        }
        srcLen -= 4;
    }
    if(compressor == "none"){
        if(srcLen != dstLen){
            why = "is "+std::to_string(srcLen)+" bytes instead of "+std::to_string(dstLen);
            return 1;
        }
        memcpy(dst, in, dstLen);
        return 0;
    }
    if(compressor == "zstd"){
        const size_t n = ZSTD_decompress(dst, dstLen, in, srcLen);
        if(ZSTD_isError(n) || n != dstLen){
            why = "could not be decompressed (zstd)";
            return 1;
        }
        return 0;
    }
    if(compressor == "blosc"){
        if(bloscUnset(in, (int64_t)srcLen)){
            why = bloscUnsetWhy;
            return 1;
        }
        blosc2_context* dctx = blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS);
        const int n = bloscMisfit(in, (int64_t)srcLen) ? BLOSC2_ERROR_INVALID_HEADER :
                      blosc2_decompress_ctx(dctx, in, (int32_t)srcLen, dst, (int32_t)dstLen);
        blosc2_free_ctx(dctx);
        if(n != (int)dstLen){
            why = n < 0 ? "could not be decompressed (blosc error "+std::to_string(n)+")" :
                          "decompressed to "+std::to_string(n)+" bytes instead of "+std::to_string(dstLen);
            return 1;
        }
        return 0;
    }
    if(compressor == "gzip"){
        // gzip or zlib streams (header detected), possibly several gzip members
        z_stream stream;
        memset(&stream, 0, sizeof(stream));
        uint64_t used = 0, made = 0;
        while(used < srcLen){
            if(inflateInit2(&stream, 32) != Z_OK){ why = "could not be decompressed (zlib)"; return 1; }
            stream.next_in = const_cast<uint8_t*>(in)+used;
            stream.avail_in = (uInt)(srcLen-used);
            stream.next_out = static_cast<uint8_t*>(dst)+made;
            stream.avail_out = (uInt)(dstLen-made);
            const int r = inflate(&stream, Z_FINISH);
            used = srcLen-stream.avail_in;
            made = dstLen-stream.avail_out;
            inflateEnd(&stream);
            if(r != Z_STREAM_END){ why = "could not be decompressed (zlib error "+std::to_string(r)+")"; return 1; }
        }
        if(made != dstLen){ why = "decompressed to "+std::to_string(made)+" bytes instead of "+std::to_string(dstLen); return 1; }
        return 0;
    }
    why = "uses the \""+compressor+"\" compressor, which is not supported";
    return 1;
}

uint64_t chunkBlockBytes(const std::string &compressor, const void* src, const uint64_t srcLen, const uint64_t dstLen){
    const uint8_t* in = static_cast<const uint8_t*>(src);
    if(compressor != "blosc" || srcLen < BLOSC_MIN_HEADER_LENGTH || srcLen > INT32_MAX || dstLen > INT32_MAX ||
       bloscExtended(in, (int64_t)srcLen) || bloscDelta(in, (int64_t)srcLen)) return 0;
    // (the header's flags: 0x2 for stored as it is, the codec in the upper three bits)
    const int codec = in[2] >> 5;
    if((in[2] & 0x2) || (codec != BLOSC_ZLIB_FORMAT && codec != BLOSC_ZSTD_FORMAT)) return 0;
    // (stored in so little, as a chunk that is mostly zeros: memory is what limits it. With every CPU at work, by other processes
    // too, sharing zstd's chunks of a twentieth of their size and less took up to 1.17 times as long as a thread a chunk, those
    // of a tenth 0.86 times)
    if(srcLen*12 < dstLen) return 0;
    // (c-blosc2 gives each of its decoders this many threads of its own: with several decoders for one chunk there would be more
    // than the call may use)
    const char* const own = std::getenv("BLOSC_NTHREADS");
    if(own && std::strtol(own, nullptr, 10) > 1) return 0;
    int32_t nbytes = 0, blocksize = 0;
    if(blosc2_cbuffer_sizes(in, &nbytes, nullptr, &blocksize) < 0 || (uint64_t)nbytes != dstLen || blocksize <= 0) return 0;
    // (a header with tiny blocks is a damaged one: the lists of its blocks would take more memory than the chunk)
    const uint64_t bs = (uint64_t)blocksize;
    return bs >= 128 && bs < dstLen ? bs : 0;
}

bool decodeChunkBlocks(const void* src, const uint64_t srcLen, void* dst, const uint64_t dstLen, const uint64_t from, const uint64_t to){
    int32_t nbytes = 0, blocksize = 0;
    if(blosc2_cbuffer_sizes(src, &nbytes, nullptr, &blocksize) < 0 || (uint64_t)nbytes != dstLen || blocksize <= 0) return false;
    const uint64_t n = (dstLen+(uint64_t)blocksize-1)/(uint64_t)blocksize;
    std::unique_ptr<bool[]> skip(new (std::nothrow) bool[n]);
    if(!skip) return false;
    for(uint64_t k = 0; k < n; k++) skip[k] = k < from || k >= to;
    // (a context of its own for each call, as decodeChunk's; blosc counts the blocks left out as decoded)
    std::unique_ptr<blosc2_context, void (*)(blosc2_context*)> dctx(blosc2_create_dctx(BLOSC2_DPARAMS_DEFAULTS), blosc2_free_ctx);
    return dctx && blosc2_set_maskout(dctx.get(), skip.get(), (int)n) == 0 &&
           blosc2_decompress_ctx(dctx.get(), src, (int32_t)srcLen, dst, (int32_t)dstLen) == (int)dstLen;
}

// TODO: FIX MEMORY LEAKS
// Wrapper used by parallelWriteZarr
void* parallelReadZarrWriteWrapper(zarr Zarr, const bool &crop,
                              std::vector<uint64_t> startCoords, 
                              std::vector<uint64_t> endCoords){
    return parallelReadZarrWriteWrapper(Zarr, crop, startCoords, endCoords, false);
}

void* parallelReadZarrWriteWrapper(zarr Zarr, const bool &crop,
                              std::vector<uint64_t> startCoords,
                              std::vector<uint64_t> endCoords,
                              const bool cOrder){
    return parallelReadZarrWriteWrapper(Zarr, crop, startCoords, endCoords, cOrder, nullptr);
}

void freeReadOutput(void* owned){
#ifdef __linux__
    if(owned) outputMaps->give(static_cast<OutputMaps::Map*>(owned));
#else
    (void)owned;
#endif
}

void* parallelReadZarrWriteWrapper(zarr Zarr, const bool &crop,
                              std::vector<uint64_t> startCoords,
                              std::vector<uint64_t> endCoords,
                              const bool cOrder,
                              void** owned){
    if(owned) *owned = nullptr;
    const uint64_t nDims = Zarr.get_ndims();
    if(!crop){
        startCoords.assign(nDims, 0);
        endCoords.assign(nDims, 0);
        for(uint64_t d = 0; d < nDims; d++) endCoords[d] = Zarr.get_shape(d);
    }

    std::vector<uint64_t> readShape(nDims);
    uint64_t readSize = 1;
    for(uint64_t d = 0; d < nDims; d++){
        readShape[d] = endCoords[d]-startCoords[d];
        readSize *= readShape[d];
    }

    Zarr.set_chunkInfo(startCoords, endCoords);

    // The chunk read/copy machinery is element-width based, so one generic path
    // covers every supported dtype: booleans, signed/unsigned 8/16/32/64-bit
    // integers, 16/32/64-bit floats and bfloat16, and complex numbers
    const std::string &dtype = Zarr.get_dtype();
    const uint64_t bytes = Zarr.dtypeBytes();
    if(!dtypeInfo(dtype).kind) return NULL;

    // The output starts as the fill value, which is what missing chunks read as
    uint8_t fillElem[16];
    fillValueElement(Zarr.get_fill_value(), dtype, fillElem);
    #ifdef __linux__
    // An output of 4 MiB up to 32 MiB, for a caller that gives it back to the library, in a mapping of the
    // library's own (see OutputMaps): not filled first, as it may hold what its last use left there; the
    // read sets every element, those of missing chunks to the fill value (but where the mapping is all zero
    // and so is the fill value: there missing chunks are left as they are, as in memory from calloc, whose
    // pages a sparse array's read then never touches). The first of a size are made as below, with malloc
    // or calloc, until one has been freed (ofMalloc: see outputsMallocFirst); and all of them where address
    // space the process does not use counts against it, unless CPPZARR_OUTPUTS asks for mappings (see
    // outputsSpaceCounted).
    const uint64_t outBytes = readSize*bytes;
    bool showMalloc = false;
    if(owned && outBytes >= outputsLeast() && outBytes < outputBig && outputsMode() != outputsMalloc &&
       (outputsAsked() || !outputMaps->spaceCounted())){
        if(outputsMallocFirst() && outBytes > mallocShown.load(std::memory_order_relaxed)) showMalloc = true;
        else if(OutputMaps::Map* const map = outputMaps->take(outBytes)){
            const bool zeroFill = std::all_of(fillElem, fillElem+bytes, [](uint8_t b){ return b == 0; });
            const void* const fillMissing = map->zero && zeroFill ? nullptr : static_cast<const void*>(fillElem);
            // (the page faults of the read, where this thread reads alone: see judge. Not where its read runs
            // on another thread, as on the thread that forked in a child with CPPZARR_FORK_DIRECT=0, see
            // ForkSafety, so that this one faults in nothing: counted there, they took every mapping for huge
            // pages, and its 4 KB pages were given back and faulted in again at every read. There the time it
            // takes to give them back tells, see place.)
            const long faults = omp_get_max_threads() > 1 || ForkSafety::get().needRegionThread() ? -1 : outputFaults();
            uint8_t mapErr = 1;
            try{
                mapErr = parallelReadZarr(Zarr, map->data, startCoords, endCoords, readShape, bytes*8, true, false, cOrder, fillMissing);
            }
            catch(...){
                // (the mapping goes back to the library, as after a read that fails)
                outputMaps->give(map);
                throw;
            }
            if(faults >= 0) outputMaps->judge(map, faults, outputFaults(), outBytes);
            if(mapErr){
                outputMaps->give(map);
                return NULL;
            }
            *owned = map;
            return map->data;
        }
    }
    #endif
    // (in huge pages where the system has them: see adviseHugePages)
    const auto newOutput = [&]() -> void* {
        void* p = nullptr;
        if(std::any_of(fillElem, fillElem+bytes, [](uint8_t b){ return b != 0; })){
            p = malloc(readSize*bytes);
            adviseHugePages(p, readSize*bytes);
            if(p) fillElements(bytes, p, readSize, fillElem);
        }
        else{
            p = calloc(readSize,bytes);
            adviseHugePages(p, readSize*bytes);
        }
        return p;
    };
    void* zarrArr = newOutput();
    #ifdef __linux__
    // (no memory for it: once more with the library's idle mappings unmapped, where it has any)
    if(!zarrArr && outputMaps->clear() > 0) zarrArr = newOutput();
    #endif
    if(!zarrArr) return NULL;
    uint8_t err = parallelReadZarr(Zarr, zarrArr,startCoords,endCoords,readShape,bytes*8,true,false,cOrder);
    if(err){
        free(zarrArr);
        return NULL;
    }
    #ifdef __linux__
    // (given back through the library, which then knows that malloc has freed one of its size)
    if(showMalloc) *owned = outputMaps->ofMalloc(zarrArr, outBytes);
    #endif
    return zarrArr;
}

void* readZarrParallelHelper(const char* folderName, uint64_t startX, uint64_t startY, uint64_t startZ, uint64_t endX, uint64_t endY, uint64_t endZ, uint8_t imageJIm){
    // (in a child made by fork(), on the thread that forked: see ForkSafety)
    if(ForkSafety::get().needRegionThread()){
        void* r = nullptr;
        ForkSafety::get().onRegionThread([&]{ r = readZarrParallelHelper(folderName, startX, startY, startZ, endX, endY, endZ, imageJIm); });
        return r;
    }
    // Arrays that cannot be read (missing or unsupported metadata) give NULL too
    zarr Zarr;
    try{
        Zarr = zarr(folderName);
    }
    catch(const std::string &){
        return NULL;
    }
    // This helper's interface is 3D
    if(Zarr.get_ndims() != 3) return NULL;
    void* zarrArr = parallelReadZarrWriteWrapper(Zarr, true,
                              {startX, startY, startZ},
                              {endX, endY, endZ});
    // Unsupported dtype or read error: return NULL rather than crashing below
    if(!zarrArr) return NULL;
    // May need to add a check for if the data is f order or c order for ImageJ
    // For the c order images I have tested, we also have to do this flip for now
    if(imageJIm /*&& (order == 'F' || order == 'f')*/){
        // The buffer holds the read window, not the whole array, so allocate and
        // index with the window's dimensions
        const uint64_t rx = endX-startX;
        const uint64_t ry = endY-startY;
        const uint64_t rz = endZ-startZ;
        const uint64_t es = Zarr.dtypeBytes();
        void* zarrArrC = malloc(rx*ry*rz*es);
        if(!zarrArrC){
            free(zarrArr);
            return NULL;
        }
        adviseHugePages(zarrArrC, rx*ry*rz*es);
		#pragma omp parallel for
        for(uint64_t k = 0; k < rz; k++){
            for(uint64_t j = 0; j < ry; j++){
                for(uint64_t i = 0; i < rx; i++){
                    switch(es){
                        case 1:
                            ((uint8_t*)zarrArrC)[j+(i*ry)+(k*ry*rx)] = ((uint8_t*)zarrArr)[i+(j*rx)+(k*rx*ry)];
                            break;
                        case 2:
                            ((uint16_t*)zarrArrC)[j+(i*ry)+(k*ry*rx)] = ((uint16_t*)zarrArr)[i+(j*rx)+(k*rx*ry)];
                            break;
                        case 4:
                            ((float*)zarrArrC)[j+(i*ry)+(k*ry*rx)] = ((float*)zarrArr)[i+(j*rx)+(k*rx*ry)];
                            break;
                        case 8:
                            ((double*)zarrArrC)[j+(i*ry)+(k*ry*rx)] = ((double*)zarrArr)[i+(j*rx)+(k*rx*ry)];
                            break;
                        default:
                            memcpy((uint8_t*)zarrArrC+(j+(i*ry)+(k*ry*rx))*es, (uint8_t*)zarrArr+(i+(j*rx)+(k*rx*ry))*es, es);
                    }
                }
            }
        }
		free(zarrArr);
        return zarrArrC;
    }
    return zarrArr;
}

