// Windows only: the files the library opens are not inherited by child processes, and a move or remove
// that another program's open handle is in the way of waits for it.
//
// A process that starts a child with CreateProcessW(bInheritHandles = TRUE), as Java's ProcessBuilder and
// many programs do, gives it a copy of every inheritable handle it holds at that moment, and the child keeps
// the copies until it ends. Until 1.8.1 the library's files were inheritable: a child started by another
// thread during a write held a temporary file, or a chunk being read, and the write could not move its
// temporary file into place ("Cannot move the temporary file into place"), nor remove it.
//
//   winHandlesTest <folder>            the test: exit code 0 if every check passes
//   winHandlesTest --child <marker>    a child of the test: counts the handles it inherited that are files
//                                      whose path holds <marker>, and exits with the count (at most 250)
//
// The test's parts:
//   names     temporary names are random (a letter a-z, then 4 characters of 0-9 and a-z, about 25.4 bits: of
//             20000, at most 20 repeat one made before, where some 4.6 are expected by chance) and leave the
//             caller's rand() alone
//   threads   the threads blosc compresses a chunk with (in writes of fewer chunks than threads) leave no handle
//             open: the process's handles before and after 200 writes of one chunk with 4 threads, for each of
//             blosc's compressors (c-blosc 1.21.6 never closed them, one a thread and chunk: src/bloscwin32.c)
//   children  for some seconds (CPPZARR_WINTEST_SECONDS, default 12), threads write and read small arrays
//             (v2 chunk files, v3 shards, metadata, sparse writes that remove chunk files) while a thread
//             starts a child every 20 ms: no child inherited a file of the test's folder, no call failed,
//             and no temporary file is left
//   waits     a chunk file, and a .zarray, held open by another handle for 300 ms are replaced once it is
//             let go; a chunk file held so is removed by a sparse write of zeros; a folder in the way of a
//             chunk file fails the write at once; a chunk file held for 3 s fails it after about 2 s, with
//             no temporary file left
//   zeros     a sparse write of zeros whose chunk file cannot be removed fails, and leaves the file as it
//             was: a read-only file at once ("Permission denied"), a file held open for 3 s after about 2 s
//             (as a file in use, not "Permission denied")
//   reasons   a chunk file, and a shard, held open by a handle that shares nothing cannot be read, or
//             written into in part, and the error says that the file is in use (Windows' C runtime makes
//             "Permission denied" of it, as of a file that may not be opened at all: a folder in a chunk
//             file's place still reads so); once the handle is let go they are written and read again
//   metadata  a v2 array's .zarray that is read-only when a v3 zarr.json replaces it (write_zarray of a v3
//             array, convert_to_v3) fails it with cannotOpenZarray: at once, and one held open for 3 s by a
//             handle that shares nothing fails write_zarray after about 2 s; each .zarray is left as it was,
//             and no zarr.json is left beside it
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <omp.h>
#include "zarr.h"
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"

typedef std::vector<uint64_t> V;
static int failures = 0, total = 0;
static void check(const bool ok, const std::string &what){
    total++;
    if(!ok) failures++;
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
}
static double nowMs(){
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static std::wstring wide(const std::string &s){
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), NULL, 0);
    std::wstring w((size_t)n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}

// The child: the handles it was given at its start that are files under a path holding the marker (an
// inherited handle has the value it has in the parent; a process's first handles are small multiples of 4)
static int childMain(const char* marker){
    const std::wstring m = wide(marker);
    int inherited = 0;
    for(uintptr_t v = 4; v < 0x10000; v += 4){
        const HANDLE h = (HANDLE)v;
        if(GetFileType(h) != FILE_TYPE_DISK) continue;
        wchar_t name[4096];
        const DWORD n = GetFinalPathNameByHandleW(h, name, 4096, FILE_NAME_NORMALIZED);
        if(n > 0 && n < 4096 && std::wstring(name, n).find(m) != std::wstring::npos) inherited++;
    }
    return std::min(inherited, 250);
}

// A small array's metadata (v2 chunk files of 16^3, or a v3 array of one 32^3 shard a quarter with inner
// chunks of 16^3), and writes and reads of all of it
static const V shape = {32, 32, 32}, zeros = {0, 0, 0};
static void create(const std::string &path, const int fmt){
    zarr Z;
    Z.set_fileName(path);
    if(fmt == 3) Z.set_zarr_format(3);
    Z.set_cname("lz4"); Z.set_order("F"); Z.set_dtype("<u2"); Z.set_shape(shape);
    Z.set_chunks(fmt == 3 ? V{32, 32, 16} : V{16, 16, 16});
    Z.set_dimension_separator(fmt == 3 ? "/" : ".");
    if(fmt == 3){ Z.set_shard(true); Z.set_chunk_shape({16, 16, 16}); }
    Z.write_zarray();
}
static std::string write(const std::string &path, const std::vector<uint16_t> &d, const bool crop, const bool sparse){
    try{
        zarr Z(path);
        Z.set_chunkInfo(zeros, shape);
        if(parallelWriteZarr(Z, (void*)d.data(), zeros, shape, shape, 16, /*useUuid*/true, crop, sparse)) return "write: "+Z.get_errString();
    }
    catch(const std::string &e){ return "write: "+e; }
    catch(const std::exception &e){ return std::string("write: ")+e.what(); }
    return "";
}
// A crop write of the first 8 planes of the first axis: the chunks there are written in part, so that their
// files (or their shard) are read first
static std::string writePart(const std::string &path, const std::vector<uint16_t> &d){
    try{
        const V end = {8, 32, 32};
        zarr Z(path);
        Z.set_chunkInfo(zeros, end);
        if(parallelWriteZarr(Z, (void*)d.data(), zeros, end, end, 16, /*useUuid*/true, /*crop*/true, false)) return "write: "+Z.get_errString();
    }
    catch(const std::string &e){ return "write: "+e; }
    catch(const std::exception &e){ return std::string("write: ")+e.what(); }
    return "";
}
static std::string readBack(const std::string &path, const std::vector<uint16_t> &want){
    try{
        zarr Z(path);
        Z.set_chunkInfo(zeros, shape);
        // (into memory that does not hold the fill value, 0: the chunks that are missing, as after a sparse
        // write of zeros, get the fill value from the read)
        std::vector<uint16_t> got(want.size(), 7);
        const uint16_t fill = 0;
        if(parallelReadZarr(Z, got.data(), zeros, shape, shape, 16, true, false, false, &fill)) return "read: "+Z.get_errString();
        if(got != want) return "read: other values than were written";
    }
    catch(const std::string &e){ return "read: "+e; }
    catch(const std::exception &e){ return std::string("read: ")+e.what(); }
    return "";
}
// The files under a folder, by their paths from it with /
static std::set<std::string> filesUnder(const std::string &folder){
    std::set<std::string> out;
    std::error_code ec;
    for(std::filesystem::recursive_directory_iterator it(std::filesystem::u8path(folder), ec), end; !ec && it != end; it.increment(ec)){
        if(it->is_regular_file(ec)) out.insert(std::filesystem::relative(it->path(), std::filesystem::u8path(folder), ec).generic_u8string());
    }
    return out;
}
// Whether a file of one of the test's arrays is the array's own: its metadata, a v2 chunk file (0.0.0 to
// 1.1.1) or a v3 shard (c/0/0/0, c/0/0/1). Any other is a temporary file left behind (temporary
// names are a chunk's name with five characters after it: they are not taken for chunks here).
static bool ownFile(const std::string &name){
    if(name == ".zarray" || name == "zarr.json") return true;
    const std::string key = name.rfind("c/", 0) == 0 ? name.substr(2) : name;
    if(key.size() != 5) return false;
    for(size_t i = 0; i < 5; i++){
        if(i%2 == 0 ? (key[i] != '0' && key[i] != '1') : (key[i] != '.' && key[i] != '/')) return false;
    }
    return true;
}

int main(int argc, char** argv){
    if(argc >= 3 && !strcmp(argv[1], "--child")) return childMain(argv[2]);
    const std::string base = argc > 1 ? argv[1] : ".";
    // (the marker: a folder name no other file of the machine has in its path)
    const std::string marker = "czwinhandles_"+std::to_string(GetCurrentProcessId());
    const std::string dir = base+"/"+marker;
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::u8path(dir), ec);
    std::filesystem::create_directories(std::filesystem::u8path(dir), ec);
    const uint64_t n = 32*32*32;

    // ---- names
    {
        // (26*36^4 names: among 20000 drawn at random, 20000^2/(2*26*36^4), about 4.6, repeat one drawn before,
        // and more than 20 about once in 10 million runs; 1.8.1's repeated by the thousand. The first character is
        // a letter, so that a name put after a chunk's key never makes another chunk's key.)
        std::set<std::string> names;
        bool shaped = true;
        const int made = 20000;
        for(int i = 0; i < made; i++){
            const std::string u = generateUUID();
            shaped = shaped && u.size() == 5 && u[0] >= 'a' && u[0] <= 'z' &&
                     u.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz") == std::string::npos;
            names.insert(u);
        }
        const int repeats = made-(int)names.size();
        std::printf("    %d temporary names: %zu different, %d repeats\n", made, names.size(), repeats);
        check(repeats <= 20 && shaped, "20000 temporary names: at most 20 repeats, each a letter a-z and 4 characters of 0-9 and a-z ("+
                                       std::to_string(names.size())+" different, "+std::to_string(repeats)+" repeats)");
        srand(1234);
        const int a = rand();
        srand(1234);
        generateUUID();
        const int b = rand();
        check(a == b, "a temporary name leaves the caller's rand() as it was");
    }

    // ---- threads
    {
        // (one chunk of 4 MiB: several blocks with every compressor)
        const V whole = {128, 128, 128};
        const int threads = 4, writes = 200, threadsWere = omp_get_max_threads();
        omp_set_num_threads(threads);
        std::vector<uint16_t> d(128*128*128), got(d.size());
        for(size_t i = 0; i < d.size(); i++) d[i] = (uint16_t)(100+i/7%1021+i*2654435761u%8);
        auto handles = []{
            DWORD count = 0;
            return GetProcessHandleCount(GetCurrentProcess(), &count) ? (long)count : -1L;
        };
        const std::string path = dir+"/threads.zarr";
        for(const char* cname : {"lz4", "zstd", "zlib", "blosclz", "lz4hc"}){
            std::string failure;
            long before = -1, after = -1;
            try{
                std::filesystem::remove_all(std::filesystem::u8path(path), ec);
                {
                    zarr Z;
                    Z.set_fileName(path);
                    Z.set_cname(cname); Z.set_clevel(1); Z.set_order("F"); Z.set_dtype("<u2"); Z.set_shape(whole); Z.set_chunks(whole);
                    Z.write_zarray();
                }
                // (the first writes start OpenMP's threads, which stay)
                for(int i = -5; i < writes && failure.empty(); i++){
                    if(i == 0) before = handles();
                    zarr Z(path);
                    Z.set_chunkInfo(zeros, whole);
                    if(parallelWriteZarr(Z, d.data(), zeros, whole, whole, 16, true, false, false)) failure = "write: "+Z.get_errString();
                }
                after = handles();
                zarr Z(path);
                Z.set_chunkInfo(zeros, whole);
                if(failure.empty() && parallelReadZarr(Z, got.data(), zeros, whole, whole, 16, true, false, false)) failure = "read: "+Z.get_errString();
                if(failure.empty() && got != d) failure = "read: other values";
            }
            catch(const std::string &e){ failure = e; }
            catch(const std::exception &e){ failure = e.what(); }
            if(!failure.empty()) std::printf("    %s\n", failure.c_str());
            // (left open they would be 4 a write, 800; the runtime or the system may open a few of its own)
            check(failure.empty() && before > 0 && after > 0 && after-before < writes/4,
                  std::string("blosc's threads leave no handle open (")+cname+": "+std::to_string(before)+" handles before "+
                  std::to_string(writes)+" writes of one chunk with "+std::to_string(threads)+" threads, "+std::to_string(after)+" after)");
        }
        omp_set_num_threads(threadsWere);
    }

    // ---- children
    {
        const char* env = getenv("CPPZARR_WINTEST_SECONDS");
        const int seconds = env && atoi(env) > 0 ? atoi(env) : 12;
        wchar_t exe[MAX_PATH];
        GetModuleFileNameW(NULL, exe, MAX_PATH);
        const std::wstring command = L"\""+std::wstring(exe)+L"\" --child "+wide(marker);
        std::atomic<bool> stop{false};
        std::atomic<long long> calls{0}, failed{0}, children{0}, notStarted{0}, inherited{0}, withHandles{0};
        std::mutex m;
        std::vector<std::string> messages;
        auto report = [&](const std::string &e){
            if(e.empty()) return;
            failed++;
            std::lock_guard<std::mutex> g(m);
            if(messages.size() < 8) messages.push_back(e);
        };
        const int writers = 4;
        std::vector<std::thread> threads;
        for(int w = 0; w < writers; w++){
            threads.emplace_back([&, w]{
                omp_set_num_threads(2);
                const std::string a = dir+"/t"+std::to_string(w)+"/a.zarr", s = dir+"/t"+std::to_string(w)+"/s.zarr";
                std::vector<uint16_t> d(n), none(n, 0);
                try{ create(a, 2); create(s, 3); }
                catch(const std::string &e){ report("create: "+e); return; }
                for(long long i = 0; !stop; i++){
                    for(uint64_t k = 0; k < n; k++) d[k] = (uint16_t)(1+(k*7+(uint64_t)i*13+(uint64_t)w)%60000);
                    // the metadata again (a temporary file moved onto .zarray), the chunk files, and a read of them
                    try{ create(a, 2); }
                    catch(const std::string &e){ report("metadata: "+e); }
                    report(write(a, d, false, false));
                    report(readBack(a, d));
                    calls += 3;
                    if(i%3 == 0){
                        // a v3 array's metadata and shards, and a crop write (the shards read while they are written)
                        try{ create(s, 3); }
                        catch(const std::string &e){ report("metadata (v3): "+e); }
                        report(write(s, d, false, false));
                        report(write(s, d, true, false));
                        report(readBack(s, d));
                        calls += 4;
                    }
                    if(i%5 == 4){
                        // a sparse write of zeros removes the chunk files
                        report(write(a, none, true, true));
                        report(readBack(a, none));
                        const std::set<std::string> left = filesUnder(a);
                        if(left.size() != 1) report("sparse write of zeros: "+std::to_string(left.size())+" files left, not the metadata alone");
                        calls += 2;
                    }
                }
            });
        }
        std::thread spawner([&]{
            std::vector<HANDLE> running;
            auto reap = [&](const bool wait){
                for(size_t k = 0; k < running.size(); ){
                    if(WaitForSingleObject(running[k], wait ? 30000 : 0) != WAIT_OBJECT_0){ k++; continue; }
                    DWORD code = 0;
                    if(GetExitCodeProcess(running[k], &code)){ inherited += code; withHandles += code > 0; }
                    CloseHandle(running[k]);
                    running[k] = running.back();
                    running.pop_back();
                }
            };
            while(!stop){
                std::vector<wchar_t> cmd(command.begin(), command.end());
                cmd.push_back(L'\0');
                STARTUPINFOW si;
                memset(&si, 0, sizeof si);
                si.cb = sizeof si;
                PROCESS_INFORMATION pi;
                if(CreateProcessW(NULL, cmd.data(), NULL, NULL, TRUE /* bInheritHandles */, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)){
                    CloseHandle(pi.hThread);
                    running.push_back(pi.hProcess);
                    children++;
                }
                else notStarted++;
                reap(false);
                Sleep(20);
            }
            reap(true);
        });
        Sleep((DWORD)seconds*1000);
        stop = true;
        for(auto &t : threads) t.join();
        spawner.join();
        long long temporary = 0;
        std::string example;
        for(int w = 0; w < writers; w++){
            for(const char* arr : {"/a.zarr", "/s.zarr"}){
                for(const std::string &f : filesUnder(dir+"/t"+std::to_string(w)+arr)){
                    if(ownFile(f)) continue;
                    temporary++;
                    example = f;
                }
            }
        }
        for(const std::string &e : messages) std::fprintf(stderr, "    %s\n", e.c_str());
        std::printf("    %d s: %lld calls of the library on %d threads, %lld children started (%lld not)\n", seconds, calls.load(), writers,
                    children.load(), notStarted.load());
        check(children >= 50 && notStarted == 0, "children were started while the library wrote and read ("+std::to_string(children.load())+")");
        check(inherited == 0, "no child inherited a file the library had open ("+std::to_string(withHandles.load())+" children did, "+
                              std::to_string(inherited.load())+" handles)");
        check(failed == 0, "no write or read failed while children were started ("+std::to_string(failed.load())+" did)");
        check(temporary == 0, "no temporary file is left ("+std::to_string(temporary)+(temporary ? ", as "+example : "")+")");
    }

    // ---- waits
    {
        const std::string a = dir+"/held.zarr";
        std::vector<uint16_t> d(n), e(n), none(n, 0);
        for(uint64_t k = 0; k < n; k++){ d[k] = (uint16_t)(1+k%50000); e[k] = (uint16_t)(2+k%40000); }
        create(a, 2);
        std::string err = write(a, d, false, false);
        // another program's handle on a file: open for reading, shared for reading and writing but not for
        // delete, as a reader that is not cpp-zarr's may hold it; let go after ms
        auto hold = [&](const std::string &file, const int ms, std::thread &t) -> bool {
            const HANDLE h = CreateFileW(wide(file).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING,
                                         FILE_ATTRIBUTE_NORMAL, NULL);
            if(h == INVALID_HANDLE_VALUE) return false;
            t = std::thread([h, ms]{ Sleep((DWORD)ms); CloseHandle(h); });
            return true;
        };
        {
            std::thread t;
            const bool held = hold(a+"/0.0.0", 300, t);
            const double t0 = nowMs();
            const std::string w = write(a, e, false, false);
            const double took = nowMs()-t0;
            if(held) t.join();
            check(err.empty() && held && w.empty() && took >= 200 && took < 1500 && readBack(a, e).empty(),
                  "a chunk file held open by another handle for 300 ms is replaced once it is let go ("+std::to_string((int)took)+" ms) "+w);
        }
        {
            std::thread t;
            const bool held = hold(a+"/.zarray", 300, t);
            const double t0 = nowMs();
            std::string w;
            try{ create(a, 2); }
            catch(const std::string &x){ w = x; }
            const double took = nowMs()-t0;
            if(held) t.join();
            check(held && w.empty() && took >= 200 && took < 1500 && readBack(a, e).empty(),
                  "a .zarray held open by another handle for 300 ms is replaced once it is let go ("+std::to_string((int)took)+" ms) "+w);
        }
        {
            std::thread t;
            const bool held = hold(a+"/1.1.1", 300, t);
            const std::string w = write(a, none, true, true);
            if(held) t.join();
            const std::set<std::string> left = filesUnder(a);
            check(held && w.empty() && left.size() == 1 && readBack(a, none).empty(),
                  "a sparse write of zeros removes a chunk file held open for 300 ms ("+std::to_string(left.size())+" files left) "+w);
        }
        {
            // a folder where a chunk file goes: no wait clears it
            std::filesystem::create_directories(std::filesystem::u8path(a+"/0.0.0"), ec);
            const double t0 = nowMs();
            const std::string w = write(a, d, false, false);
            const double took = nowMs()-t0;
            std::filesystem::remove_all(std::filesystem::u8path(a+"/0.0.0"), ec);
            long long temporary = 0;
            for(const std::string &f : filesUnder(a)) temporary += !ownFile(f);
            check(w.find("Cannot move the temporary file into place") != std::string::npos && took < 1000 && temporary == 0,
                  "a folder in the way of a chunk file fails the write at once, and no temporary file is left ("+std::to_string((int)took)+" ms) "+w);
        }
        {
            // held longer than the library waits
            err = write(a, d, false, false);
            std::thread t;
            const bool held = hold(a+"/0.0.0", 3000, t);
            const double t0 = nowMs();
            const std::string w = write(a, e, false, false);
            const double took = nowMs()-t0;
            if(held) t.join();
            long long temporary = 0;
            for(const std::string &f : filesUnder(a)) temporary += !ownFile(f);
            check(err.empty() && held && w.find("Cannot move the temporary file into place") != std::string::npos && took >= 1800 && took < 6000 && temporary == 0,
                  "a chunk file held open for 3 s fails the write after about 2 s, and no temporary file is left ("+std::to_string((int)took)+" ms)");
        }
        // A sparse write of zeros removes the chunk files of its all-zero chunks. One that cannot be removed
        // fails the write (through 1.8.2 it returned with no error, and the array went on reading as the old
        // elements): a read-only file at once, a file held open for longer than the remove waits after the wait
        auto bytesOf = [&](const std::string &file){
            std::ifstream in(std::filesystem::u8path(file), std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        };
        {
            err = write(a, d, false, false);
            const std::wstring f = wide(a+"/0.0.0");
            const DWORD attributes = GetFileAttributesW(f.c_str());
            const bool readOnly = attributes != INVALID_FILE_ATTRIBUTES && SetFileAttributesW(f.c_str(), attributes | FILE_ATTRIBUTE_READONLY);
            const std::string before = bytesOf(a+"/0.0.0");
            const double t0 = nowMs();
            const std::string w = write(a, none, false, true);
            const double took = nowMs()-t0;
            const bool same = !before.empty() && bytesOf(a+"/0.0.0") == before;
            if(readOnly) SetFileAttributesW(f.c_str(), attributes);
            // (a file that may not be removed: "Permission denied", and not a file in use)
            check(err.empty() && readOnly && w.find("Cannot remove the chunk file") != std::string::npos && took < 1000 && same &&
                  w.find("(Permission denied)") != std::string::npos && w.find("in use") == std::string::npos,
                  "a sparse write of zeros over a read-only chunk file fails at once (Permission denied), and the file is left as it was ("+std::to_string((int)took)+" ms) "+w);
        }
        {
            err = write(a, d, false, false);
            const std::string before = bytesOf(a+"/0.0.0");
            std::thread t;
            const bool held = hold(a+"/0.0.0", 3000, t);
            const double t0 = nowMs();
            const std::string w = write(a, none, false, true);
            const double took = nowMs()-t0;
            if(held) t.join();
            const bool same = !before.empty() && bytesOf(a+"/0.0.0") == before;
            // (a file that another handle is in the way of: said so, where through 1.8.3 the reason read
            // "Permission denied")
            check(err.empty() && held && w.find("Cannot remove the chunk file") != std::string::npos && took >= 1800 && took < 6000 && same &&
                  w.find("(in use: ") != std::string::npos && w.find("Permission denied") == std::string::npos,
                  "a sparse write of zeros over a chunk file held open for 3 s fails after about 2 s as a file in use, and the file is left as it was ("+std::to_string((int)took)+" ms) "+w);
        }
        // ---- reasons
        // A file that another handle holds without sharing it cannot be opened: the error says that it is in
        // use (Windows reports a sharing violation, of which its C runtime makes EACCES, "Permission denied",
        // the reason these errors gave through 1.8.3). For a chunk file and a shard, read and written into in
        // part (a crop write reads what it does not replace). Reads and opens do not wait: they fail at once.
        {
            const std::string sh = dir+"/held_shards.zarr";
            create(sh, 3);
            err = write(a, d, false, false);
            const std::string errShards = write(sh, d, false, false);
            // (a handle that shares nothing; an open that shares nothing fails while any other handle is open
            // on the file, as a scanner's may be for a moment after the file was written: tried for about 1 s)
            auto holdAlone = [&](const std::string &file) -> HANDLE {
                HANDLE h = INVALID_HANDLE_VALUE;
                for(int tries = 0; tries < 64; tries++){
                    h = CreateFileW(wide(file).c_str(), GENERIC_READ, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
                    if(h != INVALID_HANDLE_VALUE || GetLastError() != ERROR_SHARING_VIOLATION) break;
                    Sleep(10);
                }
                return h;
            };
            auto inUse = [](const std::string &w, const char* what){
                return w.find(what) != std::string::npos && w.find("could not be opened (in use: ") != std::string::npos &&
                       w.find("Permission denied") == std::string::npos;
            };
            std::vector<uint16_t> part(8*32*32, 9);
            {
                const HANDLE h = holdAlone(a+"/0.0.0");
                const double t0 = nowMs();
                const std::string r = readBack(a, d), w = writePart(a, part);
                const double took = nowMs()-t0;
                if(h != INVALID_HANDLE_VALUE) CloseHandle(h);
                check(err.empty() && h != INVALID_HANDLE_VALUE && inUse(r, "The chunk file ") && r.find("0.0.0") != std::string::npos && took < 1000,
                      "a read of a chunk file that another handle holds alone fails at once as a file in use ("+std::to_string((int)took)+" ms) "+r);
                check(h != INVALID_HANDLE_VALUE && inUse(w, "The chunk file ") && w.find("0.0.0") != std::string::npos,
                      "a crop write into a chunk file that another handle holds alone fails as a file in use "+w);
                // (the crop write may have written other chunks of its region before it failed: written whole
                // again, and then read. In two statements: the operands of one + may be evaluated in either
                // order, and GCC calls the right one first, so that the read ran before the write)
                const std::string rewritten = write(a, d, false, false);
                const std::string after = rewritten+readBack(a, d);
                check(after.empty(), "the array is written and read again once the handle is let go "+after);
            }
            {
                const HANDLE h = holdAlone(sh+"/c/0/0/0");
                const std::string r = readBack(sh, d), w = writePart(sh, part);
                if(h != INVALID_HANDLE_VALUE) CloseHandle(h);
                check(errShards.empty() && h != INVALID_HANDLE_VALUE && inUse(r, "The shard "),
                      "a read of a shard that another handle holds alone fails as a file in use "+r);
                check(h != INVALID_HANDLE_VALUE && inUse(w, "The shard "),
                      "a crop write into a shard that another handle holds alone fails as a file in use "+w);
                const std::string rewritten = write(sh, d, false, false);
                const std::string after = rewritten+readBack(sh, d);
                check(after.empty(), "the sharded array is written and read again once the handle is let go "+after);
            }
            {
                // a folder in a chunk file's place may not be opened as a file: not a file in use
                err = write(a, d, false, false);
                std::error_code e2;
                std::filesystem::remove(std::filesystem::u8path(a+"/0.0.0"), e2);
                std::filesystem::create_directories(std::filesystem::u8path(a+"/0.0.0"), e2);
                const std::string r = readBack(a, d);
                std::filesystem::remove_all(std::filesystem::u8path(a+"/0.0.0"), e2);
                check(err.empty() && r.find("could not be opened (Permission denied)") != std::string::npos && r.find("in use") == std::string::npos,
                      "a read of a folder in a chunk file's place still fails with Permission denied "+r);
            }
        }
        // A v2 array's .zarray that cannot be removed once a v3 zarr.json is written beside it (here a
        // read-only one, which a remove does not wait for) is an error, and is left as it was: through 1.8.2
        // it stayed with no error, and as the file read first the array went on being opened as the v2 array
        // it was. For write_zarray of a v3 array over the v2 one, and for convert_to_v3.
        for(const bool convert : {false, true}){
            const std::string m = dir+(convert ? "/kept_convert.zarr" : "/kept_v3.zarr");
            create(m, 2);
            const std::wstring f = wide(m+"/.zarray");
            const DWORD attributes = GetFileAttributesW(f.c_str());
            const bool readOnly = attributes != INVALID_FILE_ATTRIBUTES && SetFileAttributesW(f.c_str(), attributes | FILE_ATTRIBUTE_READONLY);
            const std::string before = bytesOf(m+"/.zarray");
            std::string w;
            const double t0 = nowMs();
            try{
                if(convert){
                    zarr Z(m);
                    Z.convert_to_v3();
                }
                else create(m, 3);
            }
            catch(const std::string &x){ w = x; }
            const double took = nowMs()-t0;
            const bool same = !before.empty() && bytesOf(m+"/.zarray") == before;
            const bool noJson = !std::filesystem::exists(std::filesystem::u8path(m+"/zarr.json"), ec);
            if(readOnly) SetFileAttributesW(f.c_str(), attributes);
            check(readOnly && w.rfind("cannotOpenZarray:", 0) == 0 && w.find(".zarray") != std::string::npos && took < 1000 && same && noJson,
                  std::string(convert ? "convert_to_v3" : "write_zarray of a v3 array")+" over a read-only .zarray fails at once, the .zarray is left as it was"+
                  " and no zarr.json is left ("+std::to_string((int)took)+" ms) "+(w.empty() ? std::string("no error") : w)+(noJson ? "" : " (zarr.json left)"));
        }
        // A .zarray held open for 3 s by a handle that shares nothing (not even reading: so it cannot be
        // opened to see whether it is there) fails write_zarray of a v3 array after the remove's wait
        {
            const std::string m = dir+"/kept_held.zarr";
            create(m, 2);
            const std::string before = bytesOf(m+"/.zarray");
            // (an open that shares nothing fails while any other handle is open on the file, as a scanner's or
            // indexer's may be for a moment after the file was written: tried again for up to about 1 s)
            HANDLE h = INVALID_HANDLE_VALUE;
            for(int tries = 0; tries < 64; tries++){
                h = CreateFileW(wide(m+"/.zarray").c_str(), GENERIC_READ, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
                if(h != INVALID_HANDLE_VALUE || GetLastError() != ERROR_SHARING_VIOLATION) break;
                Sleep(10);
            }
            std::thread t;
            if(h != INVALID_HANDLE_VALUE) t = std::thread([h]{ Sleep(3000); CloseHandle(h); });
            std::string w;
            const double t0 = nowMs();
            try{ create(m, 3); }
            catch(const std::string &x){ w = x; }
            const double took = nowMs()-t0;
            if(t.joinable()) t.join();
            const bool same = !before.empty() && bytesOf(m+"/.zarray") == before;
            const bool noJson = !std::filesystem::exists(std::filesystem::u8path(m+"/zarr.json"), ec);
            check(h != INVALID_HANDLE_VALUE && w.rfind("cannotOpenZarray:", 0) == 0 && took >= 1800 && took < 6000 && same && noJson,
                  "write_zarray of a v3 array over a .zarray held open for 3 s by a handle that shares nothing fails after about 2 s, the .zarray is left as it was"
                  " and no zarr.json is left ("+std::to_string((int)took)+" ms) "+(w.empty() ? std::string("no error") : w)+(noJson ? "" : " (zarr.json left)"));
        }
    }

    std::filesystem::remove_all(std::filesystem::u8path(dir), ec);
    std::printf("\n%d/%d checks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
