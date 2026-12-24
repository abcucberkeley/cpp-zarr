// Ordinary calls do nothing that takes a lock of the C library's which fork() leaves as it is (Linux): a child forked while
// another thread of its parent held it waited for ever in its own first call.
// - No C++ exception, not even one that the library catches itself: before glibc 2.35 throwing takes the lock of the list of
//   loaded libraries. Opening an array threw for each key it lacked.
// - The program's random() goes on where it was: srandom(), which the names of temporary files called, takes random()'s lock.
// The unwinder's _Unwind_RaiseException, through which every throw goes, is counted here in place of the shared libgcc's.
// usage: noThrowTest <folder>
#include "helperfunctions.h"
#include "parallelreadzarr.h"
#include "parallelwritezarr.h"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <set>
#include <string>
#include <unwind.h>
#include <vector>

static std::atomic<int> thrown{0};
extern "C" __attribute__((visibility("default"))) _Unwind_Reason_Code _Unwind_RaiseException(_Unwind_Exception* e){
    typedef _Unwind_Reason_Code (*Raise)(_Unwind_Exception*);
    static const Raise raise = (Raise)dlsym(RTLD_NEXT, "_Unwind_RaiseException");
    thrown++;
    return raise(e);
}

// (getentropy, made to fail as on a system that lacks or forbids it)
static std::atomic<bool> noEntropy{false};
static std::atomic<int> asked{0};
extern "C" __attribute__((visibility("default"))) int getentropy(void* p, size_t n){
    typedef int (*Get)(void*, size_t);
    static const Get get = (Get)dlsym(RTLD_NEXT, "getentropy");
    asked++;
    if(noEntropy || !get){
        errno = ENOSYS;
        return -1;
    }
    return get(p, n);
}

static int failed = 0, checks = 0;
static void calls(const std::string &name, const std::function<bool()> &f){
    const int before = thrown;
    srandom(5);
    const long expected = random();
    srandom(5);
    bool ok = false;
    try{
        ok = f();
    }
    catch(const std::string &e){
        std::printf("%s: %s\n", name.c_str(), e.c_str());
    }
    const int n = thrown-before;
    const bool same = random() == expected;
    checks++;
    if(ok && !n && same) return;
    failed++;
    std::printf("FAIL %s: %d exceptions%s%s\n", name.c_str(), n, same ? "" : ", random() changed", ok ? "" : ", and the call failed");
}

int main(int argc, char** argv){
    if(argc < 2) return 2;
    const std::string dir = std::string(argv[1])+"/nothrow";
    const std::vector<uint64_t> shape{40, 24, 10}, zero{0, 0, 0}, from{3, 5, 2}, to{30, 20, 9}, crop{27, 15, 7};
    std::vector<uint16_t> a(40*24*10), b(a.size()), part(27*15*7, 9);
    for(size_t i = 0; i < a.size(); i++) a[i] = (uint16_t)(i*7);
    struct Kind { std::string name; int format; std::string cname, separator, order; bool shard; std::vector<uint64_t> subfolders; };
    std::vector<Kind> kinds;
    for(const char* c : {"lz4", "lz4hc", "blosclz", "zlib", "zstd", "gzip", "none"}){
        kinds.push_back({std::string("v2 ")+c, 2, c, ".", "F", false, {}});
        kinds.push_back({std::string("v3 ")+c, 3, c, "/", "C", false, {}});
        kinds.push_back({std::string("v3 shards ")+c, 3, c, "/", "C", true, {}});
    }
    kinds.push_back({"v2 C order, /", 2, "zstd", "/", "C", false, {}});
    kinds.push_back({"v2 subfolders", 2, "zstd", ".", "F", false, {2, 2, 2}});
    int n = 0;
    for(const Kind &k : kinds){
        const std::string path = dir+std::to_string(n++)+".zarr";
        std::remove((path+"/.zarray").c_str());
        std::remove((path+"/zarr.json").c_str());
        calls(k.name+": create", [&]{
            zarr z;
            z.set_fileName(path);
            if(k.format == 3) z.set_zarr_format(3);
            z.set_cname(k.cname);
            z.set_order(k.order);
            z.set_dimension_separator(k.separator);
            z.set_shape(shape);
            z.set_chunks({16, 16, 5});
            if(!k.subfolders.empty()) z.set_subfolders(k.subfolders);
            if(k.shard){
                z.set_shard(true);
                z.set_chunk_shape({8, 8, 5});
            }
            z.write_zarray();
            return true;
        });
        const auto read = [&](const std::vector<uint64_t> &s, const std::vector<uint64_t> &e, const std::vector<uint64_t> &sh, void* to){
            zarr z(path);
            z.set_chunkInfo(s, e);
            return !parallelReadZarr(z, to, s, e, sh, 16, true);
        };
        const auto write = [&](const std::vector<uint64_t> &s, const std::vector<uint64_t> &e, const std::vector<uint64_t> &sh, const void* from, const bool crop){
            zarr z(path);
            z.set_chunkInfo(s, e);
            return !parallelWriteZarr(z, const_cast<void*>(from), s, e, sh, 16, true, crop);
        };
        calls(k.name+": read with no chunk there", [&]{ return read(zero, shape, shape, b.data()); });
        calls(k.name+": write", [&]{ return write(zero, shape, shape, a.data(), false); });
        calls(k.name+": read", [&]{ return read(zero, shape, shape, b.data()) && a == b; });
        calls(k.name+": read of a region", [&]{ return read(from, to, crop, b.data()); });
        calls(k.name+": write of a region", [&]{ return write(from, to, crop, part.data(), true); });
        calls(k.name+": created again", [&]{
            zarr z(path);
            z.write_zarray();
            return true;
        });
        if(k.format == 2){
            // (as other writers leave them: without the keys cpp-zarr adds, and without a separator, which means ".")
            std::string text;
            {
                std::ifstream f(path+"/.zarray");
                nlohmann::json j = nlohmann::json::parse(f);
                j.erase("subfolders");
                if(k.separator == ".") j.erase("dimension_separator");
                text = j.dump();
            }
            if(k.subfolders.empty()){
                std::ofstream(path+"/.zarray") << text;
                calls(k.name+": read without the keys an array may lack", [&]{ return read(zero, shape, shape, b.data()); });
                if(k.cname != "zlib") calls(k.name+": converted to v3", [&]{
                    zarr(path).convert_to_v3();
                    return read(zero, shape, shape, b.data());
                });
            }
        }
    }
    // Other data types and fill values
    for(const int format : {2, 3}) for(const char* dtype : {"|b1", "|u1", "<i8", "<f2", "<f4", "<c8", "<c16"}) for(const char* fill : {"0", "NaN"}){
        if(std::string(fill) == "NaN" && dtype[1] != 'f' && dtype[1] != 'c') continue;
        const std::string path = dir+std::to_string(n++)+".zarr";
        std::remove((path+"/.zarray").c_str());
        std::remove((path+"/zarr.json").c_str());
        calls("v"+std::to_string(format)+" "+dtype+", fill value "+fill+": create and open", [&]{
            zarr z;
            z.set_fileName(path);
            if(format == 3) z.set_zarr_format(3);
            z.set_dtype(dtype);
            z.set_fill_value(std::string(fill));
            z.set_shape(shape);
            z.set_chunks({16, 16, 5});
            z.write_zarray();
            return zarr(path).get_dtype() == dtype;
        });
    }
    // The names of temporary files: version 4 UUIDs, each another one, also without getentropy
    for(const bool without : {false, true}){
        noEntropy = without;
        const int before = asked;
        std::set<std::string> names;
        bool form = true;
        for(int k = 0; k < 1000; k++){
            const std::string u = generateUUID();
            form = form && u.size() == 36 && u[14] == '4' && std::string("89ab").find(u[19]) != std::string::npos;
            for(size_t c = 0; form && c < u.size(); c++) form = c == 8 || c == 13 || c == 18 || c == 23 ? u[c] == '-' : std::string("0123456789abcdef").find(u[c]) != std::string::npos;
            names.insert(u);
        }
        const bool ok = form && names.size() == 1000 && asked == before+1000;
        checks++;
        if(!ok) failed++;
        std::printf("%snames of temporary files%s (%s)\n", ok ? "" : "FAIL ", without ? " without getentropy" : "", names.begin()->c_str());
    }
    noEntropy = false;
    // (that the count works: a missing array is an error, which is thrown)
    const int before = thrown;
    try{
        zarr z(dir+"_missing.zarr");
    }
    catch(const std::string&){}
    if(thrown == before){
        failed++;
        std::printf("FAIL the library's exceptions are not counted\n");
    }
    std::printf("%d kinds of calls, %d wrong: %s\n", checks, failed, failed ? "FAIL" : "OK");
    return failed ? 1 : 0;
}
