// Windows only: arrays named by an extended-length path (\\?\C:\..., the form that lifts Windows' limit of 260
// characters), which Windows gives to the file system as it is: '/' is no separator there. Through 1.8.2 the
// library joined its own parts of a path (folder + "/.zarray", + "/" + a chunk's key) with '/', so that such an
// array could not be opened (metadataFileMissing) or written.
//
//   winExtendedTest <folder>    exit code 0 if every check passes
//
// For each, by a \\?\ path to a folder under <folder> (and once to a folder whose path is over 260 characters
// long): a v2 array with '.' keys and one with '/' keys made, written and read back; a v3 array of shards made,
// written and read back; a crop write into the v2 array, read back; a sparse write of zeros, which removes its
// chunk files; the metadata read again by a new zarr; convert_to_v3 of the v2 array, read back as v3; and an
// array by a path with '/' after the prefix, whose folders the library makes. The files are then looked for by
// their extended-length paths joined with '\\', with Windows' functions, so that a check passes only where they
// were written where they belong.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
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
static std::string narrow(const std::wstring &w){
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), NULL, 0, NULL, NULL);
    std::string s((size_t)n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, NULL, NULL);
    return s;
}

static const V shape = {40, 32, 20}, zeros = {0, 0, 0};
static std::vector<uint16_t> data(const uint16_t base){
    std::vector<uint16_t> d(40*32*20);
    for(size_t i = 0; i < d.size(); i++) d[i] = (uint16_t)(base + i%977);
    return d;
}
static void create(const std::string &path, const int fmt, const std::string &sep){
    zarr Z;
    Z.set_fileName(path);
    if(fmt == 3) Z.set_zarr_format(3);
    Z.set_cname("lz4"); Z.set_order("F"); Z.set_dtype("<u2"); Z.set_shape(shape);
    Z.set_chunks(fmt == 3 ? V{32, 32, 16} : V{16, 16, 16});
    Z.set_dimension_separator(sep);
    if(fmt == 3){ Z.set_shard(true); Z.set_chunk_shape({16, 16, 16}); }
    Z.write_zarray();
}
static std::string write(const std::string &path, const std::vector<uint16_t> &d, const V &start, const V &end, const bool crop, const bool sparse){
    try{
        zarr Z(path);
        Z.set_chunkInfo(start, end);
        V size(3);
        for(int i = 0; i < 3; i++) size[i] = end[i]-start[i];
        if(parallelWriteZarr(Z, (void*)d.data(), start, end, size, 16, true, crop, sparse)) return "write: "+Z.get_errString();
    }
    catch(const std::string &e){ return "write: "+e; }
    catch(const std::exception &e){ return std::string("write: ")+e.what(); }
    return "";
}
static std::string readBack(const std::string &path, const std::vector<uint16_t> &want){
    try{
        zarr Z(path);
        Z.set_chunkInfo(zeros, shape);
        std::vector<uint16_t> got(want.size(), 7);
        const uint16_t fill = 0;
        if(parallelReadZarr(Z, got.data(), zeros, shape, shape, 16, true, false, false, &fill)) return "read: "+Z.get_errString();
        if(got != want) return "read: other values than were written";
    }
    catch(const std::string &e){ return "read: "+e; }
    catch(const std::exception &e){ return std::string("read: ")+e.what(); }
    return "";
}
// The test's own looks at the files, by their extended-length paths with Windows' functions alone (MinGW's
// std::filesystem lists a folder with _wopendir, which takes the full path into a buffer of 260 characters and
// lists another folder, or none, for a longer one)
static size_t filesUnder(const std::wstring &folder, const std::wstring &name = L""){
    size_t n = 0;
    WIN32_FIND_DATAW f;
    const HANDLE h = FindFirstFileExW((folder+L"\\*").c_str(), FindExInfoBasic, &f, FindExSearchNameMatch, NULL, 0);
    if(h == INVALID_HANDLE_VALUE) return 0;
    do{
        const std::wstring entry = f.cFileName;
        if(entry == L"." || entry == L"..") continue;
        if(f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) n += filesUnder(folder+L"\\"+entry, name);
        else if(name.empty() || entry == name) n++;
    } while(FindNextFileW(h, &f));
    FindClose(h);
    return n;
}
static bool isThere(const std::wstring &path){
    return GetFileAttributesW(path.c_str()) != INVALID_FILE_ATTRIBUTES;
}
static void removeTree(const std::wstring &folder){
    WIN32_FIND_DATAW f;
    const HANDLE h = FindFirstFileExW((folder+L"\\*").c_str(), FindExInfoBasic, &f, FindExSearchNameMatch, NULL, 0);
    if(h != INVALID_HANDLE_VALUE){
        do{
            const std::wstring entry = f.cFileName;
            if(entry == L"." || entry == L"..") continue;
            const std::wstring path = folder+L"\\"+entry;
            if(f.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) removeTree(path);
            else{
                SetFileAttributesW(path.c_str(), FILE_ATTRIBUTE_NORMAL);
                DeleteFileW(path.c_str());
            }
        } while(FindNextFileW(h, &f));
        FindClose(h);
    }
    RemoveDirectoryW(folder.c_str());
}
static void makeTree(const std::wstring &folder){   // (an extended-length path: \\?\C:\...)
    for(size_t i = folder.find(L'\\', 7); i != std::wstring::npos; i = folder.find(L'\\', i+1))
        CreateDirectoryW(folder.substr(0, i).c_str(), NULL);
    CreateDirectoryW(folder.c_str(), NULL);
}

// Every check by the extended-length form of the folder plain (an absolute path with '\'), which must exist
static void checks(const std::wstring &plain, const std::string &what){
    const std::string ext = narrow(L"\\\\?\\"+plain);
    // (the files looked for by the extended-length form too, joined with '\\')
    const std::wstring folder = L"\\\\?\\"+plain;
    std::printf("-- %s: %zu characters\n", what.c_str(), ext.size());
    for(const std::string sep : {".", "/"}){
        const std::string name = std::string("v2_")+(sep == "." ? "dot" : "slash")+".zarr";
        const std::string a = ext+"\\"+name;
        const std::wstring plainA = folder+L"\\"+std::wstring(name.begin(), name.end());
        std::string err;
        try{ create(a, 2, sep); }
        catch(const std::string &e){ err = "create: "+e; }
        const std::vector<uint16_t> d = data(3);
        if(err.empty()) err = write(a, d, zeros, shape, false, false);
        if(err.empty()) err = readBack(a, d);
        // (12 chunks of 16^3, each a file where it belongs)
        const size_t chunkFiles = filesUnder(plainA)-filesUnder(plainA, L".zarray");
        check(err.empty() && isThere(plainA+L"\\.zarray") && chunkFiles == 12,
              what+": a v2 array with '"+sep+"' keys made, written and read back ("+std::to_string(chunkFiles)+" chunk files) "+err);
        // a crop write, read back
        std::vector<uint16_t> want = d;
        const V cs = {8, 4, 2}, ce = {30, 20, 18};
        std::vector<uint16_t> crop((ce[0]-cs[0])*(ce[1]-cs[1])*(ce[2]-cs[2]), 4242);
        for(uint64_t z = cs[2]; z < ce[2]; z++) for(uint64_t y = cs[1]; y < ce[1]; y++) for(uint64_t x = cs[0]; x < ce[0]; x++)
            want[x+y*shape[0]+z*shape[0]*shape[1]] = 4242;
        err = write(a, crop, cs, ce, true, false);
        if(err.empty()) err = readBack(a, want);
        check(err.empty(), what+": a crop write into it, read back "+err);
        // the metadata read again
        try{
            zarr R(a);
            err = R.get_shape(0) == shape[0] && R.get_shape(1) == shape[1] && R.get_shape(2) == shape[2] && R.get_dimension_separator() == sep ? "" : "other metadata than was written";
        }
        catch(const std::string &e){ err = e; }
        check(err.empty(), what+": its metadata read by a new zarr "+err);
        if(sep == "/"){
            // convert_to_v3, read back as v3
            try{
                zarr C(a);
                C.convert_to_v3();
                zarr R(a);
                err = R.get_zarr_format() == 3 ? "" : "not v3";
            }
            catch(const std::string &e){ err = "convert: "+e; }
            if(err.empty()) err = readBack(a, want);
            check(err.empty() && isThere(plainA+L"\\zarr.json") && !isThere(plainA+L"\\.zarray"),
                  what+": convert_to_v3, read back "+err);
        }
        else{
            // a sparse write of zeros removes every chunk file
            const std::vector<uint16_t> none(d.size(), 0);
            err = write(a, none, zeros, shape, false, true);
            if(err.empty()) err = readBack(a, none);
            const size_t left = filesUnder(plainA)-filesUnder(plainA, L".zarray");
            check(err.empty() && left == 0 && isThere(plainA+L"\\.zarray"), what+": a sparse write of zeros removes its chunk files ("+std::to_string(left)+" left) "+err);
        }
    }
    // a v3 array of shards
    {
        const std::string a = ext+"\\v3.zarr";
        std::string err;
        try{ create(a, 3, "/"); }
        catch(const std::string &e){ err = "create: "+e; }
        const std::vector<uint16_t> d = data(11);
        if(err.empty()) err = write(a, d, zeros, shape, false, false);
        if(err.empty()) err = readBack(a, d);
        const size_t shards = filesUnder(folder+L"\\v3.zarr")-filesUnder(folder+L"\\v3.zarr", L"zarr.json");
        check(err.empty() && isThere(folder+L"\\v3.zarr\\zarr.json") && shards == 4,
              what+": a v3 array of shards made, written and read back ("+std::to_string(shards)+" shard files) "+err);
    }
    // and a path given with '/' after the prefix, and a folder made by the write itself (mkdir by that path)
    {
        const std::string a = ext+"/made/by/the/write/v2.zarr";
        std::string err;
        try{ create(a, 2, "/"); }
        catch(const std::string &e){ err = "create: "+e; }
        const std::vector<uint16_t> d = data(5);
        if(err.empty()) err = write(a, d, zeros, shape, false, false);
        if(err.empty()) err = readBack(a, d);
        check(err.empty() && isThere(folder+L"\\made\\by\\the\\write\\v2.zarr\\.zarray"),
              what+": an array by a path with '/' after the prefix, its folders made by the library "+err);
    }
}

int main(int argc, char** argv){
    if(argc < 2){
        std::fprintf(stderr, "usage: winExtendedTest <folder>\n");
        return 2;
    }
    std::error_code ec;
    std::wstring base = std::filesystem::absolute(std::filesystem::u8path(argv[1]), ec).wstring();
    for(wchar_t &c : base) if(c == L'/') c = L'\\';
    while(!base.empty() && base.back() == L'\\') base.pop_back();
    const std::wstring dir = base+L"\\czwinextended_"+std::to_wstring(GetCurrentProcessId());
    removeTree(L"\\\\?\\"+dir);
    makeTree(L"\\\\?\\"+dir);
    checks(dir, "short path");
    // a folder whose path is over 260 characters long (made here by its extended-length form)
    const std::wstring deep = dir+L"\\"+std::wstring(120, L'd')+L"\\"+std::wstring(120, L'e');
    makeTree(L"\\\\?\\"+deep);
    check(isThere(L"\\\\?\\"+deep), "the folder over 260 characters is made ("+std::to_string(deep.size())+" characters)");
    checks(deep, "path over 260 characters");
    removeTree(L"\\\\?\\"+dir);
    check(!isThere(L"\\\\?\\"+dir), "the test's folders are removed");
    std::printf("\n%d/%d checks passed\n", total-failures, total);
    return failures ? 1 : 0;
}
