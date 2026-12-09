#ifndef CPPZARR_PATHUTIL_H
#define CPPZARR_PATHUTIL_H
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <string>
#ifndef _WIN32
#include <sys/stat.h>
#endif

// Opening files by their path, inside the library. Paths are UTF-8 on every platform. On Windows they are opened
// with Windows' wide-character functions, so that names in any script open: its narrow functions read a path's
// bytes in the ANSI code page, so that an array in a folder named "café µm" or "日本" could not be read or written
// from Python, Java or C++, which pass UTF-8. A path whose bytes are not valid UTF-8 is read in the ANSI code page,
// as callers that passed such paths before had them read (MATLAB's mxArrayToString, a narrow argv). cpp-tiff reads
// paths by the same rule. (Not installed: the library's functions take paths as std::string or char*, by this rule.)
// On Windows the files are also opened so that child processes do not inherit them (a child started by another
// thread of the program would otherwise hold them open until it ended, and a write could not move its temporary
// file into place), and removePath and renameReplace (helperfunctions.h) wait up to 2 seconds for another
// program's handle that is in the way of the file, trying again after pauses that at Windows' default timer
// tick come to some 16 ms or more each (see winretry.h).
#ifdef _WIN32
// The path in UTF-16, by that rule (empty for an empty path)
std::wstring widePath(const std::string &path);
#endif
void openPath(std::ifstream &f, const std::string &path, std::ios::openmode mode = std::ios::in);
void openPath(std::ofstream &f, const std::string &path, std::ios::openmode mode = std::ios::out);
FILE* fopenPath(const std::string &path, const char* mode);
// As remove and mkdir (0, or -1 with errno set). On Windows a file that another handle is in the way of, for
// longer than the remove waits, sets EBUSY (as an open of such a file does: see openFailure), not the EACCES
// of a file that may not be removed at all (a read-only one, a folder).
int removePath(const std::string &path);
int mkdirPath(const std::string &path);
// Whether a chunk or shard file that could not be opened is missing, so that it reads as the fill
// value, by the errno its open set (e; 0 if it set none): only when the file, or a folder on its
// path, is not there (ENOENT, ENOTDIR), as zarr-python decides. Any other failure (too many open
// files, no permission, an I/O error) is an error. (On Windows, where a stream's open may leave
// errno unset, also when the path's attributes cannot be read because it, or a folder on its path,
// is not there. Windows' C runtime also reports some network and path-length errors, a network path
// or share that is not there or a name too long, as ENOENT, so that there those count as missing.)
bool missingOnOpen(const std::string &path, int e);
// What an open or a remove that failed with errno e (0: none set) ran into, for an error message: the
// system's text for e. On Windows the library's opens and removes tell a file that another handle is in the
// way of (it is open in another program, or elsewhere in this one, without sharing what the open or remove
// needs, or a range of it is locked: Windows' sharing and lock violations) from one that may not be accessed
// ("Permission denied"), which Windows' C runtime does not: they set EBUSY for it, and the text says that the
// file is in use. Nothing else depends on which of the two it is: neither is a missing file.
std::string openFailure(int e);

// The library's own functions that its headers do not install, kept out of its exports where they share a name with
// cpp-tiff's (both libraries are linked -Bsymbolic on Linux, so that the library's own calls are bound to its own
// definitions, but a program or module that calls such a name and has both libraries loaded binds it to whichever was
// loaded first). On Windows, where a function's visibility does not decide what a DLL exports, CMakeLists.txt keeps
// them out of the DLL's exports by name. (folderExists, which cpp-tiff also exports, had no caller and is gone.)
#if defined(__GNUC__) && !defined(_WIN32)
#define CPPZARR_LOCAL __attribute__((visibility("hidden")))
#else
#define CPPZARR_LOCAL
#endif
// Makes a folder and any of its parents that are missing ("mkdir -p"; helperfunctions.cpp)
CPPZARR_LOCAL void mkdirRecursive(const char *dir);

// (Inline, in an unnamed namespace: the library's own, not among its exports)
namespace {
// Whether something is at path, as a read would find it: not when it, or a folder on its path, is not there
// (stat's ENOENT, ENOTDIR; on Windows the path's attributes, by missingOnOpen's rule). Unlike opening it, this
// does not depend on whether the file may be read or another program holds it open without sharing it.
inline bool pathIsThere(const std::string &path){
#ifdef _WIN32
    return !missingOnOpen(path, 0);
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 || (errno != ENOENT && errno != ENOTDIR);
#endif
}

// Removes the file at path, which is to be gone from now on (a chunk's file that is now stored as no file, a
// .zarray that a zarr.json replaced). True when nothing is there afterwards: removed, or not there (ENOENT,
// ENOTDIR: one call), or gone at a second look after a failed remove (another writer may have removed it
// meanwhile). False, with errno as the remove left it, when it is still there.
inline bool removeToGone(const std::string &path){
    if(removePath(path) == 0) return true;
    const int e = errno;
    if(e == ENOENT || e == ENOTDIR) return true;
    const bool there = pathIsThere(path);
    errno = e;
    return !there;
}
}
#ifndef _WIN32
// open(2), asked again while a signal interrupts it (EINTR), as the reads' pread loops do: -1 with
// errno set, as open's
int openRetrying(const char* path, int flags, int mode = 0);
#endif

#endif
