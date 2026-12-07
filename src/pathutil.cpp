#include "pathutil.h"
#include <cerrno>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <share.h>
#include <stdlib.h>
#include <sys/stat.h>
#include "winretry.h"
#if defined(__GLIBCXX__)
#include <ext/stdio_filebuf.h>
#endif

std::wstring widePath(const std::string &path){
    if(path.empty()) return std::wstring();
    UINT codePage = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    int n = MultiByteToWideChar(codePage, flags, path.data(), (int)path.size(), NULL, 0);
    if(n <= 0){
        codePage = CP_ACP;
        flags = 0;
        n = MultiByteToWideChar(codePage, flags, path.data(), (int)path.size(), NULL, 0);
    }
    if(n <= 0) return std::wstring();
    std::wstring wide((size_t)n, L'\0');
    if(MultiByteToWideChar(codePage, flags, path.data(), (int)path.size(), &wide[0], n) != n) return std::wstring();
    // An extended-length path (\\?\C:\..., \\?\UNC\server\share\...) is given to the file system as it is,
    // with no change of separators: there '/' is no separator but a character of a name, so that the library's
    // own joins (folder + "/.zarray", + "/" + a chunk's key, with '/' between its parts) named files that are not
    // there. Such a path has its '/' turned into '\' and repeated separators made one, after its prefix (which is
    // also taken written with '/', as the library's folder making writes it). Every other path is as it was.
    auto separator = [](const wchar_t c){ return c == L'\\' || c == L'/'; };
    if(wide.size() >= 4 && separator(wide[0]) && separator(wide[1]) && wide[2] == L'?' && separator(wide[3])){
        std::wstring extended(L"\\\\?\\");
        extended.reserve(wide.size());
        for(size_t i = 4; i < wide.size(); i++){
            if(!separator(wide[i])) extended.push_back(wide[i]);
            else if(extended.back() != L'\\') extended.push_back(L'\\');
        }
        return extended;
    }
    return wide;
}

namespace {
// Whether a Windows error says that another handle on the file is in the way of an open or a remove: the
// file is open elsewhere, in another program or in this one, in a way that does not share what was asked for
// (a sharing violation), or a range of it is locked (a lock violation). Windows' C runtime reports both as
// EACCES, the errno of a file that may not be accessed at all, whose text is "Permission denied": the
// library's own opens and removes report them as EBUSY, for which openFailure has words of its own.
bool heldElsewhere(const DWORD e){
    return e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION;
}

// The file opened as the C runtime's fopen opens it for a stream of this mode (the same access, creation,
// sharing and text or binary mode: libstdc++ opens a stream by name with _wfopen), but with a handle that
// child processes do not inherit, from the open itself (_O_NOINHERIT; a handle made inheritable and then
// changed could be inherited in between). Its descriptor, or -1 with errno set as fopen sets it, but for a
// file that another handle is in the way of (EBUSY: see heldElsewhere).
int openDescriptor(const std::string &path, const std::ios::openmode mode){
    const std::ios::openmode in = std::ios::in, out = std::ios::out, trunc = std::ios::trunc, app = std::ios::app;
    const std::ios::openmode how = mode & (in | out | trunc | app);
    int flags;
    if(how == in) flags = _O_RDONLY;                                                                // "r"
    else if(how == out || how == (out | trunc)) flags = _O_WRONLY | _O_CREAT | _O_TRUNC;             // "w"
    else if(how == app || how == (out | app)) flags = _O_WRONLY | _O_CREAT | _O_APPEND;              // "a"
    else if(how == (in | out)) flags = _O_RDWR;                                                      // "r+"
    else if(how == (in | out | trunc)) flags = _O_RDWR | _O_CREAT | _O_TRUNC;                        // "w+"
    else if(how == (in | app) || how == (in | out | app)) flags = _O_RDWR | _O_CREAT | _O_APPEND;    // "a+"
    else{
        errno = EINVAL;
        return -1;
    }
    // (without "b": text or binary as the runtime's default says, as fopen decides it)
    if(mode & std::ios::binary) flags |= _O_BINARY;
    flags |= _O_NOINHERIT;
    const std::wstring wide = widePath(path);
    int fd = -1;
    const errno_t e = wide.empty() ? _sopen_s(&fd, path.c_str(), flags, _SH_DENYNO, _S_IREAD | _S_IWRITE)
                                   : _wsopen_s(&fd, wide.c_str(), flags, _SH_DENYNO, _S_IREAD | _S_IWRITE);
    if(e != 0){
        // (the Windows error of the open that failed: it is the thread's last error still, and the runtime
        // keeps it beside the errno it made of it, in _doserrno. Both must say that the file is held: one that
        // an earlier call left behind is then never taken for this open's. Nothing is done for it before the
        // open, or after one that succeeds.)
        const DWORD last = GetLastError();
        errno = e == EACCES && heldElsewhere(last) && heldElsewhere(_doserrno) ? EBUSY : e;
        return -1;
    }
    return fd;
}

// A stream opened on such a file. libstdc++'s stdio_filebuf takes the descriptor (fdopen) and is swapped
// into the stream's own filebuf, which then is open as if the stream had opened the file by name: is_open,
// close and the stream's state are the stream's own, and closing or destroying the stream closes the
// descriptor. Its buffer is the stdio_filebuf's, a new one of the default size (a pubsetbuf on the stream
// before the open would be dropped); the swap does not exchange the codecvt, which both take from the global
// locale and which for char converts nothing. The file is opened, so created or truncated, before fdopen
// makes the stream: should fdopen fail (the C runtime's table of streams full, EMFILE), the file has been
// touched already, where _wfopen made the stream first. As a stream's open(): failbit if it is open already
// or the file cannot be opened (errno as the open set it), else its state cleared.
template <class Stream>
void openStream(Stream &f, const std::string &path, const std::ios::openmode mode){
#if defined(__GLIBCXX__)
    if(f.is_open()){
        f.setstate(std::ios::failbit);
        return;
    }
    const int fd = openDescriptor(path, mode);
    if(fd < 0){
        f.setstate(std::ios::failbit);
        return;
    }
    __gnu_cxx::stdio_filebuf<char> opened(fd, mode);
    if(!opened.is_open()){
        const int e = errno;
        _close(fd);
        errno = e;
        f.setstate(std::ios::failbit);
        return;
    }
    f.rdbuf()->swap(opened);
    f.clear();
    if((mode & std::ios::ate) && f.rdbuf()->pubseekoff(0, std::ios::end, mode) == std::streampos(std::streamoff(-1))){
        f.rdbuf()->close();
        f.setstate(std::ios::failbit);
    }
#else
    // (another C++ library than libstdc++, which no build of cpp-zarr's own uses on Windows: its streams
    // open the file themselves, with a handle that child processes inherit)
    const std::wstring wide = widePath(path);
    if(wide.empty()) f.open(path, mode);
    else f.open(wide.c_str(), mode);
#endif
}
}

void openPath(std::ifstream &f, const std::string &path, std::ios::openmode mode){
    openStream(f, path, mode | std::ios::in);
}

void openPath(std::ofstream &f, const std::string &path, std::ios::openmode mode){
    openStream(f, path, mode | std::ios::out);
}

FILE* fopenPath(const std::string &path, const char* mode){
    // (through the same open: not inherited either; as for streams, the file is opened, so created or
    // truncated, before _fdopen makes the stream)
    std::ios::openmode m = mode[0] == 'r' ? std::ios::in : mode[0] == 'w' ? std::ios::out | std::ios::trunc : std::ios::out | std::ios::app;
    if(mode[0] != 'r' && mode[0] != 'w' && mode[0] != 'a'){
        errno = EINVAL;
        return nullptr;
    }
    for(const char* c = mode+1; *c; c++){
        if(*c == '+') m |= std::ios::in | std::ios::out;
        else if(*c == 'b') m |= std::ios::binary;
    }
    const int fd = openDescriptor(path, m);
    if(fd < 0) return nullptr;
    FILE* file = _fdopen(fd, mode);
    if(!file){
        const int e = errno;
        _close(fd);
        errno = e;
    }
    return file;
}

int removePath(const std::string &path){
    const std::wstring wide = widePath(path);
    if(wide.empty()) return remove(path.c_str());
    // (waiting for a handle that is in the way: see winretry.h)
    const DWORD e = cppzarrUntilLetGo([&]{ return DeleteFileW(wide.c_str()) != 0; }, wide.c_str());
    if(e == 0) return 0;
    // (a file that another handle was in the way of for all of the wait: EBUSY, see heldElsewhere)
    errno = e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND ? ENOENT : heldElsewhere(e) ? EBUSY : EACCES;
    return -1;
}

int mkdirPath(const std::string &path){
    const std::wstring wide = widePath(path);
    return wide.empty() ? _mkdir(path.c_str()) : _wmkdir(wide.c_str());
}

bool missingOnOpen(const std::string &path, const int e){
    if(e == ENOENT || e == ENOTDIR) return true;
    if(e != 0) return false;
    const std::wstring wide = widePath(path);
    if((wide.empty() ? GetFileAttributesA(path.c_str()) : GetFileAttributesW(wide.c_str())) != INVALID_FILE_ATTRIBUTES) return false;
    const DWORD g = GetLastError();
    return g == ERROR_FILE_NOT_FOUND || g == ERROR_PATH_NOT_FOUND;
}
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>

void openPath(std::ifstream &f, const std::string &path, std::ios::openmode mode){
    f.open(path, mode);
}

void openPath(std::ofstream &f, const std::string &path, std::ios::openmode mode){
    f.open(path, mode);
}

FILE* fopenPath(const std::string &path, const char* mode){
    return fopen(path.c_str(), mode);
}

int removePath(const std::string &path){
    return remove(path.c_str());
}

int mkdirPath(const std::string &path){
    return mkdir(path.c_str(), 0777);
}

bool missingOnOpen(const std::string &path, const int e){
    (void)path;
    return e == ENOENT || e == ENOTDIR;
}

int openRetrying(const char* path, const int flags, const int mode){
    int fd;
    do fd = ::open(path, flags, mode);
    while(fd < 0 && errno == EINTR);
    return fd;
}
#endif

std::string openFailure(const int e){
#ifdef _WIN32
    // (a file that another handle is in the way of: see heldElsewhere. The C runtime's own text for EBUSY,
    // "Resource device", says nothing of it.)
    if(e == EBUSY) return "in use: the file is open in another program, or elsewhere in this one";
#endif
    return e ? std::generic_category().message(e) : std::string("unknown error");
}
