#ifndef CPPZARR_WINRETRY_H
#define CPPZARR_WINRETRY_H
// Windows only, inside the library (not installed), and included after <windows.h>: moving and removing a
// file that another program's handle is in the way of. On Windows a file cannot be moved or removed while a
// handle on it is open that does not share it for delete, and a file cannot be moved onto one that is open
// at all: a virus scanner, an indexer, another reader, or a child process that inherited a handle (the
// library's own files are opened so that none is inherited: see pathutil.h). Such handles are let go within
// milliseconds as a rule, so the call is made again, after pauses asked for of 1, 2, 4 ... 64 ms and then every
// 64 ms (at Windows' default timer tick each comes to some 16 ms or more: a handle let go after 300 ms is
// waited out in some 360), until it succeeds or 2 seconds have gone by. What no wait clears is not waited for: a folder or a
// read-only file in the way, or any other error.
#ifdef _WIN32
#include <algorithm>
#include <chrono>

namespace {
const long long cppzarrMoveWaitMs = 2000;

// Whether a move or remove that failed with error e may succeed once a handle is let go: another handle is
// in the way of it (a sharing or lock violation), or access was denied for a reason the file at path does
// not show itself (a move onto a file that is open, and a file whose removal is pending, are denied so; a
// folder or a read-only file there is denied for good)
inline bool cppzarrWorthWaiting(const DWORD e, const wchar_t* path){
    if(e == ERROR_SHARING_VIOLATION || e == ERROR_LOCK_VIOLATION) return true;
    if(e != ERROR_ACCESS_DENIED) return false;
    const DWORD a = GetFileAttributesW(path);
    return a == INVALID_FILE_ATTRIBUTES || !(a & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY));
}

// Calls attempt() (true: done) until it succeeds, its error is not worth waiting for, or the time is up.
// Returns 0, or the Windows error of the last attempt. inTheWay: the path whose attributes tell the cases
// of ERROR_ACCESS_DENIED apart (the destination of a move, the file of a remove).
template <class Attempt>
DWORD cppzarrUntilLetGo(Attempt attempt, const wchar_t* inTheWay){
    // (the steady clock: GetTickCount64 is declared only where _WIN32_WINNT is Vista's or later, which is
    // not every MinGW toolchain's default)
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    for(DWORD pause = 1;; pause = std::min<DWORD>(2*pause, 64)){
        if(attempt()) return 0;
        const DWORD e = GetLastError();
        const long long waited = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-start).count();
        if(!cppzarrWorthWaiting(e, inTheWay) || waited >= cppzarrMoveWaitMs) return e ? e : ERROR_GEN_FAILURE;
        Sleep(pause);
    }
}
}
#endif
#endif
