// c-blosc's blosc.c for Windows, compiled in its place (CMakeLists.txt). c-blosc 1.21.6 starts its threads through its
// own pthreads (win32/pthread.c), whose join waits for the thread and leaves its handle open: each call that compresses
// or decompresses with several threads left one handle a thread open for the life of the process. Its joins close the
// handle here. (c-blosc2 closes its own.)
#include "win32/pthread.h"

static int joinAndClose(pthread_t* thread, void** value){
    const int r = win32_pthread_join(thread, value);
    // (a failed wait may have left the thread running: its handle is left as c-blosc leaves it)
    if(r == 0) CloseHandle(thread->handle);
    return r;
}

// (blosc.c includes win32/pthread.h again, which its include guard leaves out)
#undef pthread_join
#define pthread_join(a, b) joinAndClose(&(a), (b))
#include "blosc.c"
