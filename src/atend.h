// The library's own objects at its end: as the process ends, or as the library is unloaded (internal to the library, not
// installed)
#ifndef CPPZARR_ATEND_H
#define CPPZARR_ATEND_H
#include <atomic>
#include <mutex>
#include <new>
#include <utility>
#ifndef _WIN32
#include <pthread.h>
#endif

// A process can end (exit, or main's return) while other threads of it are in the library: a daemon thread of Python's,
// a detached one. The destructors of its static objects then run beside them, and a pool, a table or a lock destroyed under
// a call crashed the process ("free(): invalid pointer", a segmentation fault) after its work was done. So what a call can
// touch is never destroyed: it is made in a Room, which has no destructor, and an AtEnd beside it calls its atEnd(), which
// frees the memory that no call uses and leaves the object empty and good for use: a call that goes on, or a child forked
// then, finds an empty pool, not one that is gone. Were the library unloaded before the process ends (it stays loaded on
// Linux, macOS and Windows: CMakeLists.txt, helperfunctions.cpp), no call would be in it, as its code goes too: so nothing
// is given back after atEnd, and it leaves nothing behind. An atEnd waits for no call.
// (Hidden, as each library has its own.)
//     Room<T> room;  T &x = *new (room.bytes) T();  const AtEnd<T> xEnd(x);
#ifndef _WIN32
#pragma GCC visibility push(hidden)
#endif
template <typename T>
struct Room {
    alignas(T) unsigned char bytes[sizeof(T)];
};
template <typename T>
class AtEnd {
    T &object;
public:
    explicit AtEnd(T &x) : object(x) {}
    ~AtEnd(){ object.atEnd(); }
    AtEnd(const AtEnd&) = delete;
    AtEnd& operator=(const AtEnd&) = delete;
};

// What find() returns, found out by the first call and kept. Not a function's static object: a child forked while another
// thread is in its first use finds it "being made" by a thread it does not have, and waits for ever. Two threads may find
// it out at once: the same value
template <typename F>
auto foundOnce(const F &find) -> decltype(find()) {
    typedef decltype(find()) T;
    static std::atomic<bool> have{false};
    static std::atomic<T> value{T()};
    if(!have.load(std::memory_order_acquire)){
        value.store(find(), std::memory_order_relaxed);
        have.store(true, std::memory_order_release);
    }
    return value.load(std::memory_order_relaxed);
}

// What calls find out once and keep (a vector or map, held with m)
template <typename C>
struct Known {
    std::mutex m;
    C known;
    void atEnd(){
        C gone;
        // (the lock only tried: on Windows a thread that held it may be gone by now, ended by the system)
        std::unique_lock<std::mutex> g(m, std::try_to_lock);
        if(g.owns_lock()) std::swap(gone, known);
    }
};
// The process's T: made as the library starts (a reference to it is a static object of the library's), its atEnd() called at
// the end. A child made by fork() gets a new one in its place: another thread may have held the lock at the fork, or have
// been changing what it guards, and would never go on in the child, where the first call then waited for it for good
template <typename T>
T& lasting(){
    static Room<T> room;
    static T &object = *new (room.bytes) T();
#ifndef _WIN32
    static const int atFork = pthread_atfork(nullptr, nullptr, []{ new (room.bytes) T(); });
    (void)atFork;
#endif
    static const AtEnd<T> atEnd(object);
    return object;
}
#ifndef _WIN32
#pragma GCC visibility pop
#endif
#endif
