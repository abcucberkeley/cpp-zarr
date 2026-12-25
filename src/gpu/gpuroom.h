// GPU memory with room around it: a buffer whose own memory is mapped inside a longer range of addresses. The addresses in front of it and behind it are
// there too, all of them mapped to one small block of the device's memory, again and again, so that the room costs that block and not its length.
// What lies there means nothing. Through the driver's virtual memory calls; where they are missing or refused nothing is left of the try, and the caller makes
// the buffer as ever.
//
// Who uses it holds to four rules:
// - make: only on a device where usable() has said yes in this process;
// - whatever is needed again lies in the buffer's own bytes, never in the room;
// - letGo is told whether the work that used the buffer has ended: unlike a free, the driver's unmapping waits for no work;
// - the memory belongs to the device, not to a context: it outlives one that is reset or destroyed, and is let go then too, with letGo.
//   A forked child never calls anything here.
#ifndef GPUROOM_H
#define GPUROOM_H
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <new>
#include <vector>
#ifndef GPUROOM_NAMESPACE
#error "define GPUROOM_NAMESPACE, a name of the library's own, before including gpuroom.h"
#endif
namespace GPUROOM_NAMESPACE {

typedef unsigned long long Ptr;
struct Location { int type, id; };                                                       // CUmemLocation (1: a device)
struct Prop {                                                                            // CUmemAllocationProp (type 1: pinned)
    int type, handles;
    Location at;
    void* win32;
    unsigned char compression, rdma;
    unsigned short usage;
    unsigned char reserved[4];
};
struct Access { Location at; int flags; };                                               // CUmemAccessDesc (3: read and write)
static_assert(sizeof(Prop) == 16+2*sizeof(void*) && sizeof(Access) == 12, "as the driver's");

// The driver's calls, by the names after them: all, or none is used
struct Calls {
    int (*reserve)(Ptr*, size_t, size_t, Ptr, unsigned long long) = nullptr;             // cuMemAddressReserve
    int (*unreserve)(Ptr, size_t) = nullptr;                                             // cuMemAddressFree
    int (*create)(Ptr*, size_t, const Prop*, unsigned long long) = nullptr;              // cuMemCreate
    int (*release)(Ptr) = nullptr;                                                       // cuMemRelease
    int (*map)(Ptr, size_t, size_t, Ptr, unsigned long long) = nullptr;                  // cuMemMap
    int (*unmap)(Ptr, size_t) = nullptr;                                                 // cuMemUnmap
    int (*access)(Ptr, size_t, const Access*, size_t) = nullptr;                         // cuMemSetAccess
    int (*granularity)(size_t*, const Prop*, int) = nullptr;                             // cuMemGetAllocationGranularity
    int (*attribute)(int*, int, int) = nullptr;                                          // cuDeviceGetAttribute
    // (these for usable's try alone)
    int (*pointer)(void*, int, Ptr) = nullptr;                                           // cuPointerGetAttribute
    int (*set)(Ptr, unsigned char, size_t, void*) = nullptr;                             // cuMemsetD8Async
    int (*back)(void*, Ptr, size_t, void*) = nullptr;                                    // cuMemcpyDtoHAsync_v2
    int (*wait)(void*) = nullptr;        // the caller's own: 0 once the stream's work has ended; else an error, also after a short time limit
    bool all() const { return reserve && unreserve && create && release && map && unmap && access && granularity && attribute && pointer && set && back && wait; }
};

// The caller's mark on the buffers of one context: an address of its own, such as its record of the context, that no other context ever gets (not the
// driver's handle, which can come back). An address counts as a buffer of these only together with it: one that the caller still holds from a context
// that is gone can be another buffer's by now
typedef const void* Owner;
struct Room { size_t front, behind, own; };  // the addresses that are there in front of a buffer's first byte and behind its last, and its own bytes, whole pages
enum class Let { NotOurs, Kept, Gone };      // (NotOurs: the caller frees it as ever. Kept: its work has not ended, or the driver refused: still there)

class Rooms {
    struct Block { int device; Ptr handle; size_t bytes, users; };
    struct Buffer { Ptr start, p; Owner owner; size_t all, own, front, behind; std::list<Block>::iterator block; bool leaving; };
    struct Device { int device, state; };    // (1: being tried, 2: works, 3: does not)
    std::mutex m;                            // (held for the lists alone, never through a call of the driver's)
    std::list<Block> blocks;
    std::list<Buffer> there;
    std::vector<Device> devices;
    std::list<std::vector<unsigned char>> late;   // (host memory of a copy of usable's that was not seen to end)

    static size_t up(const size_t n, const size_t to){ return (n+to-1)/to*to; }
    // All memory here is made alike; on a device with a unit for decompression fit for that unit too, as cuMemAlloc's is
    static Prop onDevice(const Calls &c, const int device){
        Prop p = Prop();
        p.type = 1;
        p.at.type = 1;
        p.at.id = device;
        // (an error: a driver older than the question, and so than such devices)
        int units = 0;
        if(!c.attribute(&units, 136 /* CU_DEVICE_ATTRIBUTE_MEM_DECOMPRESS_ALGORITHM_MASK */, device) && units) p.usage = 2 /* CU_MEM_CREATE_USAGE_HW_DECOMPRESS */;
        return p;
    }
    static size_t blockBytes(const size_t page, const size_t front, const size_t behind, const size_t pieces){
        const size_t most = front > behind ? front : behind;
        size_t b = page;
        while(b < (most+pieces-1)/pieces) b *= 2;
        return b;
    }
    // (under the lock) The device's largest block, if it has `least` bytes, with one user more
    bool take(const int device, const size_t least, std::list<Block>::iterator &at){
        bool some = false;
        for(auto b = blocks.begin(); b != blocks.end(); ++b) if(b->device == device && b->bytes >= least && (!some || b->bytes > at->bytes)){ at = b; some = true; }
        if(some) at->users++;
        return some;
    }
    // One user less: the block goes with its last
    void leave(const Calls &c, const std::list<Block>::iterator b){
        std::list<Block> gone;
        {
            std::lock_guard<std::mutex> g(m);
            if(!--b->users) gone.splice(gone.end(), blocks, b);
        }
        for(const Block &x : gone) c.release(x.handle);
    }
    int &stateOf(const int device){
        for(Device &d : devices) if(d.device == device) return d.state;
        devices.push_back({device, 0});
        return devices.back().state;
    }
    // (under the lock) The buffer of owner's whose first byte is p, or the list's end
    std::list<Buffer>::iterator find(const Ptr p, const Owner owner){
        auto b = there.begin();
        while(b != there.end() && !(b->p == p && b->owner == owner)) ++b;
        return b;
    }
public:
    // A buffer of owner's of `bytes` at least on `device` with room of `front` and `behind` bytes at least; p: its first own byte. The block repeated in the
    // room is the device's one for every buffer (its bytes: a power of two of pages, so that `pieces` of it make the longer room; a larger one that is there
    // serves too), made with the first buffer and gone with the last. 0, or the driver's error, or -1 where a call is missing: then nothing is left of
    // the try and p is as it was. May throw std::bad_alloc before anything is made
    int make(const Calls &c, const int device, const Owner owner, const size_t bytes, const size_t front, const size_t behind, const size_t pieces, Ptr &p){
        if(!c.all() || !bytes || !pieces) return -1;
        const Prop prop = onDevice(c, device);
        size_t page = 0;
        if(const int e = c.granularity(&page, &prop, 0)) return e;
        if(!page) return -1;
        std::list<Buffer> made(1);
        std::list<Block> fresh(1);
        Buffer &b = made.front();
        const size_t least = blockBytes(page, front, behind, pieces);
        bool have;
        {
            std::lock_guard<std::mutex> g(m);
            have = take(device, least, b.block);
        }
        if(!have){
            fresh.front() = {device, 0, least, 1};
            if(const int e = c.create(&fresh.front().handle, least, &prop, 0)) return e;
            {
                std::lock_guard<std::mutex> g(m);
                // (another thread's, made meanwhile: one is enough)
                have = take(device, least, b.block);
                if(!have){
                    b.block = fresh.begin();
                    blocks.splice(blocks.end(), fresh);
                }
            }
            if(have) c.release(fresh.front().handle);
        }
        const Ptr shared = b.block->handle;
        const size_t step = b.block->bytes;
        b.owner = owner;
        b.own = up(bytes, page);
        b.front = up(front, step);
        b.behind = up(behind, step);
        b.all = b.front+b.own+b.behind;
        b.leaving = false;
        size_t mapped = 0;
        Ptr own = 0;
        int e = c.reserve(&b.start, b.all, page, 0, 0);
        const bool reserved = !e;
        b.p = b.start+b.front;
        while(!e && mapped < b.front) if(!(e = c.map(b.start+mapped, step, 0, shared, 0))) mapped += step;
        if(!e && !(e = c.create(&own, b.own, &prop, 0))){
            if(!(e = c.map(b.p, b.own, 0, own, 0))) mapped += b.own;
            // (once mapped the map keeps the memory, and it goes with it)
            const int f = c.release(own);
            if(!e) e = f;
        }
        while(!e && mapped < b.all) if(!(e = c.map(b.start+mapped, step, 0, shared, 0))) mapped += step;
        if(!e){
            Access a = Access();
            a.at = prop.at;
            a.flags = 3;
            e = c.access(b.start, b.all, &a, 1);
        }
        if(e){
            if(mapped) c.unmap(b.start, mapped);
            if(reserved) c.unreserve(b.start, b.all);
            leave(c, b.block);
            return e;
        }
        p = b.p;
        std::lock_guard<std::mutex> g(m);
        there.splice(there.end(), made);
        return 0;
    }
    // The room around the buffer of owner's whose first byte is p; all 0: not one of these. To be asked of the address in use, just before the use
    Room of(const Ptr p, const Owner owner){
        std::lock_guard<std::mutex> g(m);
        const auto b = find(p, owner);
        return b == there.end() ? Room{0, 0, 0} : Room{b->front, b->behind, b->own};
    }
    // Lets the buffer of owner's whose first byte is p go, its memory free at once. ended(): whether all work that used it has ended; asked with no lock held
    // here, and only for a buffer of these; it only looks, without waiting, and must not throw. The block goes with the device's last buffer
    template <class Ended>
    Let letGo(const Calls &c, const Ptr p, const Owner owner, Ended &&ended){
        std::list<Buffer>::iterator b;
        {
            std::lock_guard<std::mutex> g(m);
            b = find(p, owner);
            if(b == there.end()) return Let::NotOurs;
            if(b->leaving) return Let::Kept;
            b->leaving = true;
        }
        if(!ended() || c.unmap(b->start, b->all)){
            std::lock_guard<std::mutex> g(m);
            b->leaving = false;
            return Let::Kept;
        }
        const std::list<Block>::iterator block = b->block;
        std::list<Buffer> gone;
        {
            // (out of the list before its addresses can be another buffer's)
            std::lock_guard<std::mutex> g(m);
            gone.splice(gone.end(), there, b);
        }
        c.unreserve(gone.front().start, gone.front().all);
        leave(c, block);
        return Let::Gone;
    }
    // The memory that a buffer with this room takes beyond its own: the block, where the device has none that serves
    size_t takes(const Calls &c, const int device, const size_t front, const size_t behind, const size_t pieces){
        if(!c.all() || !pieces) return 0;
        const Prop prop = onDevice(c, device);
        size_t page = 0;
        if(c.granularity(&page, &prop, 0) || !page) return 0;
        const size_t least = blockBytes(page, front, behind, pieces);
        std::lock_guard<std::mutex> g(m);
        for(const Block &b : blocks) if(b.device == device && b.bytes >= least) return 0;
        return least;
    }
    // The memory that comes back beyond the buffers' own when all of these, owner's, are let go: the blocks that no other buffer uses
    size_t gives(const std::vector<Ptr> &these, const Owner owner){
        std::lock_guard<std::mutex> g(m);
        size_t n = 0;
        for(auto b = blocks.begin(); b != blocks.end(); ++b){
            size_t users = b->users;
            for(const Buffer &x : there) if(x.block == b && x.owner == owner) for(const Ptr p : these) if(p == x.p){ users--; break; }
            if(!users) n += b->bytes;
        }
        return n;
    }
    // Whether the device takes it, found once a process with a small buffer (two pages of memory): its own bytes are its own, apart from the
    // room, and a device with a unit for decompression can use them with it. stream: one of the caller's, in the current context, that waits for
    // nobody else's work. No for a thread that asks while another tries, and where memory is short (tried again then). The first answer can take
    // long: to be asked where a room is about to be made, not before. May throw std::bad_alloc before anything is made
    bool usable(const Calls &c, const int device, void* const stream){
        if(!c.all()) return false;
        std::list<std::vector<unsigned char>> own(1);
        {
            std::lock_guard<std::mutex> g(m);
            int &s = stateOf(device);
            if(s) return s == 2;
            s = 1;
        }
        int now = 3;
        try{
            const Prop prop = onDevice(c, device);
            size_t page = 0;
            Ptr p = 0;
            int e = c.granularity(&page, &prop, 0);
            if(!e && page) own.front().resize(page);
            if(!e && page && !(e = make(c, device, this, page, page, 3*page, 3, p))){
                const Room r = of(p, this);
                unsigned long long fit = 0;
                const bool able = !prop.usage || (!c.pointer(&fit, 21 /* CU_POINTER_ATTRIBUTE_IS_HW_DECOMPRESS_CAPABLE */, p) && fit);
                e = c.set(p, 0x5a, page, stream);
                if(!e) e = c.set(p-r.front, 0xa5, r.front, stream);
                if(!e) e = c.set(p+page, 0xa5, r.behind, stream);
                // (waited for after an error too: what was queued may still run. The copy, which may itself wait for as long as it takes, only after that)
                int w = c.wait(stream);
                if(!e && !w){
                    e = c.back(own.front().data(), p, page, stream);
                    w = c.wait(stream);
                }
                bool same = able && !e && !w;
                for(size_t i = 0; same && i < page; i++) same = own.front()[i] == 0x5a;
                if(w){
                    // (not seen to end: both memories stay for good)
                    std::lock_guard<std::mutex> g(m);
                    late.splice(late.end(), own);
                }
                if(letGo(c, p, this, [&]{ return !w; }) == Let::Gone && same) now = 2;
            }
            if(e == 2 /* CUDA_ERROR_OUT_OF_MEMORY */) now = 0;
        }
        catch(const std::bad_alloc&){ now = 0; }
        std::lock_guard<std::mutex> g(m);
        stateOf(device) = now;
        return now == 2;
    }
    size_t buffers(){ std::lock_guard<std::mutex> g(m); return there.size(); }
    size_t held(){ std::lock_guard<std::mutex> g(m); size_t n = 0; for(const Block &b : blocks) n += b.bytes; return n; }
};

}
#endif
