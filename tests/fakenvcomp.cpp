// A library that calls itself nvCOMP, of the version CPPZARR_TEST_FAKE_NVCOMP gives as nvcompGetProperties
// reports it (major * 1000 + minor * 100 + patch; 4200, nvCOMP 4.2.0, when it is not set), and has nothing
// else of nvCOMP's, for tests/nvcompload.cpp: cpp-zarr must refuse a version other than 5 or 6, and one
// without the functions it calls, close the library and try the next candidate.
#include <cstdint>
#include <cstdlib>
extern "C" __attribute__((visibility("default"))) int nvcompGetProperties(uint32_t* p){
    const char* e = std::getenv("CPPZARR_TEST_FAKE_NVCOMP");
    p[0] = e && *e ? (uint32_t)std::atoi(e) : 4200;
    p[1] = 12090;
    return 0;
}
