// The GPU headers in a program that has included X11's, some of whose names are macros. Compiled only
#define None 0L
#define Always 2
#define Status int
#define Bool int
#define Success 0
#include "gpureadzarr.h"
#include "gpuwritezarr.h"
static_assert(GpuZarrScratch::NoReason == 0 && GpuZarrScratch::AskAlways == 1, "names that X11 leaves alone");
