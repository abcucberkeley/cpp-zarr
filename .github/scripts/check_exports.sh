#!/bin/bash
# The installed library exports none of its static C++ runtime and none of the nlohmann/json code it builds in
# (CMakeLists.txt's CPPZARR_PRIVATE_RUNTIME), counted by demangled name, and still exports its API: the zarr class
# and the functions of its installed headers (checked by demangled name too, so that names c++filt could not
# demangle fail the check rather than pass it). A Python module given second exports no C++ symbol at all (macOS,
# where python/setup.py links it with its entry point alone exported). Linux and macOS. (cpp-tiff has the same check.)
# On macOS the names are given to c++filt as nm prints them, with the one more leading _ of Mach-O names, which
# Apple's c++filt drops itself: given without it (_ZN4zarrC1Ev), it left every C++ name mangled.
# Nor does it export a name of a header kept out of the installation whose code is inline and in a namespace of its own
# (the ones shared with cpp-tiff, such as src/gpu/zstdwork.h: "#define <X>_NAMESPACE cppzarr_<x>"), nor, on Linux, a
# unique symbol (nm's type u: of a static in an inline function or a template, one for the whole process whichever
# libraries hold it) that is not listed below with its reason. Such a header is included with its names hidden. Not
# checked, until it is known what links to them: the names of the GPU code's own (namespace czcuda) and those of
# src/parallelwork.h (ForkSafety, IoPool and the like), of which some are exported as well. Nor is Windows, whose
# library exports every global name.
# usage: check_exports.sh <installed library> [<Python module>]
set -u
lib=$1; mod=${2:-}
case "$(uname -s)" in
    Darwin)
        exports(){ nm -gU "$1" | awk '{print $NF}'; }
        cxx='^__Z'
        if [ "$(echo __ZN4zarrC1Ev | c++filt)" = 'zarr::zarr()' ]; then demangle(){ c++filt; }
        else demangle(){ c++filt -_; }; fi ;;
    *)
        exports(){ nm -D --defined-only "$1" | awk '{print $NF}' | sed 's/@.*//'; }
        cxx='^_Z'
        demangle(){ c++filt; } ;;
esac
[ -f "$lib" ] || { echo "no library at $lib"; exit 1; }
bad=0
all=$(exports "$lib")
names=$(printf '%s\n' "$all" | demangle)
ns='(std::|__gnu_cxx::|__cxxabiv1::|nlohmann::)'
builtin='(unsigned |signed )?(char|short|int|long|long long|bool|float|double|long double|void|wchar_t|char8_t|char16_t|char32_t|decltype\(nullptr\)|__int128|__float128)( const)?\*?'
# (the C ABI's names keep their Mach-O _ on macOS)
pattern="^($ns|operator new|operator delete|(typeinfo|typeinfo name|vtable|VTT|construction vtable|guard variable|TLS init function|TLS wrapper function) for ($ns|$builtin\$)|(non-)?virtual thunk to $ns|covariant return thunk to $ns|_?__cxa_|_?__gxx_personality|_?__dynamic_cast\$)"
# The check checks itself: names of the runtime as nm prints them here (a destructor of std's, a virtual thunk to
# a member of one of its short forms, the typeinfo of a built-in pointer type and a function of the C ABI) are found
# as the runtime's, and a destructor of std's demangles (cpp-tiff's check does the same)
probes='_ZNSt9exceptionD1Ev _ZTv0_n24_NSoD1Ev _ZTIPKc __cxa_throw'
[ "$(uname -s)" = Darwin ] && probes=$(for p in $probes; do printf '_%s ' "$p"; done)
probed=$(printf '%s\n' $probes | demangle)
found=$(printf '%s\n' "$probed" | grep -c -E "$pattern" || true)
if [ "$found" != 4 ] || [ "$(printf '%s\n' "$probed" | head -1)" != 'std::exception::~exception()' ]; then
    echo "the check finds $found of 4 of the runtime's names, demangled as: $(printf '%s\n' "$probed" | tr '\n' ';')"
    bad=1
fi
runtime=$(printf '%s\n' "$names" | grep -E "$pattern")
n=$(printf '%s' "$runtime" | grep -c . || true)
echo "$lib: $(printf '%s\n' "$all" | grep -c .) exports, $n of the C++ runtime or nlohmann/json"
if [ "$n" -gt 0 ]; then printf '%s\n' "$runtime" | head -10; bad=1; fi
for api in 'zarr::zarr(' 'zarr::get_shape(' 'parallelReadZarr(' 'parallelWriteZarr(' 'releaseBuffers()' 'gpuZarrNvcompVersion(' \
           'cppzarrCallThreads(' 'cppzarrSetCallThreads(' 'cppzarrExpandTilde('; do
    printf '%s\n' "$names" | cut -c1-${#api} | grep -qxF -- "$api" || { echo "$lib does not export $api"; bad=1; }
done
# (and the overloads of the GPU read and write that take GPU memory lent for the call, GpuZarrScratch in gpureadzarr.h)
for api in 'gpuReadZarr(' 'gpuWriteZarr('; do
    printf '%s\n' "$names" | grep -F -- "$api" | grep -qF -- 'GpuZarrScratch*)' || { echo "$lib does not export $api...GpuZarrScratch*)"; bad=1; }
done
# Nor the helpers whose names cpp-tiff's library exports too (cpp-tiff keeps them): cpp-zarr 1.9.0 renamed three (with
# a cppzarr in front), keeps mkdirRecursive out of its exports and removed folderExists, which had no caller, so that a
# program calling one of these names in a process with both libraries loaded is not bound to cpp-zarr's copy
# (check_shared_exports.sh compares the two libraries' exports)
for gone in 'callThreads(' 'setCallThreads(' 'expandTilde(' 'folderExists(' 'mkdirRecursive('; do
    if printf '%s\n' "$names" | cut -c1-${#gone} | grep -qxF -- "$gone"; then echo "$lib exports $gone"; bad=1; fi
done
# The namespaces of such headers all start with cppzarr_ (looked up in the sources), so that one pattern finds them
inner='(^|[^A-Za-z0-9_])cppzarr_[A-Za-z0-9_]+::'
src=$(dirname "$0")/../../src
other=$(grep -rhoE '^[[:space:]]*#[[:space:]]*define[[:space:]]+[A-Z0-9_]+_NAMESPACE[[:space:]]+[A-Za-z0-9_]+' "$src" | awk '{print $NF}' | grep -v '^cppzarr_.' || true)
if [ -n "$other" ]; then echo "a shared header's namespace does not start with cppzarr_:" $other; bad=1; fi
probe=_ZN12cppzarr_test1fEv
[ "$(uname -s)" = Darwin ] && probe=_$probe
echo "$probe" | demangle | grep -qE "$inner" || { echo "the check does not find a name in such a namespace"; bad=1; }
found=$(printf '%s\n' "$names" | grep -E "$inner" || true)
if [ -n "$found" ]; then
    echo "$lib exports $(printf '%s\n' "$found" | grep -c .) names of headers that are not installed:"
    printf '%s\n' "$found" | head -10
    bad=1
fi
if [ "$(uname -s)" != Darwin ]; then
    # What the process has one of, all in src/parallelwork.h, whose inline functions are in several of the library's files:
    # the pool of file threads and who ends it, the state for forks and whether forked children call directly; and two
    # constants of the system, the page size and the huge page's. Two builds of cpp-zarr in one process share these
    # objects, which works as the header is the same from 1.8.0 on: whoever changes the layout of one of its classes
    # hides the header first (as src/gpu/zstdwork.h is)
    known='ioPoolSlot()::p
ioPool()::owner
ForkSafety::get()::f
ForkSafety::direct()::d
freeLazily(void*, unsigned long)::page
hugePageAdvice()::size'
    unique=$(nm -D --defined-only "$lib" | awk '$2 == "u" {print $3}' | sed 's/@.*//' | demangle | sed 's/^guard variable for //' | sort -u)
    found=$(printf '%s\n' "$unique" | grep -vxF -- "$known" | grep . || true)
    echo "$lib: $(printf '%s\n' "$unique" | grep -c .) unique symbols (guards aside), $(printf '%s' "$found" | grep -c . || true) of them not known"
    if [ -n "$found" ]; then printf '%s\n' "$found" | head -10; bad=1; fi
fi
if [ -n "$mod" ]; then
    [ -f "$mod" ] || { echo "no module at $mod"; exit 1; }
    n=$(exports "$mod" | grep -c "$cxx" || true)
    echo "$mod: $(exports "$mod" | grep -c .) exports, $n of C++"
    if [ "$n" -gt 0 ]; then exports "$mod" | grep "$cxx" | demangle | head -10; bad=1; fi
fi
exit $bad
