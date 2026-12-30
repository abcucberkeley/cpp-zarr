cmake_minimum_required(VERSION 3.16.3)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED True)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# cpp-zarr's optimization flags for each build type, unless given on the command
# line (-DCMAKE_CXX_FLAGS_RELEASE=...). (Cache entries made before project(), which
# keeps them instead of setting its own defaults.)
if(NOT DEFINED CMAKE_CXX_FLAGS_DEBUG)
  set(CMAKE_CXX_FLAGS_DEBUG "-g" CACHE STRING "Flags used by the C++ compiler for Debug builds")
endif()
if(NOT DEFINED CMAKE_CXX_FLAGS_RELWITHDEBINFO)
  set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-g -O2 -DNDEBUG" CACHE STRING "Flags used by the C++ compiler for RelWithDebInfo builds")
endif()
if(NOT DEFINED CMAKE_CXX_FLAGS_RELEASE)
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG" CACHE STRING "Flags used by the C++ compiler for Release builds")
endif()

project(
  cpp-zarr
  VERSION 1.10.0
  LANGUAGES CXX)

# Warnings, added to the flags given on the command line or in CXXFLAGS
string(APPEND CMAKE_CXX_FLAGS " -Wall -Wextra")

include(GNUInstallDirs)
include(FetchContent)

# Build the fetched static deps with position-independent code so they can be
# linked into our shared library.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Set the RPATH to $ORIGIN when installing if applicable
set(CMAKE_INSTALL_RPATH $ORIGIN)
# and only that: entries the toolchain itself adds when linking (a Spack-built GCC adds its own lib64) are left
# out of installed libraries (CMake 3.16 and later), which find the GCC runtime next to them, as MATLAB's
# release folders ship it, or as the system has it (libcppZarr needs nothing newer than GCC 6's)
set(CMAKE_INSTALL_REMOVE_ENVIRONMENT_RPATH TRUE)

# No absolute path of the machine that builds it in the library: __FILE__ (c-blosc2's error messages use it)
# and debug information name the source files relative to the source and build folders, and to dependencies'
# sources given with FETCHCONTENT_SOURCE_DIR_* (for every target, the dependencies' too, so set before they
# are added). With GCC the last option that matches wins, so the more specific folders come later.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-ffile-prefix-map=${CMAKE_SOURCE_DIR}=." CPPZARR_HAS_FILE_PREFIX_MAP)
if(CPPZARR_HAS_FILE_PREFIX_MAP)
    set(CPPZARR_PREFIX_MAPS "${CMAKE_SOURCE_DIR}=." "${CMAKE_BINARY_DIR}=.")
    foreach(dep CBLOSC CBLOSC2 NLOHMANN_JSON CPPZARR_ZSTD)
        if(FETCHCONTENT_SOURCE_DIR_${dep})
            get_filename_component(depDir "${FETCHCONTENT_SOURCE_DIR_${dep}}" ABSOLUTE)
            string(TOLOWER ${dep} depName)
            list(APPEND CPPZARR_PREFIX_MAPS "${depDir}=./_deps/${depName}-src")
        endif()
    endforeach()
    foreach(map ${CPPZARR_PREFIX_MAPS})
        add_compile_options("-ffile-prefix-map=${map}")
    endforeach()
endif()

# OpenMP is required for C++ only. (Requiring it for C too would break toolchains
# whose C compiler lacks OpenMP -- e.g. Apple Clang on macOS -- and the C sources
# we compile below, zstd's, do not use OpenMP.)
find_package(OpenMP REQUIRED COMPONENTS CXX)

if (UNIX)
    # libuuid is unpacked in the build folder, once: its own build runs in there, so unpacking it anew at a later
    # configure would take away the library that uuid_external has built and does not build again. (Through 1.9.0 it
    # was unpacked in the source tree, at every configure: the next build then failed for want of libuuid.a.) Asked
    # after uuid.h, the last file of the tarball, so that an unpacking cut short is done again. (-o: files of the user
    # who unpacks, not of the tarball's owner, whom root would restore and fail where that is refused, as in a container.)
    set(UUID_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/libuuid-1.0.3")
    if(NOT EXISTS "${UUID_SOURCE_DIR}/uuid.h")
        set(UUID_TARBALL "${CMAKE_CURRENT_SOURCE_DIR}/dependencies/libuuid-1.0.3.tar.gz")
        execute_process(
            COMMAND tar -xof "${UUID_TARBALL}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
            RESULT_VARIABLE UUID_TAR_RESULT
            ERROR_VARIABLE UUID_TAR_ERROR
        )
        if(NOT UUID_TAR_RESULT EQUAL 0 OR NOT EXISTS "${UUID_SOURCE_DIR}/uuid.h")
            file(REMOVE "${UUID_SOURCE_DIR}/uuid.h")   # (it may be cut short itself, and would count as unpacked next time)
            message(FATAL_ERROR "cpp-zarr: could not unpack ${UUID_TARBALL} in ${CMAKE_CURRENT_BINARY_DIR} (tar: ${UUID_TAR_RESULT}): ${UUID_TAR_ERROR}")
        endif()
    endif()

    include(ExternalProject)

    # Build the UUID library using Autotools. libuuid 1.0.3 is old C that calls
    # flock() (and similar) without their declaring headers; GCC 14 and recent
    # Clang promote implicit function declarations to hard errors by default, so
    # relax those diagnostics to keep this dependency building.
    ExternalProject_Add(uuid_external
        SOURCE_DIR "${UUID_SOURCE_DIR}"
        CONFIGURE_COMMAND "${UUID_SOURCE_DIR}/configure" --with-pic "CFLAGS=-O2 -fPIC -Wno-implicit-function-declaration -Wno-implicit-int -Wno-int-conversion"
        BUILD_COMMAND make
        INSTALL_COMMAND ""
        BUILD_IN_SOURCE 1
        BUILD_BYPRODUCTS "${UUID_SOURCE_DIR}/.libs/libuuid.a"   # (Ninja asks who makes it)
    )

    # Specify the include directories and link the UUID library
    ExternalProject_Get_Property(uuid_external source_dir)
    ExternalProject_Get_Property(uuid_external binary_dir)
    # The sources include <uuid/uuid.h>: the bundled library's header, which its
    # tarball keeps at its top level, goes in a uuid/ folder of the build, so
    # systems without libuuid's headers (uuid-dev) build too, and the header always
    # matches the library linked in
    set(UUID_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/uuid_include")
    configure_file("${UUID_SOURCE_DIR}/uuid.h" "${UUID_INCLUDE_DIR}/uuid/uuid.h" COPYONLY)
endif()

# ---- Fetched dependencies -------------------------------------------------

# What c-blosc and c-blosc2 are built as (static libraries alone: no shared one, no tests, benchmarks, fuzzers
# or examples) and which zstd, zlib and LZ4 they take is told to them where they are added, by variables of
# the function that adds them (cppzarr_add_blosc, below), and not through the cache: BUILD_SHARED,
# BUILD_STATIC, BUILD_TESTS, BUILD_BENCHMARKS, BUILD_FUZZERS and BUILD_EXAMPLES, and the entries a search for
# zstd reads (ZSTD_INCLUDE_DIR, ZSTD_LIBRARY, ZSTD_DIR), are names that a project which builds cpp-zarr inside
# its own build has for itself, and through 1.8.3 cpp-zarr overwrote them in the cache.
# zstd: one copy for the whole library, built here from zstd's own release (zstdstaticCPPZARR, below), and
# neither of the copies c-blosc and c-blosc2 bundle (1.5.6 and 1.5.7). Both are told that a zstd was found,
# this one, and search for none. The reader and writer call it too (the zstd codec itself).
# zlib: one copy for the whole library too, zlib-ng 2.0.7 built to stand in for zlib (ZLIB_COMPAT: zlib's
# function names and zlib.h), compiled here from the sources c-blosc2 bundles, as a static library of this
# build (zlibngstaticCPPZARR, below). c-blosc and c-blosc2 take it in place of their bundled copies (zlib
# 1.3.1, and this same zlib-ng, which c-blosc2 compiled into its own library through cpp-zarr 1.8.2), and
# the reader and writer call it (the gzip and zlib codecs themselves). It is the zlib that 1.8.1's and
# 1.8.2's libraries linked, compiled as it was for them. No cache entry is named after zlib, and
# neither blosc project searches for a zlib: see cppzarr_add_blosc, below.
# nlohmann/json: don't build its test suite
set(JSON_BuildTests OFF CACHE INTERNAL "")
# c-blosc still declares cmake_minimum_required(VERSION 2.8.12), which CMake 4
# rejects (it dropped compatibility with versions before 3.5). This lets CMake 4
# configure it with the 3.5 policies; older CMake versions ignore it.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

# Each dependency has two mirrors after its GitHub URL, tried in order when a download fails (GitHub's
# servers at times answer with an error, HTTP 618 among them). Every mirror serves the same file, byte for
# byte, as the GitHub URL before it: GitHub's archive of the tag (/archive/), or zstd's release tarball,
# as URL_HASH checks. A mirror must match that hash: a project's release tarball, or a mirror's repacked
# one, is another file than GitHub's archive of its tag.
FetchContent_Declare(cblosc
    URL      https://github.com/Blosc/c-blosc/archive/refs/tags/v1.21.6.tar.gz
             https://distfiles.gentoo.org/distfiles/5f/c-blosc-1.21.6.gh.tar.gz
             https://distfiles.macports.org/blosc/c-blosc-1.21.6.tar.gz
    URL_HASH SHA256=9fcd60301aae28f97f1301b735f966cc19e7c49b6b4321b839b4579a0c156f38)
FetchContent_Declare(cblosc2
    URL      https://github.com/Blosc/c-blosc2/archive/refs/tags/v2.23.1.tar.gz
             https://distfiles.gentoo.org/distfiles/19/c-blosc2-2.23.1.gh.tar.gz
             https://src.fedoraproject.org/repo/pkgs/blosc2/c-blosc2-2.23.1.tar.gz/sha512/c6dd74c6f31649d361395b4817a2ca2e0da5353c5cd3ef7ce5f3969251b3393aaf3c2941cc77dd41a9672efb8acc7f68a9e5e8acf86b978123eed13a1225f827/c-blosc2-2.23.1.tar.gz
    URL_HASH SHA256=3a1a55d1e3794fb2b51a12e722d611b3e577443abb7ff9951666511f576ea3da)
FetchContent_Declare(nlohmann_json
    URL      https://github.com/nlohmann/json/archive/refs/tags/v3.12.0.tar.gz
             https://distfiles.gentoo.org/distfiles/14/nlohmann_json-3.12.0.tar.gz
             https://distfiles.macports.org/nlohmann-json/json-3.12.0.tar.gz
    URL_HASH SHA256=4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187)
# (zstd's release tarball; GitHub serves the repository as meta/zstd, facebook/zstd redirecting there. Under
# a name of cpp-zarr's own: FetchContent keeps one download per name for a whole build, the first one declared,
# and it adds a download's CMake project only where it is first made available. Under the name zstd, which
# cpp-zarr took through 1.8.3, a project with a zstd of its own under that name gave cpp-zarr its zstd, of
# whatever version (the configure stopped unless it was 1.6.0), when it came first; and when cpp-zarr came
# first, that project's zstd was this tarball, with zstd's own CMake project never added, so that its zstd
# targets were not there.)
FetchContent_Declare(cppzarr_zstd
    URL      https://github.com/meta/zstd/releases/download/v1.6.0/zstd-1.6.0.tar.gz
             https://distfiles.gentoo.org/distfiles/45/zstd-1.6.0.tar.gz
             https://sources.buildroot.net/zstd/zstd-1.6.0.tar.gz
    URL_HASH SHA256=2ba599ae2a257976278e7e71e998433a387bfd18aa7b78678229fd5d84f5e9b8)

# zstd 1.6.0 as a static library of this build, from zstd's sources alone (its own CMake project, in
# build/cmake, is not used), compiled as c-blosc and c-blosc2 compiled their bundled copies: the library's
# common, compress, decompress and dictBuilder sources at the C compiler's Release flags in C99 with GNU
# extensions (on Windows c-blosc2 gave its copy no standard, GCC's default gnu17; no change of meaning was
# found, and Windows' speed was not measured), hidden visibility, the x86-64 assembly of its Huffman decoder, no multithreading and no legacy
# decoders (ZSTD_LEGACY_SUPPORT is 0 unless defined; frames of zstd 0.1 to 0.7 were never read). Its exports
# are as they were with the bundled copies: zstd.h gives its API default visibility, which the Linux library
# keeps out of its exports (--exclude-libs, below) and the macOS library exports, and the Windows DLL exports
# every global symbol, as MinGW's linker does for a DLL whose code marks none for export. Its tracing hooks are
# off (ZSTD_TRACE=0): where there are weak symbols (ELF) they are references that another binary of the
# process could define.
FetchContent_GetProperties(cppzarr_zstd)
if(NOT cppzarr_zstd_POPULATED)
    FetchContent_Populate(cppzarr_zstd)
endif()
set(CPPZARR_ZSTD_DIR "${cppzarr_zstd_SOURCE_DIR}/lib")
file(STRINGS "${CPPZARR_ZSTD_DIR}/zstd.h" CPPZARR_ZSTD_VERSION REGEX "^#define ZSTD_VERSION_(MAJOR|MINOR|RELEASE) +[0-9]+")
string(REGEX REPLACE "[^0-9;]+" "" CPPZARR_ZSTD_VERSION "${CPPZARR_ZSTD_VERSION}")
string(REPLACE ";" "." CPPZARR_ZSTD_VERSION "${CPPZARR_ZSTD_VERSION}")
if(NOT CPPZARR_ZSTD_VERSION VERSION_EQUAL 1.6.0)
    message(FATAL_ERROR "cpp-zarr is built with zstd 1.6.0; ${CPPZARR_ZSTD_DIR} holds ${CPPZARR_ZSTD_VERSION}")
endif()
# (C enabled here, after the OpenMP check, so the project stays C++ and OpenMP is never required for the
# C compiler)
enable_language(C)
file(GLOB CPPZARR_ZSTD_SRCS
    "${CPPZARR_ZSTD_DIR}/common/*.c" "${CPPZARR_ZSTD_DIR}/compress/*.c"
    "${CPPZARR_ZSTD_DIR}/decompress/*.c" "${CPPZARR_ZSTD_DIR}/dictBuilder/*.c")
add_library(zstdstaticCPPZARR STATIC ${CPPZARR_ZSTD_SRCS})
# (as c-blosc and c-blosc2 decide it: the assembly where the compiler is not MSVC and the target is x86)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT MSVC)
    enable_language(ASM)
    target_sources(zstdstaticCPPZARR PRIVATE "${CPPZARR_ZSTD_DIR}/decompress/huf_decompress_amd64.S")
else()
    target_compile_definitions(zstdstaticCPPZARR PRIVATE ZSTD_DISABLE_ASM)
endif()
target_include_directories(zstdstaticCPPZARR PUBLIC "${CPPZARR_ZSTD_DIR}")
set_target_properties(zstdstaticCPPZARR PROPERTIES C_VISIBILITY_PRESET hidden C_STANDARD 99 C_EXTENSIONS ON)
target_compile_definitions(zstdstaticCPPZARR PRIVATE ZSTD_TRACE=0)

# c-blosc and c-blosc2 are added from a function, so that what answers their questions about how to build
# and about zstd, zlib and LZ4 is that function's variables alone. A project that builds cpp-zarr inside its
# own build may have a zlib and a zstd of its own, with targets named zlib and zlibstatic, libzstd_static or
# zstd::libzstd, and ZLIB_INCLUDE_DIR, ZLIB_LIBRARY, PREFER_EXTERNAL_ZLIB, ZSTD_INCLUDE_DIR, ZSTD_LIBRARY and
# ZSTD_DIR in the cache for its other dependencies, and options of its own named BUILD_SHARED, BUILD_TESTS
# and the like. So cpp-zarr makes, reads and changes no cache entry for zlib or zstd and none of the six
# BUILD_ options, makes no target under a name of zlib's or zstd's, and calls no find_package for a zlib or a
# zstd (which such a project could answer with its own: through the cache, a FetchContent redirection or a
# dependency provider). In the function:
# - The six BUILD_ options are variables: static libraries alone. (They hide cache entries of those names,
#   whatever their values, from the two projects, and neither project's option() makes one.)
# - PREFER_EXTERNAL_ZSTD is off for both projects, so that neither calls find_package for a zstd (c-blosc's
#   find module and c-blosc2's search for a zstd package, which a zstd package on the machine or of such a
#   project answered), and DEACTIVATE_ZSTD is off. Both are told that a zstd was found (ZSTD_FOUND), which
#   their blosc/CMakeLists.txt then take from ZSTD_INCLUDE_DIR and ZSTD_LIBRARY, compiling none of their
#   bundled zstd. (c-blosc2 links a target zstd::libzstd instead where there is one, as after such a project's
#   find_package(zstd): cpp-zarr's own is put in its place, below.)
# - PREFER_EXTERNAL_ZLIB is off for both projects, so that neither calls find_package for a zlib, and
#   DEACTIVATE_ZLIB is off. (They are variables here, which hide cache entries of those names from the two
#   projects. c-blosc asks for CMake 2.8.12's policies, under which its option() would drop such a variable
#   and make a cache entry: CMP0077 is set for it.)
# - c-blosc is told that a zlib was found (ZLIB_FOUND), which its blosc/CMakeLists.txt then takes from
#   ZLIB_INCLUDE_DIR and ZLIB_LIBRARY, compiling none of its bundled zlib 1.3.1.
# - c-blosc2 is told that a zlib-ng was found (ZLIB_NG_FOUND), which its blosc/CMakeLists.txt then takes
#   from ZLIB_NG_INCLUDE_DIR and ZLIB_NG_LIBRARIES: it does not add its bundled zlib-ng's own CMake project
#   (whose targets are named zlib and zlibstatic, and whose configuration renames a header in c-blosc2's
#   source folder) and compiles none of zlib-ng's sources into its own library. HAVE_ZLIB_NG is what it sets
#   itself, for its config.h, where it searched or built its bundled copy. (WITH_ZLIB_OPTIM is an option of
#   its bundled zlib-ng's project, which is not added: a variable, so that it makes no cache entry.)
# - LZ4 is each project's bundled one, as in a build of cpp-zarr alone: PREFER_EXTERNAL_LZ4 is off for both,
#   so that neither looks for an LZ4 of the machine or of such a project (a cache entry of that name on, which
#   their option() would leave as it is, made each take one); LZ4_FOUND is false, so that neither takes the
#   LZ4 a find_package(LZ4) of such a project found (both decide by that variable alone: c-blosc2 then links
#   the target LZ4::lz4 or LZ4_LIBRARY, c-blosc LZ4_LIBRARY); and c-blosc's DEACTIVATE_LZ4 is off.
# Both are given this build's target and the folder that zlib-ng's two public headers are copied to.
set(CPPZARR_ZLIB_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/zlib_include")
function(cppzarr_add_blosc)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    # (both projects' blosc/CMakeLists.txt add to LIBS and BLOSC_INCLUDE_DIRS without setting them first: a
    # project's variables of those names would reach their libraries' links and include paths)
    set(LIBS "")
    set(BLOSC_INCLUDE_DIRS "")
    set(BUILD_SHARED OFF)
    set(BUILD_STATIC ON)
    set(BUILD_TESTS OFF)
    set(BUILD_BENCHMARKS OFF)
    set(BUILD_FUZZERS OFF)
    set(BUILD_EXAMPLES OFF)
    set(DEACTIVATE_ZSTD OFF)
    set(PREFER_EXTERNAL_ZSTD OFF)
    set(ZSTD_FOUND TRUE)
    set(ZSTD_INCLUDE_DIR "${CPPZARR_ZSTD_DIR}")
    set(ZSTD_LIBRARY zstdstaticCPPZARR)
    set(DEACTIVATE_ZLIB OFF)
    set(PREFER_EXTERNAL_ZLIB OFF)
    set(PREFER_EXTERNAL_LZ4 OFF)
    set(LZ4_FOUND FALSE)
    set(DEACTIVATE_LZ4 OFF)
    set(ZLIB_FOUND TRUE)
    set(ZLIB_INCLUDE_DIR "${CPPZARR_ZLIB_INCLUDE_DIR}")
    set(ZLIB_LIBRARY zlibngstaticCPPZARR)
    FetchContent_MakeAvailable(cblosc)
    set(ZLIB_NG_FOUND TRUE)
    set(ZLIB_NG_INCLUDE_DIR "${CPPZARR_ZLIB_INCLUDE_DIR}")
    set(ZLIB_NG_LIBRARIES zlibngstaticCPPZARR)
    set(HAVE_ZLIB_NG TRUE)
    set(WITH_ZLIB_OPTIM ON)
    FetchContent_MakeAvailable(cblosc2)
endfunction()
cppzarr_add_blosc()
FetchContent_GetProperties(cblosc)
FetchContent_GetProperties(cblosc2)
FetchContent_MakeAvailable(nlohmann_json)

# zlib-ng's two public headers, for c-blosc, c-blosc2 and cpp-zarr's own sources: zlib.h and zconf.h alone,
# so that no other header of zlib-ng's source folder is on their include paths. zconf.h is made as zlib-ng's
# own configuration makes it where there is a <unistd.h>, which every platform cpp-zarr builds for has:
# zconf.h.in with that one line switched on. c-blosc2 ships the same file beside zlib-ng's sources, which
# include that one.
set(CPPZARR_ZLIBNG_DIR "${cblosc2_SOURCE_DIR}/internal-complibs/zlib-ng-2.0.7")
foreach(header zlib.h zconf.h.in)
    if(NOT EXISTS "${CPPZARR_ZLIBNG_DIR}/${header}")
        message(FATAL_ERROR "cpp-zarr's zlib is c-blosc2's bundled zlib-ng 2.0.7, but there is no ${CPPZARR_ZLIBNG_DIR}/${header}")
    endif()
endforeach()
file(STRINGS "${CPPZARR_ZLIBNG_DIR}/zlib.h" CPPZARR_ZLIBNG_VERSION REGEX "^#define ZLIBNG_VERSION +\"[^\"]+\"")
string(REGEX REPLACE "^#define ZLIBNG_VERSION +\"([^\"]+)\".*$" "\\1" CPPZARR_ZLIBNG_VERSION "${CPPZARR_ZLIBNG_VERSION}")
if(NOT CPPZARR_ZLIBNG_VERSION STREQUAL "2.0.7")
    message(FATAL_ERROR "cpp-zarr is built with zlib-ng 2.0.7; ${CPPZARR_ZLIBNG_DIR} holds \"${CPPZARR_ZLIBNG_VERSION}\"")
endif()
include(CheckIncludeFile)
check_include_file(unistd.h CPPZARR_HAVE_UNISTD_H)
file(READ "${CPPZARR_ZLIBNG_DIR}/zconf.h.in" cppzarrZconfIn)
string(REPLACE "#ifdef HAVE_UNISTD_H    /* may be set to #if 1 by configure/cmake/etc */"
               "#if 1    /* was set to #if 1 by configure/cmake/etc */" cppzarrZconf "${cppzarrZconfIn}")
if(NOT CPPZARR_HAVE_UNISTD_H OR "${cppzarrZconf}" STREQUAL "${cppzarrZconfIn}")
    message(FATAL_ERROR "cpp-zarr's zconf.h is zlib-ng 2.0.7's for a platform with <unistd.h>: there is none here, "
                        "or ${CPPZARR_ZLIBNG_DIR}/zconf.h.in has no line for it")
endif()
if(EXISTS "${CPPZARR_ZLIBNG_DIR}/zconf.h")
    file(READ "${CPPZARR_ZLIBNG_DIR}/zconf.h" cppzarrZconfShipped)
    if(NOT "${cppzarrZconfShipped}" STREQUAL "${cppzarrZconf}")
        message(FATAL_ERROR "${CPPZARR_ZLIBNG_DIR}/zconf.h, which zlib-ng's sources include, is not its zconf.h.in "
                            "with <unistd.h> switched on: take c-blosc2's sources afresh")
    endif()
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/zlib_include.zconf.h" "${cppzarrZconf}")
configure_file("${CMAKE_CURRENT_BINARY_DIR}/zlib_include.zconf.h" "${CPPZARR_ZLIB_INCLUDE_DIR}/zconf.h" COPYONLY)
configure_file("${CPPZARR_ZLIBNG_DIR}/zlib.h" "${CPPZARR_ZLIB_INCLUDE_DIR}/zlib.h" COPYONLY)

# zlib-ng 2.0.7 as a static library of this build, from c-blosc2's bundled copy of its sources alone (its own
# CMake project is not used): the C sources of its top folder, zlib-ng's generic code, which are what c-blosc2
# compiled into its own library through cpp-zarr 1.8.2 (none of the processor-specific sources under arch/,
# which only zlib-ng's own project compiled, into a library that cpp-zarr never linked). They are compiled
# as they were there, so that the code is the same: with the C flags c-blosc2 gives its own sources (what
# it appends to the ones it is given: -std=gnu99), its warnings, hidden visibility, ZLIB_COMPAT and the
# thread library's flag. In an archive of its own, so that a build can deal with zlib's symbols by the
# archive's name (as this one does for the Windows DLL's exports, below).
file(GLOB CPPZARR_ZLIBNG_SRCS "${CPPZARR_ZLIBNG_DIR}/*.c")
add_library(zlibngstaticCPPZARR STATIC ${CPPZARR_ZLIBNG_SRCS})
target_include_directories(zlibngstaticCPPZARR PUBLIC "${CPPZARR_ZLIB_INCLUDE_DIR}")
target_compile_definitions(zlibngstaticCPPZARR PRIVATE ZLIB_COMPAT)
set_target_properties(zlibngstaticCPPZARR PROPERTIES C_VISIBILITY_PRESET hidden)
get_directory_property(cppzarrBlosc2CFlags DIRECTORY "${cblosc2_SOURCE_DIR}/blosc" DEFINITION CMAKE_C_FLAGS)
string(LENGTH "${CMAKE_C_FLAGS}" cppzarrGivenLength)
string(LENGTH "${cppzarrBlosc2CFlags}" cppzarrBlosc2Length)
set(cppzarrGiven "")
if(NOT cppzarrBlosc2Length LESS cppzarrGivenLength)
    string(SUBSTRING "${cppzarrBlosc2CFlags}" 0 ${cppzarrGivenLength} cppzarrGiven)
endif()
if(NOT "${cppzarrGiven}" STREQUAL "${CMAKE_C_FLAGS}")
    message(FATAL_ERROR "c-blosc2 compiles its sources with the C flags \"${cppzarrBlosc2CFlags}\", which are not the "
                        "given ones (\"${CMAKE_C_FLAGS}\") with more after them: cpp-zarr's zlib-ng cannot be compiled alike")
endif()
string(SUBSTRING "${cppzarrBlosc2CFlags}" ${cppzarrGivenLength} -1 cppzarrAdded)
separate_arguments(cppzarrAdded UNIX_COMMAND "${cppzarrAdded}")
target_compile_options(zlibngstaticCPPZARR PRIVATE ${cppzarrAdded})
if(NOT MSVC)
    target_compile_options(zlibngstaticCPPZARR PRIVATE -Wall -Wextra)
endif()
# (the thread library as c-blosc2 looks for it: where its flag is -pthread, sources are compiled with it)
function(cppzarr_zlibng_threads)
    set(CMAKE_THREAD_PREFER_PTHREAD TRUE)
    set(THREADS_PREFER_PTHREAD_FLAG TRUE)
    find_package(Threads)
    if(TARGET Threads::Threads)
        target_link_libraries(zlibngstaticCPPZARR PRIVATE Threads::Threads)
    endif()
endfunction()
cppzarr_zlibng_threads()
# (c-blosc2 defines ZLIB_COMPAT for its own sources only where it builds its bundled zlib-ng: its blosc2.c
# then includes zlib.h and calls zlib's names, as zlib-ng is built here)
target_compile_definitions(blosc2_static PRIVATE ZLIB_COMPAT)
# zlib-ng's two headers first on each blosc library's include path, ahead of the folders a directory of a
# project that builds cpp-zarr inside its own gives every target under it (include_directories of its own zlib's
# folder, after a find_package(ZLIB)): a zlib.h there would be compiled against with no error. (Only zlib.h and
# zconf.h are in that folder, so nothing else is found anew.)
foreach(lib blosc_static blosc2_static)
    target_include_directories(${lib} BEFORE PRIVATE "${CPPZARR_ZLIB_INCLUDE_DIR}")
endforeach()
# (the first folder of a target's own include path, in the order it is compiled with, that holds the header)
function(cppzarr_first_folder_with header target out)
    get_target_property(includes ${target} INCLUDE_DIRECTORIES)
    set(first "")
    foreach(folder IN LISTS includes)
        if(first STREQUAL "" AND EXISTS "${folder}/${header}")
            set(first "${folder}")
        endif()
    endforeach()
    set(${out} "${first}" PARENT_SCOPE)
endfunction()

# Both blosc libraries use this build's zstd, and no other. c-blosc2 links a target named zstd::libzstd in
# place of the library it is given wherever such a target is there (blosc/CMakeLists.txt: a zstd package that
# a project building cpp-zarr inside its own found, or made, before): this build's target is put back in its
# place, in what blosc2_static links and in what it passes on to what links it. And zstd's folder comes first
# on each library's include path, as zlib's does, ahead of the folders such a project's directory gives every
# target under it (a zstd.h there would be compiled against with no error; of headers that folder holds
# zstd.h, zdict.h and zstd_errors.h alone).
foreach(property LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
    get_target_property(cppzarrBlosc2Links blosc2_static ${property})
    if(cppzarrBlosc2Links)
        # (whole entries, between the list's separators)
        set(cppzarrBlosc2Links ";${cppzarrBlosc2Links};")
        string(REPLACE ";zstd::libzstd;" ";zstdstaticCPPZARR;" cppzarrBlosc2Links "${cppzarrBlosc2Links}")
        string(REPLACE ";$<LINK_ONLY:zstd::libzstd>;" ";$<LINK_ONLY:zstdstaticCPPZARR>;" cppzarrBlosc2Links "${cppzarrBlosc2Links}")
        string(LENGTH "${cppzarrBlosc2Links}" cppzarrBlosc2Length)
        math(EXPR cppzarrBlosc2Length "${cppzarrBlosc2Length} - 2")
        string(SUBSTRING "${cppzarrBlosc2Links}" 1 ${cppzarrBlosc2Length} cppzarrBlosc2Links)
        set_property(TARGET blosc2_static PROPERTY ${property} "${cppzarrBlosc2Links}")
    endif()
endforeach()
foreach(lib blosc_static blosc2_static)
    target_include_directories(${lib} BEFORE PRIVATE "${CPPZARR_ZSTD_DIR}")
endforeach()
# Each compiles and includes none of its bundled zstd (which it falls back to, with no error, when it is not
# told that one was found), links zstdstaticCPPZARR and no other zstd, and takes zstd.h from this build's zstd
# first
foreach(lib blosc_static blosc2_static)
    get_target_property(libSources ${lib} SOURCES)
    get_target_property(libIncludes ${lib} INCLUDE_DIRECTORIES)
    get_target_property(libLinks ${lib} LINK_LIBRARIES)
    cppzarr_first_folder_with(zstd.h ${lib} libZstdH)
    if("${libSources};${libIncludes}" MATCHES "internal-complibs/zstd" OR NOT ";${libLinks};" MATCHES ";zstdstaticCPPZARR;"
       OR ";${libLinks};" MATCHES ";(zstd::[^;]*|zstd|-lzstd|[^;]*libzstd[^;]*)(;|$)"
       OR NOT "${libZstdH}" STREQUAL "${CPPZARR_ZSTD_DIR}")
        message(FATAL_ERROR "${lib} does not take cpp-zarr's zstd ${CPPZARR_ZSTD_VERSION} alone (zstdstaticCPPZARR, "
                            "${CPPZARR_ZSTD_DIR}): it links ${libLinks}, takes zstd.h from \"${libZstdH}\", "
                            "or compiles or includes its bundled zstd")
    endif()
endforeach()
message(STATUS "zstd ${CPPZARR_ZSTD_VERSION} (zstdstaticCPPZARR) for c-blosc, c-blosc2 and cpp-zarr")

# And one zlib, this build's. Each blosc library compiles and includes none of its bundled zlib, links
# zlibngstaticCPPZARR and no other zlib, and has, as the first folder of its include path that holds a
# zlib.h, the folder of zlib-ng's two headers (a folder of another zlib.h before it, as a directory of a
# project that builds cpp-zarr inside its own may give every target under it, would be compiled against
# with no error). Neither project was configured to search for a zlib or to leave zlib out, and c-blosc2's
# config.h says zlib-ng. Each takes another zlib, or its bundled one, with no error when its options and
# variables come out otherwise.
foreach(lib blosc_static blosc2_static)
    get_target_property(libSources ${lib} SOURCES)
    get_target_property(libIncludes ${lib} INCLUDE_DIRECTORIES)
    get_target_property(libLinks ${lib} LINK_LIBRARIES)
    cppzarr_first_folder_with(zlib.h ${lib} libZlibH)
    if("${libSources};${libIncludes}" MATCHES "internal-complibs/zlib" OR NOT ";${libLinks};" MATCHES ";zlibngstaticCPPZARR;"
       OR ";${libLinks};" MATCHES ";(ZLIB::[^;]*|zlib-ng::[^;]*|zlib|zlibstatic|z|z-ng|-lz|-lz-ng|[^;]*libz[^;]*)(;|$)"
       OR NOT "${libZlibH}" STREQUAL "${CPPZARR_ZLIB_INCLUDE_DIR}")
        message(FATAL_ERROR "${lib} does not take cpp-zarr's zlib-ng ${CPPZARR_ZLIBNG_VERSION} alone (zlibngstaticCPPZARR, "
                            "${CPPZARR_ZLIB_INCLUDE_DIR}): it links ${libLinks}, takes zlib.h from \"${libZlibH}\", "
                            "or compiles or includes its bundled zlib")
    endif()
endforeach()
# And each its bundled LZ4: blosc2_static compiles c-blosc2's LZ4 1.10.0 (the one linked, its library coming
# first) and blosc_static c-blosc's 1.9.4, and neither links an LZ4 (each takes another, with no error, when
# LZ4_FOUND reaches it, or when it searched and found one)
foreach(lib_lz4 "blosc2_static;lz4-1.10.0" "blosc_static;lz4-1.9.4")
    list(GET lib_lz4 0 lib)
    list(GET lib_lz4 1 lz4Folder)
    get_target_property(libSources ${lib} SOURCES)
    get_target_property(libLinks ${lib} LINK_LIBRARIES)
    if(NOT "${libSources}" MATCHES "internal-complibs/${lz4Folder}/lz4\\.c(;|$)"
       OR ";${libLinks};" MATCHES ";(LZ4::[^;]*|lz4[^;]*|-llz4|[^;]*liblz4[^;]*)(;|$)")
        message(FATAL_ERROR "${lib} does not compile its bundled LZ4 (internal-complibs/${lz4Folder}) or links another LZ4: "
                            "it links ${libLinks}")
    endif()
endforeach()
foreach(project cblosc cblosc2)
    get_directory_property(searches DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION PREFER_EXTERNAL_ZLIB)
    get_directory_property(without DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION DEACTIVATE_ZLIB)
    get_directory_property(searchesLz4 DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION PREFER_EXTERNAL_LZ4)
    if(searches OR without OR searchesLz4)
        message(FATAL_ERROR "${project} was configured with PREFER_EXTERNAL_ZLIB \"${searches}\", DEACTIVATE_ZLIB "
                            "\"${without}\" and PREFER_EXTERNAL_LZ4 \"${searchesLz4}\", not off: it may have searched "
                            "for a zlib or an LZ4, or is built without zlib")
    endif()
    # (and the same of zstd, and of what is built: each project's directory saw this build's values of the
    # options, not a cache entry's of a project that builds cpp-zarr inside its own)
    get_directory_property(searchesZstd DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION PREFER_EXTERNAL_ZSTD)
    get_directory_property(withoutZstd DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION DEACTIVATE_ZSTD)
    if(searchesZstd OR withoutZstd)
        message(FATAL_ERROR "${project} was configured with PREFER_EXTERNAL_ZSTD \"${searchesZstd}\" and DEACTIVATE_ZSTD "
                            "\"${withoutZstd}\", not off: it may have searched for a zstd, or is built without zstd")
    endif()
    get_directory_property(buildsStatic DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION BUILD_STATIC)
    set(buildsMore "")
    foreach(option BUILD_SHARED BUILD_TESTS BUILD_BENCHMARKS BUILD_FUZZERS BUILD_EXAMPLES)
        get_directory_property(value DIRECTORY "${${project}_SOURCE_DIR}" DEFINITION ${option})
        if(value)
            list(APPEND buildsMore "${option}=${value}")
        endif()
    endforeach()
    if(NOT buildsStatic OR buildsMore)
        message(FATAL_ERROR "${project} was configured with BUILD_STATIC \"${buildsStatic}\" and ${buildsMore}: cpp-zarr "
                            "builds its static library alone")
    endif()
endforeach()
# (c-blosc and c-blosc2 are built with zstd: their config.h files say so)
foreach(project cblosc cblosc2)
    file(STRINGS "${${project}_BINARY_DIR}/blosc/config.h" cppzarrBloscZstd REGEX "^#define HAVE_ZSTD ")
    if(NOT cppzarrBloscZstd)
        message(FATAL_ERROR "${project} is not configured with zstd: ${${project}_BINARY_DIR}/blosc/config.h does not define HAVE_ZSTD")
    endif()
endforeach()
file(STRINGS "${cblosc2_BINARY_DIR}/blosc/config.h" cppzarrBlosc2Zlib REGEX "^#define HAVE_ZLIB(_NG)? ")
list(LENGTH cppzarrBlosc2Zlib cppzarrBlosc2ZlibLines)
get_target_property(cppzarrBlosc2Definitions blosc2_static COMPILE_DEFINITIONS)
if(NOT cppzarrBlosc2ZlibLines EQUAL 2 OR NOT "ZLIB_COMPAT" IN_LIST cppzarrBlosc2Definitions)
    message(FATAL_ERROR "c-blosc2 is not configured for a zlib-ng that stands in for zlib: its config.h has "
                        "\"${cppzarrBlosc2Zlib}\", and blosc2_static's definitions are ${cppzarrBlosc2Definitions}")
endif()
# No target of cpp-zarr's, or of a project it adds, has a name a zlib of another project may have (zlib-ng's
# own CMake project, which c-blosc2 adds where it builds its bundled copy, names its library zlib and
# zlibstatic)
function(cppzarr_targets_under folder out)
    get_property(targets DIRECTORY "${folder}" PROPERTY BUILDSYSTEM_TARGETS)
    get_property(subfolders DIRECTORY "${folder}" PROPERTY SUBDIRECTORIES)
    foreach(subfolder IN LISTS subfolders)
        cppzarr_targets_under("${subfolder}" more)
        list(APPEND targets ${more})
    endforeach()
    set(${out} "${targets}" PARENT_SCOPE)
endfunction()
cppzarr_targets_under("${CMAKE_CURRENT_SOURCE_DIR}" cppzarrTargets)
foreach(target IN LISTS cppzarrTargets)
    string(TOLOWER "${target}" targetLower)
    if(targetLower MATCHES "^(lib)?(z|zlib|z-?ng|zlib-?ng)[-_]?(static|shared)?$")
        message(FATAL_ERROR "cpp-zarr's build has a target named ${target}: a name that a zlib of a project "
                            "building cpp-zarr inside its own may have")
    endif()
endforeach()
message(STATUS "zlib-ng ${CPPZARR_ZLIBNG_VERSION} (zlibngstaticCPPZARR, from c-blosc2's sources) for c-blosc, c-blosc2 and cpp-zarr")

# c-blosc compiles its own pthreads into blosc.c for every Windows build (win32/pthread.c), under
# pthread_create's and pthread_cond_*'s own names. Linked into the library together with MinGW's C++
# runtime (and --allow-multiple-definition, below), those took the place of winpthreads' for the
# runtime too: its threads, condition variables and thread-safe statics then went to blosc's, which
# do not know winpthreads' types, and the first static with a run-time initializer crashed every
# read. Renamed, blosc keeps its own and the runtime gets winpthreads'.
# And their join leaves the thread's handle open: blosc.c is compiled through src/bloscwin32.c, whose joins close it.
if(WIN32)
    get_target_property(cppzarrBloscSources blosc_static SOURCES)
    list(FIND cppzarrBloscSources blosc.c cppzarrBloscAt)
    if(cppzarrBloscAt LESS 0)
        message(FATAL_ERROR "blosc_static does not compile blosc.c by that name: ${cppzarrBloscSources}")
    endif()
    list(REMOVE_AT cppzarrBloscSources ${cppzarrBloscAt})
    set_property(TARGET blosc_static PROPERTY SOURCES ${cppzarrBloscSources} "${CMAKE_CURRENT_SOURCE_DIR}/src/bloscwin32.c")
    target_compile_definitions(blosc_static PRIVATE
        pthread_create=blosc_win32_pthread_create
        pthread_cond_init=blosc_win32_pthread_cond_init
        pthread_cond_destroy=blosc_win32_pthread_cond_destroy
        pthread_cond_wait=blosc_win32_pthread_cond_wait
        pthread_cond_signal=blosc_win32_pthread_cond_signal
        pthread_cond_broadcast=blosc_win32_pthread_cond_broadcast)
endif()

# c-blosc compresses each block with ZSTD_compress, which makes a zstd context and frees it every time. Its one call
# goes to a function of cpp-zarr's instead (src/blosczctx.h), which uses the context a writer thread keeps, and
# calls ZSTD_compress where there is none. For blosc_static's sources alone: c-blosc2 and zstd are compiled as before.
target_compile_definitions(blosc_static PRIVATE ZSTD_compress=cppzarrBloscZstdCompress)
target_sources(blosc_static PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/blosczctx.c")

# ---- cpp-zarr shared library ----------------------------------------------

set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

# (GPU reads and writes: the CUDA driver, and nvCOMP when a read or write first needs it, are loaded at run time, so
# they need nothing to build)
add_library(cppZarr_shared SHARED ${SRC_DIR}/zarr.cpp ${SRC_DIR}/helperfunctions.cpp ${SRC_DIR}/pathutil.cpp ${SRC_DIR}/parallelreadzarr.cpp ${SRC_DIR}/parallelwritezarr.cpp
            ${SRC_DIR}/gpureadzarr.cpp ${SRC_DIR}/gpuwritezarr.cpp ${SRC_DIR}/gpu/cudaapi.cpp ${SRC_DIR}/gpu/gpucommon.cpp)
set_target_properties(cppZarr_shared PROPERTIES OUTPUT_NAME cppZarr)
set_target_properties(cppZarr_shared PROPERTIES PUBLIC_HEADER "${SRC_DIR}/zarr.h;${SRC_DIR}/helperfunctions.h;${SRC_DIR}/parallelreadzarr.h;${SRC_DIR}/parallelwritezarr.h;${SRC_DIR}/gpureadzarr.h;${SRC_DIR}/gpuwritezarr.h")

if(UNIX)
    add_dependencies(cppZarr_shared uuid_external)
    target_include_directories(cppZarr_shared BEFORE PRIVATE ${UUID_INCLUDE_DIR})
    target_link_libraries(cppZarr_shared PRIVATE ${binary_dir}/.libs/libuuid.a)
endif()

# blosc/blosc2 propagate their include dirs through their targets, but stay explicit.
# (zstd.h comes with zstdstaticCPPZARR, and zlib.h, zlib-ng's, with zlibngstaticCPPZARR.)
target_include_directories(cppZarr_shared PRIVATE
    ${cblosc_SOURCE_DIR}/blosc
    ${cblosc2_SOURCE_DIR}/include
)
# (and zlib-ng's zlib.h first, ahead of a parent directory's folders, as for the blosc libraries: the reader and
# writer refuse to compile against another)
target_include_directories(cppZarr_shared BEFORE PRIVATE "${CPPZARR_ZLIB_INCLUDE_DIR}")
cppzarr_first_folder_with(zlib.h cppZarr_shared cppzarrZlibH)
if(NOT "${cppzarrZlibH}" STREQUAL "${CPPZARR_ZLIB_INCLUDE_DIR}")
    message(FATAL_ERROR "libcppZarr does not take zlib.h from cpp-zarr's zlib-ng (${CPPZARR_ZLIB_INCLUDE_DIR}) first, but from \"${cppzarrZlibH}\"")
endif()
# (and zstd.h, this build's zstd's: the reader and writer refuse to compile against one before 1.6.0, and
# against a later one would be compiled with no error)
target_include_directories(cppZarr_shared BEFORE PRIVATE "${CPPZARR_ZSTD_DIR}")
cppzarr_first_folder_with(zstd.h cppZarr_shared cppzarrZstdH)
if(NOT "${cppzarrZstdH}" STREQUAL "${CPPZARR_ZSTD_DIR}")
    message(FATAL_ERROR "libcppZarr does not take zstd.h from cpp-zarr's zstd (${CPPZARR_ZSTD_DIR}) first, but from \"${cppzarrZstdH}\"")
endif()

# Link against the fetched static libraries by target name.
target_link_libraries(cppZarr_shared PRIVATE
    # (c-blosc2's library before c-blosc's: it holds the LZ4 and BloscLZ that c-blosc's code calls too, and
    # the linker takes from the first library that has a function; and zlib-ng's after both, which call it)
    blosc2_static
    blosc_static
    zstdstaticCPPZARR
    zlibngstaticCPPZARR
    nlohmann_json::nlohmann_json
    -static-libstdc++
    OpenMP::OpenMP_CXX
    ${CMAKE_DL_LIBS}
)

get_target_property(libLinks cppZarr_shared LINK_LIBRARIES)
list(FIND libLinks blosc2_static cppzarrBlosc2At)
list(FIND libLinks blosc_static cppzarrBloscAt)
list(FIND libLinks zlibngstaticCPPZARR cppzarrZlibngAt)
if(cppzarrBlosc2At LESS 0 OR cppzarrBloscAt LESS cppzarrBlosc2At OR cppzarrZlibngAt LESS cppzarrBloscAt)
    message(FATAL_ERROR "libcppZarr must link blosc2_static before blosc_static (the LZ4 and BloscLZ of the first "
                        "are the ones linked) and zlibngstaticCPPZARR after them: ${libLinks}")
endif()
# (by the sources' file names, not their paths, which may hold "zlib" anywhere: libcppZarr compiles C++ alone,
# no C source and nothing named like a zlib's)
get_target_property(libSources cppZarr_shared SOURCES)
foreach(source IN LISTS libSources)
    get_filename_component(sourceName "${source}" NAME)
    string(TOLOWER "${sourceName}" sourceName)
    if(sourceName MATCHES "\\.c$" OR sourceName MATCHES "zlib|deflate|inflate")
        message(FATAL_ERROR "libcppZarr compiles ${source} itself: it compiles C++ alone, and zlib-ng's sources are "
                            "zlibngstaticCPPZARR's alone")
    endif()
endforeach()

if(MINGW)
    target_link_options(cppZarr_shared PRIVATE -Wl,--allow-multiple-definition)
    # No zlib name among the DLL's exports: MinGW's linker exports every global symbol of a DLL whose code
    # marks none for export, but for those of the archives named here (by file name; not ALL, which under
    # the Makefile generators would also take the library's own objects, linked from an archive there).
    # Through 1.8.2 the DLL exported zlib-ng's 110 global names, which nothing of cpp-zarr's imported.
    target_link_options(cppZarr_shared PRIVATE "LINKER:--exclude-libs,$<TARGET_FILE_NAME:zlibngstaticCPPZARR>")
    # Nor the library's own functions that pathutil.h marks CPPZARR_LOCAL (hidden on Linux and macOS), by their
    # mangled names, one option each (CMake and GCC split a linker option at its commas): mkdirRecursive(const char*)
    target_link_options(cppZarr_shared PRIVATE "LINKER:--exclude-symbols=_Z14mkdirRecursivePKc")
    # (and the two of blosczctx.h)
    target_link_options(cppZarr_shared PRIVATE "LINKER:--exclude-symbols=cppzarrSetBloscZctx"
        "LINKER:--exclude-symbols=cppzarrBloscZstdCompress")
endif()
# CPPZARR_PRIVATE_RUNTIME (Linux and macOS, on by default, as cpp-tiff's CPPTIFF_PRIVATE_RUNTIME is): keep the
# library's static C++ runtime, and the nlohmann/json code it builds in, out of its exports. Exported, programs and
# modules with a C++ runtime of their own bound some of its symbols to this copy, two runtimes in one process: Python
# crashed when PyTorch was imported after cpp-zarr had been used (Linux), std::filesystem::copy aborted in a program
# with Homebrew's libstdc++ (macOS), and on macOS the loader merges the exported weak definitions of one name across
# every image a process loads (the first one loaded wins), so that with cpp-tiff's Python module loaded first,
# cpp-zarr's first write crashed, running the other module's copy of the runtime's template code on that copy's
# state. The library exports its API, the zarr class and the functions of its installed headers, and the programs,
# modules and MEX files that link it bring their own C++ runtime. Turn it off for a program built to take its runtime
# from the library's exports (as Parallel Imaris Writer's releases before its own runtime were), and in a build that
# gives this target a version script of its own: GNU ld takes one anonymous version script ("anonymous version tag
# cannot be combined with other version tags"). Linux: no symbol of the static libraries exported (--exclude-libs:
# the C++ runtime, blosc, zstd, LZ4, zlib and libuuid, none of whose headers the library installs), and a version
# script for the template code of std and nlohmann/json that the library's own objects instantiate (it keeps default
# visibility); macOS: an unexported-symbols list. The patterns are mangled names: std's, its short forms (Sa, Sb, Ss,
# Si, So, Sd), its typeinfo, vtables, guards, thunks and TLS functions, __gnu_cxx's, __cxxabiv1's, the typeinfo of
# built-in types, operator new and delete and the C++ ABI's C functions (cpp-tiff's list), thunks to the short forms'
# members (on macOS the library exported eight, of std::basic_iostream's, basic_istream's and basic_ostream's
# destructors: _ZThn16_NSdD1Ev and the like), and nlohmann's.
#
# On Linux the library's own calls are bound to its own static blosc, zstd, LZ4, zlib and C++
# runtime (-Bsymbolic; with CPPZARR_PRIVATE_RUNTIME off, those symbols stay exported). Otherwise,
# once the host has loaded another zstd into its global scope (MATLAB loads its own at startup), the
# library's zstd calls went to that one: writes of zstd arrays from MATLAB took 1.25 times as long.
# The unwinder is the shared libgcc_s every C++ program uses: a private static copy could not unwind
# the library's exceptions through its callers' code. (macOS and Windows already bind a library's
# calls to its own definitions, all but the weak ones on macOS.)
option(CPPZARR_PRIVATE_RUNTIME "Keep the library's static C++ runtime private (Linux and macOS)" ON)
set(CPPZARR_RUNTIME_SYMBOLS
    "_ZNSt*" "_ZNKSt*" "_ZSt*" "_ZTISt*" "_ZTSSt*" "_ZTVSt*" "_ZTTSt*" "_ZGVZNSt*" "_ZGVNSt*" "_ZGVZNKSt*"
    "_ZTINSt*" "_ZTSNSt*" "_ZTVNSt*" "_ZTTNSt*" "_ZTHSt*" "_ZTWSt*" "_ZTHNSt*" "_ZTWNSt*"
    "_ZNSa*" "_ZNKSa*" "_ZNSb*" "_ZNKSb*" "_ZNSs*" "_ZNKSs*" "_ZNSi*" "_ZNKSi*" "_ZNSo*" "_ZNKSo*" "_ZNSd*" "_ZNKSd*"
    "_ZTISa*" "_ZTISb*" "_ZTISs*" "_ZTISi*" "_ZTISo*" "_ZTISd*" "_ZTSSa*" "_ZTSSb*" "_ZTSSs*" "_ZTSSi*" "_ZTSSo*" "_ZTSSd*"
    "_ZTVSa*" "_ZTVSb*" "_ZTVSs*" "_ZTVSi*" "_ZTVSo*" "_ZTVSd*" "_ZTTSi*" "_ZTTSo*" "_ZTTSd*"
    "_ZThn*St*" "_ZTv*St*" "_ZTch*St*" "_ZTh*_NS[abdios]*" "_ZTv*_NS[abdios]*" "_ZTc*_NS[abdios]*"
    "_ZN9__gnu_cxx*" "_ZNK9__gnu_cxx*" "_ZTIN9__gnu_cxx*" "_ZTSN9__gnu_cxx*" "_ZTVN9__gnu_cxx*" "_ZGVZN9__gnu_cxx*"
    "_ZN10__cxxabiv1*" "_ZNK10__cxxabiv1*" "_ZTIN10__cxxabiv1*" "_ZTSN10__cxxabiv1*" "_ZTVN10__cxxabiv1*"
    "_ZTI?" "_ZTS?" "_ZTIP?" "_ZTSP?" "_ZTIPK?" "_ZTSPK?" "_ZTID?" "_ZTSD?" "_ZTIPD?" "_ZTSPD?" "_ZTIPKD?" "_ZTSPKD?"
    "_ZZNSt*" "_ZZNKSt*" "__cxa_*" "__gxx_personality*" "__dynamic_cast" "_Znw*" "_Zna*" "_Zdl*" "_Zda*"
    "_ZN8nlohmann*" "_ZNK8nlohmann*" "_ZZN8nlohmann*" "_ZZNK8nlohmann*" "_ZGVZN8nlohmann*"
    "_ZTIN8nlohmann*" "_ZTSN8nlohmann*" "_ZTVN8nlohmann*")
# No debug information in Release and MinSizeRel builds on Linux and macOS (the linker's -S: GNU ld's --strip-debug,
# ld64's no debug map): the library's own objects have none there, but the static C++ runtime's objects do, and named
# the folders they were built in, the GCC's own build folder on Linux (666 strings in a release build's library, and
# with it its builder's account name), and on macOS each object in Homebrew's libstdc++.a by its absolute path (95 in
# the map). Debug and RelWithDebInfo builds keep them, for the debugger.
if(UNIX)
    target_link_options(cppZarr_shared PRIVATE "$<$<OR:$<CONFIG:Release>,$<CONFIG:MinSizeRel>>:LINKER:-S>")
endif()
if(UNIX AND NOT APPLE)
    if(CPPZARR_PRIVATE_RUNTIME)
        string(REPLACE ";" ";\n    " CPPZARR_RUNTIME_LOCAL "${CPPZARR_RUNTIME_SYMBOLS}")
        set(CPPZARR_RUNTIME_MAP "${CMAKE_CURRENT_BINARY_DIR}/cppzarr_private_runtime.map")
        file(WRITE "${CPPZARR_RUNTIME_MAP}" "{\n  local:\n    ${CPPZARR_RUNTIME_LOCAL};\n};\n")
        target_link_options(cppZarr_shared PRIVATE -Wl,--exclude-libs,ALL "LINKER:--version-script,${CPPZARR_RUNTIME_MAP}")
        set_property(TARGET cppZarr_shared APPEND PROPERTY LINK_DEPENDS "${CPPZARR_RUNTIME_MAP}")
    endif()
    target_link_options(cppZarr_shared PRIVATE -Wl,-Bsymbolic)
    # Once loaded, the library stays loaded until the process ends (dlclose, and with it MATLAB's clear mex, unloads the
    # modules that use it only), as on macOS and Windows (see helperfunctions.cpp): unloading it would unload its OpenMP
    # runtime too, whose threads outlive a parallel region. (Until 1.9 it stayed loaded by the unique symbols of its inline
    # functions' statics, which nothing said. tests/atend.cpp and .github/scripts/check_exports.sh look for this.)
    target_link_options(cppZarr_shared PRIVATE "LINKER:-z,nodelete")
else()
    target_link_libraries(cppZarr_shared PRIVATE -static-libgcc)
    if(APPLE AND CPPZARR_PRIVATE_RUNTIME)
        # (Mach-O names start with one more _)
        list(TRANSFORM CPPZARR_RUNTIME_SYMBOLS PREPEND "_" OUTPUT_VARIABLE CPPZARR_RUNTIME_MACHO)
        string(REPLACE ";" "\n" CPPZARR_RUNTIME_TEXT "${CPPZARR_RUNTIME_MACHO}")
        set(CPPZARR_RUNTIME_LIST "${CMAKE_CURRENT_BINARY_DIR}/cppzarr_private_runtime.txt")
        file(WRITE "${CPPZARR_RUNTIME_LIST}" "${CPPZARR_RUNTIME_TEXT}\n")
        target_link_options(cppZarr_shared PRIVATE "LINKER:-unexported_symbols_list,${CPPZARR_RUNTIME_LIST}")
        set_property(TARGET cppZarr_shared APPEND PROPERTY LINK_DEPENDS "${CPPZARR_RUNTIME_LIST}")
    endif()
endif()

install(TARGETS cppZarr_shared
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_WRITE GROUP_EXECUTE WORLD_READ WORLD_WRITE WORLD_EXECUTE
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# Install JSON headers (zarr.h includes <nlohmann/json.hpp>)
install(DIRECTORY ${nlohmann_json_SOURCE_DIR}/include/nlohmann
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# ---- Round-trip smoke tests (write random data, read it back, verify) ------
# Enable with -DCPPZARR_BUILD_TESTS=ON, then run `ctest` in the build dir.
# (Under a name of cpp-zarr's own: BUILD_TESTS is c-blosc's and c-blosc2's option, and many
# other projects'.)
option(CPPZARR_BUILD_TESTS "Build and register the round-trip smoke tests" OFF)
if(CPPZARR_BUILD_TESTS)
    enable_testing()
    add_executable(roundtripTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/roundtrip.cpp)
    set_target_properties(roundtripTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(roundtripTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    # Arrays written by zarr-python and TensorStore (made by tests/make_test_arrays.py)
    target_compile_definitions(roundtripTest PRIVATE CPPZARR_TEST_ARRAYS="${CMAKE_CURRENT_SOURCE_DIR}/tests/test_arrays")
    target_link_libraries(roundtripTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME roundtrip COMMAND roundtripTest ${CMAKE_CURRENT_BINARY_DIR})
    # The zstd context blosc's blocks are compressed with (src/blosczctx.h): the same bytes as c-blosc's own calls, by
    # itself (blosc and zstd linked into the test) and in the library's writes, and, on Linux, that writes keep it
    add_executable(bloscZctxTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/blosczctx.cpp)
    set_target_properties(bloscZctxTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(bloscZctxTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include ${cblosc_SOURCE_DIR}/blosc)
    # (blosc and zstd before the library, which exports its own on Windows and macOS: the test's calls would go to those)
    target_link_libraries(bloscZctxTest PRIVATE blosc_static zstdstaticCPPZARR cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME blosczctx COMMAND bloscZctxTest ${CMAKE_CURRENT_BINARY_DIR})
    # The library as its process ends beside running calls, and as it is unloaded (src/atend.h, tests/atend.cpp; the program
    # is not linked to the library, the module that makes the calls is)
    if(UNIX)
        add_library(atEndUse MODULE ${CMAKE_CURRENT_SOURCE_DIR}/tests/atenduse.cpp)
        set_target_properties(atEndUse PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(atEndUse PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(atEndUse PRIVATE cppZarr_shared OpenMP::OpenMP_CXX)
        find_package(Threads REQUIRED)
        add_executable(atEndTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/atend.cpp)
        set_target_properties(atEndTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_link_libraries(atEndTest PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        add_test(NAME atend COMMAND atEndTest ${CMAKE_CURRENT_BINARY_DIR} $<TARGET_FILE:atEndUse>)
    endif()
    # When loans of GPU memory that hold up other Python threads make a program's steps shorter (python/steptimes.h; no Python,
    # no GPU, no clock)
    add_executable(stepTimesTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/steptimes.cpp)
    set_target_properties(stepTimesTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(stepTimesTest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/python)
    add_test(NAME steptimes COMMAND stepTimesTest)
    # Ordinary calls throw no exception and leave random() alone (tests/nothrow.cpp; Linux: the program exports its own
    # _Unwind_RaiseException and getentropy, which come before the shared libgcc's and the C library's)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(noThrowTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/nothrow.cpp)
        set_target_properties(noThrowTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
        target_include_directories(noThrowTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(noThrowTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_test(NAME nothrow COMMAND noThrowTest ${CMAKE_CURRENT_BINARY_DIR})
        # Children forked during a process's first read or write (tests/firstfork.cpp; the program exports its own fopen,
        # pthread_mutex_lock and pthread_mutex_unlock, which come before the C library's)
        add_executable(firstForkTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/firstfork.cpp)
        set_target_properties(firstForkTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
        target_include_directories(firstForkTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(firstForkTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_test(NAME firstfork COMMAND firstForkTest ${CMAKE_CURRENT_BINARY_DIR})
    endif()
    # GPU reads against the CPU reader (skipped without an NVIDIA GPU and driver; with CPPZARR_NVCOMP=0, without nvCOMP)
    add_executable(gpuTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gputest.cpp)
    set_target_properties(gpuTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    target_compile_definitions(gpuTest PRIVATE CPPZARR_TEST_ARRAYS="${CMAKE_CURRENT_SOURCE_DIR}/tests/test_arrays")
    # (zstd before the library: see bloscZctxTest)
    target_link_libraries(gpuTest PRIVATE zstdstaticCPPZARR cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
    add_test(NAME gpu COMMAND gpuTest ${CMAKE_CURRENT_BINARY_DIR})
    # Work set aside after a timeout holds up its own CUDA context only, and nvCOMP's start in a context (its reserve,
    # the retry of a failed start, the guard), against a stand-in driver table (tests/gpuslots.cpp; no GPU, every system;
    # a process of its own: the contexts' table is the process's)
    add_executable(gpuSlotTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuslots.cpp)
    set_target_properties(gpuSlotTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuSlotTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    # (zstd before the library: see bloscZctxTest)
    target_link_libraries(gpuSlotTest PRIVATE zstdstaticCPPZARR cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME gpuslots COMMAND gpuSlotTest)
    # (77: a check that this machine did not let it judge, as where its CPU is taken away all the time: not failed, and not passed)
    set_tests_properties(gpuslots PROPERTIES SKIP_RETURN_CODE 77)
    # The thread that asks a read's caller for GPU memory (src/gpu/lender_form.h), every way out of it (no GPU)
    add_executable(lenderFormTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/lenderform.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tests/xnames.cpp)
    set_target_properties(lenderFormTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(lenderFormTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    target_link_libraries(lenderFormTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME lenderform COMMAND lenderFormTest)
    # What a GPU read short of GPU memory knows before it asks to be lent some: what decoding its chunks costs, and the sizes of block it could
    # run in (src/gpu/gpuask.h, tests/gpuask.cpp; no GPU, every system. zstd before the library: see bloscZctxTest)
    add_executable(gpuAskTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuask.cpp)
    set_target_properties(gpuAskTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuAskTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    target_link_libraries(gpuAskTest PRIVATE zstdstaticCPPZARR cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME gpuask COMMAND gpuAskTest)
    # (it times some of it)
    set_tests_properties(gpuask PROPERTIES RUN_SERIAL ON)
    # When such a read asks, and what it learns from (src/gpu/gpuaskwhen.h, tests/gpuaskwhen.cpp; no GPU, every system)
    add_executable(gpuAskWhenTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuaskwhen.cpp)
    set_target_properties(gpuAskWhenTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuAskWhenTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    target_link_libraries(gpuAskWhenTest PRIVATE zstdstaticCPPZARR cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME gpuaskwhen COMMAND gpuAskWhenTest)
    # And whole GPU reads and writes short of GPU memory on a GPU that never runs their work, against a stand-in driver and
    # nvCOMP (tests/standincuda.cpp, built with the driver's name; Linux, no GPU): none frees memory beside its queued work
    if(UNIX AND NOT APPLE)
        # (its build id: the start of nvCOMP 6.1.0.15's, so that the library knows it; standinOther's is of no nvCOMP, and
        # standinNoBuild has none)
        foreach(STANDIN IN ITEMS "standinCuda|0x40581269dad28d47" "standinOther|0x0123456789abcdef" "standinNoBuild|none")
            string(REPLACE "|" ";" STANDIN "${STANDIN}")
            list(GET STANDIN 0 STANDIN_NAME)
            list(GET STANDIN 1 STANDIN_BUILD)
            add_library(${STANDIN_NAME} SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/standincuda.cpp)
            set_target_properties(${STANDIN_NAME} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON OUTPUT_NAME cuda SOVERSION 1
                                  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${STANDIN_NAME})
            target_include_directories(${STANDIN_NAME} PRIVATE ${SRC_DIR})
            target_link_libraries(${STANDIN_NAME} PRIVATE zstdstaticCPPZARR -Wl,--build-id=${STANDIN_BUILD})
        endforeach()
        target_link_libraries(gpuSlotTest PRIVATE zstdstaticCPPZARR zlibngstaticCPPZARR ${CMAKE_DL_LIBS})
        add_dependencies(gpuSlotTest standinCuda standinOther standinNoBuild)
        add_test(NAME gpuslots_calls COMMAND gpuSlotTest --calls $<TARGET_FILE:standinCuda> ${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME gpuslots_lender COMMAND gpuSlotTest --lender $<TARGET_FILE:standinCuda> ${CMAKE_CURRENT_BINARY_DIR})
        # GPU reads short of memory in rounds (src/gpu/gpurounds.h) against the same reads in smaller parts: values, memory left, buffers kept
        # (tests/gpurounds.cpp, on a stand-in driver and nvCOMP of its own, tests/standinrule.cpp; Linux, no GPU)
        # (standinRule: the build id of an nvCOMP whose work memory src/gpu/zstdwork.h knows; standinRuleOther: of none; standinRuleRoom: a driver with the calls for
        # memory that is mapped)
        foreach(STANDIN IN ITEMS "standinRule|0x40581269dad28d470000000000000000000000ff" "standinRuleOther|0x0123456789abcdef0000000000000000000000ff"
                "standinRuleRoom|0x40581269dad28d470000000000000000000000ff")
            string(REPLACE "|" ";" STANDIN "${STANDIN}")
            list(GET STANDIN 0 STANDIN_NAME)
            list(GET STANDIN 1 STANDIN_BUILD)
            string(TOLOWER ${STANDIN_NAME} STANDIN_FOLDER)
            add_library(${STANDIN_NAME} SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/standinrule.cpp)
            set_target_properties(${STANDIN_NAME} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON OUTPUT_NAME cuda SOVERSION 1
                                  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/${STANDIN_FOLDER})
            target_include_directories(${STANDIN_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_compile_definitions(${STANDIN_NAME} PRIVATE KERNELS="${CMAKE_CURRENT_SOURCE_DIR}/src/gpu/kernels.cu")
            target_link_options(${STANDIN_NAME} PRIVATE -Wl,--build-id=${STANDIN_BUILD})
            target_link_libraries(${STANDIN_NAME} PRIVATE zstdstaticCPPZARR zlibngstaticCPPZARR)
            # (every program linked to it finds it by its run path before LD_LIBRARY_PATH, which may name a folder with the driver's own library)
            target_link_options(${STANDIN_NAME} INTERFACE -Wl,--disable-new-dtags)
        endforeach()
        find_package(Threads REQUIRED)
        add_executable(gpuRoundsTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpurounds.cpp)
        set_target_properties(gpuRoundsTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuRoundsTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(gpuRoundsTest PRIVATE zstdstaticCPPZARR standinRule cppZarr_shared OpenMP::OpenMP_CXX Threads::Threads ${CMAKE_DL_LIBS})
        set(ROUNDS_ENV ${CMAKE_COMMAND} -E env --unset=CPPZARR_NVCOMP --unset=CPPZARR_GPU_STRICT --unset=CPPZARR_GPU_LEND --unset=CPPZARR_GPU_TIMEOUT --unset=CPPZARR_GPU_ROUNDS --unset=CPPZARR_GPU_LIMIT --unset=CPPZARR_GPU_ROOM
            --unset=CPPZARR_GPU_PART_MB --unset=CPPZARR_GPU_PART_MAX_MB CPPZARR_NVCOMP_LIBRARY=$<TARGET_FILE:standinRule>)
        add_test(NAME gpurounds COMMAND ${ROUNDS_ENV} $<TARGET_FILE:gpuRoundsTest> ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(gpurounds PROPERTIES RUN_SERIAL ON TIMEOUT 600)
        # and those that the GPU has no room for, which go to the CPU
        add_test(NAME gpulimit COMMAND ${ROUNDS_ENV} $<TARGET_FILE:gpuRoundsTest> --limit ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(gpulimit PROPERTIES RUN_SERIAL ON TIMEOUT 600)
        # and those in large parts, where the GPU has room for them
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/largeparts)
        add_test(NAME gpurounds_large COMMAND ${ROUNDS_ENV} --unset=CPPZARR_GPU_PART_SCALE $<TARGET_FILE:gpuRoundsTest> --large ${CMAKE_CURRENT_BINARY_DIR}/largeparts)
        set_tests_properties(gpurounds_large PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
        # The room around GPU buffers itself (src/gpu/gpuroom.h; a stand-in of its own; "gpu": the first GPU)
        add_executable(gpuRoomTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuroomtest.cpp)
        set_target_properties(gpuRoomTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuRoomTest PRIVATE ${SRC_DIR}/gpu)
        target_link_libraries(gpuRoomTest PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        add_test(NAME gpuroom COMMAND gpuRoomTest)
        # And with room behind the decoded blocks (src/gpu/gpuroom.h): when it is made and let go (tests/gpuroomread.cpp), and the reads in rounds beside it
        target_compile_definitions(standinRuleRoom PRIVATE STANDIN_ROOM)
        add_executable(gpuRoomReadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuroomread.cpp)
        add_executable(gpuRoundsRoomTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpurounds.cpp)
        foreach(ROOM IN ITEMS gpuRoomReadTest gpuRoundsRoomTest)
            set_target_properties(${ROOM} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
            target_include_directories(${ROOM} PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
            target_link_libraries(${ROOM} PRIVATE zstdstaticCPPZARR standinRuleRoom cppZarr_shared OpenMP::OpenMP_CXX Threads::Threads ${CMAKE_DL_LIBS})
        endforeach()
        add_test(NAME gpuroomread COMMAND ${ROUNDS_ENV} CPPZARR_NVCOMP_LIBRARY=$<TARGET_FILE:standinRuleRoom> $<TARGET_FILE:gpuRoomReadTest> ${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME gpuroomread_short COMMAND ${ROUNDS_ENV} CPPZARR_NVCOMP_LIBRARY=$<TARGET_FILE:standinRuleRoom> $<TARGET_FILE:gpuRoomReadTest> --short ${CMAKE_CURRENT_BINARY_DIR})
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/roomrounds)
        add_test(NAME gpurounds_room COMMAND ${ROUNDS_ENV} CPPZARR_GPU_ROOM=256 CPPZARR_NVCOMP_LIBRARY=$<TARGET_FILE:standinRuleRoom> $<TARGET_FILE:gpuRoundsRoomTest> ${CMAKE_CURRENT_BINARY_DIR}/roomrounds)
        set_tests_properties(gpuroomread gpuroomread_short gpurounds_room PROPERTIES RUN_SERIAL ON TIMEOUT 1200)
        # And in whole reads: the time a read tells of itself, and that asking changes nothing (tests/gpuaskread.cpp; the same stand-in; with
        # CPPZARR_TEST_LONG=1: every case, and ten times the reads)
        add_executable(gpuAskReadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuaskread.cpp)
        set_target_properties(gpuAskReadTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuAskReadTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(gpuAskReadTest PRIVATE standinRule cppZarr_shared OpenMP::OpenMP_CXX Threads::Threads ${CMAKE_DL_LIBS})
        add_test(NAME gpuaskread COMMAND ${ROUNDS_ENV} $<TARGET_FILE:gpuAskReadTest> ${CMAKE_CURRENT_BINARY_DIR})
        # (the time limits of these five are for CPPZARR_TEST_LONG=1; without it each takes less than three minutes)
        set_tests_properties(gpuaskread PROPERTIES RUN_SERIAL ON TIMEOUT 600)
        # And in the memory that a caller lends them (tests/gpulent.cpp; the same stand-in): every answer, every way out, and what is left; and
        # reads of several parts
        # (gpuLentOtherTest, --blocks: every block that is offered, with an nvCOMP of a build that the library does not know)
        foreach(LENT IN ITEMS "" "Other")
            add_executable(gpuLent${LENT}Test ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulent.cpp)
            set_target_properties(gpuLent${LENT}Test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
            target_include_directories(gpuLent${LENT}Test PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
            target_link_libraries(gpuLent${LENT}Test PRIVATE zstdstaticCPPZARR standinRule${LENT} cppZarr_shared OpenMP::OpenMP_CXX Threads::Threads ${CMAKE_DL_LIBS})
        endforeach()
        add_test(NAME gpulent COMMAND ${ROUNDS_ENV} $<TARGET_FILE:gpuLentTest> ${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME gpulent_parts COMMAND ${ROUNDS_ENV} CPPZARR_GPU_PART_MB=4 CPPZARR_GPU_PART_MAX_MB=4 $<TARGET_FILE:gpuLentTest> --parts ${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME gpulent_other COMMAND ${ROUNDS_ENV} CPPZARR_NVCOMP_LIBRARY=$<TARGET_FILE:standinRuleOther> $<TARGET_FILE:gpuLentOtherTest> --blocks ${CMAKE_CURRENT_BINARY_DIR})
        add_test(NAME gpulent_other_parts COMMAND ${ROUNDS_ENV} CPPZARR_NVCOMP_LIBRARY=$<TARGET_FILE:standinRuleOther> CPPZARR_GPU_PART_MB=4 CPPZARR_GPU_PART_MAX_MB=4
                 $<TARGET_FILE:gpuLentOtherTest> --parts --blocks ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(gpulent gpulent_parts gpulent_other gpulent_other_parts PROPERTIES RUN_SERIAL ON TIMEOUT 2400)
        # (nvCOMP's work memory by its version and build)
        add_test(NAME gpuslots_builds COMMAND gpuSlotTest --builds $<TARGET_FILE:standinCuda> $<TARGET_FILE:standinOther> $<TARGET_FILE:standinNoBuild>
                 ${CMAKE_CURRENT_BINARY_DIR})
        # And the chunks nvCOMP fails on, decompressed on the CPU instead (tests/gpuagain.cpp; the stand-in's kernels and
        # zstd are real there, so the values are checked)
        add_executable(gpuAgainTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuagain.cpp)
        set_target_properties(gpuAgainTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuAgainTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(gpuAgainTest PRIVATE zstdstaticCPPZARR cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuAgainTest standinCuda)
        add_test(NAME gpuagain COMMAND gpuAgainTest $<TARGET_FILE:standinCuda> ${CMAKE_CURRENT_BINARY_DIR})
        # (what turns CPPZARR_GPU_PROFILE on)
        add_test(NAME gpuslots_profile COMMAND gpuSlotTest --profile $<TARGET_FILE:standinCuda> ${CMAKE_CURRENT_BINARY_DIR})
        # GPU writes without the GPU memory for their smallest part, which go through host memory (the same driver)
        add_executable(gpuShortTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpushort.cpp)
        set_target_properties(gpuShortTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuShortTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(gpuShortTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuShortTest standinCuda)
        add_test(NAME gpuslots_short COMMAND gpuShortTest $<TARGET_FILE:standinCuda> ${CMAKE_CURRENT_BINARY_DIR}/gpushort)
    endif()
    # GPU reads and writes beside CUDA graph captures, in a process of their own (tests/gputest.cpp's captureChecks;
    # skipped without an NVIDIA GPU and driver)
    add_test(NAME gpucapture COMMAND gpuTest --capture ${CMAKE_CURRENT_BINARY_DIR})
    # GPU reads and writes given GPU memory lent for their buffers (GpuZarrScratch: tests/gpulendtest.cpp; skipped without
    # an NVIDIA GPU and driver): the values, what they needed and used, the device's free memory, the slots' buffers left
    # as they were, blocks refused, a timeout, and warm lent calls making no allocation, free or free-memory call of the
    # driver (counted by the test's own ioctl, which the executable exports, as cpp-tiff's tests/gpuwarm.cpp counts them)
    add_executable(gpuLendTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulendtest.cpp)
    set_target_properties(gpuLendTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
    target_include_directories(gpuLendTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    target_link_libraries(gpuLendTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
    add_test(NAME gpulend COMMAND gpuLendTest ${CMAKE_CURRENT_BINARY_DIR})
    # Work set aside after a timeout holds up its own CUDA context only: reads and writes in a second context of the GPU
    # and on a second GPU beside it; and GPU allocations refused while the free figure says yes end in bounded tries
    # (tests/gpulosttest.cpp, tests/gpurefuse.h; Linux, skipped without an NVIDIA GPU and driver)
    if(UNIX AND NOT APPLE)
        add_executable(gpuLostTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulosttest.cpp)
        set_target_properties(gpuLostTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuLostTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(gpuLostTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_test(NAME gpulost COMMAND gpuLostTest ${CMAKE_CURRENT_BINARY_DIR})
    endif()
    # GPU writes against CPU writes (skipped without an NVIDIA GPU and driver; with CPPZARR_NVCOMP=0, without nvCOMP)
    add_executable(gpuWriteTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuwritetest.cpp)
    set_target_properties(gpuWriteTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuWriteTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
    target_compile_definitions(gpuWriteTest PRIVATE CPPZARR_TEST_ARRAYS="${CMAKE_CURRENT_SOURCE_DIR}/tests/test_arrays")
    target_link_libraries(gpuWriteTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX)
    add_test(NAME gpuwrite COMMAND gpuWriteTest ${CMAKE_CURRENT_BINARY_DIR})
    # How GPU reads and writes find nvCOMP, and what they do without it (tests/nvcompload.cpp; Linux, each case a
    # process): a candidate of a version cpp-zarr refuses, or without the functions it calls (a library that calls
    # itself nvCOMP 4.2.0, 7.0.0 or 6.1.0 and has nothing else, tests/fakenvcomp.cpp), is closed and the next one
    # tried; nvCOMP is loaded by the first read or write that needs it, and not before; without it the first read of
    # its codecs says so once, and with CPPZARR_GPU_STRICT fails instead; an nvCOMP that does not run on the GPU (a
    # CUDA 13 build on a Volta one) is not used there (device, with the nvCOMP CPPZARR_NVCOMP_LIBRARY gives); in a
    # child made by fork() after the parent
    # started CUDA the GPU functions say why they cannot run. Skipped without a GPU, but the last (forkfailed).
    if(UNIX AND NOT APPLE)
        add_library(fakeNvcomp SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakenvcomp.cpp)
        add_executable(nvcompLoadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcompload.cpp)
        set_target_properties(nvcompLoadTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(nvcompLoadTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        find_package(Threads REQUIRED)
        target_link_libraries(nvcompLoadTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX Threads::Threads)
        add_dependencies(nvcompLoadTest fakeNvcomp)
        foreach(m refused refused7 nofunctions fallback off lazy note strict strictwith race racewith device forkchild forkfailed)
            add_test(NAME nvcomp_${m} COMMAND nvcompLoadTest ${m} $<TARGET_FILE:fakeNvcomp> ${CMAKE_CURRENT_BINARY_DIR})
        endforeach()
    endif()
    # Windows: the library's files are not inherited by child processes, moves and removes wait for
    # another program's handle, and blosc's threads leave no handle open (tests/winhandles.cpp)
    if(WIN32)
        add_executable(winHandlesTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/winhandles.cpp)
        set_target_properties(winHandlesTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(winHandlesTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(winHandlesTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX)
        add_test(NAME winhandles COMMAND winHandlesTest ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(winhandles PROPERTIES TIMEOUT 300)
        # arrays named by an extended-length path (\\?\C:\..., tests/winextended.cpp)
        add_executable(winExtendedTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/winextended.cpp)
        set_target_properties(winExtendedTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(winExtendedTest PRIVATE ${SRC_DIR} ${nlohmann_json_SOURCE_DIR}/include)
        target_link_libraries(winExtendedTest PRIVATE cppZarr_shared OpenMP::OpenMP_CXX)
        add_test(NAME winextended COMMAND winExtendedTest ${CMAKE_CURRENT_BINARY_DIR})
    endif()
endif()
