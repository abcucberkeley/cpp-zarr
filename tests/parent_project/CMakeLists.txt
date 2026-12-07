# A project that builds cpp-zarr inside its own build and has a zlib and a zstd of its own, and options of
# its own under the names c-blosc's and c-blosc2's have: the check that cpp-zarr leaves such a project's
# zlib, zstd and options alone and takes none of them. The project here fetches stock zlib 1.4 first,
# static only (the target zlibstatic; a target named zlib is added too, the name zlib 1.3.1 always took and
# zlib 1.4 takes when built shared), keeps ZLIB_INCLUDE_DIR, ZLIB_LIBRARY and PREFER_EXTERNAL_ZLIB in its
# cache for its other dependencies, has the variables a find_package(ZLIB) leaves, and answers every later
# find_package(ZLIB) with its own zlib (OVERRIDE_FIND_PACKAGE, CMake 3.24 and later). Its cache also holds
# PREFER_EXTERNAL_LZ4 on, which made both blosc projects look for an LZ4 of the machine through cpp-zarr
# 1.8.2, and it has the variables a find_package(LZ4) leaves (LZ4_FOUND, with an LZ4 that is not there), which
# made both take that LZ4. Its directory gives every target under it its zlib's folders
# (include_directories), and it has variables LIBS and BLOSC_INCLUDE_DIRS holding its zlib, names the blosc
# projects add to without setting first. Then it adds cpp-zarr and links a program with both.
#
# Its zstd is zstd 1.5.7 (cpp-zarr's own is 1.6.0), fetched under FetchContent's name zstd and built by
# zstd's own CMake project (the target libzstd_static), with the targets a find_package(zstd) of an installed
# zstd gives (zstd::libzstd, which c-blosc2 links wherever it is there, and zstd::libzstd_static), the
# variables such a call leaves, ZSTD_INCLUDE_DIR and ZSTD_LIBRARY in its cache, a zstd package of its own in
# ZSTD_DIR and zstd_DIR (which counts how often it is read), and PREFER_EXTERNAL_ZSTD and DEACTIVATE_ZSTD
# on in its cache. And its cache holds options of its own named BUILD_SHARED, BUILD_STATIC, BUILD_TESTS,
# BUILD_BENCHMARKS, BUILD_FUZZERS and BUILD_EXAMPLES, each the other way than cpp-zarr builds c-blosc and
# c-blosc2. (Through 1.8.3 cpp-zarr overwrote all of these in the cache, asked find_package for a zstd, and
# took the project's zstd sources for its own where the project had fetched them first.)
#
#   cmake -S tests/parent_project -B build-parent
#   cmake --build build-parent --parallel 4
#   ctest --test-dir build-parent --output-on-failure
#
# With -DPARENT_CPPZARR_FIRST=ON cpp-zarr is added before the project's zlib and zstd: they must then be
# fetched and built as the project's own all the same.
#
# (With CMake 3.24 and later every find_package call is recorded, by provider.cmake: with an earlier CMake
# the check that cpp-zarr asks for no zlib is left out, and so is OVERRIDE_FIND_PACKAGE.)
#
# Configuring stops if cpp-zarr, or a project it adds, makes a target under a name of zlib's or zstd's (CMake
# itself stops at a second zlib, zlibstatic or libzstd_static), changes, adds or removes a cache entry named
# after zlib or zstd (but FetchContent's own two for cpp-zarr's download, which carry cpp-zarr's name) or one
# of the six BUILD_ options, calls find_package for a zlib or a zstd or reads the project's zstd package, or
# changes PREFER_EXTERNAL_LZ4 or calls find_package for an LZ4; if cpp-zarr builds more of c-blosc and
# c-blosc2 than their static libraries; or if the project's zstd is not its own 1.5.7. The tests then
# check, in what was built, that zlib-ng's and zstd's code are in cpp-zarr's own archives and in neither
# blosc archive, that libcppZarr holds one zlib, zlib-ng 2.0.7, and exports none of it
# (.github/scripts/check_zlib.py), and one zstd, 1.6.0 (check_zstd.py), and that a program linked with the
# project's zlib and zstd and with libcppZarr calls zlib 1.4 and zstd 1.5.7 itself while cpp-zarr writes and
# reads gzip, blosc zlib, blosc zstd and zstd arrays.
# And the zlib check is checked itself: it must find the project's own zlib in the project's program, which
# holds it, and in a copy of that program without a symbol table (check_sees_zlib.cmake).
cmake_minimum_required(VERSION 3.18)
if(NOT CMAKE_VERSION VERSION_LESS 3.24)
    list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/provider.cmake")
endif()
project(parent_project LANGUAGES C CXX)

include(FetchContent)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF)
set(PARENT_CPPZARR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../.." CACHE PATH "cpp-zarr's source folder")
option(PARENT_CPPZARR_FIRST "Add cpp-zarr before the project's own zlib and zstd" OFF)

# ---- The project's own options, under names that c-blosc and c-blosc2 have too -------
set(BUILD_SHARED ON CACHE BOOL "the project's own: its libraries are shared ones" FORCE)
set(BUILD_STATIC OFF CACHE BOOL "the project's own: no static libraries" FORCE)
set(BUILD_TESTS ON CACHE BOOL "the project's own tests" FORCE)
set(BUILD_BENCHMARKS ON CACHE BOOL "the project's own benchmarks" FORCE)
set(BUILD_FUZZERS ON CACHE BOOL "the project's own fuzzers" FORCE)
set(BUILD_EXAMPLES ON CACHE BOOL "the project's own examples" FORCE)
set(PREFER_EXTERNAL_ZLIB ON CACHE BOOL "" FORCE)
set(PREFER_EXTERNAL_LZ4 ON CACHE BOOL "" FORCE)
set(PREFER_EXTERNAL_ZSTD ON CACHE BOOL "" FORCE)
set(DEACTIVATE_ZSTD ON CACHE BOOL "" FORCE)

# ---- The project's own zlib and zstd (a macro: before cpp-zarr, or after it) ------------
macro(parent_own_libraries)
set(ZLIB_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZLIB_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(ZLIB_INSTALL OFF CACHE BOOL "" FORCE)
set(parentOverride "")
if(NOT CMAKE_VERSION VERSION_LESS 3.24)
    set(parentOverride OVERRIDE_FIND_PACKAGE)
endif()
FetchContent_Declare(zlib
    URL      https://github.com/madler/zlib/releases/download/v1.4/zlib-1.4.tar.gz
             https://zlib.net/fossils/zlib-1.4.tar.gz
    URL_HASH SHA256=02dd159783677a749c04adbdd02b55b8a2bcc7e054f51b76b549199a916ad584
    ${parentOverride})
FetchContent_MakeAvailable(zlib)
if(WIN32)
    # (the archive's name as zlib 1.3.1 gave it with MinGW: libzlibstatic.a; zlib 1.4's own is libzs.a)
    set_target_properties(zlibstatic PROPERTIES ARCHIVE_OUTPUT_NAME zlibstatic)
endif()
if(NOT TARGET zlib)
    add_library(zlib INTERFACE)
    target_link_libraries(zlib INTERFACE zlibstatic)
endif()
set(ZLIB_INCLUDE_DIR "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}" CACHE STRING "" FORCE)
if(WIN32)
    set(ZLIB_LIBRARY "${zlib_BINARY_DIR}/libzlibstatic.a" CACHE STRING "" FORCE)
else()
    set(ZLIB_LIBRARY "${zlib_BINARY_DIR}/libz.a" CACHE STRING "" FORCE)
endif()
set(ZLIB_FOUND TRUE)
set(ZLIB_INCLUDE_DIRS "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}")
set(ZLIB_LIBRARIES zlibstatic)
set(ZLIB_VERSION_STRING 1.4)
set(LZ4_FOUND TRUE)
set(LZ4_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/no_lz4/include")
set(LZ4_INCLUDE_DIRS "${LZ4_INCLUDE_DIR}")
set(LZ4_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/no_lz4/liblz4.a")
# zstd 1.5.7, by zstd's own CMake project: the static library alone
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_STATIC ON CACHE BOOL "" FORCE)
FetchContent_Declare(zstd
    URL      https://github.com/meta/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz
             https://sources.buildroot.net/zstd/zstd-1.5.7.tar.gz
    URL_HASH SHA256=eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3
    SOURCE_SUBDIR build/cmake)
FetchContent_MakeAvailable(zstd)
if(NOT TARGET libzstd_static)
    message(FATAL_ERROR "the project's zstd was not added: FetchContent's zstd is ${zstd_SOURCE_DIR}, and zstd's own "
                        "CMake project made no target libzstd_static (cpp-zarr through 1.8.3, added first, fetched its "
                        "zstd under the same name)")
endif()
file(STRINGS "${zstd_SOURCE_DIR}/lib/zstd.h" parentZstdVersion REGEX "^#define ZSTD_VERSION_(MAJOR|MINOR|RELEASE) +[0-9]+")
string(REGEX REPLACE "[^0-9;]+" "" parentZstdVersion "${parentZstdVersion}")
string(REPLACE ";" "." parentZstdVersion "${parentZstdVersion}")
get_target_property(parentZstdFolder libzstd_static SOURCE_DIR)
if(NOT parentZstdVersion STREQUAL "1.5.7" OR NOT "${parentZstdFolder}" STREQUAL "${zstd_SOURCE_DIR}/build/cmake/lib")
    message(FATAL_ERROR "the project's zstd is not its own 1.5.7: ${zstd_SOURCE_DIR} holds ${parentZstdVersion}, and "
                        "libzstd_static is of ${parentZstdFolder}")
endif()
# (what a find_package(zstd) of an installed zstd gives: the targets, the variables, and the package's folder)
add_library(zstd::libzstd_static ALIAS libzstd_static)
add_library(zstd::libzstd ALIAS libzstd)
set(zstd_FOUND TRUE)
set(ZSTD_FOUND TRUE)
set(ZSTD_INCLUDE_DIRS "${zstd_SOURCE_DIR}/lib")
set(ZSTD_LIBRARIES libzstd_static)
set(ZSTD_INCLUDE_DIR "${zstd_SOURCE_DIR}/lib" CACHE STRING "" FORCE)
set(ZSTD_LIBRARY "${zstd_BINARY_DIR}/lib/libzstd.a" CACHE STRING "" FORCE)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/parent_zstd_package/zstdConfig.cmake"
    "set_property(GLOBAL APPEND PROPERTY PARENT_ZSTD_PACKAGE_READ \"\${CMAKE_CURRENT_SOURCE_DIR}\")\n")
set(ZSTD_DIR "${CMAKE_CURRENT_BINARY_DIR}/parent_zstd_package" CACHE PATH "" FORCE)
set(zstd_DIR "${CMAKE_CURRENT_BINARY_DIR}/parent_zstd_package" CACHE PATH "" FORCE)
# Its zlib's and zstd's folders for every target under its directory, as after a find_package of each, and
# two variables of common names holding its zlib
include_directories(${ZLIB_INCLUDE_DIRS} ${ZSTD_INCLUDE_DIRS})
set(LIBS ${ZLIB_LIBRARIES})
set(BLOSC_INCLUDE_DIRS ${ZLIB_INCLUDE_DIRS})
endmacro()
function(parent_own_libraries_kept)
    if(NOT ZLIB_FOUND OR NOT "${ZLIB_LIBRARIES}" STREQUAL "zlibstatic" OR NOT "${ZLIB_VERSION_STRING}" STREQUAL "1.4"
       OR NOT "${ZLIB_INCLUDE_DIRS}" STREQUAL "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}"
       OR NOT LZ4_FOUND OR NOT "${LZ4_LIBRARY}" STREQUAL "${CMAKE_CURRENT_BINARY_DIR}/no_lz4/liblz4.a"
       OR NOT "${LIBS}" STREQUAL "zlibstatic" OR NOT "${BLOSC_INCLUDE_DIRS}" STREQUAL "${ZLIB_INCLUDE_DIRS}")
        message(FATAL_ERROR "cpp-zarr changed the project's zlib or LZ4 variables, or LIBS or BLOSC_INCLUDE_DIRS")
    endif()
    if(NOT zstd_FOUND OR NOT ZSTD_FOUND OR NOT "${ZSTD_LIBRARIES}" STREQUAL "libzstd_static"
       OR NOT "${ZSTD_INCLUDE_DIRS}" STREQUAL "${zstd_SOURCE_DIR}/lib"
       OR NOT "${ZSTD_INCLUDE_DIR}" STREQUAL "${zstd_SOURCE_DIR}/lib" OR NOT "${ZSTD_LIBRARY}" STREQUAL "${zstd_BINARY_DIR}/lib/libzstd.a")
        message(FATAL_ERROR "cpp-zarr changed the project's zstd variables")
    endif()
endfunction()

# What is there before cpp-zarr: the cache entries named after zlib or zstd (cpp-zarr's own aside: the two
# FetchContent makes for each download, which carry its name), the six BUILD_ options and
# PREFER_EXTERNAL_LZ4, and the find_package calls so far
function(parent_cache out)
    get_cmake_property(names CACHE_VARIABLES)
    set(entries "")
    foreach(name IN LISTS names)
        string(TOLOWER "${name}" lower)
        if((lower MATCHES "zlib|zstd" AND NOT lower MATCHES "cppzarr") OR name STREQUAL "PREFER_EXTERNAL_LZ4"
           OR name MATCHES "^BUILD_(SHARED|STATIC|TESTS|BENCHMARKS|FUZZERS|EXAMPLES)$")
            get_property(type CACHE "${name}" PROPERTY TYPE)
            string(REPLACE ";" "|" value "$CACHE{${name}}")
            list(APPEND entries "${name}:${type}=${value}")
        endif()
    endforeach()
    list(SORT entries)
    set(${out} "${entries}" PARENT_SCOPE)
endfunction()
if(NOT PARENT_CPPZARR_FIRST)
    parent_own_libraries()
endif()
parent_cache(parentCacheBefore)
get_property(parentCallsBefore GLOBAL PROPERTY PARENT_FIND_PACKAGE_CALLS)
list(LENGTH parentCallsBefore parentCallsBeforeCount)

# ---- cpp-zarr, as a dependency of the project -----------------------------------
FetchContent_Declare(cppzarr SOURCE_DIR "${PARENT_CPPZARR_DIR}")
FetchContent_MakeAvailable(cppzarr)

# ---- What cpp-zarr left of the project's zlib, zstd and options ------------------------
parent_cache(parentCacheAfter)
if(NOT "${parentCacheAfter}" STREQUAL "${parentCacheBefore}")
    set(changed "")
    foreach(entry IN LISTS parentCacheBefore parentCacheAfter)
        if(NOT entry IN_LIST parentCacheBefore OR NOT entry IN_LIST parentCacheAfter)
            string(APPEND changed "\n  ${entry}")
        endif()
    endforeach()
    message(FATAL_ERROR "cpp-zarr changed the cache entries named after zlib or zstd, the BUILD_ options or "
                        "PREFER_EXTERNAL_LZ4 (before, then after):${changed}")
endif()
get_property(parentZstdPackageRead GLOBAL PROPERTY PARENT_ZSTD_PACKAGE_READ)
if(parentZstdPackageRead)
    message(FATAL_ERROR "cpp-zarr, or a project it adds, read the project's zstd package (find_package from ${parentZstdPackageRead})")
endif()
if(PARENT_CPPZARR_FIRST)
    parent_own_libraries()
endif()
parent_own_libraries_kept()
# (its targets: none under a name of zlib's or zstd's, its own zlib and zstd static libraries of other names,
# no zlib or zstd source compiled into a blosc library or into libcppZarr itself, and of c-blosc and c-blosc2
# their static libraries alone: no shared library, no program)
function(parent_targets_under folder out)
    get_property(targets DIRECTORY "${folder}" PROPERTY BUILDSYSTEM_TARGETS)
    get_property(subfolders DIRECTORY "${folder}" PROPERTY SUBDIRECTORIES)
    foreach(subfolder IN LISTS subfolders)
        parent_targets_under("${subfolder}" more)
        list(APPEND targets ${more})
    endforeach()
    set(${out} "${targets}" PARENT_SCOPE)
endfunction()
parent_targets_under("${cppzarr_SOURCE_DIR}" parentCppzarrTargets)
foreach(target IN LISTS parentCppzarrTargets)
    string(TOLOWER "${target}" lower)
    if(lower MATCHES "^(lib)?(z|zlib|z-?ng|zlib-?ng|zstd)[-_]?(static|shared)?$")
        message(FATAL_ERROR "cpp-zarr's build has a target named ${target}")
    endif()
    get_target_property(type ${target} TYPE)
    if(NOT type STREQUAL "INTERFACE_LIBRARY" AND NOT type STREQUAL "UTILITY")
        # (by the sources' file names: their paths may hold "zlib" or "zstd" anywhere)
        get_target_property(sources ${target} SOURCES)
        foreach(source IN LISTS sources)
            get_filename_component(sourceName "${source}" NAME)
            string(TOLOWER "${sourceName}" sourceName)
            if(NOT target STREQUAL "zlibngstaticCPPZARR" AND sourceName MATCHES "zlib|deflate|inflate")
                message(FATAL_ERROR "cpp-zarr's target ${target} compiles a zlib source: ${source}")
            endif()
            if(NOT target STREQUAL "zstdstaticCPPZARR" AND sourceName MATCHES "^zstd|^huf_|^fse_")
                message(FATAL_ERROR "cpp-zarr's target ${target} compiles a zstd source: ${source}")
            endif()
        endforeach()
    endif()
    if(type MATCHES "^(SHARED_LIBRARY|MODULE_LIBRARY|EXECUTABLE)$" AND NOT target STREQUAL "cppZarr_shared")
        message(FATAL_ERROR "cpp-zarr's build has the ${type} ${target}: of c-blosc and c-blosc2 it builds the static libraries alone")
    endif()
endforeach()
get_target_property(parentZstdFolderNow libzstd_static SOURCE_DIR)
get_target_property(parentCppzarrZstdType zstdstaticCPPZARR TYPE)
if(NOT "${parentZstdFolderNow}" STREQUAL "${zstd_SOURCE_DIR}/build/cmake/lib" OR NOT parentCppzarrZstdType STREQUAL "STATIC_LIBRARY"
   OR NOT "zstdstaticCPPZARR" IN_LIST parentCppzarrTargets)
    message(FATAL_ERROR "libzstd_static is not the project's zstd (${parentZstdFolderNow}), or cpp-zarr's zstd is not "
                        "its own static library (${parentCppzarrZstdType})")
endif()
get_target_property(parentZlibFolder zlibstatic SOURCE_DIR)
get_target_property(parentZlibngType zlibngstaticCPPZARR TYPE)
if(NOT "${parentZlibFolder}" STREQUAL "${zlib_SOURCE_DIR}" OR NOT parentZlibngType STREQUAL "STATIC_LIBRARY"
   OR NOT "zlibngstaticCPPZARR" IN_LIST parentCppzarrTargets)
    message(FATAL_ERROR "zlibstatic is not the project's zlib (${parentZlibFolder}), or cpp-zarr's zlib-ng is not "
                        "its own static library (${parentZlibngType})")
endif()
# (its find_package calls: none for a zlib, a zstd or an LZ4)
get_property(parentProvider GLOBAL PROPERTY PARENT_FIND_PACKAGE_PROVIDER)
get_property(parentCalls GLOBAL PROPERTY PARENT_FIND_PACKAGE_CALLS)
set(parentAsked "")
set(parentCallsOfCppzarr "")
set(parentIndex 0)
foreach(call IN LISTS parentCalls)
    string(TOLOWER "${call}" lower)
    if(NOT parentIndex LESS parentCallsBeforeCount)
        list(APPEND parentCallsOfCppzarr "${call}")
        if(lower MATCHES "^(zlib|zlib[-_]?ng|z|lz4|zstd)$")
            list(APPEND parentAsked "${call}")
        endif()
    endif()
    math(EXPR parentIndex "${parentIndex} + 1")
endforeach()
if(parentAsked)
    message(FATAL_ERROR "cpp-zarr, or a project it adds, called find_package for a zlib, a zstd or an LZ4: ${parentAsked} (its calls: ${parentCallsOfCppzarr})")
endif()
if(parentProvider)
    message(STATUS "parent_project: cpp-zarr's find_package calls asked for no zlib, no zstd and no LZ4 (${parentCallsOfCppzarr})")
else()
    message(STATUS "parent_project: find_package calls not recorded (CMake before 3.24)")
endif()
message(STATUS "parent_project: cpp-zarr left the project's zlib and zstd targets, cache entries and variables, its BUILD_ options and its PREFER_EXTERNAL_LZ4, as they were")

# ---- A program with both, and the checks of what is built ---------------------------
enable_testing()
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_executable(parentProgram main.cpp)
set_target_properties(parentProgram PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(parentProgram PRIVATE "${cppzarr_SOURCE_DIR}/src" "${nlohmann_json_SOURCE_DIR}/include")
# (libcppZarr before the project's zlib: were its zlib among its exports, the program's own zlib calls would
# go to it. The project's zstd before libcppZarr: on macOS and Windows libcppZarr exports its zstd's API, as
# it always has, and a program's zstd calls go to the first library on its link line that has them.)
target_link_libraries(parentProgram PRIVATE libzstd_static cppZarr_shared zlibstatic OpenMP::OpenMP_CXX)
add_test(NAME program COMMAND parentProgram "${CMAKE_CURRENT_BINARY_DIR}")
if(WIN32)
    # (the DLL beside the program that loads it; the compiler's runtime DLLs are found on the PATH, as
    # cpp-zarr's own tests find them)
    add_custom_command(TARGET parentProgram POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:cppZarr_shared>" "$<TARGET_FILE_DIR:parentProgram>")
endif()
add_test(NAME archives COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DZLIBNG=$<TARGET_FILE:zlibngstaticCPPZARR>"
    "-DOTHERS=$<TARGET_FILE:blosc2_static>|$<TARGET_FILE:blosc_static>|$<TARGET_FILE:zstdstaticCPPZARR>"
    "-DPARENT=$<TARGET_FILE:zlibstatic>" "-DZSTD=$<TARGET_FILE:zstdstaticCPPZARR>"
    "-DZSTD_OTHERS=$<TARGET_FILE:blosc2_static>|$<TARGET_FILE:blosc_static>|$<TARGET_FILE:zlibngstaticCPPZARR>"
    "-DPARENT_ZSTD=$<TARGET_FILE:libzstd_static>" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_archives.cmake")
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME one_zlib COMMAND "${Python3_EXECUTABLE}" "${cppzarr_SOURCE_DIR}/.github/scripts/check_zlib.py"
        --nm "${CMAKE_NM}" "$<TARGET_FILE:cppZarr_shared>")
    # (on macOS and Windows libcppZarr exports its zstd's API, as it always has: see cpp-zarr's CMakeLists.txt)
    set(parentZstdExports "")
    if(APPLE OR WIN32)
        set(parentZstdExports --allow-exports)
    endif()
    add_test(NAME one_zstd COMMAND "${Python3_EXECUTABLE}" "${cppzarr_SOURCE_DIR}/.github/scripts/check_zstd.py"
        --nm "${CMAKE_NM}" ${parentZstdExports} "$<TARGET_FILE:cppZarr_shared>")
    # (and the zlib check itself: it finds the project's zlib 1.4 in the project's own program, and in a copy
    # of it without a symbol table)
    add_test(NAME check_sees_zlib COMMAND "${CMAKE_COMMAND}" "-DPYTHON=${Python3_EXECUTABLE}"
        "-DCHECK=${cppzarr_SOURCE_DIR}/.github/scripts/check_zlib.py" "-DNM=${CMAKE_NM}" "-DSTRIP=${CMAKE_STRIP}"
        "-DPROGRAM=$<TARGET_FILE:parentProgram>" "-DLIBRARY=$<TARGET_FILE:cppZarr_shared>"
        "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/check_sees_zlib" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_sees_zlib.cmake")
endif()
