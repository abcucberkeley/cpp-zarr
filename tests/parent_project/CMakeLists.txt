# A project that builds cpp-zarr inside its own build and has a zlib of its own: the check that cpp-zarr
# leaves such a project's zlib alone and takes none of it. The project here fetches stock zlib 1.4 first,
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
#   cmake -S tests/parent_project -B build-parent
#   cmake --build build-parent --parallel 4
#   ctest --test-dir build-parent --output-on-failure
#
# (With CMake 3.24 and later every find_package call is recorded, by provider.cmake: with an earlier CMake
# the check that cpp-zarr asks for no zlib is left out, and so is OVERRIDE_FIND_PACKAGE.)
#
# Configuring stops if cpp-zarr, or a project it adds, makes a target under a name of zlib's (CMake itself
# stops at a second zlib or zlibstatic), changes, adds or removes a cache entry named after zlib, or calls
# find_package for a zlib, or changes PREFER_EXTERNAL_LZ4 or calls find_package for an LZ4. The tests then
# check, in what was built, that zlib-ng's code is in cpp-zarr's own archive and in neither blosc archive,
# that libcppZarr holds one zlib, zlib-ng 2.0.7, and exports none of it (.github/scripts/check_zlib.py),
# and that a program linked with the project's zlib and with libcppZarr calls zlib 1.4 itself while
# cpp-zarr writes and reads a gzip array.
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

# ---- The project's own zlib ---------------------------------------------------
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
set(PREFER_EXTERNAL_ZLIB ON CACHE BOOL "" FORCE)
set(PREFER_EXTERNAL_LZ4 ON CACHE BOOL "" FORCE)
set(ZLIB_FOUND TRUE)
set(ZLIB_INCLUDE_DIRS "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}")
set(ZLIB_LIBRARIES zlibstatic)
set(ZLIB_VERSION_STRING 1.4)
set(LZ4_FOUND TRUE)
set(LZ4_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/no_lz4/include")
set(LZ4_INCLUDE_DIRS "${LZ4_INCLUDE_DIR}")
set(LZ4_LIBRARY "${CMAKE_CURRENT_BINARY_DIR}/no_lz4/liblz4.a")

# What is there before cpp-zarr: the cache entries named after zlib and PREFER_EXTERNAL_LZ4, and the
# find_package calls so far
function(parent_zlib_cache out)
    get_cmake_property(names CACHE_VARIABLES)
    set(entries "")
    foreach(name IN LISTS names)
        string(TOLOWER "${name}" lower)
        if(lower MATCHES "zlib" OR name STREQUAL "PREFER_EXTERNAL_LZ4")
            get_property(type CACHE "${name}" PROPERTY TYPE)
            string(REPLACE ";" "|" value "$CACHE{${name}}")
            list(APPEND entries "${name}:${type}=${value}")
        endif()
    endforeach()
    list(SORT entries)
    set(${out} "${entries}" PARENT_SCOPE)
endfunction()
parent_zlib_cache(parentCacheBefore)
get_property(parentCallsBefore GLOBAL PROPERTY PARENT_FIND_PACKAGE_CALLS)
list(LENGTH parentCallsBefore parentCallsBeforeCount)

# Its zlib's folders for every target under its directory, as after a find_package(ZLIB), and two variables of
# common names holding its zlib
include_directories(${ZLIB_INCLUDE_DIRS})
set(LIBS ${ZLIB_LIBRARIES})
set(BLOSC_INCLUDE_DIRS ${ZLIB_INCLUDE_DIRS})

# ---- cpp-zarr, as a dependency of the project -----------------------------------
FetchContent_Declare(cppzarr SOURCE_DIR "${PARENT_CPPZARR_DIR}")
FetchContent_MakeAvailable(cppzarr)

# ---- What cpp-zarr left of the project's zlib -------------------------------------
parent_zlib_cache(parentCacheAfter)
if(NOT "${parentCacheAfter}" STREQUAL "${parentCacheBefore}")
    set(changed "")
    foreach(entry IN LISTS parentCacheBefore parentCacheAfter)
        if(NOT entry IN_LIST parentCacheBefore OR NOT entry IN_LIST parentCacheAfter)
            string(APPEND changed "\n  ${entry}")
        endif()
    endforeach()
    message(FATAL_ERROR "cpp-zarr changed the cache entries named after zlib, or PREFER_EXTERNAL_LZ4 (before, then after):${changed}")
endif()
if(NOT ZLIB_FOUND OR NOT "${ZLIB_LIBRARIES}" STREQUAL "zlibstatic" OR NOT "${ZLIB_VERSION_STRING}" STREQUAL "1.4"
   OR NOT "${ZLIB_INCLUDE_DIRS}" STREQUAL "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}"
   OR NOT LZ4_FOUND OR NOT "${LZ4_LIBRARY}" STREQUAL "${CMAKE_CURRENT_BINARY_DIR}/no_lz4/liblz4.a"
   OR NOT "${LIBS}" STREQUAL "zlibstatic" OR NOT "${BLOSC_INCLUDE_DIRS}" STREQUAL "${ZLIB_INCLUDE_DIRS}")
    message(FATAL_ERROR "cpp-zarr changed the project's zlib or LZ4 variables, or LIBS or BLOSC_INCLUDE_DIRS")
endif()
# (its targets: none under a name of zlib's, its own zlib a static library of another name, and no zlib
# source compiled into a blosc library or into libcppZarr itself)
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
    if(lower MATCHES "^(lib)?(z|zlib|z-?ng|zlib-?ng)[-_]?(static|shared)?$")
        message(FATAL_ERROR "cpp-zarr's build has a target named ${target}")
    endif()
    get_target_property(type ${target} TYPE)
    if(NOT target STREQUAL "zlibngstaticCPPZARR" AND NOT type STREQUAL "INTERFACE_LIBRARY")
        # (by the sources' file names: their paths may hold "zlib" anywhere)
        get_target_property(sources ${target} SOURCES)
        foreach(source IN LISTS sources)
            get_filename_component(sourceName "${source}" NAME)
            string(TOLOWER "${sourceName}" sourceName)
            if(sourceName MATCHES "zlib|deflate|inflate")
                message(FATAL_ERROR "cpp-zarr's target ${target} compiles a zlib source: ${source}")
            endif()
        endforeach()
    endif()
endforeach()
get_target_property(parentZlibFolder zlibstatic SOURCE_DIR)
get_target_property(parentZlibngType zlibngstaticCPPZARR TYPE)
if(NOT "${parentZlibFolder}" STREQUAL "${zlib_SOURCE_DIR}" OR NOT parentZlibngType STREQUAL "STATIC_LIBRARY"
   OR NOT "zlibngstaticCPPZARR" IN_LIST parentCppzarrTargets)
    message(FATAL_ERROR "zlibstatic is not the project's zlib (${parentZlibFolder}), or cpp-zarr's zlib-ng is not "
                        "its own static library (${parentZlibngType})")
endif()
# (its find_package calls: none for a zlib or an LZ4)
get_property(parentProvider GLOBAL PROPERTY PARENT_FIND_PACKAGE_PROVIDER)
get_property(parentCalls GLOBAL PROPERTY PARENT_FIND_PACKAGE_CALLS)
set(parentAsked "")
set(parentCallsOfCppzarr "")
set(parentIndex 0)
foreach(call IN LISTS parentCalls)
    string(TOLOWER "${call}" lower)
    if(NOT parentIndex LESS parentCallsBeforeCount)
        list(APPEND parentCallsOfCppzarr "${call}")
        if(lower MATCHES "^(zlib|zlib[-_]?ng|z|lz4)$")
            list(APPEND parentAsked "${call}")
        endif()
    endif()
    math(EXPR parentIndex "${parentIndex} + 1")
endforeach()
if(parentAsked)
    message(FATAL_ERROR "cpp-zarr, or a project it adds, called find_package for a zlib or an LZ4: ${parentAsked} (its calls: ${parentCallsOfCppzarr})")
endif()
if(parentProvider)
    message(STATUS "parent_project: cpp-zarr's find_package calls asked for no zlib and no LZ4 (${parentCallsOfCppzarr})")
else()
    message(STATUS "parent_project: find_package calls not recorded (CMake before 3.24)")
endif()
message(STATUS "parent_project: cpp-zarr left the project's zlib targets, cache entries and variables, and its PREFER_EXTERNAL_LZ4, as they were")

# ---- A program with both, and the checks of what is built ---------------------------
enable_testing()
find_package(OpenMP REQUIRED COMPONENTS CXX)
add_executable(parentProgram main.cpp)
set_target_properties(parentProgram PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(parentProgram PRIVATE "${cppzarr_SOURCE_DIR}/src" "${nlohmann_json_SOURCE_DIR}/include")
# (libcppZarr first: were its zlib among its exports, the program's own zlib calls would go to it)
target_link_libraries(parentProgram PRIVATE cppZarr_shared zlibstatic OpenMP::OpenMP_CXX)
add_test(NAME program COMMAND parentProgram "${CMAKE_CURRENT_BINARY_DIR}")
if(WIN32)
    # (the DLL beside the program that loads it; the compiler's runtime DLLs are found on the PATH, as
    # cpp-zarr's own tests find them)
    add_custom_command(TARGET parentProgram POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "$<TARGET_FILE:cppZarr_shared>" "$<TARGET_FILE_DIR:parentProgram>")
endif()
add_test(NAME archives COMMAND "${CMAKE_COMMAND}" "-DNM=${CMAKE_NM}" "-DZLIBNG=$<TARGET_FILE:zlibngstaticCPPZARR>"
    "-DOTHERS=$<TARGET_FILE:blosc2_static>|$<TARGET_FILE:blosc_static>|$<TARGET_FILE:zstdstaticCPPZARR>"
    "-DPARENT=$<TARGET_FILE:zlibstatic>" -P "${CMAKE_CURRENT_SOURCE_DIR}/check_archives.cmake")
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
    add_test(NAME one_zlib COMMAND "${Python3_EXECUTABLE}" "${cppzarr_SOURCE_DIR}/.github/scripts/check_zlib.py"
        --nm "${CMAKE_NM}" "$<TARGET_FILE:cppZarr_shared>")
endif()
