# For tests/parent_project (CMake 3.24 and later; its CMakeLists.txt names this file in
# CMAKE_PROJECT_TOP_LEVEL_INCLUDES): a dependency provider that records the name of every package
# find_package is called for, in the order of the calls, and answers none itself (the call then goes on as
# it would have).
set_property(GLOBAL PROPERTY PARENT_FIND_PACKAGE_PROVIDER TRUE)
macro(parent_record_find_package method name)
    set_property(GLOBAL APPEND PROPERTY PARENT_FIND_PACKAGE_CALLS "${name}")
endmacro()
cmake_language(SET_DEPENDENCY_PROVIDER parent_record_find_package SUPPORTED_METHODS FIND_PACKAGE)
