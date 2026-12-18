#!/bin/bash
# Runs the Python tests on more Pythons (Linux), as CI's Python tests step does for its own: for each Python given,
# installs numpy, pybind11 and ml_dtypes for it, compiles the module against the library in install/ (built once,
# beforehand) with python/setup.py's -ffile-prefix-map flags and the Linux step's link flags, checks that the module
# names none of those folders, checks that this Python imports that module from python/, then runs
# python/tests/test_python.py with it. Each module is named with its own Python's EXT_SUFFIX
# (cppzarr.cpython-315t-x86_64-linux-gnu.so and the like), which no other Python imports, so that the builds for
# several Pythons sit side by side in python/cppzarr. Run from the checkout's top folder.
# usage: python_tests_more.sh <python> [<python> ...]
set -euo pipefail
[ "$#" -gt 0 ] || { echo "usage: $0 <python> [<python> ...]"; exit 2; }
for PY in "$@"; do
    echo "::group::$("$PY" -VV)"
    "$PY" -m pip install numpy pybind11 ml_dtypes
    EXT=$("$PY" -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
    MAPS=()
    while IFS= read -r f; do
        MAPS+=("$f")
    done < <("$PY" .github/scripts/module_prefix_maps.py python/setup.py)
    "${CXX:-g++}" -O2 -std=c++17 -shared python/cppzarr.cpp -o "python/cppzarr/cppzarr$EXT" \
        -Iinstall/include -Linstall/lib -lcppZarr -fPIC $("$PY" -m pybind11 --includes) \
        -Wl,-rpath,"$PWD/install/lib" -static-libstdc++ -Wl,--exclude-libs,ALL "${MAPS[@]}"
    PYTHON="$PY" bash .github/scripts/check_module_paths.sh python/setup.py "python/cppzarr/cppzarr$EXT"
    PYTHONPATH=python "$PY" -c "
import os, sys, sysconfig, cppzarr.cppzarr as m
want = os.path.abspath('python/cppzarr/cppzarr' + sysconfig.get_config_var('EXT_SUFFIX'))
print(sys.version, 'imports', m.__file__, 'GIL', getattr(sys, '_is_gil_enabled', lambda: True)())
assert os.path.abspath(m.__file__) == want, (m.__file__, want)
"
    PYTHONPATH=python "$PY" python/tests/test_python.py
    echo "::endgroup::"
done
