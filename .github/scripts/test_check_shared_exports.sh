#!/bin/bash
# Tests check_shared_exports.sh: it passes for this tree's library against cpp-tiff's, finds the five names cpp-zarr
# 1.8.4's library shares with cpp-tiff 1.8.2's (also with a space in every path), and fails with an error (exit 2),
# never a pass, on input it cannot read: a file that is not a library, an archive type it does not unpack, an
# archive without a library, a missing file, and a library nm cannot read.
# usage: test_check_shared_exports.sh <this tree's library, or a wheel of it> <cpp-zarr 1.8.4 wheel> <cpp-tiff 1.8.2 wheel>
set -u -o pipefail
[ $# -eq 3 ] || { sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
check="$(cd "$(dirname "$0")" && pwd)/check_shared_exports.sh"
new=$1; old=$2; tiff=$3
tmp=$(mktemp -d "${TMPDIR:-/tmp}/test check shared.XXXXXX") || exit 2
trap 'rm -rf "$tmp"' EXIT
fails=0
expect() { # <exit code wanted> <what> <arguments...>
    local want=$1 what=$2; shift 2
    bash "$check" "$@" > "$tmp/out.txt" 2>&1
    local got=$?
    if [ "$got" = "$want" ]; then echo "ok    $what (exit $got)"
    else echo "FAIL  $what: exit $got, not $want"; sed 's/^/      /' "$tmp/out.txt" | head -20; fails=$((fails + 1)); fi
}
names='_Z11callThreadsv _Z11expandTildeRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE _Z12folderExistsRKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE _Z14mkdirRecursivePKc _Z14setCallThreadsi'
five() { # the five names, each listed, and no other name in common
    local n; for n in $names; do grep -q -- "^    $n " "$tmp/out.txt" || { echo "FAIL  $n not listed"; fails=$((fails + 1)); }; done
    grep -q ': 5 names in common' "$tmp/out.txt" || { echo "FAIL  not 5 names in common"; fails=$((fails + 1)); }
}
expect 0 "this tree's library against cpp-tiff's wheel" "$new" "$tiff"
expect 1 "1.8.4's wheel against cpp-tiff's wheel" "$old" "$tiff"; five
mkdir -p "$tmp/a b"
newcopy="$tmp/a b/new copy $(basename "$new")"
cp "$old" "$tmp/a b/old wheel.whl"; cp "$tiff" "$tmp/a b/tiff wheel.whl"; cp "$new" "$newcopy"
expect 1 "1.8.4's wheel against cpp-tiff's wheel, with spaces in the paths and in TMPDIR" \
       "$tmp/a b/old wheel.whl" "$tmp/a b/tiff wheel.whl"; five
TMPDIR="$tmp/a b" expect 1 "the same with TMPDIR holding a space" "$tmp/a b/old wheel.whl" "$tmp/a b/tiff wheel.whl"; five
expect 0 "this tree's library with spaces in its path" "$newcopy" "$tmp/a b/tiff wheel.whl"
python3 -I -c 'import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
n = [m for m in z.namelist() if "/libcppZarr" in m][0]
open(sys.argv[2], "wb").write(z.read(n))' "$old" "$tmp/libcppZarr184.so" || { echo "FAIL  cannot take 1.8.4's library from its wheel"; exit 1; }
(cd "$tmp" && tar -cJf old.tar.xz libcppZarr184.so && tar -cf old.tar libcppZarr184.so)
echo 'not a library' > "$tmp/libcppZarr.so"
head -c 64 "$tmp/libcppZarr184.so" > "$tmp/libcppZarr_cut.so"
python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1], "w").writestr("cppzarr/__init__.py", "")' "$tmp/empty.whl"
expect 1 "1.8.4's bare library against cpp-tiff's wheel" "$tmp/libcppZarr184.so" "$tiff"; five
expect 2 "a text file named like the library" "$tmp/libcppZarr.so" "$tiff"
expect 2 "a library cut to its first 64 bytes (nm cannot read it)" "$tmp/libcppZarr_cut.so" "$tiff"
expect 2 "a .tar.xz (not unpacked)" "$tmp/old.tar.xz" "$tiff"
expect 2 "a .tar (not unpacked)" "$tmp/old.tar" "$tiff"
expect 2 "a wheel without a library" "$tmp/empty.whl" "$tiff"
expect 2 "a missing file" "$tmp/nothing.so" "$tiff"
expect 2 "an unreadable file second" "$old" "$tmp/libcppZarr.so"
expect 2 "one argument" "$old"
echo "$fails failed"
[ "$fails" = 0 ]
