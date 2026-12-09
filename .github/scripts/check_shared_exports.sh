#!/bin/bash
# libcppZarr and cpp-tiff's libcppTiff export no name in common (Linux, nm -D --defined-only): a program or module
# that calls such a name in a process with both libraries loaded binds it to whichever library was loaded first, and
# so may run the other library's function on that library's state, as cpp-zarr's helpers callThreads, setCallThreads,
# expandTilde, folderExists and mkdirRecursive did through 1.8.4 (cpp-tiff exports them too; 1.9.0 renamed the first
# three, keeps mkdirRecursive out of its exports and removed folderExists). Both libraries are linked -Bsymbolic, so
# that their own calls are bound to their own definitions either way. Names both may export are left out: the
# linker's own (__bss_start, _edata, _end, _init, _fini) and those of the static C++ runtime (std::, __gnu_cxx::,
# __cxxabiv1::, operator new and delete, typeinfo of built-in types, __cxa_*, __gxx_personality*, __dynamic_cast),
# which a build with CPPZARR_PRIVATE_RUNTIME (or cpp-tiff's CPPTIFF_PRIVATE_RUNTIME) off exports on purpose; both are
# counted, and the runtime's names in common are listed (std:: templates of a library's own types among them).
# Each argument is an ELF library, or a .whl, .zip, .tar.gz or .tgz that holds one (libcppZarr*.so* or
# libcppTiff*.so*, found by name); any other file, an archive without such a library, a library nm cannot read or
# one with no exports is an error. Every library given first is checked against every library of the others.
# (.github/scripts/test_check_shared_exports.sh tests this script.)
# usage: check_shared_exports.sh <cpp-zarr library or archive> <cpp-tiff library or archive>...
# exit code: 0 no name in common, 1 names in common, 2 usage error or an input that could not be read
set -u -o pipefail
[ $# -ge 2 ] || { sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
tmp=$(mktemp -d "${TMPDIR:-/tmp}/check_shared_exports.XXXXXX") || exit 2
trap 'rm -rf "$tmp"' EXIT
err() { echo "check_shared_exports.sh: $*" >&2; exit 2; }
libs() { # <file> <list file>: appends the libraries it is or holds (extracted into $tmp) to the list, one a line
    local f=$1 d
    [ -f "$f" ] || err "no file at $f"
    case "$f" in
        *.whl|*.zip|*.tar.gz|*.tgz)
            d=$(mktemp -d "$tmp/a.XXXXXX") || err "no temporary folder"
            case "$f" in
                *.whl|*.zip) python3 -I -c 'import re, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
for m in z.namelist():
    if re.search(r"(^|/)libcpp(Zarr|Tiff)[^/]*\.so[^/]*$", m) and not m.endswith("/"):
        z.extract(m, sys.argv[2])' "$f" "$d" || err "cannot read $f as a zip archive" ;;
                *) tar -tzf "$f" > /dev/null 2>&1 || err "cannot read $f as a gzipped tar archive"
                   tar -xzf "$f" -C "$d" --wildcards --no-anchored 'libcppZarr*.so*' 'libcppTiff*.so*' 2>/dev/null ;;
            esac
            find "$d" -type f -name 'libcpp*.so*' | sort > "$d.list" || err "cannot list $d"
            [ -s "$d.list" ] || err "no libcppZarr or libcppTiff in $f"
            cat "$d.list" >> "$2" ;;
        *)
            [ "$(head -c 4 "$f" | od -An -c | tr -d ' ')" = '177ELF' ] ||
                err "$f is not an ELF library, nor a .whl, .zip, .tar.gz or .tgz"
            printf '%s\n' "$f" >> "$2" ;;
    esac
}
exports() { # <library> <list file>: its exports, sorted, into the list file; fails when nm does or there are none
    nm -D --defined-only "$1" > "$2.nm" 2> "$2.err" || err "nm cannot read $1: $(head -2 "$2.err" | tr '\n' ' ')"
    awk 'NF {print $NF}' "$2.nm" | sed 's/@.*//' | sort -u > "$2" || err "cannot list the exports of $1"
    [ -s "$2" ] || err "$1 has no exports"
}
ns='(std::|__gnu_cxx::|__cxxabiv1::)'
builtin='(unsigned |signed )?(char|short|int|long|long long|bool|float|double|long double|void|wchar_t|char8_t|char16_t|char32_t|decltype\(nullptr\)|__int128|__float128)( const)?\*?'
runtime="^($ns|operator new|operator delete|(typeinfo|typeinfo name|vtable|VTT|construction vtable|guard variable|TLS init function|TLS wrapper function) for ($ns|$builtin\$)|(non-)?virtual thunk to $ns|covariant return thunk to $ns|__cxa_|__gxx_personality|__dynamic_cast\$)"
linker='^(__bss_start|_edata|_end|_init|_fini)$'
: > "$tmp/ours.list"; : > "$tmp/theirs.list"
libs "$1" "$tmp/ours.list"
shift
for f in "$@"; do libs "$f" "$tmp/theirs.list"; done
ours=(); theirs=()
while IFS= read -r l; do ours+=("$l"); done < "$tmp/ours.list"
while IFS= read -r l; do theirs+=("$l"); done < "$tmp/theirs.list"
bad=0
for a in "${ours[@]}"; do
    exports "$a" "$tmp/a.txt"
    for b in "${theirs[@]}"; do
        exports "$b" "$tmp/b.txt"
        comm -12 "$tmp/a.txt" "$tmp/b.txt" > "$tmp/common.txt" || err "comm failed"
        nl=$(grep -c -E "$linker" "$tmp/common.txt")
        grep -v -E "$linker" "$tmp/common.txt" > "$tmp/rest.txt"
        shared=(); rt=()
        if [ -s "$tmp/rest.txt" ]; then
            # (each mangled name beside its demangled one, which the runtime's pattern is matched against)
            c++filt < "$tmp/rest.txt" > "$tmp/demangled.txt" || err "c++filt failed"
            while IFS=$'\t' read -r m d; do
                if printf '%s\n' "$d" | grep -q -E "$runtime"; then rt+=("$m  ($d)"); else shared+=("$m  ($d)"); fi
            done < <(paste -d '\t' "$tmp/rest.txt" "$tmp/demangled.txt")
        fi
        echo "$(basename "$a") ($(wc -l < "$tmp/a.txt") exports) and $(basename "$b") ($(wc -l < "$tmp/b.txt")):" \
             "${#shared[@]} names in common, besides $nl of the linker's and ${#rt[@]} of the C++ runtime's"
        if [ "${#rt[@]}" -gt 0 ]; then echo "  the C++ runtime's (left out):"; printf '    %s\n' "${rt[@]}"; fi
        if [ "${#shared[@]}" -gt 0 ]; then printf '    %s\n' "${shared[@]}"; bad=1; fi
    done
done
exit $bad
