#!/usr/bin/env python3
"""One private zstd of one version in a set of built binaries.

For every binary given (files, folders, wheels, zip and tar archives), checks that
- the library that should hold zstd (base name matching --holder, default libcppZarr) holds exactly one
  copy of it, of the version asked for (default 1.6.0), and every other binary (mex files, Python
  modules, bundled runtimes) holds none;
- no binary exports a zstd symbol, needs one from another library, or names a libzstd to load;
- no file or folder is named after another zstd version (a stale license folder, a bundled libzstd).

A copy is counted by its symbols: each of a few zstd functions must be defined exactly once in the
holder (twice means two copies linked in) and nowhere else. The version is checked three ways: the
string ZSTD_versionString() returns must be there, no version string with a forbidden prefix (default
"1.5.") may be, and by symbols: ZSTD_isDeterministicBuild (new in 1.6.0) must be defined and
ZSTD_copyCCtx and ZSTD_copyDCtx (removed in 1.6.0) must not be. A holder without a symbol table fails
unless --allow-stripped is given; other binaries without one are checked by zstd's text, exports and needs.

Needs Python 3.8 or later and an nm that reads the binaries: llvm-nm reads ELF, Mach-O and PE; GNU nm
reads ELF and PE; Apple's nm reads Mach-O. (--nm names one.) Exports of PE files are read here, with no tool.

usage: check_zstd.py [options] <file, folder or archive>...
exit code: 0 all checks passed, 1 a check failed, 2 usage or tool error
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile

# zstd's global symbols start with one of these (its xxHash is ZSTD_XXH*)
FAMILY = re.compile(r'^(ZSTD|ZSTDMT|ZDICT|HUF|FSE|HIST|POOL|COVER|FASTCOVER|ERR_getErrorString|divsufsort|divbwt)')
# defined once in every build of zstd that compresses and decompresses
SENTINELS = ['ZSTD_versionNumber', 'ZSTD_versionString', 'ZSTD_isError', 'ZSTD_createDCtx', 'ZSTD_decompressDCtx',
             'ZSTD_decompressStream', 'ZSTD_createCCtx', 'ZSTD_compressCCtx', 'ZSTD_compressBound']
LEGACY = re.compile(r'^(ZSTDv0[1-7]_|ZSTD_decompressLegacy|ZSTD_isLegacy)')
# text of zstd's error table: there wherever zstd's code is, with or without symbols
MARKERS = [b'Restored data doesn\'t match checksum', b'Unknown frame descriptor']
VERSION_STRING = re.compile(rb'(?<![\x20-\x7e])(\d{1,3}\.\d{1,3}\.\d{1,3})\x00')


def kind(data):
    if data[:4] == b'\x7fELF':
        return 'ELF'
    if data[:4] in (b'\xcf\xfa\xed\xfe', b'\xce\xfa\xed\xfe', b'\xca\xfe\xba\xbe', b'\xca\xfe\xba\xbf'):
        return 'Mach-O'
    if data[:2] == b'MZ' and len(data) > 0x40:
        pe = struct.unpack_from('<I', data, 0x3c)[0]
        if data[pe:pe + 4] == b'PE\0\0':
            return 'PE'
    return None


def run_nm(nm, args, path):
    try:
        p = subprocess.run([nm] + args + [path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as e:
        print(f'cannot run {nm}: {e}')
        sys.exit(2)
    return p.returncode, p.stdout.decode('utf-8', 'replace').splitlines()


def symbols(nm, args, path, macho):
    # (defined names, undefined names) of nm's output, or None when it lists no symbol
    rc, lines = run_nm(nm, args, path)
    defined, undefined = [], []
    for line in lines:
        f = line.split()
        if len(f) < 2 or len(f[-2]) != 1:
            continue
        name, letter = f[-1].split('@')[0], f[-2]
        if macho and name.startswith('_'):
            name = name[1:]
        (undefined if len(f) == 2 or letter in 'Uwv' else defined).append(name)
    if rc != 0 or not (defined or undefined):
        return None
    return defined, undefined


def pe_exports(data):
    pe = struct.unpack_from('<I', data, 0x3c)[0]
    nsect, optsize = struct.unpack_from('<H', data, pe + 6)[0], struct.unpack_from('<H', data, pe + 20)[0]
    opt = pe + 24
    dirs = opt + (112 if struct.unpack_from('<H', data, opt)[0] == 0x20b else 96)
    rva, size = struct.unpack_from('<II', data, dirs)
    sects = [struct.unpack_from('<IIII', data, opt + optsize + 40 * i + 8) for i in range(nsect)]

    def off(r):
        for vsize, vaddr, rawsize, raw in sects:
            if vaddr <= r < vaddr + max(vsize, rawsize):
                return raw + r - vaddr
        raise ValueError('address outside the sections')
    if not rva:
        return []
    e = off(rva)
    count, names = struct.unpack_from('<I', data, e + 24)[0], off(struct.unpack_from('<I', data, e + 32)[0])
    out = []
    for i in range(count):
        s = off(struct.unpack_from('<I', data, names + 4 * i)[0])
        out.append(data[s:data.index(b'\0', s)].decode('latin-1'))
    return out


def check(path, shown, a, nm):
    with open(path, 'rb') as f:
        data = f.read()
    fmt = kind(data)
    if not fmt:
        return None
    holder = re.search(a.holder, os.path.basename(shown)) is not None
    bad, notes = [], []
    macho = fmt == 'Mach-O'
    syms = symbols(nm, [], path, macho)
    marks = sum(data.count(m) for m in MARKERS)
    versions = sorted({m.group(1).decode() for m in VERSION_STRING.finditer(data)})
    if syms is None:
        # (a library that should hold none is still checked by zstd's text, its exports and its needs)
        notes.append('no symbol table')
        if holder and not a.allow_stripped:
            bad.append('no symbol table: its zstd copies cannot be counted (--allow-stripped checks the rest)')
    else:
        defined = syms[0]
        counts = {s: defined.count(s) for s in SENTINELS}
        family = [s for s in defined if FAMILY.match(s)]
        notes.append(f'{len(family)} zstd symbols')
        if holder:
            wrong = {s: n for s, n in counts.items() if n != 1}
            if wrong:
                bad.append('not exactly one zstd: ' + ', '.join(f'{s} defined {n} times' for s, n in wrong.items()))
            for s in a.require_symbol:
                if defined.count(s) != 1:
                    bad.append(f'{s} defined {defined.count(s)} times (once in zstd {a.version})')
            for s in a.forbid_symbol:
                if s in defined:
                    bad.append(f'{s} is defined (not in zstd {a.version})')
        elif family:
            bad.append(f'holds zstd symbols ({len(family)}: {", ".join(family[:3])}...) but should hold none')
        legacy = [s for s in defined if LEGACY.match(s)]
        if legacy:
            bad.append(f'legacy decoders compiled in ({legacy[0]}...)')
    if holder:
        if not marks:
            bad.append("zstd's error text is not there: no zstd found")
        if a.version not in versions:
            bad.append(f'no version string {a.version} (version strings: {" ".join(versions) or "none"})')
    elif marks:
        bad.append("holds zstd's error text but should hold no zstd")
    stale = [v for v in versions if any(v.startswith(p) for p in a.forbid_version)]
    if stale:
        bad.append('version string ' + ' '.join(stale))
    # what it offers to and asks of other binaries
    if fmt == 'PE':
        exported, needed = pe_exports(data), (syms[1] if syms else [])
    else:
        e = symbols(nm, ['-g'] if macho else ['-D'], path, macho)
        exported, needed = (e[0], e[1]) if e else ([], [])
    exp = [s for s in exported if FAMILY.match(s)]
    need = [s for s in needed if FAMILY.match(s)]
    notes.append(f'{len(exported)} exports, {len(exp)} of zstd')
    if a.print_exports and exp:
        notes.append('zstd exports: ' + ' '.join(sorted(exp)))
    if exp and not a.allow_exports:
        bad.append(f'exports {len(exp)} zstd symbols ({", ".join(exp[:3])}...)')
    if need:
        # (also weak ones, such as zstd's tracing hooks ZSTD_trace_*, which a build with ZSTD_TRACE=0 does not have:
        # another binary of the process that defines them would be called by this zstd)
        bad.append(f'refers to {len(need)} zstd symbols it does not define, for another binary to give ({", ".join(need[:4])})')
    if re.search(rb'libzstd|zstd[-0-9.]*\.(dll|so|dylib)', data, re.I):
        bad.append('names a zstd library to load')
    role = 'holds zstd' if holder else 'no zstd'
    print(f'{"FAIL" if bad else "ok  "} {shown} [{fmt}, {role}]: {"; ".join(notes)}; versions {" ".join(versions) or "none"}')
    for b in bad:
        print(f'       {b}')
    return not bad


def walk(path, shown, a, nm, results, tmp):
    name = os.path.basename(shown).lower()
    # (license files may name zstd; a folder or file of another version, or a bundled libzstd, may not be there)
    parts = re.split(r'[/\\:]', shown)
    for i, part in enumerate(parts):
        stale = any(re.search(r'zstd[-_ ]?' + re.escape(v), part, re.I) for v in a.forbid_version)
        if (stale or re.match(r'(lib)?zstd.*\.(dll|so|dylib)', part, re.I)) and '/'.join(parts[:i + 1]) not in a.named:
            a.named.add('/'.join(parts[:i + 1]))
            print(f'FAIL {shown}: {part} is named after another zstd')
            results.append(False)
    if os.path.isdir(path):
        for n in sorted(os.listdir(path)):
            walk(os.path.join(path, n), os.path.join(shown, n), a, nm, results, tmp)
        return
    if name.endswith(('.whl', '.zip', '.tar', '.tar.gz', '.tgz')):
        d = tempfile.mkdtemp(dir=tmp)
        try:
            if name.endswith(('.whl', '.zip')):
                with zipfile.ZipFile(path) as z:
                    members = [(m.filename, m) for m in z.infolist() if not m.is_dir()]
                    read = lambda m: z.read(m)
                    for i, (n, m) in enumerate(members):
                        with open(os.path.join(d, str(i)), 'wb') as f:
                            f.write(read(m))
            else:
                with tarfile.open(path) as t:
                    members = [(m.name, m) for m in t.getmembers() if m.isfile()]
                    for i, (n, m) in enumerate(members):
                        with open(os.path.join(d, str(i)), 'wb') as f:
                            f.write(t.extractfile(m).read())
        except (zipfile.BadZipFile, tarfile.TarError, OSError) as e:
            print(f'FAIL {shown}: cannot be read as an archive ({e})')
            results.append(False)
            return
        for i, (n, m) in enumerate(members):
            walk(os.path.join(d, str(i)), shown + ':' + n, a, nm, results, tmp)
        return
    r = check(path, shown, a, nm)
    if r is not None:
        results.append(r)
        a.holders += r is not None and re.search(a.holder, os.path.basename(shown)) is not None


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('paths', nargs='+')
    p.add_argument('--version', default='1.6.0', help='the one zstd version (default 1.6.0)')
    p.add_argument('--forbid-version', action='append', help='prefix of version strings and names that may not be there (default 1.5.)')
    p.add_argument('--holder', default=r'libcppZarr', help='regular expression of the base names that hold zstd')
    p.add_argument('--require-symbol', action='append', help='defined once in the holder (default ZSTD_isDeterministicBuild)')
    p.add_argument('--forbid-symbol', action='append', help='not defined in the holder (default ZSTD_copyCCtx, ZSTD_copyDCtx)')
    p.add_argument('--allow-exports', action='store_true', help='exported zstd symbols do not fail')
    p.add_argument('--allow-stripped', action='store_true', help='a binary without symbols does not fail')
    p.add_argument('--print-exports', action='store_true', help='print the zstd symbols each binary exports')
    p.add_argument('--nm', help='the nm to use (default llvm-nm if there, else nm)')
    a = p.parse_args()
    a.forbid_version = a.forbid_version or ['1.5.']
    a.require_symbol = a.require_symbol if a.require_symbol is not None else ['ZSTD_isDeterministicBuild']
    a.forbid_symbol = a.forbid_symbol if a.forbid_symbol is not None else ['ZSTD_copyCCtx', 'ZSTD_copyDCtx']
    a.holders = 0
    a.named = set()
    nm = a.nm or shutil.which('llvm-nm') or shutil.which('nm')
    if not nm:
        print('no nm found (install binutils or LLVM, or give --nm)')
        sys.exit(2)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for path in a.paths:
            if not os.path.exists(path):
                print(f'no such file: {path}')
                sys.exit(2)
            walk(path, path, a, nm, results, tmp)
    if not a.holders:
        print(f'FAIL no binary named like {a.holder} among them: nothing held zstd')
        results.append(False)
    failed = results.count(False)
    what = f'one zstd {a.version} in each of {a.holders} libraries (its exports allowed)' if a.allow_exports else \
        f'one private zstd {a.version} in each of {a.holders} libraries'
    print(f'{len(results)} checks, {failed} failed: ' + ('FAIL' if failed else f'{what}, none elsewhere'))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
