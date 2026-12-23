#!/usr/bin/env python3
"""One zlib, zlib-ng in its zlib-compatible mode, in a set of built binaries.

For every binary given (files, folders, wheels, zip and tar archives), checks that
- the library that should hold zlib (base name matching --holder, default libcppZarr) holds exactly one
  copy of it, and that the copy is zlib-ng of the version asked for (default 2.0.7), built to stand in for
  zlib (its functions under zlib's own names); every other binary (mex files, Python modules, bundled
  runtimes) holds none;
- nothing in the holder was compiled against another zlib's zlib.h: the version a zlib.h gives its users
  (ZLIB_VERSION, which deflateInit2 and inflateInit2 pass on and c-blosc reports) is there as zlib-ng's
  (default 1.2.11.zlib-ng), and no version string of a forbidden version is, in any binary (default 1.2, 1.3
  and 1.4: stock zlib 1.2.x, 1.3, 1.3.x and 1.4. A version is forbidden with everything under it: 1.4 is
  "1.4" and "1.4.1", and not "1.40". Version strings are two to four numbers: stock zlib's are "1.3", "1.4",
  "1.3.1" and "1.2.3.4"; two numbers alone only right after the end of another string, and in a PE file only
  in its data);
- no binary exports a zlib symbol, needs one from another library (an undefined symbol, or on Windows a
  name it imports from a DLL), or names a zlib library to load. (--allow-exports lets zlib exports pass:
  through 1.8.2 the Windows DLL, whose linker exports every global symbol of a DLL that marks none,
  exported zlib-ng's 110; since 1.8.3 its zlib-ng is an archive of its own that is kept out of them);
- no file or folder is named after another zlib (a stale license folder, a bundled libz).

A copy is counted three ways. By its symbols: each of a few zlib functions must be defined exactly once in
the holder (twice means two copies linked in) and nowhere else, a few names only zlib-ng has must be
defined once, and a few only stock zlib has must not be defined. By its text: the copyright strings
that deflate and inflate each keep (" deflate <version> Copyright ...") must be there once each, and
zlib-ng's own (" zlib-ng <version> forked from zlib") once. And by its tables: the base distances and base
lengths that inflate decodes with (inftrees.c, the same numbers in every zlib and zlib-ng) must be there
once each in the holder and not at all elsewhere, and deflate's extra distance bits (trees.c) not at all
elsewhere. The tables are what is left to see of a zlib in a binary without a symbol table whose link
dropped the data nothing refers to (-Wl,--gc-sections, -dead_strip), the copyright strings among it: such
a binary showed no symbol and no text, and passed. A holder without a symbol table fails unless
--allow-stripped is given (its copies are then counted by text and tables); other binaries without one are
checked by zlib's text, tables, version strings, exports and needs.

Needs Python 3.8 or later and an nm that reads the binaries: llvm-nm reads ELF, Mach-O and PE; GNU nm
reads ELF and PE; Apple's nm reads Mach-O. (--nm names one.) Exports and imports of PE files are read here,
with no tool.

usage: check_zlib.py [options] <file, folder or archive>...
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

# The global symbols of zlib-ng 2.0.7 built to stand in for zlib (its top-level C sources, as c-blosc2
# compiles them), and after them those only stock zlib has (1.3.1's)
FAMILY = set('''
adler32 adler32_c adler32_combine adler32_combine64 adler32_stub adler32_z base_dist base_length bi_reverse
chunkcopy_c chunkcopy_safe_c chunkcopy_safe_stub chunkcopy_stub chunkmemset_c chunkmemset_safe_c
chunkmemset_safe_stub chunkmemset_stub chunksize_c chunksize_stub chunkunroll_c chunkunroll_stub compare258_c
compare258_stub compress compress2 compressBound copy_with_crc cpu_check_features crc32 crc32_combine
crc32_combine64 crc32_combine_gen crc32_combine_gen64 crc32_combine_op crc32_generic crc32_little crc32_stub
crc32_z crc_reset deflate deflateBound deflateCopy deflate_copyright deflateEnd deflate_fast
deflateGetDictionary deflateInit_ deflateInit2_ deflate_medium deflateParams deflatePending deflatePrime
deflate_quick deflateReset deflateResetKeep deflateSetDictionary deflateSetHeader deflate_slow deflateTune
fill_window fixedtables flush_pending functable gen_codes get_crc_table gzbuffer gzclearerr gzclose gzclose_r
gzclose_w gzdirect gzdopen gzeof gz_error gzerror gzflush gzfread gzfwrite gzgetc gzgetc_ gzgets gzoffset
gzoffset64 gzopen gzopen64 gzprintf gzputc gzputs gzread gzrewind gzseek gzseek64 gzsetparams gztell gztell64
gzungetc gzvprintf gzwrite inflate inflateBack inflateBackEnd inflateBackInit_ inflateCodesUsed inflateCopy
inflate_copyright inflateEnd inflate_ensure_window inflateGetDictionary inflateGetHeader inflateInit_
inflateInit2_ inflateMark inflatePrime inflateReset inflateReset2 inflateResetKeep inflateSetDictionary
inflateSync inflateSyncPoint inflateUndermine inflateValidate insert_string_c insert_string_stub
longest_match_c longest_match_stub quick_insert_string_c quick_insert_string_stub read_buf slide_hash_c
slide_hash_stub static_dtree static_ltree uncompress uncompress2 z_errmsg zError zlibCompileFlags zlibng_string
zlibng_version zlibVersion zng_calloc zng_cfree zng_dist_code zng_inflate_fast zng_inflate_table zng_length_code
zng_tr_align zng_tr_flush_bits zng_tr_flush_block zng_tr_init zng_tr_stored_block
_dist_code inflate_fast inflate_table _length_code _tr_align _tr_flush_bits _tr_flush_block _tr_init
_tr_stored_block _tr_tally zcalloc zcfree
'''.split())
# defined once in every zlib that compresses and decompresses
SENTINELS = ['deflate', 'deflateInit2_', 'deflateEnd', 'inflate', 'inflateInit2_', 'inflateEnd', 'compress2',
             'uncompress', 'zlibVersion']
# only in zlib-ng; only in stock zlib
ZLIB_NG_ONLY = ['zlibng_version', 'zng_tr_init', 'functable']
STOCK_ONLY = ['zcalloc', 'zcfree', '_tr_init', 'inflate_fast', 'inflate_table']
# the text deflate and inflate keep, and zlib-ng's own: there wherever their code is, with or without symbols
DEFLATE = re.compile(rb' deflate ([0-9][0-9A-Za-z.\-]*) Copyright [0-9]{4}-[0-9]{4} Jean-loup Gailly and Mark Adler ')
INFLATE = re.compile(rb' inflate ([0-9][0-9A-Za-z.\-]*) Copyright [0-9]{4}-[0-9]{4} Mark Adler ')
ZLIB_NG = re.compile(rb' zlib-ng ([0-9][0-9A-Za-z.\-]*) forked from zlib')
# inflate's base distances and base lengths (inftrees.c: dbase and lbase, 16-bit numbers) and deflate's extra
# distance bits (trees.c: extra_dbits, ints), as every zlib and zlib-ng keeps them in its data (little-endian,
# as every platform cpp-zarr is built for). zlib-ng 2.0.7 holds the last one more than once (a table of a
# header that several of its sources include), so in the holder only inflate's are counted.
INFLATE_DISTANCES = struct.pack('<30H', 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
                                1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577)
INFLATE_LENGTHS = struct.pack('<29H', 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
                              131, 163, 195, 227, 258)
DEFLATE_DISTANCE_BITS = struct.pack('<30i', 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
                                    12, 12, 13, 13)
# version strings: two to four numbers (stock zlib's are "1.3", "1.4", "1.3.1", "1.2.3.4"), and what a zlib.h
# gives as ZLIB_VERSION when it is zlib-ng's. Two numbers alone are four bytes, which code and tables hold by
# chance ("5.22" and a zero byte, in the middle of an instruction): they count as a version string only right
# after the end of another string, where a compiler puts a string constant. (In a PE file also only in its data:
# see in_data.)
VERSION_STRING = re.compile(rb'(?<![\x20-\x7e])(\d{1,3}(?:\.\d{1,3}){2,3})\x00|(?<=\x00)(\d{1,3}\.\d{1,3})\x00')
HEADER_VERSION = re.compile(rb'(?<![\x20-\x7e])(\d{1,3}\.\d{1,3}\.\d{1,3}\.zlib-ng)\x00')
LIBRARY_NAME = re.compile(rb'(?<![0-9A-Za-z_])(libz(-ng)?\.so|libz(-ng)?[.0-9]*\.dylib|zlib1?\.dll|zlib-ng2?\.dll|libz(-ng)?\.dll)', re.I)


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


def pe_imports(data):
    # the names imported from other DLLs (the import directory and the delay-load one; by name, not ordinal)
    pe = struct.unpack_from('<I', data, 0x3c)[0]
    nsect, optsize = struct.unpack_from('<H', data, pe + 6)[0], struct.unpack_from('<H', data, pe + 20)[0]
    opt = pe + 24
    plus = struct.unpack_from('<H', data, opt)[0] == 0x20b
    dirs = opt + (112 if plus else 96)
    sects = [struct.unpack_from('<IIII', data, opt + optsize + 40 * i + 8) for i in range(nsect)]

    def off(r):
        for vsize, vaddr, rawsize, raw in sects:
            if vaddr <= r < vaddr + max(vsize, rawsize):
                return raw + r - vaddr
        raise ValueError('address outside the sections')

    def thunks(rva):
        size, fmt, ordinal = (8, '<Q', 1 << 63) if plus else (4, '<I', 1 << 31)
        names, o = [], off(rva)
        while True:
            v = struct.unpack_from(fmt, data, o)[0]
            if not v:
                return names
            if not v & ordinal:
                s = off(v & 0x7fffffff) + 2
                names.append(data[s:data.index(b'\0', s)].decode('latin-1'))
            o += size
    out = []
    rva = struct.unpack_from('<I', data, dirs + 8)[0]
    o = off(rva) if rva else None
    while o is not None:
        lookup, _, _, name, address = struct.unpack_from('<IIIII', data, o)
        if not (lookup or name or address):
            break
        out += thunks(lookup or address)
        o += 20
    rva = struct.unpack_from('<I', data, dirs + 8 * 13)[0]
    o = off(rva) if rva else None
    while o is not None:
        _, name, _, address, lookup = struct.unpack_from('<IIIII', data, o)
        if not (name or address or lookup):
            break
        out += thunks(lookup)
        o += 32
    return out


def texts(pattern, data):
    return [m.group(1).decode() for m in pattern.finditer(data)]


def in_data(data, fmt):
    # Whether a string at an offset of the file can be a string constant: in a PE file, in .rdata or .data. Its .pdata lists
    # where each function begins and ends, in four bytes each, the last one 0 below 16 MB: one at 0x342e31 reads as the end
    # of a string, "1.4" and a zero byte, and which addresses there are changes with every change to the code
    if fmt != 'PE':
        return lambda at: True
    pe = struct.unpack_from('<I', data, 0x3c)[0]
    nsect, optsize = struct.unpack_from('<H', data, pe + 6)[0], struct.unpack_from('<H', data, pe + 20)[0]
    parts = []
    for o in range(pe + 24 + optsize, pe + 24 + optsize + 40 * nsect, 40):
        if data[o:o + 8].rstrip(b'\0') in (b'.rdata', b'.data'):
            size, start = struct.unpack_from('<II', data, o + 16)
            parts.append((start, start + size))
    return lambda at: any(a <= at < b for a, b in parts)


def forbidden(version, versions):
    # the version itself and everything under it: 1.4 is 1.4 and 1.4.1, and not 1.40
    return any(version == v or version.startswith(v + '.') for v in versions)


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
    deflates, inflates, ngs = texts(DEFLATE, data), texts(INFLATE, data), texts(ZLIB_NG, data)
    constant = in_data(data, fmt)
    versions = sorted({(m.group(1) or m.group(2)).decode() for m in VERSION_STRING.finditer(data)
                       if m.group(1) or constant(m.start(2))})
    headers = sorted({m.group(1).decode() for m in HEADER_VERSION.finditer(data)})
    distances, lengths, bits = data.count(INFLATE_DISTANCES), data.count(INFLATE_LENGTHS), data.count(DEFLATE_DISTANCE_BITS)
    if syms is None:
        # (a library that should hold none is still checked by zlib's text, its exports and its needs)
        notes.append('no symbol table')
        if holder and not a.allow_stripped:
            bad.append('no symbol table: its zlib copies cannot be counted (--allow-stripped checks the rest)')
    else:
        defined = syms[0]
        family = [s for s in defined if s in FAMILY]
        notes.append(f'{len(family)} zlib symbols')
        if holder:
            wrong = {s: defined.count(s) for s in SENTINELS if defined.count(s) != 1}
            if wrong:
                bad.append('not exactly one zlib: ' + ', '.join(f'{s} defined {n} times' for s, n in wrong.items()))
            for s in ZLIB_NG_ONLY:
                if defined.count(s) != 1:
                    bad.append(f'{s} defined {defined.count(s)} times (once in zlib-ng)')
            for s in STOCK_ONLY:
                if s in defined:
                    bad.append(f'{s} is defined (stock zlib has it, zlib-ng does not)')
        elif family:
            bad.append(f'holds zlib symbols ({len(family)}: {", ".join(family[:3])}...) but should hold none')
    if holder:
        if len(deflates) != 1 or len(inflates) != 1:
            bad.append(f"not exactly one zlib by its text: deflate's {deflates or 'none'}, inflate's {inflates or 'none'}")
        if distances != 1 or lengths != 1 or not bits:
            bad.append(f"not exactly one zlib by its tables: inflate's base distances {distances} times, its base lengths "
                       f"{lengths} times, deflate's extra distance bits {bits} times")
        if ngs != [a.version]:
            bad.append(f'not one zlib-ng {a.version} by its text (zlib-ng texts: {" ".join(ngs) or "none"})')
        if a.version not in versions:
            bad.append(f'no version string {a.version} (version strings: {" ".join(versions) or "none"})')
        if headers != [a.header_version]:
            bad.append(f'the zlib.h version compiled in is not {a.header_version} alone ({" ".join(headers) or "none"})')
    else:
        if deflates or inflates or ngs:
            bad.append("holds zlib's text but should hold no zlib")
        if distances or lengths or bits:
            bad.append(f"holds a zlib's tables (inflate's base distances {distances} times, its base lengths {lengths} times, "
                       f"deflate's extra distance bits {bits} times) but should hold no zlib")
    stale = [v for v in versions if forbidden(v, a.forbid_version)]
    if stale:
        bad.append('version string ' + ' '.join(stale) + " (code compiled against another zlib's zlib.h, or that zlib itself)")
    # what it offers to and asks of other binaries
    if fmt == 'PE':
        exported, needed = pe_exports(data), (syms[1] if syms else []) + pe_imports(data)
    else:
        e = symbols(nm, ['-g'] if macho else ['-D'], path, macho)
        exported, needed = (e[0], e[1]) if e else ([], [])
    exp = [s for s in exported if s in FAMILY]
    need = [s for s in needed if s in FAMILY]
    notes.append(f'{len(exported)} exports, {len(exp)} of zlib')
    if a.print_exports and exp:
        notes.append('zlib exports: ' + ' '.join(sorted(exp)))
    if exp and not a.allow_exports:
        bad.append(f'exports {len(exp)} zlib symbols ({", ".join(exp[:3])}...)')
    if need:
        bad.append(f'refers to {len(need)} zlib symbols it does not define or imports them, for another binary to give ({", ".join(need[:4])})')
    named = sorted({m.group(1).decode() for m in LIBRARY_NAME.finditer(data)})
    if named:
        bad.append('names a zlib library to load: ' + ' '.join(named))
    role = 'holds zlib' if holder else 'no zlib'
    print(f'{"FAIL" if bad else "ok  "} {shown} [{fmt}, {role}]: {"; ".join(notes)}; zlib.h {" ".join(headers) or "none"}; '
          f'versions {" ".join(versions) or "none"}')
    for b in bad:
        print(f'       {b}')
    return not bad


def walk(path, shown, a, nm, results, tmp):
    name = os.path.basename(shown).lower()
    # (license files may name zlib; a folder or file of another zlib, or a bundled libz, may not be there)
    parts = re.split(r'[/\\:]', shown)
    for i, part in enumerate(parts):
        stale = any(re.search(r'zlib[-_ ]?' + re.escape(v) + r'(?![0-9])', part, re.I) for v in a.forbid_version)
        if (stale or re.match(r'(libz(-ng)?[.0-9]*\.(so|dylib)|libz(-ng)?\.so[.0-9]*|(lib)?z(lib1?)?(-ng2?)?\.dll)$', part, re.I)) \
                and '/'.join(parts[:i + 1]) not in a.named:
            a.named.add('/'.join(parts[:i + 1]))
            print(f'FAIL {shown}: {part} is named after another zlib')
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
                    for i, (n, m) in enumerate(members):
                        with open(os.path.join(d, str(i)), 'wb') as f:
                            f.write(z.read(m))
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
        a.holders += re.search(a.holder, os.path.basename(shown)) is not None


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('paths', nargs='+')
    p.add_argument('--version', default='2.0.7', help='the one zlib-ng version (default 2.0.7)')
    p.add_argument('--header-version', default='1.2.11.zlib-ng', help="ZLIB_VERSION of that zlib-ng's zlib.h (default 1.2.11.zlib-ng)")
    p.add_argument('--forbid-version', action='append',
                   help='a version that may not be there, as a version string or in a name, with every version under it '
                        '(default 1.2, 1.3 and 1.4; a dot at its end is left out)')
    p.add_argument('--holder', default=r'libcppZarr', help='regular expression of the base names that hold zlib')
    p.add_argument('--allow-exports', action='store_true', help='exported zlib symbols do not fail (the Windows DLLs through 1.8.2)')
    p.add_argument('--allow-stripped', action='store_true', help='a binary without symbols does not fail')
    p.add_argument('--print-exports', action='store_true', help='print the zlib symbols each binary exports')
    p.add_argument('--nm', help='the nm to use (default llvm-nm if there, else nm)')
    a = p.parse_args()
    a.forbid_version = [v.rstrip('.') for v in a.forbid_version or ['1.2', '1.3', '1.4']]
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
        print(f'FAIL no binary named like {a.holder} among them: nothing held zlib')
        results.append(False)
    failed = results.count(False)
    what = f'one zlib-ng {a.version} in each of {a.holders} libraries (its exports allowed)' if a.allow_exports else \
        f'one private zlib-ng {a.version} in each of {a.holders} libraries'
    print(f'{len(results)} checks, {failed} failed: ' + ('FAIL' if failed else f'{what}, none elsewhere'))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
