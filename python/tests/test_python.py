"""Smoke test for the cpp-zarr Python wheel.

Writes small random volumes, reads them back, and checks the data survives the
round trip -- across dtypes, compressors, both storage orders (F and C), plus a
region (cropped) read, arrays of 0 to 40 dimensions with region reads and crop
writes, and arrays in any memory layout (C order, F order, strided views) read
back in either order, and test arrays written by zarr-python 3 and TensorStore
(tests/test_arrays: Zarr v3, and v2 with other codecs and fill values), written into
and converted to Zarr v3. Every data type: booleans, integers, float16, float32,
float64, complex64, complex128, and bfloat16 when ml_dtypes is installed. Zarr v3
writing: round trips, shards, crop writes, the
format of an existing array, conversion, and (when zarr-python and TensorStore are
installed) reading what cpp-zarr wrote with them. Run automatically by cibuildwheel
against the freshly built+installed wheel, so it also verifies the wheel imports and
bundles its native library. Exits non-zero on any failure.
"""
import atexit
import collections
import gzip
import json
import os
import platform
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np
import cppzarr

# zarr-python and TensorStore read what cpp-zarr writes, when they are installed
try:
    import zarr
except ImportError:
    zarr = None
try:
    import tensorstore as ts
except ImportError:
    ts = None
# bfloat16 (ml_dtypes' type)
try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None


def is_bfloat16(dt):
    return ml_dtypes is not None and np.dtype(dt) == np.dtype(ml_dtypes.bfloat16)


def zarr_read(path):
    # The array as zarr-python reads it (None without zarr-python, and for bfloat16,
    # which it does not read)
    if zarr is None:
        return None
    meta = [os.path.join(path, f) for f in ('zarr.json', '.zarray') if os.path.isfile(os.path.join(path, f))]
    if meta:
        m = load_json(meta[0])
        if str(m.get('data_type', m.get('dtype'))).lstrip('<>|') == 'bfloat16':
            return None
    return zarr.open_array(path, mode='r')[...]


def ts_read(path):
    # The array as TensorStore reads it (None without TensorStore, and for Zarr v2)
    if ts is None or not os.path.isfile(os.path.join(path, 'zarr.json')):
        return None
    return ts.open({'driver': 'zarr3', 'kvstore': {'driver': 'file', 'path': path}}).result().read().result()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def same(a, b):
    # Equal arrays (NaN equal to NaN); None (a reader that is not installed) means
    # there is nothing to compare with
    if a is None or b is None:
        return True
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if is_bfloat16(a.dtype):
        a, b = a.astype(np.float32), b.astype(np.float32)
    return np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc')


def values_like(rng, a):
    # Random values of a's dtype and shape (no NaNs)
    a = np.asarray(a)
    if a.dtype.kind == 'b':
        return rng.random(a.shape) < 0.5
    if a.dtype.kind == 'c':
        return np.asarray((rng.standard_normal(a.shape) + 1j * rng.standard_normal(a.shape)) * 1000, dtype=a.dtype)
    if a.dtype.kind == 'f' or is_bfloat16(a.dtype):
        return np.asarray(rng.standard_normal(a.shape) * 1000, dtype=np.float32).astype(a.dtype)
    info = np.iinfo(a.dtype)
    return np.asarray(rng.integers(max(info.min, -10**6), min(info.max, 10**6), size=a.shape, endpoint=True), dtype=a.dtype)


def matlab_cast(a, dt):
    # MATLAB's conversion between classes, the reference for write_zarr's into an array of another type (written
    # here with NumPy alone): into integers rounded to the nearest, halves away from zero, saturated at the type's
    # limits, NaN to 0; into bool any nonzero value (NaN too) true; into float16 directly from double and into
    # bfloat16 through float32; otherwise as NumPy converts
    dt, a = np.dtype(dt), np.asarray(a)
    if dt.kind in 'iu':
        info = np.iinfo(dt)
        if a.dtype.kind in 'biu':
            return np.array([min(max(int(v), info.min), info.max) for v in a.ravel()], dt).reshape(a.shape)
        x = a.astype(np.float64)
        r = np.where(np.abs(x - np.trunc(x)) == 0.5, np.trunc(x) + np.sign(x), np.round(x))
        out = np.zeros(a.shape, dt)
        hi, lo = r >= float(info.max), r <= float(info.min)
        mid = ~(hi | lo | np.isnan(r))
        out[mid] = r[mid].astype(dt)
        out[hi], out[lo] = info.max, info.min
        return out
    if dt.kind == 'b':
        return a != 0 if a.dtype.kind != 'f' else (a != 0) | np.isnan(a)
    if is_bfloat16(dt):
        return a.astype(np.float32).astype(dt)
    return a.astype(np.float64).astype(dt) if a.dtype.kind != 'c' else a.astype(dt)


def cycle_garbage():
    # Runs Python's garbage collector and returns how many of the objects it collected reference cycles kept
    # (in a cycle, or held only by one), and how many it collected. With the GIL these are the same: reference
    # counting frees every other object as its last reference goes. Free-threaded Python (3.13t, 3.14t) leaves
    # some of the others to the collector: an object made on one thread whose last reference another thread
    # drops is freed only once the thread that made it runs again (biased reference counting), so that what an
    # idle pool thread made (a Future it submitted) waits for a collection, which merges the counts and frees it
    import gc
    debug, start = gc.get_debug(), len(gc.garbage)
    gc.set_debug(debug | gc.DEBUG_SAVEALL)
    try:
        collected = gc.collect()
    finally:
        gc.set_debug(debug)
    found = gc.garbage[start:]
    del gc.garbage[start:]
    # (an object no other collected object refers to is not kept by a cycle, nor, once those are set aside,
    # one that only they referred to, and so on: what is left is in cycles or held by them)
    held = {id(o): 0 for o in found}
    for o in found:
        for r in gc.get_referents(o):
            if id(r) in held:
                held[id(r)] += 1
    free = [o for o in found if not held[id(o)]]
    kept = len(found)
    while free:
        kept -= 1
        for r in gc.get_referents(free.pop()):
            if id(r) in held:
                held[id(r)] -= 1
                if not held[id(r)]:
                    free.append(r)
    # (and the cycles found freed, which the next call would find again: the loops' last objects let go too,
    # as a cycle one of them is in would outlive this collection)
    o = r = None
    del found
    gc.collect()
    return kept, collected


def main():
    rng = np.random.default_rng(1234567)
    shape = (40, 24, 18)  # d0, d1, d2 (non-chunk-aligned -> exercises partial chunks)
    chunks = [16, 16, 16]
    dtypes = [np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32,
              np.uint64, np.int64, np.float32, np.float64, np.bool_, np.float16, np.complex64, np.complex128]
    if ml_dtypes is not None:
        dtypes.append(ml_dtypes.bfloat16)
    # (compressor, order) combinations. zstd/F is our most-used combo; the others
    # add lz4, gzip, and a C-order case (which exercises the read transpose).
    combos = [("zstd", "F"), ("lz4", "F"), ("zstd", "C"), ("gzip", "F")]

    # Everything the suite writes goes under one temporary folder, which is removed when the suite ends, passed or
    # failed (it was left behind, with every array of the suite in it). By the process that made it alone: a child
    # made by fork that ended as the suite does would remove it under its parent (the suite's children leave with
    # os._exit, which runs no handler). CPPZARR_TEST_KEEP_FILES keeps it, and prints where it is.
    tmp = tempfile.mkdtemp(prefix='cppzarr_test_')

    def remove_tmp(owner=os.getpid()):
        if os.getpid() != owner:
            return
        if os.environ.get('CPPZARR_TEST_KEEP_FILES'):
            print(f"the suite's files are kept in {tmp}")
            return
        shutil.rmtree(tmp, ignore_errors=True)
    atexit.register(remove_tmp)
    ok = True
    for dt in dtypes:
        name = np.dtype(dt).name
        # (negatives exercise signed types)
        data = values_like(rng, np.zeros(shape, dt))

        for cname, order in combos:
            path = os.path.join(tmp, f"rt_{name}_{cname}_{order}.zarr")
            cppzarr.write_zarr(path, data, cname=cname, order=order, chunks=chunks)
            back = cppzarr.read_zarr(path)
            # (zarr-python reads it the same)
            good = (back.dtype == data.dtype and back.shape == data.shape
                    and same(back, data) and same(zarr_read(path), data))
            print(f"{name:8s} {cname:8s} {order}  {'OK' if good else 'FAIL'}")
            ok = ok and good

        # Region (cropped) read: first half along d0.
        h = shape[0] // 2
        path = os.path.join(tmp, f"rt_{name}_lz4_F.zarr")
        sub = cppzarr.read_zarr(path, start_coords=[0, 0, 0], end_coords=[h, shape[1], shape[2]])
        rgood = sub.shape == (h, shape[1], shape[2]) and same(sub, data[0:h])
        print(f"{name:8s} region     {'OK' if rgood else 'FAIL'}")
        ok = ok and rgood

    # Arrays of other numbers of dimensions (1D to 5D), both orders: region reads
    # and a crop write
    for shp, chks in [((1000,), [128]), ((300, 170), [128, 64]), ((5, 30, 40, 50), [2, 16, 16, 32]),
                      ((2, 3, 20, 30, 40), [1, 2, 16, 16, 32])]:
        data = rng.integers(0, 60000, size=shp).astype(np.uint16)
        for order in "FC":
            path = os.path.join(tmp, f"nd{len(shp)}_{order}.zarr")
            cppzarr.write_zarr(path, data, order=order, chunks=chks)
            good = np.array_equal(cppzarr.read_zarr(path), data)
            s = [n // 4 for n in shp]
            e = [max(si + 1, 3 * n // 4) for si, n in zip(s, shp)]
            region = tuple(slice(si, ei) for si, ei in zip(s, e))
            good = good and np.array_equal(cppzarr.read_zarr(path, s, e), data[region])
            patch = (data[region] // 2).astype(np.uint16)
            cppzarr.write_zarr(path, patch, start_coords=s, end_coords=e)
            exp = data.copy()
            exp[region] = patch
            good = good and np.array_equal(cppzarr.read_zarr(path), exp)
            print(f"{len(shp)}D       {order}         {'OK' if good else 'FAIL'}")
            ok = ok and good

    # A 0-dimensional array (scalar)
    s0 = np.array(3.25)
    p0 = os.path.join(tmp, "nd0.zarr")
    cppzarr.write_zarr(p0, s0)
    b0 = cppzarr.read_zarr(p0)
    b0c = cppzarr.read_zarr(p0, order='C')
    good = b0.shape == () and b0.dtype == s0.dtype and b0 == s0 and b0c.shape == () and b0c == s0
    print(f"0D               {'OK' if good else 'FAIL'}")
    ok = ok and good

    # Many dimensions (NumPy 1 allows up to 32, NumPy 2 up to 64), both orders
    nd = 40 if int(np.__version__.split('.')[0]) >= 2 else 30
    shp = [1] * nd
    shp[1], shp[nd // 2], shp[-1] = 5, 3, 4
    chks = [1] * nd
    chks[1], chks[nd // 2], chks[-1] = 2, 2, 3
    data = rng.integers(0, 60000, size=shp).astype(np.uint16)
    for order in "FC":
        path = os.path.join(tmp, f"nd{nd}_{order}.zarr")
        cppzarr.write_zarr(path, data, order=order, chunks=chks)
        s = [0] * nd
        s[1] = 1
        e = list(shp)
        e[-1] = 3
        region = tuple(slice(si, ei) for si, ei in zip(s, e))
        good = np.array_equal(cppzarr.read_zarr(path), data) and np.array_equal(cppzarr.read_zarr(path, s, e), data[region])
        print(f"{nd}D      {order}         {'OK' if good else 'FAIL'}")
        ok = ok and good

    # Memory layouts: write_zarr reads C-order and F-order arrays and strided views
    # in place (reversed axes are copied first); read_zarr returns the file's own
    # order by default, or the order asked for; full reads, region reads and crop writes
    for shp, chks in [((300, 170), [128, 64]), ((40, 24, 18), [16, 16, 16]), ((5, 30, 40, 50), [2, 16, 16, 32])]:
        base = rng.integers(0, 60000, size=shp).astype(np.uint16)
        perm = (1, 0) + tuple(range(2, len(shp)))
        layouts = {'C': base, 'F': np.asfortranarray(base),
                   'strided': np.repeat(base, 2, axis=0)[::2],
                   'permuted': np.ascontiguousarray(base.transpose(perm)).transpose(perm),
                   'reversed': base[::-1]}
        s = [n // 4 for n in shp]
        e = [max(si + 1, 3 * n // 4) for si, n in zip(s, shp)]
        region = tuple(slice(si, ei) for si, ei in zip(s, e))
        for zorder in "FC":
            for name, data in layouts.items():
                path = os.path.join(tmp, f"layout_{len(shp)}d_{zorder}_{name}.zarr")
                cppzarr.write_zarr(path, data, order=zorder, chunks=chks)
                back = cppzarr.read_zarr(path)
                f_back, c_back = cppzarr.read_zarr(path, order='F'), cppzarr.read_zarr(path, order='C')
                good = (np.array_equal(back, data) and back.flags[f'{zorder}_CONTIGUOUS'] and
                        np.array_equal(f_back, data) and f_back.flags['F_CONTIGUOUS'] and
                        np.array_equal(c_back, data) and c_back.flags['C_CONTIGUOUS'])
                for o in (None, 'F', 'C'):
                    sub = cppzarr.read_zarr(path, s, e, order=o)
                    good = good and np.array_equal(sub, data[region]) and sub.flags[f'{o or zorder}_CONTIGUOUS']
                patch = (data[region] // 2).astype(np.uint16)
                cppzarr.write_zarr(path, patch, start_coords=s, end_coords=e)
                exp = np.array(data)
                exp[region] = patch
                good = good and np.array_equal(cppzarr.read_zarr(path, order='C'), exp)
                print(f"{len(shp)}D {zorder}-order zarr, {name:8s} input  {'OK' if good else 'FAIL'}")
                ok = ok and good
    try:
        cppzarr.read_zarr(path, order='X')
        good = False
    except Exception:
        good = True
    print(f"invalid order rejected  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # A chunk rewritten as all zeros reads back as zeros (its old file is removed)
    zr = os.path.join(tmp, "zero_rewrite.zarr")
    d = rng.integers(1, 1000, size=(40, 24, 18)).astype(np.uint16)
    cppzarr.write_zarr(zr, d, chunks=[16, 16, 16])
    cppzarr.write_zarr(zr, np.zeros_like(d), chunks=[16, 16, 16])
    good = not cppzarr.read_zarr(zr).any()
    print(f"zero rewrite     {'OK' if good else 'FAIL'}")
    ok = ok and good

    # 3-value coordinates and chunks keep working on a 2D array
    d2 = rng.integers(0, 60000, size=(70, 45)).astype(np.uint16)
    p2 = os.path.join(tmp, "nd2_3value_args.zarr")
    cppzarr.write_zarr(p2, d2, chunks=[32, 16, 16])
    good = np.array_equal(cppzarr.read_zarr(p2, [3, 5, 0], [40, 30, 1]), d2[3:40, 5:30])
    print(f"2D 3-value args  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # Test arrays written by zarr-python 3 and TensorStore (tests/test_arrays): Zarr v3
    # arrays, and v2 arrays with codecs and fill values cpp-zarr does not write itself.
    # Reads in every order and a region read match what zarr-python reads; arrays
    # cpp-zarr cannot read are rejected
    v3dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests', 'test_arrays')
    if not os.path.isfile(os.path.join(v3dir, 'arrays.json')):
        # made by tests/make_test_arrays.py; CI makes them and requires them
        required = bool(os.environ.get('CPPZARR_REQUIRE_TEST_ARRAYS'))
        print(f"test arrays not found, {'FAIL' if required else 'skipped'} (make them with tests/make_test_arrays.py)")
        ok = ok and not required
    else:
        with open(os.path.join(v3dir, 'arrays.json')) as f:
            fixtures = json.load(f)['arrays']
        # (bfloat16 arrays need ml_dtypes)
        def fixture_dtype(fx):
            return np.dtype(ml_dtypes.bfloat16) if fx['dtype'] == 'bfloat16' else np.dtype(fx['dtype'])
        if ml_dtypes is None:
            skipped = [fx['name'] for fx in fixtures if fx.get('dtype') == 'bfloat16']
            fixtures = [fx for fx in fixtures if fx.get('dtype') != 'bfloat16']
            if skipped:
                print(f"bfloat16 test arrays skipped (no ml_dtypes): {', '.join(skipped)}")
        for fx in fixtures:
            path = os.path.join(v3dir, fx['name'] + '.zarr')
            if 'error' in fx:
                try:
                    cppzarr.read_zarr(path)
                    good = False
                except Exception as e:
                    good = fx['error'] in str(e)
                print(f"test array {fx['name']:36s} rejected  {'OK' if good else 'FAIL'}")
                ok = ok and good
                continue
            exp = np.fromfile(os.path.join(v3dir, fx['name'] + '.bin'), dtype=fixture_dtype(fx)).reshape(fx['shape'])
            good = True
            for o in (None, 'F', 'C'):
                a = cppzarr.read_zarr(path, order=o)
                good = good and same(a, exp)
            if exp.ndim:
                s = [1 if n > 2 else 0 for n in exp.shape]
                e = [n - 1 if n > 2 else n for n in exp.shape]
                region = tuple(slice(a, b) for a, b in zip(s, e))
                good = good and same(cppzarr.read_zarr(path, s, e), exp[region])
            print(f"test array {fx['name']:36s}           {'OK' if good else 'FAIL'}")
            ok = ok and good
        # Writes into copies of them: a region, then the whole array (as the array's
        # own type), read back by cpp-zarr and, when installed, zarr-python; arrays in
        # the opposite byte order are refused. Then the v2 ones converted to Zarr v3
        # (numcodecs zlib cannot be) read the same.
        for fx in fixtures:
            if 'error' in fx:
                continue
            exp = np.fromfile(os.path.join(v3dir, fx['name'] + '.bin'), dtype=fixture_dtype(fx)).reshape(fx['shape'])
            copy = os.path.join(tmp, 'ta_' + fx['name'] + '.zarr')
            shutil.copytree(os.path.join(v3dir, fx['name'] + '.zarr'), copy)
            meta_file = os.path.join(copy, 'zarr.json')
            # (Zarr v3: a bytes codec in big-endian order; v2: a ">" dtype)
            big_endian = (os.path.isfile(meta_file) and '"endian": "big"' in json.dumps(load_json(meta_file))) or \
                (os.path.isfile(os.path.join(copy, '.zarray')) and str(load_json(os.path.join(copy, '.zarray'))['dtype']).startswith('>'))
            good = True
            try:
                if exp.ndim:
                    s = [1 if n > 2 else 0 for n in exp.shape]
                    e = [n - 1 if n > 2 else n for n in exp.shape]
                    region = tuple(slice(a, b) for a, b in zip(s, e))
                    patch = values_like(rng, exp[region])
                    cppzarr.write_zarr(copy, patch, start_coords=s, end_coords=e)
                    exp[region] = patch
                    good = good and same(cppzarr.read_zarr(copy), exp) and same(zarr_read(copy), exp) and same(ts_read(copy), exp)
                whole = values_like(rng, exp)
                cppzarr.write_zarr(copy, whole, start_coords=[0] * exp.ndim, end_coords=list(exp.shape))
                good = good and same(cppzarr.read_zarr(copy), whole) and same(zarr_read(copy), whole) and \
                    same(ts_read(copy), whole) and not big_endian
                if fx['name'].startswith('v2_'):
                    try:
                        cppzarr.convert_to_v3(copy)
                        good = good and 'zlib' not in fx['name'] and os.path.isfile(os.path.join(copy, 'zarr.json')) and \
                            same(cppzarr.read_zarr(copy), whole) and same(zarr_read(copy), whole)
                    except Exception as e:
                        good = good and 'zlib' in fx['name'] and 'Zarr v3' in str(e)
            except Exception as e:
                good = big_endian and 'byte order' in str(e)
            print(f"writes into test array {fx['name']:36s} {'OK' if good else 'FAIL'}")
            ok = ok and good

    # Zarr v3 writing: every dtype and compressor; C order and c/0/0/0 chunk keys by
    # default (F order and other separators when asked); read back by cpp-zarr and,
    # when installed, by zarr-python and TensorStore
    for dt in dtypes:
        data = values_like(rng, np.zeros(shape, dt))
        for cname, order in [("zstd", None), ("lz4", "F"), ("gzip", None), ("none", "F"), ("zlib", None)]:
            path = os.path.join(tmp, f"v3_{np.dtype(dt).name}_{cname}_{order}.zarr")
            cppzarr.write_zarr(path, data, cname=cname, order=order, chunks=chunks, zarr_format=3)
            back = cppzarr.read_zarr(path)
            meta = load_json(os.path.join(path, 'zarr.json'))
            good = (np.array_equal(back, data) and back.flags[f'{order or "C"}_CONTIGUOUS'] and
                    not os.path.exists(os.path.join(path, '.zarray')) and os.path.isfile(os.path.join(path, 'c', '0', '0', '0')) and
                    meta['zarr_format'] == 3 and same(zarr_read(path), data) and same(ts_read(path), data))
            print(f"v3 {np.dtype(dt).name:8s} {cname:5s} {order or 'C'}  {'OK' if good else 'FAIL'}")
            ok = ok and good

    # Shards (the shard shape; chunks are the inner chunks), crop writes into them, and
    # into unsharded arrays; regions that are not chunk-aligned; '.' chunk keys
    for shards, sep, order in [([32, 16, 18], None, None), ([16, 32, 18], '.', 'F'), (None, '.', None)]:
        data = rng.integers(0, 60000, size=(70, 45, 33)).astype(np.uint16)
        path = os.path.join(tmp, f"v3_shards_{shards}_{order}.zarr")
        cppzarr.write_zarr(path, data, chunks=[16, 16, 9] if shards else [16, 8, 9], shards=shards, zarr_format=3,
                           dimension_separator=sep, order=order)
        good = np.array_equal(cppzarr.read_zarr(path), data)
        for s, e in [([5, 7, 3], [61, 40, 29]), ([64, 32, 30], [70, 45, 33]), ([0, 0, 0], [16, 16, 9])]:
            region = tuple(slice(a, b) for a, b in zip(s, e))
            patch = rng.integers(0, 60000, size=[b - a for a, b in zip(s, e)]).astype(np.uint16)
            cppzarr.write_zarr(path, patch, start_coords=s, end_coords=e)
            data[region] = patch
            good = good and np.array_equal(cppzarr.read_zarr(path), data) and np.array_equal(cppzarr.read_zarr(path, s, e), patch)
        good = good and same(zarr_read(path), data) and same(ts_read(path), data)
        print(f"v3 shards={shards} sep={sep} order={order}  {'OK' if good else 'FAIL'}")
        ok = ok and good

    # Shards of arrays with more than three dimensions keep every axis's shard and
    # inner chunk size
    d4 = rng.integers(0, 60000, size=(6, 8, 10, 12, 14)).astype(np.uint16)
    p4 = os.path.join(tmp, "v3_shards_5d.zarr")
    cppzarr.write_zarr(p4, d4, chunks=[2, 3, 4, 5, 6], shards=[4, 6, 8, 10, 12], zarr_format=3)
    meta = load_json(os.path.join(p4, 'zarr.json'))
    good = (meta['chunk_grid']['configuration']['chunk_shape'] == [4, 6, 8, 10, 12] and
            meta['codecs'][0]['configuration']['chunk_shape'] == [2, 3, 4, 5, 6] and
            np.array_equal(cppzarr.read_zarr(p4), d4) and same(zarr_read(p4), d4) and same(ts_read(p4), d4))
    print(f"v3 5D shards  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # Writing a region into an existing array converts the data to the array's type,
    # as the MATLAB writer does (matlab_cast); data in the other byte order is written correctly
    good = True
    for zf, atype, dtype in [(2, np.uint16, np.float32), (3, np.float32, np.int64), (3, np.uint8, np.int32),
                             (3, np.int16, np.dtype('>i2')), (2, np.float64, np.dtype('>f4')),
                             (3, np.float16, np.float64), (2, np.complex64, np.float32), (3, np.complex128, np.complex64),
                             (2, np.bool_, np.uint8), (3, np.float16, np.dtype('>f2'))]:
        # (no "<" or ">" in file names: Windows does not allow them)
        big = '_big_endian' if np.dtype(dtype).byteorder == '>' else ''
        path = os.path.join(tmp, f"convert_v{zf}_{np.dtype(atype).name}_{np.dtype(dtype).name}{big}.zarr")
        base = rng.integers(0, 200, size=(40, 24, 18)).astype(atype)
        cppzarr.write_zarr(path, base, chunks=[16, 16, 16], zarr_format=zf)
        patch = (rng.random((10, 9, 8)) * 200).astype(dtype)
        cppzarr.write_zarr(path, patch, start_coords=[3, 5, 7], end_coords=[13, 14, 15])
        exp = base.copy()
        exp[3:13, 5:14, 7:15] = matlab_cast(patch, atype)
        back = cppzarr.read_zarr(path)
        good = good and back.dtype == np.dtype(atype) and np.array_equal(back, exp) and same(zarr_read(path), exp)
    for dtype in ('>u2', '>i4', '>f8'):
        path = os.path.join(tmp, f"big_endian_{dtype[1:]}.zarr")
        d = np.arange(-50, 950).reshape(10, 100).astype(dtype) if dtype[1] != 'u' else np.arange(1000).reshape(10, 100).astype(dtype)
        cppzarr.write_zarr(path, d)
        back = cppzarr.read_zarr(path)
        good = good and back.dtype == d.dtype.newbyteorder('=') and np.array_equal(back, d)
    # (the module's own write function refuses data of another type than the array's)
    try:
        from cppzarr.cppzarr import pybind11_write_zarr
        pybind11_write_zarr(path, np.zeros((2, 2), np.float32), [0, 0], [2, 2], 'zstd', 1, 'F', [64, 64], '.', True, 2, [])
        good = False
    except Exception as e:
        good = good and 'does not match' in str(e)
    print(f"data converted to the array's type  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # The conversion's edge cases, through region writes, as the MATLAB writer converts them (rounding halves away
    # from zero, and 0.49999999999999994 to 0; saturating, also at the 64-bit limits; NaN to 0; any nonzero value
    # true), from strided views and F-order data too; complex data refused for real arrays
    good, bad = True, []
    third = 1 / 3
    cases = [(np.uint16, np.array([2.5, -1, 70000, np.nan, 65535.6, 0.5, -0.5, 1.5, -2.5, 0.49999999999999994, np.inf, -np.inf]),
              [3, 0, 65535, 0, 65535, 1, 0, 2, 0, 0, 65535, 0]),
             (np.int8, np.array([2.5, -1, 70000, np.nan, 65535.6, 0.5, -0.5, 1.5, -2.5, 0.49999999999999994, -129.5, 126.5]),
              [3, -1, 127, 0, 127, 1, -1, 2, -3, 0, -128, 127]),
             (np.int64, np.array([9.3e18, -9.3e18, 2.0 ** 62, np.nan, np.inf, -np.inf, 4611686018427387904.5, -2.5]),
              [2 ** 63 - 1, -2 ** 63, 2 ** 62, 0, 2 ** 63 - 1, -2 ** 63, 2 ** 62, -3]),
             (np.uint64, np.array([1.9e19, -1.0, 2.0 ** 63, 0.5, 1.8446744073709552e19]), [2 ** 64 - 1, 0, 2 ** 63, 1, 2 ** 64 - 1]),
             (np.int8, np.array([-2 ** 63, -1, 0, 2 ** 63 - 1], np.int64), [-128, -1, 0, 127]),
             (np.uint32, np.array([-2 ** 63, -1, 0, 2 ** 63 - 1], np.int64), [0, 0, 0, 2 ** 32 - 1]),
             (np.int64, np.array([2 ** 64 - 1, 2 ** 63, 5], np.uint64), [2 ** 63 - 1, 2 ** 63 - 1, 5]),
             (np.int16, np.array([2 ** 64 - 1, 2 ** 63, 5], np.uint64), [32767, 32767, 5]),
             (np.int32, np.array([1.5, 2.5, -1.5, 3.4e38, -3.4e38], np.float32), [2, 3, -2, 2 ** 31 - 1, -2 ** 31]),
             (np.uint8, np.array([1.5, 300, -7, 254.5], np.float16), [2, 255, 0, 255]),
             (np.bool_, np.array([0.0, -0.0, 0.1, np.nan, -3]), [False, False, True, True, True]),
             (np.float32, np.array([True, False]), [1.0, 0.0]),
             (np.float16, np.array([third, 65520.0, 1e-8, -2.5]), np.array([third, 65520.0, 1e-8, -2.5]).astype(np.float16)),
             (np.float32, np.array([third, 1e300]), np.array([third, 1e300]).astype(np.float32))]
    if ml_dtypes is not None:
        bf = np.dtype(ml_dtypes.bfloat16)
        cases.append((bf, np.array([third, 1.00390625, -3.0e38]), np.array([third, 1.00390625, -3.0e38]).astype(np.float32).astype(bf)))
    for k, (atype, vals, want) in enumerate(cases):
        want = np.asarray(want, dtype=atype)
        n = len(vals)
        path = os.path.join(tmp, f"cast_{k}.zarr")
        cppzarr.write_zarr(path, np.zeros((n, 3), atype), chunks=[4, 2], zarr_format=2 + k % 2)
        src = np.stack([vals, vals[::-1], vals], axis=1)
        if k % 3 == 1:
            src = np.asfortranarray(src)
        elif k % 3 == 2:
            src = np.stack([vals, vals * 0, vals[::-1], vals * 0, vals], axis=1)[:, ::2]   # (a strided view)
        cppzarr.write_zarr(path, src, start_coords=[0, 0], end_coords=[n, src.shape[1]])
        back = cppzarr.read_zarr(path)
        exp = np.stack([want, want[::-1], want], axis=1)
        good_k = back.dtype == np.dtype(atype) and back.tobytes(order='C') == exp.tobytes(order='C') \
            and np.array_equal(back, matlab_cast(src, atype), equal_nan=back.dtype.kind == 'f')
        if not good_k:
            bad.append(f'{np.dtype(atype).name} from {vals.dtype.name}: {back[:, 0].tolist()} (want {want.tolist()})')
        good = good and good_k
    try:
        path = os.path.join(tmp, "cast_complex.zarr")
        cppzarr.write_zarr(path, np.zeros((4, 4), np.uint16), chunks=[4, 4])
        cppzarr.write_zarr(path, np.ones((2, 2), np.complex64), start_coords=[0, 0], end_coords=[2, 2])
        good = False
        bad.append('complex data written into a uint16 array')
    except Exception as e:
        good = good and 'complex' in str(e)
    print(f"values converted as MATLAB converts them  {'OK' if good else 'FAIL'}" + ('' if good else f" ({'; '.join(bad)})"))
    ok = ok and good

    # sparse: by default all-zero chunks are not written (and an existing file of one is deleted); with
    # sparse=False they are, as the MATLAB writer's 'sparse', false writes them. uuid=False writes the same files
    # (in place, without temporary names)
    def chunk_count(p):
        return sum(len([f for f in fs if f not in ('.zarray', 'zarr.json', '.zattrs')]) for _, _, fs in os.walk(p))
    good = True
    for zf, sep in ((2, '.'), (3, '/')):
        z = np.zeros((32, 32, 10), np.uint16, order='F')
        ps, pf = os.path.join(tmp, f"sparse_v{zf}.zarr"), os.path.join(tmp, f"nonsparse_v{zf}.zarr")
        cppzarr.write_zarr(ps, z, order='F', chunks=[16, 16, 5], dimension_separator=sep, zarr_format=zf)
        cppzarr.write_zarr(pf, z, order='F', chunks=[16, 16, 5], dimension_separator=sep, zarr_format=zf, sparse=False)
        good = good and chunk_count(ps) == 0 and chunk_count(pf) == 8 and np.array_equal(cppzarr.read_zarr(pf), z) \
            and np.array_equal(cppzarr.read_zarr(ps), z) and same(zarr_read(pf), z)
        # a region of zeros over a chunk with values: its file deleted, or kept and written with zeros
        d = rng.integers(1, 100, size=(32, 32, 10)).astype(np.uint16)
        for p, sp, files in ((ps, True, 7), (pf, False, 8)):
            cppzarr.write_zarr(p, d, order='F', chunks=[16, 16, 5], dimension_separator=sep, zarr_format=zf, sparse=sp)
            cppzarr.write_zarr(p, np.zeros((16, 16, 5), np.uint16), start_coords=[0, 0, 0], end_coords=[16, 16, 5], sparse=sp)
            exp = d.copy()
            exp[:16, :16, :5] = 0
            good = good and chunk_count(p) == files and np.array_equal(cppzarr.read_zarr(p), exp)
    d = rng.integers(0, 1000, size=(40, 24, 18)).astype(np.uint16)
    pu, pn = os.path.join(tmp, "with_uuid.zarr"), os.path.join(tmp, "no_uuid.zarr")
    for p, u in ((pu, True), (pn, False)):
        cppzarr.write_zarr(p, d, chunks=[16, 16, 16], uuid=u, zarr_format=3, shards=[32, 32, 32])
        cppzarr.write_zarr(p, d[:5, :5, :5][::-1].copy(), start_coords=[2, 2, 2], end_coords=[7, 7, 7], uuid=u)
    files = lambda p: sorted((os.path.relpath(os.path.join(r, f), p), open(os.path.join(r, f), 'rb').read())
                             for r, _, fs in os.walk(p) for f in fs)
    good = good and files(pu) == files(pn) and np.array_equal(cppzarr.read_zarr(pn), cppzarr.read_zarr(pu))
    print(f"sparse=False writes all-zero chunks, uuid=False the same files  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # create_zarr: the metadata write_zarr writes for data of that shape and type, and no chunk files; the array
    # reads as zeros and regions written into it fill it; shards need Zarr v3
    good, bad = True, []
    combos = [dict(), dict(zarr_format=3), dict(zarr_format=3, shards=[32, 32, 16], chunks=[16, 16, 8]),
              dict(order='C', dimension_separator='.', cname='lz4', clevel=5, chunks=[8, 16, 4]),
              dict(zarr_format=3, order='F', cname='zlib', chunks=[40, 24, 18])]
    for k, opts in enumerate(combos):
        for dt in [np.uint16, np.float32, np.bool_, np.int8, np.complex64] + ([ml_dtypes.bfloat16] if ml_dtypes is not None else []):
            name = np.dtype(dt).name
            pc, pw = os.path.join(tmp, f"created_{k}_{name}.zarr"), os.path.join(tmp, f"written_{k}_{name}.zarr")
            cppzarr.create_zarr(pc, (40, 24, 18), dt if k % 2 else name, **opts)
            cppzarr.write_zarr(pw, np.zeros((40, 24, 18), dt), **opts)
            meta = '.zarray' if os.path.isfile(os.path.join(pw, '.zarray')) else 'zarr.json'
            same_meta = load_json(os.path.join(pc, meta)) == load_json(os.path.join(pw, meta))
            empty = chunk_count(pc) == 0 and np.array_equal(cppzarr.read_zarr(pc), np.zeros((40, 24, 18), dt))
            part = values_like(rng, np.zeros((7, 9, 5), dt))
            cppzarr.write_zarr(pc, part, start_coords=[3, 4, 5], end_coords=[10, 13, 10])
            exp = np.zeros((40, 24, 18), dt)
            exp[3:10, 4:13, 5:10] = part
            filled = np.array_equal(cppzarr.read_zarr(pc), exp)
            if not (same_meta and empty and filled):
                bad.append(f'{k} {name}: metadata {same_meta}, empty {empty}, filled {filled}')
            good = good and same_meta and empty and filled
    for args, kw, words in [((os.path.join(tmp, 'cz_bad1.zarr'), (8, 8), 'uint16'), dict(shards=[8, 8], zarr_format=2), 'zarr_format=3'),
                            ((os.path.join(tmp, 'cz_bad2.zarr'), (8, 8), 'float128'), {}, 'data type'),
                            ((os.path.join(tmp, 'cz_bad3.zarr'), (8, 8), 'uint16'), dict(chunks=[4]), 'chunks')]:
        try:
            cppzarr.create_zarr(*args, **kw)
            good = False
            bad.append(f'{args[0]} not refused')
        except Exception as e:
            good = good and (words in str(e) or 'Unsupported' in str(e))
    print(f"create_zarr  {'OK' if good else 'FAIL'}" + ('' if good else f" ({'; '.join(bad)})"))
    ok = ok and good

    # zstd 1.6.0 (CVE-2026-124851): a chunk of the zstd codec itself (not blosc) decoded a part at a time,
    # whose frame declares a window smaller than its matches reach, is reported. Older versions decoded such a
    # frame from bytes the decoder still held from earlier in it, and a frame made for that could copy bytes
    # of earlier chunks, or never written, into the output with no error. The chunk (16 MiB of random values
    # repeating every 192 KiB, so that its matches reach 192 KiB back) is rewritten without its content size,
    # with a window of 128 KiB: once the decoder's buffer has turned round its matches reach beyond the window.
    # (The buffer is the size the biggest frame its thread decoded before needed, and turns round only in a
    # bigger frame: hence 16 MiB. And three chunks: fewer chunks than a quarter of the threads are decoded
    # whole, each in one call, which reads only what that call wrote.) With a window of 256 KiB, which holds
    # its matches, it reads right.
    good, why = True, []
    zshape = (256, 256, 384)
    period = 98304
    flat = np.empty(256 * 256 * 384, np.uint16)
    flat[:period] = np.random.default_rng(20261201).integers(0, 65536, size=period, dtype=np.uint16)
    flat[period:] = np.resize(flat[:period], flat.size - period)
    zdata = flat.reshape(zshape, order='F')

    def zstd_window_array(name, window_log):
        p = os.path.join(tmp, name)
        cppzarr.create_zarr(p, zshape, np.uint16, chunks=[256, 256, 128], order='F')
        meta = load_json(os.path.join(p, '.zarray'))
        meta['compressor'] = {'id': 'zstd', 'level': 3}
        with open(os.path.join(p, '.zarray'), 'w') as f:
            json.dump(meta, f)
        cppzarr.write_zarr(p, zdata, start_coords=[0, 0, 0], end_coords=list(zshape))
        for k in range(3):
            chunk = os.path.join(p, '0', '0', str(k))
            with open(chunk, 'rb') as f:
                frame = f.read()
            if frame[:4] != b'\x28\xb5\x2f\xfd':
                raise Exception(f'{name}: the chunk is not a zstd frame (starts {frame[:4].hex()})')
            # (the frame header: no content size, a window descriptor of 2^window_log bytes)
            d = frame[4]
            single = bool(d & 0x20)
            did = [0, 1, 2, 4][d & 3]
            fcs = (1 if single else 0) if d >> 6 == 0 else 1 << (d >> 6)
            at = 5 if single else 6
            with open(chunk, 'wb') as f:
                f.write(frame[:4] + bytes([d & 0x07, (window_log - 10) << 3]) + frame[at:at + did] + frame[at + did + fcs:])
        return p

    narrow, wide = zstd_window_array('zstd_window_128k.zarr', 17), zstd_window_array('zstd_window_256k.zarr', 18)
    for threads in (1, 8):
        for end in (list(zshape), [256, 256, 296]):
            # (into a new array, and into out=, whose errors carry the library's message)
            for into in (None, np.empty(end, np.uint16, order='F')):
                try:
                    back = cppzarr.read_zarr(narrow, start_coords=[0, 0, 0], end_coords=end, num_threads=threads, out=into)
                    good = False
                    why.append(f'the 128 KiB window read did not fail ({threads} threads, to {end}, out={into is not None}; '
                               f'{"returned the data" if np.array_equal(back, zdata[:, :, :end[2]]) else "other values"})')
                except Exception as e:
                    if into is not None and 'Decompression error' not in str(e):
                        good = False
                        why.append(f'not a decompression error: {e}')
            try:
                back = cppzarr.read_zarr(wide, start_coords=[0, 0, 0], end_coords=end, num_threads=threads)
                if not np.array_equal(back, zdata[:, :, :end[2]]):
                    good = False
                    why.append(f'the 256 KiB window read wrong ({threads} threads, to {end})')
            except Exception as e:
                good = False
                why.append(f'the 256 KiB window read failed ({threads} threads, to {end}): {e}')
    print(f"a zstd chunk whose matches reach beyond its frame's window is reported (zstd 1.6.0)  {'OK' if good else 'FAIL'}"
          + ('' if good else f" ({'; '.join(why)})"))
    ok = ok and good

    # The format of an existing array is kept: writes default to it, a crop write
    # cannot change it, and a v2 write over a v3 array is refused. shards needs Zarr
    # v3 and a multiple of the inner chunk shape. A v2 array converted to v3 reads the
    # same, keeps its attributes, and can be written.
    d = rng.integers(0, 60000, size=(40, 24, 18)).astype(np.uint16)
    p3 = os.path.join(tmp, "v3_kept.zarr")
    cppzarr.write_zarr(p3, d, zarr_format=3)
    cppzarr.write_zarr(p3, d[::-1].copy())
    good = os.path.isfile(os.path.join(p3, 'zarr.json')) and np.array_equal(cppzarr.read_zarr(p3), d[::-1])
    cppzarr.write_zarr(p3, d[:4, :4, :4], start_coords=[1, 1, 1], end_coords=[5, 5, 5])
    exp = d[::-1].copy()
    exp[1:5, 1:5, 1:5] = d[:4, :4, :4]
    good = good and np.array_equal(cppzarr.read_zarr(p3), exp) and not os.path.exists(os.path.join(p3, '.zarray'))
    for kwargs in [dict(zarr_format=2, start_coords=[0, 0, 0], end_coords=[4, 4, 4]), dict(zarr_format=2),
                   dict(shards=[8, 8, 8], zarr_format=2), dict(shards=[24, 24, 24], chunks=[16, 16, 16], zarr_format=3)]:
        try:
            data = d[:4, :4, :4] if 'start_coords' in kwargs else d
            cppzarr.write_zarr(p3 if kwargs.get('zarr_format') != 3 else p3 + '_new', data, **kwargs)
            good = False
        except Exception as e:
            good = good and any(w in str(e) for w in ('Zarr v3', 'zarr_format=3', 'multiple'))
    good = good and np.array_equal(cppzarr.read_zarr(p3), exp)
    # (metadata files end their lines with LF alone, on Windows too: read as bytes)
    def lf_only(f):
        with open(f, 'rb') as h:
            b = h.read()
        return len(b) > 0 and b'\r' not in b and b.endswith(b'\n')
    good = good and lf_only(os.path.join(p3, 'zarr.json'))
    p2 = os.path.join(tmp, "v2_to_v3.zarr")
    cppzarr.write_zarr(p2, d, chunks=[16, 16, 8])
    good = good and lf_only(os.path.join(p2, '.zarray'))
    with open(os.path.join(p2, '.zattrs'), 'w') as f:
        json.dump({'units': 'um'}, f)
    cppzarr.convert_to_v3(p2)
    meta = load_json(os.path.join(p2, 'zarr.json'))
    good = good and lf_only(os.path.join(p2, 'zarr.json')) and meta['attributes'] == {'units': 'um'} and not os.path.exists(os.path.join(p2, '.zarray')) and \
        np.array_equal(cppzarr.read_zarr(p2), d) and cppzarr.read_zarr(p2).flags['F_CONTIGUOUS'] and same(zarr_read(p2), d)
    cppzarr.write_zarr(p2, d[:4, :4, :4], start_coords=[1, 1, 1], end_coords=[5, 5, 5])
    exp = d.copy()
    exp[1:5, 1:5, 1:5] = d[:4, :4, :4]
    good = good and np.array_equal(cppzarr.read_zarr(p2), exp) and same(zarr_read(p2), exp)
    try:
        cppzarr.convert_to_v3(p2)
        good = False
    except Exception as e:
        good = good and 'not a Zarr v2 array' in str(e)
    print(f"v3 existing arrays and conversion  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # Reading into an array (out=): the region's values, and the fill value where chunks
    # (or a shard's inner chunks, or whole shards) are missing, whatever out held; out
    # of another shape, type or layout is refused. num_threads: the same values.
    good = True
    for zf, shards, dt in [(2, None, np.uint16), (3, None, np.float32), (3, [32, 32, 16], np.float32), (3, [32, 32, 16], np.complex64)]:
        p = os.path.join(tmp, f"out_{zf}_{shards}_{np.dtype(dt).name}.zarr")
        d = values_like(rng, np.zeros((70, 45, 33), dt))
        cppzarr.write_zarr(p, d, chunks=[16, 16, 8], zarr_format=zf, shards=shards)
        meta_file = os.path.join(p, 'zarr.json' if zf == 3 else '.zarray')
        meta = load_json(meta_file)
        meta['fill_value'] = 7 if dt == np.uint16 else ([1.5, 'NaN'] if dt == np.complex64 else 'NaN')
        with open(meta_file, 'w') as f:
            json.dump(meta, f)
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f not in ('zarr.json', '.zarray'))
        for f in files[::3]:
            os.remove(f)
        ref = cppzarr.read_zarr(p)
        for order in 'CF':
            for s, e in [([0, 0, 0], [70, 45, 33]), ([5, 7, 3], [61, 40, 29])]:
                region = tuple(slice(a, b) for a, b in zip(s, e))
                o = np.empty([b - a for a, b in zip(s, e)], dtype=dt, order=order)
                o[...] = 123
                got = cppzarr.read_zarr(p, s, e, out=o, num_threads=3)
                good = good and got is o and same(o, ref[region]) and same(cppzarr.read_zarr(p, s, e, num_threads=1), ref[region])
    p = os.path.join(tmp, "out_2_None_uint16.zarr")
    for bad, what in [(np.empty((70, 45, 33), np.float32), 'data type'), (np.empty((70, 45, 32), np.uint16), 'shape'),
                      (np.empty((70, 45, 33), np.uint16)[:, :, ::-1], 'positive')]:
        try:
            cppzarr.read_zarr(p, out=bad)
            good = False
        except Exception as e:
            good = good and what in str(e)
    for bad in (0, -1, 1.5):
        try:
            cppzarr.read_zarr(p, num_threads=bad)
            good = False
        except Exception as e:
            good = good and 'num_threads' in str(e)
    try:
        cppzarr.read_zarr(p, order='C', out=np.empty((70, 45, 66), np.uint16)[:, :, ::2])
        good = False
    except Exception as e:
        good = good and 'C-contiguous' in str(e)
    print(f"reading into arrays, and num_threads  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # Outputs of 4 MiB or more that the library makes (on Linux, up to 32 MiB, in mappings of its own, which it
    # may keep for later outputs of their size with what the last one held: see CPPZARR_OUTPUTS below): the region's
    # values, and the fill value (7, and 0) where chunks, or inner chunks of a shard, are missing, whatever
    # the memory held (every array is overwritten before it is freed), in both orders, by read_zarr and
    # read_zarr_batch, as read into out=; writable; a read that fails after its output was made raises, and
    # the reads after it are right
    good = True
    for zf, shards in ((2, None), (3, None), (3, [1, 512, 512])):
        for fill in (7, 0):
            p = os.path.join(tmp, f"big_out_{zf}_{1 if shards else 0}_{fill}.zarr")
            d = values_like(rng, np.zeros((3, 1100, 1024), np.uint16))
            # (chunks of zeros are left out when written; and every fourth file is removed: chunks, shards)
            d[:, 256:512, 256:768] = 0
            d[1, 768:1024, :] = 0
            cppzarr.write_zarr(p, d, chunks=[1, 128, 128] if shards else [1, 256, 256], zarr_format=zf, shards=shards)
            meta_file = os.path.join(p, 'zarr.json' if zf == 3 else '.zarray')
            meta = load_json(meta_file)
            meta['fill_value'] = fill
            with open(meta_file, 'w') as f:
                json.dump(meta, f)
            files = sorted(os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f not in ('zarr.json', '.zarray'))
            for f in files[::4]:
                os.remove(f)
            # (what the array reads as: put together from reads of regions under 4 MiB, whose outputs are made
            # as before)
            ref = np.empty(d.shape, np.uint16)
            for t in range(3):
                for y in (0, 550):
                    ref[t, y:y + 550] = cppzarr.read_zarr(p, [t, y, 0], [t + 1, y + 550, 1024], num_threads=1)[0]
            good = good and (fill == 0 or bool(np.any(ref == 7))) and not same(ref, d)
            for order in 'CF':
                for s, e in [([0, 0, 0], [3, 1100, 1024]), ([1, 3, 5], [3, 1100, 1024])]:
                    exp = np.array(ref[tuple(slice(a, b) for a, b in zip(s, e))], order=order)
                    o = np.empty(exp.shape, dtype=np.uint16, order=order)
                    o[...] = 123
                    good = good and same(cppzarr.read_zarr(p, s, e, order=order, out=o), exp)
                    for _ in range(3):
                        a = cppzarr.read_zarr(p, s, e, order=order, num_threads=4)
                        good = good and a.nbytes >= (4 << 20) and same(a, exp) and a.flags.writeable
                        good = good and (a.flags.c_contiguous if order == 'C' else a.flags.f_contiguous)
                        a[...] = 0xABCD
                        del a
                    bs = cppzarr.read_zarr_batch([(p, s, e)] * 6, order=order, num_threads=3)
                    good = good and all(same(b, exp) for b in bs)
                    for b in bs:
                        b[...] = 0xABCD
                    del bs, b
    pb = os.path.join(tmp, "big_out_bad.zarr")
    cppzarr.write_zarr(pb, values_like(rng, np.zeros((3, 1100, 1024), np.uint16)), chunks=[1, 256, 256])
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(pb) for f in fs if f != '.zarray')
    with open(files[1], 'wb') as f:
        f.write(b'not a chunk' * 100)
    for _ in range(2):
        try:
            cppzarr.read_zarr(pb, num_threads=2)
            good = False
        except Exception:
            pass
    good = good and same(cppzarr.read_zarr(p, order='C'), ref)
    print(f"outputs of 4 MiB or more  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # Reading into views of any layout of positive strides (out not contiguous): every other row of a bigger
    # array, a permutation of the axes, each channel of (t, z, y, x, c) data into a plane of its own (from chunks
    # that keep the channels apart, Zarr v3's transpose codec, and from chunks of one channel), missing chunks
    # (the fill value), an array stored big-endian; the elements outside the view keep what they held
    good, bad = True, []
    sentinel = 4321
    def check_view(name, path, base, view, ref, threads):
        base[...] = sentinel
        got = cppzarr.read_zarr(path, out=view, num_threads=threads)
        good_v = got is view and np.array_equal(view, ref)
        if not good_v:
            bad.append(f'{name}: values')
        # (the elements outside the view kept the sentinel)
        if int(np.count_nonzero(base == sentinel)) - int(np.count_nonzero(ref == sentinel)) != base.size - view.size:
            bad.append(f'{name}: memory outside the view changed')
            good_v = False
        return good_v
    d = rng.integers(0, 4000, size=(37, 29, 41)).astype(np.uint16)
    for zf, shards in ((2, None), (3, None), (3, [16, 16, 16])):
        p = os.path.join(tmp, f"views_v{zf}{'_sh' if shards else ''}.zarr")
        cppzarr.write_zarr(p, d, chunks=[8, 8, 8], zarr_format=zf, shards=shards)
        for threads in (1, 8):
            base = np.empty((37, 58, 41), np.uint16)
            good = check_view(f'every other row v{zf}', p, base, base[:, ::2, :], d, threads) and good
            base = np.empty((29, 41, 37), np.uint16)
            good = check_view(f'permuted v{zf}', p, base, base.transpose(2, 0, 1), d, threads) and good
            base = np.empty((40, 31, 44), np.uint16)
            good = check_view(f'region of a bigger array v{zf}', p, base, base[2:39, 1:30, 3:44], d, threads) and good
    # (t, z, y, x, c) channels into planes
    t5 = rng.integers(0, 4000, size=(3, 20, 18, 22, 2)).astype(np.uint16)
    pt = os.path.join(tmp, "views_transposed.zarr")
    cppzarr.create_zarr(pt, t5.shape, np.uint16, chunks=[1, 8, 8, 8, 2], zarr_format=3, shards=[2, 16, 16, 16, 2])
    meta = load_json(os.path.join(pt, 'zarr.json'))
    meta['codecs'][0]['configuration']['codecs'].insert(0, {'name': 'transpose', 'configuration': {'order': [0, 4, 1, 2, 3]}})
    with open(os.path.join(pt, 'zarr.json'), 'w') as fh:
        json.dump(meta, fh)
    cppzarr.write_zarr(pt, t5, start_coords=[0] * 5, end_coords=list(t5.shape))
    p1 = os.path.join(tmp, "views_one_channel.zarr")
    cppzarr.write_zarr(p1, t5, chunks=[1, 8, 8, 8, 1], zarr_format=3)
    for name, p in (('transpose codec', pt), ('one channel a chunk', p1)):
        for threads in (1, 8):
            planes = np.empty((3, 2, 20, 18, 22), np.uint16)
            good = check_view(f'channel planes, {name}', p, planes, np.moveaxis(planes, 1, -1), t5, threads) and good
            if not np.array_equal(planes[:, 1], t5[..., 1]):
                bad.append(f'channel planes, {name}: plane 1')
                good = False
    # (missing chunks get the fill value; a big-endian array)
    pm = os.path.join(tmp, "views_missing.zarr")
    dm = d.copy()
    dm[:8, :8, :8] = 0
    cppzarr.write_zarr(pm, dm, chunks=[8, 8, 8], zarr_format=3)
    base = np.empty((37, 58, 41), np.uint16)
    good = check_view('missing chunks', pm, base, base[:, 1::2, :], dm, 4) and good
    # (arrays stored big-endian, from the test arrays other writers made: cpp-zarr writes little-endian only)
    v3dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests', 'test_arrays')
    if os.path.isfile(os.path.join(v3dir, 'arrays.json')):
        with open(os.path.join(v3dir, 'arrays.json')) as fh:
            bigs = [fx for fx in json.load(fh)['arrays'] if 'big_endian' in fx['name'] and 'error' not in fx
                    and fx['dtype'] != 'bfloat16' and len(fx['shape']) > 0]
        for fx in bigs:
            pbig = os.path.join(v3dir, fx['name'] + '.zarr')
            # (the values its writer stored, from its .bin file: zarr-python reads Zarr v2's ">" arrays in
            # big-endian order, cpp-zarr in native order)
            exp = np.fromfile(os.path.join(v3dir, fx['name'] + '.bin'), dtype=np.dtype(fx['dtype'])).reshape(fx['shape'])
            ref = cppzarr.read_zarr(pbig)
            base = np.empty((2 * ref.shape[0],) + ref.shape[1:], ref.dtype)
            sent = np.asarray(sentinel).astype(ref.dtype)
            base[...] = sent
            view = base[::2]
            got = cppzarr.read_zarr(pbig, out=view, num_threads=4)
            if not (got is view and np.array_equal(view, ref, equal_nan=ref.dtype.kind in 'fc') and same(ref, exp)
                    and np.all(base[1::2] == sent)):
                bad.append(f"big-endian {fx['name']}")
                good = False
    print(f"reading into views of any layout  {'OK' if good else 'FAIL'}" + ('' if good else f" ({'; '.join(bad)})"))
    ok = ok and good

    # Paths: a ~ that is not first, spaces, parentheses, $ and backquotes in folder names kept as they are, and (Linux
    # and macOS) a leading ~ expanded to the home folder: arrays written, read (alone and in a batch), written into,
    # converted to Zarr v3 and created there (a write into "run~2 copy" went to "run~2" before)
    good, bad = True, []
    d6 = rng.integers(0, 4000, size=(6, 5, 4)).astype(np.uint16)
    td = os.path.join(tmp, 'tilde')
    places = [(n, n) for n in (os.path.join(td, 'til~de (x)', 'a.zarr'), os.path.join(td, 'run~2 copy', 'a.zarr'),
                                os.path.join(td, 'a~b $HOME `id`', 'a.zarr'), os.path.join(td, '~c', 'a.zarr'))]
    old_home = os.environ.get('HOME')
    if os.name != 'nt':
        os.environ['HOME'] = os.path.join(td, 'home')
        places += [('~/b.zarr', os.path.join(td, 'home', 'b.zarr')),
                   ('~/d (1)/e~f g.zarr', os.path.join(td, 'home', 'd (1)', 'e~f g.zarr'))]
    try:
        for given, real in places:
            try:
                os.makedirs(os.path.dirname(real), exist_ok=True)
                cppzarr.write_zarr(given, d6, chunks=[4, 4, 4])
                good_p = os.path.isfile(os.path.join(real, '.zarray')) and np.array_equal(cppzarr.read_zarr(given), d6) and \
                    np.array_equal(cppzarr.read_zarr_batch([(given, [0, 0, 0], [6, 5, 4])])[0], d6)
                e6 = d6.copy()
                e6[:2] += 1
                cppzarr.write_zarr(given, e6[:2], start_coords=[0, 0, 0], end_coords=[2, 5, 4])
                cppzarr.convert_to_v3(given)
                good_p = good_p and os.path.isfile(os.path.join(real, 'zarr.json')) and np.array_equal(cppzarr.read_zarr(given), e6)
                cppzarr.create_zarr(given + '_c', d6.shape, np.uint16, chunks=[4, 4, 4])
                good_p = good_p and os.path.isfile(os.path.join(real + '_c', '.zarray'))
            except Exception as e:
                good_p = False
                print(f"  {given}: {e}")
            if not good_p:
                bad.append(given)
            good = good and good_p
        if os.path.exists(os.path.join(td, 'run~2')):
            bad.append('run~2 written')
            good = False
    finally:
        if os.name != 'nt':
            if old_home is None:
                os.environ.pop('HOME', None)
            else:
                os.environ['HOME'] = old_home
    print(f"paths with a ~, spaces and parentheses, and under ~  {'OK' if good else 'FAIL'}" + ('' if good else f" ({'; '.join(bad)})"))
    ok = ok and good

    # Folders named in other scripts: paths are UTF-8 (on Windows the library opened them in the ANSI code page):
    # arrays written there (v2, v3 and sharded), found where named as Python sees them (and no folder of another name
    # made), read (alone and in a batch), written into, converted to Zarr v3 and created
    good, bad = True, []
    ud = os.path.join(tmp, 'utf8')
    names = ('caf\u00e9 \u00b5m', '\u65e5\u672c')
    for nm in names:
        for k, (zf, shards) in enumerate([(2, None), (3, None), (3, [4, 4, 4])]):
            given = os.path.join(ud, nm, f'a{k}.zarr')
            try:
                cppzarr.write_zarr(given, d6, chunks=[2, 2, 2] if shards else [4, 4, 4], zarr_format=zf, shards=shards)
                good_p = os.path.isfile(os.path.join(given, 'zarr.json' if zf == 3 else '.zarray')) and \
                    np.array_equal(cppzarr.read_zarr(given), d6) and \
                    np.array_equal(cppzarr.read_zarr_batch([(given, [0, 0, 0], [6, 5, 4]), (given, None, None)])[1], d6)
                e6 = d6.copy()
                e6[1:3, 1:4] += 7
                cppzarr.write_zarr(given, e6[1:3, 1:4], start_coords=[1, 1, 0], end_coords=[3, 4, 4])
                good_p = good_p and np.array_equal(cppzarr.read_zarr(given), e6)
                if zf == 2:
                    cppzarr.convert_to_v3(given)
                    good_p = good_p and os.path.isfile(os.path.join(given, 'zarr.json')) and \
                        not os.path.exists(os.path.join(given, '.zarray')) and np.array_equal(cppzarr.read_zarr(given), e6)
            except Exception as e:
                good_p = False
                print(f"  {given!r}: {e}")
            if not good_p:
                bad.append(repr(given))
            good = good and good_p
        created = os.path.join(ud, nm, 'created.zarr')
        try:
            cppzarr.create_zarr(created, d6.shape, np.uint16, chunks=[4, 4, 4])
            cppzarr.write_zarr(created, d6, start_coords=[0, 0, 0], end_coords=list(d6.shape))
            if not (os.path.isfile(os.path.join(created, '.zarray')) and np.array_equal(cppzarr.read_zarr(created), d6)):
                bad.append(repr(created))
                good = False
        except Exception as e:
            print(f"  {created!r}: {e}")
            bad.append(repr(created))
            good = False
    if sorted(os.listdir(ud)) != sorted(names):
        bad.append(f"folders {sorted(os.listdir(ud))!r}")
        good = False
    print(f"paths in other scripts (UTF-8)  {'OK' if good else 'FAIL'}" + ('' if good else f" ({'; '.join(bad)})"))
    ok = ok and good

    # Batches of reads: the same values as reading each region on its own, in the
    # requests' order, into new arrays or into given ones (one batch buffer), from
    # several arrays; and other Python threads run while cpp-zarr reads (the GIL is
    # released)
    import threading
    import time
    arrays = []
    for k, (zf, shards) in enumerate([(2, None), (3, [32, 32, 16]), (3, None)]):
        p = os.path.join(tmp, f"batch_{k}.zarr")
        d = values_like(rng, np.zeros((70, 45, 33), np.uint16))
        cppzarr.write_zarr(p, d, chunks=[16, 16, 8], zarr_format=zf, shards=shards)
        arrays.append((p, d))
    requests, expected = [], []
    for i in range(23):
        p, d = arrays[i % 3]
        s = [int(rng.integers(0, 40)), int(rng.integers(0, 20)), int(rng.integers(0, 10))]
        e = [s[0] + 30, s[1] + 25, s[2] + 20]
        requests.append((p, s, e))
        expected.append(d[tuple(slice(a, b) for a, b in zip(s, e))])
    good = True
    for threads in (None, 1, 4, 64):
        got = cppzarr.read_zarr_batch(requests, num_threads=threads)
        good = good and len(got) == len(expected) and all(np.array_equal(g, x) for g, x in zip(got, expected))
    buffer = np.zeros((len(requests), 30, 25, 20), np.uint16)
    got = cppzarr.read_zarr_batch([r + (buffer[i],) for i, r in enumerate(requests)], num_threads=4)
    good = good and all(g.base is buffer or g is buffer[i] for i, g in enumerate(got)) and np.array_equal(buffer, np.stack(expected))
    good = good and cppzarr.read_zarr_batch([]) == []
    # batches of other sizes than the reads run at once (10 reads 4 at a time, 5 at 4, 7 at
    # 3): the same values
    for k, threads in ((10, 4), (5, 4), (7, 3)):
        got = cppzarr.read_zarr_batch(requests[:k], num_threads=threads)
        good = good and len(got) == k and all(np.array_equal(g, x) for g, x in zip(got, expected[:k]))
    # batches of more threads than CPPZARR_READ_AHEAD_THREADS (split as 1.7.3's, a thread per 8M
    # elements: here 3 reads of 32 threads) and of as many: the same values; the setting read as
    # the library reads it
    from cppzarr import cppzarrwrappers as wrappers
    many = os.path.join(tmp, "many.zarr")
    dm = values_like(rng, np.zeros((256, 256, 256), np.uint8))
    cppzarr.write_zarr(many, dm, chunks=[64, 64, 64], zarr_format=3, shards=[128, 128, 128])
    for threads in (wrappers._READ_AHEAD_THREADS, wrappers._READ_AHEAD_THREADS + 32):
        got = cppzarr.read_zarr_batch([(many, None, None)] * 3, num_threads=threads)
        good = good and all(np.array_equal(g, dm) for g in got)
    saved = os.environ.get('CPPZARR_READ_AHEAD_THREADS')
    for v, n in (('', 64), ('12', 12), ('-3', 0), ('x', 0)):
        os.environ['CPPZARR_READ_AHEAD_THREADS'] = v
        good = good and wrappers._read_ahead_threads() == n
    if saved is None:
        del os.environ['CPPZARR_READ_AHEAD_THREADS']
    else:
        os.environ['CPPZARR_READ_AHEAD_THREADS'] = saved
    # a read that fails, in an earlier round or in the last one: the batch raises its error
    missing = (os.path.join(tmp, "missing.zarr"), [0, 0, 0], [30, 25, 20])
    for batch in (requests[:3] + [missing] + requests[3:10], requests[:9] + [missing]):
        try:
            cppzarr.read_zarr_batch(batch, num_threads=4)
            good = False
        except Exception as e:
            good = good and 'missing.zarr' in str(e)
    # a batch's threads by default are a call's: OMP_NUM_THREADS when it is set
    import subprocess
    child = subprocess.run([sys.executable, '-c', 'from cppzarr.cppzarrwrappers import pybind11_default_threads; print(pybind11_default_threads())'],
                           env=dict(os.environ, OMP_NUM_THREADS='3'), capture_output=True, text=True)
    good = good and child.stdout.strip() == '3'
    # whole arrays (no coordinates), and C order asked for
    whole = cppzarr.read_zarr_batch([(p, None, None) for p, _ in arrays], order='C', num_threads=3)
    good = good and all(np.array_equal(w, d) and w.flags['C_CONTIGUOUS'] for w, (_, d) in zip(whole, arrays))
    # reads of one thread each from network storage (here taken to be, for every setting) run up to
    # CPPZARR_BATCH_READS_PER_THREAD at once a thread as their I/O wait calls for (here taken to call for
    # all of them, readers added as reads end): the same values, into outs and new arrays; how many their
    # CPU time and I/O wait call for; and the setting as it is read
    many_small = [requests[i % len(requests)] for i in range(40)]
    want_small = [expected[i % len(requests)] for i in range(40)]
    saved_rpt, saved_net, saved_wanted = wrappers._READS_PER_THREAD, wrappers.pybind11_on_network, wrappers._readers_wanted
    saved_share, saved_fetched = wrappers._wait_share[0], wrappers._process_read_bytes
    saved_allowed, saved_learn, saved_trials = wrappers._extras_allowed, wrappers._extras_learn, dict(wrappers._trials)
    try:
        wrappers.pybind11_on_network = lambda folder: True
        wrappers._readers_wanted = lambda threads, most, cpu, wait: most
        # (and found to help: see the trials below)
        wrappers._extras_allowed, wrappers._extras_learn = lambda size: True, lambda size, used, rate: None
        # (and the batches taken to have data fetched from the storage: more bytes each time it is asked)
        fetched_bytes = [0]

        def more_fetched():
            fetched_bytes[0] += 4096
            return fetched_bytes[0]
        wrappers._process_read_bytes = more_fetched
        for rpt in (1, 2, 3):
            wrappers._READS_PER_THREAD = rpt
            for threads in (1, 3, 8):
                got = cppzarr.read_zarr_batch(many_small, num_threads=threads)
                good = good and all(np.array_equal(g, x) for g, x in zip(got, want_small))
            outs = np.zeros((40, 30, 25, 20), np.uint16)
            got = cppzarr.read_zarr_batch([r + (outs[i],) for i, r in enumerate(many_small)], num_threads=4)
            good = good and np.array_equal(outs, np.stack(want_small))
        # (a batch that has had no data fetched, served by the page cache, runs one reader a thread and has
        # the next start with one a thread; one that has data fetched runs more, as one does where the
        # bytes fetched cannot be read; where reads cannot be timed, one a thread always)
        timed = wrappers.pybind11_read_times_available()
        for fetching, more_readers in ((lambda: 12345, False), (more_fetched, True), (lambda: None, True)):
            wrappers._process_read_bytes = fetching
            wrappers._wait_share[0] = None
            got = cppzarr.read_zarr_batch(many_small, num_threads=4)
            good = good and all(np.array_equal(g, x) for g, x in zip(got, want_small))
            good = good and (wrappers._last_batch[0] > 4) == (more_readers and timed)
            good = good and (more_readers or not timed or wrappers._wait_share[0] == 0.0)
        wrappers._process_read_bytes = more_fetched
        # (whether more readers help is tried for each batch size: its first batch, which starts the
        # pools' threads, and the next run one reader a thread, the third more)
        wrappers._extras_allowed, wrappers._extras_learn = saved_allowed, saved_learn
        peaks = []
        for k in range(3):
            wrappers._wait_share[0] = None
            got = cppzarr.read_zarr_batch(many_small[:37], num_threads=4)
            good = good and all(np.array_equal(g, x) for g, x in zip(got, want_small[:37]))
            peaks.append(wrappers._last_batch[0])
        good = good and peaks[:2] == [4, 4] and (peaks[2] > 4) == timed
        wrappers._extras_allowed, wrappers._extras_learn = lambda size: True, lambda size, used, rate: None
        # (a read that fails among readers added on the way: the batch raises its error)
        try:
            cppzarr.read_zarr_batch(many_small[:20] + [(many_small[0][0], [0, 0, 0], [999, 1, 1])] + many_small[20:], num_threads=2)
            good = False
        except Exception:
            pass
    finally:
        good = good and (wrappers._wait_share[0] is None or wrappers._wait_share[0] >= 0)
        wrappers._READS_PER_THREAD, wrappers.pybind11_on_network, wrappers._readers_wanted = saved_rpt, saved_net, saved_wanted
        wrappers._wait_share[0], wrappers._process_read_bytes = saved_share, saved_fetched
        wrappers._extras_allowed, wrappers._extras_learn = saved_allowed, saved_learn
        wrappers._trials.clear()
        wrappers._trials.update(saved_trials)
    found = wrappers._process_read_bytes()
    # the trials' states: a size's first batch and the next without more readers, then a batch with them,
    # kept if it fetched at least 1.1 times as fast as the one before without (and tried against one
    # without every _EXTRA_ON batches), else left off for _EXTRA_OFF batches and tried again
    saved_trials = dict(wrappers._trials)
    wrappers._trials.clear()
    try:
        seen = []
        for used, rate in ((False, 1.0), (False, 100.0), (True, 105.0)):
            seen.append(wrappers._extras_allowed(7))
            wrappers._extras_learn(7, used, rate)
        good = good and seen == [False, False, True]
        seen = []
        for k in range(wrappers._EXTRA_OFF):
            seen.append(wrappers._extras_allowed(7))
            wrappers._extras_learn(7, False, 100.0)
        good = good and not any(seen) and wrappers._extras_allowed(7)
        wrappers._extras_learn(7, True, 115.0)
        seen = []
        for k in range(wrappers._EXTRA_ON):
            seen.append(wrappers._extras_allowed(7))
            wrappers._extras_learn(7, True, 115.0)
        good = good and all(seen) and not wrappers._extras_allowed(7)
        wrappers._extras_learn(7, False, 100.0)
        # (a batch whose reads called for no more readers gives a later baseline)
        good = good and wrappers._extras_allowed(7)
        wrappers._extras_learn(7, False, 200.0)
        wrappers._extras_learn(7, True, 210.0)
        good = good and not wrappers._extras_allowed(7) and wrappers._extras_allowed(8) is False
    finally:
        wrappers._trials.clear()
        wrappers._trials.update(saved_trials)
    good = good and (found is None or (isinstance(found, int) and found >= 0))
    good = good and [wrappers._readers_wanted(16, 48, 4.0, w) for w in (0.0, 1.0, 2.0, 3.4, 100.0)] == [16, 16, 32, 44, 48]
    good = good and wrappers._readers_wanted(16, 48, 0.0, 0.0) == 16 and wrappers._readers_wanted(4, 4, 1.0, 9.0) == 4
    saved = os.environ.get('CPPZARR_BATCH_READS_PER_THREAD')
    for v, n in (('', 3), ('2', 2), ('1', 1), ('0', 1), ('-2', 1), ('x', 3)):
        os.environ['CPPZARR_BATCH_READS_PER_THREAD'] = v
        good = good and wrappers._reads_per_thread() == n
    if saved is None:
        del os.environ['CPPZARR_BATCH_READS_PER_THREAD']
    else:
        os.environ['CPPZARR_BATCH_READS_PER_THREAD'] = saved
    good = good and isinstance(wrappers.pybind11_on_network(tmp), bool)
    # each array's metadata is read once a batch, not kept between batches: an array written again
    # (other values, another shape) reads as written in the next batch
    again = os.path.join(tmp, "batch_again.zarr")
    first = values_like(rng, np.zeros((40, 30, 20), np.uint16))
    cppzarr.write_zarr(again, first, chunks=[16, 16, 8], zarr_format=3, shards=[32, 32, 16])
    got = cppzarr.read_zarr_batch([(again, [0, 0, 0], [10, 10, 10])] * 5 + [(again, None, None)], num_threads=4)
    good = good and all(np.array_equal(g, first[:10, :10, :10]) for g in got[:5]) and np.array_equal(got[5], first)
    shutil.rmtree(again)
    second = values_like(rng, np.zeros((50, 30, 20), np.uint16))
    cppzarr.write_zarr(again, second, chunks=[8, 8, 8], zarr_format=3)
    got = cppzarr.read_zarr_batch([(again, [0, 0, 0], [10, 10, 10])] * 5 + [(again, None, None)], num_threads=4)
    good = good and all(np.array_equal(g, second[:10, :10, :10]) for g in got[:5]) and np.array_equal(got[5], second)
    # a batch leaves no reference cycles for Python's garbage collector: its objects are freed as it returns
    # (kept until a collection, they made the collector run often, and in a process of many objects a
    # collection can take longer than a batch), here with readers added as reads end (the 2nd and 3rd
    # batches: the 1st starts the pools' threads). With the GIL the collector then finds nothing at all;
    # free-threaded Python also leaves it objects no cycle keeps, made on the batch's pool threads (the
    # Futures of the openers that a read starts), see cycle_garbage
    import gc
    import sysconfig
    from concurrent.futures import ThreadPoolExecutor
    free_threaded = bool(sysconfig.get_config_var('Py_GIL_DISABLED'))
    saved_rpt, saved_net, saved_wanted = wrappers._READS_PER_THREAD, wrappers.pybind11_on_network, wrappers._readers_wanted
    saved_share, saved_fetched = wrappers._wait_share[0], wrappers._process_read_bytes
    collecting = gc.isenabled()
    try:
        wrappers.pybind11_on_network = lambda folder: True
        wrappers._readers_wanted = lambda threads, most, cpu, wait: most
        wrappers._READS_PER_THREAD = 3
        fetched_bytes = [0]

        def more_fetched():
            fetched_bytes[0] += 4096
            return fetched_bytes[0]
        wrappers._process_read_bytes = more_fetched
        saved_allowed, saved_learn = wrappers._extras_allowed, wrappers._extras_learn
        wrappers._extras_allowed, wrappers._extras_learn = lambda size: True, lambda size, used, rate: None
        gc.disable()
        # (the check finds a cycle made on a pool thread and dropped on this one, the list and the 3 lists only
        # it holds, and none of the objects with it that no cycle keeps)
        def made_there():
            ring = [[0] for _ in range(3)]
            ring.append(ring)
            return [ring] + [{'plain': [k]} for k in range(8)]
        with ThreadPoolExecutor(1) as pool:
            gc.collect()
            pool.submit(made_there).result()
            check = [cycle_garbage()[0]]
            pool.submit(lambda: [{'plain': [k]} for k in range(8)]).result()
            check.append(cycle_garbage()[0])
        good = good and check == [4, 0]
        if check != [4, 0]:
            print(f'  the check for reference cycles found {check} objects in them, not [4, 0]')
        found, collected = [], []
        for k in range(3):
            gc.collect()
            got = cppzarr.read_zarr_batch(many_small, num_threads=4)
            kept, all_collected = cycle_garbage()
            found.append(kept)
            collected.append(all_collected)
            good = good and all(np.array_equal(g, x) for g, x in zip(got, want_small))
            good = good and (wrappers._last_batch[0] > 4 or not wrappers.pybind11_read_times_available())
        good = good and found[1:] == [0, 0] and (free_threaded or collected[1:] == [0, 0])
        if found[1:] != [0, 0] or not (free_threaded or collected[1:] == [0, 0]):
            print(f'  a batch left {found} objects in reference cycles for the garbage collector (of {collected} it collected)')
    finally:
        if collecting:
            gc.enable()
        wrappers._READS_PER_THREAD, wrappers.pybind11_on_network, wrappers._readers_wanted = saved_rpt, saved_net, saved_wanted
        wrappers._wait_share[0], wrappers._process_read_bytes = saved_share, saved_fetched
        wrappers._extras_allowed, wrappers._extras_learn = saved_allowed, saved_learn
    # a batch of one array starts no openers (its first read opens it), a batch of several arrays does
    opener_calls = [0]
    real_opener = wrappers._opener

    def counting_opener():
        opener_calls[0] += 1
        return real_opener()
    wrappers._opener = counting_opener
    try:
        got = cppzarr.read_zarr_batch([(again, [0, 0, 0], [10, 10, 10])] * 8, num_threads=2)
        good = good and opener_calls[0] == 0 and all(np.array_equal(g, second[:10, :10, :10]) for g in got)
        got = cppzarr.read_zarr_batch(requests[:12], num_threads=2)
        good = good and opener_calls[0] > 0 and all(np.array_equal(g, x) for g, x in zip(got, expected[:12]))
    finally:
        wrappers._opener = real_opener
    big = os.path.join(tmp, "gil.zarr")
    cppzarr.write_zarr(big, values_like(rng, np.zeros((512, 512, 128), np.uint16)), chunks=[128, 128, 64])
    count = [0]
    def spin(seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            count[0] += 1
    spin(0.2)
    alone = count[0] / 0.2
    reader = threading.Thread(target=lambda: [cppzarr.read_zarr(big, num_threads=1) for _ in range(3)])
    count[0] = 0
    t0 = time.perf_counter()
    reader.start()
    while reader.is_alive():
        count[0] += 1
    rate = count[0] / (time.perf_counter() - t0)
    good = good and rate > 0.1 * alone
    print(f"batches of reads, and the GIL released while reading  {'OK' if good else 'FAIL'}")
    ok = ok and good

    # The buffers kept between calls: a write of two chunks of 8 MB keeps their buffers (up to
    # CPPZARR_KEEP_MB with the reads', by default 1 GiB or an eighth of the memory the process
    # may use), release_buffers() frees them, and reads and writes after it give the same data
    from cppzarr.cppzarr import pybind11_kept_bytes
    keep = os.path.join(tmp, "kept_release.zarr")
    kv = rng.integers(0, 60000, size=(8, 1024, 1024), dtype=np.uint16)
    cppzarr.write_zarr(keep, kv, chunks=(4, 1024, 1024), cname='zstd', zarr_format=3)
    kept, reads, cap = pybind11_kept_bytes()
    keeps = cap >= 64 << 20
    good = (not keeps or kept > 0) and reads <= kept <= cap and same(cppzarr.read_zarr(keep), kv)
    cppzarr.release_buffers()
    after, _, _ = pybind11_kept_bytes()
    good = good and after == 0 and same(cppzarr.read_zarr(keep), kv)
    kv = kv[::-1].copy()
    shutil.rmtree(keep, ignore_errors=True)
    cppzarr.write_zarr(keep, kv, chunks=(4, 1024, 1024), cname="lz4", zarr_format=3)
    again, _, _ = pybind11_kept_bytes()
    good = good and (not keeps or again > 0) and same(cppzarr.read_zarr(keep), kv)
    cppzarr.release_buffers()
    shutil.rmtree(keep, ignore_errors=True)
    print(f"buffers kept between calls, and release_buffers  {'OK' if good else 'FAIL'}"
          f"{'' if good else f' (kept {kept} of {cap}, after {after}, again {again})'}")
    ok = ok and good

    # On Linux, the outputs a read makes of 32 MiB or more (those of batches too) are asked to be backed
    # by huge pages, as NumPy asks for its arrays (MADV_HUGEPAGE: hg among the VmFlags of the mapping
    # that holds them), where the kernel gives transparent huge pages only to memory that asks for them
    # (enabled "madvise"; with "always" it gives them unasked), or with CPPZARR_MADVISE_HUGEPAGE=1, and
    # not with 0; smaller ones never; the values read are the same (each setting in a process of its
    # own, as the library reads it once)
    if sys.platform.startswith('linux'):
        import hashlib
        hp = os.path.join(tmp, "hugepages.zarr")
        hv = rng.integers(0, 60000, size=(20, 1024, 1024), dtype=np.uint16)
        cppzarr.write_zarr(hp, hv, chunks=(5, 1024, 1024), cname='zstd')
        code = (
            "import hashlib, sys, cppzarr\n"
            "def hint(a):\n"
            "    addr, inside = a.ctypes.data + a.nbytes // 2, False\n"
            "    for line in open('/proc/self/smaps'):\n"
            "        p = line.split()\n"
            "        if p and '-' in p[0] and ':' not in p[0]:\n"
            "            lo, hi = (int(x, 16) for x in p[0].split('-'))\n"
            "            inside = lo <= addr < hi\n"
            "        elif inside and p[0] == 'VmFlags:':\n"
            "            return 'hg' in p[1:]\n"
            "small = cppzarr.read_zarr(sys.argv[1], [0, 0, 0], [8, 1024, 1024])\n"
            "s = hint(small)\n"
            "big = cppzarr.read_zarr(sys.argv[1])\n"
            "batch = cppzarr.read_zarr_batch([(sys.argv[1], None, None)] * 2, num_threads=2)\n"
            "print(s, hint(big), [hint(b) for b in batch] == [hint(big)] * 2,\n"
            "      len({hashlib.sha256(a.tobytes()).hexdigest() for a in [big] + batch}) == 1 and\n"
            "      hashlib.sha256(big.tobytes()).hexdigest())\n")
        m = re.match(r'(\d+)\.(\d+)', os.uname().release)
        release = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        thp = os.path.isdir('/sys/kernel/mm/transparent_hugepage')
        try:
            asked = '[madvise]' in open('/sys/kernel/mm/transparent_hugepage/enabled').read()
        except OSError:
            asked = False
        want = hashlib.sha256(hv.tobytes()).hexdigest()
        good, seen = True, []
        for setting, hinted in ((None, thp and release >= (4, 6) and asked), ('0', False), ('1', thp)):
            env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_MADVISE_HUGEPAGE'}
            if setting is not None:
                env['CPPZARR_MADVISE_HUGEPAGE'] = setting
            child = subprocess.run([sys.executable, '-c', code, hp], env=env, capture_output=True, text=True)
            seen.append(child.stdout.strip() or child.stderr.strip()[-300:])
            good = good and child.stdout.split() == ['False', str(hinted), 'True', want]
        shutil.rmtree(hp, ignore_errors=True)
        print(f"outputs of 32 MiB or more asked to be backed by huge pages where only those asked get them, or with "
              f"CPPZARR_MADVISE_HUGEPAGE=1  "
              f"{'OK' if good else 'FAIL'}{'' if good else f' ({seen})'}")
        ok = ok and good

        # On Linux, the outputs of 4 MiB up to 32 MiB that a read makes are mappings of the library's own, which
        # start on a huge page and are kept for the next output of their size (the next read's output is where
        # the last one freed was, also after a batch's outputs were freed on another thread): but the first of
        # a size, which are malloc's until one has been freed (not with CPPZARR_OUTPUT_MALLOC_FIRST=0), and
        # those of 32 MiB or more, which are malloc's always. A mapping is kept without its pages
        # (CPPZARR_OUTPUTS=drop), or with them (keep), counted among the buffers kept between calls (where those
        # have room and the kernel has MADV_FREE, 4.5; also with CPPZARR_OUTPUT_KEEP=hard, which does not give
        # them back lazily); by default without them where they are huge pages and with them where they are
        # 4 KB pages: always where the system gives this process no huge pages (as when they are turned off
        # for the process, or with CPPZARR_OUTPUT_HUGE=0), and where a read of one thread into the mapping
        # faulted its pages in one by one (CPPZARR_OUTPUT_HUGE=1 has the library go by that alone, here in a
        # process without huge pages; CPPZARR_OUTPUT_JUDGE=0 has it go by what the system says alone, and then
        # the bytes kept are known whatever pages the system gave); with malloc, outputs are malloc's, as before.
        # By default, which outputs the system gives huge pages may change from read to read: on a node short of
        # free 2 MB blocks, on one NUMA node or on all, a read on the CPUs of such a node gets 4 KB pages, and
        # its mapping is kept with them, so that there any number of a batch's mappings may be kept, each whole.
        # release_buffers() frees those kept. Where giving a mapping's pages back is not known to leave it
        # reading as zeros (as under an emulator that takes MADV_DONTNEED and does nothing; here
        # CPPZARR_OUTPUT_DONTNEED=0), a mapping is never kept without its pages: it is unmapped, and the next
        # output gets a new one.
        # The values read are those read into out=, whatever the mapping held, with missing chunks and a fill
        # value of 7 and of 0 (each setting in a process of its own, as the library reads it once)
        om = os.path.join(tmp, "output_maps.zarr")
        ov = rng.integers(1, 60000, size=(8, 1024, 1024), dtype=np.uint16)
        cppzarr.write_zarr(om, ov, chunks=(1, 512, 512), cname='zstd')
        oq7 = os.path.join(tmp, "output_maps_missing7.zarr")
        oq0 = os.path.join(tmp, "output_maps_missing0.zarr")
        ov[2:5, 512:, :] = 0
        cppzarr.write_zarr(oq7, ov, chunks=(1, 512, 512), cname='zstd')
        cppzarr.write_zarr(oq0, ov, chunks=(1, 512, 512), cname='zstd')
        want0 = hashlib.sha256(ov.tobytes()).hexdigest()
        meta = load_json(os.path.join(oq7, '.zarray'))
        meta['fill_value'] = 7
        with open(os.path.join(oq7, '.zarray'), 'w') as f:
            json.dump(meta, f)
        ov[2:5, 512:, :] = 7
        want7 = hashlib.sha256(ov.tobytes()).hexdigest()
        ob = os.path.join(tmp, "output_maps_big.zarr")
        cppzarr.write_zarr(ob, rng.integers(1, 60000, size=(20, 1024, 1024), dtype=np.uint16), chunks=(1, 512, 512), cname='zstd')
        code = """
import gc, hashlib, sys, threading
if sys.argv[6] == 'nothp':
    # (no transparent huge pages for this process: PR_SET_THP_DISABLE, before the library looks)
    import ctypes
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import numpy as np, cppzarr
from cppzarr.cppzarr import pybind11_kept_bytes
p, q7, q0, big, huge = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
def pages(a):
    # the size of the mapping that holds a's middle, and its AnonHugePages (bytes)
    addr, inside, size = a.ctypes.data + a.nbytes // 2, False, 0
    for line in open('/proc/self/smaps'):
        f = line.split()
        if f and '-' in f[0] and ':' not in f[0]:
            lo, hi = (int(x, 16) for x in f[0].split('-'))
            inside, size = lo <= addr < hi, hi - lo
        elif inside and f[0] == 'AnonHugePages:':
            return size, int(f[1]) << 10
    return 0, 0
def settle():
    # (a batch's outputs, and the capsules that give their memory back, are made on the batch's threads;
    # free-threaded Python frees an object made by another thread than the one that lets it go only when
    # its own thread next runs Python code, or at a collection: the array at one, then its capsule at the
    # next. With the GIL, at once.)
    for _ in range(3):
        gc.collect()
start = pybind11_kept_bytes()[0]
ref7 = cppzarr.read_zarr(q7, out=np.full((8, 1024, 1024), 123, np.uint16))
ref0 = cppzarr.read_zarr(q0, out=np.full((8, 1024, 1024), 123, np.uint16))
# (reads of one thread: the library then tells a mapping's page size from the thread's page faults)
first = cppzarr.read_zarr(p, num_threads=1)
first_aligned = first.ctypes.data % huge == 0
del first
a = cppzarr.read_zarr(p, num_threads=1)
addr, aligned = a.ctypes.data, a.ctypes.data % huge == 0
size, in_huge = pages(a)
a[...] = 0xABCD
del a
kept1 = pybind11_kept_bytes()[0] - start
right, reused = True, True
for q, ref in ((q7, ref7), (q0, ref0), (q7, ref7)):
    b = cppzarr.read_zarr(q, num_threads=1)
    reused = reused and b.ctypes.data == addr
    right = right and bool(np.array_equal(b, ref))
    b[...] = 0xABCD
    del b
batch = cppzarr.read_zarr_batch([(q0, None, None)] * 6, num_threads=3)
right = right and all(np.array_equal(one, ref0) for one in batch)
addrs = set(one.ctypes.data for one in batch)
for i in range(len(batch)):
    batch[i][...] = 0xABCD
t = threading.Thread(target=batch.clear)
t.start()
t.join()
settle()
batch = cppzarr.read_zarr_batch([(q7, None, None)] * 3 + [(q0, None, None)] * 3, num_threads=3)
right = right and all(np.array_equal(one, ref) for one, ref in zip(batch, [ref7] * 3 + [ref0] * 3))
batch_reused = set(one.ctypes.data for one in batch) <= addrs
del batch
settle()
kept2 = pybind11_kept_bytes()[0] - start
more = []
for _ in range(2):
    c = cppzarr.read_zarr(big, [0, 0, 0], [12, 1024, 1024])
    more.append(c.ctypes.data % huge == 0)
    del c
c = cppzarr.read_zarr(big)
whole = c.ctypes.data % huge == 0
del c
cppzarr.release_buffers()
kept3 = pybind11_kept_bytes()[0]
right = right and bool(np.array_equal(cppzarr.read_zarr(q7), ref7))
print(first_aligned, aligned, reused, batch_reused, more[0], more[1], whole, right, kept1, kept2, kept3, size, in_huge,
      hashlib.sha256(ref7.tobytes()).hexdigest(), hashlib.sha256(ref0.tobytes()).hexdigest())
"""
        try:
            huge = int(open('/sys/kernel/mm/transparent_hugepage/hpage_pmd_size').read())
        except (OSError, ValueError):
            huge = 0
        if not (os.sysconf('SC_PAGESIZE') <= huge <= 32 << 20 and huge & (huge - 1) == 0):
            huge = 2 << 20
        try:
            always = '[always]' in open('/sys/kernel/mm/transparent_hugepage/enabled').read()
        except OSError:
            always = False
        # (as the library asks: huge pages given to memory that does not ask for them, and not turned off for
        # this process, which the children take after; where the process cannot be asked about, PR_GET_THP_DISABLE
        # refused, the library takes it as given none)
        import ctypes
        import resource
        try:
            gives = always and ctypes.CDLL(None).prctl(42, 0, 0, 0, 0) == 0
        except (OSError, AttributeError):
            gives = False
        # (and whether address space the process does not use counts against it: an address-space limit, or
        # strict overcommit accounting. There outputs are malloc's unless CPPZARR_OUTPUTS asks for mappings.)
        try:
            counted = int(open('/proc/sys/vm/overcommit_memory').read()) == 2
        except (OSError, ValueError):
            counted = False
        counted = counted or resource.getrlimit(resource.RLIMIT_AS)[0] != resource.RLIM_INFINITY
        m = re.match(r'(\d+)\.(\d+)', os.uname().release)
        release = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        cap = pybind11_kept_bytes()[2]
        # (a mapping is whole huge pages)
        one = -(-ov.nbytes // huge) * huge
        can_keep = release >= (4, 5) and cap >= 8 * one
        glibc = platform.libc_ver()[0] == 'glibc'
        good, seen = True, []
        settings = [('default', {}, ''), ('auto', {'CPPZARR_OUTPUTS': 'auto'}, ''), ('drop', {'CPPZARR_OUTPUTS': 'drop'}, ''),
                    ('keep', {'CPPZARR_OUTPUTS': 'keep'}, ''),
                    ('hard', {'CPPZARR_OUTPUTS': 'keep', 'CPPZARR_OUTPUT_KEEP': 'hard'}, ''),
                    ('malloc', {'CPPZARR_OUTPUTS': 'malloc'}, ''), ('first0', {'CPPZARR_OUTPUT_MALLOC_FIRST': '0'}, ''),
                    ('nothp', {}, 'nothp'), ('never', {'CPPZARR_OUTPUT_HUGE': '0'}, ''),
                    ('system', {'CPPZARR_OUTPUT_JUDGE': '0'}, ''),
                    ('judge', {'CPPZARR_OUTPUT_HUGE': '1'}, 'nothp'),
                    ('unzeroed', {'CPPZARR_OUTPUTS': 'drop', 'CPPZARR_OUTPUT_DONTNEED': '0'}, '')]
        for name, extra, nothp in settings:
            env = {k: v for k, v in os.environ.items() if not k.startswith('CPPZARR_OUTPUT')}
            env.update(extra)
            child = subprocess.run([sys.executable, '-c', code, om, oq7, oq0, ob, str(huge), nothp], env=env, capture_output=True, text=True)
            seen.append((name, child.stdout.strip() or child.stderr.strip()[-300:]))
            got = child.stdout.split()
            # (the values; nothing kept after release_buffers(); outputs of 32 MiB or more are malloc's)
            fine = len(got) == 15 and got[6] == 'False' and got[7] == 'True' and got[10] == '0' and got[13:] == [want7, want0]
            if fine and (name == 'malloc' or (counted and 'CPPZARR_OUTPUTS' not in extra)):
                # (calloc's outputs start 16 bytes into their memory, never on a huge page; whether the next
                # one of a size is where the last freed one was is malloc's own affair: glibc's heap hands
                # the same block out again or not, by what the process allocated in between)
                fine = [got[i] for i in (0, 1, 4, 5)] == ['False'] * 4 and got[8:10] == ['0', '0']
            elif fine and name == 'unzeroed':
                # (where giving a mapping's pages back is not known to leave zeros, it is unmapped instead, and
                # the next output's mapping is a new one, wherever the system puts it: on a huge page, nothing kept)
                malloc_first = glibc
                fine = ([got[i] for i in (0, 1, 4, 5)] == [str(not malloc_first), 'True', str(not malloc_first), 'True']
                        and got[8:10] == ['0', '0'])
            elif fine:
                # (malloc's first: the first output of 16 MiB and the first of 24 MiB; then mappings, taken again)
                malloc_first = glibc and name != 'first0'
                fine = got[:6] == [str(not malloc_first), 'True', 'True', 'True', str(not malloc_first), 'True']
                kept1, kept2, size, in_huge = int(got[8]), int(got[9]), int(got[11]), int(got[12])
                if name == 'drop':
                    keeps = False
                elif name in ('keep', 'hard', 'never') or nothp or not gives:
                    keeps = True
                elif name == 'system':
                    # (huge pages, as the system says, whatever pages it gave: none kept)
                    keeps = False
                elif size == one + huge and in_huge * 4 >= 3 * one:
                    # (the single read's mapping in huge pages: given back; the batches' reads, on other CPUs,
                    # may have found 4 KB pages)
                    keeps = 'first'
                else:
                    # (4 KB pages where the system has huge ones, as when it had none free; or its mapping
                    # is joined with others: either)
                    keeps = None
                if keeps is False:
                    fine = fine and kept1 == 0 and kept2 == 0
                elif keeps == 'first':
                    fine = fine and kept1 == 0 and 0 <= kept2 <= 6 * one
                elif keeps and can_keep:
                    fine = fine and kept1 == one and kept2 == 6 * one
                else:
                    fine = fine and kept1 in (0, one) and 0 <= kept2 <= 6 * one
            good = good and fine
        print(f"outputs of 4 MiB up to 32 MiB in the library's own mappings, kept for later ones (CPPZARR_OUTPUTS)  "
              f"{'OK' if good else 'FAIL'}{'' if good else f' ({seen})'}")
        ok = ok and good

        # ... and of the NUMA node its thread runs on, by default and with CPPZARR_OUTPUTS=keep: a thread that
        # has read (and freed) outputs on the CPUs of one NUMA node and then runs on those of another gets an
        # output whose pages are of that other node
        # (where the machine has two nodes this process may run on and take memory of, the system tells the
        # pages' nodes, the second node has memory free to spare, and the memory of an output made as before,
        # with CPPZARR_OUTPUTS=malloc, is seen to stay on the first node: malloc keeps freed memory for its
        # thread's next allocation. A node whose free memory is at its low watermark gives none: its threads'
        # pages then come from the other node, whatever made the output, as on a shared node whose memory one
        # node's page cache fills)
        code = (
            "import ctypes, os, sys, cppzarr\n"
            "mems = set()\n"
            "for line in open('/proc/self/status'):\n"
            "    if line.startswith('Mems_allowed_list:'):\n"
            "        for part in line.split()[1].split(','):\n"
            "            a, _, b = part.partition('-')\n"
            "            mems.update(range(int(a), int(b or a) + 1))\n"
            "def spare(n):\n"
            "    # (node n's free memory above its zones' high watermarks, bytes; None: not known)\n"
            "    try:\n"
            "        free = int([l for l in open('/sys/devices/system/node/node%d/meminfo' % n) if 'MemFree:' in l][0].split()[3]) << 10\n"
            "        high, inside = 0, False\n"
            "        for l in open('/proc/zoneinfo'):\n"
            "            f = l.split()\n"
            "            if f and f[0] == 'Node':\n"
            "                inside = int(f[1].rstrip(',')) == n\n"
            "            elif inside and len(f) == 2 and f[0] == 'high':\n"
            "                high += int(f[1]) * os.sysconf('SC_PAGESIZE')\n"
            "        return free - high\n"
            "    except (OSError, ValueError, IndexError):\n"
            "        return None\n"
            "nodes = {}\n"
            "for d in os.listdir('/sys/devices/system/node'):\n"
            "    if d.startswith('node') and d[4:].isdigit():\n"
            "        cpus = set()\n"
            "        for part in open('/sys/devices/system/node/' + d + '/cpulist').read().strip().split(','):\n"
            "            if part:\n"
            "                a, _, b = part.partition('-')\n"
            "                cpus.update(range(int(a), int(b or a) + 1))\n"
            "        cpus &= os.sched_getaffinity(0)\n"
            "        if cpus and (not mems or int(d[4:]) in mems):\n"
            "            nodes[int(d[4:])] = cpus\n"
            "number = {'x86_64': 279, 'aarch64': 239}.get(os.uname().machine)\n"
            "if len(nodes) < 2 or number is None:\n"
            "    print('skip')\n"
            "    sys.exit(0)\n"
            "(n0, c0), (n1, c1) = sorted(nodes.items())[:2]\n"
            "libc = ctypes.CDLL(None, use_errno=True)\n"
            "def where(a):\n"
            "    step = 256 << 10\n"
            "    k = a.nbytes // step - 1\n"
            "    base = (a.ctypes.data + 4095) & ~4095\n"
            "    pages = (ctypes.c_void_p * k)(*[base + i * step for i in range(k)])\n"
            "    status = (ctypes.c_int * k)()\n"
            "    if libc.syscall(number, 0, ctypes.c_ulong(k), pages, None, status, 0) != 0:\n"
            "        return 'skip'\n"
            "    return ','.join(str(x) for x in sorted(set(x for x in status if x >= 0)))\n"
            "os.sched_setaffinity(0, c0)\n"
            "for _ in range(3):\n"
            "    a = cppzarr.read_zarr(sys.argv[1], num_threads=1)\n"
            "    del a\n"
            "os.sched_setaffinity(0, c1)\n"
            "free = spare(n1)\n"
            "if free is not None and free < 1 << 30:\n"
            "    print('skip', 'node', n1, 'spares', free >> 20, 'MiB')\n"
            "    sys.exit(0)\n"
            "a = cppzarr.read_zarr(sys.argv[1], num_threads=1)\n"
            "print(n0, n1, where(a))\n")
        seen = []
        for setting in ('malloc', 'auto' if counted else None, 'keep'):
            env = {k: v for k, v in os.environ.items() if not k.startswith('CPPZARR_OUTPUT')}
            if setting is not None:
                env['CPPZARR_OUTPUTS'] = setting
            child = subprocess.run([sys.executable, '-c', code, om], env=env, capture_output=True, text=True)
            seen.append(child.stdout.split() or [child.stderr.strip()[-300:]])
        before = seen[0]
        # (shown only where the output made as before stayed on the first node, and no child found the second
        # node short of free memory)
        shown = len(before) == 3 and before[2] == before[0] and not any(now[:1] == ['skip'] for now in seen)
        good = not shown or all(len(now) == 3 and now[2] == now[1] for now in seen[1:])
        print(f"outputs on pages of the NUMA node their thread runs on  "
              f"{'OK' if good else 'FAIL'}{'' if shown and good else f' (not shown here: {seen})' if good else f' ({seen})'}")
        ok = ok and good

        # ... and where address space the process does not use counts against it (an address-space limit, as
        # ulimit -v sets, or strict overcommit accounting), outputs are malloc's as before, whose memory a later
        # allocation can take: a process sets a limit 2 GiB above what it has mapped, reads 256 outputs of 4 MiB
        # and frees them, and then allocates 768 MiB (mappings, of 6 MiB each and kept mapped, left too little).
        # With CPPZARR_OUTPUTS said, mappings are made there too, and when there is no address space for another
        # one, those not in use are unmapped for it: a process leaves 64 mappings of 4 MiB idle, sets a limit 8 MiB
        # above what it has mapped, and reads an output of 16 MiB.
        # (Arrays with no chunks, so that no memory is touched. Not where this process has such a limit itself.)
        s4 = os.path.join(tmp, "output_maps_none4.zarr")
        s16 = os.path.join(tmp, "output_maps_none16.zarr")
        cppzarr.create_zarr(s4, (2, 1024, 1024), np.uint16, chunks=(2, 1024, 1024))
        cppzarr.create_zarr(s16, (8, 1024, 1024), np.uint16, chunks=(8, 1024, 1024))
        code = """
import resource, sys
import numpy as np, cppzarr
s4, s16, huge, how = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def mapped():
    for line in open('/proc/self/status'):
        if line.startswith('VmSize:'):
            return int(line.split()[1]) << 10
def limit(more):
    resource.setrlimit(resource.RLIMIT_AS, (mapped() + more, resource.getrlimit(resource.RLIMIT_AS)[1]))
if how == 'limit':
    a = cppzarr.read_zarr(s4, num_threads=1)
    del a
    limit(2 << 30)
    hold = [cppzarr.read_zarr(s4, num_threads=1) for _ in range(256)]
    aligned = sum(h.ctypes.data % huge == 0 for h in hold)
    zeros = all(not h.any() for h in hold[::32])
    del hold
    try:
        big = np.empty(768 << 20, np.uint8)
        got = True
    except MemoryError:
        got = False
    print(aligned, zeros, got)
else:
    a = cppzarr.read_zarr(s16, num_threads=1)
    del a
    hold = [cppzarr.read_zarr(s4, num_threads=1) for _ in range(64)]
    aligned = sum(h.ctypes.data % huge == 0 for h in hold)
    del hold
    limit(8 << 20)
    b = cppzarr.read_zarr(s16, num_threads=1)
    print(aligned, b.ctypes.data % huge == 0, not b.any())
"""
        good, seen = True, []
        if not counted:
            for how, extra in (('limit', {}), ('retry', {'CPPZARR_OUTPUTS': 'drop'})):
                env = {k: v for k, v in os.environ.items() if not k.startswith('CPPZARR_OUTPUT')}
                env.update(extra)
                child = subprocess.run([sys.executable, '-c', code, s4, s16, str(huge), how], env=env, capture_output=True, text=True)
                seen.append((how, child.stdout.strip() or child.stderr.strip()[-300:]))
                got = child.stdout.split()
                if how == 'limit':
                    # (a malloc'd output starts 16 bytes into its block: on a huge page by chance, if ever)
                    good = good and len(got) == 3 and got[0].isdigit() and int(got[0]) <= 2 and got[1:] == ['True', 'True']
                else:
                    good = good and got == ['64', 'True', 'True']
        print(f"outputs malloc'd under an address-space limit, and idle mappings unmapped when there is no room for one  "
              f"{'OK' if good else 'FAIL'}{' (not shown here: this process has a limit)' if counted else '' if good else f' ({seen})'}")
        ok = ok and good

        # ... and the judgment of a mapping's page size, in processes without huge pages where the library is told
        # to go by what it sees (CPPZARR_OUTPUT_HUGE=1), by the bytes kept after each of five reads was freed:
        # - an output of 4.5 MiB, in a mapping of 6, is kept with its pages as one of 16 MiB is: its page faults
        #   are held against its own bytes;
        # - in a child made by fork(), where the reads of the thread that forked run on another thread of the
        #   child's (CPPZARR_FORK_DIRECT=0 here: by default calls of one thread stay on the forking thread), so
        #   that its own page faults tell nothing: the mapping is kept once giving its pages back was seen to
        #   take long, as after reads of two threads, which are judged that way too, in a process that did not
        #   fork (where those do not show it here, it is not asked of the child).
        o45 = os.path.join(tmp, "output_maps_45.zarr")
        v45 = rng.integers(1, 60000, size=(9, 512, 512), dtype=np.uint16)
        cppzarr.write_zarr(o45, v45, chunks=(1, 512, 512), cname='zstd')
        code = """
import ctypes, json, os, sys
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import cppzarr
from cppzarr.cppzarr import pybind11_kept_bytes
p, how = sys.argv[1], sys.argv[2]
def kept(threads):
    seen = []
    for _ in range(5):
        a = cppzarr.read_zarr(p, num_threads=threads)
        del a
        seen.append(pybind11_kept_bytes()[0])
    return seen
if how == 'forked':
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            os.write(w, json.dumps(kept(1)).encode())
        finally:
            os._exit(0)
    os.close(w)
    data = b''
    while True:
        part = os.read(r, 65536)
        if not part:
            break
        data += part
    os.waitpid(pid, 0)
    print(data.decode())
else:
    print(json.dumps(kept(int(how))))
"""
        runs, seen = {}, []
        for name, path, how in (('one thread', om, '1'), ('4.5 MiB', o45, '1'), ('two threads', om, '2'), ('forked', om, 'forked')):
            env = {k: v for k, v in os.environ.items() if not k.startswith('CPPZARR_OUTPUT')}
            env.update({'CPPZARR_OUTPUTS': 'auto', 'CPPZARR_OUTPUT_HUGE': '1'})
            if how == 'forked':
                env['CPPZARR_FORK_DIRECT'] = '0'
            child = subprocess.run([sys.executable, '-c', code, path, how], env=env, capture_output=True, text=True)
            seen.append((name, child.stdout.strip() or child.stderr.strip()[-300:]))
            try:
                runs[name] = json.loads(child.stdout)
            except ValueError:
                runs[name] = None
        good = all(isinstance(v, list) and len(v) == 5 for v in runs.values())
        told = False
        if good and can_keep:
            n45 = -(-v45.nbytes // huge) * huge
            good = runs['one thread'][-1] == one and runs['4.5 MiB'][-2:] == [n45, n45]
            # (whether the time it takes to give 4 KB pages back tells here)
            told = runs['two threads'][-1] == one
            good = good and (not told or runs['forked'][-1] == one)
        print(f"a mapping's page size judged for a 4.5 MiB output, and in a child made by fork()  "
              f"{'OK' if good else 'FAIL'}{'' if good and told else f' (the child not shown here: {seen})' if good else f' ({seen})'}")
        ok = ok and good
        for q in (om, oq7, oq0, ob, s4, s16, o45):
            shutil.rmtree(q, ignore_errors=True)

    # Data converted to an array's type in a child made by fork() after this process converted data with
    # several threads (as PyTorch's DataLoader workers and multiprocessing pools fork): GCC's OpenMP keeps
    # the forking thread's team, whose threads are not in the child, so there the conversion runs on a
    # thread of the child's, as reads and writes do (the conversions hung there before)
    if hasattr(os, 'fork'):
        import signal
        import warnings
        fk = os.path.join(tmp, "fork_convert.zarr")
        fd = rng.random((32, 256, 256)) * 1000
        # (a region written into an existing array of another type is converted to it)
        region = dict(start_coords=[0, 0, 0], end_coords=list(fd.shape))
        cppzarr.write_zarr(fk, np.zeros(fd.shape, np.uint16), chunks=[16, 128, 128])
        cppzarr.write_zarr(fk, fd, num_threads=4, **region)
        with warnings.catch_warnings():
            # (Python warns that a process with threads forks: that is the case tested)
            warnings.simplefilter('ignore', DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            code = 3
            try:
                signal.alarm(120)
                fk2 = fk + "_child"
                cppzarr.write_zarr(fk2, np.zeros(fd.shape, np.uint16), chunks=[16, 128, 128])
                cppzarr.write_zarr(fk2, fd, num_threads=4, **region)
                code = 0 if np.array_equal(cppzarr.read_zarr(fk2), matlab_cast(fd, np.uint16)) else 1
            except BaseException:
                code = 2
            os._exit(code)
        _, status = os.waitpid(pid, 0)
        good = os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 and np.array_equal(cppzarr.read_zarr(fk), matlab_cast(fd, np.uint16))
        print(f"data converted in a child made by fork() after converting with several threads  {'OK' if good else 'FAIL'}"
              + ('' if good else f" (child's status {status})"))
        ok = ok and good

    # A child made by fork() while another thread held the batches' locks (their pools' and their trials') reads a batch:
    # its locks are new (a held one would make its first batch wait for good)
    if hasattr(os, 'fork'):
        import signal
        import threading
        import warnings
        from cppzarr import cppzarrwrappers as czw
        fb = os.path.join(tmp, "fork_batch.zarr")
        bd = np.arange(16 * 32 * 32, dtype=np.uint16).reshape(16, 32, 32)
        cppzarr.write_zarr(fb, bd, chunks=[8, 16, 16])
        held, done = threading.Event(), threading.Event()

        def hold_locks():
            with czw._pools_lock, czw._trials_lock:
                held.set()
                done.wait(60)
        holder = threading.Thread(target=hold_locks)
        holder.start()
        held.wait(10)
        holding = held.is_set()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            code = 3
            try:
                signal.alarm(30)
                got = cppzarr.read_zarr_batch([(fb, [0, 0, 0], [8, 32, 32]), (fb, [8, 0, 0], [16, 32, 32])], num_threads=2)
                czw._extras_allowed(2)
                code = 0 if np.array_equal(np.concatenate(got), bd) else 1
            except BaseException:
                code = 2
            os._exit(code)
        done.set()
        holder.join()
        _, status = os.waitpid(pid, 0)
        good = holding and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        print(f"a batch read in a child made by fork() while another thread held the batches' locks  {'OK' if good else 'FAIL'}"
              + ('' if good else f" (child's status {status}" + ('' if holding else ", the locks not held") + ")"))
        ok = ok and good

    # ... and such a child reads and writes with the threads num_threads gives it, or the process's default
    # (here OMP_NUM_THREADS=3), as a process that did not fork does: the child's thread for the forking thread's
    # parallel regions takes on what that thread's own regions would run with, and calls of one thread stay on
    # the forking thread. (It ran with the process's default whatever num_threads said: every worker of a data
    # loader or a multiprocessing pool on every CPU.) Counted (Linux) as the child's threads after a read and
    # after a write on the thread that forked: that thread, the child's thread for regions, and the other
    # threads of that thread's team, so 1, 5 and 4 for num_threads 1, 4 and unset; and with
    # CPPZARR_FORK_DIRECT=0, where calls of one thread take the child's thread too, 2, 5 and 4. The parent
    # reads with 4 threads before each fork, so that its thread has a team then (the case that hung). The
    # read is of a shard, whose reads start no thread of the read pool.
    if sys.platform.startswith('linux'):
        ft = os.path.join(tmp, "fork_threads.zarr")
        cppzarr.write_zarr(ft, rng.integers(1, 60000, size=(32, 128, 128), dtype=np.uint16), chunks=[16, 64, 64],
                           zarr_format=3, shards=[32, 128, 128])
        code = """
import json, os, signal, sys, warnings
import numpy as np, cppzarr
p, w = sys.argv[1], sys.argv[2]
def threads():
    return len(os.listdir('/proc/self/task'))
a = cppzarr.read_zarr(p, num_threads=4)
res = {}
for n in (1, 4, None):
    kw = {} if n is None else {'num_threads': n}
    r, wr = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        os.close(r)
        out = 'no result'
        try:
            signal.alarm(120)
            start = threads()
            b = cppzarr.read_zarr(p, **kw)
            after_read = threads()
            cppzarr.write_zarr(w + str(n) + '.zarr', b, chunks=[16, 64, 64], **kw)
            after_write = threads()
            c = cppzarr.read_zarr(w + str(n) + '.zarr', **kw)
            out = [start, after_read, after_write, bool(np.array_equal(a, b) and np.array_equal(a, c))]
        except BaseException as e:
            out = repr(e)[:120]
        os.write(wr, json.dumps(out).encode())
        os._exit(0)
    os.close(wr)
    data = b''
    while True:
        part = os.read(r, 65536)
        if not part:
            break
        data += part
    os.close(r)
    os.waitpid(pid, 0)
    res[str(n)] = json.loads(data) if data else 'no answer (the child hung or died)'
print(json.dumps(res))
"""
        def forked_threads(extra):
            env = {k: v for k, v in os.environ.items() if not k.startswith('CPPZARR_FORK') and k not in ('OMP_DYNAMIC', 'OMP_THREAD_LIMIT')}
            env['OMP_NUM_THREADS'] = '3'
            env.update(extra)
            tag = 'regions_' if extra else ''
            try:
                child = subprocess.run([sys.executable, '-c', code, ft, os.path.join(tmp, 'fork_threads_' + tag)], env=env,
                                       capture_output=True, text=True, timeout=600)
                return json.loads(child.stdout), child.stdout.strip() or child.stderr.strip()[-300:]
            except (ValueError, subprocess.TimeoutExpired) as e:
                return {}, repr(e)[:300]
        # (a call of one thread stays on the thread that forked, which then starts no thread at all, and does not
        # hang there after the parent's read with 4 threads, where GCC's OpenMP still keeps that thread's team:
        # a region of one thread needs none of its threads)
        got, seen = forked_threads({})
        good = got == {'1': [1, 1, 1, True], '4': [1, 5, 5, True], 'None': [1, 4, 4, True]}
        print(f"a forked child reads and writes with the threads num_threads gives it  {'OK' if good else 'FAIL'}"
              + ('' if good else f" ({seen})"))
        ok = ok and good
        got, seen = forked_threads({'CPPZARR_FORK_DIRECT': '0'})
        good = got == {'1': [1, 2, 2, True], '4': [1, 5, 5, True], 'None': [1, 4, 4, True]}
        print(f"... and with CPPZARR_FORK_DIRECT=0, calls of one thread on the child's thread for regions  "
              f"{'OK' if good else 'FAIL'}" + ('' if good else f" ({seen})"))
        ok = ok and good
        for q in [ft] + [os.path.join(tmp, f'fork_threads_{t}{n}.zarr') for t in ('', 'regions_') for n in (1, 4, None)]:
            shutil.rmtree(q, ignore_errors=True)

    # A chunk file that is there but cannot be opened (no permission) fails the read with one thread and with
    # several (into an out= array, with the library's error, which names it), where one that is not there reads
    # as the fill value (POSIX; not as root, who may open it anyway)
    if os.name == 'posix' and os.geteuid() != 0:
        pd = os.path.join(tmp, "open_denied.zarr")
        pa = (rng.random((64, 64, 64)) * 1000).astype(np.uint16) + 1
        cppzarr.write_zarr(pd, pa, chunks=[16, 16, 16])
        chunk_files = sorted(os.path.join(r, f) for r, _, fs in os.walk(pd) for f in fs
                             if f not in ('.zarray', '.zattrs', '.zgroup', 'zarr.json'))
        denied = chunk_files[len(chunk_files) // 2]
        seen = []
        good = True
        os.chmod(denied, 0)
        try:
            for th in (1, 4):
                for into in (None, np.empty(pa.shape, pa.dtype)):
                    try:
                        cppzarr.read_zarr(pd, num_threads=th, out=into)
                        seen.append(f'{th} threads{"" if into is None else ", out="}: no error')
                        good = False
                    except Exception as e:
                        if into is not None and (os.path.basename(pd) not in str(e) or 'could not be opened' not in str(e)):
                            seen.append(f'{th} threads, out=: {e}')
                            good = False
        finally:
            os.chmod(denied, 0o644)
        os.rename(denied, denied + '_away')
        try:
            got = cppzarr.read_zarr(pd, num_threads=4)
            good = good and int((got == 0).sum()) == 16 ** 3 and np.array_equal(got[got != 0], pa[got != 0])
        finally:
            os.rename(denied + '_away', denied)
        print(f"a chunk file that cannot be opened fails the read, one that is not there reads as the fill value  "
              f"{'OK' if good else 'FAIL'}{'' if good else f' ({seen})'}")
        ok = ok and good

    ok = ok and test_unreadable_chunks(tmp, rng)
    ok = ok and test_blosc2_chunks(tmp, rng)
    ok = ok and test_batch_late_readers(tmp)
    # Reading into GPU memory (with an NVIDIA GPU and CuPy or PyTorch; with nvCOMP or without): the same
    # values as reading into host memory, for every data type and codec, sharded or not,
    # regions that cut chunks, missing chunks, both orders, CuPy arrays and PyTorch tensors,
    # batches of several arrays; and the outputs refused
    # (the wrapper's line of lent GPU calls, with stand-ins for the allocators: no GPU needed)
    ok = ok and test_lend_default(tmp)
    ok = ok and test_chunks_of_no_size(tmp)
    ok = ok and test_lend_off_asks_nothing(tmp)
    ok = ok and test_read_marker(tmp)
    ok = ok and test_exit_beside_calls(tmp)
    ok = ok and test_lend_line(tmp)
    ok = ok and test_region_write_garbage(tmp)
    ok = ok and test_cupy_context()
    ok = ok and test_gpu_context_ended(tmp)
    ok = ok and test_gpu_idle()
    ok = ok and test_gpu_lender()
    ok = ok and test_threads_walk()
    gpu_ok, why = cppzarr.gpu_available()
    libs = []
    if gpu_ok:
        try:
            import cupy
            libs.append('cupy')
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                libs.append('torch')
        except Exception:
            pass
    # (an interrupt pending as the real GPU bindings return or raise: without a GPU its CPU cases)
    ok = ok and test_interrupt_order(tmp, libs)
    if not gpu_ok or not libs:
        # (nothing kept: freeing is nothing)
        cppzarr.gpu_release_buffers()
        if not gpu_ok:
            # (without a GPU or its driver, gpu_nvcomp_version() gives gpu_available()'s reason)
            nv = cppzarr.gpu_nvcomp_version()
            good = why != '' and nv == (None, why)
            print(f"gpu_nvcomp_version() without a GPU  {'OK' if good else f'FAIL ({nv!r}, where gpu_available() said {why!r})'}")
            ok = ok and good
            ok = ok and test_gpu_error_without_gpu(tmp, why)
        print(f"reading into GPU memory  skipped ({why or 'no CuPy or PyTorch'})")
        print(f"writing from GPU memory  skipped ({why or 'no CuPy or PyTorch'})")
    else:
        ok = ok and test_gpu(tmp, rng, libs)
        ok = ok and test_gpu_idle_reads(tmp, libs)
        ok = ok and test_gpu_idle_training(tmp, libs)
        ok = ok and test_gpu_write(tmp, rng, libs)
        ok = ok and test_gpu_nvcomp(tmp, rng, libs)
        ok = ok and test_gpu_nvcomp_start(tmp, libs)
        ok = ok and test_gpu_nvcomp_start_unlent(tmp, libs)
        ok = ok and test_gpu_lent_in_vain(tmp, libs)
        ok = ok and test_gpu_lend_cupy_unasked(tmp, libs)
        ok = ok and test_gpu_memory(tmp, libs)
        ok = ok and test_gpu_lend_off(tmp, libs)
        ok = ok and test_gpu_lending(tmp, libs)
        ok = ok and test_gpu_lending_pressure(tmp, libs)
        ok = ok and test_gpu_lending_contexts(tmp, libs)
        ok = ok and test_gpu_gate(tmp, libs)
        ok = ok and test_gpu_errors(tmp, rng, libs)
        ok = ok and test_gpu_load_lock(tmp)
        ok = ok and test_gpu_capture(tmp, libs)
        ok = ok and test_gpu_read_streams(tmp, libs)
        ok = ok and test_gpu_byte_order(tmp, libs)
        ok = ok and test_gpu_given_streams(tmp, libs)
        ok = ok and test_gpu_current_stream(tmp, libs)
        ok = ok and test_gpu_own_context(tmp, libs)
        ok = ok and test_gpu_work_memory(tmp, libs)
        ok = ok and test_gpu_checksums(tmp, libs)
        ok = ok and test_gpu_torch_marks(tmp, libs)
        ok = ok and test_gpu_copy_after_stream(tmp, libs)
        ok = ok and test_gpu_copy_in_other_block(tmp, libs)

    if not ok:
        sys.exit("cppzarr Python round-trip test FAILED")
    print("cppzarr Python round-trip tests PASSED")


def test_unreadable_chunks(tmp, rng):
    """A chunk that is there but is not a whole chunk is an error, not the fill value, nor what the buffers held
    before: only a chunk file (or shard, or a shard's entry) that is not there reads as the fill value. Whole reads, reads
    of regions, batches (1 and 4 threads) and writes of a region of the chunk (which read it first, and leave every file
    as it was), of v2 and v3 arrays, sharded or not, of each compressor. The chunk: a valid one of fewer bytes than a chunk's
    (gzip and zlib also in two members), one of no bytes, one cut short; a file nobody may read, a folder in its place,
    a folder of its path nobody may search; the shard: no bytes, cut in its chunks and in its index, an index entry
    past its end. A read into an array (out=) and a write name the chunk or its shard."""
    fill = 7
    shape, chunk, shard = (40, 24, 18), [16, 16, 8], [32, 16, 16]
    data = (rng.integers(0, 50, shape) + 1000).astype(np.uint16)
    chunk_bytes = 16 * 16 * 8 * 2
    codecs = {'zstd': 'zstd', 'lz4': 'lz4', 'blosc zlib': 'zlib', 'gzip': 'gzip', 'none': 'none', 'zstd codec': 'zstd', 'zlib codec': 'zlib'}
    seen = []
    cases = 0

    def crc32c(b):
        c = 0xffffffff
        for x in b:
            c ^= x
            for _ in range(8):
                c = (c >> 1) ^ (0x82f63b78 if c & 1 else 0)
        return (c ^ 0xffffffff).to_bytes(4, 'little')

    def files(path):
        return {os.path.join(r, f): open(os.path.join(r, f), 'rb').read() for r, _, fs in os.walk(path) for f in fs}

    def make(codec, zf, sharded):
        path = os.path.join(tmp, 'unreadable.zarr')
        shutil.rmtree(path, ignore_errors=True)
        cppzarr.create_zarr(path, shape, dtype=np.uint16, cname=codecs[codec], chunks=chunk, shards=shard if sharded else None,
                            zarr_format=zf, order='C', dimension_separator='/')
        m = os.path.join(path, 'zarr.json' if zf == 3 else '.zarray')
        meta = load_json(m)
        meta['fill_value'] = fill
        if codec.endswith(' codec'):
            if zf == 2:
                meta['compressor'] = {'id': codec.split()[0], 'level': 1}
            else:
                at = meta['codecs'][0]['configuration'] if sharded else meta
                at['codecs'] = [c for c in at['codecs'] if c['name'] != 'blosc'] + [{'name': 'zstd', 'configuration': {'level': 1, 'checksum': False}}]
        with open(m, 'w') as f:
            json.dump(meta, f)
        cppzarr.write_zarr(path, data, start_coords=[0, 0, 0], end_coords=list(shape))
        return path, os.path.join(path, *(['c'] if zf == 3 else []), '0', '0', '0')

    def refused(path, what, names=('0/0/0', '0.0.0')):
        """Every way of reading the first chunk fails, and so does writing into it, with an error that has one of names."""
        nonlocal cases
        good = True
        region = ([1, 2, 1], [9, 12, 7])
        before = None
        for th in (1, 4):
            for s, e in ((None, None), region):
                n = shape if s is None else tuple(b - a for a, b in zip(s, e))
                for into in (None, np.zeros(n, np.uint16), np.zeros(n, np.uint16, order='F')):
                    for way in ('read', 'batch'):
                        cases += 1
                        try:
                            if way == 'read':
                                got = cppzarr.read_zarr(path, s, e, num_threads=th, out=into)
                            else:
                                other = ([32, 16, 8], [40, 24, 16])
                                got = cppzarr.read_zarr_batch([(path, *other) + ((None,) if into is None else (np.zeros((8, 8, 8), np.uint16),)),
                                                               (path, s, e, into)], num_threads=th)[1]
                            want = data if s is None else data[tuple(slice(a, b) for a, b in zip(s, e))]
                            held = 'the right values' if np.array_equal(got, want) else 'the fill value' if (got[:8, :10, :6] == fill).all() else 'other values'
                            why = f'no error, {held}'
                        except Exception as x:
                            why = str(x)
                            if into is None or any(n in why.replace('\\', '/') for n in names):
                                continue
                        seen.append(f'{what}: {way} of {"all" if s is None else "a region"}, {th} threads{"" if into is None else ", out="}: {why}')
                        good = False
        for uuid in (True, False):
            cases += 1
            try:
                cppzarr.write_zarr(path, np.full((3, 2, 4), 9, np.uint16), start_coords=[1, 1, 1], end_coords=[4, 3, 5], uuid=uuid)
                why = 'no error'
            except Exception as x:
                why = str(x)
                if any(n in why.replace('\\', '/') for n in names):
                    continue
            seen.append(f'{what}: a region written: {why}')
            good = False
        return good

    def damaged(path, file, what, content):
        with open(file, 'rb') as f:
            was = f.read()
        with open(file, 'wb') as f:
            f.write(content)
        before = files(path)
        good = refused(path, what)
        if files(path) != before:
            seen.append(f'{what}: the write that failed changed the array\'s files')
            good = False
        with open(file, 'wb') as f:
            f.write(was)
        return good

    def valid(codec, raw):
        """raw's bytes as codec stores them."""
        if codec == 'gzip':
            return gzip.compress(raw, 1)
        if codec == 'zlib codec':
            return zlib.compress(raw, 1)
        if codec == 'none':
            return raw
        if not raw:
            # (a frame of no bytes; blosc's header alone)
            return bytes.fromhex('28b52ffd2000010000') if codec == 'zstd codec' else bytes.fromhex('02013301000000000100000010000000')
        p = os.path.join(tmp, 'unreadable_part.zarr')
        shutil.rmtree(p, ignore_errors=True)
        cppzarr.create_zarr(p, [len(raw) // 2], dtype=np.uint16, cname=codecs[codec], chunks=[len(raw) // 2], dimension_separator='.')
        if codec == 'zstd codec':
            meta = load_json(os.path.join(p, '.zarray'))
            meta['compressor'] = {'id': 'zstd', 'level': 1}
            with open(os.path.join(p, '.zarray'), 'w') as f:
                json.dump(meta, f)
        part = np.frombuffer(raw, np.uint16)
        cppzarr.write_zarr(p, part, start_coords=[0], end_coords=[len(part)])
        with open(os.path.join(p, '0'), 'rb') as f:
            return f.read()

    ok = True
    raw = data[:16, :16, :8].tobytes()
    assert len(raw) == chunk_bytes
    for codec in codecs:
        for zf, sharded in ((2, False), (3, False), (3, True)):
            if codec == 'zlib codec' and zf == 3:
                continue
            name = f'{codec}, v{zf}{" shards" if sharded else ""}'
            path, file = make(codec, zf, sharded)
            with open(file, 'rb') as f:
                whole = f.read()
            entries = 16 * 4 if sharded else 0   # (2x1x2 inner chunks)
            index = whole[len(whole) - entries - 4:-4] if sharded else b''
            if sharded:
                off, n = (int.from_bytes(index[i:i + 8], 'little') for i in (0, 8))
                stored = whole[off:off + n]
            else:
                stored = whole

            def with_chunk(b, at=None):
                if not sharded:
                    return b
                body = whole[:len(whole) - entries - 4]
                i = (len(body) if at is None else at).to_bytes(8, 'little') + len(b).to_bytes(8, 'little') + index[16:]
                return body + b + i + crc32c(i)

            good = np.array_equal(cppzarr.read_zarr(path), data)
            bad = {'of no bytes': b'', 'of its first 5 bytes': stored[:5], 'of its first 14 bytes': stored[:14],
                   'of its first half': stored[:len(stored) // 2], 'without its last byte': stored[:-1],
                   'valid, of half a chunk': valid(codec, raw[:chunk_bytes // 2]), 'valid, of no elements': valid(codec, b'')}
            if codec in ('gzip', 'zlib codec'):
                bad['valid, of two members of a quarter each'] = valid(codec, raw[:chunk_bytes // 4]) + valid(codec, raw[chunk_bytes // 4:chunk_bytes // 2])
            for what, b in bad.items():
                good = damaged(path, file, f'{name}: a chunk {what}', with_chunk(b)) and good
            if codec in ('gzip', 'zlib codec'):
                # (two members that make a whole chunk read, and are written into)
                with open(file, 'wb') as f:
                    f.write(with_chunk(valid(codec, raw[:1000]) + valid(codec, raw[1000:])))
                two = np.array_equal(cppzarr.read_zarr(path), data) and np.array_equal(cppzarr.read_zarr_batch([(path, [1, 2, 3], [9, 9, 8])])[0], data[1:9, 2:9, 3:8])
                cppzarr.write_zarr(path, data[1:4, 1:3, 1:5], start_coords=[1, 1, 1], end_coords=[4, 3, 5])
                two = two and np.array_equal(cppzarr.read_zarr(path), data)
                if not two:
                    seen.append(f'{name}: a chunk of two members')
                good = good and two
                with open(file, 'wb') as f:
                    f.write(whole)
            if sharded:
                past = with_chunk(stored, at=len(whole) + 1000)
                for what, b in {'of no bytes': b'', 'cut in its chunks': whole[:len(whole) // 3], 'cut in its index': whole[:-entries // 2],
                                'without its last byte': whole[:-1], 'with an index entry past its end': past}.items():
                    good = damaged(path, file, f'{name}: a shard {what}', b) and good
            # a folder in the file's place; then (POSIX, not as root) a file nobody may read, and a folder of the path
            # nobody may search: the file cannot be seen, which is not that it is not there
            os.rename(file, file + '_away')
            os.mkdir(file)
            good = refused(path, f'{name}: a folder in the file\'s place') and good
            os.rmdir(file)
            got = cppzarr.read_zarr(path)
            covered = tuple(slice(0, n) for n in (shard if sharded else chunk))
            want = data.copy()
            want[covered] = fill
            if not np.array_equal(got, want):
                seen.append(f'{name}: a file that is not there does not read as the fill value')
                good = False
            os.rename(file + '_away', file)
            if os.name == 'posix' and os.geteuid() != 0:
                # (the folder holds the chunks beside it too: the error names the one it came to first)
                for what, p, names in ((f'{name}: a file nobody may read', file, ('0/0/0',)),
                                       (f'{name}: a folder of the path nobody may search', os.path.dirname(file), ('0/0/',))):
                    mode = os.stat(p).st_mode & 0o777
                    os.chmod(p, 0)
                    try:
                        good = refused(path, what, names) and good
                    finally:
                        os.chmod(p, mode)
            good = good and np.array_equal(cppzarr.read_zarr(path), data)
            ok = ok and good
    for s in seen[:40]:
        print('  ' + s)
    print(f"chunks that are there but not whole or not readable are errors, not values ({cases} reads and writes)  "
          f"{'OK' if ok else f'FAIL ({len(seen)})'}")
    return ok


def test_blosc2_chunks(tmp, rng):
    """A chunk with blosc2's own 32-byte header (all zeros, or one repeated value: python-blosc2 writes them) reads as it is,
    and so do the arrays read after it, or beside it in a batch, with chunks under and over 1 MB."""
    def array(name, shape, chunk):
        path = os.path.join(tmp, f'blosc2_{name}.zarr')
        x = rng.integers(0, 1000, shape).astype(np.uint16)
        cppzarr.write_zarr(path, x, cname='lz4', chunks=list(chunk), order='C', dimension_separator='.')
        return path, x

    good = True
    goods = [array('small', (40, 40, 40), (32, 32, 32)), array('big', (64, 128, 128), (64, 128, 128))]
    for shape, chunk in (((40, 40, 40), (32, 32, 32)), ((128, 128, 128), (64, 128, 128))):
        nbytes = 2 * chunk[0] * chunk[1] * chunk[2]
        for value in (0, 0x0807):
            path, x = array('special', shape, chunk)
            stored = b'' if value == 0 else value.to_bytes(2, 'little')
            header = bytes([5, 1, 5, 2]) + b''.join(n.to_bytes(4, 'little') for n in (nbytes, 16384, 32 + len(stored)))
            with open(os.path.join(path, '0.0.0'), 'wb') as f:
                f.write(header + bytes(15) + bytes([(1 if value == 0 else 3) << 4]) + stored)
            x[:chunk[0], :chunk[1], :chunk[2]] = value
            for threads in (1, 4):
                right = [np.array_equal(cppzarr.read_zarr(p, num_threads=threads), y) for p, y in [(path, x)] + goods + goods]
                batch = cppzarr.read_zarr_batch([(p, [0] * 3, list(y.shape)) for p, y in [(path, x)] + goods] * 2, num_threads=threads)
                right += [np.array_equal(a, y) for a, (_, y) in zip(batch, ([(path, x)] + goods) * 2)]
                if not all(right):
                    print(f'  chunks of {nbytes} bytes, value {value}, {threads} threads: {right}')
                good = good and all(right)
    print(f"chunks with blosc2's own header, and the reads after them  {'OK' if good else 'FAIL'}")
    return good


def test_batch_late_readers(tmp):
    """read_zarr_batch raises a failed read's error only once every read has ended, those of the readers that another
    reader started as the caller looked at its readers too: one missed would still write into the caller's outs. In the
    order that missed them, forced by events, whatever the threads' timing: the caller has taken its list of readers and
    asks whether the first has ended; only then does that one's first read end, so that it starts two more; their reads
    begin, its next read fails and it ends; and the caller has its answer. The two end their reads only when the caller
    waits for them, or once the call has raised. (A caller that looks with the batch's lock held lets no reader start
    others meanwhile, and is not held.) A child process, the binding's functions stand-ins: no file, no GPU"""
    code = """
import concurrent.futures, json, sys, threading
from cppzarr import cppzarrwrappers as wr
LONG = 60   # (seconds: only so that a fault ends; one that runs out is told as late)
late, held, asked, me = [], [], [], threading.get_ident()
looked, go, change = threading.Event(), threading.Event(), threading.Condition()
first, under, begun = [], set(), []
class Out:
    writes = 0
def until(event, what):
    if not event.wait(LONG): late.append(what)
def read(opened, start, end, order, each, out, adaptive):
    t = threading.get_ident()
    if not first:
        first.append(t)
        until(looked, 'the look')
        return 0
    if t == first[0]:
        with change:
            if not change.wait_for(lambda: len(begun) == 2, LONG): late.append('the others')
        raise ValueError('damaged')
    with change:
        under.add(t); begun.append(t); change.notify_all()
    until(go, 'the wait')
    out.writes += 1
    with change:
        under.discard(t); change.notify_all()
    return 0
wr.pybind11_open_zarrs = lambda paths: [1]
wr.pybind11_on_network = wr.pybind11_read_times_available = lambda *a: True
wr.pybind11_last_read_times = lambda: (1.0, 5.0)
wr.pybind11_read_zarr_opened = read
wr._is_gpu_memory = lambda out: False
wr._process_read_bytes = lambda: None
wr._readers_wanted = lambda threads, most, cpu, waited: 3
wr._READS_PER_THREAD = 4
real_done, real_wait = concurrent.futures.Future.done, wr.wait
def done(self):
    if threading.get_ident() == me and not looked.is_set():
        f = sys._getframe(1)
        while f.f_code.co_name != 'read_zarr_batch': f = f.f_back
        # (until the look the only other reader is in its first read, without the lock: held, it is the caller's)
        locked = f.f_locals['lock'].locked()
        asked.append(self)
        looked.set()
        if not locked: concurrent.futures.wait([self], LONG)
        held.append('locked' if locked else 'ended' if real_done(self) else 'not ended')
    return real_done(self)
def wait(readers, *a, **k):
    # (the caller waits for the readers added, the first having ended)
    if asked and asked[0] not in readers: go.set()
    return real_wait(readers, *a, **k)
concurrent.futures.Future.done, wr.wait = done, wait
outs = [Out() for _ in range(8)]
try:
    wr.read_zarr_batch([('a', [0, 0, i], [8, 8, i+1], o) for i, o in enumerate(outs)], num_threads=1)
    how = 'returned'
except Exception as e:
    how = f'{type(e).__name__}: {e}'
with change:
    left = len(under)
before = sum(o.writes for o in outs)
go.set()
with change:
    if not change.wait_for(lambda: not under, LONG): late.append('the end')
print(json.dumps({'how': how, 'look': held, 'begun': len(begun), 'under way': left,
                  'writes after': sum(o.writes for o in outs)-before, 'late': late}))
"""
    try:
        run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300)
        r = json.loads(run.stdout.strip().splitlines()[-1])
        good = (run.returncode == 0 and r['how'] == 'ValueError: damaged' and r['look'] in (['ended'], ['locked']) and
                r['begun'] == 2 and r['under way'] == 0 and r['writes after'] == 0 and not r['late'])
        said = r
    except (subprocess.TimeoutExpired, ValueError, IndexError, KeyError) as e:
        good, said = False, f'{e!r} {getattr(locals().get("run"), "stderr", "")[-600:]}'
    print(f"a batch's failed read is raised after the reads of readers added late  {'OK' if good else 'FAIL'} ({said})")
    return good


class _TwoGpus:
    """Stand-ins for CuPy, PyTorch and the driver on two GPUs, as far as the current device, CUDA context and streams of one thread go
    (seen with CuPy 14.2 and 14.3 and PyTorch, and in their sources): the CUDA runtime takes the current context's device as the current
    one, and without a context the one that cudaSetDevice last chose; cudaSetDevice makes that device's primary context, and makes it
    current also in the place of the program's own on the same device; CuPy's "with Device" and mem_info call it always, its "with
    stream" ends with the stream of the innermost "with"; PyTorch notes a device without a context, and leaves a device it is on."""
    OWN = 1000      # (a context of the program's own on device n is OWN+n, a primary one n+1, none 0)

    def __init__(self):
        import ctypes
        import types
        w, NS = self, types.SimpleNamespace
        self.begin()
        class Device:
            def __init__(self, d=None):
                self.id = w.device() if d is None else int(d)
                self.before = []
            def use(self):
                w.set_device(self.id)
            def __enter__(self):
                self.before.append(w.device())
                if self.id != w.device():
                    w.set_device(self.id)
                return self
            def __exit__(self, *e):
                w.set_device(self.before.pop())
            @property
            def mem_info(self):
                before = w.device()
                w.set_device(self.id)
                w.set_device(before)
                return w.memory()
        class Stream:
            def __init__(self, ptr=5):
                self.ptr = ptr
            def use(self):
                w.cupy_streams[w.device()] = self
            def __enter__(self):
                w.entered.append(w.device())
                self.use()
                return self
            def __exit__(self, *e):
                w.cupy_streams[w.entered.pop()] = Stream.null
            def is_capturing(self):
                return w.ask('capturing', False, self.ptr)
            def synchronize(self):
                w.ask('synchronize')
        Stream.__module__ = 'cupy.cuda.stream'
        Stream.null, Stream.ptds = Stream(0), Stream(2)
        Stream.from_external = staticmethod(lambda s: Stream(s.__cuda_stream__()[1]))
        self.Stream = Stream
        class Pool:
            # (what it takes memory from, which the wrapper compares with a new pool's)
            __slots__ = ('under',)
            def __init__(self):
                self.under = copy
            def free_all_blocks(self):
                w.ask('emptied')
            def free_bytes(self):
                return w.ask('cached', 8)
            def total_bytes(self):
                return w.ask('all cached', 8)
            def malloc(self, n):
                return w.ask('block', NS(ptr=64))
        def copy(a, *args, **k):
            w.ask('copy')
            return a
        pool = Pool()
        rt = NS(streamIsCapturing=lambda h: w.ask('capturing', 0, h), memGetInfo=lambda: w.memory(), streamSynchronize=lambda h: w.ask('synchronize'),
                eventCreateWithFlags=lambda f: w.ask('event', 1), eventDisableTiming=2, eventRecord=lambda e, h: (w.streams.append(h), w.ask('record')),
                streamWaitEvent=lambda h, e, f: (w.streams.append(h), w.ask('wait')), eventDestroy=lambda e: w.ask('destroy'), getDevice=lambda: w.device())
        cp = self.cupy = types.ModuleType('cupy')
        cp.ascontiguousarray, cp.asarray = copy, lambda a: a
        cp.empty = lambda *a, **k: w.ask('array', NS(ptr=64))
        cp.cuda = NS(Device=Device, Stream=Stream, runtime=rt, MemoryPool=Pool, get_allocator=lambda: pool.malloc, alloc=pool.malloc,
                     driver=NS(ctxGetCurrent=lambda: w.context, ctxSetCurrent=w.set_context),
                     get_current_stream=lambda: w.cupy_streams[w.device()])
        class TorchDevice:
            type = 'cuda'
            def __init__(self, d):
                self.index = d
        class TorchStream:
            def __init__(self, h=0, device=0):
                self.cuda_stream, self.device = h, TorchDevice(getattr(device, 'index', device))
            def synchronize(self):
                # (its own guard: to the stream's device and back)
                before = w.exchange(self.device.index)
                w.ask('synchronize')
                w.leave(before)
            def wait_event(self, e):
                w.streams.append(self.cuda_stream)
                w.ask('wait')
        TorchStream.__module__ = 'torch.cuda.streams'
        class within:
            def __init__(self, enter, leave):
                self.enter, self.leave = enter, leave
            def __enter__(self):
                self.before = self.enter()
            def __exit__(self, *e):
                self.leave(self.before)
        index = lambda d: getattr(d, 'index', d)
        def set_stream(s):
            if s.device.index != w.torch_device():
                w.exchange(s.device.index)
            w.torch_streams[s.device.index] = s
        def there(d, name, r):
            before = w.exchange(index(d))
            r = w.ask(name, r)
            w.leave(before)
            return r
        th = self.torch = types.ModuleType('torch')
        th.bfloat16 = 'bfloat16'
        th.cuda = NS(current_device=self.torch_device, _exchange_device=self.exchange, _maybe_exchange_device=self.leave,
                     set_device=self.set_torch, device=lambda d: within(lambda: w.exchange(index(d)), w.leave),
                     current_stream=lambda d=None: w.torch_streams[w.torch_device() if d is None else index(d)], set_stream=set_stream,
                     stream=lambda s: within(lambda: (w.torch_streams[s.device.index], set_stream(s))[0], set_stream),
                     ExternalStream=TorchStream, default_stream=lambda d: TorchStream(0, d), is_initialized=lambda: True,
                     Event=lambda: NS(record=lambda s: (w.streams.append(s.cuda_stream), w.ask('record'))), get_allocator_backend=lambda: 'native',
                     is_current_stream_capturing=lambda: w.ask('capturing', False, w.torch_streams[w.torch_device()].cuda_stream), mem_get_info=lambda d: there(d, 'memory', (3, 4)),
                     memory_stats_as_nested_dict=lambda d: {}, memory_reserved=lambda d: 1)
        th._C = NS(_cuda_cudaCachingAllocator_raw_alloc=lambda n, s: w.ask('block', 64), _cuda_cudaCachingAllocator_raw_delete=lambda p: None)
        self.TorchStream, self.TorchDevice = TorchStream, TorchDevice
        def state(d, flags, active):
            active._obj.value = d in w.made
            return 0
        def retain(c, d):
            if w.refuse:
                return 2
            c._obj.value = d + 1
            w.made.add(d)
            w.kept.append(d)
            return 0
        def get(c):
            c._obj.value = w.context or None
            return 0
        def context_device(d):
            # (an error without a context)
            d._obj.value = w.device() if w.context else -7
            return 0 if w.context else 201
        self.driver = NS(cuDevicePrimaryCtxGetState=state, cuDevicePrimaryCtxRetain=retain, cuCtxGetCurrent=get, cuCtxGetDevice=context_device,
                         cuDevicePrimaryCtxRelease_v2=lambda d: w.kept.remove(d) or 0, cuCtxSetCurrent=lambda c: w.set_context(c.value or 0) or 0)
        def pointer(c, what, p):
            # (memory of context n is at n*4096, or where a test has put it)
            c._obj.value = self.lies.get(p.value, p.value // 4096)
            return 0
        self.lies = {}
        def to_host(to, at, n):
            ctypes.memmove(to, at.value, n.value)
            return w.ask('to the host', 0)
        self.driver.cuPointerGetAttribute, self.driver.cuMemcpyDtoH_v2 = pointer, to_host
        # (the context of each stream, by its handle)
        self.belongs = {}
        def stream_context(h, c):
            w.ask('the context of a stream')
            if (h.value or 0) < 3:
                # (a default stream: the context current on the thread)
                c._obj.value = w.context or None
                return 0 if w.context else 201
            c._obj.value = self.belongs.get(h.value, 0)
            return 0 if h.value in self.belongs else 400
        self.driver.cuStreamGetCtx = stream_context
        # (busy: the streams with work, (context, handle). A blocking stream's next work goes after the default stream's, an event's too, but
        # a wait for it does not wait for that; one for the default stream waits for the blocking ones of its context: as on a TITAN V)
        def stream(h):
            h = h.value or 0
            return self.belongs.get(h, w.context) if h > 2 else w.context, h
        def synchronize(h):
            c, h = stream(h)
            done = {(c, h)} | {x for x in w.busy if x[0] == c and (not h or (c, h) in w.behind)}
            w.busy, w.behind = w.busy - done, w.behind - done
            return w.ask('done', 0, h)
        self.driver.cuStreamSynchronize = synchronize
        # (events: made and not destroyed are in state())
        def event(e, flags):
            e._obj.value = 1 + max(w.events, default=0)
            w.events.append(e._obj.value)
            w.event_context = w.context
            return 0
        def record(e, h):
            c, h = stream(h)
            if (c, 0) in w.busy:
                w.busy.add((c, h))
                w.behind.add((c, h))
            return w.ask('recorded', 0, h) or 400 * (c != w.context or w.context != w.event_context)
        def destroy(e):
            # (in the context it was made in)
            if w.context == w.event_context:
                w.events.remove(e.value)
            return 0
        self.driver.cuEventCreate, self.driver.cuEventRecord, self.driver.cuEventDestroy_v2 = event, record, destroy
        def array(module, d, context=None):
            a = type('ndarray' if module == 'cupy' else 'Tensor', (), {'__module__': module})()
            ptr = 4096 * (d + 1 if context is None else context)
            a.__cuda_array_interface__, a.data_ptr = {'data': (ptr, False)}, lambda: ptr
            a.device = Device(d) if module == 'cupy' else TorchDevice(d)
            a.dtype, a.shape, a.size = np.dtype('<i2') if module == 'cupy' else 'int16', (2,), 2
            def get():
                # (CuPy's: cudaSetDevice before and after, also where the device is current)
                before = w.device()
                w.set_device(d)
                w.ask('host')
                w.set_device(before)
                return np.zeros(2, np.int16)
            a.nbytes, a.data = 4, NS(copy_to_host_async=lambda p, n, s: w.ask('host'))
            a.get, a.contiguous = get, lambda: there(d, 'copy', a)
            a.detach = lambda: a
            a.cpu = lambda: there(d, 'host', NS(numpy=lambda: np.zeros(2, np.int16)))
            if module == 'torch':
                del a.get
            return a
        self.array = array

    def begin(self, context=0, chose=0, note=None, made=(0, 1)):
        # (kept: the primary contexts kept and not let go. asked: what the calls asked, with the device and context then current)
        self.context, self.chose, self.note, self.made, self.kept, self.entered = context, chose, note, set(made), [], []
        self.asked, self.refuse, self.switched, self.events = [], False, 0, []
        self.busy, self.behind = set(), set()
        if hasattr(self, 'Stream'):
            # (streams of the program's own, current by use() and set_stream())
            self.cupy_streams = [self.Stream(70), self.Stream(71)]
            self.streams = []
            self.torch_streams = [self.TorchStream(80, 0), self.TorchStream(81, 1)]

    def device(self):
        return self.context % self.OWN if self.context >= self.OWN else self.context - 1 if self.context else self.chose

    def set_device(self, d):
        self.switched += 1
        self.chose, self.context = d, d + 1
        self.made.add(d)

    def set_context(self, c):
        self.switched += 1
        self.context = c

    def torch_device(self):
        return self.device() if self.note is None else self.note

    def exchange(self, d):
        was, noted, self.note = self.torch_device(), self.note, None
        if was != d or noted is not None:
            self.set_device(d)
        return was

    def set_torch(self, d):
        # (as before PyTorch 2.1: cudaSetDevice always)
        self.note = None
        self.set_device(d)

    def leave(self, d):
        if d != self.device():
            if d in self.made:
                self.set_device(d)
            else:
                self.note = d
        return d

    def ask(self, what, answer=None, *more):
        self.asked.append((what, self.device(), self.context, self.torch_device()) + more)
        return answer

    def memory(self):
        return self.ask('memory', (3, 4))

    def state(self):
        return (self.context, self.device(), self.torch_device(), sorted(self.made), list(self.kept), list(self.entered) + self.events,
                [id(s) for s in self.cupy_streams + self.torch_streams])


def test_region_write_garbage(tmp):
    """100 writes of a region into a Zarr v3 array with shards, and into one without, leave nothing for the garbage collector (each left three
    objects, a function that named itself); and the codec that such an array's metadata names is found."""
    import gc
    wr, wrong = cppzarr.cppzarrwrappers, []
    x = np.arange(16 * 16, dtype=np.uint16).reshape(16, 16)
    for name, more in (('shards', {'shards': [16, 16]}), ('no shards', {})):
        p = os.path.join(tmp, f'garbage_{name.replace(" ", "_")}.zarr')
        cppzarr.write_zarr(p, np.zeros((32, 32), np.uint16), zarr_format=3, chunks=[8, 8], **more)
        cppzarr.write_zarr(p, x, [0, 0], [16, 16])
        gc.collect()
        gc.disable()
        try:
            for _ in range(100):
                cppzarr.write_zarr(p, x, [16, 16], [32, 32])
            left = gc.collect()
        finally:
            gc.enable()
        if left or not np.array_equal(cppzarr.read_zarr(p)[16:, 16:], x):
            wrong.append((name, left))
    blosc, zstd, plain = {'name': 'blosc', 'configuration': {'cname': 'lz4'}}, {'name': 'zstd'}, {'name': 'bytes'}
    shard = {'name': 'sharding_indexed', 'configuration': {'codecs': [plain, blosc]}}
    for meta, want in (({'codecs': [plain, blosc]}, 'lz4'), ({'codecs': [plain, zstd]}, 'zstd'), ({'codecs': [shard]}, 'lz4'), ({'codecs': [plain]}, 'none'),
                       ({'codecs': [{'name': 'transpose'}, {'name': 'sharding_indexed'}]}, 'none'), ({'codecs': 3}, None),
                       ({'compressor': {'id': 'blosc', 'cname': 'zstd'}}, 'zstd'), ({'compressor': None}, 'none')):
        if wr._metadata_codec(meta) != want:
            wrong.append((meta, wr._metadata_codec(meta), want))
    print(f"region writes leave nothing for the garbage collector  {'OK' if not wrong else f'FAIL {wrong}'}")
    return not wrong


def test_gpu_context_ended(tmp):
    """Where CuPy or PyTorch answer the question for the current stream with an error that ends the CUDA context, a read (out=, gpu=True)
    and a write end with the library's words, "start a new process"; with another error they do not. On stand-ins (_TwoGpus), no GPU."""
    wr, w = cppzarr.cppzarrwrappers, _TwoGpus()
    words = ' (after this error nothing in this process can use the GPU any more: start a new process)'
    mods, driver = {k: sys.modules.get(k) for k in ('cupy', 'torch')}, wr._lend_driver
    path, wrong, calls = os.path.join(tmp, 'gpu_ended.zarr'), [], 0
    cppzarr.write_zarr(path, np.zeros(2, np.int16))
    # (as CuPy's CUDARuntimeError and PyTorch's AcceleratorError are)
    kinds = {'cupy': type('CUDARuntimeError', (RuntimeError,), {'__module__': 'cupy_backends.cuda.api.runtime'}),
             'torch': type('AcceleratorError', (RuntimeError,), {'__module__': 'torch'})}
    ask = w.ask
    try:
        wr._lend_driver = lambda: w.driver
        for m in ('cupy', 'torch'):
            sys.modules['cupy'], sys.modules['torch'] = (w.cupy, None) if m == 'cupy' else (None, w.torch)
            a = w.array(m, 0)
            if m == 'cupy':
                a.__cuda_array_interface__ = {'shape': (2,), 'typestr': '<i2', 'data': (4096, False), 'version': 3, 'stream': 70}
            else:
                a.is_cuda, a.dtype, a.stride = True, 'torch.int16', lambda: (1,)
            todo = {'a read, out=': lambda: cppzarr.read_zarr(path, out=a), 'a write': lambda: cppzarr.write_zarr(path + 'w', a)}
            if m == 'cupy':
                todo['a read, gpu=True'] = lambda: cppzarr.read_zarr(path, gpu=True)
            for code in (226, 700, 719, 721, 1, 400, 709):
                e = kinds[m]('CUDA error: a stand-in error')
                setattr(e, 'status' if m == 'cupy' else 'error_code', code)
                def failing(what, answer=None, *more):
                    if what == 'capturing':
                        raise e
                    return ask(what, answer, *more)
                w.ask = failing
                for what, call in todo.items():
                    w.begin(1)
                    calls += 1
                    try:
                        call()
                        got = 'no error'
                    except cppzarr.GpuError as g:
                        got = str(g) + (' WORK' if g.work_may_still_run else '')
                    except Exception as x:
                        got = f'{type(x).__name__}: {x}'
                    if 'could not be checked' not in got or 'a stand-in error' not in got or got.endswith(words) != (code in (226, 700, 719, 721)) or got.count(words) > 1:
                        wrong.append((m, code, what, got))
    finally:
        w.ask, wr._lend_driver = ask, driver
        for k, v in mods.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
    print(f"{calls} GPU calls whose stream cannot be asked for say when only a new process helps  {'OK' if not wrong else f'FAIL {wrong[:3]}'}")
    return not wrong


def test_cupy_context(every=None):
    """What the wrapper asks and makes with CuPy and PyTorch before, around and after a GPU call, on stand-ins (_TwoGpus): it is asked on
    the memory's device, in the program's own CUDA context (cuCtxCreate) where that is the current one there, and the thread's context,
    device and streams are afterwards what they were, the primary contexts let go as often as kept and none made on a GPU not used;
    after an exception, after Ctrl+C before every instruction of the two functions and of what goes through them, on a new thread, where
    the driver refuses, and with a PyTorch without its two private functions. And the wrapper has no other way to another device (its
    text). test_gpu_own_context has the same with GPUs. every: Ctrl+C before every instruction of all of the wrapper (minutes)."""
    import ctypes
    import dis
    import types
    wr, w = cppzarr.cppzarrwrappers, _TwoGpus()
    cp, th, OWN = w.cupy, w.torch, w.OWN
    mods = {k: sys.modules.get(k) for k in ('cupy', 'torch')}
    names = ('_lend_driver', 'pybind11_gpu_relaxed')
    was = {k: getattr(wr, k) for k in names}
    native = list(wr._lend_torch_native)
    wrong, skip, steps = [], {}, 0
    # (whose instructions Ctrl+C comes before: those of the switches, and what is called through them)
    switches = [getattr(wr, k) for k in ('_on_cupy', '_cupy_on', '_cuda_context', '_primary_current', '_context_back', '_context_kept', '_on_torch',
                                         '_driver_context', '_lend_in') if hasattr(wr, k)]
    files = wr.__file__

    def place(code):
        # (before 3.11 Python takes no signal before these: https://github.com/python/cpython/blob/3.9/Python/ceval.c, eval_breaker)
        if code not in skip:
            skip[code] = ({i.offset for i in dis.get_instructions(code) if i.opname in ('SETUP_FINALLY', 'SETUP_WITH')}
                          if sys.version_info < (3, 11) else set())
        return skip[code]

    def interrupted(f, k):
        # (f() with Ctrl+C before instruction k: where it came, None where f() ran to its end. From 3.12 on Python takes signals only at
        # a function's start, after a call and in a loop, and traces only some instructions: before k of the calls' starts and ends, those of built-in functions too)
        came, n = [], [0]
        def here(frame):
            n[0] += 1
            if n[0] == k:
                came.append((frame.f_code.co_name, (frame.f_lineno or 0) - frame.f_code.co_firstlineno))
                raise KeyboardInterrupt
        def profile(frame, event, arg):
            if not came and frame.f_code.co_filename == files and event in ('call', 'return', 'c_call', 'c_return'):
                here(frame)
        def trace(frame, event, arg):
            if came or frame.f_code.co_filename != files:
                return None
            frame.f_trace_opcodes, frame.f_trace_lines = True, False
            if event == 'opcode' and frame.f_lasti not in place(frame.f_code):
                here(frame)
            return trace
        calls = sys.version_info >= (3, 12)
        old = sys.getprofile() if calls else sys.gettrace()
        put = sys.setprofile if calls else sys.settrace
        put(profile if calls else trace)
        try:
            f()
        except KeyboardInterrupt:
            pass
        finally:
            put(old)
        return came[0] if came else None

    def asks(m, d):
        # what a read or a write asks of library m for memory on device d (in the program's own context, where it has one there)
        a, T = w.array(m, d, w.context if m == 'cupy' and w.context == OWN + d else None), wr
        s = w.Stream(33) if m == 'cupy' else w.TorchStream(33, d)
        r = {'the current stream': lambda: T._current_stream(a), 'the check of it': lambda: T._check_current_stream(a, 'read'),
             'the check of a stream': lambda: T._check_named_stream(33, d), 'a wait on the host': lambda: T._synchronize_handle(33, d),
             'a wait for a stream': lambda: T._synchronize_stream(s, d), 'a wait on the GPU': lambda: T._wait_on_gpu(33, 34, d),
             'a copy to the host': lambda: T._gpu_to_host(a), 'capturing': lambda: T._lend_capturing(m, d),
             'a block': lambda: T._lend_alloc(m, 9, d, 33), 'all memory': lambda: T._lend_total(m, d), 'the rooms': lambda: T._lend_rooms((m,), d),
             'the free memory': lambda: T._lend_free_memory((m,), d), 'a stream to lend on': lambda: T._lend_stream_captured(33, d)}
        def copied():
            T._gpu_ready(a, None, s, (0, '<i2', (2, 2), (0, 1)))
        r['a copy on the GPU, waited for'] = copied
        if m == 'cupy':
            def bootstrap():
                T._lend_boot.pop(d, None)
                T._lend_bootstrap(d)
            r.update({'the cached memory': lambda: T._lend_cached(m, d), 'the pool emptied': lambda: T._lend_cupy_free_all(d), 'who lends': bootstrap})
        return r

    # (the program's context, the device that cudaSetDevice chose, PyTorch's note, the devices with a primary context)
    starts = {'its own context': (OWN, 0, None, (0, 1)), 'its own context, GPU 0 not used': (OWN, 0, None, (1,)), 'its own context on GPU 1': (OWN + 1, 0, None, (0, 1)),
              'the primary context': (1, 0, None, (0, 1)), 'GPU 1 current': (2, 1, None, (0, 1)), 'a new thread, GPU 0 not used': (0, 0, None, (1,)), 'a new thread': (0, 0, None, (0, 1)),
              'PyTorch on a GPU not used': (2, 1, 0, (1,)), 'PyTorch on another GPU than CUDA': (2, 1, 0, (0, 1))}
    try:
        wr._lend_driver = lambda: w.driver
        wr.pybind11_gpu_relaxed = lambda f: f()
        wr._lend_torch_native[:] = [True]
        for m in ('cupy', 'torch'):
            sys.modules.pop('cupy', None)
            sys.modules.pop('torch', None)
            sys.modules[m] = cp if m == 'cupy' else th
            if m == 'torch':
                # (CuPy cannot be imported)
                sys.modules['cupy'] = None
            for start, at in starts.items():
                if m == 'cupy' and at[2] is not None:
                    continue
                for d in (0, 1):
                    if d not in at[3] and at[0] < OWN:
                        continue
                    w.begin(*at)
                    for what, f in asks(m, d).items():
                        def state():
                            x = w.state()
                            # (PyTorch's switch makes a device that it had only noted the current one, as its next call would: its own device is
                            # as before. CuPy, asked for more than its current stream, makes the current device's primary context current on a
                            # thread without one: that stays)
                            return x[2:] if m == 'torch' and at[2] is not None else x[1:] if gets else x
                        w.begin(*at)
                        gets = m == 'cupy' and at[0] == 0 and w.device() == d and what not in ('the current stream', 'the check of it')
                        before, own = state(), at[0] >= OWN and at[0] % OWN == d
                        here = (w.device() if m == 'cupy' else w.torch_device()) == d
                        direct = here and w.device() == d and at[0]
                        try:
                            f()
                        except Exception as e:
                            wrong.append((m, start, d, what, f'{type(e).__name__}: {e}'))
                            continue
                        if any(x[1] != d or x[2] != (at[0] if own else d + 1) or x[3] != d for x in w.asked) or not w.asked and what != 'the current stream':
                            wrong.append((m, start, d, what, 'asked elsewhere', w.asked))
                        after = state()
                        if after != before:
                            wrong.append((m, start, d, what, before, after))
                        if direct and w.switched and what not in ('the check of a stream', 'a block', 'a stream to lend on', 'a copy on the GPU, waited for'):
                            # (these have another stream current)
                            wrong.append((m, start, d, what, 'switched for the current device', w.switched))
                        if every is None and what not in ('the check of a stream', 'a block', 'a copy to the host', 'a wait on the GPU') or every is False:
                            continue
                        for k in range(1, 5000):
                            w.begin(*at)
                            before = state()
                            came = interrupted(f, k)
                            after = state()
                            if after != before:
                                wrong.append((m, start, d, what, 'Ctrl+C', came, before, after))
                            if came is None:
                                break
                            steps += 1
            # (an exception in it)
            class Stop(Exception):
                pass
            def fails():
                raise Stop
            for start in ('its own context', 'the primary context'):
                for d in (0, 1):
                    for stream in (None, lambda: w.Stream(9) if m == 'cupy' else w.TorchStream(9, d)):
                        w.begin(*starts[start])
                        before = w.state()
                        try:
                            wr._cupy_on(cp, d, stream and stream(), fails) if m == 'cupy' else wr._on_torch(th, d, fails, stream)
                            wrong.append((m, start, d, 'no exception'))
                        except Stop:
                            pass
                        if w.state() != before:
                            wrong.append((m, start, d, 'an exception', before, w.state()))
        # (a thread without a context, or on another GPU, and an array in the program's own context: a plain read or write makes no other)
        sys.modules['cupy'] = cp
        for at in ((0, 0, None, ()), (0, 1, None, ()), (2, 1, None, (1,)), (OWN + 1, 0, None, ())):
            a = w.array('cupy', 0, OWN)
            for f in (lambda: wr._current_stream(a), lambda: wr._check_current_stream(a, 'read')):
                for k in range(400):
                    w.begin(*at)
                    before = w.state()
                    came = interrupted(f, k)
                    if w.state() != before or any(x[:3] != ('capturing', 0, OWN) for x in w.asked):
                        wrong.append(("an array in the program's own context", at, k, came, before, w.state(), w.asked))
                    if k and came is None:
                        break
                    steps += bool(k)
        # (data that a write must copy, where a context other than the GPU's primary one is the array's or the thread's: by the driver, in the
        # array's context, after the work on its default stream, its library's current one and the write's; the values as NumPy has them,
        # and no kernel and no allocator asked. None elsewhere)
        z = np.arange(2 * 3 * 4 * 5, dtype=np.int32).reshape(2, 3, 4, 5)
        views = {'reversed': z[:, ::-1, :, ::-1], 'repeated': np.broadcast_to(z[:, :, :1], z.shape), 'big-endian': z.astype('>i4').transpose(2, 0, 3, 1), 'part': z[1, 1:, ::-2, 1:4],
                 'complex': (z + 1j).astype('>c8')[::-1], 'plain': z}
        asks_other = [(OWN, OWN, 0, (0, 1)), (OWN, OWN, 0, (1,)), (1, OWN, 0, (0, 1)), (OWN, 1, 0, (0, 1)), (OWN, 0, 0, ()), (OWN, 0, 1, (1,)), (OWN, 2, 1, (0, 1))]
        for m in ('cupy', 'torch'):
            sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
            for there, now, chose, made in asks_other:
                for name, view in views.items():
                    a, ptr = w.array(m, 0, there), view.__array_interface__['data'][0]
                    a.__cuda_array_interface__, a.data_ptr = {'data': (ptr, False)}, lambda: ptr
                    w.lies[ptr] = there
                    cd = (ptr, view.dtype.str, view.shape, tuple(s // view.itemsize for s in view.strides))
                    for k in range(3000 if name == 'part' and (there, now, chose) in ((OWN, OWN, 0), (OWN, 0, 1)) else 1):
                        w.begin(now, chose, made=made)
                        before, got = w.state(), []
                        came = interrupted(lambda: got.append(wr._host_copy(a, 33, cd)), k)
                        if w.state() != before:
                            wrong.append(('data copied to the host', m, there, now, name, k, came, before, w.state()))
                        if not k:
                            asked = [x for x in w.asked if x[0] not in ('capturing', 'recorded', 'the context of a stream')]
                            if (got[0] is None or not np.array_equal(got[0], view) or not got[0].dtype.isnative or got[0].dtype != view.dtype.newbyteorder('=') or
                                    [(x[0], x[2]) + x[4:] for x in asked] != [('done', there, h) for h in (0, 70 if m == 'cupy' else 80, 33)] + [('to the host', there)] or
                                    sum(x[0] == 'capturing' for x in w.asked) != 3):
                                wrong.append(('data copied to the host', m, there, now, name, w.asked))
                        if k and came is None:
                            break
                        steps += bool(k)
            # (memory of context 0: that of no context known)
            a0 = w.array(m, 0, 0)
            a0.__cuda_array_interface__, a0.data_ptr = {'data': (ptr, False)}, lambda: ptr
            w.lies[ptr] = 0
            w.begin(OWN)
            got = wr._host_copy(a0, 33, cd)
            if got is None or not np.array_equal(got, view) or w.asked[-1][0] != 'to the host' or w.asked[-1][2] != 1 or w.context != OWN:
                wrong.append(('data of no context known', m, w.asked))
            w.lies[ptr] = there
            for there, now in ((1, 1), (1, 0), (2, 1), (2, OWN), (2, 0), (0, 1), (0, 0)):
                # (its library's current stream is of that context too, or of one of the program's own, in which that context's copy can't use it:
                # by the driver as well, after that stream's work. A thread without a context may get the primary one, as by the copy that follows)
                primary = there or 1
                h = (70 if m == 'cupy' else 80) + primary - 1
                for of in (primary, OWN):
                    w.begin(now)
                    a0, ptr = w.array(m, primary - 1, there), z.__array_interface__['data'][0]
                    a0.__cuda_array_interface__, a0.data_ptr, w.lies[ptr], w.belongs[h] = {'data': (ptr, False)}, lambda: ptr, there, of
                    got = wr._host_copy(a0, None, (ptr, '<i4', z.shape, tuple(s // 4 for s in z.strides)))
                    del w.belongs[h]
                    asked = [(x[0], x[2]) + x[4:] for x in w.asked if x[0] not in ('capturing', 'recorded', 'the context of a stream')]
                    if (not (got is None and not asked if of == primary else np.array_equal(got, z) and asked == [('done', primary, 0), ('done', OWN, h), ('to the host', primary)]) or
                            w.kept or w.context != now and (now or w.context != primary)):
                        wrong.append(('data in the primary context', m, there, now, of, w.asked, w.state()))
            # (with a default stream current as ever, copied on the GPU, also from a thread on the other GPU)
            for h, now in ((h, now) for h in (0, 2) for now in (1, 2, 0)):
                w.begin(now)
                w.cupy_streams[0], w.torch_streams[0] = w.Stream(h), w.TorchStream(h, 0)
                a0, w.lies[ptr] = w.array(m, 0, 1), 1
                a0.__cuda_array_interface__, a0.data_ptr = {'data': (ptr, False)}, lambda: ptr
                if wr._host_copy(a0, None, (ptr, '<i4', z.shape, tuple(s // 4 for s in z.strides))) is not None:
                    wrong.append(('a default stream current', m, h, now, w.asked))
            # (the current stream is the one on the array's device, whichever is current)
            for d, now in ((d, now) for d in (0, 1) for now in (0, 1, 2, OWN)):
                w.begin(now)
                if wr._current_stream(w.array(m, d, d + 1)) is not (w.cupy_streams if m == 'cupy' else w.torch_streams)[d]:
                    wrong.append(('the current stream', m, d, now))
            real, wr._lend_driver = wr._lend_driver, lambda: None
            if wr._driver_device() != -1:
                wrong.append(('no driver', wr._driver_device()))
            wr._lend_driver = real
            # (a stream that is being captured is not waited for, and an error of the driver is one)
            for what, value in (('capturing', 1), ('recorded', 400), ('done', 906), ('to the host', 1)):
                w.begin(OWN)
                before, was_ask = w.state(), w.ask
                w.ask = lambda n, *a: was_ask(n, *a) and value if n != what else was_ask(n) or value
                try:
                    wr._host_copy(a, 33, cd)
                    wrong.append(('no error', m, what))
                except wr.GpuError as e:
                    if (w.state() != before or what == 'capturing' and any(x[0] != what for x in w.asked) or
                            what != 'capturing' and f'(CUDA error {value})' not in str(e)):
                        wrong.append(('an error', m, what, str(e), w.asked))
                del w.ask
            w.lies.clear()
        sys.modules['cupy'] = cp
        # (a read into arrays known only by their interfaces, on two streams, from a thread without a context: all asked in the arrays')
        outs = [type('Out', (), {'__cuda_array_interface__': {'data': (4096 * OWN, False), 'stream': h, 'version': 3}})() for h in (33, 34)]
        cp.cuda.runtime.pointerGetAttributes = lambda p: types.SimpleNamespace(device=0)
        w.begin(0, made=())
        before = w.state()
        if (wr._default_read_stream(outs) != 33 or w.state() != before or [x[0] for x in w.asked].count('the context of a stream') != 2 or len(w.asked) < 6 or
                any(x[2] != OWN for x in w.asked if x[0] != 'the context of a stream')):
            wrong.append(('the streams of interfaces', w.asked, w.state()))
        # (a copy on the GPU for a write given another stream than the copy's: after the work on that, and that waits for it; the per-thread
        # default stream without CuPy by the driver)
        copy_of = cp.ascontiguousarray
        for m, given, want in (('cupy', 33, ['wait', 'copy', 'wait']), ('torch', 33, ['wait', 'copy', 'wait']), ('cupy', None, ['copy']), ('torch', 2, ['done', 'copy', 'synchronize'])):
            sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
            w.begin(1)
            w.streams = []
            wr._gpu_ready(w.array(m, 0), None, given, (0, '<i2', (2, 2), (0, 1)))
            if [x[0] for x in w.asked if x[0] in ('wait', 'copy', 'done', 'synchronize')] != want:
                wrong.append(('a copy and the stream given', m, given, w.asked))
            # (which stream's work each wait is for, and which waits)
            on = 70 if m == 'cupy' else 80
            if w.streams != ([33, on, on, 33] if given == 33 else []):
                wrong.append(('which stream waits', m, given, w.streams))
        # (a copy that the library's pool put into a block of another context, the program's own: waited for on the host, on the stream it went on
        # and in its context, before the write goes on; not one in the data's context, or in one that the driver doesn't name)
        swap = wr._cupy_swapped
        # (PyTorch's bfloat16 without ml_dtypes is copied in the thread's context, also in the program's own: that one counts, not the data's)
        in_primary, in_any = ((1, 1, OWN, 1), (1, 0, OWN, 1), (1, 1, 1, 0), (1, 1, 0, 0), (1, 0, 0, 0), (2, 1, OWN, 1), (2, 1, 1, 0)), ((1, OWN, OWN, 1), (OWN, 1, 1, 1), (OWN, OWN, 1, 1), (OWN, 1, OWN, 0), (OWN, OWN, OWN, 0))
        for m, how in (('cupy', 'reversed'), ('cupy', 'big-endian'), ('torch', 'repeated'), ('torch', 'marked'), ('torch', 'bfloat16')):
            sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
            for now, there, block, waits in in_primary + (in_any if how == 'bfloat16' else ()):
                for given in (None, 33, 2):
                    # (2: the thread is on the other GPU)
                    w.begin(now, now == 2)
                    before = w.state()
                    a, made = w.array(m, 0, there), w.array(m, 0, block)
                    copied = lambda *x: w.ask('copy') or made
                    a.contiguous, cp.ascontiguousarray, wr._cupy_swapped = copied, copied, copied
                    if how == 'marked':
                        a.is_conj, a.is_neg, a.resolve_conj = lambda: True, lambda: False, lambda: types.SimpleNamespace(resolve_neg=lambda: a)
                    on = w.Stream(70) if m == 'cupy' else w.TorchStream(80, 0)
                    on.synchronize = lambda: w.ask('synchronize', None, 'the copy')
                    w.cupy_streams[0] = w.torch_streams[0] = on
                    try:
                        got = wr._gpu_ready(a, None, given, (0, {'big-endian': '>i2', 'bfloat16': how}.get(how, '<i2'), (2, 2), (2, 1) if how in ('big-endian', 'marked') else (0, 1)))
                    finally:
                        cp.ascontiguousarray, wr._cupy_swapped = copy_of, swap
                    # (PyTorch alone has a wait of its own for the per-thread default stream)
                    want = waits + (m == 'torch' and given == 2)
                    after = [(x[0], x[2]) for x in w.asked[[x[0] for x in w.asked].index('copy') + 1:] if x[-1] == 'the copy']
                    if got is not made or after != [('synchronize', 1 if now == 2 else now)] * want or w.state()[:-1] != before[:-1]:
                        wrong.append(('a copy in a block of another context', m, how, now, there, block, given, w.asked))
        # (and the library is given the default stream then, not one that is made in the data's context; the stream given is asked about as ever,
        # a capture on it refused before anything is copied or written)
        real = wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._lend_off, wr._lent_call
        gave, lent = [], []
        # (what _lent_call is given too, and the stream that its recheck asks about: the one given)
        wr._lent_call = lambda *x, **k: (lent.append(x[4]), isinstance(want, str) or k['recheck'](), lent.append(w.asked[-1][-1]), real[3](*x, **k))[3]
        wr.pybind11_write_zarr_gpu, wr._find_nvcomp = lambda *x: gave.append(x[16]) or ('', 0, 0), lambda: None
        try:
            for m in ('cupy', 'torch'):
                sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
                for off in (True, False):
                    for block, given, current, want in ((OWN, 33, 70, 0), (OWN, 70, 70, 0), (OWN, 2, 70, 2), (OWN, 0, 70, 0), (OWN, None, 0, 0), (1, 33, 70, 33), (1, 70, 70, 70), (0, 33, 70, 33), (OWN, 33, 70, 'refused')) + (() if off else ((OWN, 33, 70, 'refused later'),)):
                        a, made = w.array(m, 0, 1), w.array(m, 0, block)
                        for x, step in ((a, 0), (made, 2)):
                            ptr = 4096 * (1 if x is a else block)
                            x.__cuda_array_interface__ = {'data': (ptr, False), 'shape': (2, 2), 'typestr': '<i2', 'strides': (step * 2, 2), 'version': 3}
                            x.is_cuda, x.shape, x.ndim, x.stride, x.dtype = True, (2, 2), 2, lambda step=step: (step, 1), np.dtype('<i2') if m == 'cupy' else 'torch.int16'
                        a.contiguous = cp.ascontiguousarray = lambda *x: w.ask('copy') or made
                        w.begin(1)
                        w.cupy_streams[0] = w.torch_streams[0] = w.Stream(current) if m == 'cupy' else w.TorchStream(current, 0)
                        w.belongs, wr._lend_off = {33: 1, 70: 1}, off
                        del gave[:], lent[:]
                        if want in ('refused', 'refused later'):
                            # (a capture on the stream given, from the start or, lending, begun by another thread during the copy)
                            w.ask = lambda n, r=None, *x: type(w).ask(w, n, r, *x) if n != 'capturing' or x != (33,) or want != 'refused' and 'copy' not in [y[0] for y in w.asked] else type(w).ask(w, n, 1, *x)
                        try:
                            wr.write_zarr('no such array', a, chunks=[2, 2], stream=given)
                            got = list(gave)
                        except wr.GpuError as e:
                            got = ('refused later' if 'copy' in [x[0] for x in w.asked] else 'refused') if 'is being captured' in str(e) and not gave else str(e)
                        finally:
                            w.__dict__.pop('ask', None)
                        if got != (want if isinstance(want, str) else [want]) or not off and not isinstance(want, str) and (lent[:1] != [want] or given == 33 and lent[1:] != [33]):
                            wrong.append(('the stream of a copy in a block of another context', m, off, block, given, current, want, got, w.asked))
        finally:
            wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._lend_off, wr._lent_call = real
            cp.ascontiguousarray, w.belongs = copy_of, {}
        # (CuPy is not imported where PyTorch alone is loaded)
        sys.modules['torch'] = th
        sys.modules.pop('cupy', None)
        module, wr._module = wr._module, lambda name: wrong.append(('imported', name))
        try:
            wr._cupy_unless_torch()
        finally:
            wr._module = module
        sys.modules['cupy'] = cp
        # (the primary context, kept only for the question; none where the driver refuses it: then nothing is let go of)
        for refuse, made, want in ((False, (0, 1), 2), (True, (0, 1), 0), (False, (0,), 0)):
            w.begin(OWN, made=made)
            w.refuse = refuse
            before, w.kept = w.state(), []
            released, was_release = [], w.driver.cuDevicePrimaryCtxRelease_v2
            w.driver.cuDevicePrimaryCtxRelease_v2 = lambda d: released.append(d) or was_release(d)
            try:
                got = wr._primary_context(1)
            except ValueError:
                got = 'let go of what was not kept'
            finally:
                w.driver.cuDevicePrimaryCtxRelease_v2 = was_release
            if got != want or w.state() != before or released != ([1] if want else []):
                wrong.append(('the primary context', refuse, made, got, released, w.state()))
        # (no driver to ask, as on a machine without a GPU: the ordinary ways, and no error)
        for m in ('cupy', 'torch'):
            sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
            w.begin(1)
            wr._lend_driver = lambda: None
            try:
                a = w.array(m, 0)
                got = (wr._host_copy(a, 33, (0, '<i2', (2, 2), (0, 1))), wr._primary_context(0), wr._driver_context(), wr._lend_context_of(a), wr._default_read_stream([a]))
            finally:
                wr._lend_driver = lambda: w.driver
            if got != (None, 0, (0, -1), 0, 70 if m == 'cupy' else 80):
                wrong.append(('no driver', m, got))
        sys.modules['cupy'] = cp
        # (tensors that PyTorch has marked conjugated or negated: copied, with the marks applied, in both ways; refused as out=; nothing
        # for a PyTorch without marks)
        z = (np.arange(12) + 1j * np.arange(12, 24)).astype(np.complex64).reshape(3, 4)
        for conj, neg in ((False, False), (True, False), (False, True), (True, True)):
            want = -z if neg else z
            want = np.conj(want) if conj else want
            for there in (1, OWN):
                a = w.array('torch', 0, there)
                ptr, steps_of = z.__array_interface__['data'][0], []
                w.lies[ptr] = there
                a.data_ptr, a.dtype, a.shape, a.stride, a.is_cuda = lambda: ptr, 'complex64', z.shape, lambda: (4, 1), True
                a.is_conj, a.is_neg = lambda: conj, lambda: neg
                plain = w.array('torch', 0, there)
                plain.contiguous = lambda: steps_of.append('contiguous') or plain
                a.contiguous = plain.contiguous
                a.resolve_conj = lambda: types.SimpleNamespace(resolve_neg=lambda: steps_of.append('applied') or plain)
                cd = (ptr, '<c8', z.shape, (4, 1))
                w.begin(OWN)
                got = wr._host_copy(a, None, cd)
                if got is None or not np.array_equal(got, want) or wr._gpu_copies(cd, a) != (conj or neg):
                    wrong.append(('marks, by the host', conj, neg, there))
                w.begin(1)
                if (wr._gpu_ready(a, None, None, cd) is a) == (conj or neg) or steps_of != (['applied', 'contiguous'] if conj or neg else []):
                    wrong.append(('marks, by PyTorch', conj, neg, steps_of))
                try:
                    wr._cuda_array(a)
                    refused = False
                except Exception as e:
                    refused = 'conjugated or negated view' in str(e)
                if refused != (conj or neg):
                    wrong.append(('marks of out', conj, neg))
        w.lies.clear()
        # (a read into an array while CuPy's current stream is of another context: on the default stream; else, and where that cannot be
        # found out, on the current one, and the driver is not asked about a default stream)
        for there, handle, of, want in ((1, 70, OWN, 0), (OWN, 70, 1, 0), (1, 70, 1, 70), (OWN, 70, OWN, 70), (1, 70, None, 70), (0, 70, OWN, 70), (1, 0, OWN, 0), (1, 2, OWN, 2)):
            for now in (1, OWN):
                a = w.array('cupy', 0, there)
                w.belongs = {} if of is None else {handle: of}
                w.begin(now)
                w.cupy_streams[0] = w.Stream(handle)
                before = w.state()
                got = wr._default_read_stream([a]), wr._default_read_stream([a, a])
                if got != (want, want) or w.state() != before or (handle < 3) != (not any(x[0] == 'the context of a stream' for x in w.asked)):
                    wrong.append(('the stream of a read', there, handle, of, now, got, w.asked))
        w.belongs = {}
        # (the same of memory known by its interface, PyTorch's and a write's data: that stream's work is waited for, and asked about first)
        for m in ('cupy', 'torch', 'interface'):
            sys.modules['torch'], sys.modules['cupy'] = th, cp if m != 'torch' else None
            for there, of, want in ((1, OWN, 0), (OWN, 1, 0), (1, 1, 35), (OWN, OWN, 35)):
                for what in ('out', 'the data'):
                    a = w.array('cupy' if m != 'torch' else m, 0, there)
                    if m == 'interface':
                        a = type('Data', (), {'__cuda_array_interface__': {'data': (4096 * there, False), 'stream': 35, 'version': 3}})()
                    for value in (0, 906):
                        w.begin(OWN)
                        w.belongs = {35: of}
                        w.cupy_streams[0], w.torch_streams[0] = w.Stream(35), w.TorchStream(35, 0)
                        before, was_ask = w.state(), w.ask
                        w.ask = lambda n, *x: was_ask(n, *x) and value if n != 'done' else was_ask(n, *x) or value
                        try:
                            got = wr._read_stream(a, what)
                        except wr.GpuError as e:
                            got = 'could not be waited for' in str(e)
                        del w.ask
                        asked = [x[0] for x in w.asked if x[0] in ('capturing', 'done')]
                        if got != (True if value and not want else want) or w.state() != before or asked != ([] if want else ['capturing', 'done']):
                            wrong.append(('a stream of another context', m, there, of, what, value, got, w.asked))
        w.belongs = {}
        sys.modules['cupy'] = cp
        # (data that is copied by the driver may have been filled on a default stream of another context, the thread's or the primary one: waited
        # for in each, after captures are asked about in each; a stream made in one is waited for once)
        for m in ('cupy', 'torch'):
            sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
            for there, now, chose, made, others in ((1, OWN, 0, (0,), (OWN,)), (OWN, 1, 0, (0,), (1,)), (OWN, 2, 1, (0, 1), (1,)), (OWN, 0, 0, (), ()), (OWN, OWN, 0, (0,), (1,)),
                                                    (OWN, OWN, 0, (), ()), (OWN, 2 * OWN, 0, (0,), (2 * OWN, 1))):
                for handle, given in ((0, None), (0, 2), (70, 0), (0, 33), (70, None)):
                    z = np.arange(6, dtype=np.int16).reshape(2, 3)[::-1]
                    a, ptr = w.array(m, 0, there), z.__array_interface__['data'][0]
                    a.__cuda_array_interface__, a.data_ptr = {'data': (ptr, False)}, lambda: ptr
                    w.lies[ptr] = there
                    w.begin(now, chose, made=made)
                    w.cupy_streams[0], w.torch_streams[0] = w.Stream(handle), w.TorchStream(handle, 0)
                    before = w.state()
                    got = wr._host_copy(a, given, (ptr, '<i2', z.shape, (-3, 1)))
                    named = {handle: 0} if given is None else {handle: 0, given: 0}
                    want = [(there, h) for h in {0: 0, **named}] + [(c, h) for c in others for h in named if h < 3]
                    done = [x[0] for x in w.asked if x[0] != 'the context of a stream']
                    # (PyTorch has no stream for the per-thread default one: not asked about it)
                    seen = [c for c, h in want if m == 'cupy' or h != 2]
                    if (got is None or not np.array_equal(got, z) or w.state() != before or [(x[2], x[4]) for x in w.asked if x[0] == 'done'] != want or
                            done != ['capturing'] * len(seen) + ['recorded', 'done'] * len(want) + ['to the host'] or [x[2] for x in w.asked if x[0] == 'capturing'] != seen):
                        wrong.append(('filled from the other context', m, there, now, handle, given, want, w.asked))
        w.lies.clear()
        sys.modules['cupy'] = cp
        # (a stream of another context than the data's: its event is made, recorded and waited for in its own, and none is left)
        z = np.arange(6, dtype=np.int16).reshape(2, 3)[::-1]
        for there, of in ((OWN, 1), (1, OWN), (OWN, OWN)):
            a, ptr = w.array('cupy', 0, there), z.__array_interface__['data'][0]
            a.__cuda_array_interface__, a.data_ptr = {'data': (ptr, False)}, lambda: ptr
            w.lies[ptr], w.belongs = there, {70: of}
            for k in range(3000):
                w.begin(OWN)
                before = w.state()
                came = interrupted(lambda: wr._host_copy(a, None, (ptr, '<i2', z.shape, (-3, 1))), k)
                if w.state() != before or not k and [(x[0], x[2]) for x in w.asked if x[0] != 'capturing' and x[4:] == (70,)] != [('recorded', of), ('done', of)]:
                    wrong.append(('a stream of another context, the data copied', there, of, k, came, before, w.state(), w.asked))
                if k and came is None:
                    break
                steps += bool(k)
        # (the data filled on the default stream of the context of the library's current stream, a blocking one, or of the per-thread stream given
        # or current: that work has ended when the bytes are copied)
        for there, now, of, handle in ((OWN, OWN, 1, 70), (1, 1, OWN, 70), (1, OWN, OWN, 70), (OWN, 1, 1, 70), (OWN, OWN, OWN, 70), (OWN, OWN, 1, 2), (1, OWN, OWN, 2), (OWN, 1, 1, 2)):
            if (there, now) == (1, 1):
                # (the ordinary way: queued by CuPy)
                continue
            for m in ('cupy', 'torch') if handle > 2 else ('cupy',):
                sys.modules['torch'], sys.modules['cupy'] = th, cp if m == 'cupy' else None
                a, ptr = w.array(m, 0, there), z.__array_interface__['data'][0]
                a.__cuda_array_interface__, a.data_ptr = {'data': (ptr, False)}, lambda: ptr
                w.lies[ptr], w.belongs = there, {70: of}
                w.begin(now)
                w.cupy_streams[0], w.torch_streams[0] = w.Stream(handle), w.TorchStream(handle, 0)
                w.busy = {(of, 0)}
                before = w.state()
                wr._host_copy(a, None, (ptr, '<i2', z.shape, (-3, 1)))
                if w.busy or w.asked[-1][0] != 'to the host' or w.state() != before:
                    wrong.append(('old values', m, there, now, of, handle, w.busy, w.asked))
        sys.modules['cupy'] = cp
        w.lies.clear()
        w.belongs = {}
        # (bfloat16 without ml_dtypes, which NumPy cannot hold: PyTorch's way; a marked tensor of no axes stays an array)
        module, wr._module = wr._module, lambda name: None if name == 'ml_dtypes' else module(name)
        try:
            w.begin(OWN)
            if wr._host_copy(w.array('cupy', 0, OWN), None, (4096 * OWN, 'bfloat16', (2, 2), (0, 1))) is not None or w.asked or w.state()[0] != OWN:
                wrong.append(('bfloat16 without ml_dtypes', w.asked))
        finally:
            wr._module = module
        z = np.array(3 + 4j, np.complex64)
        a, ptr = w.array('cupy', 0, OWN), z.__array_interface__['data'][0]
        a.__cuda_array_interface__, a.data_ptr, a.is_conj, a.is_neg = {'data': (ptr, False)}, lambda: ptr, lambda: True, lambda: False
        w.lies[ptr] = OWN
        w.begin(OWN)
        got = wr._host_copy(a, None, (ptr, '<c8', (), ()))
        if not isinstance(got, np.ndarray) or got != 3 - 4j:
            wrong.append(('a marked tensor of no axes', got))
        w.lies.clear()
        # (a write of such data that must be copied: the stream it names is waited for too; nothing is copied of an array without elements)
        z = np.arange(24, dtype=np.uint16).reshape(4, 6)[::-1]
        ptr = z.__array_interface__['data'][0]
        a = type('Data', (), {'__cuda_array_interface__': {'data': (ptr, False), 'stream': 35, 'version': 3, 'shape': z.shape, 'typestr': '<u2', 'strides': z.strides}})()
        w.lies[ptr] = OWN
        w.begin(OWN)
        got = wr._host_copy(a, 33, (ptr, '<u2', z.shape, (-6, 1)))
        if got is None or not np.array_equal(got, z) or [x[4:] for x in w.asked if x[0] == 'done'] != [(0,), (35,), (33,)]:
            wrong.append(('data of an interface', w.asked))
        if wr._host_copy(a, 33, (ptr, '<u2', (0, 6), (-6, 1))) is not None:
            wrong.append('an array without elements')
        w.lies.clear()
        # (CuPy's copy to the host: waited for when it was queued, also after Ctrl+C, and not when it was refused)
        for e, waits in ((None, 1), (RuntimeError('refused'), 0), (KeyboardInterrupt(), 1)):
            a = w.array('cupy', 0)
            def queued(p, n, s):
                if e is not None:
                    raise e
            a.data.copy_to_host_async = queued
            w.begin(1)
            try:
                wr._gpu_to_host(a)
            except (RuntimeError, KeyboardInterrupt):
                pass
            if sum(x[0] == 'synchronize' for x in w.asked) != waits:
                wrong.append(('the wait for a copy', e, w.asked))
        # (whether a write must copy; PyTorch's bfloat16, whose name NumPy may not know, too)
        if [wr._gpu_copies((0, *c)) for c in (('<i2', (4, 4), (4, 1)), ('>i2', (4, 4), (4, 1)), ('<i2', (4, 4), (-4, 1)), ('<i2', (4, 4), (0, 1)), ('<i2', (1, 4), (0, 1)),
                                              ('bfloat16', (4, 4), (4, 1)), ('bfloat16', (4, 4), (0, 1)), ('|u1', (4,), (1,)))] != [False, True, True, True, False, False, True, False]:
            wrong.append('what must be copied')
        # (a read into arrays whose streams are of another context than the current one: their waits in that one)
        sys.modules['torch'] = th
        w.begin(OWN)
        before = w.state()
        if wr._default_read_stream([w.array('cupy', 0), w.array('torch', 0)]) != 70 or w.state() != before or not w.asked or any(x[2] != 1 for x in w.asked if x[0] != 'the context of a stream'):
            wrong.append(('the waits of a read', w.asked))
        # (gpu=True's array on a stream given: on the current device, the current stream afterwards what use() had set)
        sys.modules['cupy'] = cp
        for at in (OWN, 1):
            w.begin(at)
            before = w.state()
            wr._cupy_empty_on(cp, 33, (2,), '<i2', 'C')
            if w.state() != before or w.asked != [('array', 0, at, 0)]:
                wrong.append(("gpu=True's array", at, before, w.state(), w.asked))
        # (the driver refuses to give the context, or is not there: CuPy's own way, and the program's context back where it can be)
        for driver, refuse in ((w.driver, True), (None, False)):
            wr._lend_driver = lambda: driver
            for at in (OWN, 1) + ((0,) if refuse else ()):
                w.begin(at)
                w.refuse = refuse
                r = wr._on_cupy(cp, 1, w.device)
                if r != 1 or w.device() != 0 or driver is not None and w.context != at or w.kept:
                    wrong.append(('the driver refuses', refuse, at, r, w.context, w.device(), w.kept))
        wr._lend_driver = lambda: w.driver
        w.begin(OWN, 1)
        w.refuse = True
        if wr._on_cupy(cp, 1, lambda: w.context) != 2 or w.context != OWN:
            wrong.append(('the driver refuses, the device chosen before', w.context))
        # (a primary context that was not there yet stays: letting it go would destroy it, and CuPy's runtime knows it)
        w.begin(OWN, made=(0,))
        if wr._on_cupy(cp, 1, lambda: w.context) != 2 or w.context != OWN or w.kept != [1]:
            wrong.append(('a primary context made', w.context, w.kept))
        # (a thread without a context, whose device it is: that gets one, and keeps it)
        w.begin(0, 1)
        if wr._on_cupy(cp, 1, lambda: w.context) != 2 or w.context != 2:
            wrong.append(('no context', w.context))
        # (CuPy calls cudaSetDevice for the device that is current, as before the first kernel that it compiles)
        for d, on in ((0, None), (0, w.Stream(9)), (1, None)):
            for k in range(400):
                w.begin(OWN)
                before = w.state()
                came = interrupted(lambda: wr._on_cupy(cp, d, lambda: w.set_device(d)) if on is None else wr._cupy_on(cp, d, on, lambda: w.set_device(d)), k)
                if w.state() != before:
                    wrong.append(('cudaSetDevice in what CuPy does', d, on is not None, k, came, before, w.state()))
                if k and came is None:
                    break
                steps += bool(k)
        # (a PyTorch without the function that gives a block into a list: an interrupt on the way back from it loses none)
        raw, gave = vars(th._C).pop('_cuda_cudaCachingAllocator_raw_alloc'), []
        th.cuda.caching_allocator_alloc = lambda n, d, s: gave.append(n) or 64
        th.cuda.caching_allocator_delete = lambda p: gave.pop()
        for k in range(1, 400):
            w.begin(OWN)
            del gave[:]
            sys.modules['torch'] = th
            came = interrupted(lambda: wr._lend_alloc('torch', 9, 1, 33), k)
            if came is None:
                break
            steps += 1
            if gave and came[0] != '_lend_alloc':
                wrong.append(('a block lost', k, came))
        th._C._cuda_cudaCachingAllocator_raw_alloc = raw
        # (a block asked for in the context of the call's memory, whichever is current)
        for at, there in ((OWN, 1), (1, OWN), (0, 1), (OWN, 2), (1, 0), (OWN, OWN)):
            for k in range(200):
                w.begin(at)
                asked = []
                came = interrupted(lambda: wr._lend_in(there, lambda *a: asked.append((a, w.context)), 1, 2), k)
                if w.context != at or k == 0 and asked != [((1, 2), there or at)]:
                    wrong.append(("the memory's context", at, there, k, came, w.context, asked))
                if k and came is None:
                    break
                steps += bool(k)
        # (a PyTorch without its private functions)
        for gone in (('_maybe_exchange_device',), ('_exchange_device', '_maybe_exchange_device')):
            kept = {n: vars(th.cuda).pop(n) for n in gone}
            for at in (OWN, 1):
                w.begin(at)
                r = wr._on_torch(th, 1, w.device)
                if r != 1 or w.torch_device() != 0 or w.context != at:
                    wrong.append(('without', gone, at, r, w.context, w.torch_device()))
            vars(th.cuda).update(kept)
    except Exception as e:
        wrong.append(f'{type(e).__name__}: {e}')
    finally:
        for k, v in was.items():
            setattr(wr, k, v)
        wr._lend_torch_native[:] = native
        wr._lend_cupy_streams.clear()
        wr._lend_boot.clear()
        for k, v in mods.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
    with open(files, encoding='utf-8') as f:
        text = f.read()
    # (each of these calls cudaSetDevice, or lets PyTorch: in the two functions alone. Device() alone asks which device is current)
    import inspect
    for f in switches:
        text = text.replace(inspect.getsource(f), '')
    text = [l.split(' # ')[0].strip() for l in text.splitlines() if not l.lstrip().startswith('#')]
    way = re.compile(r'\bwith\b.*\b[dD]evice\b|\bwith\b.*\bstream\b|\bcuda\.Device\([^)]|\.mem_info\b|\b(torch\.)?cuda\.device\(|\b[gs]et_?[dD]evice\b|'
                     r'\.use\b|\bset_stream\b|exchange_device|[cC]txSetCurrent')
    others = [l for l in text if way.search(l) or 'mem_get_info' in l and '_on_torch' not in l]
    # (and that it finds them)
    others += ['not found: ' + l for l in ('with a.device:', 'with cupy.cuda.Device(device):', 'with torch.cuda.device(d), x:', 'g = torch.cuda.device(d)',
                                           'with stream:', 'cupy.cuda.Device(d).use()', 'here.use()', 'rt.setDevice(d)', 'torch.cuda.set_device(d)',
                                           'cupy.cuda.Device(d).mem_info', 'cu.cuCtxSetCurrent(c)', 'torch.cuda.set_stream(s)') if not way.search(l)]
    if others:
        wrong.append(('other switches', others))
    enough = steps > 1000
    print(f"CuPy's and PyTorch's device, CUDA context and streams as before what the wrapper asks, Ctrl+C at {steps} steps  "
          f"{'OK' if not wrong and enough else f'FAIL ({len(wrong)}: {str(wrong[:4])[:1500]})'}")
    return not wrong and enough


def test_lend_default(tmp):
    """Calls lend nothing by themselves unless CPPZARR_GPU_LEND is 1: unset, empty, 0 or anything else, reads, batches and writes of a
    stand-in PyTorch's memory are sent no block and nothing is asked of its allocator, not even what it holds: with lend -1.
    (Unset or empty, reads get a lender that the library may ask once it is short: gpu_idle.py and gpu_lender.py; the stand-in here never asks it.)
    The error of a call short of GPU memory names the variable, once, in fixed words, where PyTorch or CuPy is loaded: not with neither, nor for the kernels' own memory, nor for another error, nor for a call whose work may still
    run, nor where the error says that other work is stuck. It asks the allocator nothing then either: it comes at once while another thread holds the lock its figures take
    (as torch.cuda.empty_cache() does until the GPU's work has ended). A child process, the binding and PyTorch
    stand-ins: no GPU"""
    code = """
import json, os, sys, threading, time, types
torch = types.ModuleType('torch')
class Tensor:
    __module__ = 'torch'
    is_cuda = True
    def __init__(self):
        self.device = types.SimpleNamespace(type='cuda', index=0)
        self.shape, self.ndim = (8, 8, 8), 3
MiB, state, busy = 1 << 20, {'err': '', 'asked': 0}, threading.Lock()
def stats(device=None):
    state['asked'] += 1
    # (the allocator's lock; given up after 5 s, so that a wrapper that waits for it fails here and does not hang)
    if busy.acquire(timeout=5): busy.release()
    a = lambda n: {'all': {'current': n * MiB}}
    return {'reserved_bytes': a(100 + 512 + 7), 'active_bytes': a(100), 'inactive_split_bytes': a(7)}
torch.Tensor = Tensor
torch.cuda = types.SimpleNamespace(memory_stats_as_nested_dict=stats, get_allocator_backend=lambda: 'native', is_initialized=lambda: True)
from cppzarr import cppzarrwrappers as wr
# (the binding's stand-ins here know no lender: gpu_idle.py and gpu_lender.py test the question in the middle of a read)
wr._idle_lender = lambda *a, **k: None
sys.modules['torch'] = torch
sent = []
def binding(at):
    def b(*a, **k):
        # (lend, scratchPtr, scratchBytes, holder)
        sent.append(tuple(a[at:at + 3])); a[at + 3].append(None); a[at + 3].append(False)
        return state['err'], 0, 0, 0, False, False
    return b
wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu = binding(4), binding(19)
wr._find_nvcomp = lambda: None
wr._is_gpu_memory = lambda out: isinstance(out, Tensor)
wr._cuda_array = lambda out: (1 << 30, '<u2', (8, 8, 8), True, False)
wr._cuda_data = lambda data: (1 << 30, '<u2', (8, 8, 8), (128, 16, 2))
wr._gpu_ready = lambda data, legacy, stream, cd: data
wr._library_key = lambda out: None
wr._stream_of = lambda out, what='out': None
wr._check_current_stream = lambda a, what: None
wr._default_read_stream = lambda outs, keys: 0
calls = {'read': lambda: wr.read_zarr('a.zarr', [0, 0, 0], [8, 8, 8], out=Tensor()),
         'batch': lambda: wr.read_zarr_batch([('a.zarr', [0, 0, 0], [8, 8, 8], Tensor()) for _ in range(3)]),
         'write': lambda: wr.write_zarr('b.zarr', Tensor(), chunks=[8, 8, 8])}
def said(what):
    try:
        calls[what]()
        return ''
    except wr.GpuError as e:
        return str(e)
def short(what):
    return f"GPU: Not enough GPU memory for this {'write' if what == 'write' else 'read'} (57 MiB more needed, 17 MiB free, for its smallest part): x"
res, lenders = {'off': {}, 'words': {}}, []
wr._idle_lender = lambda mem, given, when=0: lenders.append(when)
for v in (None, '', '0', 'yes', '01', '1 '):
    os.environ.pop('CPPZARR_GPU_LEND', None)
    if v is not None: os.environ['CPPZARR_GPU_LEND'] = v
    wr._lend_off, state['asked'] = None, 0
    del sent[:]
    ends = [said(w) for w in calls]
    # (nothing before the call, and a lender for the middle of it only for reads, where the variable is not set)
    res['off'][str(v)] = ends == ['', '', ''] and sent == [(-1, 0, 0)] * 3 and lenders == ([] if v else [0, 0]) and state['asked'] == 0 or [ends, sent, lenders, state['asked']]
    del lenders[:]
os.environ['CPPZARR_GPU_LEND'] = '1'
res['on'] = wr._lend_env() is False
os.environ.pop('CPPZARR_GPU_LEND')
wr._lend_off = None
add = ('; if PyTorch or CuPy holds memory idle on this GPU, CPPZARR_GPU_LEND=1, set before the process\\'s first GPU read or write, '
       'lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run and leaves some '
       'free: see README.md')
for what in calls:
    s, w = short(what), {}
    def with_(err):
        old = dict(state)
        state.update(err=err)
        try: return said(what)
        finally: state['err'] = old['err']
    state['asked'] = 0
    w['words'] = with_(s) == s + add
    setup = 'GPU: Not enough GPU memory for this read (3 MiB of GPU memory free, for its setup): x'
    w['setup'] = with_(setup) == setup + add
    area = s.replace('for its smallest part', "for the GPU kernels' own memory")
    w['kernels'] = with_(area) == area
    w['other'] = with_('GPU: something else') == 'GPU: something else'
    for lost in ('its work may still write into out', 'its work may still read the data'):
        w[lost] = with_(s + ': ' + lost) == s + ': ' + lost
        wr._lend_lost.clear(); del wr._lend_kept[:]; del wr._kept_after_lost_work[:]
    # (work stuck: noMemoryText's words, gpucommon.h, in a marked context, for work set aside in the call's own and in another)
    own = ('; GPU memory that PyTorch or CuPy cache on this GPU cannot be given back until that work ends (a free there '
           'waits for it)')
    for k, stuck in (('marked', ('cpp-zarr keeps its own GPU buffers in this CUDA context, where work it cannot ask about may still run '
                                 '(a free there would wait for it), until the context is reset or destroyed') + own),
                     ('own context', own),
                     ('another context', '; free GPU memory that other code holds: memory cached by CuPy counts as used until '
                      "cupy.get_default_memory_pool().free_all_blocks(), made with this GPU current, gives it back (PyTorch's cache cannot "
                      "be given back while another CUDA context's work is stuck: torch.cuda.empty_cache() would wait for it) (in MATLAB, "
                      'clear gpuArrays that are no longer needed)')):
        w['stuck: ' + k] = with_(s + stuck) == s + stuck
    del sys.modules['torch']
    w['neither loaded'] = 'cupy' not in sys.modules and with_(s) == s
    sys.modules['cupy'] = types.ModuleType('cupy')
    w['CuPy alone'] = with_(s) == s + add
    del sys.modules['cupy']
    sys.modules['torch'] = torch
    # (another thread is in torch.cuda.empty_cache(): it holds the lock until the GPU's work has ended)
    held, done = threading.Event(), threading.Event()
    def emptying():
        with busy: held.set(); done.wait(60)
    t = threading.Thread(target=emptying); t.start(); held.wait(10)
    at = time.monotonic(); e = with_(s); took = time.monotonic() - at
    done.set(); t.join()
    w[f'at once while the allocator is locked: {took:.2f} s'] = e == s + add and took < 2
    w[f"nothing asked: {state['asked']}"] = state['asked'] == 0
    res['words'][what] = [k for k, ok in w.items() if not ok]
print(json.dumps(res))
"""
    try:
        run = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300)
        r = json.loads(run.stdout.strip().splitlines()[-1])
        good = run.returncode == 0 and all(v is True for v in r['off'].values()) and r['on'] and not any(r['words'].values())
        said = '' if good else r
    except (subprocess.TimeoutExpired, ValueError, IndexError, KeyError) as e:
        good, said = False, f'{e!r} {getattr(locals().get("run"), "stderr", "")[-600:]}'
    print(f"GPU calls lend nothing unless CPPZARR_GPU_LEND is 1, and their out-of-memory error names it  {'OK' if good else f'FAIL ({said})'}")
    return good


def test_read_marker(tmp):
    """The marker the GPU read's binding puts in its holder before the library is entered, and the GIL: a request it refuses
    (a missing array, a shape or a data type not the region's) raises its error and leaves the holder empty, whatever was
    in it before staying; a call that enters the library, with no GPU to be seen, leaves the marker, False and the result.
    And the read gives the GIL up once, with the marker in: a Python thread that never lets the GIL go of itself runs
    whenever the read waits for it, and sees the marker each time (the read took the GIL again just before the library, to
    put the marker in: of several reads at once each waited there for the others' Python). A child process, no GPU"""
    code = """
import json, os, sys, threading
import numpy as np
import cppzarr
from cppzarr import cppzarrwrappers as wr
read, write = wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu
p, q = os.path.join(sys.argv[1], 'marker.zarr'), os.path.join(sys.argv[1], 'marker_w.zarr')
cppzarr.write_zarr(p, np.zeros((8, 8, 8), np.uint16), chunks=[8, 8, 8])
A, N = 1 << 30, [8, 8, 8]
good = (p, [0, 0, 0], N, A, '<u2', N)
res = {}
def held(name, reqs, words, before=()):
    h = list(before)
    try: got = read(reqs, 'C', 1, 0, -1, 0, 0, h, [], []); said = 'no exception'
    except RuntimeError as e: said = str(e)
    res[name] = [words in said and h == list(before), said[:200], repr(h)[:200]]
held('missing array', [(p + 'x', [0, 0, 0], N, A, '<u2', N)], 'marker.zarrx')
held('wrong shape', [(p, [0, 0, 0], N, A, '<u2', [8, 8, 9])], 'out must have the shape of the region read, (8, 8, 8)')
held('wrong type', [(p, [0, 0, 0], N, A, '<f4', N)], 'out has data type <f4')
held('the second of two', [good, (p, [0, 0, 0], N, A, '<u2', [8, 8, 9])], 'out must have the shape', before=(1, 2))
def rd(h): return read([good], 'C', 1, 0, -1, 0, 0, h, [], [])
def wrt(h): return write(q, A, '<u2', N, [128, 16, 2], [0, 0, 0], N, 'zstd', 1, 'C', N, '.', False, 2, [], 1, 0, True, True, -1, 0, 0, h, [], [])
for name, call in (('entered, read', rd), ('entered, write', wrt)):
    h = []; r = call(h)
    res[name] = [len(h) == 3 and h[0] is None and h[1] is False and h[2] == r and r[0].startswith('GPU: '), r[0][:200], repr(h)[:200]]
# (what the other thread sees of a call's holder: its length at each of the call's waits, 1 with the marker in, 0 before. Not
# the time the calls take: a wait can end late, one of 0.1 s after up to 0.23 s on CI's macOS machines, and on a loaded
# machine many calls don't wait at all, the other thread not on a CPU while the GIL is free: those it sees nothing of, and
# they are made again. Such a machine can also stop the reading thread for an interval before the call: so 5 of 7. 1000
# regions, so that the other thread has time to take the GIL)
stop, now, seen = threading.Event(), None, set()
def spin():
    while not stop.is_set():
        h = now
        if h is not None: seen.add(len(h))
old = sys.getswitchinterval(); sys.setswitchinterval(0.1)
t = threading.Thread(target=spin, daemon=True); t.start()
calls, made = [], 0
while len(calls) < 7 and made < 500:
    seen, h, made = set(), [], made + 1
    now = h; read([good] * 1000, 'C', 1, 0, -1, 0, 0, h, [], []); now = None
    seen.discard(3)  # (the other thread stopped with the holder in hand and went on after the call)
    if seen: calls.append(sorted(seen))
sys.setswitchinterval(old); stop.set(); t.join(10)
once = calls.count([1])
res['the GIL given up once'] = [len(calls) == 7 and once >= 5,
                                f'once, with the marker in, in {once} of {len(calls)} calls seen, {made} made', repr(calls)]
print(json.dumps(res))
"""
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
        run = subprocess.run([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=300)
        r = json.loads(run.stdout.strip().splitlines()[-1])
        bad = {k: v[1:] for k, v in r.items() if not v[0]}
        good, said = run.returncode == 0 and not bad and len(r) == 7, bad or r['the GIL given up once'][1]
    except (subprocess.TimeoutExpired, ValueError, IndexError, KeyError) as e:
        good, said = False, f'{e!r} {getattr(locals().get("run"), "stderr", "")[-600:]}'
    print(f"the GPU read's marker and the GIL  {'OK' if good else 'FAIL'} ({said})")
    return good


def test_exit_beside_calls(tmp):
    """A program ends while daemon threads read and write (a loader's threads often are daemons): exit code 0 and nothing on
    stderr. Python up to 3.13.7 ends such a thread when it asks for the GIL back, which in the binding's C++ code ended the
    process (exit code 134). read_zarr, write_zarr and read_zarr_batch, and the GPU read and write where there is a GPU, each
    in processes of its own, which end at different times after the first calls. The first two also in processes that end
    at once, with calls still in the library as its static objects end (src/atend.h; tests/atend.cpp tries that far more often)"""
    code = """
import ctypes, os, sys, threading, time
import numpy as np
import cppzarr
from cppzarr import cppzarrwrappers as wr
what, d, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
p, N = os.path.join(d, 'exit_beside.zarr'), [64, 64, 64]
a = np.ones(N, np.uint16)
if what.startswith('gpu'):
    c, dev, ctx, at = ctypes.CDLL('libcuda.so.1'), ctypes.c_int(), ctypes.c_void_p(), []
    if c.cuInit(0) or c.cuDeviceGet(ctypes.byref(dev), 0) or c.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev): sys.exit('no GPU')
    c.cuCtxSetCurrent(ctx)
    for _ in range(3):
        at.append(ctypes.c_uint64())
        if c.cuMemAlloc_v2(ctypes.byref(at[-1]), ctypes.c_size_t(a.nbytes)): sys.exit('no GPU memory')
        c.cuMemsetD8Async(at[-1], ctypes.c_ubyte(1), ctypes.c_size_t(a.nbytes), None)
def call(i):
    if what == 'read_zarr': cppzarr.read_zarr(p, num_threads=2)
    elif what == 'read_zarr_batch': cppzarr.read_zarr_batch([(p, [0, 0, 0], [32, 64, 64])] * 4, num_threads=2)
    elif what == 'write_zarr': cppzarr.write_zarr(os.path.join(d, f'exit_beside_{k}_{i}.zarr'), a, chunks=[32, 32, 32], num_threads=2)
    else:
        if what == 'gpu read': r = wr.pybind11_read_zarr_gpu([(p, [0, 0, 0], N, at[i].value, '<u2', N)], 'C', 2, 0)
        else: r = wr.pybind11_write_zarr_gpu(os.path.join(d, f'exit_beside_gpu_{k}_{i}.zarr'), at[i].value, '<u2', N, [4096, 64, 1], [0, 0, 0], N,
                                             'zstd', 1, 'C', [32, 32, 32], '.', False, 2, [], 2)
        if r[0]: os.write(2, r[0].encode())
ready = threading.Semaphore(0)
def work(i):
    first = True
    while True:
        try:
            call(i)
        except BaseException as e:
            # (a batch reads in a pool of Python's, which takes no more work once the main thread has ended, before Python
            # itself does: the batch then raises this, and these threads go on calling. Any other error is a failure)
            if first or what != 'read_zarr_batch' or 'cannot schedule new futures after' not in str(e):
                os.write(2, repr(e).encode()); os._exit(3)
            # (not at once again: a waiting thread asks for the GIL only when it hasn't changed hands for 5 ms, and three
            # threads that let it go and take it all the time kept the main thread waiting for over 2 minutes under tracemalloc)
            time.sleep(0.01)
        if first: ready.release()
        first = False
for i in range(3): threading.Thread(target=work, args=(i,), daemon=True).start()
for i in range(3): ready.acquire()
time.sleep(k * 0.0017)
# (Python flushes sys.stdout once more after it has begun to end: one that takes a while and lets the GIL go meanwhile, so
# that every thread asks for it back in that time. It also gives every call 0.2 s to leave the library before the library's
# static objects end: this looks at the GIL alone. Not in the processes that end at once)
class Slow:
    closed = False
    def write(self, t): return len(t)
    def flush(self, sleep=time.sleep): sleep(0.2)
if sys.argv[4] == 'slowly': sys.stdout = Slow()
"""
    if sys.platform == 'win32':
        print("a program ends beside daemon threads' calls  SKIP (not on Windows)")
        return True
    cppzarr.write_zarr(os.path.join(tmp, 'exit_beside.zarr'), np.ones((64, 64, 64), np.uint16), chunks=[32, 32, 32])
    runs, bad, said = 8 if sys.version_info < (3, 13, 8) else 4, [], []
    host, gpu = ('read_zarr', 'write_zarr', 'read_zarr_batch'), ('gpu read', 'gpu write') if cppzarr.gpu_available()[0] else ()
    # (without nvCOMP a process's first GPU call says so: this line once, and nothing else, is no error)
    why = cppzarr.gpu_nvcomp_version()[1] if gpu else ''
    note = why and (f"cpp-zarr: nvCOMP is not available ({why}), so GPU reads and writes decompress and compress chunks (blosc's zstd, lz4, zlib "
                    'and snappy streams, and the zstd and gzip codecs) on the CPU, which can be much slower; CPPZARR_GPU_STRICT=1 makes them fail '
                    'instead\n')
    for what, end in [(w, 'slowly') for w in host + gpu] + [(w, 'at once') for w in host[:2]]:
        wrong = []
        for first in range(0, runs, 4):
            # (-W: what a free-threaded Python says of every module that turns the GIL on)
            children = [subprocess.Popen([sys.executable, '-W', 'ignore:The global interpreter lock:RuntimeWarning', '-c', code, what, tmp, str(k), end],
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                        for k in range(first, min(runs, first + 4))]
            for child in children:
                try:
                    err = child.communicate(timeout=120)[1]
                except subprocess.TimeoutExpired:
                    child.kill()
                    err = 'did not end: ' + child.communicate()[1]
                if note and what in gpu:
                    err = err.replace(note, '', 1)
                if child.returncode or err:
                    wrong.append((child.returncode, err[-300:]))
        said.append(f'{what}{", at once" if end == "at once" else ""} {runs - len(wrong)} of {runs}')
        if wrong:
            bad.append((what, end, wrong[0]))
    print(f"a program ends beside daemon threads' calls  {'FAIL' if bad else 'OK'} ({', '.join(said)}{f'; the first of each: {bad}' if bad else ''})")
    return not bad


def test_lend_off_asks_nothing(tmp):
    """With CPPZARR_GPU_LEND unset a GPU call asks an allocator for nothing unless the library asks its lender (gpu_idle.py and gpu_lender.py;
    here there is none) (test_lend_default: one call of each kind; here their sizes, repeats and threads). Without a GPU (a child process): stand-ins for the bindings, which refuse a call whose
    buffers do not fit in what the device has free, and for the allocators, which count every request. Checked: (enough)
    reads, batches and writes needing 5 to 640 MiB of buffers, from PyTorch and CuPy memory, 12 times each and then 9 at
    once: each one library call, lend -1, no request, no cache emptied; (refused) short of memory with room in the
    allocator: the library's sized error after one library call, no request, and the next call with memory there right;
    (others) no other error is run again; (words) the advice
    the error ends with, for PyTorch and CuPy; (0) as unset; (1) lends from the second call of a kind on"""
    code = r"""
import json, os, sys, threading, time, types
os.environ.pop('CPPZARR_GPU_STRICT', None); os.environ.pop('CPPZARR_GPU_TIMEOUT', None)
from cppzarr import cppzarrwrappers as wr
# (the binding's stand-ins here know no lender: gpu_idle.py and gpu_lender.py test the question in the middle of a read)
wr._idle_lender = lambda *a, **k: None
MiB = 1 << 20
SIZED = 'GPU: Not enough GPU memory for this {} ({} MiB more needed, {} MiB free, for its smallest part): a stand-in'
lock = threading.Lock()
class Dev:
    def __init__(self, i): self.index = self.id = i
def tensor(module):
    class A:
        __module__ = module
        is_cuda = True
        def __init__(self, mib):
            # (mib: MiB of uint16 values; its library call needs `need` bytes of buffers)
            self.device, self.dtype, self.shape, self.ndim = Dev(0), 'torch.uint16', (mib, 1024, 512), 3
            self._st = (1024 * 512, 512, 1)
            if module == 'cupy':
                self.__cuda_array_interface__ = {'data': (1 << 31, False), 'shape': self.shape, 'typestr': '<u2', 'version': 3,
                                                 'strides': None}
        def stride(self): return self._st
        def data_ptr(self): return 1 << 31
        def contiguous(self): return self
    return A
TT, CC = tensor('torch'), tensor('cupy')
# (the library: free, what the device has for its own buffers; hold, how long a call takes; out, those under way)
lib = {'free': 0, 'hold': 0.0, 'used': 0, 'error': None}
need = {2: 5 * MiB, 32: 150 * MiB, 256: 640 * MiB}
runs, wrong = [], []
def binding(kind, mib_of):
    def b(*a):
        lend, ptr, nb, holder, keep_, kept_ = a[-6:]
        n = need[mib_of(a)]
        holder.append(None)
        me = threading.get_ident()
        own = not (ptr and nb)
        with lock:
            fits = lib['used'] + n <= lib['free'] if own else nb >= n
            if own and fits: lib['used'] += n
            runs.append((me, kind, lend, ptr != 0, nb >> 20, time.monotonic(), repr(a[:-6])))
        if fits: time.sleep(lib['hold'])
        if own and fits:
            with lock: lib['used'] -= n
        e = lib['error'] if lib['error'] else '' if fits else SIZED.format('read' if kind == 'r' else 'write', n >> 20, lib['free'] >> 20)
        r = (e, n, 0, n // 2, False, False)
        holder.append(wr._work_may_run(e)); holder.append(r)
        return r
    return b
wr.pybind11_read_zarr_gpu = binding('r', lambda a: sum(q[5][0] for q in a[0]))
wr.pybind11_write_zarr_gpu = binding('w', lambda a: a[3][0])
wr._find_nvcomp = lambda: None
wr._check_current_stream = lambda a, what: None
wr._check_library_stream = lambda module, device, what, mem=None: None
wr._stream_of = lambda a, what='out': None
wr._check_given = lambda *a: None
wr._default_read_stream = lambda outs, keys=None: None
wr._gpu_library_call = lambda what, call, relaxed=False: call()
wr._lend_standard_allocator = lambda m: True
wr._lend_managed = lambda ptr: False
wr._lend_torch_native[:] = [True]
wr.pybind11_gpu_set_aside_on = lambda device: 0
wr.pybind11_gpu_set_aside_any = lambda: 0
wr.pybind11_gpu_relaxed = lambda f: f()
# (the allocators: room for blocks; every request, every emptying of a cache)
pool = {'room': 0, 'out': 0, 'most': 0, 'blocks': 0, 'most blocks': 0}
asks, emptied, capturing = [], [], [False]
class Held:
    def __init__(self, n): self.n = n
def alloc(m, n, device, stream, *grant):
    with lock:
        asks.append((m, n >> 20))
        if capturing[0] or pool['out'] + n > pool['room']: raise RuntimeError('CUDA out of memory (a stand-in)')
        pool['out'] += n; pool['blocks'] += 1
        pool['most'], pool['most blocks'] = max(pool['most'], pool['out']), max(pool['most blocks'], pool['blocks'])
        return Held(n), 4096 * (len(asks) + 1)
def free(m, held):
    with lock: pool['out'] -= held.n; pool['blocks'] -= 1
wr._lend_alloc, wr._lend_free = alloc, free
wr._lend_rooms = lambda chain, device: {m: pool['room'] - pool['out'] for m in chain}
wr._lend_cupy_free_all = lambda device: emptied.append(device)
wr._lend_device_free = lambda device: lib['free'] - lib['used']
wr._lend_free_memory = lambda chain, device: lib['free'] - lib['used']
wr._lend_capturing = lambda m, device: capturing[0]
wr._lend_stream_captured = lambda h, device: capturing[0]
wr._lend_cached = lambda m, device: None
wr._lend_total = lambda m, device: 1 << 36
d = sys.argv[1]
def read(x): wr._read_gpu([(os.path.join(d, 'none.zarr'), None, None, x)], None, 1, None)
def batch(x): wr._read_gpu([(os.path.join(d, 'none.zarr'), None, None, type(x)(x.shape[0] // 2)) for _ in range(2)], None, 1, None)
def write(x): wr.write_zarr(os.path.join(d, 'w.zarr'), x, chunks=[64, 64, 64], uuid=False)
OPS = {'read': read, 'batch': batch, 'write': write}
def fresh(setting, dev_free, room, hold=0.0, error=None):
    # (as at a process's first call)
    if setting is None: os.environ.pop('CPPZARR_GPU_LEND', None)
    else: os.environ['CPPZARR_GPU_LEND'] = setting
    wr._lend_off = None
    for name in ('_lend_hints', '_lend_small', '_lend_starved', '_lend_tights', '_lend_vain', '_lend_refused', '_lend_tight', '_lend_turns', '_lend_lenders', '_lend_lost'):
        v = getattr(wr, name, None)
        if v is not None: v.clear()
    if getattr(wr, '_lend_env', None): wr._lend_env()
    lib.update(free=dev_free, hold=hold, used=0, error=error)
    pool.update(room=room, out=0, most=0, blocks=0); pool['most blocks'] = 0
    capturing[0] = False
    clear()
def clear(): runs.clear(); asks.clear(); emptied.clear()
def one(op, x):
    # (one call: its error, its runs of the binding as (lend, whether a block, its MiB), whether the runs' other arguments were the same)
    n = len(runs)
    try: OPS[op](x); e = ''
    except Exception as err: e = f'{type(err).__name__}: {err}'
    mine = [r for r in runs[n:] if r[0] == threading.get_ident()]
    return e, [r[2:5] for r in mine], len({r[6] for r in mine}) <= 1
def together(calls):
    got = [None] * len(calls); bar = threading.Barrier(len(calls))
    def run(i):
        bar.wait(30); t = time.monotonic(); got[i] = one(*calls[i]) + (round(time.monotonic() - t, 2),)
    th = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(calls))]
    [t.start() for t in th]; end = time.monotonic() + 60; [t.join(max(0, end - time.monotonic())) for t in th]
    return got, sum(t.is_alive() for t in th)
OWN = [(-1, False, 0)]
res = {}
def case(name, f):
    try: ok, got = f()
    except Exception as e:
        import traceback
        ok, got = False, traceback.format_exc()[-400:]
    res[name] = [bool(ok), str(got)[:600]]
lib_kinds = [(op, A, mib) for op in OPS for A in (TT, CC) for mib in (2, 32, 256)]
def clean(): return pool['out'] == 0 and pool['blocks'] == 0 and not any(t.flying or t.queue for t in wr._lend_turns.values()) and not wr._lend_kept and not wr._lend_lost
def sized(e): return e.startswith('GpuError: GPU: Not enough GPU memory')
def enough():
    fresh(None, 1 << 40, 1 << 40); bad = []
    for op, A, mib in lib_kinds:
        for i in range(12):
            e, r, _ = one(op, A(mib))
            if e or r != OWN: bad.append((op, A.__module__, mib, i, e[:80], r))
    lib['hold'] = 0.001
    for _ in range(5):
        got, alive = together([(op, A(mib)) for op, A, mib in lib_kinds[::2]])
        bad += [g for g in got if g is None or g[0] or g[1] != OWN] + ([alive] if alive else [])
    return not bad and not asks and not emptied and clean(), dict(requests=len(asks), emptied=len(emptied), other=bad[:3], n=len(bad))
case('enough: no request of any allocator', enough)
def refused():
    bad = []
    for op, A, mib in lib_kinds:
        fresh(None, 1 * MiB, 1 << 40)
        for i in range(2):
            e, r, _ = one(op, A(mib))
            if not sized(e) or r != OWN: bad.append((op, A.__module__, mib, i, e[:120], r))
        lib['free'] = 1 << 40
        e, r, _ = one(op, A(mib))
        if e or r != OWN or asks or emptied or not clean(): bad.append((op, A.__module__, mib, 'after', e[:120], r, len(asks)))
    return not bad, (len(bad), bad[:3])
case('refused: the sized error after one library call, nothing asked', refused)
def others():
    bad = []
    for e in ('the chunk file could not be opened (a stand-in)', 'GPU: a CUDA error (a stand-in)', 'GPU: cuModuleGetFunction: out of memory'):
        fresh(None, 1 << 40, 1 << 40, error=e)
        for op in OPS:
            m, r, _ = one(op, TT(32))
            if e not in m or r != OWN or asks or not clean(): bad.append((op, m[:100], r, len(asks)))
    fresh(None, 1 << 40, 1 << 40, error='GPU: the GPU did not finish this read within 1 s: its work may still write into out')
    m, r, _ = one('read', TT(32))
    if 'may still write' not in m or r != OWN or asks: bad.append(('lost', m[:100], r, len(asks)))
    wr._lend_lost.clear(); del wr._lend_kept[:]; del wr._kept_after_lost_work[:]
    return not bad, bad[:3]
case('others: no other error is run again', others)
def words():
    fresh(None, 1 * MiB, 1 << 40); bad = []
    want = ("; if PyTorch or CuPy holds memory idle on this GPU, CPPZARR_GPU_LEND=1, set before the process's first GPU read or write, "
            "lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run and leaves some "
            "free: see README.md")
    # (loaded: a name in sys.modules is all the wrapper looks at)
    put = [m for m in ('torch', 'cupy') if m not in sys.modules]
    sys.modules.update({m: types.ModuleType(m) for m in put})
    try: got = [(op, A.__module__, one(op, A(mib))[0]) for op, A, mib in lib_kinds]
    finally:
        for m in put: del sys.modules[m]
    for op, m, e in got:
        if not sized(e) or not e.endswith(want) or e.count('CPPZARR_GPU_LEND') != 1: bad.append((op, m, e[-300:]))
    return not bad and not asks, (bad[:3], len(asks))
case("words: the error's advice, for PyTorch's and CuPy's memory, nothing asked", words)
def zero():
    bad = []
    for dev_free, want in ((1 << 40, ''), (1 * MiB, 'sized')):
        fresh('0', dev_free, 1 << 40)
        for op, A, mib in lib_kinds:
            for _ in range(3):
                e, r, _s = one(op, A(mib))
                if (sized(e) if want else not e) is not True or r != OWN: bad.append((op, mib, e[:80], r))
    return not bad and not asks and not emptied, (len(asks), bad[:3])
case('CPPZARR_GPU_LEND=0: never', zero)
def lending():
    bad, n = [], 0
    for op in OPS:
        n += len(asks); fresh('1', 1 << 40, 1 << 40)
        for i in range(3):
            e, r, _ = one(op, TT(32))
            if e or len(r) != 1 or r[0][1] != (i > 0): bad.append((op, i, e[:80], r))
    n += len(asks)
    return not bad and clean() and n >= 2 * len(OPS), (n, bad[:3])
case('CPPZARR_GPU_LEND=1: from the second call of a kind on', lending)
print(json.dumps(res)); sys.stdout.flush(); os._exit(0)
"""
    env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_GPU_LEND'}
    script = os.path.join(tmp, 'lend_off_child.py')
    with open(script, 'w', encoding='utf-8') as f:
        f.write(code)
    try:
        child = subprocess.run([sys.executable, script, tmp], env=dict(env, PYTHONPATH=os.pathsep.join(p for p in sys.path if p)),
                               capture_output=True, text=True, timeout=300)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
        r = {'the child process': [False, f'{e!r} {getattr(locals().get("child"), "stderr", "")[-600:]}'[:900]]}
    for name, (good, got) in r.items():
        if not good:
            print(f'  {name}: FAIL {got}')
    good = all(v[0] for v in r.values())
    print(f"GPU calls ask no allocator for memory with lending off ({len(r)} cases, stand-ins)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_idle():
    """Reads that borrow idle memory while CPPZARR_GPU_LEND is not set (_idle_lend), with stand-ins for the allocators and the
    library: gpu_idle.py beside this file, in a process of its own, which prints a line for each of its checks. No GPU needed"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_idle.py')
    try:
        run = subprocess.run([sys.executable, path], env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True, timeout=600)
        lines = run.stdout.splitlines()
        good = run.returncode == 0 and lines[-1:] == ['cppzarr idle memory tests PASSED']
        said = '' if good else [line for line in lines if not line.startswith('ok ')] + [run.stderr[-1500:]]
    except subprocess.TimeoutExpired as e:
        good, lines, said = False, [], repr(e)
    print(f"reads short of GPU memory borrow idle memory by themselves ({sum(line.startswith('ok ') for line in lines)} checks)  "
          f"{'OK' if good else f'FAIL ({said})'}")
    return good


def test_gpu_lender():
    """The two functions with which a read borrows idle memory in the middle of its call, with the real binding around a stand-in for the
    library's read: gpu_lender.py beside this file, in a process of its own. Linux with g++, in a clone with install/; no GPU needed"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_lender.py')
    try:
        run = subprocess.run([sys.executable, path], env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True, timeout=1500)
        lines = run.stdout.splitlines()
        skipped = run.returncode == 0 and lines[-1:] and lines[-1].startswith('skipped')
        # (where the machine was too busy for some of its times, their names follow)
        passed, _, open_ = (lines or [''])[-1].partition(', ')
        good = run.returncode == 0 and (passed == 'cppzarr lender tests PASSED' or skipped and not (
            sys.platform.startswith('linux') and os.environ.get('CPPZARR_REQUIRE_TEST_ARRAYS')))
        said = '' if good else [line for line in lines if not line.startswith('ok ')] + [run.stderr[-1500:]]
    except subprocess.TimeoutExpired as e:
        good, skipped, lines, said = False, False, [], repr(e)
    print(f"a GPU read asks for idle memory in the middle of its call ({sum(line.startswith('ok ') for line in lines)} checks)  "
          f"{(lines[-1] if skipped else 'OK' + (open_ and f', {open_}')) if good else f'FAIL ({said})'}")
    return good


def test_threads_walk():
    """What the library sees of a program's other threads before it borrows beside them, by Python's own list of them: threads_walk.py beside this
    file, in processes of its own. Linux with g++ and Python's headers; no GPU needed"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'threads_walk.py')
    try:
        run = subprocess.run([sys.executable, path], env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True, timeout=900)
        lines = run.stdout.splitlines()
        # (what ran twice or could not be judged on a busy machine follows)
        last = (lines or [''])[-1]
        passed, _, open_ = last.partition(', ')
        skipped = run.returncode == 0 and last.startswith('NOT RUN')
        good = run.returncode == 0 and (passed == 'threads walk tests PASSED' or skipped and not (
            sys.platform.startswith('linux') and os.environ.get('CPPZARR_REQUIRE_TEST_ARRAYS')))
        said = '' if good else [line for line in lines if ' ok' not in line] + [run.stderr[-1500:]]
    except subprocess.TimeoutExpired as e:
        good, skipped, last, open_, said = False, False, '', '', repr(e)
    print(f"the program's other threads, seen by Python's own list of them  {(last if skipped else 'OK' + (open_ and f', {open_}')) if good else f'FAIL ({said})'}")
    return good


def test_lend_line(tmp, libs=None):
    """The Python wrapper's line of lent GPU calls short of GPU memory, without a GPU (a child process): stand-ins in place
    of PyTorch's and CuPy's allocators (_lend_alloc, _lend_free, _lend_rooms, _lend_capturing), each with a byte budget,
    and of the library call (a sleep). Checked: calls that find no room wait in order of arrival and take nothing while a
    call waits, never more blocks out than fit (reads and writes in one line); a call alone and refused takes the block
    of one of its parts as the library planned it (least) and holds the line to its end; in a modelled near-full band
    (a 256 MiB zstd write whose smallest part needs 650 MiB) one library call at every level where a call lent nothing
    runs, no block that holds no part, and the whole need asked once while the allocator stays short; the run once more after "Not enough GPU memory" is two library calls, the
    second with the line held, and lent nothing (lend -1) when its allocator refused what the call needed after an error
    that counted nvCOMP's start (else lent with no block, as before); the limit of
    a wait (CPPZARR_GPU_TIMEOUT=0: 30 s, never none; a short one: the call goes on); a refusal not asked again at once;
    after a wait, the call's own checks run again and their error is raised; the
    pause after an error that says work may still run is per GPU, and work lost while a call waits makes it ask no
    allocator for anything once it has its turn; a call whose outcome is not known (KeyboardInterrupt
    after its library call) keeps its block, and a read's outs and a write's data are kept then; a call whose give()
    raises still leaves the line, so that the next call does not wait for its limit; who lends to memory known only by its interface (no
    lender: none, and torch and cupy not imported; the GPU's lenders, the last first); a small call decided by one lookup,
    and memory no allocator could lend to decided inline; a binding that fails the same way every time (the sized error,
    the give-back words, the setup's, a block refused) ends in a few library calls; a call made by code the allocator runs
    inside one of the wrapper's own requests lends nothing, waits for nothing and asks no allocator anything, another
    thread's call under way or not;
    16 threads x 200 calls of random sizes and holds all end, the line empty after, and gc.collect() finds nothing; and
    (start 1 to start 12) the bit 4 of lend where the allocators cache nothing (GpuZarrScratch's nothingCached), kept a
    second, cleared by a give, looked for again after a refusal and after a call that turned to the CPU for nvCOMP's
    start, asked for the memory's own GPU and of the call's whole chain, not sent by a call that holds a block nor from
    a kept answer with CPPZARR_GPU_STRICT on, and a return with the give-back words not learnt; and (start 13 to start
    40), with a model of the device's free memory, the allocator's cache and the library's rules: a small kind short of
    GPU memory beside a cache is lent until it is not, no block is taken after a give-back for nvCOMP's start that would
    leave the start short, a call whose run once more alone names the start is made a last time, CuPy's pool is not
    asked for a block it was given back once it has been emptied, a call takes no more of a cached chunk than it needs and
    leaves the rest to others, a call that CPPZARR_GPU_STRICT fails for nvCOMP's start gives the caches back and is made
    once more, and the most library runs, give-backs and requests of one call."""
    code = r"""
import gc, json, os, sys, threading, time, random
# (these cases are about lending: on; off, as it is unless the variable is 1, test_lend_default)
os.environ['CPPZARR_GPU_LEND'] = '1'
os.environ.pop('CPPZARR_GPU_TIMEOUT', None)
# (start 10 sets it: a suite run with it on must not change the other cases)
os.environ.pop('CPPZARR_GPU_STRICT', None)
from cppzarr import cppzarrwrappers as wr
# (the binding's stand-ins here know no lender: gpu_idle.py and gpu_lender.py test the question in the middle of a read)
wr._idle_lender = lambda *a, **k: None
MiB = 1 << 20
NEED = 100 * MiB
res = {}
import inspect
# (the binding's values: four since it reports least, GpuZarrScratch's; three for a wrapper from before, so that the
# band's cases (6b) show what that wrapper does)
VALUES = 4 if 'least' in inspect.signature(wr._lend_sizes).parameters else 3
# (the library's answer whether a device still has set-aside work, faked: aside[device], 0 when not there; asked counts
# the questions. Since L6 the wrapper's pause ends, and what it kept goes back, only on 0)
aside, asked = {}, []
def set_aside_on(device):
    asked.append(device)
    return aside.get(device, 0)
wr.pybind11_gpu_set_aside_on = set_aside_on
# (the library's two process-wide counts, faked: not 0 while any device has work set aside here, or counts['force'])
counts = {'force': None}
def set_aside_any():
    if counts['force'] is not None:
        return counts['force']
    return 1 if any(aside.values()) else 0
wr.pybind11_gpu_set_aside_any = set_aside_any
# (a loss leaves its work set aside on its device, as the library does, until a case says that work has ended:
# aside[device] = 0, or aside.clear())
_lose_real = wr._lend_lose
def lose_noted(device):
    aside[device] = 1
    _lose_real(device)
wr._lend_lose = lose_noted
def wake_line(t):
    # (the calls that wait in line t look again; a wrapper from before its wake() has a Condition)
    if hasattr(t, 'wake'):
        t.wake()
    else:
        t.gen += 1
        with t.cond:
            t.cond.notify_all()
lock = threading.Lock()
budget = {'torch': 0, 'cupy': 0}
used = {'torch': 0, 'cupy': 0}
asks, most = [], {'out': 0}
class Held:
    def __init__(self, m, n):
        self.m, self.n = m, n
def alloc(m, n, device, stream, *grant):
    with lock:
        asks.append((m, n >> 20, used[m] + n <= budget[m]))
        if used[m] + n > budget[m]:
            raise RuntimeError('CUDA out of memory (a stand-in)')
        used[m] += n
        most['out'] = max(most['out'], used['torch'] + used['cupy'])
        return Held(m, n), 4096 * (len(asks) + 1)
def free(m, held):
    with lock:
        used[held.m] -= held.n
alloc_real, free_real = wr._lend_alloc, wr._lend_free
wr._lend_alloc, wr._lend_free = alloc, free
rooms_real, free_all_real, device_free_real, free_memory_real = wr._lend_rooms, wr._lend_cupy_free_all, wr._lend_device_free, wr._lend_free_memory
wr._lend_rooms = lambda chain, device: {m: budget[m] - used[m] for m in chain}
wr._lend_capturing = lambda m, device: False
wr._lend_stream_captured = lambda h, device: False
# (the allocators' caches as the wrapper asks them for the bit of _lend_nothing_cached (GpuZarrScratch::nothingCached):
# cached[(m, device)] in bytes, None (it cannot say) where not set, so that every case before 'start 1' sends no bit;
# creads counts the questions, bits the answers that set the bit)
cached, creads, bits = {}, {'n': 0}, {'nonzero': 0, 'calls': 0}
def cached_known(m, device):
    creads['n'] += 1
    return cached.get((m, device))
wr._lend_cached = cached_known
_nc0 = getattr(wr, '_lend_nothing_cached', None)
if _nc0 is not None:
    def nc_counted(*a):
        b = _nc0(*a)
        bits['calls'] += 1
        bits['nonzero'] += bool(b)
        return b
    wr._lend_nothing_cached = nc_counted
wr._lend_torch_native[:] = [True]
class Dev:
    def __init__(self, i):
        self.index = self.id = i
class T:
    __module__ = 'torch'
    def __init__(self, dev=0):
        self.device = Dev(dev)
class C:
    __module__ = 'cupy'
    def __init__(self, dev=0):
        self.device = Dev(dev)
class Cai:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (4096, False), 'shape': (1,), 'typestr': '<u2', 'version': 3}
_cupy_std = wr._lend_standard_allocator
wr._lend_standard_allocator = lambda m: True
wr._lend_managed = lambda ptr: False
log = []
def make_call(name, hold, need=NEED, fail_first=None, lost=False, ends=None):
    # (a stand-in binding: call(mode, ptr, nbytes, holder), putting a marker (None) in holder before it enters the
    # "library", and after it whether its work may still run (a bool) and its result, before it returns, as the real
    # ones do. ends: 'argument' raises RuntimeError
    # before anything (an argument the binding refuses), 'interrupt-before' KeyboardInterrupt before the marker,
    # 'entered' KeyboardInterrupt after the marker alone, 'convert' UnicodeDecodeError after the marker alone (its result
    # could not be converted), 'interrupt' KeyboardInterrupt once the result is stored)
    n = {'runs': 0}
    def call(mode, ptr, nbytes, holder=None):
        if ends == 'argument':
            raise RuntimeError('out must have the shape of the region read (a stand-in)')
        if ends == 'interrupt-before':
            raise KeyboardInterrupt
        if holder is not None:
            holder.append(None)
        if ends == 'entered':
            raise KeyboardInterrupt
        if ends == 'convert':
            raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'a stand-in')
        n['runs'] += 1
        with lock:
            log.append(('start', name, nbytes >> 20, time.monotonic(), n['runs']))
        time.sleep(hold)
        with lock:
            log.append(('end', name, nbytes >> 20, time.monotonic(), n['runs']))
        # (the fourth value: the call's least, one of its two parts; a wrapper from before it takes three)
        if lost:
            r = ('GPU: the GPU did not finish this read within 1 s: its work may still write into out', need, 0, need // 2)
        elif fail_first is not None and n['runs'] == 1:
            r = ('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): ' + fail_first, need, 0, need // 2)
        else:
            r = ('', need, 0, need // 2)
        r = r[:VALUES]
        if holder is not None:
            holder.append(wr._work_may_run(r[0]))
            holder.append(r)
        if ends == 'interrupt':
            raise KeyboardInterrupt
        return r
    call.n = n
    return call
import inspect
_has_started = 'started' in inspect.signature(wr._lent_call).parameters
def started_now():
    # (what the wrapper's callers pass as started: the generation when something was lost or kept, else None)
    if not _has_started:
        return {}
    return {'started': wr._lend_kept_gen[0] if (wr._lend_lost or wr._lend_kept) else None}
unfit = []
def lent(name, mem, hold=0.05, kind='r', need=NEED, recheck=None, nb=64 * MiB, **kw):
    call = make_call(name, hold, need, **kw)
    try:
        wr._lent_call(call, mem, kind, nb, 0, recheck=recheck, **started_now())
        return call.n['runs'], ''
    except Exception as e:
        # (a stand-in that no longer fits the wrapper: said as such, not only by what is then missing)
        if isinstance(e, (TypeError, AttributeError, NameError)):
            unfit.append(f'{name}: {type(e).__name__}: {e}')
        return call.n['runs'], f'{type(e).__name__}: {e}'
def reset(b_torch, b_cupy=0):
    budget['torch'], budget['cupy'] = b_torch, b_cupy
    log.clear(); asks.clear(); most['out'] = 0
    wr._lend_refused.clear()
    getattr(wr, '_lend_vain', {}).clear()
    getattr(wr, '_lend_tight', {}).clear()
    time.sleep(0.01)
def starts(name=None):
    return [(e[1], e[2]) for e in log if e[0] == 'start' and (name is None or e[1] == name)]
def at(ev, name, run=1):
    return [e[3] for e in log if e[0] == ev and e[1] == name and e[4] == run][0]
# (the kinds' needs learnt: one call of each alone)
reset(10 * NEED)
lent('warm r', T(), kind='r'); lent('warm w', T(), kind='w'); lent('warm r1', T(1), kind='r')
lent('warm r', T(), kind='r'); lent('warm w', T(), kind='w'); lent('warm r1', T(1), kind='r')
# 1. room for one block, 8 threads at once (reads and writes): order of arrival, one block out at a time, no block
# taken while a call waits
# (calls 30 ms apart, each holding its block 0.3 s; the order of arrival is the order in which they took their block
# or joined the line)
reset(NEED)
arrived = []
_take0, _line0 = wr._Lend.take, wr._Lend.line_up
def take_noted(self, n):
    r = _take0(self, n)
    if r and not self.queued:
        with lock:
            arrived.append(threading.current_thread().name)
    return r
def line_noted(self, *a, **k):
    with lock:
        if not self.queued:
            arrived.append(threading.current_thread().name)
    return _line0(self, *a, **k)
wr._Lend.take, wr._Lend.line_up = take_noted, line_noted
th = [threading.Thread(target=lent, name=f'c{i}', args=(f'c{i}', T()), kwargs={'kind': 'rw'[i % 2], 'hold': 0.3}) for i in range(8)]
for t in th:
    t.start()
    time.sleep(0.03)
[t.join(60) for t in th]
wr._Lend.take, wr._Lend.line_up = _take0, _line0
order = [s[0] for s in starts()]
res['one'] = {'arrived': arrived, 'ran': order, 'blocks': [s[1] for s in starts()], 'most': most['out'] >> 20,
              'ok': order == arrived and all(s[1] == NEED >> 20 for s in starts()) and most['out'] <= NEED and len(order) == 8}
# 2. room for two: two at a time, all whole
reset(2 * NEED)
th = [threading.Thread(target=lent, args=(f'd{i}', T())) for i in range(8)]
[t.start() for t in th]; [t.join(30) for t in th]
res['two'] = {'most': most['out'] >> 20, 'blocks': [s[1] for s in starts()],
              'ok': most['out'] == 2 * NEED and all(s[1] == NEED >> 20 for s in starts()) and len(starts()) == 8}
# 3. alone and refused: the block of one of its parts (least: half of its need here); the line held to its end (a call that comes meanwhile starts after it)
reset(NEED // 2 + MiB)
ta = threading.Thread(target=lent, args=('alone', T()), kwargs={'hold': 1.0}); ta.start()
time.sleep(0.5)
tb = threading.Thread(target=lent, args=('after', T()), kwargs={'hold': 0.01}); tb.start()
ta.join(30); tb.join(30)
res['alone'] = {'blocks': starts(), 'ok': starts('alone') == [('alone', NEED // 2 >> 20)] and at('start', 'after') >= at('end', 'alone')}
# 4. the run once more: two library calls, the second lent what it needed whole, the line held (a call meanwhile waits)
reset(10 * NEED)
ra = {}
ta = threading.Thread(target=lambda: ra.update(r=lent('again', T(), hold=1.0, fail_first='x', need=2 * NEED, nb=32 * MiB))); ta.start()
time.sleep(1.5)
tb = threading.Thread(target=lent, args=('beside', T()), kwargs={'hold': 0.01}); tb.start()
ta.join(30); tb.join(30)
res['again'] = {'runs': ra.get('r'), 'blocks': starts(), 'ok': ra.get('r') == (2, '') and starts('again')[1][1] == 2 * NEED >> 20 and
                at('start', 'beside') >= at('end', 'again', 2)}
# 4b. after a sized error that counts nvCOMP's start, a run once more whose allocator refuses what the call needed is
# made lending nothing (lend -1, ptr 0, bytes 0: as CPPZARR_GPU_LEND=0 makes it, where the library takes the CPU route for
# a codec whose start alone is short), and its error still says what was asked of the allocators; given its block, it
# runs lent as before (lend 0 with that block); after a sized error that does not, refused, it runs lent with no block
# (lend 0, ptr 0), as before
def mode_call(fails_again, start=True):
    seen = []
    def call(mode, ptr, nbytes, holder=None):
        if holder is not None:
            holder.append(None)
        seen.append((mode, ptr, nbytes >> 20))
        if len(seen) == 1 or fails_again:
            r = (('GPU: Not enough GPU memory for this read (209 MiB more needed (9 MiB of it for nvCOMP\'s start on this GPU), '
                  '201 MiB free, for its smallest part): x') if start else
                 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', 2 * NEED, 0)
        else:
            r = ('', 0 if mode < 0 else 2 * NEED, 0)
        if holder is not None:
            holder.append(False)
            holder.append(r)
        return r
    call.seen = seen
    return call
unlent = {}
for tag, b, fails_again, start in (('refused', 0, False, True), ('refused, fails again', 0, True, True),
                                   ('given', 10 * NEED, False, True), ('refused, no start', 0, False, False)):
    reset(b)
    c = mode_call(fails_again, start)
    try:
        wr._lent_call(c, T(), 'r', 5 * MiB, 0, **started_now())
        e = ''
    except Exception as x:
        e = str(x)
    unlent[tag] = [c.seen, e[-150:]]
again2 = unlent['refused, fails again']
res['unlent once more'] = {'got': unlent, 'ok': unlent['refused'] == [[(0, 0, 0), (-1, 0, 0)], ''] and
                           again2[0] == [(0, 0, 0), (-1, 0, 0)] and 'having refused 200 MiB' in again2[1] and
                           again2[1].endswith('lent no GPU memory') and len(unlent['given'][0]) == 2 and
                           unlent['given'][0][1][0] == 0 and unlent['given'][0][1][1] != 0 and
                           unlent['given'][0][1][2] == 2 * NEED >> 20 and unlent['given'][1] == '' and
                           unlent['refused, no start'] == [[(0, 0, 0), (0, 0, 0)], ''] and used['torch'] == 0}
# 5. the limit: CPPZARR_GPU_TIMEOUT=0 waits at most 30 s (a read), 30 s and 1 s per 50 MB (a write); a short limit: the call goes on without its turn
os.environ['CPPZARR_GPU_TIMEOUT'] = '0'
lim0 = (wr._lend_wait_seconds('r', 0), wr._lend_wait_seconds('w', 500e6))
os.environ['CPPZARR_GPU_TIMEOUT'] = '1'
reset(NEED)
ta = threading.Thread(target=lent, args=('holder', T()), kwargs={'hold': 3.0}); ta.start()
time.sleep(0.5)
t0 = time.monotonic(); rb = lent('late', T(), hold=0.01); waited = time.monotonic() - t0
ta.join(30)
os.environ.pop('CPPZARR_GPU_TIMEOUT')
res['limit'] = {'timeout0': lim0, 'waited': round(waited, 3), 'late': rb, 'ok': lim0 == (30.0, 40.0) and 0.9 < waited < 2.0 and rb == (1, '')}
# 6. a refusal remembered: a call alone refused, then 5 calls back to back within the second: the whole block asked once
reset(NEED // 2)
for i in range(5):
    lent(f'r{i}', T(), hold=0.0)
whole = [a for a in asks if a[1] == NEED >> 20]
res['refusals'] = {'asks': asks[:12], 'ok': len(whole) == 1 and not whole[0][2]}
# 6b. the near-full band: a call is lent its whole need, or one part's block as the library planned it (least), or
# nothing, never a block that holds no part. The allocator's budget is the device's free memory (nothing cached), and
# a stand-in library call models how the library uses a block: a part goes in it whole or not at all, and outside it
# the call's own buffers come from what the block left of the device. The modelled call is a 256 MiB zstd write as
# measured on an A100 with nvCOMP 6.1: whole need BW (two parts in flight), one planned part BP, the smallest cut part
# BS (650 MiB, nearly all of it nvCOMP's own work memory). Through the release candidates of 1.10.0 the wrapper lent
# the halves of its need down to 16 MiB: 612 MiB at every level from 652 to 1211 MiB free, where the call failed and
# ran once more (two library calls), where with no block it ran once
BW, BP, BS = 2447 * MiB, 1224 * MiB, 650 * MiB
def band_call(runs, values=VALUES, delay=0.0):
    def call(mode, ptr, nbytes, holder=None):
        if holder is not None:
            holder.append(None)
        # (delay: the call makes its own buffers that much later, so that another call's block can come first)
        time.sleep(delay)
        with lock:
            left = budget['torch'] - used['torch']
        if nbytes >= BP:
            err, needed = '', BW
        elif left >= BS:
            err, needed = '', BP
        elif mode < 0:
            # (lending nothing, a write goes through host memory)
            err, needed = '', 0
        else:
            err = (f'GPU: Not enough GPU memory for this write ({BS >> 20} MiB more needed, {left >> 20} MiB free, for its '
                   f'smallest part' + (f', {nbytes >> 20} MiB lent to it' if nbytes else '') + '): a stand-in')
            needed = BP
        runs.append((mode, nbytes >> 20))
        r = (err, needed, 0, BP)[:min(values, VALUES)]
        if holder is not None:
            holder.append(False)
            holder.append(r)
        return r
    return call
# (a write's codec in its hint's key, when the wrapper takes it)
HAS_CODEC = 'codec' in inspect.signature(wr._lent_call).parameters
def band_one(nb=256 * MiB, values=VALUES, delay=0.0, codec='zstd', call=None):
    runs = []
    try:
        wr._lent_call(call(runs) if call else band_call(runs, values, delay), T(), 'w', nb, 0, **started_now(),
                      **({'codec': codec} if HAS_CODEC else {}))
        return runs, ''
    except Exception as e:
        return runs, f'{type(e).__name__}: {e}'[:160]
band_keys = set(wr._lend_hints)
band = {}
# B0 the sizes asked: the need, then least, nothing else (least not known: the need alone)
try:
    got = [[n >> 20 for n in wr._lend_sizes(BW, least=BP)], [n >> 20 for n in wr._lend_sizes(779 * MiB, least=779 * MiB)],
           [n >> 20 for n in wr._lend_sizes(BW, BW, least=BP)], [n >> 20 for n in wr._lend_sizes(100 * MiB)]]
    band['B0 sizes'] = {'got': got, 'ok': got == [[2447, 1224], [779], [1224], [100]]}
except TypeError as e:
    band['B0 sizes'] = {'got': f'TypeError: {e}', 'ok': False}
# (the kind's need learnt at ease: a first call of its kind is lent nothing)
reset(10000 * MiB)
band_one(); band_one(); band_one()
# B1 a sweep of free memory: one library call wherever a call with no block runs (BS free or more), never a block
# below BP; below BS, once its run in its turn has failed too, a last one lending nothing, which the library takes through host
# memory, as with lending off
rows, bad = [], []
for lv in (600, 640, 648, 652, 660, 700, 800, 870, 966, 1100, 1211, 1228, 1232, 1300, 2000, 2440, 2460, 3000):
    reset(lv * MiB)
    runs, err = band_one()
    given = [n for _, n, ok in asks if ok]
    rows.append((lv, runs, given, err[:40]))
    whole = BW >> 20 if lv * MiB >= BW else BP >> 20 if lv * MiB >= BP else 0
    ok = (len(runs) == 1 and not err and given == ([whole] if whole else [])) if lv * MiB >= BS else (not err and runs == [(0, 0), (0, 0), (-1, 0)])
    if not ok or any(g < BP >> 20 for g in given):
        bad.append(lv)
band['B1 sweep'] = {'rows': rows, 'bad levels': bad, 'ok': not bad}
# B2 tight for longer than a second (free just above BP): the whole need asked once, not once a second; each call lent
# BP and run once; with the room back, the whole block at once
reset(1240 * MiB)
t0 = time.monotonic()
calls = []
for i in range(7):
    runs, err = band_one()
    calls.append((len(runs), runs[-1][1] if runs else None, err[:30]))
    time.sleep(0.25)
spent = time.monotonic() - t0
tight_asks = [(n, ok) for _, n, ok in asks]
budget['torch'] = 10000 * MiB
asks.clear()
time.sleep(1.1)
back = [band_one(), band_one()]
band['B2 tight'] = {'seconds': round(spent, 2), 'calls': calls, 'asks while tight': tight_asks, 'asks after': [(n, ok) for _, n, ok in asks],
                    'ok': spent > 1.5 and all(c == (1, BP >> 20, '') for c in calls) and
                    len([a for a in tight_asks if a[0] == BW >> 20]) == 1 and
                    [(n, ok) for _, n, ok in asks] == [(BW >> 20, True), (BW >> 20, True)] and all(len(b[0]) == 1 and not b[1] for b in back)}
# B3 a kind whose least is not known (a binding of three values; a size class of its own): the whole need or nothing
reset(10000 * MiB)
band_one(4096 * MiB, 3); band_one(4096 * MiB, 3)
reset(2000 * MiB)
runs, err = band_one(4096 * MiB, 3)
band['B3 least not known'] = {'runs': runs, 'asks': list(asks), 'error': err[:40],
                              'ok': len(runs) == 1 and not err and not [a for a in asks if a[2]]}
# B4 a call that found the line empty and is about to ask for its block (C, a read that needs 400 MiB; its admit held
# 0.4 s in _lend_refusals by a stand-in, a thread named race-C) while the modelled write A lines up (the allocator tight
# for its need) and finds itself first in line: A must see C under way and wait for it. Missed, A alone takes its part's
# block or none, C is given its block, and A, lent nothing, lacks that memory for its own buffers and runs once more
# (red before the admit took the line's lock). The three outcomes of such a race: C given beside A lent nothing (1000
# MiB free), C refused (it needs 1100), C given beside A lent its part's block (1700 MiB free): A runs once each time
_refusals0 = wr._lend_refusals
def slow_refusals(m, device, want):
    if threading.current_thread().name == 'race-C':
        time.sleep(0.4)
    return _refusals0(m, device, want)
wr._lend_refusals = slow_refusals
race = {}
try:
    for case, free_mib, c_need in (('beside nothing', 1000, 400), ('C refused', 1000, 1100), ('beside its part', 1700, 400)):
        reset(10000 * MiB)
        # (C's kind learnt afresh for each case: its need, not the case before's)
        wr._lend_hints.pop(('r', 'torch', 0, (5 * MiB).bit_length()), None)
        for _ in range(2):
            lent('race C warm', T(), kind='r', need=c_need * MiB, nb=5 * MiB, hold=0)
        reset(free_mib * MiB)
        # (the allocator tight for A's whole need: refused once, as at a near-full level)
        getattr(wr, '_lend_tight', {})[('torch', 0)] = BW
        got = {}
        tc = threading.Thread(name='race-C', target=lambda: got.setdefault('C', lent('race C', T(), kind='r', need=c_need * MiB, nb=5 * MiB, hold=0.5)))
        tc.start()
        time.sleep(0.05)
        got['A'] = band_one(delay=0.6)
        tc.join(30)
        a_runs, a_err = got['A']
        given = [(n, ok) for _, n, ok in asks if ok]
        race[case] = {'A runs': a_runs, 'A error': a_err[:60], 'C': got.get('C'), 'asks': [(n, ok) for _, n, ok in asks],
                      'ok': len(a_runs) == 1 and not a_err and got.get('C', (0, 'x'))[1] == '' and
                      (case != 'beside its part' or (BP >> 20) in [n for n, ok in given] or (BW >> 20) in [n for n, ok in given])}
finally:
    wr._lend_refusals = _refusals0
band['B4 a call about to ask, seen by the head of the line'] = {'cases': race, 'ok': all(v['ok'] for v in race.values())}
# B5 a write of another codec in the same size class: lz4 writes of 200 MiB at ease (each needing 1031 MiB, its parts
# 516: no compressor's floor), then the first zstd write of that size near full (1100 MiB free; its parts need BP, its
# smallest part BS). Its hint is its own (the codec in the key): a first call of its kind, lent nothing, it runs once on
# its own buffers. With one key for both codecs it was lent the lz4 writes' 1031 MiB, which held no zstd part, and,
# its own buffers short, ran once more
def lz4_call(runs):
    def call(mode, ptr, nbytes, holder=None):
        if holder is not None:
            holder.append(None)
        runs.append((mode, nbytes >> 20))
        r = ('', 1031 * MiB, nbytes, 516 * MiB)[:VALUES]
        if holder is not None:
            holder.append(False)
            holder.append(r)
        return r
    return call
for k_ in [k for k in wr._lend_hints if k[0] == 'w' and k[3] == (200 * MiB).bit_length()]:
    wr._lend_hints.pop(k_, None)
reset(10000 * MiB)
for _ in range(3):
    band_one(200 * MiB, codec='lz4', call=lz4_call)
reset(1100 * MiB)
runs, err = band_one(200 * MiB, codec='zstd')
given = [n for _, n, ok in asks if ok]
band['B5 another codec\'s hint'] = {'runs': runs, 'error': err[:60], 'given': given, 'codec in key': HAS_CODEC,
                                    'ok': len(runs) == 1 and not err and all(g >= BP >> 20 for g in given)}
for k_ in set(wr._lend_hints) - band_keys:
    wr._lend_hints.pop(k_, None)
for k_, v_ in band.items():
    res['band ' + k_] = v_
reset(10 * NEED)
# 7. after a wait in line the call's own checks run again: a capture begun meanwhile raises their error, nothing taken
reset(NEED)
class Capturing(Exception):
    pass
seen = {'n': 0}
def recheck():
    seen['n'] += 1
    raise Capturing('the stream is being captured (a stand-in)')
ta = threading.Thread(target=lent, args=('first', T()), kwargs={'hold': 1.0}); ta.start()
time.sleep(0.5)
rb = lent('checked', T(), recheck=recheck)
ta.join(30)
t = wr._lend_turn(0)
res['recheck'] = {'got': rb, 'seen': seen['n'], 'ok': rb[0] == 0 and 'Capturing' in rb[1] and seen['n'] == 1 and not t.queue and not t.flying
                  and starts('checked') == []}
# 8. the pause after an error that says work may still run is per GPU, and ends once the library says that GPU is clear
# (since L6: asked at admit; the work ends after the call on GPU 0 that finds it still set aside)
reset(10 * NEED)
r_lost = lent('lost', T(0), lost=True)
asks.clear(); lent('gpu1', T(1)); other_gpu = [a for a in asks if a[2]]
asks.clear(); lent('gpu0', T(0)); paused = list(asks); s0 = starts('gpu0')
aside[0] = 0
asks.clear(); lent('gpu0 again', T(0)); after = [a for a in asks if a[2]]
res['pause'] = {'lost': r_lost, 'gpu1': other_gpu, 'gpu0': (paused, s0), 'after': after,
                'ok': 'may still' in r_lost[1] and len(other_gpu) == 1 and paused == [] and s0 == [('gpu0', 0)] and len(after) == 1
                and 0 not in wr._lend_lost}
for h in wr._kept_after_lost_work:
    free(h.m, h)
wr._kept_after_lost_work.clear()
# 9. who lends to memory known only by its interface
reset(10 * NEED, 10 * NEED)
devs = {'n': 0}
def dev_of(mem):
    devs['n'] += 1
    return 0
wr._lend_device_of = dev_of
wr._lend_lenders.clear(); wr._lend_boot.clear()
none = wr._Lend(Cai(), 'r', 64 * MiB, 0)
wr._lend_lenders[0] = ('cupy',)
one = wr._Lend(Cai(), 'r', 64 * MiB, 0)
wr._lend_lenders[0] = ('torch', 'cupy')
both = wr._Lend(Cai(), 'r', 64 * MiB, 0)
tensor_chain = wr._Lend(T(), 'r', 64 * MiB, 0).chain
cupy_chain = wr._Lend(C(), 'r', 64 * MiB, 0).chain
res['who'] = {'none': none.mode, 'one': one.chain, 'both': both.chain, 'tensor': tensor_chain, 'cupy': cupy_chain,
              'imported': [m for m in ('torch', 'cupy') if m in sys.modules],
              'ok': none.mode == -1 and one.chain == ('cupy',) and both.chain == ('torch', 'cupy') and tensor_chain == ('torch', 'cupy')
              and cupy_chain == ('cupy', 'torch') and not any(m in sys.modules for m in ('torch', 'cupy'))}
# 10. a small call decided by one lookup: no lenders, no limit asked, and its memory's device looked for once (whether
# anything is cached is asked for that GPU, not for the one its kind was first found small on)
small_key = ('r', 'torch', 0, (1 * MiB).bit_length())
wr._lend_hints[small_key] = [1, 2 * MiB, 0, 0, 0]
looks = {'boot': 0, 'wait': 0}
_boot, _wait = wr._lend_bootstrap, wr._lend_wait_seconds
wr._lend_bootstrap = lambda d: (looks.__setitem__('boot', looks['boot'] + 1), _boot(d))[1]
wr._lend_wait_seconds = lambda k, n: (looks.__setitem__('wait', looks['wait'] + 1), _wait(k, n))[1]
modes = []
def bind_args(a, k):
    # (a stand-in binding's lend, ptr, bytes, holder, keep, kept: by keyword through 1.9.0's wrapper, positional since)
    if 'holder' in k:
        return tuple(a[-3:]) + (k['holder'], k['keep'], k['kept'])
    return tuple(a[-6:])
def small_bind(*a, **k):
    lend, ptr, nb, holder, keep, kept = bind_args(a, k)
    modes.append(lend)
    holder.append(None)
    r = ('', 2 * MiB, 0)
    holder.append(False)
    holder.append(r)
    return r
class Cai1M:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (512, 1024), 'typestr': '<u2', 'version': 3}
_rb0, _nv0 = wr.pybind11_read_zarr_gpu, wr._find_nvcomp
wr.pybind11_read_zarr_gpu, wr._find_nvcomp = small_bind, (lambda: None)
for i in range(3):
    wr._read_gpu([('none.zarr', None, None, Cai1M())], None, 1, None)
d_after = devs['n']
for i in range(20):
    wr._read_gpu([('none.zarr', None, None, Cai1M())], None, 1, None)
wr.pybind11_read_zarr_gpu, wr._find_nvcomp = _rb0, _nv0
res['small'] = {'modes': sorted(set(modes)), 'device lookups': (d_after, devs['n']), 'looks': looks,
                'ok': set(modes) == {1} and devs['n'] == d_after + 20 and looks == {'boot': 0, 'wait': 0}}
wr._lend_bootstrap, wr._lend_wait_seconds = _boot, _wait
# 12. a call's outcome as the binding reports it: KeyboardInterrupt once a clean result is stored gives the block back;
# once a result that says work may still run is stored keeps it; with the marker alone (entered, outcome not known: an
# interrupt or an error converting the result) keeps it; before the marker (not entered), or an argument the binding
# refuses, gives it back and keeps nothing. GPU 0 is paused where the block is kept (the stored outcome says the work may
# still run, or the marker alone), and the block entered for its release only where that outcome says so (I1)
reset(10 * NEED)
wr._lend_lost.clear()
del wr._lend_kept[:]
ended = {}
for how, lost_, want_kept in (('interrupt', False, 0), ('interrupt', True, 1), ('interrupt-before', False, 0), ('entered', False, 1),
                              ('convert', False, 1), ('argument', False, 0)):
    kept0 = len(wr._kept_after_lost_work)
    entries0 = len(wr._lend_kept)
    try:
        lent(f'ends {how} {lost_}', T(), ends=how, lost=lost_)
        got = 'no exception'
    except KeyboardInterrupt:
        got = 'KeyboardInterrupt'
    except UnicodeDecodeError:
        got = 'UnicodeDecodeError'
    kept = wr._kept_after_lost_work[kept0:]
    paused12, entered12 = 0 in wr._lend_lost, len(wr._lend_kept) - entries0
    ended[f'{how}{" (work may run)" if lost_ else ""}'] = (got, len(kept), used['torch'] >> 20, paused12, entered12,
                                                           len(kept) == want_kept and used['torch'] == want_kept * NEED and
                                                           paused12 == bool(want_kept) and entered12 == int(lost_))
    for h in kept:
        free(h.m, h)
    del wr._kept_after_lost_work[kept0:]
    del wr._lend_kept[entries0:]
    wr._lend_lost.clear()
res['ends'] = {'got': ended, 'ok': all(v[-1] for v in ended.values())}
# 14. a read's outs and a write's data, by how their binding ended once called: kept once it entered the library and its
# outcome is not known (the marker alone, after an interrupt or an error converting its result) or its result says work
# may still run; not after a clean result, nor before it entered (an interrupt before the marker, an argument it
# refused); the same with CPPZARR_GPU_LEND=0
class Mem:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (8, 8, 8), 'typestr': '<u2', 'version': 3,
                                         'strides': None}
        self.shape, self.ndim, self.dtype = (8, 8, 8), 3, __import__('numpy').dtype('<u2')
def binding(how):
    def b(*a, **k):
        _, _, _, holder, keep_, kept_ = bind_args(a, k)
        k = {'holder': holder, 'keep': keep_, 'kept': kept_}
        if how == 'argument':
            raise RuntimeError('out must have the shape of the region read (a stand-in)')
        if how == 'interrupt-before':
            raise KeyboardInterrupt
        holder.append(None)
        if how == 'entered':
            raise KeyboardInterrupt
        if how == 'convert':
            raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'a stand-in')
        # (as the real bindings: what keep holds into kept when the work may still run, then that outcome, then the
        # result; the interrupt as the binding returns)
        if how == 'interrupt-lost':
            k['kept'].extend(k['keep'])
        holder.append(how == 'interrupt-lost')
        holder.append(('GPU: the GPU did not finish this read within 1 s: its work may still write into out'
                       if how == 'interrupt-lost' else '', 1, 0))
        raise KeyboardInterrupt
    return b
_rb, _wb, _nv = wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp
wr._find_nvcomp = lambda: None
wr._lend_lenders.clear()
outs, tdir = {}, __import__('tempfile').mkdtemp()
want_outs = {'interrupt-before': False, 'entered': True, 'convert': True, 'interrupt-lost': True, 'interrupt': False, 'argument': False}
for how, lend0 in [(h, False) for h in want_outs] + [('interrupt-lost', True), ('entered', True), ('interrupt', True)]:
    wr.pybind11_read_zarr_gpu = wr.pybind11_write_zarr_gpu = binding(how)
    if lend0:
        os.environ['CPPZARR_GPU_LEND'] = '0'
    wr._lend_off = None
    for what in ('read', 'write'):
        m = Mem()
        k0 = len(wr._kept_after_lost_work)
        try:
            if what == 'read':
                wr._read_gpu([(os.path.join(tdir, 'none.zarr'), None, None, m)], None, 1, None)
            else:
                wr.write_zarr(os.path.join(tdir, 'w.zarr'), m, chunks=[8, 8, 8])
            g = 'no exception'
        except KeyboardInterrupt:
            g = 'KeyboardInterrupt'
        except Exception as e:
            g = type(e).__name__
        outs[f'{what} {how}{" LEND=0" if lend0 else ""}'] = (g, any(x is m for x in wr._kept_after_lost_work[k0:]))
        del wr._kept_after_lost_work[k0:]
    os.environ['CPPZARR_GPU_LEND'] = '1'
    wr._lend_off = None
wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp = _rb, _wb, _nv
res['outs kept'] = {'got': outs, 'ok': all(v[1] == want_outs[k.split(' ')[1]] for k, v in outs.items())}
# 16. the lean call path: through _read_gpu and write_zarr with stand-in bindings and stand-in tensors (no GPU): A1 a
# kind found small after two calls: its third call makes no _Lend and calls the binding once, lend 1, no block; A2
# CPPZARR_GPU_LEND read once a process (_lend_env), until _lend_off is set to None; A3 a small call that fails "Not
# enough GPU memory" runs once more lent (lend 1, then 0 with a block); A4 a small call that needed 64 MiB or more makes
# its kind's next call go through _Lend, and one that needed less does not call _lend_learn; A5 a kind small on device 0
# is small on device 1; A6 write_zarr reads the data's interface once, twice when _gpu_ready copies it
reset(10 * NEED)
wr._lend_lenders.clear()
wr._lend_lost.clear()
class TT:
    __module__ = 'torch'
    is_cuda = True
    def __init__(self, dev=0, shape=(64, 64, 64), strides=None):
        self.device, self.dtype, self.shape, self.ndim = Dev(dev), 'torch.uint16', shape, len(shape)
        self._st = strides if strides is not None else (shape[1] * shape[2], shape[2], 1)
    def stride(self):
        return self._st
    def data_ptr(self):
        return 1 << 31
    def contiguous(self):
        return TT(self.device.index, self.shape)
lean_calls, lean = [], {'need': 2 * MiB, 'fail': 0}
def lean_bind(*a, **k):
    lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
    lean_calls.append((lend, ptr))
    lean['bytes'] = nb
    holder.append(None)
    if lean['fail']:
        lean['fail'] -= 1
        r = ('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): a stand-in', lean['need'], 0)
    else:
        r = ('', lean['need'], 0)
    holder.append(False)
    holder.append(r)
    return r
inits, learns, envs, cds = {'n': 0}, {'n': 0}, {'n': 0}, {'n': 0}
_init0, _learn0, _cd0 = wr._Lend.__init__, wr._lend_learn, wr._cuda_data
def init_counted(self, *a, **k):
    inits['n'] += 1
    _init0(self, *a, **k)
def learn_counted(*a, **k):
    learns['n'] += 1
    return _learn0(*a, **k)
def cd_counted(a):
    cds['n'] += 1
    return _cd0(a)
saved_l = (wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of,
           getattr(wr, '_lend_env', None))
wr.pybind11_read_zarr_gpu = wr.pybind11_write_zarr_gpu = lean_bind
wr._find_nvcomp = lambda: None
wr._check_current_stream = lambda a, what: None
wr._stream_of = lambda a, what='out': None
# (the library's stream check of out's library, asked directly for tensors since the trims; put back after block 19)
_check_library_stream0 = wr._check_library_stream
wr._check_library_stream = lambda module, device, what, mem=None: None
wr._Lend.__init__, wr._lend_learn, wr._cuda_data = init_counted, learn_counted, cd_counted
ldir = __import__('tempfile').mkdtemp()
def rd(mem):
    wr._read_gpu([(os.path.join(ldir, 'none.zarr'), None, None, mem)], None, 1, None)
def wt(mem, name='w.zarr'):
    wr.write_zarr(os.path.join(ldir, name), mem, chunks=[64, 64, 64])
lres = {}
def lean_check(name, f):
    try:
        lres[name] = f()
    except Exception as e:
        lres[name] = {'error': f'{type(e).__name__}: {e}'[:300], 'ok': False}
def a1():
    got = {}
    for what, call in (('read', rd), ('write', wt)):
        for i in range(2):
            call(TT())
        inits['n'] = 0
        del lean_calls[:]
        call(TT())
        got[what] = (inits['n'], list(lean_calls))
    return {'got': got, 'ok': all(v == (0, [(1, 0)]) for v in got.values())}
lean_check('A1 a small kind: no _Lend, one binding call lend 1', a1)
def a2():
    envs['n'] = 0
    env0 = wr._lend_env
    def env_counted():
        envs['n'] += 1
        return env0()
    wr._lend_env = env_counted
    try:
        wr._lend_off = None
        rd(TT()); rd(TT())
        once = envs['n']
        os.environ['CPPZARR_GPU_LEND'] = '0'
        del lean_calls[:]
        rd(TT())
        set_late = list(lean_calls)
        wr._lend_off = None
        del lean_calls[:]
        rd(TT())
        read_again = list(lean_calls)
    finally:
        os.environ['CPPZARR_GPU_LEND'] = '1'
        wr._lend_env = env0
        wr._lend_off = None
    return {'env reads': once, 'set after': set_late, 'after reset': read_again,
            'ok': once == 1 and set_late == [(1, 0)] and read_again == [(-1, 0)]}
lean_check('A2 CPPZARR_GPU_LEND read once a process', a2)
def a3():
    lean['fail'] = 1
    del lean_calls[:]
    rd(TT())
    lean['fail'] = 0
    return {'calls': lean_calls[:], 'ok': len(lean_calls) == 2 and lean_calls[0] == (1, 0) and lean_calls[1][0] == 0 and lean_calls[1][1] > 0}
lean_check('A3 a small call short of memory runs once more lent', a3)
def a4():
    sh = (64, 64, 32)
    for i in range(2):
        rd(TT(shape=sh))
    learns['n'] = 0
    for i in range(5):
        rd(TT(shape=sh))
    quiet = learns['n']
    lean['need'] = 100 * MiB
    rd(TT(shape=sh))
    lean['need'] = 2 * MiB
    inits['n'] = 0
    rd(TT(shape=sh))
    return {'learns by 5 small calls': quiet, '_Lend after a big need': inits['n'], 'ok': quiet == 0 and inits['n'] == 1}
lean_check('A4 a small call learns only from 64 MiB', a4)
def a5():
    sh = (64, 32, 32)
    for i in range(2):
        rd(TT(0, sh))
    inits['n'] = 0
    del lean_calls[:]
    rd(TT(1, sh))
    return {'inits': inits['n'], 'calls': lean_calls[:], 'ok': inits['n'] == 0 and lean_calls == [(1, 0)]}
lean_check('A5 a kind small on device 0 is small on device 1', a5)
def a6():
    cds['n'] = 0
    wt(TT(shape=(32, 32, 32)), 'a6.zarr')
    plain = cds['n']
    cds['n'] = 0
    # (PyTorch, asked for its device around the copy)
    sys.modules['torch'] = type(sys.implementation)(cuda=type(sys.implementation)(current_device=lambda: 0, _exchange_device=lambda d: 0, _maybe_exchange_device=lambda d: 0))
    try:
        wt(TT(shape=(32, 32, 32), strides=(0, 32, 1)), 'a6c.zarr')
    finally:
        del sys.modules['torch']
    copied = cds['n']
    return {'plain': plain, 'copied': copied, 'ok': plain == 1 and copied == 2}
lean_check('A6 write_zarr reads the data interface once', a6)
def a7():
    # (memory known only by its interface, no lender, torch or cupy in the process: decided inline, lend -1, no _Lend;
    # a lost read still pauses its GPU, as the slow path did)
    lenders7 = dict(wr._lend_lenders)
    wr._lend_lenders.clear()
    try:
        inits['n'] = 0
        del lean_calls[:]
        rd(Mem())
        wr.write_zarr(os.path.join(ldir, 'a7.zarr'), Mem(), chunks=[8, 8, 8])
        got = (inits['n'], list(lean_calls))
        def lost7(*a, **k):
            lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
            holder.append(None)
            r = ('GPU: the GPU did not finish this read within 1 s: its work may still write into out', 2 * MiB, 0)
            holder.append(True)
            holder.append(r)
            return r
        wr._lend_lost.clear()
        wr.pybind11_read_zarr_gpu = lost7
        try:
            rd(Mem())
            e7 = 'no error'
        except Exception as e:
            e7 = type(e).__name__
        finally:
            wr.pybind11_read_zarr_gpu = lean_bind
        paused7 = 0 in wr._lend_lost
        wr._lend_lost.clear()
        del wr._kept_after_lost_work[:]
        if hasattr(wr, '_lend_kept'):
            del wr._lend_kept[:]
    finally:
        wr._lend_lenders.update(lenders7)
    return {'_Lend made, binding calls': got, 'lost': (e7, paused7), 'imported': [m for m in ('torch', 'cupy') if m in sys.modules],
            'ok': got == (0, [(-1, 0), (-1, 0)]) and e7 != 'no error' and paused7}
lean_check('A7 interface-only memory with no lender: inline, lend -1', a7)
def a8():
    # A8 a region written into an existing array: its hint (and small key) kept by the array's codec, which the library
    # writes it with, not by cname (zstd by default): two arrays, blosc lz4 (v2) and blosc zstd in a v3 shard, each written
    # a region with the default cname
    import json as _json
    got = {}
    for name, meta, fname, want in (
            ('lz4v2.zarr', {'zarr_format': 2, 'shape': [64, 64, 64], 'chunks': [64, 64, 64], 'dtype': '<u2', 'order': 'C',
                            'fill_value': 0, 'filters': None, 'dimension_separator': '.',
                            'compressor': {'id': 'blosc', 'cname': 'lz4', 'clevel': 1, 'shuffle': 1, 'blocksize': 0}}, '.zarray', 'lz4'),
            ('zstdv3.zarr', {'zarr_format': 3, 'node_type': 'array', 'shape': [64, 64, 64], 'data_type': 'uint16', 'fill_value': 0,
                             'chunk_grid': {'name': 'regular', 'configuration': {'chunk_shape': [64, 64, 64]}},
                             'chunk_key_encoding': {'name': 'default', 'configuration': {'separator': '/'}},
                             'codecs': [{'name': 'sharding_indexed', 'configuration': {'chunk_shape': [32, 32, 32], 'codecs': [
                                 {'name': 'bytes', 'configuration': {'endian': 'little'}},
                                 {'name': 'blosc', 'configuration': {'cname': 'zstd', 'clevel': 1, 'shuffle': 'shuffle', 'typesize': 2, 'blocksize': 0}}],
                                 'index_codecs': [{'name': 'bytes', 'configuration': {'endian': 'little'}}, {'name': 'crc32c'}]}}]},
             'zarr.json', 'zstd')):
        d = os.path.join(ldir, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, fname), 'w') as f:
            _json.dump(meta, f)
        wr._lend_hints.clear(); wr._lend_small.clear()
        wr.write_zarr(d, TT(), start_coords=[0, 0, 0])
        keys = [k for k in list(wr._lend_hints) + list(wr._lend_small.values()) if k[0] == 'w']
        got[name] = {'keys': [list(map(str, k)) for k in keys], 'want': want}
    ok = all(v['keys'] and all(k[-1] == v['want'] for k in v['keys']) for v in got.values())
    return {'got': got, 'ok': ok}
lean_check('A8 a region of an existing array keyed by its codec', a8)
def a9():
    # A9 a read that no allocator has the memory for, by a library that refuses what is lent too little (error: also what is lent
    # nothing): a last call as with CPPZARR_GPU_LEND=0 (lend -1), whose values or error are the read's; the next 39 that call alone, but
    # for one that fails so, which asks as before; once the pause is over and the memory there, lent again, and no pause left. For a kind
    # that is lent, one kept small, and with the device's free memory known (then no second refused call)
    got, bad = {}, []
    word = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): '
    vain = getattr(wr, '_lend_vain', {})
    for small, known, error in [(s, k, e) for s in (False, True) for k in (False, True) for e in (False, True)]:
        sh, need = (64, 64, 8), 2 * MiB if small else NEED
        for d in (wr._lend_hints, wr._lend_small, wr._lend_starved, wr._lend_refused, wr._lend_tight, wr._lend_nothing, vain):
            d.clear()
        reset(10 * NEED)
        calls, short = [], {'on': False}
        def bind(*a, **k):
            lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
            calls.append((lend, nb > 0))
            holder.append(None)
            r = ((word + 'refused' if lend >= 0 else word + 'none lent', need, 0) if short['on'] and not nb and (lend >= 0 or error)
                 else ('', need, 0))
            holder.append(False)
            holder.append(r)
            return r
        def one():
            del calls[:]
            try:
                rd(TT(shape=sh))
                return ''
            except Exception as e:
                return str(e)
        wr.pybind11_read_zarr_gpu = bind
        free0 = wr._lend_free_memory
        wr._lend_free_memory = lambda chain, device: 1 * MiB if known else None
        try:
            one(), one()
            short['on'] = True
            budget['torch'] = 0
            first, seen = one(), list(calls)
            later = []
            for i in range(39):
                for mark in vain.values():
                    mark[0] = time.monotonic() + 1000
                later.append((one(), list(calls)))
            for mark in vain.values():
                mark[0] = 0.0
            budget['torch'] = 10 * NEED
            for d in (wr._lend_refused, wr._lend_tight):
                d.clear()
            again, lent = one(), list(calls)
        finally:
            wr._lend_free_memory = free0
            wr.pybind11_read_zarr_gpu = lean_bind
        end = word + 'none lent' if error else ''
        most = (2 if known else 3) + small
        ok = ((first.startswith(end) if error else first == '') and seen[-1] == (-1, False) and 1 < len(seen) <= most and
              all((x[0].startswith(end) and x[1][0] == x[1][-1] == (-1, False) and len(x[1]) <= most + 1) if error else
                  x == ('', [(-1, False)]) for x in later) and again == '' and lent[-1] == (0, True) and not vain and used['torch'] == 0)
        row = f'small {small} known {known} error {error}'
        got[row] = [first[-120:], seen, later[0], later[-1], again, lent, len(vain), ok]
        if not ok:
            bad.append(row)
    # (the pause: 50 times what was spent, up to a minute or, beside other calls, 5 s, or twice the last one up to 5 s;
    # once over, one read tries, the others go on)
    if hasattr(wr, '_lend_in_vain'):
        v = wr._lend_in_vain
        waits = []
        for spent, beside in ((0.001, False), (0.001, False), (0.02, False), (0.08, False), (0.001, False), (0.2, False), (3, False), (3, True)):
            v('k', spent, beside)
            waits.append(round(vain['k'][1], 3))
        # (and of eight at the same moment, one, longer where its own cost asks for more)
        for spent in (0.02,) * 7 + (0.03,):
            v('k2', spent, False, 0, 5.0)
        waits.append(round(vain['k2'][1], 3))
        paused = v('k')
        vain['k'][0] = 0.0
        tries = [v('k'), v('k'), v('other')]
        vain.clear()
        got['pause'] = [waits, paused, tries]
        if waits != [0.05, 0.1, 1.0, 4.0, 5.0, 10.0, 60.0, 5.0, 1.5] or [paused] + tries != [True, False, True, False]:
            bad.append('pause')
    reset(10 * NEED)
    return {'got': {k: got[k] for k in bad if k in got} or 'all', 'bad': bad, 'ok': not bad and 'pause' in got}
lean_check('A9 a read nobody lends to: a last call lending nothing, then that call alone', a9)
def a10():
    # A10 two threads in turns, one with large reads that are lent their block, one with small ones that are refused: the small ones ask
    # at first, once more after the first block given back, and then only by their own pause; after a loan of their own again so
    # (sizes of their own: W5's kind has learnt nothing yet)
    big, small, room = (64, 64, 64), (64, 64, 3), {'small': False}
    for d in (wr._lend_hints, wr._lend_small, wr._lend_starved, wr._lend_nothing):
        d.clear()
    reset(10 * NEED)
    def bind(*a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        large = threading.current_thread() is not me
        need = 3 * NEED if large else NEED
        holder.append(None)
        if large or room['small'] or lend < 0:
            r = ('', need, 0)
        else:
            time.sleep(0.02)
            r = ('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', need, 0)
        if not large:
            asked.append(lend >= 0)
        holder.append(False)
        holder.append(r)
        return r
    me, asked, got = threading.current_thread(), [], []
    go, done, stop = threading.Event(), threading.Event(), []
    def larger():
        while go.wait(30) and not stop:
            go.clear()
            rd(TT(shape=big))
            done.set()
    def one():
        del asked[:]
        rd(TT(shape=small))
        return any(asked)
    wr.pybind11_read_zarr_gpu = bind
    try:
        th = threading.Thread(target=larger)
        th.start()
        room['small'] = True
        # (both kinds' needs learnt)
        for _ in range(2):
            go.set(); done.wait(30); done.clear()
            one()
        for _ in range(2):
            room['small'] = False
            row = [one(), one()]
            for _ in range(12):
                go.set(); done.wait(30); done.clear()
                row.append(one())
            got.append(row)
            # (a loan of its own)
            room['small'] = True
            for v in getattr(wr, '_lend_vain', {}).values():
                v[0] = 0.0
            got.append([one(), len(getattr(wr, '_lend_vain', {}))])
    finally:
        stop.append(1)
        go.set()
        th.join(30)
        wr.pybind11_read_zarr_gpu = lean_bind
    want = [True, False, True] + [False] * 11
    reset(10 * NEED)
    return {'got': got, 'ok': got == [want, [True, 0]] * 2}
lean_check('A10 a larger block given back ends the pause of smaller reads once', a10)
def a11():
    # A11 8 threads whose reads are refused together make one read in vain: a pause of what one of them cost, not doubled 7 times
    for d in (wr._lend_hints, wr._lend_small, wr._lend_starved, wr._lend_nothing):
        d.clear()
    reset(0)
    noted, real, together = [], wr._lend_in_vain, threading.Barrier(8)
    def note(kind, spent=None, *a):
        if spent is not None:
            noted.append(spent)
        return real(kind, spent, *a)
    here = threading.local()
    def bind(*a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        holder.append(None)
        if not hasattr(here, 'met'):
            # (each has begun before the first is refused)
            here.met = together.wait(30)
        r = ('' if lend < 0 else 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', NEED, 0)
        holder.append(False)
        holder.append(r)
        return r
    wr.pybind11_read_zarr_gpu, wr._lend_in_vain = bind, note
    try:
        ths = [threading.Thread(target=lambda: rd(TT(shape=(64, 64, 3)))) for _ in range(8)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(30)
    finally:
        wr.pybind11_read_zarr_gpu, wr._lend_in_vain = lean_bind, real
    pause = [v[1] for v in wr._lend_vain.values()]
    reset(10 * NEED)
    return {'pause': pause, 'spent': noted, 'ok': len(noted) == 8 and len(pause) == 1 and pause[0] <= 50 * max(noted) + 1e-9}
lean_check('A11 reads refused together are one in vain', a11)
def a13():
    # A13 in the pause of its kind a read takes the short way: one library call, lend -1, and no _Lend; the slow path once it is over. For a
    # kind that is lent and one kept small, neither of another device
    got = {}
    for name, need in (('lent', NEED), ('small', 2 * MiB)):
        for d in (wr._lend_hints, wr._lend_small, wr._lend_starved, wr._lend_vain):
            d.clear()
        reset(10 * NEED)
        lean['need'] = need
        for i in range(2):
            rd(TT(shape=(64, 64, 3)))
        kind = ('r', TT, (64 * 64 * 3 * 2).bit_length())
        wr._lend_vain[(kind, 0)] = [time.monotonic() + 1000, 1000.0, 0, False, 0.0]
        row = got[name] = []
        for dev in (0, 0, 1):
            inits['n'] = 0
            del lean_calls[:]
            rd(TT(dev, (64, 64, 3)))
            row.append((inits['n'], [c[0] for c in lean_calls]))
        wr._lend_vain[(kind, 0)][0] = 0.0
        inits['n'] = 0
        rd(TT(shape=(64, 64, 3)))
        row.append((inits['n'], len(wr._lend_vain)))
    # (one that fails there as CPPZARR_GPU_STRICT refuses the CPU for nvCOMP's start asks all the same, and makes that call once)
    lean['need'] = NEED
    for d in (wr._lend_hints, wr._lend_small, wr._lend_vain):
        d.clear()
    reset(10 * NEED)
    for i in range(2):
        rd(TT(shape=(64, 64, 3)))
    wr._lend_vain[(('r', TT, (64 * 64 * 3 * 2).bit_length()), 0)] = [time.monotonic() + 1000, 1000.0, 0, False, 0.0]
    modes = []
    def strict(*a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        modes.append(lend)
        r = ('' if lend >= 0 else "GPU: CPPZARR_GPU_STRICT is set, and chunks of x: nvCOMP is not available (GPU memory is too short for nvCOMP's start "
             'on this GPU)', NEED, 0)
        holder.extend((None, False, r))
        return r
    wr.pybind11_read_zarr_gpu = strict
    try:
        rd(TT(shape=(64, 64, 3)))
    except Exception as e:
        modes.append(str(e)[:60])
    finally:
        wr.pybind11_read_zarr_gpu = lean_bind
    lean['need'] = 2 * MiB
    for d in (wr._lend_hints, wr._lend_small, wr._lend_vain):
        d.clear()
    reset(10 * NEED)
    return {'got': got, 'strict': modes, 'ok': modes == [-1, 0] and all(r[:2] == [(0, [-1])] * 2 and r[2][1] != [-1] and r[3] == (1, 0) for r in got.values())}
lean_check('A13 the short way in the pause of a read lent nothing', a13)
def a14():
    # A14 what a read made a last time as with CPPZARR_GPU_LEND=0 needed (the binding says 0 then; here a little, as if it said that) is not
    # remembered: once the memory is there, the next one asks for as much as if none had been refused. After one refusal and after 20 of
    # them, each followed by one in the pause (the short way), by a library that says nvCOMP's start is short of memory and by one that doesn't
    # The pause keeps the size too, which says what blocks given back end it: also of the first read of its kind
    got, sizes = {}, []
    word = 'GPU: Not enough GPU memory for this read (9 MiB more needed%s, 1 MiB free): refused'
    for start in (False, True):
        for often in (0, 1, 20):
            for d in (wr._lend_hints, wr._lend_small, wr._lend_starved, wr._lend_refused, wr._lend_tight, wr._lend_nothing, wr._lend_vain):
                d.clear()
            reset(10 * NEED)
            calls, short = [], {'on': False}
            def bind(*a, **k):
                lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
                calls.append((lend, nb))
                refused = short['on'] and lend >= 0 and nb < NEED
                r = (word % (" (4 MiB of it for nvCOMP's start on this GPU)" if start else '') if refused else '', NEED if lend >= 0 else 3 * MiB, 0)
                holder.extend((None, False, r))
                return r
            wr.pybind11_read_zarr_gpu = bind
            try:
                short['on'], budget['torch'] = True, 0
                rd(TT(shape=(64, 64, 8)))
                sizes.extend(v[2] for v in wr._lend_vain.values())
                short['on'], budget['torch'] = False, 10 * NEED
                for d in (wr._lend_hints, wr._lend_refused, wr._lend_vain):
                    d.clear()
                for i in range(2):
                    rd(TT(shape=(64, 64, 8)))
                short['on'], budget['torch'] = True, 0
                asked = []
                for i in range(often):
                    for mark in wr._lend_vain.values():
                        mark[0] = 0.0
                    for k in range(2):
                        del calls[:]
                        rd(TT(shape=(64, 64, 8)))
                        asked.append([c[0] for c in calls])
                for mark in wr._lend_vain.values():
                    mark[0] = 0.0
                budget['torch'] = 10 * NEED
                del calls[:]
                rd(TT(shape=(64, 64, 8)))
            except Exception as e:
                calls.append(repr(e)[:200])
            finally:
                wr.pybind11_read_zarr_gpu = lean_bind
            got[f'start {start}, refused {often}'] = [list(calls), all(x[-1] == -1 and len(x) > 1 for x in asked[::2]) and all(x == [-1] for x in asked[1::2]), asked[-2:]]
    for d in (wr._lend_hints, wr._lend_small, wr._lend_refused, wr._lend_vain):
        d.clear()
    reset(10 * NEED)
    return {'got': got, 'sizes': sizes, 'ok': sizes == [NEED] * 6 and all(g[0] == [(0, NEED)] and g[1] for g in got.values())}
lean_check('A14 a read refused a block, then served without one: the next is lent as much as before', a14)
def a15():
    # A15 where the system lets no process read its own memory (the header's switch) a read beside another thread is lent a block all the same: with 1 nothing looks at the threads before
    for d in (wr._lend_hints, wr._lend_small, wr._lend_starved, wr._lend_vain):
        d.clear()
    reset(10 * NEED)
    lean['need'] = NEED
    end = threading.Event()
    beside = threading.Thread(target=end.wait)
    beside.start()
    wr.pybind11_threads_why_not(1)
    try:
        for i in range(3):
            del lean_calls[:]
            rd(TT(shape=(64, 64, 3)))
    finally:
        wr.pybind11_threads_why_not(0)
        end.set()
        beside.join()
        lean['need'] = 2 * MiB
    lent, nb = lean_calls[:], lean['bytes']
    reset(10 * NEED)
    return {'lent': lent, 'bytes': nb, 'ok': len(lent) == 1 and lent[0][0] >= 0 and lent[0][1] != 0 and nb >= NEED}
lean_check('A15 CPPZARR_GPU_LEND=1 lends beside another thread where no process may read its own memory', a15)
(wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of) = saved_l[:5]
if saved_l[5] is not None:
    wr._lend_env = saved_l[5]
wr._Lend.__init__, wr._lend_learn, wr._cuda_data = _init0, _learn0, _cd0
for k_, v_ in lres.items():
    res['lean ' + k_] = v_
# 17. the give-back (case b): the library's words asking the call to give its allocators' caches back (stand-in bindings,
# no GPU). W1 the words for "zstd decompressor", then success: 2 library calls, no error, the device's whole memory
# asked once (refused), (0, 'zstd decompressor') noted; the same words later: called again, no second whole-device
# request. W2 the words, then "Not enough GPU memory" without them, then success: 3 library calls, no error (the words did
# not use up the run once more). W3 a GPU paused after lost work: called again, no request, nothing noted (and its run
# once more still to come). W4 "lz4 decompressor and snappy decompressor": both noted; the setup's words: one request, none 0.1 s later, one 1.1 s later.
# W5 a small call (lend 1) that gets the words: the give-back, then the call made again lent (lend 0). W6 16 threads x 50
# calls with give-backs of both kinds in the mix all end, the line empty, nothing for the collector
WORDS = ("; nvCOMP's {} has not started on this GPU, and its start takes memory from the GPU itself: a caller whose allocator caches GPU "
         "memory gives that back to the device and calls once more (asked once for this GPU)")
SETUP = ("; its setup takes memory from the GPU itself: a caller whose allocator caches GPU memory gives that back to the device and "
         "calls once more (asked at most once a second for this GPU)")
SIZED = 'GPU: Not enough GPU memory for this read (80 MiB more needed (70 MiB of it for nvCOMP\'s start on this GPU), 10 MiB free): stand-in'
SETUPERR = 'GPU: Not enough GPU memory for this read (3 MiB of GPU memory free, for its setup): stand-in'
TOTAL = 1 << 40
_total0 = getattr(wr, '_lend_total', None)
wr._lend_total = lambda m, device: TOTAL
gave = lambda: getattr(wr, '_lend_gave_back', set())
def seq_call(results, modes=None):
    # (a stand-in binding giving results in turn, the last one again once they are used up)
    left = list(results)
    def call(mode, ptr, nbytes, holder=None):
        if modes is not None:
            modes.append(mode)
        err = left.pop(0) if len(left) > 1 else left[0]
        r = (err, 4 * MiB, 0)
        if holder is not None:
            holder.append(None)
            holder.append(wr._work_may_run(err))
            holder.append(r)
        return r
    return call
def totals():
    return len([x for x in asks if x[1] == TOTAL >> 20])
def run_seq(results, mem=None, kind='r'):
    modes = []
    try:
        wr._lent_call(seq_call(results, modes), mem if mem is not None else T(), kind, 64 * MiB, 0)
        return modes, ''
    except Exception as e:
        return modes, f'{type(e).__name__}: {e}'[:200]
reset(10 * NEED)
wr._lend_lost.clear()
gres = {}
def g_check(name, f):
    try:
        gres[name] = f()
    except Exception as e:
        gres[name] = {'error': f'{type(e).__name__}: {e}'[:300], 'ok': False}
def w1():
    asks.clear()
    m1, e1 = run_seq([SIZED + WORDS.format('zstd decompressor'), ''])
    t1, g1 = totals(), (0, 'zstd decompressor') in gave()
    asks.clear()
    m2, e2 = run_seq([SIZED + WORDS.format('zstd decompressor'), ''])
    return {'first': (m1, e1, t1, g1), 'later': (m2, e2, totals()),
            'ok': len(m1) == 2 and not e1 and t1 == 1 and g1 and len(m2) == 2 and not e2 and totals() == 0}
g_check('W1 the words: called again after the give-back, once', w1)
def w2():
    asks.clear()
    m, e = run_seq([SIZED + WORDS.format('deflate decompressor'), 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', ''])
    return {'modes': m, 'error': e, 'ok': len(m) == 3 and not e}
g_check('W2 the words are not the run once more', w2)
def w3():
    asks.clear()
    wr._lend_lose(5)
    # (its work still set aside there, as the library would say: since L6 a pause the library says is clear no longer
    # holds the give-back back, H6)
    aside[5] = 1
    try:
        m, e = run_seq([SIZED + WORDS.format('gzip decompressor'), 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', ''])
    finally:
        wr._lend_lost.clear()
        aside.pop(5, None)
    return {'modes': m, 'error': e, 'totals': totals(), 'noted': (0, 'gzip decompressor') in gave(),
            'ok': len(m) == 3 and not e and totals() == 0 and (0, 'gzip decompressor') not in gave()}
g_check('W3 a GPU paused after lost work: no give-back', w3)
def w4():
    asks.clear()
    m, e = run_seq([SIZED + WORDS.format('lz4 decompressor and snappy decompressor'), ''])
    both = (0, 'lz4 decompressor') in gave() and (0, 'snappy decompressor') in gave()
    asks.clear()
    s1 = run_seq([SETUPERR + SETUP, ''])
    t1 = totals()
    time.sleep(0.1)
    s2 = run_seq([SETUPERR + SETUP, ''])
    t2 = totals()
    time.sleep(1.1)
    s3 = run_seq([SETUPERR + SETUP, ''])
    t3 = totals()
    return {'kinds': (m, e, both), 'setup': [(len(s[0]), s[1]) for s in (s1, s2, s3)], 'totals': (t1, t2, t3),
            'ok': len(m) == 2 and not e and both and all(len(s[0]) == 2 and not s[1] for s in (s1, s2, s3)) and (t1, t2, t3) == (1, 1, 2)}
g_check('W4 two kinds noted; the setup once a second', w4)
def w4k():
    # the library's kernels without memory: the caches given back once and the call made again; without success its error, after no more than that;
    # none within the second after one, none while its GPU is paused, none for another error
    out = {}
    for i, k in enumerate(('GPU: cuModuleGetFunction: out of memory', 'GPU: The GPU kernels could not be loaded (out of memory): x')):
        for name, results in (('served', [k, '']), ('short', [k])):
            wr._lend_setup_gave.clear()
            asks.clear()
            m, e = run_seq(results)
            out[f'{name} {i}'] = (len(m), k in e, totals())
        m, e = run_seq([k, ''])
        out[f'again {i}'] = (len(m), k in e, totals())
    wr._lend_setup_gave.clear()
    asks.clear()
    wr._lend_lose(5)
    aside[5] = 1
    try:
        m, e = run_seq([k, ''])
    finally:
        wr._lend_lost.clear()
        aside.pop(5, None)
    out['paused'] = (len(m), k in e, totals())
    m, e = run_seq(['GPU: cuModuleGetFunction: named symbol not found', ''])
    out['other'] = (len(m), 'named symbol' in e, totals())
    # (a give-back that takes more than a second, and a call made again that does: its call's only one all the same, and no block is asked for
    # beside it: it would take of the kernels' memory. The wrapper's clock goes on by 2 s in each, nothing waits)
    wr._lend_setup_gave.clear()
    asks.clear()
    real, clock, ahead = wr._Lend.caches_back, wr.time, [0.0]
    class Later:
        monotonic = staticmethod(lambda: clock.monotonic() + ahead[0])
        def __getattr__(self, name):
            return getattr(clock, name)
    def slow(self):
        real(self)
        ahead[0] += 2
    slow_modes = []
    def slow_call(mode, ptr, nbytes, holder):
        slow_modes.append(mode)
        ahead[0] += 2
        r = (k, 4 * MiB, 0)
        holder.extend((None, False, r))
        return r
    wr._Lend.caches_back, wr.time = slow, Later()
    try:
        wr._lent_call(slow_call, T(), 'r', 64 * MiB, 0)
        e = ''
    except Exception as x:
        e = str(x)
    finally:
        wr._Lend.caches_back, wr.time = real, clock
    out['slow'] = (len(slow_modes), k in e, totals(), len(asks))
    # (within the second after a give-back: made again, as another call may have made it, and no allocator asked for anything)
    wr._lend_setup_gave[0] = time.monotonic()
    asks.clear()
    m, e = run_seq([k])
    out['soon'] = (len(m), k in e, len(asks))
    # (first calls of some threads that all found no memory: one gives the caches back, all are served, by a call made again with no block. The
    # give-back takes 30 ms and only its end frees the memory; a call made before that finds none again.
    # hold 'line': the first that is to give the caches back is held before it stands in the line until another that failed is first there;
    # 'look': two that failed are held together where they look whether one is to be made; 'interrupt': the first give-back is interrupted,
    # which its caller gets, and the other call makes its own)
    def together(n, hold=None):
        wr._lend_setup_gave.clear()
        asks.clear()
        failed, looked, emptied, stands = set(), set(), threading.Event(), threading.Event()
        met, pair, gate, ends, repeats, held = threading.Barrier(n), threading.Barrier(2), threading.Lock(), [], [], []
        saved = wr._Lend.caches_back, wr._Lend.line_up, wr._Lend.checked, wr._lend_any_paused
        def back(self):
            if hold == 'interrupt' and gate.acquire(False):
                time.sleep(0.03)
                raise KeyboardInterrupt
            saved[0](self)
            time.sleep(0.03)
            emptied.set()
        def line_up(self, *a, **kw):
            if hold == 'line' and self.give_back is not None and gate.acquire(False):
                held.append(stands.wait(5))
            return saved[1](self, *a, **kw)
        def checked(self):
            if threading.get_ident() in failed:
                stands.set()
            return saved[2](self)
        def any_paused():
            me = threading.get_ident()
            if hold == 'look' and me in failed and me not in looked:
                looked.add(me)
                try:
                    pair.wait(5)
                    held.append(True)
                except threading.BrokenBarrierError:
                    held.append(False)
            return saved[3]()
        def call(mode, ptr, nbytes, holder):
            me = threading.get_ident()
            served = me in failed and emptied.is_set()
            if me in failed:
                repeats.append((ptr, nbytes))
            else:
                failed.add(me)
                met.wait(30)
            r = ('' if served else k, 4 * MiB if served else 0, 0)
            holder.extend((None, False, r))
            return r
        def first_call():
            try:
                wr._lent_call(call, T(), 'r', 64 * MiB, 0)
                ends.append('')
            except BaseException as e:
                ends.append(f'{type(e).__name__}: {e}'[:60])
        wr._Lend.caches_back, wr._Lend.line_up, wr._Lend.checked, wr._lend_any_paused = back, line_up, checked, any_paused
        try:
            ths = [threading.Thread(target=first_call) for _ in range(n)]
            for t in ths:
                t.start()
            for t in ths:
                t.join(60)
        finally:
            wr._Lend.caches_back, wr._Lend.line_up, wr._Lend.checked, wr._lend_any_paused = saved
        return ends.count(''), sorted(ends)[ends.count(''):], totals(), repeats, held
    out['threads'] = together(4)
    out['threads, the first held before the line'] = together(4, 'line')
    out['threads, two held as they look'] = together(2, 'look')
    out['threads, the first interrupted'] = together(2, 'interrupt')
    want = {'paused': (1, True, 0), 'other': (1, True, 0), 'slow': (2, True, 1, 1), 'soon': (2, True, 0), 'threads': (4, [], 1, [(0, 0)] * 4, []),
            'threads, the first held before the line': (4, [], 1, [(0, 0)] * 4, [True]),
            'threads, two held as they look': (2, [], 1, [(0, 0)] * 2, [True, True]),
            'threads, the first interrupted': (1, ['KeyboardInterrupt: '], 1, [(0, 0)], [])}
    for i in range(2):
        want.update({f'served {i}': (2, False, 1), f'short {i}': (2, True, 1), f'again {i}': (2, False, 1)})
    return {'got': out, 'ok': out == want}
g_check('W4k the kernels without memory: the caches given back once', w4k)
def w5():
    saved5 = (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of)
    calls5 = []
    plan5 = {'left': []}
    def bind5(*a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        calls5.append(lend)
        err = plan5['left'].pop(0) if plan5['left'] else ''
        r = (err, 2 * MiB, 0)
        holder.append(None)
        holder.append(False)
        holder.append(r)
        return r
    wr.pybind11_read_zarr_gpu, wr._find_nvcomp = bind5, (lambda: None)
    wr._check_current_stream = lambda a, what: None
    wr._stream_of = lambda a, what='out': None
    try:
        # (a size class of its own: the lean checks' kinds have learnt other needs)
        sh = (8, 64, 64)
        for i in range(2):
            wr._read_gpu([(os.path.join(ldir, 'none.zarr'), None, None, TT(shape=sh))], None, 1, None)
        del calls5[:]
        asks.clear()
        plan5['left'] = [SIZED + WORDS.format('zstd compressor'), '']
        wr._read_gpu([(os.path.join(ldir, 'none.zarr'), None, None, TT(shape=sh))], None, 1, None)
        got = 'no error'
    except Exception as e:
        got = f'{type(e).__name__}: {e}'[:200]
    finally:
        wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of = saved5
    return {'lends': calls5[:], 'got': got, 'totals': totals(), 'ok': calls5 == [1, 0] and got == 'no error' and totals() == 1}
g_check('W5 a small call asked: given back, then lent', w5)
def w6():
    reset(3 * NEED, 2 * NEED)
    wr._lend_lenders[0] = ('torch', 'cupy')
    gc.collect()
    errs6 = []
    def worker6(i):
        rnd = random.Random(100 + i)
        for k in range(50):
            x = rnd.random()
            first = (SIZED + WORDS.format(rnd.choice(('zstd decompressor', 'lz4 compressor'))) if x < 0.1 else
                     SETUPERR + SETUP if x < 0.2 else '')
            mem = (T(), C())[rnd.randrange(2)]
            m, e = run_seq([first, ''], mem, 'rw'[k % 2])
            if e:
                errs6.append(e)
    th6 = [threading.Thread(target=worker6, args=(i,)) for i in range(16)]
    [t.start() for t in th6]; [t.join(120) for t in th6]
    alive6 = sum(t.is_alive() for t in th6)
    del th6
    t6 = wr._lend_turn(0)
    unreachable6 = gc.collect()
    return {'alive': alive6, 'errors': errs6[:3], 'left': (len(t6.queue), len(t6.flying), used['torch'], used['cupy']),
            'unreachable': unreachable6, 'ok': alive6 == 0 and not errs6 and not t6.queue and not t6.flying and
            used == {'torch': 0, 'cupy': 0} and unreachable6 == 0}
g_check('W6 16 threads x 50 calls with give-backs', w6)
# P1-P4 (the refusal audit prompted by the sibling library cpp-tiff's unbounded retry): a binding that fails the same way
# every time ends in a few library calls. P1 the sized error alone: the call, the run once more and a last one lending nothing, the error raised with
# the wrapper's note. P2 the sized error with the give-back words (a write): at most 9 calls. P3 the setup's words: at most
# 9. P4 a lent block the library refuses ("(GpuZarrScratch)"): the call and once more lending nothing (mode -1)
def p_seq(err, kind='r', limit=2.0):
    asks.clear()
    t0 = time.monotonic()
    # (no pause left of the one before: _lend_vain)
    getattr(wr, '_lend_vain', {}).clear()
    m, e = run_seq([err], T(), kind)
    return m, e, time.monotonic() - t0
def p1():
    m, e, s = p_seq('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x')
    return {'modes': m, 'error': e[:120], 'secs': round(s, 3),
            'ok': len(m) == 3 and m[-1] == -1 and e.startswith('_LibraryError: GPU: Not enough GPU memory') and 'ran it once more in its turn' in e and s < 2}
g_check('P1 the sized error every time: 3 library calls, the last lending nothing', p1)
def p2():
    m, e, s = p_seq(SIZED + WORDS.format('lz4 compressor'), 'w')
    return {'modes': m, 'error': e[:80], 'secs': round(s, 3), 'ok': 2 <= len(m) <= 9 and e.startswith('_LibraryError: GPU: Not enough') and s < 2}
def p_last():
    # (a write or a read with the sized error in its run in its turn too: a last run, lending nothing, out of the line; with
    # CPPZARR_GPU_STRICT=1 a write none, a read as well, whose values it may still bring)
    err = 'GPU: Not enough GPU memory for this write (9 MiB more needed, 1 MiB free, for its smallest part): x'
    got, was = {}, os.environ.pop('CPPZARR_GPU_STRICT', None)
    def go(kind, mend=True, nested=False):
        seen, me = [], threading.get_ident()
        def call(mode, ptr, nbytes, holder=None):
            t = wr._lend_turns.get(0)
            seen.append((mode, nbytes, len(t.flying) + len(t.queue) if t is not None else 0))
            r = ('' if mode < 0 and mend else err, 80 * MiB, 0)
            if holder is not None:
                holder.extend([None, False, r])
            return r
        asks.clear()
        getattr(wr, '_lend_vain', {}).clear()
        try:
            if nested:
                wr._lend_inside[me] = 1
            wr._lent_call(call, T(), kind, 80 * MiB, 0)
            return seen, ''
        except Exception as e:
            return seen, str(e)
        finally:
            if nested:
                wr._lend_inside.pop(me, None)
    try:
        got['works'], got['fails'], got['read'] = go('w'), go('w', False), go('r')
        got['read fails'] = go('r', False)
        # (made inside one of the wrapper's own requests of an allocator: one run, and that last one)
        inside = [go('w', nested=True), go('w', False, True), go('r', nested=True)]
        os.environ['CPPZARR_GPU_STRICT'] = '1'
        got['strict'], got['strict read'] = go('w'), go('r')
        inside.append(go('w', nested=True))
    finally:
        os.environ.pop('CPPZARR_GPU_STRICT', None)
        if was is not None:
            os.environ['CPPZARR_GPU_STRICT'] = was
    modes = {k: [x[0] for x in v[0]] for k, v in got.items()}
    nested = [([x[0] >= 0 for x in seen], e == '', not e or e.startswith(err)) for seen, e in inside]
    return {'got': {k: (v[0], v[1][:60]) for k, v in got.items()}, 'nested': [(s, e[:60]) for s, e in inside],
            'ok': nested == [([True, False], True, True), ([True, False], False, True), ([True], False, True), ([True], False, True)] and
            all(len(modes[k]) == 3 and modes[k][2] == -1 and min(modes[k][:2]) >= 0 for k in ('works', 'fails', 'read', 'read fails', 'strict read')) and
            len(modes['strict']) == 2 and min(modes['strict']) >= 0 and
            all(not got[k][1] and got[k][0][-1][1:] == (0, 0) for k in ('works', 'read', 'strict read')) and
            all(got[k][1].startswith(err) and 'ran it once more in its turn' in got[k][1] for k in ('fails', 'read fails', 'strict'))}
g_check('P1b a call no allocator has the memory for: a last run, lending nothing, also inside a request of an allocator', p_last)
g_check('P2 the give-back words every time: at most 9 library calls', p2)
def p3():
    m, e, s = p_seq(SETUPERR + SETUP)
    return {'modes': m, 'error': e[:80], 'secs': round(s, 3), 'ok': 2 <= len(m) <= 9 and e.startswith('_LibraryError: GPU: Not enough') and s < 5}
g_check('P3 the setup words every time: at most 9 library calls', p3)
def p4():
    # (a size class of its own, whose need is learnt by a call that worked: the next call is lent a block)
    reset(10 * NEED)
    seen = []
    def call4(mode, ptr, nbytes, holder=None):
        seen.append((mode, nbytes >> 20))
        r = ('GPU: the memory lent to this read is not device memory of its CUDA context (GpuZarrScratch): x', 300 * MiB, 0)
        if holder is not None:
            holder.append(None)
            holder.append(False)
            holder.append(r)
        return r
    def prime4(mode, ptr, nbytes, holder=None):
        r = ('', 300 * MiB, 0)
        if holder is not None:
            holder.append(None)
            holder.append(False)
            holder.append(r)
        return r
    # (its need learnt first, as a call of that size class that worked would have: the next one is lent a block)
    wr._lent_call(prime4, T(), 'r', 900 * MiB, 0)
    t0 = time.monotonic()
    try:
        wr._lent_call(call4, T(), 'r', 900 * MiB, 0)
        e = ''
    except Exception as x:
        e = f'{type(x).__name__}: {x}'[:200]
    s = time.monotonic() - t0
    wr._lend_unlendable.clear()
    return {'calls': seen, 'error': e[:80], 'secs': round(s, 3),
            'ok': len(seen) == 2 and seen[0][0] >= 0 and seen[0][1] > 0 and seen[1] == (-1, 0) and e.startswith('_LibraryError') and s < 2}
g_check('P4 a lent block refused every time: once more lending nothing', p4)
def p5():
    # (blocks of another CUDA context, from the allocator's cache, refused: the next call is lent one again, but after two in a row none any
    # more, for memory of that context alone)
    def calls5(bad, context=0):
        reset(10 * NEED)
        seen = []
        def call5(mode, ptr, nbytes, holder=None):
            seen.append(nbytes > 0)
            bad5 = nbytes and sum(seen) in bad
            r = ('GPU: The GPU memory lent to this read (GpuZarrScratch) is not on the GPU of the call\'s memory (another CUDA context)' if bad5 else '', 300 * MiB, 0)
            if holder is not None:
                holder.extend((None, False, r))
            return r
        # (its need learnt by P4)
        for _ in range(5):
            wr._lent_call(call5, T(), 'r', 900 * MiB, 0)
        return seen
    context_of, lend_in, primary = wr._lend_context_of, wr._lend_in, wr._primary_context
    # (the driver, where there is one, crashes when told to make a made-up context current)
    wr._lend_in = lambda context, f, *args: f(*args)
    # (the primary context, whichever it is: any other is lent nothing)
    wr._primary_context = lambda device: wr._lend_context_of(None)
    try:
        got = {}
        for name, bad in (('once', (1,)), ('not in a row', (1, 3)), ('twice', (1, 2))):
            wr._lend_misfits.clear()
            wr._lend_context_of = lambda mem: 7
            got[name] = calls5(bad)
        wr._lend_context_of = lambda mem: 8
        got['another context'] = calls5(())
    finally:
        wr._lend_context_of, wr._lend_in, wr._primary_context = context_of, lend_in, primary
        wr._lend_misfits.clear()
    return {**got, 'ok': got == {'once': [True, False] + [True] * 4, 'not in a row': [True, False, True, True, False, True, True], 'twice': [True, False] * 2 + [False] * 3,
                                 'another context': [True] * 5} and not wr._lend_unlendable}
g_check('P5 blocks of another CUDA context refused: none asked for after two in a row', p5)
def p6():
    # (a read with CPPZARR_GPU_STRICT=1 whose first run, in the pause of its kind, finds nvCOMP's start short of memory: the allocators
    # give their caches back all the same, and it works)
    reset(10 * NEED)
    getattr(wr, '_lend_vain', {})[(('r', T, (64 * MiB).bit_length()), 0)] = [time.monotonic() + 1000, 1000.0, 0, False, 0.0]
    seen = []
    def call6(mode, ptr, nbytes, holder=None):
        seen.append(mode)
        emptied = any(a[1] == TOTAL >> 20 for a in asks)
        r = ('' if emptied else "GPU: CPPZARR_GPU_STRICT is set, and chunks of x: nvCOMP is not available (GPU memory is too short for nvCOMP's start "
             'on this GPU (20 MiB free of the 56 MiB its first use there needs once))', 80 * MiB, 0)
        if holder is not None:
            holder.extend((None, False, r))
        return r
    try:
        wr._lent_call(call6, T(), 'r', 64 * MiB, 0)
        e = ''
    except Exception as x:
        e = f'{type(x).__name__}: {x}'
    getattr(wr, '_lend_vain', {}).clear()
    return {'modes': seen, 'error': e[:120], 'ok': e == '' and seen[0] == -1 and seen[-1] >= 0}
g_check('P6 a read in the pause that nvCOMP\'s start stops, with CPPZARR_GPU_STRICT=1: the caches given back all the same', p6)
def p7():
    # (a read nobody lends to, with the free memory known, makes its last run out of the line: another, whose block is there, doesn't wait)
    reset(10 * NEED)
    free7, wr._lend_free_memory = wr._lend_free_memory, lambda chain, device: MiB
    last, seen = threading.Event(), []
    def call7(mode, ptr, nbytes, holder=None):
        seen.append(mode)
        if mode < 0:
            last.set()
            time.sleep(1.5)
        r = ('' if mode < 0 else 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', 40 * NEED, 0)
        if holder is not None:
            holder.extend((None, False, r))
        return r
    try:
        for _ in range(2):
            lent('p7', T(), hold=0.0, nb=20 * MiB)
        th = threading.Thread(target=lambda: wr._lent_call(call7, T(), 'r', 3000 * MiB, 0))
        th.start()
        there = last.wait(20)
        t0 = time.monotonic()
        other = lent('p7', T(), hold=0.0, nb=20 * MiB)
        waited = time.monotonic() - t0
        th.join(30)
    finally:
        wr._lend_free_memory = free7
        getattr(wr, '_lend_vain', {}).clear()
    return {'modes': seen, 'other': other, 'waited': round(waited, 3), 'ok': there and seen == [0, -1] and other == (1, '') and waited < 0.7}
g_check('P7 the last run of a read nobody lends to is out of the line', p7)
if _total0 is not None:
    wr._lend_total = _total0
else:
    del wr._lend_total
for k_, v_ in gres.items():
    res['give back ' + k_] = v_
# 17b. nothing cached (the sibling library cpp-tiff's C24 design; stand-in bindings, no GPU): the bit 4 of lend
# (GpuZarrScratch::nothingCached) where every allocator of a call's chain on its GPU says it caches nothing there, a
# return with the give-back words not learnt, and the binding's fifth value (startShort). Each case on GPUs of its own.
# start 1: allocators that say 0: lend 4 on a first call, 5 on a small one (through _lent_call, and inline through
# _read_gpu); one that cannot say, or says 3 MiB: 0 and 1. start 2: calls lent a block send no bit; a block given back to
# the allocator clears the bit at once, seen by a call that holds none; a second later, 0 cached: set again for such a
# call; 20 small calls within a second ask the allocator once; after a refusal (which empties the cache) the next call
# asks again at once (the wrapper's own refresh). start 3: the words (needed
# 155 MiB) then the call again (32 MiB): the next call is small. start 4: two GPUs: a block given back on one leaves the
# other's bit. start 5: no call before start 1 sent the bit (the stand-in allocators cannot say what they cache there).
# start 6: a call sent the bit that took the CPU route for nvCOMP's start (startShort) while its allocator caches 8 MiB
# after all: the next call within the second is sent no bit. start 7: after the give-back words (the call sent the bit),
# the call made again is sent its mode without the bit. start 8: a kind found small on a GPU where nothing is cached,
# then small calls, inline, on another whose allocator caches 3 GiB: no bit there, read and write; a turn to the CPU for
# the start there looks at that GPU's caches at once; memory whose device cannot be found: no bit. start 9: an allocator
# whose cached figure falls to 0 while a block of it is out (PyTorch's only whole free segment, split): no bit from the
# call that holds the block. start 10: a kept "nothing cached" and a cache filled meanwhile: with CPPZARR_GPU_STRICT on
# (a number other than 0, as the library reads it) the next call looks again, no bit; else the bit as kept; a kept
# "caches" is used with it on too. start 11: memory of no known allocator on a GPU with no lender yet: both allocators
# of its chain asked, also when the kept answer covers one of them. start 12: a run once more whose CuPy pool has a room
# of exactly 0: its free blocks given back, no request made; one that cannot say its room is asked
sres = {}
bits_before = dict(bits)
creads_before = creads['n']
def s_check(name, f):
    try:
        sres[name] = f()
    except Exception as e:
        sres[name] = {'error': f'{type(e).__name__}: {e}'[:300], 'ok': False}
def cbind(results, lends):
    # (a stand-in binding: results (error, needed, startShort) in turn, the last one again; lends: the lend values sent)
    left = list(results)
    def call(mode, ptr, nbytes, holder=None):
        lends.append(mode)
        err, need, cpu = left.pop(0) if len(left) > 1 else left[0]
        r = (err, need, 0, need // 2, cpu)
        if holder is not None:
            holder.append(None)
            holder.append(wr._work_may_run(err))
            holder.append(r)
        return r
    return call
def clent(dev, results, lends, nb=64 * MiB):
    try:
        wr._lent_call(cbind(results, lends), T(dev), 'r', nb, 0)
        return ''
    except Exception as e:
        return f'{type(e).__name__}: {e}'[:200]
def s1():
    reset(10 * NEED)
    got = {}
    for dev, c in ((31, 0), (32, None), (33, 3 * MiB)):
        cached[('torch', dev)] = c
        lends = []
        errs = [clent(dev, [('', 2 * MiB, False)], lends) for _ in range(3)]
        got[str(c)] = (lends, errs)
    # (inline: _read_gpu with a stand-in binding and tensor, as block 16)
    saved1 = (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of, wr._check_library_stream, wr._lend_off)
    ilends = []
    def ibind(*a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        ilends.append(lend)
        holder.append(None)
        r = ('', 2 * MiB, 0, MiB, False)
        holder.append(False)
        holder.append(r)
        return r
    wr.pybind11_read_zarr_gpu, wr._find_nvcomp = ibind, (lambda: None)
    wr._check_current_stream = lambda a, what: None
    wr._stream_of = lambda a, what='out': None
    wr._check_library_stream = lambda module, device, what, mem=None: None
    wr._lend_off = False
    wr._lend_small.clear()
    cached[('torch', 34)] = 0
    try:
        for _ in range(4):
            rd(TT(34))
    finally:
        (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of, wr._check_library_stream,
         wr._lend_off) = saved1
    return {'got': got, 'inline': ilends,
            'ok': got['0'] == ([4, 5, 5], ['', '', '']) and got['None'] == ([0, 1, 1], ['', '', '']) and
                  got[str(3 * MiB)] == ([0, 1, 1], ['', '', '']) and ilends == [4, 5, 5, 5]}
s_check('start 1 the bit: 4 and 5 where nothing is cached, else 0 and 1', s1)
def s2():
    reset(10 * NEED)
    cached[('torch', 35)] = 0
    lends = []
    # (the first call learns 100 MiB, lent none: the bit; the second is lent a block of it: no bit; and gives it back:
    # a call that holds none (another kind's first), at once: no bit; the same a second later: the bit again, and lent a
    # block: none)
    e1 = clent(35, [('', 100 * MiB, False)], lends)
    e2 = clent(35, [('', 100 * MiB, False)], lends)
    e3 = clent(35, [('', 2 * MiB, False)], lends, 2 * MiB)
    time.sleep(1.05)
    e4 = clent(35, [('', 2 * MiB, False)], lends, 2 * MiB)
    e4 += clent(35, [('', 100 * MiB, False)], lends)
    # (20 small calls within a second: the allocator asked once)
    cached[('torch', 36)] = 0
    r0 = creads['n']
    lends2 = []
    for _ in range(20):
        clent(36, [('', 2 * MiB, False)], lends2)
    reads = creads['n'] - r0
    # (a refusal empties the cache: the next call looks again at once. 6 MiB cached first: no bit; a call that learns
    # 100 MiB; then the allocator has 10 MiB to give: refused, the cache emptied (0), and the call sent the bit)
    reset(10 * MiB)
    cached[('torch', 37)] = 6 * MiB
    lends3 = []
    e5 = clent(37, [('', 100 * MiB, False)], lends3)
    cached[('torch', 37)] = 0
    e6 = clent(37, [('', 100 * MiB, False)], lends3)
    refused = [x for x in asks if not x[2]]
    reset(10 * NEED)
    return {'given back': (lends, [e1, e2, e3, e4]), 'small reads': (lends2[:3], reads), 'refusal': (lends3, [e5, e6], len(refused)),
            'ok': lends == [4, 0, 0, 5, 0] and not any((e1, e2, e3, e4)) and set(lends2[1:]) == {5} and reads == 1 and
                  lends3 == [0, 4] and not e5 and not e6 and len(refused) >= 1}
s_check('start 2 cleared by a give, refreshed after a second and after a refusal', s2)
def s3():
    reset(10 * NEED)
    cached[('torch', 38)] = 0
    tot0 = getattr(wr, '_lend_total', None)
    wr._lend_total = lambda m, device: TOTAL
    lends = []
    try:
        e1 = clent(38, [(SIZED + WORDS.format('zstd decompressor'), 155 * MiB, False), ('', 32 * MiB, True)], lends)
        e2 = clent(38, [('', 32 * MiB, False)], lends)
    finally:
        if tot0 is not None:
            wr._lend_total = tot0
        else:
            del wr._lend_total
    return {'lends': lends, 'errors': [e1, e2], 'ok': not e1 and not e2 and len(lends) == 3 and lends[2] in (1, 5)}
s_check('start 3 a return with the give-back words is not learnt', s3)
def s4():
    reset(10 * NEED)
    cached[('torch', 39)] = 0
    cached[('torch', 40)] = 0
    l39, l40 = [], []
    clent(39, [('', 2 * MiB, False)], l39)
    clent(40, [('', 100 * MiB, False)], l40)
    clent(40, [('', 100 * MiB, False)], l40)
    # (GPU 40: lent none, the bit; lent a block, none; then a call that holds none, after the give: none)
    clent(40, [('', 2 * MiB, False)], l40, 2 * MiB)
    clent(39, [('', 2 * MiB, False)], l39)
    return {'gpu 39': l39, 'gpu 40': l40, 'ok': l39 == [4, 5] and l40 == [4, 0, 0]}
s_check('start 4 two GPUs: a give on one leaves the other\'s bit', s4)
def s6():
    reset(10 * NEED)
    cached[('torch', 41)] = 0
    lends = []
    e1 = clent(41, [('', 2 * MiB, False)], lends)
    # (the caller's own code fills the cache within the second; the next call, sent the bit as kept, takes the CPU
    # route for nvCOMP's start)
    cached[('torch', 41)] = 8 * MiB
    e2 = clent(41, [('', 2 * MiB, True)], lends)
    e3 = clent(41, [('', 2 * MiB, False)], lends)
    return {'lends': lends, 'errors': [e1, e2, e3], 'ok': lends == [4, 5, 1] and not any((e1, e2, e3))}
s_check('start 6 a turn to the CPU for the start looks at the caches at once', s6)
def s7():
    # (a call sent the bit whose return carries the give-back words: the call made again after the give-back is sent its
    # mode without the bit, though the allocator still says it caches nothing)
    reset(10 * NEED)
    cached[('torch', 42)] = 0
    tot0 = getattr(wr, '_lend_total', None)
    wr._lend_total = lambda m, device: TOTAL
    lends = []
    try:
        e1 = clent(42, [(SIZED + WORDS.format('zstd decompressor'), 155 * MiB, False), ('', 155 * MiB, False)], lends)
    finally:
        if tot0 is not None:
            wr._lend_total = tot0
        else:
            del wr._lend_total
    return {'lends': lends, 'errors': [e1], 'ok': not e1 and lends[:2] == [4, 0]}
s_check('start 7 the call made again after a give-back is sent no bit', s7)
def s8():
    reset(10 * NEED)
    saved8 = (wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of,
              wr._check_library_stream, wr._lend_off, wr._lend_device_of)
    sent8, short8 = [], [False]
    def bind8(*a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        sent8.append(lend)
        holder.append(None)
        r = ('', 2 * MiB, 0, MiB, short8[0])
        holder.append(False)
        holder.append(r)
        return r
    wr.pybind11_read_zarr_gpu = wr.pybind11_write_zarr_gpu = bind8
    wr._find_nvcomp = lambda: None
    wr._check_current_stream = lambda a, what: None
    wr._stream_of = lambda a, what='out': None
    wr._check_library_stream = lambda module, device, what, mem=None: None
    wr._lend_off = False
    got = {}
    try:
        for i, (what, call) in enumerate((('read', rd), ('write', wt))):
            a, b, c = 60 + 3 * i, 61 + 3 * i, 62 + 3 * i
            cached[('torch', a)], cached[('torch', b)], cached[('torch', c)] = 0, 3072 * MiB, 0
            wr._lend_small.clear()
            del sent8[:]
            for _ in range(3):
                call(TT(a))
            for _ in range(2):
                call(TT(b))
            # (GPU c: nothing cached, the bit; its cache filled; a turn to the CPU on the kept answer; then no bit)
            call(TT(c))
            cached[('torch', c)] = 8 * MiB
            short8[0] = True
            call(TT(c))
            short8[0] = False
            call(TT(c))
            got[what] = list(sent8)
        # (memory known only by its interface, small on GPU 66; then its device cannot be found)
        wr._lend_lenders[66] = ('torch',)
        cached[('torch', 66)] = 0
        wr._lend_device_of = lambda mem: 66
        wr._lend_small.clear()
        del sent8[:]
        for _ in range(3):
            rd(Cai1M())
        wr._lend_device_of = lambda mem: None
        rd(Cai1M())
        got['no device'] = list(sent8)
    finally:
        (wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of,
         wr._check_library_stream, wr._lend_off, wr._lend_device_of) = saved8
        wr._lend_lenders.pop(66, None)
        wr._lend_small.clear()
    return {'got': got, 'ok': got['read'] == got['write'] == [4, 5, 5, 1, 1, 5, 5, 1] and got['no device'] == [4, 5, 5, 1]}
s_check("start 8 a small call goes by its own memory's GPU, read and write, inline", s8)
def s9():
    reset(10 * NEED)
    cached[('torch', 43)] = 512 * MiB
    alloc0, free0 = wr._lend_alloc, wr._lend_free
    def alloc9(m, n, device, stream, *grant):
        r = alloc0(m, n, device, stream, *grant)
        cached[(m, device)] = 0
        return r
    def free9(m, held):
        free0(m, held)
        cached[(m, 43)] = 512 * MiB
    wr._lend_alloc, wr._lend_free = alloc9, free9
    lends, blocks = [], []
    try:
        errs = [clent(43, [('', 100 * MiB, False)], lends)]
        # (the kept answer let go out of date: the call with the block would look now)
        time.sleep(1.05)
        errs.append(clent(43, [('', 100 * MiB, False)], lends))
        blocks = [n for _, n, ok in asks if ok]
    finally:
        wr._lend_alloc, wr._lend_free = alloc0, free0
    return {'lends': lends, 'errors': errs, 'blocks': blocks, 'ok': lends == [0, 0] and not any(errs) and blocks == [100]}
s_check('start 9 a call that holds a block sends no bit', s9)
def s10():
    reset(10 * NEED)
    got, asked10 = {}, None
    try:
        for i, v in enumerate((None, '1', ' 2', '-1', '01', '0', '', 'x', '00')):
            d = 70 + i
            cached[('torch', d)] = 0
            lends = []
            os.environ.pop('CPPZARR_GPU_STRICT', None)
            clent(d, [('', 2 * MiB, False)], lends)
            cached[('torch', d)] = 8 * MiB
            if v is not None:
                os.environ['CPPZARR_GPU_STRICT'] = v
            clent(d, [('', 2 * MiB, False)], lends)
            got[str(v)] = lends
        # (on: a kept "caches" is used: 5 calls, the allocator asked once)
        os.environ['CPPZARR_GPU_STRICT'] = '1'
        cached[('torch', 79)] = 8 * MiB
        r0, lends = creads['n'], []
        for _ in range(5):
            clent(79, [('', 2 * MiB, False)], lends)
        asked10 = (creads['n'] - r0, lends)
    finally:
        os.environ.pop('CPPZARR_GPU_STRICT', None)
    on = ('1', ' 2', '-1', '01')
    return {'got': got, 'kept caches': asked10,
            'ok': all(v == ([4, 1] if k in on else [4, 5]) for k, v in got.items()) and asked10 == (1, [0, 1, 1, 1, 1])}
s_check('start 10 strict: a kept "nothing cached" is not used', s10)
def s11():
    reset(10 * NEED, 10 * NEED)
    boot0, of0 = wr._lend_bootstrap, wr._lend_device_of
    wr._lend_bootstrap = lambda device: ('torch', 'cupy')
    got = {}
    try:
        for d, first in ((44, False), (45, True)):
            wr._lend_device_of = lambda mem, d=d: d
            cached[('torch', d)], cached[('cupy', d)] = 0, 64 * MiB
            lends = []
            if first:
                # (a tensor's call first: the kept answer covers PyTorch's allocator alone)
                clent(d, [('', 2 * MiB, False)], lends)
            wr._lent_call(cbind([('', 2 * MiB, False)], lends), Cai(), 'r', 8 * MiB, 0)
            got[d] = (lends, wr._lend_lenders.get(d))
    finally:
        wr._lend_bootstrap, wr._lend_device_of = boot0, of0
    return {'got': got, 'ok': got == {44: ([0], None), 45: ([4, 0], None)}}
s_check('start 11 every allocator of the chain is asked, a lender yet or not', s11)
def s12():
    # (CuPy memory; the device has nothing free, by CuPy; the first run fails for want of 100 MiB, no words)
    free_dev0, free_all0, rooms0 = wr._lend_device_free, wr._lend_cupy_free_all, wr._lend_rooms
    wr._lend_device_free = lambda device: 0
    freed, got = [], {}
    wr._lend_cupy_free_all = lambda device: freed.append(device)
    try:
        for d, room in ((46, 0), (47, None)):
            reset(0, 0)
            del freed[:]
            wr._lend_rooms = lambda chain, device, room=room: {m: room for m in chain}
            lends = []
            wr._lent_call(cbind([('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', 100 * MiB, False),
                                 ('', 100 * MiB, False)], lends), C(d), 'r', 64 * MiB, 0)
            got[str(room)] = (list(asks), list(freed), len(lends))
    finally:
        wr._lend_device_free, wr._lend_cupy_free_all, wr._lend_rooms = free_dev0, free_all0, rooms0
    return {'got': got, 'ok': got == {'0': ([], [46], 2), 'None': ([('cupy', 100, False)], [], 2)}}
s_check("start 12 a CuPy pool with a room of exactly 0 is not asked", s12)
# start 13 to 15: the device's free memory (D), the allocator's cache (P, whole free chunks) and the library's rules for
# nvCOMP's start, modelled in MiB, as the library has them (gpureadzarr.cpp, checked against runs on a TITAN V): the start
# takes 56 of D; the GPU route needs W whole and g for its smallest part, the CPU route cw and c; a block holds a part or
# not at all, else the call's own buffers come from D. Where the start's room is looked for (due: a library run's
# number, or always): D holds the start and the call's own buffers: it starts; the start alone short: the words when
# they may be asked (once), else the CPU route; D holding the start and a lending call's buffers not beside it, or the
# buffers alone not fitting: the sized error that names the start. The allocator: a cached chunk that holds the request, else D,
# else its cache goes back to D (PyTorch) and once more, or it refuses; a block returned goes to the cache, not to D
class Model:
    def __init__(self, dev, m='torch', D=0, P=(), W=152, g=57, cw=31, c=7, asked=True, due=lambda n: True, started=False):
        self.dev, self.m, self.D, self.P = dev, m, D, list(P)
        self.W, self.g, self.cw, self.c = W, g, cw, c
        self.asked, self.due, self.started, self.runs, self.out = asked, due, started, 0, []
    def alloc(self, n, stream=0):
        n = -(-n // MiB)
        for again_ in (0, 1):
            fit = [x for x in self.P if x >= n]
            if fit:
                self.P.remove(min(fit))
                return (self.dev, n, min(fit))
            if self.D >= n:
                self.D -= n
                return (self.dev, n, n)
            self.empty()
        raise RuntimeError('CUDA out of memory (a model)')
    def give(self, held):
        self.P.append(held[2])
    def empty(self):
        self.D, self.P = self.D + sum(self.P), []
    def call(self, mode, ptr, nbytes, holder=None):
        block, D = nbytes >> 20, self.D
        n = self.runs
        self.runs += 1
        lending, asked_ = mode == 0, mode >= 0 and not mode & 4
        r = None
        word = 'GPU: Not enough GPU memory for this read '
        if not self.started and self.due(n):
            own = 0 if block >= self.g else self.g
            if D >= own + 56:
                self.D -= 56
                self.started = True
            elif own <= D and not (lending and asked_ and D >= 56):
                if asked_ and not self.asked:
                    self.asked = True
                    r = (f"{word}({own + 56} MiB more needed (56 MiB of it for nvCOMP's start on this GPU), {D} MiB free): x" +
                         WORDS.format('zstd decompressor'), self.W * MiB, 0, self.W * MiB, False)
            else:
                r = (f"{word}({own + 56} MiB more needed (56 MiB of it for nvCOMP's start on this GPU), {D} MiB free, for its "
                     "smallest part): x", self.W * MiB, 0, self.W * MiB, False)
        if r is None:
            whole, least = (self.W, self.g) if self.started else (self.cw, self.c)
            if block >= least or self.D >= least:
                r = ('', whole * MiB, 0, whole * MiB, not self.started)
            else:
                r = (f'{word}({least} MiB more needed, {self.D} MiB free, for its smallest part): x', whole * MiB, 0, whole * MiB, False)
            # (the sixth value, GpuZarrScratch's tight: it ran its parts one at a time, the device not holding them whole)
            r += (block < whole and self.D < whole,)
        self.out.append((mode, block, 'words' if WORDS[-30:] in r[0] else 'start' if '56 MiB of it' in r[0] else 'short' if r[0] else
                         'cpu' if r[4] else 'gpu'))
        if holder is not None:
            holder.append(None)
            holder.append(False)
            holder.append(r)
        return r
    def bind(self, *a, **k):
        lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
        return self.call(lend, ptr, nb, holder)
models = {}
class modelled:
    # (the wrapper's requests of the allocators answered by models[device], and its bindings by .cur)
    names = ('_lend_alloc', '_lend_free', '_lend_rooms', '_lend_cached', '_lend_total', '_lend_free_memory', '_lend_device_free',
             '_lend_cupy_free_all', 'pybind11_read_zarr_gpu', 'pybind11_write_zarr_gpu', '_find_nvcomp', '_check_current_stream',
             '_stream_of', '_check_library_stream', '_lend_off')
    def __enter__(self):
        self.was = {k: getattr(wr, k) for k in self.names if hasattr(wr, k)}
        def m_alloc(m, n, device, stream, *grant):
            return models[device].alloc(n, stream), 4096
        def m_free(m, held):
            models[held[0]].give(held)
        # (the wrapper's own, of a pool of the model's: a stand-in for the module, seen by nothing else)
        def m_free_all(device):
            class Pool:
                free_all_blocks = staticmethod(models[device].empty)
            class Got:
                __self__ = Pool
            fake = type(sys)('cupy')
            fake.cuda = type(sys)('cupy.cuda')
            space = type(sys.implementation)
            fake.cuda.Device, fake.cuda.driver = lambda d=device: space(id=d), space(ctxGetCurrent=lambda: 1)
            fake.cuda.get_allocator = lambda: Got
            sys.modules['cupy'] = fake
            try:
                self.was['_lend_cupy_free_all'](device)
            finally:
                del sys.modules['cupy']
        wr._lend_alloc, wr._lend_free, wr._lend_cupy_free_all = m_alloc, m_free, m_free_all
        wr._lend_rooms = lambda chain, device: {m: (models[device].D + sum(models[device].P)) * MiB for m in chain}
        wr._lend_cached = lambda m, device: sum(models[device].P) * MiB
        wr._lend_total = lambda m, device: TOTAL
        wr._lend_free_memory = lambda chain, device: models[device].D * MiB
        wr._lend_device_free = lambda device: models[device].D * MiB
        wr.pybind11_read_zarr_gpu = wr.pybind11_write_zarr_gpu = lambda *a, **k: self.cur.bind(*a, **k)
        wr._find_nvcomp = lambda: None
        wr._check_current_stream = lambda a, what: None
        wr._stream_of = lambda a, what='out': None
        wr._check_library_stream = lambda module, device, what, mem=None: None
        wr._lend_off = False
        wr._lend_small.clear()
        return self
    def __exit__(self, *e):
        for k in self.names:
            if k in self.was:
                setattr(wr, k, self.was[k])
            else:
                delattr(wr, k)
        wr._lend_small.clear()
        getattr(wr, '_lend_starved', {}).clear()
        getattr(wr, '_lend_tights', {}).clear()
class CC(TT):
    __module__ = 'cupy'
    def __init__(self, dev=0):
        TT.__init__(self, dev)
        self.__cuda_array_interface__ = {'data': (1 << 31, False), 'shape': self.shape, 'typestr': '<u2', 'version': 3, 'strides': None}
def m_run(env, model, mem, how):
    # (one call on model: 'read' and 'write' through _read_gpu and write_zarr, 'r' and 'w' through _lent_call; what the library was sent and
    # how each run ended, or the call's error)
    models[model.dev] = env.cur = model
    del model.out[:]
    model.runs = 0
    try:
        if how == 'read':
            rd(mem)
        elif how == 'write':
            wt(mem)
        else:
            wr._lent_call(model.call, mem, how, 64 * MiB, 0)
        return list(model.out)
    except Exception as e:
        return list(model.out) + [f'{type(e).__name__}: {str(e)[:70]}']
never = lambda n: False
def plant(d, n):
    # (a chunk of n MiB noted as given back to CuPy's pool on GPU d, on the default stream; starts 19 on note theirs by calls)
    if hasattr(wr, '_CupyBack'):
        b = wr._lend_cupy_back[(d, 0)] = wr._CupyBack()
        b.chunks.append(n * MiB)
    else:
        wr._lend_cupy_back[d] = __import__('collections').Counter({n * MiB: 1})
def planted(d):
    b = wr._lend_cupy_back.get((d, 0))
    return [] if b is None else [n >> 20 for n in b.chunks]
def s13():
    got, d = {}, 80
    with modelled() as env:
        for how in ('read', 'write'):
            for m, mem in (('torch', TT), ('cupy', CC)):
                # (a kind found small at ease (on GPU d and d + 1), then short: 11 MiB on the device, 152 in the cache, the
                # start not looked for; 4 calls; then GPU d + 1, at ease with a cache; then the start made; then 2 more)
                a, b = Model(d, m, D=500, due=never), Model(d + 1, m, D=500, P=[8], started=True, W=31, g=7)
                for _ in range(2):
                    m_run(env, a, mem(d), how)
                    m_run(env, b, mem(d + 1), how)
                a.D, a.P = 11, [152]
                plant(d, 152)
                wr._lend_nothing_stale(d)
                rows = [m_run(env, a, mem(d), how) for _ in range(4)]
                other = [m_run(env, b, mem(d + 1), how) for _ in range(3)]
                again_ = m_run(env, a, mem(d), how)
                a.started, a.W, a.g = True, 31, 7
                after = [m_run(env, a, mem(d), how) for _ in range(3)]
                got[f'{how} {m}'] = (rows, other, again_, after)
                # (the same failing for want of memory: 1 MiB on the device)
                a = Model(d + 2, m, D=500, due=never)
                for _ in range(2):
                    m_run(env, a, mem(d + 2), how)
                a.D, a.P = 1, [152]
                plant(d + 2, 152)
                wr._lend_nothing_stale(d + 2)
                got[f'{how} {m} failing'] = [m_run(env, a, mem(d + 2), how) for _ in range(3)]
                # (nothing cached: small all along)
                a = Model(d + 3, m, D=500, due=never)
                for _ in range(2):
                    m_run(env, a, mem(d + 3), how)
                a.D = 11
                got[f'{how} {m} nothing cached'] = [m_run(env, a, mem(d + 3), how) for _ in range(3)]
                d += 4
        # (the kinds lent beside a cache keep their marks, the one whose calls are lent and work too: see start 17; no other has one)
        left = sorted(k[1] for k in getattr(wr, '_lend_starved', {}) if k[1] >= 80)
    def ok(k, v):
        if k.endswith('nothing cached'):
            return v == [[(5, 0, 'cpu')]] * 3
        want = 31
        if k.endswith('failing'):
            # (what it needs, and no more: CuPy's pool cuts it from the chunk it was given back)
            return v == [[(1, 0, 'short'), (0, 31, 'cpu')]] + [[(0, 31, 'cpu')]] * 2
        rows, other, again_, after = v
        return (rows == [[(1, 0, 'cpu')]] + [[(0, want, 'cpu')]] * 3 and other == [[(1, 0, 'gpu')]] * 3 and again_ == [(0, want, 'cpu')] and
                after == [[(0, want, 'gpu')]] * 3)
    bad = [k for k, v in got.items() if not ok(k, v)]
    return {'bad': {k: got[k] for k in bad}, 'cases': len(got), 'marks left': left, 'ok': not bad and len(got) == 12 and left == [80, 82, 84, 86, 88, 90, 92, 94]}
s_check('start 13 a small kind short of GPU memory beside a cache is lent', s13)
def s14():
    got = {}
    with modelled() as env:
        for i, (m, mem) in enumerate((('torch', T), ('cupy', C))):
            d = 110 + 10 * i
            # (99 MiB free, 64 cached: the give-back leaves 163, a block of 152 would leave the start 11 of its 56)
            a = Model(d, m, D=99, P=[64], asked=False)
            got[f'{m} room'] = (m_run(env, a, mem(d), 'r'), a.started)
            # (no room for the start and the smallest part after it (32 + 38 against 30 + 56): as before, a block, no more runs)
            a = Model(d + 1, m, D=32, P=[38], W=30, g=30, cw=30, c=30, asked=False)
            got[f'{m} no room'] = (m_run(env, a, mem(d + 1), 'r'), a.started)
            # (what the start and the smallest part need not known, the first error being a call's with a block: none, then
            # its block after all)
            a = Model(d + 2, m, D=500, W=100, g=100, cw=100, c=100, started=True)
            m_run(env, a, mem(d + 2), 'r')
            a.D, a.P, a.started, a.asked = 5, [120], False, False
            plant(d + 2, 100)
            wr._lend_nothing_stale(d + 2)
            got[f'{m} not known'] = (m_run(env, a, mem(d + 2), 'r'), a.started)
            # (after a setup's words: the block, as before)
            a = Model(d + 3, m, D=300)
            seen = []
            def setup_call(mode, ptr, nbytes, holder=None):
                seen.append((mode & ~4, nbytes >> 20))
                r = ((SETUPERR + SETUP, 152 * MiB, 0, 152 * MiB, False) if len(seen) == 1 else ('', 152 * MiB, 0, 152 * MiB, False))
                holder.append(None)
                holder.append(False)
                holder.append(r)
                return r
            models[d + 3] = a
            wr._lent_call(setup_call, mem(d + 3), 'r', 64 * MiB, 0)
            got[f'{m} setup'] = seen
            # (the words in the run once more, room for the start after the give-back, and that room gone again as the call
            # runs with no block, taken by another program: its block after all, a last time)
            a = models[d + 4] = Model(d + 4, m, D=300)
            taken = []
            start_words = " (56 MiB of it for nvCOMP's start on this GPU)"
            errs = [start_words + ', 5 MiB free): x', start_words + ', 5 MiB free): x' + WORDS.format('zstd decompressor'), ', 5 MiB free): x', '']
            def taken_call(mode, ptr, nbytes, holder=None):
                taken.append((mode & ~4, nbytes >> 20))
                e = errs[min(len(taken), 4) - 1]
                r = ('GPU: Not enough GPU memory for this read (113 MiB more needed' + e if e else '', 152 * MiB, 0, 152 * MiB, False)
                holder.append(None)
                holder.append(False)
                holder.append(r)
                return r
            try:
                wr._lent_call(taken_call, mem(d + 4), 'r', 64 * MiB, 0)
            except Exception as x:
                taken.append(str(x)[:60])
            got[f'{m} taken'] = taken
    ends = lambda v: [x[2] if isinstance(x, tuple) else x for x in v]
    ok = all(got[f'{m} room'][1] and got[f'{m} room'][0][-1] == (0, 0, 'gpu') and len(got[f'{m} room'][0]) == 3 and
             ends(got[f'{m} no room'][0]) == ['words', 'cpu'] and got[f'{m} no room'][0][1][1] == 30 and
             ends(got[f'{m} not known'][0]) == ['words', 'start', 'cpu'] and [x[1] for x in got[f'{m} not known'][0]] == [100, 0, 100] and
             got[f'{m} setup'] == [(0, 0), (0, 152)] and got[f'{m} taken'] == [(0, 0), (0, 152), (0, 0), (0, 152)] for m in ('torch', 'cupy'))
    return {'got': got, 'ok': ok}
s_check("start 14 after a give-back for the start, no block where it would leave the start short", s14)
def s15():
    # (the start's room looked for in the call's second run alone. (i) the cache can give the 152 MiB that run then needs:
    # lent; (ii) it cannot (64): it refuses, its cache goes back to the device, and the run with nothing lent works. The
    # other order: the first run names the start, the second does not look: two runs at most. And a binding that names
    # the start in every run, or in all but the first: 2 and 3 runs, the error raised; once more, lending nothing)
    got = {}
    with modelled() as env:
        d = 140
        for how in ('r', 'w'):
            for m, mem in (('torch', T), ('cupy', C)):
                for tag, P in (('i', [164]), ('ii', [64])):
                    a = Model(d, m, D=500, due=never)
                    m_run(env, a, mem(d), how)
                    a.D, a.P, a.due = 1, list(P), lambda n: n >= 1
                    wr._lend_nothing_stale(d)
                    got[f'{how} {m} {tag}'] = m_run(env, a, mem(d), how)
                    d += 1
                a = Model(d, m, D=1, P=[64], due=lambda n: n == 0)
                got[f'{how} {m} other order'] = m_run(env, a, mem(d), how)
                d += 1
                for tag, first in (('always', True), ('all but the first', False)):
                    seen = []
                    def failing(mode, ptr, nbytes, holder=None):
                        seen.append(mode)
                        start = first or len(seen) > 1
                        r = ('GPU: Not enough GPU memory for this read (113 MiB more needed' +
                             (" (56 MiB of it for nvCOMP's start on this GPU)" if start else '') + ', 1 MiB free): x', 20 * MiB, 0, 20 * MiB, False)
                        holder.append(None)
                        holder.append(False)
                        holder.append(r)
                        return r
                    models[d] = Model(d, m, D=1, P=[164])
                    try:
                        wr._lent_call(failing, mem(d), how, 64 * MiB, 0)
                        e = ''
                    except Exception as x:
                        e = str(x)[:40]
                    got[f'{how} {m} {tag}'] = (len(seen), seen[-1], e)
                    d += 1
    ends = lambda v: [x[2] if isinstance(x, tuple) else x for x in v]
    def ok(k, v):
        if k.endswith(' i'):
            return ends(v) == ['short', 'start', 'cpu'] and [x[0] for x in v] == [1, 0, 0] and v[2][1] == 152
        if k.endswith(' ii'):
            return ends(v) == ['short', 'start', 'cpu'] and [x[0] for x in v] == [1, 0, -1]
        if k.endswith('other order'):
            return ends(v) == ['start', 'cpu'] and v[1][0] == -1
        return v == (3 if k.endswith('always') else 4, -1, 'GPU: Not enough GPU memory for this read')
    bad = {k: v for k, v in got.items() if not ok(k, v)}
    return {'bad': bad, 'cases': len(got), 'one': got['r torch ii'], 'ok': not bad and len(got) == 20}
s_check("start 15 a run once more that alone names the start is made a last time", s15)
def s16():
    # (CuPy: a call of 100 MiB takes a block and gives it back, so that the pool has it and the device 5 MiB; then the
    # next call after nothing else, after the caller's own free_all_blocks() with the memory taken by other code, after the
    # wrapper's _lend_cupy_free_all, and after a refusal: the blocks asked of the pool by that call)
    got = {}
    with modelled() as env:
        real_alloc, asked16 = wr._lend_alloc, []
        def alloc16(m, n, device, stream, *grant):
            asked16.append(n >> 20)
            return real_alloc(m, n, device, stream, *grant)
        wr._lend_alloc = alloc16
        for i, how in enumerate(('kept', 'caller', 'wrapper', 'refusal')):
            d = 170 + i
            a = Model(d, 'cupy', D=105, W=100, g=5, started=True)
            for _ in range(2):
                m_run(env, a, C(d), 'r')
            state = (a.D, list(a.P))
            if how == 'caller':
                a.empty()
            elif how == 'wrapper':
                wr._lend_cupy_free_all(d)
            elif how == 'refusal':
                # (a request of more than there is: the pool emptied, refused)
                x = wr._Lend(C(d), 'r', 64 * MiB, 0)
                x.more = 1
                x.take(400 * MiB)
            counts = planted(d)
            if how != 'kept':
                a.D, a.P = 20, []
            if how == 'refusal' or how == 'wrapper':
                # (the pool cannot say what it caches: the counts alone decide)
                was = wr._lend_cached
                wr._lend_cached = lambda m, device: None
            wr._lend_refused.clear(); wr._lend_tight.clear()
            del asked16[:]
            out = m_run(env, a, C(d), 'r')
            got[how] = (state, counts, list(asked16), out)
            if how == 'refusal' or how == 'wrapper':
                wr._lend_cached = was
    return {'got': got, 'ok': all(v[0] == (5, [100]) for v in got.values()) and got['kept'][2:] == ([100], [(0, 100, 'gpu')]) and
            all(got[k][2] == [] and [x[1:] for x in got[k][3]] == [(0, 'gpu')] for k in ('caller', 'wrapper', 'refusal'))}
s_check("start 16 CuPy's pool is not asked for a block it no longer has", s16)
class Clock:
    # (the wrapper's clock moved on by .off seconds)
    off = 0.0
    def __getattr__(self, k):
        return getattr(time, k)
    def monotonic(self):
        return time.monotonic() + self.off
def s17():
    # A small kind (31 MiB whole, 7 for its smallest part, nvCOMP started) on a full device beside a cache of 568 MiB.
    # 'failing' (1 MiB free): each call would run twice, and is lent from the second on for as long as that works.
    # 'tight' (8 MiB free): one part at a time, lent from the third on. The small way tried again 1 s after the mark, then
    # 2, 4, ... 60 s after the try before; a try that is not short ends the mark, and the next mark begins at 1 s. The
    # mark ends too where the allocators have no block for a call: 'bit', their caches empty (the call sent the bit), and
    # 'pieces', cached in blocks too small for it. 'one': two tight calls with one between that was not: no mark
    got, clock, was_time = {}, Clock(), wr.time
    wr.time = clock
    k_ = lambda v: [[(x[0] & ~4, x[1]) if isinstance(x, tuple) else x for x in r] for r in v]
    try:
        with modelled() as env:
            d = 220
            for how in ('read', 'write'):
                for m, mem in (('torch', TT), ('cupy', CC)):
                    def begin(D, P):
                        nonlocal d
                        d += 1
                        a = Model(d, m, D=500, W=31, g=7, started=True)
                        for _ in range(2):
                            m_run(env, a, mem(d), how)
                        short(a, D, P)
                        return a
                    def short(a, D, P):
                        a.D, a.P = D, list(P)
                        plant(a.dev, 568)
                        wr._lend_nothing_stale(a.dev)
                    go = lambda a, n=1: k_([m_run(env, a, mem(a.dev), how) for _ in range(n)])
                    marked = lambda a: any(k[1] == a.dev for k in getattr(wr, '_lend_starved', {}))
                    row = got[f'{how} {m}'] = {}
                    row['failing'] = go(begin(1, [568]), 4)
                    a = begin(8, [568])
                    row['tight'] = go(a, 5)
                    # (the tries: a call each 0.5 s for 200 s)
                    t0, tries = clock.off, []
                    while clock.off < t0 + 200:
                        clock.off += 0.5
                        if go(a)[0][0][0] == 1:
                            tries.append(clock.off - t0)
                    row['tries'] = [round(y - x) for x, y in zip([0.0] + tries, tries)]
                    # (room on the device: the next try is not short, and the mark ends; short again, 1 s again)
                    a.D = 500
                    clock.off += 61
                    row['room'] = go(a, 3) + [marked(a)]
                    short(a, 8, [568])
                    row['short again'] = go(a, 3)
                    clock.off += 1.1
                    row['after 1 s'] = go(a, 2)
                    # (nothing for it to borrow)
                    for tag, P in (('bit', []), ('pieces', [9, 9])):
                        a = begin(8, [568])
                        go(a, 3)
                        short(a, 8, P)
                        row[tag] = (marked(a), go(a)[0][0][1], marked(a))
                    a = begin(8, [568])
                    one = go(a)
                    a.D = 500
                    one += go(a)
                    a.D = 8
                    row['one'] = one + go(a) + [marked(a)]
    finally:
        wr.time = was_time
    def ok(k, v):
        n = 31
        lent, small = [(0, n)], [(1, 0)]
        # (what it needs, and no more: CuPy's pool cuts it from the chunk it was given back)
        return (v['failing'] == [[(1, 0), (0, 31)]] + [[(0, 31)]] * 3 and v['tight'] == [small] * 2 + [lent] * 3 and
                v['tries'][:6] == [1, 2, 4, 8, 16, 32] and v['tries'][6:] == [60, 60] and v['room'] == [small] * 3 + [False] and
                v['short again'] == [small] * 2 + [lent] and v['after 1 s'] == [small, lent] and
                v['bit'] == (True, 0, False) and v['pieces'] == (True, 0, False) and v['one'] == [small] * 3 + [False])
    bad = {k: v for k, v in got.items() if not ok(k, v)}
    return {'bad': bad, 'cases': len(got), 'tries': got['read torch']['tries'], 'ok': not bad and len(got) == 4}
s_check('start 17 a small kind short of GPU memory stays lent, and tries its own buffers again', s17)
def s18():
    # (CuPy: a call of 100 MiB gave its block back to the pool; the caller holds a piece of it at the next call, which is
    # lent none, and lets it go: the call after is lent the block again. The same where a chunk of 568 MiB was given back
    # before, which the caller's own free_all_blocks() has since given back to the device)
    got = {}
    with modelled() as env:
        for d in (245, 246):
            if d == 246:
                plant(d, 568)
            a = Model(d, 'cupy', D=105, W=100, g=5, started=True)
            for _ in range(2):
                m_run(env, a, C(d), 'r')
            a.P = [60]
            wr._lend_nothing_stale(d)
            held = m_run(env, a, C(d), 'r')
            a.P = [100]
            wr._lend_nothing_stale(d)
            got[d] = (held, m_run(env, a, C(d), 'r'))
    return {'got': got, 'ok': all([x[1] for x in h] == [0] and after == [(0, 100, 'gpu')] for h, after in got.values())}
s_check("start 18 CuPy's pool is asked again for a block of which a caller held a piece", s18)
# (each thread's CuPy memory hooks, a stand-in)
hooks_tls = threading.local()
def hooks_of():
    if not hasattr(hooks_tls, 'd'):
        hooks_tls.d = {}
    return hooks_tls.d
class Pool(Model):
    # (a Model whose allocator is CuPy's pool as it works: free chunks per stream; the smallest that holds the request, cut,
    # the rest left to others; the pieces joined again as they come back; else new memory of the device's, else every chunk
    # wholly free, of every stream, given back to the device and once more, or refused. P: the free pieces' sizes)
    def __init__(self, *a, **k):
        self.lock, self.asked_, self.refused, self.emptied = threading.RLock(), [], 0, 0
        Model.__init__(self, *a, **k)
    @property
    def P(self):
        with self.lock:
            return sorted(p[1] for c in self.chunks for p in c[1] if p[2])
    @P.setter
    def P(self, sizes):
        self.chunks = [[0, [[0, n, True]]] for n in sizes]
    def alloc(self, n, stream=0):
        n = -(-n // MiB)
        with self.lock:
            self.asked_.append(n)
            for again_ in (0, 1):
                fit = [(p[1], i, j) for i, c in enumerate(self.chunks) if c[0] == stream for j, p in enumerate(c[1]) if p[2] and p[1] >= n]
                if fit:
                    size, i, j = min(fit)
                    c, p = self.chunks[i], self.chunks[i][1][j]
                    if size > n:
                        c[1].insert(j + 1, [p[0] + n, size - n, True])
                    p[1], p[2] = n, False
                    return (self.dev, c, p)
                for h in list(hooks_of().values()):
                    h.alloc_preprocess(device_id=self.dev, mem_size=n * MiB)
                if self.D >= n:
                    self.D -= n
                    c = [stream, [[0, n, False]]]
                    self.chunks.append(c)
                    return (self.dev, c, c[1][0])
                if not again_:
                    self.empty()
            self.refused += 1
            raise RuntimeError('CUDA out of memory (a model)')
    def give(self, held):
        with self.lock:
            c = held[1]
            held[2][2] = True
            out = []
            for p in c[1]:
                if out and out[-1][2] and p[2]:
                    out[-1][1] += p[1]
                else:
                    out.append(p)
            c[1] = out
    def empty(self):
        with self.lock:
            self.emptied += bool(self.P)
            whole = [c for c in self.chunks if len(c[1]) == 1 and c[1][0][2]]
            self.D += sum(c[1][0][1] for c in whole)
            self.chunks = [c for c in self.chunks if not any(c is w for w in whole)]
STRICT = ("GPU: CPPZARR_GPU_STRICT is set, and chunks of a.zarr would be decompressed on the CPU: nvCOMP is not available (GPU memory "
          "is too short for nvCOMP's start on this GPU (20 MiB free of the 56 MiB its first use there needs once))")
class Strict(Pool):
    # (the library's rules with CPPZARR_GPU_STRICT=1: the strict error where the CPU route would be taken)
    def call(self, mode, ptr, nbytes, holder=None):
        with self.lock:
            r = Model.call(self, mode, ptr, nbytes)
            if not r[0] and r[4]:
                r = (STRICT, r[1], 0, r[3], False, r[5])
                self.out[-1] = self.out[-1][:2] + ('strict',)
        if holder is not None:
            holder.extend((None, False, r))
        return r
def anew():
    for k in ('_lend_refused', '_lend_tight', '_lend_cupy_back', '_lend_nothing', '_lend_starved', '_lend_tights', '_lend_vain', '_lend_hints', '_lend_small',
              '_lend_gave_back', '_lend_setup_gave', '_lend_unlendable'):
        getattr(wr, k, {}).clear()
ends = lambda v: [x[2] if isinstance(x, tuple) else x[:60] for x in v]
def s19():
    # CPPZARR_GPU_STRICT=1, 20 MiB on the device, nvCOMP's start wanting 56. 'spent': the first call finds 8 MiB cached, the
    # library's one ask is spent and the call fails; then the caller lets 2 GiB go into its allocator's cache: the next
    # calls work, a lent kind's and a small one's (decided inline too). 'context': the first context's start made by a
    # give-back; a second context of that GPU (or the first after a reset): asked again, works. 'nothing': nothing cached:
    # no run more. 'never': the start short whatever is given back: the call made once more in all, then the error
    got = {}
    os.environ['CPPZARR_GPU_STRICT'] = '1'
    try:
        with modelled() as env:
            d = 250
            for m, mem, small in (('torch', T, TT), ('cupy', C, CC)):
                for size, W, g, x, how in (('lent', 152, 57, mem, 'r'), ('small', 31, 7, mem, 'r'), ('inline', 31, 7, small, 'read'),
                                           ('inline write', 31, 7, small, 'write')):
                    anew()
                    d += 1
                    a = Strict(d, m, D=20, P=[8], W=W, g=g, cw=W, c=g, asked=False)
                    first = ends(m_run(env, a, x(d), how))
                    a.P = [2048]
                    wr._lend_nothing_stale(d)
                    got[f'{m} {size}'] = v = [first] + [ends(m_run(env, a, x(d), how)) for _ in range(2)]
                    v.append(len(v[0]) > 1 and v[0][-1].startswith('_LibraryError' if how == 'r' else 'GpuError') and v[1][-1] == 'gpu' and
                             v[2] == ['gpu'])
                anew()
                d += 1
                a, b = (Strict(d, m, D=20, P=[2048], asked=False) for _ in range(2))
                got[f'{m} context'] = v = [ends(m_run(env, a, mem(d), 'r')), ends(m_run(env, b, mem(d), 'r'))]
                v.append(v[0][-2:] == ['words', 'gpu'] and v[1][-3:] == ['words', 'strict', 'gpu'])
                anew()
                d += 1
                a = Strict(d, m, D=20, W=31, g=7)
                got[f'{m} nothing'] = v = [ends(m_run(env, a, mem(d), 'r'))]
                v.append(len(v[0]) == 2 and v[0][0] == 'strict')
                anew()
                d += 1
                a = Strict(d, m, D=20, P=[8], W=31, g=7)
                got[f'{m} never'] = v = [ends(m_run(env, a, mem(d), 'r'))]
                v.append(len(v[0]) == 3 and v[0][:2] == ['strict', 'strict'])
    finally:
        os.environ.pop('CPPZARR_GPU_STRICT')
    bad = {k: v for k, v in got.items() if not v[-1]}
    return {'bad': bad, 'cases': len(got), 'ok': not bad and len(got) == 14}
s_check("start 19 CPPZARR_GPU_STRICT: a start that a cache could serve does not fail", s19)
def s20():
    # CPPZARR_GPU_STRICT=1: two threads' first small reads at once, 2 GiB cached: the library's one ask goes to A while B is in
    # the library, which then has the strict error; both work. And ('held') B's memory all in A's block: B, sent the bit,
    # fails while A runs, waits for A's end, and works
    got = {}
    os.environ['CPPZARR_GPU_STRICT'] = '1'
    try:
        with modelled() as env:
            for i, (m, mem) in enumerate((('torch', T), ('cupy', C))):
                anew()
                a = Strict(280 + i, m, D=20, P=[2048], W=31, g=7, asked=False)
                models[a.dev] = a
                inside, asked_ = threading.Event(), threading.Event()
                res_ = {}
                def one(who):
                    seen = []
                    def call(mode, ptr, nbytes, holder=None):
                        if who == 'B' and not seen:
                            inside.set()
                            asked_.wait(5)
                        with a.lock:
                            r = a.call(mode, ptr, nbytes, holder)
                            seen.append(a.out[-1][2])
                        asked_.set()
                        return r
                    try:
                        wr._lent_call(call, mem(a.dev), 'r', 64 * MiB, 0)
                        res_[who] = (seen, '')
                    except Exception as e:
                        res_[who] = (seen, str(e)[:60])
                b = threading.Thread(target=one, args=('B',))
                b.start()
                inside.wait(5)
                one('A')
                b.join(20)
                got[m] = (res_, set(res_) == {'A', 'B'} and all(not v[1] and v[0][-1] == 'gpu' for v in res_.values()))
                anew()
                a = Strict(290 + i, m, D=230, W=200, g=57)
                a.started = True
                for _ in range(2):
                    m_run(env, a, mem(a.dev), 'r')
                a.D, a.started, a.cw = 20, False, 31
                holds_, go, seen, res2 = threading.Event(), threading.Event(), [], {}
                def holder_call(mode, ptr, nbytes, holder=None):
                    holds_.set()
                    go.wait(5)
                    holder.extend((None, False, ('', 200 * MiB, 0, 57 * MiB, False, False)))
                    return holder[-1]
                def other(mode, ptr, nbytes, holder=None):
                    with a.lock:
                        r = a.call(mode, ptr, nbytes, holder)
                        seen.append(a.out[-1][2])
                    go.set()
                    return r
                h = threading.Thread(target=lambda: wr._lent_call(holder_call, mem(a.dev), 'r', 64 * MiB, 0))
                h.start()
                holds_.wait(5)
                a.W, a.g = 31, 7
                try:
                    wr._lent_call(other, mem(a.dev), 'r', 5 * MiB, 0)
                    res2 = ''
                except Exception as e:
                    res2 = str(e)[:60]
                h.join(20)
                got[f'{m} held'] = ((seen, res2), seen == ['strict', 'gpu'] and not res2)
    finally:
        os.environ.pop('CPPZARR_GPU_STRICT')
    return {'got': got, 'ok': len(got) == 4 and all(v[1] for v in got.values())}
s_check('start 20 CPPZARR_GPU_STRICT: two first reads at once both work', s20)
def filled(env, d, D, big=480, W=31, g=7, stream=0):
    # (CuPy's pool on GPU d as calls leave it: a read of big MiB at ease lent a block and gave it back, a small kind
    # found small; then D MiB left on the device)
    a = Pool(d, 'cupy', D=big + 100, W=big, g=57, started=True)
    models[d] = env.cur = a
    for _ in range(2):
        wr._lent_call(a.call, C(d), 'r', 512 * MiB, stream)
    a.W, a.g = W, g
    for _ in range(2):
        m_run(env, a, CC(d), 'read')
    a.D = D
    wr._lend_nothing_stale(d)
    del a.asked_[:]
    return a
def s21():
    # A small kind (31 MiB) with 8 MiB free beside a chunk of 480 that an earlier call gave back to CuPy's pool: lent from
    # its third call on what it needs, cut from the chunk, while the program's own allocation of 100 MiB beside it works; the chunk whole
    # again after. 'eight': 8 threads' calls hold a piece of a chunk of 300 each at once. 'stream': on another stream, whose chunks are not
    # these, nothing asked and the cache left alone. 'own': a cache of the program's own arrays alone: the same
    got = {}
    with modelled() as env:
        anew()
        a = filled(env, 300, 8)
        real, beside = a.call, []
        def call(mode, ptr, nbytes, holder=None):
            if nbytes:
                def use():
                    try:
                        a.give(a.alloc(100 * MiB))
                        beside.append('works')
                    except Exception as e:
                        beside.append(str(e))
                th = threading.Thread(target=use)
                th.start()
                th.join(20)
            return real(mode, ptr, nbytes, holder)
        a.call = call
        rows = [[x[:2] for x in m_run(env, a, CC(300), 'read')] for _ in range(6)]
        got['beside'] = (rows, beside, a.P, a.refused, rows == [[(1, 0)]] * 2 + [[(0, 31)]] * 4 and beside == ['works'] * 4 and a.P == [480] and
                         a.refused == 0)
        a.call = real
        a = filled(env, 302, 8, big=300)
        for _ in range(3):
            m_run(env, a, CC(302), 'read')
        bar, held8, errs8 = threading.Barrier(8), [], []
        def eight(mode, ptr, nbytes, holder=None):
            held8.append(nbytes >> 20)
            try:
                bar.wait(10)
            except threading.BrokenBarrierError:
                errs8.append('not all at once')
            holder.extend((None, False, ('', 31 * MiB, 0, 31 * MiB, False, False)))
            return holder[-1]
        def lent8():
            try:
                wr._lent_call(eight, CC(302), 'r', nb8, 0, small=('r', CC, nb8.bit_length()))
            except Exception as e:
                errs8.append(str(e))
        nb8 = next(k[0][2] for k in list(wr._lend_starved) if k[1] == 302)
        nb8 = 1 << (nb8 - 1)
        th = [threading.Thread(target=lent8) for _ in range(8)]
        [t.start() for t in th]; [t.join(30) for t in th]
        got['eight'] = (held8, errs8, a.P, held8 == [31] * 8 and not errs8 and a.P == [300] and a.refused == 0)
        del a.asked_[:]
        for _ in range(3):
            wr._lent_call(a.call, CC(302), 'r', nb8, 5, small=('r', CC, nb8.bit_length()))
        got['stream'] = (a.asked_[:], a.P, a.asked_ == [] and a.P == [300])
        anew()
        a = Pool(301, 'cupy', D=500, W=31, g=7, started=True)
        for _ in range(2):
            m_run(env, a, CC(301), 'read')
        a.D, a.P = 8, [480]
        wr._lend_nothing_stale(301)
        rows = [m_run(env, a, CC(301), 'read') for _ in range(6)]
        got['own'] = (rows, a.asked_, a.P, a.asked_ == [] and a.P == [480] and all(len(r) == 1 and r[0][2] == 'gpu' for r in rows))
    return {'got': got, 'ok': all(v[-1] for v in got.values())}
s_check("start 21 CuPy: a small call takes no more of a cached chunk than it needs", s21)
def s22():
    # Blocks of random sizes taken and given back, the device with nothing free, whenever the wrapper's rule says that CuPy's pool can
    # be asked: never refused, on one thread (up to 8 out) and on 8 at once; and often enough given
    out = {}
    with modelled() as env:
        for seed in range(24):
            anew()
            rnd, d = random.Random(seed), 310
            a = models[d] = Pool(d, 'cupy', D=4000)
            first = [wr._Lend(C(d), 'r', 64 * MiB, 0) for _ in range(rnd.randrange(1, 4))]
            for x in first:
                x.take(rnd.choice((60, 152, 300, 480)) * MiB)
            [x.give() for x in first]
            a.D = 0
            sizes = rnd.choice(((31,), (12, 31), (2, 8, 31, 60), tuple(range(2, 200))))
            tally = [0, 0]
            def go(rnd, n, most):
                held = []
                for _ in range(n):
                    if held and (len(held) >= most or rnd.random() < 0.45):
                        held.pop(rnd.randrange(len(held))).give()
                        continue
                    q = rnd.choice(sizes) * MiB
                    tally[1] += 1
                    # (the call, and its look at its memory's context, first, as in the wrapper: nothing slow between question and take)
                    x = wr._Lend(C(d), 'r', 64 * MiB, 0)
                    if wr._lend_cupy_askable('cupy', d, q, 0):
                        if x.take(q):
                            tally[0] += 1
                            held.append(x)
                [x.give() for x in held]
            go(rnd, 300, 8)
            whole = sorted(a.P)
            th = [threading.Thread(target=go, args=(random.Random(100 * seed + i), 60, 2)) for i in range(8)]
            [t.start() for t in th]; [t.join(60) for t in th]
            b = wr._lend_cupy_back.get((d, 0))
            out[seed] = (a.refused, tally[0], tally[1], whole == sorted(a.P), b is not None and b.pieces == [])
    return {'refused': sum(v[0] for v in out.values()), 'given': sum(v[1] for v in out.values()), 'asked for': sum(v[2] for v in out.values()),
            'ok': all(v[0] == 0 and v[3] and v[4] for v in out.values()) and sum(v[1] for v in out.values()) > sum(v[2] for v in out.values()) // 3}
s_check("start 22 CuPy's pool is never asked for a piece it cannot give", s22)
def s23():
    # A small kind whose allocators cache nothing (its calls sent the bit) that comes to need 100 MiB is lent from then on, read
    # and write; and when a marked kind's try of its own buffers is due, one thread tries, the others stay lent
    got, clock, was_time = {}, Clock(), wr.time
    with modelled() as env:
        for i, how in enumerate(('read', 'write')):
            anew()
            a = Model(320 + i, 'torch', D=500, W=31, g=7, started=True)
            rows = [m_run(env, a, TT(320 + i), how) for _ in range(3)]
            a.W = 100
            rows += [m_run(env, a, TT(320 + i), how) for _ in range(2)]
            got[how] = ([x[0][:2] for x in rows], [x[0][:2] for x in rows][1:] == [(5, 0), (5, 0), (5, 0), (0, 100)])
        anew()
        wr.time = clock
        try:
            a = Model(325, 'torch', D=500, W=31, g=7, started=True)
            for _ in range(2):
                m_run(env, a, TT(325), 'read')
            a.D, a.P = 8, [568]
            wr._lend_nothing_stale(325)
            for _ in range(3):
                m_run(env, a, TT(325), 'read')
            clock.off += 1.5
            small = next(k[0] for k in wr._lend_starved if k[1] == 325)
            modes = [wr._Lend(TT(325), 'r', 1 << (small[2] - 1), 0, small=small).mode for _ in range(4)]
            got['one tries'] = (modes, modes == [1, 0, 0, 0])
        finally:
            wr.time = was_time
    return {'got': got, 'ok': all(v[1] for v in got.values())}
s_check('start 23 a small kind that grows is lent, and one call at a time tries its own buffers again', s23)
def s24():
    # An interrupt raised after the first call that give() and _lend_release make (threading's get_ident): the block still
    # the call's, or still kept, so that the next give or release hands it back, never let go of and not freed
    got, real = {}, wr._get_ident
    def broken():
        raise KeyboardInterrupt
    with modelled() as env:
        anew()
        a = models[330] = Pool(330, 'torch', D=100)
        x = wr._Lend(T(330), 'r', 64 * MiB, 0)
        x.take(50 * MiB)
        for what, f in (('give', x.give), ('release', lambda: wr._lend_release(330, 1 << 60))):
            if what == 'release':
                x.take(50 * MiB)
                x.give(True, True)
            wr._get_ident = broken
            try:
                f()
                e = 'no interrupt'
            except KeyboardInterrupt:
                e = ''
            finally:
                wr._get_ident = real
            still = a.P
            f()
            got[what] = (e, still, a.P, e == '' and still == [] and a.P == [50])
    return {'got': got, 'ok': all(v[-1] for v in got.values())}
s_check('start 24 an interrupt as a block is given back does not lose it', s24)
def s25():
    # The words of a call's error: how many times it was run once more (a read's last run, lending nothing, not counted), and
    # whether its wait ran out beside another call
    got = {}
    with modelled() as env:
        anew()
        a = models[340] = Model(340, 'torch', D=500)
        names_start = "GPU: Not enough GPU memory for this read (9 MiB more needed (5 MiB of it for nvCOMP's start on this GPU), 1 MiB free): x"
        plain = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x'
        def run25(seq):
            modes = []
            getattr(wr, '_lend_vain', {}).clear()
            try:
                wr._lent_call(seq_call(seq, modes), T(340), 'r', 64 * MiB, 0)
            except Exception as e:
                return len(modes), str(e)
            return len(modes), ''
        got['once'] = run25([plain])
        got['twice'] = run25([plain, names_start, plain])
        # (a call of another thread's, under way all along)
        x, done25 = wr._Lend(T(340), 'r', 64 * MiB, 0), threading.Event()
        th25 = threading.Thread(target=done25.wait, args=(30,))
        th25.start()
        if hasattr(x, 'owner'):
            x.owner = lambda: th25
        else:
            x.thread = th25
        wr._lend_turn(340).flying[x] = None
        os.environ['CPPZARR_GPU_TIMEOUT'] = '0.3'
        try:
            got['late'] = run25([plain])
        finally:
            os.environ.pop('CPPZARR_GPU_TIMEOUT')
            wr._lend_turn(340).flying.clear()
            done25.set()
            th25.join()
        del x
    waited = ' in its turn, having waited in line until no other'
    return {'got': got, 'ok': got['once'][0] == 3 and 'ran it once more' + waited in got['once'][1] and
            got['twice'][0] == 4 and 'ran it 2 times more' + waited in got['twice'][1] and
            got['late'][0] == 3 and 'ran it once more in its turn, having waited in line up to its time limit' in got['late'][1]}
s_check('start 25 the words of an error after the runs once more', s25)
def s26():
    # The most library runs, give-backs and requests of one call, the library answering each run at random (words: a part of
    # nvCOMP to be started, or a setup; sized, naming the start or not; the strict error; a block refused), the allocators
    # giving or refusing at random, both PyTorch and CuPy in the chain. 'library': the words as the library says them, each of
    # two parts' once and the setup's once; 'any': whatever it answers. The longest sequences named first, then 1500 random
    # ones; every call ends: at most 10 runs and 4 give-backs as the library says its words, 20 and 13 whatever it answers, and
    # requests of blocks of each allocator at each run once more, besides the first run's
    parts = ['zstd decompressor', 'lz4 decompressor', 'snappy decompressor', 'gzip decompressor', 'deflate decompressor', 'zstd compressor', 'lz4 compressor',
             'snappy compressor', 'gzip compressor', 'deflate compressor', 'bitcomp compressor', 'cascaded compressor']
    text = {'sized': 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x', 'start': SIZED, 'strict': STRICT,
            'setup': SETUPERR + SETUP, 'refused': 'GPU: the memory lent to this read is not device memory of its CUDA context (GpuZarrScratch): x'}
    most, longest, rnd = {}, {}, random.Random(26)
    state = {}
    os.environ['CPPZARR_GPU_TIMEOUT'] = '2'
    os.environ['CPPZARR_GPU_STRICT'] = '1'
    try:
        with modelled() as env:
            def ralloc(m, n, device, stream, *grant):
                state['whole-cache requests' if n >= TOTAL else 'block requests'] += 1
                if n >= TOTAL or rnd.random() < state['refuse']:
                    raise RuntimeError('CUDA out of memory (a model)')
                return (device, 0, 0), 4096
            wr._lend_alloc, wr._lend_free = ralloc, lambda m, h: None
            wr._lend_cupy_free_all = lambda d: state.__setitem__('pool emptied', state['pool emptied'] + 1)
            wr._lend_rooms = lambda chain, device: {m: None for m in chain}
            wr._lend_cached = lambda m, device: 100 * MiB
            wr._lend_free_memory = wr._lend_device_free = lambda *a: state['free'] * MiB
            lenders = dict(wr._lend_lenders)
            wr._lend_lenders[350] = ('torch', 'cupy')
            def one(kind, plan=None, refuse=0.5, free=None, known=False):
                anew()
                state.update({'runs': 0, 'whole-cache requests': 0, 'pool emptied': 0, 'block requests': 0, 'refuse': refuse, 'free': 0})
                left, seq, fresh = list(plan or ()), [], list(parts)
                if known:
                    # (its need learnt: a first run lent a block)
                    wr._lent_call(cbind([('', 100 * MiB, False)], []), T(350), 'r', 64 * MiB, 0)
                said = {'words': 2, 'setup': 1}
                def lib(mode, ptr, nbytes, holder=None):
                    state['runs'] += 1
                    state['free'] = rnd.choice((0, 10, 5000)) if free is None else free
                    pick = left.pop(0) if left else 'sized' if plan else rnd.choice(('words', 'words', 'words', 'setup', 'sized', 'start', 'strict', 'refused'))
                    if kind == 'library' and pick in said:
                        said[pick] -= 1
                        if said[pick] < 0:
                            pick = rnd.choice(('sized', 'start', 'strict'))
                    if pick == 'refused' and not nbytes or mode == -1 and pick in ('words', 'setup'):
                        pick = 'sized'
                    seq.append((mode, nbytes >> 20, pick))
                    e = SIZED + WORDS.format(fresh.pop(0)) if pick == 'words' else text[pick]
                    holder.extend((None, False, (e, 100 * MiB, 0, 50 * MiB, False, False)))
                    return holder[-1]
                for k in ('runs', 'whole-cache requests', 'pool emptied', 'block requests'):
                    state[k] = 0
                try:
                    wr._lent_call(lib, T(350), 'r', 64 * MiB, 0)
                except wr._LibraryError:
                    pass
                t = wr._lend_turn(350)
                for k in ('runs', 'whole-cache requests', 'pool emptied', 'block requests'):
                    if state[k] > most.setdefault(kind, {}).get(k, -1):
                        most[kind][k] = state[k]
                        longest[f'{kind} {k}'] = seq
                return seq, not t.queue and not t.flying
            w, none_left = 'words', True
            named = {'any': [w, w, w, 'sized', w, w, w, 'sized', 'start', w, w, w, 'sized', 'strict', w, w, w, 'sized', 'refused'],
                     'library': ['setup', 'sized', w, 'sized', 'start', 'strict', w, 'sized', 'refused']}
            for kind in ('any', 'library'):
                for known in (False, True):
                    none_left = one(kind, named[kind], 0.0, 5000, known)[1] and none_left
                for _ in range(1500):
                    none_left = one(kind, None, rnd.choice((0.0, 0.5, 1.0)), rnd.choice((None, None, 5000)), rnd.random() < 0.5)[1] and none_left
            wr._lend_lenders.clear()
            wr._lend_lenders.update(lenders)
    finally:
        os.environ.pop('CPPZARR_GPU_TIMEOUT')
        os.environ.pop('CPPZARR_GPU_STRICT')
    figures = {k: (v['runs'], v['whole-cache requests'], v['pool emptied']) for k, v in most.items()}
    return {'most': most, 'longest': {k: v for k, v in longest.items() if 'runs' in k},
            'ok': none_left and figures == {'any': (20, 13, 13), 'library': (10, 4, 4)} and
            all(v['block requests'] <= 2 * (v['runs'] - 1) + 5 for v in most.values())}
s_check('start 26 the most library runs, give-backs and requests of one call', s26)
def s27():
    # A chunk of 480 MiB given back to CuPy's pool, of which the program's own array then takes 460 for good, while the pool
    # caches 24 chunks of 20: its free bytes hold a call's 31 MiB, no chunk of it does, and the pool empties its cache and
    # grants them from the device. 10 calls, the program filling its cache with chunks of 20 again before each: emptied once,
    # also where each call needs 1 MiB more than the one before, so that no block of an earlier one holds it.
    # And 8 threads that take pieces of a good chunk while a ninth has the pool go to the device all along: nothing forgotten
    was, got = getattr(wr, '_lend_cupy_hooks', None), {}
    wr._lend_cupy_hooks = hooks_of
    try:
        with modelled() as env:
            for d, more in ((360, 0), (362, 1)):
                anew()
                a = filled(env, d, 8)
                for _ in range(3):
                    m_run(env, a, CC(d), 'read')
                took = a.alloc(460 * MiB)
                a.emptied, lent_, empties = 0, [], []
                for i in range(10):
                    # (the program's cache, of memory it let go)
                    a.D += 2000
                    have = [a.alloc(20 * MiB) for _ in range(24)]
                    a.D = 8
                    [a.give(h) for h in have]
                    wr._lend_nothing_stale(d)
                    a.W = 31 + i * more
                    lent_.append([x[1] for x in m_run(env, a, CC(d), 'read')])
                    empties.append(a.emptied)
                got[f'stale, {more} more'] = (lent_, empties, a.refused, a.emptied == 1 and a.refused == 0 and (more or lent_ == [[31]] * 10))
                a.give(took)
            anew()
            a = filled(env, 361, 8)
            for _ in range(3):
                m_run(env, a, CC(361), 'read')
            back, stop, trips = wr._lend_cupy_back[(361, 0)], threading.Event(), [0]
            lent27, errs27 = [], []
            def program():
                while not stop.is_set():
                    with a.lock:
                        a.D += 700
                        a.give(a.alloc(700 * MiB, 9))
                        a.chunks = [c for c in a.chunks if c[0] != 9]
                    trips[0] += 1
                    time.sleep(0)
            def reader():
                try:
                    for _ in range(100):
                        x = wr._Lend(C(361), 'r', 64 * MiB, 0)
                        if wr._lend_cupy_askable('cupy', 361, 31 * MiB, 0) and x.take(31 * MiB):
                            lent27.append(1)
                            time.sleep(0)
                            x.give()
                except Exception as e:
                    errs27.append(str(e))
            th = [threading.Thread(target=f) for f in [program] + [reader] * 8]
            [t.start() for t in th]; [t.join(60) for t in th[1:]]
            stop.set()
            th[0].join(10)
            got['good'] = (len(lent27), trips[0], errs27, a.P, a.emptied, wr._lend_cupy_back.get((361, 0)) is back and trips[0] > 0 and
                           not errs27 and len(lent27) > 400 and a.P == [480] and a.emptied == 0 and back.pieces == [] and
                           [n >> 20 for n in back.chunks] == [480])
    finally:
        if was is None:
            del wr._lend_cupy_hooks
        else:
            wr._lend_cupy_hooks = was
    return {'got': got, 'ok': all(v[-1] for v in got.values())}
s_check("start 27 CuPy: a count gone stale empties the program's cache once at most", s27)
def s28():
    # Interrupts through a whole call (_lent_call), a piece of a chunk of 480 MiB lent to it: raised as the watch of the request
    # ends, and at give()'s first line: the chunk whole again, no piece noted, and the next call lent; with lost work, at
    # give()'s first line (with a wrapper that has _lend_lock also as it waits for it and once the block is kept and entered; start 34 has every step): kept once, entered once, back once that work has ended
    was_, got, real = getattr(wr, '_lend_cupy_hooks', None), {}, wr._get_ident
    wr._lend_cupy_hooks = hooks_of
    lost_err = 'GPU: the GPU did not finish this read within 1 s: its work may still write into out'
    class LockCut:
        # (_lend_lock, raising once as give() waits for it, or lets go of it)
        def __init__(self, lock, first):
            self.lock, self.left, self.first = lock, 1, first
        def __enter__(self):
            if self.first and self.left and sys._getframe(1).f_code.co_name == 'give':
                self.left = 0
                raise KeyboardInterrupt
            return self.lock.__enter__()
        def __exit__(self, *e):
            self.lock.__exit__(*e)
            if self.left and sys._getframe(1).f_code.co_name == 'give':
                self.left = 0
                raise KeyboardInterrupt
    try:
        with modelled() as env:
            for i, how in enumerate(('watch', 'give', 'lost, give') + (('lost, waiting', 'lost, entered') if hasattr(wr, '_lend_lock') else ())):
                anew()
                wr._lend_lost.clear()
                del wr._lend_kept[:], wr._kept_after_lost_work[:]
                d = 380 + i
                a = filled(env, d, 8)
                for _ in range(3):
                    m_run(env, a, CC(d), 'read')
                small = next(k[0] for k in wr._lend_starved if k[1] == d)
                nb = 1 << (small[2] - 1)
                blocks = []
                def call(mode, ptr, nbytes, holder=None):
                    blocks.append(nbytes >> 20)
                    e = lost_err if how.startswith('lost') and len(blocks) == 1 else ''
                    holder.extend((None, bool(e), (e, 31 * MiB, 0, 31 * MiB, False, False)))
                    return holder[-1]
                left, real_exit, lock_ = [1], wr._CupyWatch.__exit__, getattr(wr, '_lend_lock', None)
                def exit_(self, *e):
                    real_exit(self, *e)
                    if left[0]:
                        left[0] = 0
                        raise KeyboardInterrupt
                def ident():
                    if left[0] and sys._getframe(1).f_code.co_name == 'give':
                        left[0] = 0
                        raise KeyboardInterrupt
                    return real()
                if how == 'watch':
                    wr._CupyWatch.__exit__ = exit_
                elif how in ('lost, waiting', 'lost, entered'):
                    wr._lend_lock = LockCut(lock_, how == 'lost, waiting')
                else:
                    wr._get_ident = ident
                try:
                    wr._lent_call(call, CC(d), 'r', nb, 0, small=small)
                    e = 'no interrupt'
                except KeyboardInterrupt:
                    e = ''
                finally:
                    wr._CupyWatch.__exit__, wr._get_ident = real_exit, real
                    if lock_ is not None:
                        wr._lend_lock = lock_
                b = wr._lend_cupy_back.get((d, 0))
                mid = (a.P, len(wr._kept_after_lost_work), len(wr._lend_kept), b.pieces[:] if b else None, len(wr._lend_turn(d).flying))
                aside.pop(d, None)
                wr._lent_call(call, CC(d), 'r', nb, 0, small=small)
                got[how] = (e, mid, blocks, a.P, len(wr._kept_after_lost_work), len(wr._lend_kept), a.refused,
                            e == '' and mid == (([449], 1, 1, None, 0) if how.startswith('lost') else ([480], 0, 0, [], 0)) and
                            (how.startswith('lost') or blocks[-1] == 31) and a.P == [480] and not wr._kept_after_lost_work and
                            not wr._lend_kept and a.refused == 0)
    finally:
        wr._lend_lost.clear()
        del wr._lend_kept[:], wr._kept_after_lost_work[:]
        if was_ is None:
            del wr._lend_cupy_hooks
        else:
            wr._lend_cupy_hooks = was_
    return {'got': got, 'ok': all(v[-1] for v in got.values())}
s_check('start 28 an interrupt of a lent call loses no block and keeps one once', s28)
def s29():
    # What was given back on the per-thread default stream (handle 2) counts for its thread alone, also when a new thread has
    # the identifier of one that has ended; and such keys stay few. A request that raises leaves no piece noted, and neither it
    # nor one that works leaves the watch's hook behind, also where a caller's own hook raises
    was_, got = getattr(wr, '_lend_cupy_hooks', None), {}
    wr._lend_cupy_hooks = hooks_of
    try:
        with modelled() as env:
            anew()
            d = 390
            models[d] = Pool(d, 'cupy', D=4000)
            seen = []
            def one():
                before = wr._lend_cupy_askable('cupy', d, 31 * MiB, 2)
                models[d].D = 4000
                x = wr._Lend(C(d), 'r', 64 * MiB, 2)
                x.take(100 * MiB)
                x.give()
                models[d].D = 0
                seen.append((threading.get_ident(), before, wr._lend_cupy_askable('cupy', d, 31 * MiB, 2)))
            models[d].D = 0
            for _ in range(100):
                t = threading.Thread(target=one)
                t.start()
                t.join(10)
            # (identifiers used again: on Linux and macOS; Windows can give each of the 100 threads its own)
            idents, right = len({v[0] for v in seen}), sum(v[1:] == (False, True) for v in seen)
            got['threads'] = (len(seen), idents, right, len(wr._lend_cupy_back), len(seen) == 100 and (idents < 100 or os.name == 'nt') and
                              right == 100 and len(wr._lend_cupy_back) <= 65)
            anew()
            a = filled(env, 391, 8)
            b, real_alloc = wr._lend_cupy_back[(391, 0)], wr._lend_alloc
            x = wr._Lend(C(391), 'r', 64 * MiB, 0)
            def broken(*args):
                raise ValueError('a hook of the caller')
            wr._lend_alloc = broken
            r1 = (x.take(31 * MiB), b.pieces[:], x.by, 'cppzarr' in hooks_of())
            wr._lend_alloc = real_alloc
            r2 = (x.take(31 * MiB), 'cppzarr' in hooks_of())
            x.give()
            # (the chunk taken by the program: the pool goes to the device, where the caller's hook raises)
            took = a.alloc(460 * MiB)
            for _ in range(24):
                a.chunks.append([0, [[0, 20, True]]])
            hooks_of()['caller'] = type('H', (), {'alloc_preprocess': lambda self, **k: broken()})()
            try:
                r3 = (x.take(31 * MiB), b.pieces[:], sorted(hooks_of()))
            finally:
                hooks_of().clear()
            got['raises'] = (r1, r2, r3, r1 == (False, [], None, False) and r2 == (True, False) and r3 == (False, [], ['caller']))
    finally:
        if was_ is None:
            del wr._lend_cupy_hooks
        else:
            wr._lend_cupy_hooks = was_
    return {'got': got, 'ok': all(v[-1] for v in got.values())}
s_check("start 29 CuPy: each thread's own default stream, and a request that raises", s29)
def s30():
    # CPPZARR_GPU_STRICT=1, the start short, a cache there: the last run is not made while a GPU is paused after lost work, nor
    # while the call's stream is captured (no block may be asked of its allocators, so no cache given back)
    got, was_ = {}, wr._lend_stream_captured
    os.environ['CPPZARR_GPU_STRICT'] = '1'
    try:
        for how in ('free', 'paused', 'captured'):
            anew()
            lends = []
            if how == 'paused':
                wr._lend_lose(399)
            elif how == 'captured':
                wr._lend_stream_captured = lambda h, device: True
            try:
                e = clent(395, [(STRICT, 31 * MiB, False)], lends)
            finally:
                wr._lend_stream_captured = was_
                aside.pop(399, None)
                wr._lend_lost.clear()
            got[how] = (len(lends), e[:40])
    finally:
        os.environ.pop('CPPZARR_GPU_STRICT')
    return {'got': got, 'ok': {k: v[0] for k, v in got.items()} == {'free': 2, 'paused': 1, 'captured': 1} and all('STRICT' in v[1] for v in got.values())}
s_check('start 30 CPPZARR_GPU_STRICT: no last run while a GPU is paused or the stream captured', s30)
def s31():
    # Interrupts at the points where Python raises them (a Python function entered or left, a C function returned) of the line's
    # own functions, one a run: a call that waits its turn while another holds the only block, one that comes behind it, and
    # the same with a run once more. As the interrupted call ends nothing of it is left in the line, waiting or under way;
    # then the other calls end, a call of another thread goes through the line within 5 s, and nobody is left in it, under
    # way or holding memory. The line has no lock that a call could leave held.
    # The other call lets go of the block once the two are in line, not after a time, so that the interrupted call always has
    # one behind it to wake. How many points a run comes through still goes by how often it looked while it waited: a method
    # that the counting missed is interrupted as it is entered
    methods = ('admit', 'line_up', 'unqueue', 'leave', 'again', 'wake', 'wait')
    held = [k for k in type(wr._lend_turn(0)).__slots__ for v in (getattr(wr._lend_turn(0), k),) if hasattr(v, 'acquire') or hasattr(v, 'notify_all')]
    points, bad = {}, []
    def one(k, kw, only=None):
        reset(NEED)
        n, me, entry, kept = [0], [], [], []
        def prof(frame, ev, arg):
            name = frame.f_code.co_name
            if ev == 'c_call' or ev == 'c_exception' or n[0] >= k:
                return
            if name in methods:
                own = frame.f_locals.get('self')
                if name == 'wait' and 'gen' not in type(own).__dict__:
                    # (threading's own wait)
                    return
                if hasattr(own, 'turn') and not entry:
                    entry.append(own)
                if only is not None and name != only:
                    return
                where = (name, ev if ev != 'c_return' else getattr(arg, '__name__', ''))
            else:
                return
            n[0] += 1
            if n[0] == k:
                me.append(where)
                points[where] = points.get(where, 0) + 1
                raise KeyboardInterrupt
        def interrupted():
            sys.setprofile(prof)
            try:
                lent('m', T(), hold=0.005, **kw)
            except KeyboardInterrupt:
                pass
            finally:
                sys.setprofile(None)
            t = wr._lend_turn(0)
            kept.extend(w for w, c in (('waiting', t.queue.copy()), ('under way', list(t.flying))) if any(e is o for e in entry for o in c))
            gone.set()
            # (alive to the end: what this thread left behind is not taken for a thread's that has ended)
            over.wait(20)
        over, gone, go = threading.Event(), threading.Event(), threading.Event()
        block = make_call('hold', 0, NEED)
        def holding(*a, **k):
            go.wait(10)
            return block(*a, **k)
        def until(f):
            end = time.monotonic() + 5
            while not f() and time.monotonic() < end:
                time.sleep(0.001)
        line = wr._lend_turn(0)
        th = [threading.Thread(target=wr._lent_call, args=(holding, T(), 'r', 64 * MiB, 0), kwargs=started_now(), daemon=True),
              threading.Thread(target=interrupted, daemon=True),
              threading.Thread(target=lent, args=('behind', T()), kwargs={'hold': 0.005}, daemon=True)]
        th[0].start()
        until(lambda: used['torch'])
        th[1].start()
        until(lambda: line.queue or gone.is_set())
        th[2].start()
        until(lambda: len(line.queue) >= (1 if gone.is_set() else 2))
        go.set()
        end = time.monotonic() + 5
        for t in (th[0], th[2]):
            t.join(max(0.01, end - time.monotonic()))
        gone.wait(5)
        after = threading.Thread(target=lent, args=('after', T()), kwargs={'hold': 0.005}, daemon=True)
        after.start()
        after.join(5)
        stuck = [x for x, t in (('hold', th[0]), ('behind', th[2]), ('after', after)) if t.is_alive()]
        if not stuck:
            end = time.monotonic() + 5
            while time.monotonic() < end and (line.queue or line.flying or used['torch']):
                time.sleep(0.002)
        left = (len(line.queue), len(line.flying), used['torch'] >> 20)
        wake_line(line)
        over.set()
        th[1].join(5)
        if stuck or any(left) or kept:
            bad.append((me, stuck, left, kept))
        return bool(me), stuck
    for kw in ({}, {'fail_first': 'x'}):
        for k in range(1, 80):
            hit, stuck = one(k, kw)
            if not hit or bad:
                break
        if bad:
            break
    counted = {a for a, _ in points}
    for m in methods:
        if m not in counted and not bad:
            one(1, {'fail_first': 'x'}, m)
    if bad:
        # (the later cases get a new line)
        wr._lend_turns.clear()
        used['torch'] = 0
    missed = [m for m in methods if m not in {a for a, _ in points}]
    reset(NEED)
    return {'points': sorted(f'{a} {b}: {n}' for (a, b), n in points.items()), 'bad': bad, 'locks': held,
            'by name': [m for m in methods if m not in counted], 'never hit': missed, 'ok': not bad and not held and not missed}
s_check('start 31 an interrupt in the line leaves nobody in it and no lock held', s31)
def s32():
    # The two orders that stand in for a lock (admit's and line_up's): a call that joins an empty line and a call that
    # arrives, in every order of the steps they make on the queue and on the calls under way (one step at a time, let go by
    # the case, which goes through every choice between the two there was). Never does the first in line go on alone while
    # the other goes on without the line; and where it saw the other only pass through, it is woken: with the other at its
    # end, nobody is left that could wake it (each look by itself 5 s apart here)
    look, wr._LEND_LOOK = wr._LEND_LOOK, 5
    dq, bad, seen = type(wr._lend_turn(0).queue), [], {'alone': 0, 'beside': 0, 'passed': 0}
    orders, was_line = set(), wr._Lend.line_up
    def one(prefix):
        t = wr._lend_turn(41)
        cv, state, go, free_, made, out = threading.Condition(), {'head': 'runs', 'new': 'runs'}, [None], [False], [], {}
        def step(what):
            who = threading.current_thread().name
            if who not in state or free_[0]:
                return
            with cv:
                state[who] = 'step'
                cv.notify_all()
                cv.wait_for(lambda: go[0] == who or free_[0], 20)
                go[0] = None
                made.append(f'{who[0]} {what}')
        def mark(who, what):
            with cv:
                state[who] = what
                cv.notify_all()
        class Q(dq):
            def append(self, x):
                step('joins')
                dq.append(self, x)
            # (both: a deque has a truth of its own up to Python 3.10, and its length for it from 3.11 on)
            def __bool__(self):
                if sys._getframe(1).f_code.co_name in ('admit', 'line_up'):
                    step('looks at the line')
                return dq.__len__(self) > 0
            def __len__(self):
                if sys._getframe(1).f_code.co_name in ('admit', 'line_up'):
                    step('looks at the line')
                return dq.__len__(self)
            def __getitem__(self, i):
                if sys._getframe(1).f_code.co_name == 'first':
                    step('looks at the line')
                return dq.__getitem__(self, i)
        class F(dict):
            def __setitem__(self, k, v):
                step('under way')
                dict.__setitem__(self, k, v)
            def __len__(self):
                if sys._getframe(1).f_code.co_name == 'line_up':
                    step('looks at the calls under way')
                return dict.__len__(self)
        class W(dq):
            def append(self, w):
                dq.append(self, w)
                if t.gen == sys._getframe(1).f_locals['g']:
                    # (it waits, until a wake takes its waiter)
                    mark(threading.current_thread().name, 'waits')
            def popleft(self):
                w = dq.popleft(self)
                mark('head', 'runs')
                return w
        t.queue, t.flying, t.waiters = Q(), F(), W()
        calls = {}
        def head():
            x = calls['head'] = wr._Lend(T(41), 'r', 64 * MiB, 0)
            x.turn = t
            x.line_up(0, whole=True)
            out['waited'] = x.waited
            made.append('h goes on')
            mark('head', 'ended')
        def new():
            x = calls['new'] = wr._Lend(T(41), 'r', 64 * MiB, 0)
            x.want = 0
            wr._Lend.line_up = lambda self, *a, **k: out.update(lined=True) if self is x else was_line(self, *a, **k)
            x.admit()
            if not out.get('lined'):
                step('ends')
                x.leave()
            mark('new', 'ended')
        th = [threading.Thread(target=f, name=n, daemon=True) for f, n in ((head, 'head'), (new, 'new'))]
        [h.start() for h in th]
        chosen, stuck = [], ''
        while True:
            with cv:
                if not cv.wait_for(lambda: 'runs' not in state.values(), 3):
                    stuck = 'no step made'
                    break
                ready = [n for n in ('head', 'new') if state[n] == 'step']
                if not ready:
                    stuck = 'not woken' if 'waits' in state.values() else ''
                    break
                pick = prefix[len(chosen)] if len(chosen) < len(prefix) else ready[0]
                chosen.append((pick, ready))
                go[0], state[pick] = pick, 'runs'
                cv.notify_all()
        if stuck:
            with cv:
                free_[0] = True
                cv.notify_all()
        [h.join(10) for h in th]
        wr._Lend.line_up = was_line
        [x.leave() for x in calls.values()]
        lined = bool(out.get('lined'))
        together = not lined and 'n ends' in made and 'h goes on' in made and made.index('h goes on') < made.index('n ends')
        seen['beside' if not lined else 'passed' if out.get('waited') else 'alone'] += 1
        orders.add(tuple(made))
        if stuck or together or any(h.is_alive() for h in th):
            bad.append((stuck or 'both went on', made))
        wr._lend_turns.pop(41, None)
        return chosen
    try:
        todo, runs = [[]], 0
        while todo and len(bad) < 3 and runs < 2000:
            prefix = todo.pop()
            chosen = one(prefix)
            runs += 1
            for i in range(len(prefix), len(chosen)):
                todo += [[c[0] for c in chosen[:i]] + [n] for n in chosen[i][1] if n != chosen[i][0]]
        # (a change as a call puts its waiter in: seen by the second look at gen, and not waited for)
        t = wr._lend_turn(42)
        class W(dq):
            def append(self, w):
                wake_line(t)
                dq.append(self, w)
        t.waiters = W()
        t0 = time.monotonic()
        t.wait(t.gen, 5)
        missed = time.monotonic() - t0 > 2 or bool(t.waiters)
        # (gen read before the look at the calls under way: one that ends right after that look is not waited for)
        class F(dict):
            def __len__(self):
                n = dict.__len__(self)
                if n and sys._getframe(1).f_code.co_name == 'line_up':
                    self.clear()
                    wake_line(t)
                return n
        was_look, t.waiters, t.flying = getattr(wr, '_LEND_LOOK', 0.05), dq(), F()
        wr._LEND_LOOK = 3
        x = wr._Lend(T(42), 'r', 64 * MiB, 0)
        x.turn = t
        t.flying[object()] = None
        t0 = time.monotonic()
        x.line_up(0, whole=True)
        x.leave()
        late_look = time.monotonic() - t0 > 1
        wr._LEND_LOOK, t.flying = was_look, {}
        # (gen changed before the waiting calls are looked for)
        class G(dq):
            def __len__(self):
                gens.append(t.gen)
                return dq.__len__(self)
        gens, g0, t.waiters = [], t.gen, G()
        wake_line(t)
        late_gen = gens != [t.gen] or t.gen == g0
        # (out of the line only once under way: the next in line does not miss it)
        class U(dq):
            def remove(self, x):
                under.append(x in t.flying)
                dq.remove(self, x)
        under, t.waiters, t.queue = [], dq(), U()
        x = wr._Lend(T(42), 'r', 64 * MiB, 0)
        x.turn = t
        x.line_up(0)
        x.leave()
        # (and with no change, it waits its time out and leaves no waiter behind)
        t.waiters = dq()
        t0 = time.monotonic()
        t.wait(t.gen, 0.02)
        missed = missed or bool(t.waiters) or time.monotonic() - t0 < 0.015
    finally:
        wr._LEND_LOOK, wr._Lend.line_up = look, was_line
        wr._lend_turns.pop(41, None)
        wr._lend_turns.pop(42, None)
    return {'seen': seen, 'runs': runs, 'orders': len(orders), 'bad': bad, 'missed': missed, 'late gen': late_gen, 'late look': late_look, 'under way': under,
            'ok': not bad and not missed and not late_gen and not late_look and under == [True] and not todo and len(orders) == runs and all(seen.values())}
s_check('start 32 a call that joins the line and one that arrives: one of the two sees the other', s32)
def s33():
    # Whose call an entry of the line is: a call of a thread that still runs stays, one of a thread that has ended goes at
    # the next look, whatever started the thread; the wrapper never asks threading whether a thread is alive
    # (Thread.is_alive() of Python 3.9 to 3.12, interrupted, marks a running thread as ended for good), nor for its list of
    # threads (a lock). In a forked child the entries of the parent's other threads are dead, and the thread itself is still known
    import _thread
    got, asked, t = {}, [], wr._lend_turn(43)
    # (Windows has no os.fork: the child's part is left out there)
    forks = hasattr(os, 'fork')
    forked = 0 if forks else 'no os.fork'
    me = wr._Lend(T(43), 'r', 64 * MiB, 0)
    was_alive, was_enum = threading.Thread.is_alive, threading.enumerate
    def start(how, f):
        if how == '_thread':
            _thread.start_new_thread(f, ())
        else:
            threading.Thread(target=f, daemon=how == 'daemon').start()
    def noted(name, f):
        def g(*a):
            if sys._getframe(1).f_code.co_filename == wr.__file__:
                asked.append(name)
            return f(*a)
        return g
    def look():
        threading.Thread.is_alive, threading.enumerate = noted('is_alive', was_alive), noted('enumerate', was_enum)
        try:
            wr._lend_prune(t, me)
        finally:
            threading.Thread.is_alive, threading.enumerate = was_alive, was_enum
        return len(t.queue), len(t.flying)
    for how in ('threading', 'daemon', '_thread'):
        there, end = threading.Event(), threading.Event()
        def f():
            x = wr._Lend(T(43), 'r', 64 * MiB, 0)
            t.queue.append(x)
            t.flying[x] = None
            there.set()
            end.wait(20)
        start(how, f)
        there.wait(10)
        running = [look(), look()]
        if how == '_thread' and forks:
            pid = os.fork()
            if pid == 0:
                c = t.queue[0]
                known = hasattr(c, 'owner') and c.owner() is None and wr._lend_turn(43) is not t and me.owner is wr._lend_me() and me.owner() is not None
                os._exit(0 if known else 1)
            forked = os.waitpid(pid, 0)[1]
        end.set()
        t0 = time.monotonic()
        while look() != (0, 0) and time.monotonic() - t0 < 5:
            time.sleep(0.005)
        got[how] = (running, look())
    got['asked'], got['forked'] = sorted(set(asked)), forked
    wr._lend_turns.pop(43, None)
    return {'got': got, 'ok': all(got[h] == ([(1, 1)] * 2, (0, 0)) for h in ('threading', 'daemon', '_thread')) and not asked and forked == (0 if forks else 'no os.fork')}
s_check('start 33 whose call an entry of the line is', s33)
def s34():
    # Another thread's pruning empties the queue between any two looks at it: the call goes on
    from collections import deque as dq
    t, looks, got = wr._lend_turn(44), [], {}
    class Q(dq):
        def looked(self, n):
            # (emptied right after a look that found an entry)
            if sys._getframe(2).f_code.co_name in ('line_up', 'first') and n and len(looks) < cuts:
                looks.append(n)
                self.clear()
        def __bool__(self):
            n = dq.__len__(self)
            self.looked(n)
            return n > 0
        def __len__(self):
            n = dq.__len__(self)
            self.looked(n)
            return n
        def __getitem__(self, i):
            x = dq.__getitem__(self, i)
            self.looked(dq.__len__(self))
            return x
    for cuts in range(4):
        looks, t.queue = [], Q()
        x = wr._Lend(T(44), 'r', 64 * MiB, 0)
        x.turn = t
        try:
            x.line_up(0, whole=True)
            got[cuts] = ''
        except Exception as e:
            got[cuts] = f'{type(e).__name__}: {e}'
        x.leave()
        got[cuts] = (got[cuts], len(looks), len(t.flying))
    wr._lend_turns.pop(44, None)
    return {'got': got, 'ok': all(v[0] == '' and v[2] == 0 for v in got.values()) and got[3][1] >= 1}
s_check('start 34 the queue emptied between two looks at it', s34)
# Python 3.14 leaves the NOT_TAKEN it puts after a conditional jump out of the exception table, also inside a try, so that an
# exception raised there skips the try's handlers and finally. Only a trace can raise there: that instruction does nothing
# and looks for no signal. So the sweeps that raise before every instruction pass over a NOT_TAKEN that the table has no
# entry for, and over nothing else (a jump back outside the table does look for signals). None before 3.14; on 3.15 those
# inside a try are in the table, and swept. passed: the ones a case passed over
passed, _outside = set(), {}
def outside(frame):
    code = frame.f_code
    if code not in _outside:
        import dis
        # (3.9 looks for no signal just before a try or a with: those are passed over too)
        old = sys.version_info[:2] == (3, 9)
        op = dis.opmap.get('NOT_TAKEN')
        table = [(e.start, e.end) for e in dis.Bytecode(code).exception_entries] if op is not None else []
        _outside[code] = {i.offset for i in dis.get_instructions(code) if i.opcode == op and not any(a <= i.offset < b for a, b in table)} if op is not None else (
            {i.offset for i in dis.get_instructions(code) if i.opname in ('SETUP_FINALLY', 'SETUP_WITH')} if old else ())
    if frame.f_lasti not in _outside[code]:
        return False
    passed.add((code.co_name, frame.f_lasti))
    return True
def at_step(k, f, names=None):
    # f with a KeyboardInterrupt raised before the k-th bytecode instruction it runs in the wrapper's functions (names: of those
    # alone): (the function and line where it was raised, or None, what f returned)
    n, where = [0], []
    def trace(frame, ev, arg):
        if frame.f_code.co_filename != wr.__file__ or (names and frame.f_code.co_name not in names):
            return None
        frame.f_trace_opcodes = True
        if ev == 'opcode' and not outside(frame):
            n[0] += 1
            if n[0] == k:
                where.append((frame.f_code.co_name, frame.f_lineno))
                raise KeyboardInterrupt
        return trace
    # (this frame's own flag first: Python 3.12 looks for one as settrace is called; and an interrupt raised as a generator is
    # closed is only printed)
    hook, sys.unraisablehook = sys.unraisablehook, lambda u: None
    sys._getframe().f_trace_opcodes = True
    sys.settrace(trace)
    try:
        r = f()
    except KeyboardInterrupt:
        r = 'KeyboardInterrupt'
    finally:
        sys.settrace(None)
        sys.unraisablehook = hook
    return (where[0] if where else None), r
def s35():
    # An interrupt before every instruction, one a run, of what is done after lost work: a loss noted, a block and an out kept
    # and entered, and both given back once the library says the device is clear. After each, no lock of the
    # wrapper is left held; a block is never freed twice, and is freed or still kept; and all is
    # given back at the next look, but for an entry interrupted once it is out of the list and an out not yet entered (kept
    # for good: listed). marked: where the thread stays marked as inside a request (_lend_inside; at the start of a finally):
    # never after _lend_done, as every later call of that thread would look nested and lend nothing; elsewhere only listed (the
    # call that these run in takes it out as it ends)
    d, steps, bad, good, marked = 45, {}, [], {}, set()
    passed.clear()
    freed, was_free = [], wr._lend_free
    wr._lend_free = lambda m, h: freed.append(h)
    def fresh():
        wr._lend_lost.clear()
        del wr._lend_kept[:], wr._kept_after_lost_work[:], freed[:]
        aside.pop(d, None)
        wr._lend_inside.clear()
        x = wr._Lend(T(d), 'r', 64 * MiB, 0)
        x.held, x.ptr, x.bytes, x.by = Held('torch', 0), 4096, 1, 'torch'
        return x, x.held, T(d)
    def lose(x, out):
        _lose_real(d)
    def give(x, out):
        # (as _lent_call: once more after an interrupt)
        try:
            x.give(True, True)
        except BaseException:
            if hasattr(x, 'keeps') or not any(h is x.held for h in wr._kept_after_lost_work):
                x.give(True, True)
            raise
    def outs(x, out):
        wr._lend_kept_memory([out], [None])
    def clear(x, out):
        wr._lend_clear(d)
    try:
        for name, f, before in (('lose', lose, ()), ('give', give, (lose,)), ('outs', outs, (lose,)), ('clear', clear, (lose, give, outs)),
                                ('done', lambda x, out: wr._lend_done(T(d)), (lose, give, outs))):
            for k in range(1, 5000):
                x, block, out = fresh()
                if name in ('outs', 'clear', 'done'):
                    wr._kept_after_lost_work.append(out)
                for g in before:
                    g(x, out)
                where, _ = at_step(k, lambda: f(x, out))
                if where is None:
                    break
                steps[name] = k
                if wr._lend_inside:
                    marked.add(where)
                    if name == 'done':
                        bad.append((name, where, 'left marked'))
                has = name in ('give', 'clear', 'done')
                kept = sum(h is block for h in wr._kept_after_lost_work)
                if has and not (kept or freed) or len(freed) > 1 or kept > 1:
                    bad.append((name, where, 'neither kept nor freed' if not (kept or freed) else (kept, len(freed))))
                left = [n for n, v in vars(wr).items() if type(v) is type(lock) and v.locked()]
                if left:
                    bad.append((name, where, 'left held', left))
                    [getattr(wr, n).release() for n in left]
                wr._lend_clear(d)
                # (kept for good: no entry left that would give it back)
                left = sum(h is block for h in wr._kept_after_lost_work) and not freed
                left_out = name != 'lose' and name != 'give' and any(h is out for h in wr._kept_after_lost_work)
                if left or left_out:
                    good.setdefault(name, set()).add(where[0])
                if d in wr._lend_lost or wr._lend_kept or len(freed) > 1 or name == 'give' and freed != [block]:
                    bad.append((name, where, 'after the next look', d in wr._lend_lost, len(wr._lend_kept), len(freed)))
                if len(bad) > 5:
                    break
    finally:
        fresh()
        wr._lend_free = was_free
    good = {k: sorted(v) for k, v in good.items()}
    return {'steps': steps, 'passed over': len(passed), 'bad': bad[:6], 'kept for good after': good, 'marked': sorted(marked), 'ok': not bad and len(steps) == 5}
s_check('start 35 an interrupt at any step after lost work', s35)
def s36():
    # An interrupt, or a signal handler's own exception, at four single points: in the search for nvCOMP (made again by the
    # next call; and a second thread's first call never enters the library before the path is set); as the outcome of a call
    # that worked is looked at (its block goes back, nothing is paused); once the allocator's block has come (it goes back)
    import tempfile
    got = {}
    env = os.environ.pop('CPPZARR_NVCOMP_LIBRARY', None)
    saved = {n: getattr(wr, n) for n in ('pybind11_gpu_set_nvcomp', '_nvcomp_looked', '_find_cufile')}
    with tempfile.TemporaryDirectory() as d:
        info, libs = os.path.join(d, 'nvidia_libnvcomp_cu12-6.1.0.dist-info'), os.path.join(d, 'nvidia', 'libnvcomp', 'lib64')
        os.makedirs(info); os.makedirs(libs)
        open(os.path.join(libs, 'libnvcomp.so.6'), 'w').close()
        with open(os.path.join(info, 'METADATA'), 'w') as f:
            f.write('Metadata-Version: 2.1\nName: nvidia-libnvcomp-cu12\nVersion: 6.1.0\n')
        with open(os.path.join(info, 'RECORD'), 'w') as f:
            f.write('nvidia/libnvcomp/lib64/libnvcomp.so.6,,\n')
        sys.path.insert(0, d)
        events = []
        def raises(e):
            def f():
                raise e
            return f
        try:
            wr.pybind11_gpu_set_nvcomp = lambda p: events.append('path')
            for how, e in (('interrupted', KeyboardInterrupt()), ('failed', RuntimeError('a stand-in'))):
                wr._nvcomp_looked, wr._find_cufile = False, raises(e)
                try:
                    wr._find_nvcomp()
                except BaseException as x:
                    events.append(type(x).__name__)
                wr._find_cufile = lambda: None
                wr._find_nvcomp()
                got['the search ' + how], events[:] = events[:], []
            wr._nvcomp_looked, wr._find_cufile = False, lambda: time.sleep(0.1)
            def first():
                wr._find_nvcomp()
                events.append('in')
            th = [threading.Thread(target=first) for _ in range(2)]
            [h.start() for h in th]
            [h.join() for h in th]
            got['two first calls'] = events[:]
        finally:
            sys.path.remove(d)
            for n, v in saved.items():
                setattr(wr, n, v)
            if env is not None:
                os.environ['CPPZARR_NVCOMP_LIBRARY'] = env
    class E(Exception):
        pass
    def at_point(x, point):
        d = 46
        wr._lend_lost.clear()
        aside.pop(d, None)
        reset(4 * NEED)
        lent('warm', T(d), hold=0.0)
        used0, kept0, hit = used['torch'], len(wr._kept_after_lost_work), []
        def prof(frame, ev, arg):
            if not hit and point(frame, ev, arg):
                hit.append(1)
                raise x
        sys.setprofile(prof)
        try:
            r = lent('m', T(d), hold=0.0)[1][:1]
        except BaseException as e:
            r = type(e).__name__
        finally:
            sys.setprofile(None)
        return r, len(hit), (used['torch'] - used0) >> 20, len(wr._kept_after_lost_work) - kept0, d in wr._lend_lost
    done_ = lambda f, ev, a: ev == 'call' and f.f_code is wr._work_may_run.__code__ and f.f_back.f_code.co_name == '_lend_called'
    come = lambda f, ev, a: ev == 'c_return' and f.f_code is wr._Lend._take.__code__ and getattr(a, '__name__', '') == 'append'
    got['a call that worked'] = at_point(KeyboardInterrupt(), done_)
    got['a block that came'] = at_point(E('a handler'), come)
    got['a block that came, an interrupt'] = at_point(KeyboardInterrupt(), come)
    return {'got': got, 'ok': got['the search interrupted'] == ['KeyboardInterrupt', 'path'] and got['the search failed'] == ['RuntimeError'] and
            got['two first calls'][0] == 'path' and got['two first calls'].index('in') > 0 and got['two first calls'].count('in') == 2 and
            all(got[k][1:] == (1, 0, 0, False) for k in got if k.startswith('a ')) and got['a call that worked'][0] == 'KeyboardInterrupt'}
s_check('start 36 single points of an interrupt', s36)
# (True: an interrupt before every bytecode instruction, minutes; False: where Python raises them)
EVERY = False
def s37():
    # A block from its grant to the end of its call, an interrupt at every step of the wrapper's in between, one a run: PyTorch's
    # by its address (the wrapper's own request and free, of a stand-in for torch) and CuPy's (held by an object); a call that works,
    # one that fails, one whose work may still run, and one that works with an exception of a signal handler's own. The
    # block goes back exactly once; that of work that may still run is kept, not freed, and goes back once when the library
    # says the device is clear. Listed where not
    import types
    out, d = {}, 47
    passed.clear()
    given, back = [], []
    # (C functions, as PyTorch's: a block of n bytes is its entry of pool taken out; given gets it once the call has ended)
    pool = {}
    raw_alloc, raw_free = pool.pop, back.append
    class Dev47:
        def __init__(self, i=d):
            self.id = i
        def use(self):
            pass
    fake = types.ModuleType('torch')
    fake._C = types.SimpleNamespace(_cuda_cudaCachingAllocator_raw_alloc=raw_alloc, _cuda_cudaCachingAllocator_raw_delete=raw_free)
    fake.cuda = types.SimpleNamespace(caching_allocator_alloc=lambda n, dev, stream: raw_alloc(n, stream), caching_allocator_delete=raw_free,
                                      current_device=lambda: d, _exchange_device=lambda i: d, _maybe_exchange_device=lambda i: d)
    # (CuPy's: a pointer object and its memory, which goes back by its free(), once, or as the object goes. Its device, d, is current)
    class PooledMemory:
        def __init__(self):
            self.ptr = 4096 * (len(given) + 1)
            given.append(self.ptr)
        def free(self):
            if self.ptr:
                self.ptr, p = 0, self.ptr
                back.append(p)
        __del__ = free
    class Block:
        def __init__(self, n):
            self.mem = PooledMemory()
            self.ptr = self.mem.ptr
    fake_cupy, memory = types.ModuleType('cupy'), types.ModuleType('cupy.cuda.memory')
    memory.PooledMemory = PooledMemory
    fake_cupy.cuda = types.SimpleNamespace(Device=Dev47, Stream=types.SimpleNamespace(null=Dev47(0)), get_current_stream=Dev47, alloc=Block,
                                           driver=types.SimpleNamespace(ctxGetCurrent=lambda: 1))
    # (there for the wrapper's own request and free alone: the rest of it asks the other stand-ins)
    def with_cupy(f):
        def g(*a):
            sys.modules.update({'cupy': fake_cupy, 'cupy.cuda.memory': memory})
            try:
                return f(*a)
            finally:
                for x in ('cupy', 'cupy.cuda.memory'):
                    sys.modules.pop(x, None)
        return g
    cupy_alloc, cupy_free = with_cupy(alloc_real), with_cupy(free_real)
    # (the exception of the last call: the program keeps it, as an interactive session does. Let go of, it would give back a block
    # that only its frames still hold)
    held_by = []
    ends = {'works': '', 'fails': 'GPU: a stand-in failed', 'lost': 'GPU: the GPU did not finish this read within 1 s: its work may still write into out',
            'handler': ''}
    def one(m, how, k, names=None):
        # (names: before every instruction of these functions alone)
        every = EVERY or names is not None
        del held_by[:]
        wr._lend_lost.clear()
        del wr._lend_kept[:], wr._kept_after_lost_work[:], given[:]
        gc.collect()
        for x in (wr._lend_inside, wr._lend_turns, wr._lend_nothing, wr._lend_refused, wr._lend_cupy_back):
            x.clear()
        del back[:]
        pool.update((i * MiB, i << 40) for i in range(1, 513))
        aside.pop(d, None)
        entered, n, where = [], [0], []
        del early[:]
        def call(mode, ptr, nbytes, holder=None):
            entered.append(nbytes)
            r_ = (ends[how], NEED, 0, NEED, False, False)
            holder.extend((None, how == 'lost', r_))
            return r_
        def step(frame):
            n[0] += 1
            if n[0] == k:
                where.append((frame.f_code.co_name, (frame.f_lineno or 0) - frame.f_code.co_firstlineno))
                raise KeyboardInterrupt if how != 'handler' else RuntimeError('a signal handler')
        def prof(frame, ev, arg):
            if (given or len(pool) < 512) and ev != 'c_call' and ev != 'c_exception' and frame.f_code.co_filename == wr.__file__ and not where:
                step(frame)
        def trace(frame, ev, arg):
            if frame.f_code.co_filename != wr.__file__ or (names and frame.f_code.co_name not in names):
                return None
            frame.f_trace_opcodes = True
            if ev == 'opcode' and (given or len(pool) < 512) and not outside(frame):
                step(frame)
            return trace
        hook, sys.unraisablehook = sys.unraisablehook, lambda u: None
        if every:
            sys._getframe().f_trace_opcodes = True
        (sys.settrace if every else sys.setprofile)(trace if every else prof)
        try:
            wr._lent_call(call, (T if m == 'torch' else C)(d), 'r', 64 * MiB, 0)
        except (KeyboardInterrupt, Exception) as x:
            held_by.append(x)
        finally:
            (sys.settrace if every else sys.setprofile)(None)
            sys.unraisablehook = hook
        given.extend(i << 40 for i in range(1, 513) if i * MiB not in pool)
        lost = how == 'lost' and bool(entered)
        kept, entries = len(wr._kept_after_lost_work), len(wr._lend_kept)
        v = []
        if len(back) != len(set(back)):
            v.append('freed twice')
        if lost and back:
            v.append('freed while its work may run')
        if lost and d not in wr._lend_lost:
            v.append('its GPU not paused')
        # (else the next in line could go on there first; where Python 3.10 and later can raise an interrupt)
        if lost and early and not every:
            v.append('out of the line before its GPU was paused')
        if not lost and kept:
            v.append('kept, its work ended')
        aside.pop(d, None)
        wr._lend_clear(d)
        # (two: a handler's exception as CuPy's block comes, taken for a refusal: the block goes back, and one is asked for again)
        if len(given) != 1 and not (len(given) == 2 and m == 'cupy' and how == 'handler'):
            v.append(f'{len(given)} given')
        if set(given) - set(back):
            v.append('kept for good' if wr._kept_after_lost_work else 'lost')
        if set(back) - set(given):
            v.append('one never given went back')
        if wr._lend_lost or wr._lend_kept:
            v.append('still paused')
        return where, v
    saved = {k: getattr(wr, k) for k in ('_lend_alloc', '_lend_free')}
    was, leave, early = sys.modules.get('torch'), wr._Lend.leave, []
    def leaves(self):
        if d not in wr._lend_lost:
            early.append(1)
        leave(self)
    steps = {}
    try:
        wr._Lend.leave = leaves
        wr._lend_small.clear()
        for m in ('torch', 'cupy'):
            wr._lend_alloc, wr._lend_free = (alloc_real, free_real) if m == 'torch' else (cupy_alloc, cupy_free)
            if m == 'torch':
                sys.modules['torch'] = fake
            # (and two short ones before every instruction of the call's own functions, whose end, _lent_over, is run again after an
            # interrupt in it. Of _lent_call, which does that, on Python 3.9 alone: later ones can raise there only as a call of it
            # returns, inside its try, which the others come through)
            own = ('_lent_call_once', '_lent_over', '_lent_end', '_lent_lost') + (('_lent_call',) if sys.version_info[:2] == (3, 9) else ())
            for how, names in [(h, None) for h in ends] + [('fails', own) if m == 'torch' else ('lost', own)]:
                for k in range(3):
                    one(m, how, 0)
                for k in range(1, 5000):
                    where, v = one(m, how, k, names)
                    if not where:
                        if v:
                            out.setdefault('uninterrupted', []).append((m, how, v))
                        break
                    steps[f'{m} {how}' + (' own' if names else '')] = k
                    for x in v:
                        at = out.setdefault(x, {}).setdefault('%s +%d' % where[0], {})
                        at[f'{m} {how}'] = at.get(f'{m} {how}', 0) + 1
            sys.modules.pop('torch', None)
    finally:
        for k, v in saved.items():
            setattr(wr, k, v)
        wr._Lend.leave = leave
        del held_by[:]
        if was is not None:
            sys.modules['torch'] = was
        for x in (wr._lend_inside, wr._lend_turns, wr._lend_nothing, wr._lend_lost, wr._lend_cupy_back):
            x.clear()
        del wr._lend_kept[:], wr._kept_after_lost_work[:]
    return {'steps': steps, 'passed over': len(passed), 'got': out, 'ok': not out and len(steps) == 10}
s_check('start 37 a lent block back exactly once, an interrupt at any step', s37)
def s38():
    # The release of what was kept after lost work: a second, whole one of another thread before every instruction of the first, one
    # a run, frees each block once and leaves alone what a later loss kept, also of an array that both losses kept; and an
    # allocator's free that raises before it took the address (a signal handler's own exception) leaves the block kept, one that
    # raises after it not
    d, was_free, got, bad, k = 48, wr._lend_free, {}, [], 1
    def keep(*entries):
        del wr._kept_after_lost_work[:], wr._lend_kept[:]
        wr._kept_after_lost_work.extend(e[3] for e in entries)
        wr._lend_kept.extend(entries)
    freed = []
    try:
        wr._lend_free = lambda m, h: freed.append(h)
        while k < 5000:
            # (losses 1 to 3 over, 9 not)
            a, b, array, later = (Held('torch', i) for i in range(4))
            keep((1, d, 'torch', a), (2, d, None, array), (3, d, 'torch', b), (9, d, None, array), (9, d, 'torch', later))
            n, hit, ended = [0], [], []
            del freed[:]
            def second():
                wr._lend_release(d, 5)
                ended.append(1)
            def trace(frame, ev, arg):
                if frame.f_code.co_filename != wr.__file__:
                    return None
                frame.f_trace_opcodes = True
                if ev == 'opcode':
                    n[0] += 1
                    if n[0] == k:
                        hit.append((frame.f_code.co_name, frame.f_lineno))
                        t = threading.Thread(target=second)
                        t.start()
                        t.join(30)
                return trace
            sys._getframe().f_trace_opcodes = True
            sys.settrace(trace)
            try:
                wr._lend_release(d, 5)
            except Exception as e:
                bad.append((k, hit, repr(e)))
            finally:
                sys.settrace(None)
            if not hit:
                break
            now = ([sum(x is y for x in freed) for y in (a, b, array, later)], [sum(x is y for x in wr._kept_after_lost_work) for y in (a, b, array, later)],
                   [e[0] for e in wr._lend_kept], len(ended), len(wr._lend_inside))
            if now != ([1, 1, 0, 0], [0, 0, 1, 1], [9, 9], 1, 0):
                bad.append((k, hit, now))
            k += 1
        for taken in (False, True):
            def raises(m, h):
                if taken:
                    h.pop()
                raise RuntimeError('a signal handler')
            wr._lend_free = raises
            keep((1, d, 'torch', [4096]))
            wr._lend_release(d, 5)
            got[f'raises, taken {taken}'] = [list(x) for x in wr._kept_after_lost_work]
    finally:
        wr._lend_free = was_free
        del wr._kept_after_lost_work[:], wr._lend_kept[:]
        wr._lend_inside.clear()
    return {'got': got, 'steps': k - 1, 'bad': bad[:4], 'ok': not bad and k > 50 and got == {'raises, taken False': [[4096]], 'raises, taken True': []}}
s_check('start 38 what is released after lost work goes back once', s38)
def s39():
    # A real interrupt pending as the binding of a whole read or write ends, which the wrapper sees at the interpreter's next
    # look for signals (in its handler, when the binding raises): PyErr_SetInterrupt, the holder's and the keeps' changes
    # (as endGpuCall and keepOnEscape make them) and the raise, all run from C by map, with no Python code between (none of them looks for signals itself). For
    # each way of lending, a call that says its work may still run, one from which an exception escapes the library, and
    # one that worked: after lost work the memory is kept, its GPU paused and _gpu_lost_work true until the library says
    # the device is clear; after the others nothing is. (An outcome not known keeps the memory for the life of the
    # process, and twice: once by the binding, once by the wrapper)
    # Then an interrupt before every instruction of the wrapper, one a run, of such calls, also of a read of two outs (a library call
    # each): once the binding has kept the memory its GPU is always paused, and after an error that says so each keep has
    # exactly one entry for its release (_lend_kept): a second would take out the keep of another call that lost work on
    # the same memory, which could then be freed while that work may still use it
    import collections, ctypes, functools, operator, shutil, signal, tempfile
    import numpy as np
    d, out, table, swept = 49, [], {}, {}
    passed.clear()
    words = {'read': 'GPU: the GPU did not finish this read within 1 s: its work may still write into out',
             'write': 'GPU: the GPU did not finish this write within 1 s: its work may still read the data'}
    how = {'first': None}
    def binding(op):
        def f(*a):
            # (the last three of both bindings: holder, keep, kept)
            holder, keep, kept = a[-3:]
            ends = how['ends'] if how['first'] is None else how['first']
            how['first'] = None
            lost, escapes = ends == 'lost', ends == 'escapes'
            if ends != 'works':
                aside[d] = 1
            r = (words[op] if lost else '', how['need'], 0, how['need'], False, False)
            P, steps = functools.partial, [P0(holder.append, None)]
            if how['signal']:
                steps.append(ctypes.pythonapi.PyErr_SetInterrupt)
            if lost or escapes:
                steps.append(P(kept.extend, keep))
            steps += [P(().__getitem__, 0)] if escapes else [P(holder.append, lost), P(holder.append, r)]
            list(map(operator.methodcaller('__call__'), steps))
            return r
        return f
    P0 = functools.partial
    face = {'data': (1 << 30, False), 'shape': (256, 256, 512), 'typestr': '<u2', 'version': 3, 'strides': None}
    class Mem39(T):
        __module__ = 'torch'
        __cuda_array_interface__, shape, ndim = face, face['shape'], 3
        dtype = np.dtype('<u2')
    class Other39:
        # (memory of no allocator)
        __cuda_array_interface__, shape, ndim = face, face['shape'], 3
        dtype = np.dtype('<u2')
    stand = {'_find_nvcomp': lambda: None, '_library_key': lambda m: None, '_stream_of': lambda *a: None, '_stream_handle': lambda s: 0,
             '_check_current_stream': lambda *a, **k: None, '_gpu_ready': lambda m, *a: m, '_lend_device_of': lambda m: d,
             'pybind11_read_zarr_gpu': binding('read'), 'pybind11_write_zarr_gpu': binding('write')}
    saved = {k: getattr(wr, k) for k in list(stand) + ['_lend_off']}
    mods = {k: sys.modules.pop(k) for k in ('torch', 'cupy') if k in sys.modules}
    was, tmp39 = signal.signal(signal.SIGINT, signal.default_int_handler), tempfile.mkdtemp()
    def fresh():
        for x in (wr._lend_lost, wr._lend_inside, wr._lend_turns, wr._lend_nothing, wr._lend_refused, wr._lend_starved, wr._lend_tights):
            x.clear()
        del wr._lend_kept[:], wr._kept_after_lost_work[:]
        aside.clear()
        used['torch'] = used['cupy'] = 0
    def go(op, m):
        if op == 'read':
            wr._read_gpu([('none.zarr', None, None, m)], None, 1, None)
        else:
            wr.write_zarr(os.path.join(tmp39, 'w.zarr'), m, chunks=[64, 64, 64])
    small, lenders = dict(wr._lend_small), dict(wr._lend_lenders)
    try:
        for k, v in stand.items():
            setattr(wr, k, v)
        for op in ('read', 'write'):
            for way in ('small', 'off', 'no allocator', 'lent'):
                for ends in ('lost', 'escapes', 'works'):
                    for sig in (False, True):
                        fresh()
                        wr._lend_small.clear()
                        wr._lend_lenders.clear()
                        wr._lend_off = way == 'off'
                        m = (Other39 if way == 'no allocator' else Mem39)() if way != 'small' and way != 'lent' else Mem39(d)
                        if way == 'off':
                            m = Mem39(d)
                        how.update(ends='works', signal=False, need=NEED if way == 'lent' else MiB)
                        for _ in range(3):
                            go(op, m)
                        if (way == 'small') != any(k[0] == op[0] for k in wr._lend_small):
                            out.append((op, way, 'not that way of lending'))
                        fresh()
                        how.update(ends=ends, signal=sig)
                        try:
                            go(op, m)
                            e = 'returned'
                        except KeyboardInterrupt:
                            e = 'interrupted'
                        except Exception as x:
                            e = type(x).__name__
                        kept = sum(x is m for x in wr._kept_after_lost_work)
                        now = (kept, d in wr._lend_lost, wr._gpu_lost_work(d))
                        blocks = used['torch'] > 0
                        aside.clear()
                        wr._lend_clear(d)
                        left = (sum(x is m for x in wr._kept_after_lost_work), bool(wr._lend_lost), len(wr._lend_kept), used['torch'] > 0)
                        lent = way == 'lent'
                        # (memory of no allocator is kept for the life of the process, as what an outcome not known kept)
                        want = {'lost': (1, True, True), 'escapes': (2, True, True), 'works': (0, False, False)}[ends]
                        want_left = {'lost': (int(way == 'no allocator'), False, 0, False), 'escapes': (2, False, 0, lent),
                                     'works': (0, False, 0, False)}[ends]
                        table[f'{op}, {way}, {ends}, ' + ('signal' if sig else 'no signal')] = [e, *now, *left]
                        if (now != want or left != want_left or blocks != (lent and ends != 'works') or
                                e != ('interrupted' if sig else {'lost': 'GpuError', 'escapes': 'IndexError', 'works': 'returned'}[ends])):
                            out.append((op, way, ends, sig, e, now, left, blocks))
        class Mem39F(Mem39):
            __module__ = 'torch'
            __cuda_array_interface__ = dict(face, strides=(2, 512, 131072))
        for op, way, ends, orders in (('read', 'small', 'lost', 'C'), ('write', 'small', 'lost', 'C'), ('read', 'off', 'lost', 'C'), ('write', 'off', 'lost', 'C'),
                                      ('read', 'off', 'lost', 'CF'), ('read', 'off', 'escapes', 'C'), ('write', 'off', 'escapes', 'C')):
            fresh()
            wr._lend_small.clear()
            wr._lend_lenders.clear()
            wr._lend_off = way == 'off'
            how.update(ends='works', signal=False, need=MiB)
            for _ in range(3):
                go(op, Mem39(d))
            seen, learnt = collections.Counter(), (dict(wr._lend_small), dict(wr._lend_lenders))
            # (before the binding is reached every 50th instruction only, then back to the last of those: each one from there on)
            k, by = 1, 50
            while k < 20000:
                # (each run from the same state: what a run learns or forgets would change the next one's steps)
                fresh()
                for x, y in zip((wr._lend_small, wr._lend_lenders), learnt):
                    x.clear()
                    x.update(y)
                ms = [{'C': Mem39, 'F': Mem39F}[o](d) for o in orders]
                how.update(ends=ends, first='works' if len(ms) > 1 else None)
                def f():
                    try:
                        if len(ms) > 1:
                            wr._read_gpu([('none.zarr', None, None, m) for m in ms], None, 1, None)
                        else:
                            go(op, ms[0])
                    except Exception:
                        pass
                where, _ = at_step(k, f)
                state = ([sum(x is m for x in wr._kept_after_lost_work) for m in ms], [sum(e[3] is m for e in wr._lend_kept) for m in ms], d in wr._lend_lost, wr._gpu_lost_work(d))
                began = bool(aside)
                one = [1] * len(ms)
                if not began:
                    good = state == ([0] * len(ms), [0] * len(ms), False, False)
                elif ends == 'lost':
                    good = state == (one, one, True, True)
                else:
                    good = min(state[0]) >= 1 and state[1:] == ([0], True, True)
                if not good and len(out) < 8:
                    out.append((op, way, ends, orders, k, where, state))
                seen[began] += where is not None
                if by > 1 and (began or where is None):
                    k, by = max(1, k - by), 1
                    seen.clear()
                    continue
                if where is None:
                    break
                k += by
            how['first'] = None
            swept[f'{op}, {way}, {ends}, {orders}'] = seen[True]
            if where is not None or seen[True] < 20:
                out.append((op, way, ends, orders, 'steps', dict(seen), where))
    finally:
        for k, v in saved.items():
            setattr(wr, k, v)
        sys.modules.update(mods)
        signal.signal(signal.SIGINT, was)
        fresh()
        for x, y in ((wr._lend_small, small), (wr._lend_lenders, lenders)):
            x.clear()
            x.update(y)
        shutil.rmtree(tmp39, ignore_errors=True)
    return {'cases': len(table), 'steps': swept, 'passed over': len(passed), 'bad': out[:8], 'ok': not out and len(table) == 48 and len(swept) == 7}
s_check('start 39 an interrupt pending as a read or a write ends', s39)
def s40():
    # A signal handler's own exception, as the TimeoutError of an alarm that limits a call's time, while an allocator or the
    # driver is asked for something that takes 1 ms or more, by a real timer: it goes on to the caller, wherever it comes in the
    # request, with no block lost or kept, the line empty, and the next call lent (also one that took a chunk of CuPy's pool
    # whole: the pool still holds it, and the next call may count on it). An allocator's own error is a refusal as before
    import signal, types
    d, got, bad = 50, {}, []
    class Own(Exception):
        pass
    inside, fired, raised = [False], [0], [None]
    def on(sig, frame):
        # (one that comes late, the request over, is not counted and raises nothing)
        if inside[0]:
            fired[0] += 1
            raise raised[0]('the time is over')
    rnd = random.Random(40)
    def slow():
        # (asleep for 1 to 2 ms, the timer going off meanwhile)
        inside[0] = True
        signal.setitimer(signal.ITIMER_REAL, 1e-4 + rnd.random() * 7e-4)
        try:
            time.sleep(0.002)
        finally:
            inside[0] = False
            signal.setitimer(signal.ITIMER_REAL, 0)
    nth, was_alloc = [0], wr._lend_alloc
    def slow_alloc(m, n, device, stream, *grant):
        nth[0] -= 1
        if nth[0] == 0:
            slow()
        return was_alloc(m, n, device, stream, *grant)
    class Ctx:
        # (the device asked for is the current one)
        def __init__(self, i=d):
            self.id = i
    class Pool:
        def free_all_blocks(self):
            slow()
        def free_bytes(self):
            return 0
        def malloc(self, n):
            pass
    cp = types.ModuleType('cupy')
    def info(device=d):
        slow()
        return (0, 0)
    cp.cuda = types.SimpleNamespace(Device=Ctx, get_allocator=lambda p=Pool(): p.malloc, runtime=types.SimpleNamespace(memGetInfo=info),
                                    driver=types.SimpleNamespace(ctxGetCurrent=lambda: 1))
    th = types.ModuleType('torch')
    th.cuda = types.SimpleNamespace(mem_get_info=info, memory_stats_as_nested_dict=lambda device: {}, current_device=lambda: d,
                                    _exchange_device=lambda i: d, _maybe_exchange_device=lambda i: d)
    def the_call(n, **k):
        def f():
            nth[0] = n
            wr._lent_call(make_call('a', 0.0, **k), T(d), 'r', 64 * MiB, 0)
        return f
    def caches():
        x = wr._Lend(T(d), 'r', 64 * MiB, 0)
        nth[0] = 1
        x.caches_back()
    places = {'a block': the_call(1), 'a block for the run once more': the_call(2, fail_first='x'), 'the caches back': caches,
              "CuPy's pool emptied": lambda: free_all_real(d), "the rooms, PyTorch's": lambda: rooms_real(('torch',), d),
              "the rooms, CuPy's": lambda: rooms_real(('cupy',), d), 'the free memory, CuPy': lambda: device_free_real(d),
              'the free memory': lambda: free_memory_real(('torch',), d)}
    mods, handler = {k: sys.modules.get(k) for k in ('torch', 'cupy')}, signal.signal(signal.SIGALRM, on)
    total40, free40 = getattr(wr, '_lend_total', None), wr._lend_device_free
    try:
        wr._lend_total = lambda m, device: 1 << 40
        wr._lend_alloc = slow_alloc
        for raised[0] in (TimeoutError, Own):
            for place, f in places.items():
                aside.pop(d, None)
                wr._lend_lost.clear()
                reset(8 * NEED)
                sys.modules.pop('torch', None)
                sys.modules.pop('cupy', None)
                lent('warm', T(d), hold=0.0)
                used0, kept0, fired[0], seen, others = used['torch'], len(wr._kept_after_lost_work), 0, 0, []
                sys.modules.update(torch=th, cupy=cp)
                # (until 20 went off inside the request: on a busy machine the timer can come late)
                until40 = time.monotonic() + 10
                while fired[0] < 20 and time.monotonic() < until40:
                    wr._lend_refused.clear()
                    try:
                        f()
                    except (TimeoutError, Own):
                        seen += 1
                    except Exception as e:
                        others.append(repr(e)[:80])
                t = wr._lend_turns.get(d)
                left = [used['torch'] - used0, len(wr._kept_after_lost_work) - kept0, len(wr._lend_inside), d in wr._lend_lost,
                        len(t.queue) + len(t.flying) if t is not None else 0]
                sys.modules.pop('torch', None)
                sys.modules.pop('cupy', None)
                nth[0] = 0
                log.clear()
                after = lent('next', T(d), hold=0.0)
                block = starts('next')
                got[f'{place}, {raised[0].__name__}'] = [fired[0], seen]
                if not (fired[0] >= 20 and seen >= 0.95 * fired[0] and left == [0, 0, 0, False, 0] and not others and
                        after == (1, '') and block == [('next', NEED >> 20)]):
                    bad.append((place, raised[0].__name__, fired[0], seen, left, others[:2], after, block))
            # (CuPy's pool, the device with nothing free: it is asked only for the chunk it was given back, taken whole)
            reset(0, NEED)
            wr._lend_cupy_back.clear()
            wr._lend_device_free = lambda device: None
            lent('warm c', C(d), hold=0.0)
            lent('warm c', C(d), hold=0.0)
            wr._lend_device_free = lambda device: 0
            fired[0], seen, blocks = 0, 0, []
            until40 = time.monotonic() + 10
            while fired[0] < 20 and time.monotonic() < until40:
                wr._lend_refused.clear()
                nth[0] = 1
                try:
                    wr._lent_call(make_call('c', 0.0), C(d), 'r', 64 * MiB, 0)
                except raised[0]:
                    seen += 1
                nth[0] = 0
                log.clear()
                lent('next', C(d), hold=0.0)
                blocks.append(starts('next') == [('next', NEED >> 20)])
            back40 = [list(b.chunks) for k, b in wr._lend_cupy_back.items() if k[0] == d]
            got[f"CuPy's chunk, {raised[0].__name__}"] = [fired[0], seen, sum(blocks), len(blocks)]
            if fired[0] < 20 or seen < 0.95 * fired[0] or not all(blocks) or back40 != [[NEED]] or used['cupy']:
                bad.append(("CuPy's chunk", raised[0].__name__, fired[0], seen, sum(blocks), len(blocks), back40))
            wr._lend_device_free = free40
        # (an allocator's own: the call runs without a block)
        def own(name, base, module):
            return type(name, (base,), {'__module__': module})
        for e in (RuntimeError('CUDA out of memory'), RuntimeError('a stand-in'), MemoryError(), own('OutOfMemoryError', RuntimeError, 'torch')('x'),
                  own('OutOfMemoryError', MemoryError, 'cupy.cuda.memory')('x'), own('CUDARuntimeError', Exception, 'cupy_backends.cuda.api.runtime')('x'),
                  TypeError('x'), AttributeError('x'), ValueError('x'), KeyError('x'), IndexError('x'), ImportError('x'),
                  AssertionError('x'), FutureWarning('x'), SystemError('x'), own('Mine', MemoryError, '__main__')('x')):
            reset(8 * NEED)
            def refuses(m, n, device, stream, *grant):
                raise e
            wr._lend_alloc = refuses
            r = lent('refused', T(d), hold=0.0)
            if r != (1, '') or starts('refused') != [('refused', 0)]:
                bad.append(('a refusal', repr(e), r, starts('refused')))
        # (and what is not: it goes on)
        for e in (Exception('x'), OSError('x'), own('Mine', RuntimeError, '__main__')('x')):
            reset(8 * NEED)
            def refuses(m, n, device, stream, *grant):
                raise e
            wr._lend_alloc = refuses
            try:
                wr._lent_call(make_call('on', 0.0), T(d), 'r', 64 * MiB, 0)
                bad.append(('went on as a refusal', repr(e)))
            except Exception as x:
                if x is not e:
                    bad.append(('another error', repr(e), repr(x)))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        wr._lend_alloc, wr._lend_device_free = was_alloc, free40
        if total40 is not None:
            wr._lend_total = total40
        else:
            del wr._lend_total
        for k, v in mods.items():
            if v is not None:
                sys.modules[k] = v
            else:
                sys.modules.pop(k, None)
        reset(10 * NEED)
    return {'fired, seen': got, 'bad': bad[:6], 'ok': not bad and len(got) == 18}
if hasattr(__import__('signal'), 'setitimer'):
    s_check("start 40 a signal handler's own exception is not taken for a refusal", s40)
sres['start 5 nothing before start 1 sent the bit'] = {'bits before': bits_before, 'allocators asked before': creads_before,
                                                      'ok': bits_before['nonzero'] == 0 and bits_before['calls'] > 0}
for k_, v_ in sres.items():
    res[k_] = v_
# 18. blocks kept after lost work, released once the library says the GPU is clear (stand-ins, no GPU; since L6 the
# library's answer, aside[device], decides, not the call's memory or when it began). K1 a lent call whose binding says
# its work may still write into out: its block kept (the budget still counts it), one entry; once that work has ended, a
# later call on that GPU: the block back, nothing kept, the pause ended. K2 a call inside the binding when another call
# loses its work, which then works while that work still runs: the other's block still kept and the GPU still paused;
# once it has ended, the next call releases both. K3 a call on interface-only memory that works while the work still
# runs: nothing released. K4 a call on another GPU: nothing released here (then, the work ended, a call releases it).
# K5 an outcome not known (KeyboardInterrupt after the marker): the block kept and never entered, still kept after later
# calls. K6 the allocator's whole budget is the kept block, the GPU paused, the work ended: the next call, asked at
# admit, finds the GPU clear: the block is released, the pause ends, and the call is lent what it needed at once.
# K7 a forked child has no entries
kept_of = lambda: getattr(wr, '_lend_kept', [])
def blk_call(name, lost=False, need=NEED, needs_block=False, hold=0.0, ends=None):
    # (a stand-in binding: "Not enough GPU memory" whenever it is lent no block and needs_block; lost: its work may
    # still run; ends 'entered': KeyboardInterrupt after the marker)
    n = {'runs': 0, 'blocks': []}
    def call(mode, ptr, nbytes, holder=None):
        holder.append(None)
        if ends == 'entered':
            raise KeyboardInterrupt
        n['runs'] += 1
        n['blocks'].append(nbytes >> 20)
        time.sleep(hold)
        if lost:
            r = ('GPU: the GPU did not finish this read within 1 s: its work may still write into out', need, 0)
        elif needs_block and not nbytes:
            r = ('GPU: Not enough GPU memory for this read (100 MiB more needed, 1 MiB free): stand-in', need, 0)
        else:
            r = ('', need, 0)
        holder.append(wr._work_may_run(r[0]))
        holder.append(r)
        return r
    call.n = n
    return call
def run_k(mem, call, kind='r', nb=64 * MiB):
    try:
        wr._lent_call(call, mem, kind, nb, 0, **started_now())
        return ''
    except BaseException as e:
        return f'{type(e).__name__}: {e}'[:160]
kres = {}
def k_check(name, f):
    try:
        kres[name] = f()
    except Exception as e:
        kres[name] = {'error': f'{type(e).__name__}: {e}'[:300], 'ok': False}
reset(10 * NEED)
wr._lend_lost.clear()
wr._kept_after_lost_work.clear()
def k1():
    d = 3
    run_k(T(d), blk_call('warm'))
    e1 = run_k(T(d), blk_call('lost', lost=True))
    kept1, used1, ent1, paused1 = len(wr._kept_after_lost_work), used['torch'], len(kept_of()), d in wr._lend_lost
    aside[d] = 0
    e2 = run_k(T(d), blk_call('works'))
    return {'lost': e1[:60], 'kept, used MiB, entries, paused': (kept1, used1 >> 20, ent1, paused1),
            'after': (len(wr._kept_after_lost_work), used['torch'] >> 20, len(kept_of()), d in wr._lend_lost, e2),
            'ok': 'may still' in e1 and kept1 == 1 and used1 == NEED and ent1 == 1 and paused1 and not wr._kept_after_lost_work and
            used['torch'] == 0 and not kept_of() and d not in wr._lend_lost and not e2}
k_check('K1 a kept block goes back after a later call works', k1)
def k2():
    d = 4
    run_k(T(d), blk_call('warm'))
    got = {}
    ta = threading.Thread(target=lambda: got.setdefault('a', run_k(T(d), blk_call('a', hold=1.0))))
    ta.start()
    time.sleep(0.3)
    eb = run_k(T(d), blk_call('b', lost=True))
    ta.join(30)
    still = (len(wr._kept_after_lost_work), len(kept_of()), d in wr._lend_lost, used['torch'] >> 20)
    aside[d] = 0
    ec = run_k(T(d), blk_call('c'))
    return {'a': got.get('a'), 'b': eb[:60], 'after a': still, 'after c': (len(wr._kept_after_lost_work), len(kept_of()), d in wr._lend_lost,
            used['torch'] >> 20), 'ok': got.get('a') == '' and 'may still' in eb and still == (1, 1, True, NEED >> 20) and not ec and
            not wr._kept_after_lost_work and not kept_of() and d not in wr._lend_lost and used['torch'] == 0}
k_check('K2 a call that ends while the lost work runs releases nothing', k2)
def k3k4():
    d = 0
    run_k(T(d), blk_call('warm'))
    e1 = run_k(T(d), blk_call('lost', lost=True))
    lenders0 = dict(wr._lend_lenders)
    wr._lend_lenders.clear()
    e3 = run_k(Cai(), blk_call('cai'))
    wr._lend_lenders.update(lenders0)
    k3 = len(wr._kept_after_lost_work) == 1 and len(kept_of()) == 1 and used['torch'] == NEED
    e4 = run_k(T(1), blk_call('other gpu'))
    k4 = len(wr._kept_after_lost_work) == 1 and len(kept_of()) == 1 and used['torch'] == NEED
    aside[d] = 0
    e5 = run_k(T(d), blk_call('works'))
    return {'errors': (e1[:40], e3, e4, e5), 'K3': k3, 'K4': k4, 'ok': 'may still' in e1 and not e3 and not e4 and not e5 and k3 and k4 and
            not wr._kept_after_lost_work and not kept_of() and used['torch'] == 0}
k_check('K3 K4 interface-only memory while the work runs, and another GPU, release nothing', k3k4)
def k5():
    d = 2
    run_k(T(d), blk_call('warm'))
    k0, e0, u0 = len(wr._kept_after_lost_work), len(kept_of()), used['torch']
    e1 = run_k(T(d), blk_call('entered', ends='entered'))
    a = (len(wr._kept_after_lost_work) - k0, len(kept_of()) - e0)
    run_k(T(d), blk_call('works 1'))
    run_k(T(d), blk_call('works 2'))
    b = (len(wr._kept_after_lost_work) - k0, len(kept_of()) - e0, (used['torch'] - u0) >> 20)
    for h in list(wr._kept_after_lost_work[k0:]):
        free(h.m, h)
    del wr._kept_after_lost_work[k0:]
    return {'interrupt': e1, 'kept, entries': a, 'after two calls': b,
            'ok': e1.startswith('KeyboardInterrupt') and a == (1, 0) and b == (1, 0, NEED >> 20)}
k_check('K5 an outcome not known stays kept', k5)
def k6():
    d = 5
    reset(NEED)
    run_k(T(d), blk_call('warm'))
    e1 = run_k(T(d), blk_call('lost', lost=True))
    a = (used['torch'] >> 20, d in wr._lend_lost)
    aside[d] = 0
    c = blk_call('next', needs_block=True)
    e2 = run_k(T(d), c)
    return {'lost': e1[:40], 'used, paused': a, 'next': (c.n, e2[:200]), 'after': (len(wr._kept_after_lost_work), len(kept_of()), d in wr._lend_lost),
            'ok': 'may still' in e1 and a == (NEED >> 20, True) and not e2 and c.n['blocks'] == [NEED >> 20] and
            not wr._kept_after_lost_work and not kept_of() and d not in wr._lend_lost}
k_check('K6 the GPU found clear at admit: the kept block goes back and the call is lent it at once', k6)
def k7():
    # (no os.fork on Windows: skipped there before its lost call, which would leave GPU 6 paused and its block kept for
    # the cases after it)
    if not hasattr(os, 'fork'):
        return {'skipped': 'no os.fork', 'ok': True}
    reset(10 * NEED)
    d = 6
    run_k(T(d), blk_call('warm'))
    run_k(T(d), blk_call('lost', lost=True))
    before = len(kept_of())
    # (and none of the parent's answers whether anything is cached)
    wr._lend_nothing[d] = (4, time.monotonic(), ('torch',))
    if hasattr(wr, '_lend_starved'):
        wr._lend_starved[('a kind', d)] = True
    if hasattr(wr, '_lend_tights'):
        wr._lend_tights[('a kind', d)] = True
    if hasattr(wr, '_lend_inside'):
        wr._lend_inside[threading.get_ident()] = 1
    pid = os.fork()
    if pid == 0:
        os._exit(1 if kept_of() or wr._lend_lost else 2 if wr._lend_nothing else 3 if getattr(wr, '_lend_starved', None) else
                 4 if getattr(wr, '_lend_inside', None) else 5 if getattr(wr, '_lend_tights', None) else 0)
    _, status = os.waitpid(pid, 0)
    wr._lend_nothing.pop(d, None)
    getattr(wr, '_lend_starved', {}).clear()
    getattr(wr, '_lend_tights', {}).clear()
    getattr(wr, '_lend_inside', {}).clear()
    aside[d] = 0
    run_k(T(d), blk_call('works'))
    return {'entries before': before, 'child status': status, 'ok': before == 1 and status == 0 and not kept_of()}
k_check('K7 a forked child has no entries', k7)
reset(10 * NEED)
for k_, v_ in kres.items():
    res['kept ' + k_] = v_
# 19. E1: outs and data kept after an error that says work may still run, let go by a later call's passage (stand-in
# bindings and tensors, no GPU): a tensor out kept after a work-may-run result is let go by a later call that works, begun
# after; an interface-only out stays kept; after an outcome not known (KeyboardInterrupt after the marker) the out stays
# kept; the same with CPPZARR_GPU_LEND=0; a write's data and the wrapper's copy of it
plan19 = {'how': ''}
def bind19(*a, **k):
    lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
    holder.append(None)
    if plan19['how'] == 'entered':
        plan19['how'] = ''
        raise KeyboardInterrupt
    write = len(a) > 12
    interrupt = plan19['how'] in ('interrupt-lost', 'interrupt-clean')
    if plan19['how'] == 'interrupt-clean':
        plan19['how'] = ''
    if plan19['how'] in ('lost', 'interrupt-lost'):
        plan19['how'] = ''
        kept_.extend(keep_)
        err = 'GPU: the GPU did not finish this ' + ('write within 1 s: its work may still read the data' if write else
                                                     'read within 1 s: its work may still write into out')
    else:
        err = ''
    r = (err, 2 * MiB, 0)
    holder.append(wr._work_may_run(err))
    holder.append(r)
    if interrupt:
        # (as an interrupt that came during the library call: raised at the interpreter's first check after the binding)
        raise KeyboardInterrupt
    return r
saved19 = (wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of)
wr.pybind11_read_zarr_gpu = wr.pybind11_write_zarr_gpu = bind19
wr._find_nvcomp = lambda: None
wr._check_current_stream = lambda a, what: None
wr._stream_of = lambda a, what='out': None
class Cai19:
    def __init__(self):
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': (16, 16, 16), 'typestr': '<u2', 'version': 3}
        self.shape, self.ndim = (16, 16, 16), 3
def kept19(x):
    return any(y is x for y in wr._kept_after_lost_work)
def rd19(mem, how=''):
    # (a call that is not to lose work comes after the work lost before it has ended: the library's answer then 0)
    if not how:
        aside.clear()
    plan19['how'] = how
    try:
        wr._read_gpu([(os.path.join(ldir, 'none.zarr'), None, None, mem)], None, 1, None)
        return ''
    except BaseException as e:
        return type(e).__name__
def wt19(mem, how=''):
    if not how:
        aside.clear()
    plan19['how'] = how
    try:
        wr.write_zarr(os.path.join(ldir, 'e1.zarr'), mem, chunks=[16, 16, 16])
        return ''
    except BaseException as e:
        return type(e).__name__
eres = {}
for lend0 in (False, True):
    tag = ' LEND=0' if lend0 else ''
    if lend0:
        os.environ['CPPZARR_GPU_LEND'] = '0'
    wr._lend_off = None
    try:
        t1 = TT(shape=(16, 16, 16))
        e = rd19(t1, 'lost')
        a = kept19(t1)
        e2 = rd19(TT(shape=(16, 16, 16)))
        eres['tensor out' + tag] = (e, a, e2, kept19(t1), a and not e2 and not kept19(t1))
        c1 = Cai19()
        e = rd19(c1, 'lost')
        a = kept19(c1)
        rd19(TT(shape=(16, 16, 16)))
        eres['interface-only out' + tag] = (e, a, kept19(c1), a and kept19(c1))
        t2 = TT(shape=(16, 16, 16))
        e = rd19(t2, 'entered')
        a = kept19(t2)
        rd19(TT(shape=(16, 16, 16)))
        eres['out after an outcome not known' + tag] = (e, a, kept19(t2), e == 'KeyboardInterrupt' and a and kept19(t2))
        d1 = TT(shape=(16, 16, 16))
        d2 = TT(shape=(16, 16, 16), strides=(0, 16, 1))
        copies = {'n': 0}
        copied = []
        _cont = TT.contiguous
        def cont(self):
            c = _cont(self)
            copied.append(c)
            return c
        TT.contiguous = cont
        try:
            e = wt19(d1, 'lost')
            # (PyTorch, asked for its device around the copy)
            sys.modules['torch'] = type(sys.implementation)(cuda=type(sys.implementation)(current_device=lambda: 0, _exchange_device=lambda d: 0, _maybe_exchange_device=lambda d: 0))
            e_ = wt19(d2, 'lost')
        finally:
            TT.contiguous = _cont
            sys.modules.pop('torch', None)
        a = (kept19(d1), kept19(d2), bool(copied) and kept19(copied[-1]))
        e2 = wt19(TT(shape=(16, 16, 16)))
        b = (kept19(d1), kept19(d2), bool(copied) and kept19(copied[-1]))
        eres['write data and copy' + tag] = (e, e_, a, b, a == (True, True, True) and b == (False, False, False) and not e2)
        # (I1: an interrupt as the binding returns "work may still run", on the inline path (a small kind, or LEND=0): the
        # GPU paused, the out or data kept and entered for release; with the marker alone, paused and kept, not entered;
        # once the library says the GPU is clear (since L6), a later call ends the pause and lets go what was entered)
        sh19 = (16, 16, 16)
        for i in range(2):
            rd19(TT(shape=sh19)); wt19(TT(shape=sh19))
        inline = lend0 or (any(k[0] == 'r' and k[1] is TT for k in wr._lend_small) and any(k[0] == 'w' and k[1] is TT for k in wr._lend_small))
        for how in ('interrupt-lost', 'entered'):
            for what, f19 in (('read', rd19), ('write', wt19)):
                wr._lend_lost.clear()
                m19 = TT(shape=sh19)
                e = f19(m19, how)
                st = (0 in wr._lend_lost, kept19(m19), any(x[3] is m19 for x in wr._lend_kept))
                e2 = f19(TT(shape=sh19))
                st2 = (0 in wr._lend_lost, kept19(m19))
                want = (True, True, how == 'interrupt-lost')
                eres[f'{what} interrupted ({how}){tag}'] = (e, inline, st, st2, e == 'KeyboardInterrupt' and inline and st == want and
                                                         not e2 and st2 == (False, how == 'entered'))
                del wr._kept_after_lost_work[:]
                del wr._lend_kept[:]
    finally:
        os.environ['CPPZARR_GPU_LEND'] = '1'
        wr._lend_off = None
        del wr._kept_after_lost_work[:]
        wr._lend_lost.clear()
        if hasattr(wr, '_lend_kept'):
            del wr._lend_kept[:]
(wr.pybind11_read_zarr_gpu, wr.pybind11_write_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of) = saved19
wr._check_library_stream = _check_library_stream0
res['outs let go'] = {'got': {k: v[:-1] for k, v in eres.items()}, 'ok': all(v[-1] for v in eres.values())}
# 20. work lost on a GPU while a call waits in its line (stand-ins, no GPU). F1: a lent call B under way on a GPU, then
# failing with an error that says its work may still run; meanwhile a call A on that GPU got (a) the library's give-back
# words, (b) "Not enough GPU memory", or (d) a refusal as it was admitted, and waits in line: once B has lost its work,
# A asks no allocator for anything (no whole-device request, no block), as a refusal would wait for that work; (c) a
# give-back whose wait runs out beside another lent call under way (no loss) makes no whole-device request. Still made:
# the give-back with no loss (one whole-device request, then a block), and the plain line's block with no loss
reset(10 * NEED)
wr._lend_lost.clear()
del wr._kept_after_lost_work[:]
if hasattr(wr, '_lend_kept'):
    del wr._lend_kept[:]
wr._lend_total = lambda m, device: TOTAL
timed = []
_alloc20 = wr._lend_alloc
def alloc20(m, n, device, stream, *grant):
    try:
        r = _alloc20(m, n, device, stream, *grant)
        timed.append((time.monotonic(), n >> 20, True))
        return r
    except Exception:
        timed.append((time.monotonic(), n >> 20, False))
        raise
wr._lend_alloc = alloc20
fres = {}
def f_check(name, f):
    try:
        fres[name] = f()
    except Exception as e:
        fres[name] = {'error': f'{type(e).__name__}: {e}'[:300], 'ok': False}
NEM = 'GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free): x'
def b_and_a(d, a_first, b_lost, b_hold=1.0, warm=False, plain=False):
    # (B on device d holds b_hold s, then fails lost or works; A begins 0.3 s after it: a stand-in giving a_first, then
    # success (plain: a lent call of its own, refused as it is admitted). Returns A's result, B's, the asks made after
    # B's library call ended, all asks of the case)
    if warm:
        lent(f'warm {d}', T(d), hold=0)
        lent(f'warm {d}', T(d), hold=0)
    del timed[:]
    got = {}
    tb = threading.Thread(target=lambda: got.setdefault('b', lent(f'B{d}', T(d), hold=b_hold, lost=b_lost)))
    tb.start()
    time.sleep(0.3)
    if plain:
        ta = threading.Thread(target=lambda: got.setdefault('a', lent(f'A{d}', T(d), hold=0.0)))
    else:
        ta = threading.Thread(target=lambda: got.setdefault('a', run_seq([a_first, ''], T(d))))
    ta.start()
    ta.join(30); tb.join(30)
    b_end = at('end', f'B{d}')
    after = [(n, ok) for when, n, ok in timed if when >= b_end]
    return got.get('a'), got.get('b'), after, [(n, ok) for _, n, ok in timed]
def clean20():
    aside.clear()
    for h in list(wr._kept_after_lost_work):
        if isinstance(h, Held):
            free(h.m, h)
    del wr._kept_after_lost_work[:]
    if hasattr(wr, '_lend_kept'):
        del wr._lend_kept[:]
    wr._lend_lost.clear()
def f1a():
    a, b, after, every = b_and_a(20, SIZED + WORDS.format('zstd decompressor'), True)
    clean20()
    return {'A': a, 'B': (b[0], b[1][:50]) if b else b, 'asked after the loss': after, 'asked': every,
            'ok': a is not None and not a[1] and b is not None and 'may still' in b[1] and after == []}
f_check('F1a the words, then work lost while it waits: nothing asked', f1a)
def f1b():
    a, b, after, every = b_and_a(21, NEM, True)
    clean20()
    return {'A': a, 'B': (b[0], b[1][:50]) if b else b, 'asked after the loss': after, 'asked': every,
            'ok': a is not None and not a[1] and b is not None and 'may still' in b[1] and after == []}
f_check('F1b "Not enough GPU memory", then work lost while it waits: nothing asked', f1b)
def f1c():
    os.environ['CPPZARR_GPU_TIMEOUT'] = '1'
    try:
        a, b, after, every = b_and_a(22, SIZED + WORDS.format('zstd decompressor'), False, b_hold=2.5)
    finally:
        os.environ.pop('CPPZARR_GPU_TIMEOUT')
    clean20()
    whole = [x for x in every if x[0] == TOTAL >> 20]
    return {'A': a, 'B': b, 'asked': every, 'ok': a is not None and not a[1] and b == (1, '') and whole == []}
f_check('F1c a give-back whose wait runs out beside a call under way: none', f1c)
def f1d():
    reset(NEED + NEED // 2)
    a, b, after, every = b_and_a(23, None, True, warm=True, plain=True)
    clean20()
    reset(10 * NEED)
    return {'A': a, 'B': (b[0], b[1][:50]) if b else b, 'asked after the loss': after, 'asked': every,
            'ok': a == (1, '') and b is not None and 'may still' in b[1] and after == [] and (NEED >> 20, False) in every}
f_check('F1d the plain line, work lost while it waits: nothing asked', f1d)
def f1e():
    a, b, after, every = b_and_a(24, SIZED + WORDS.format('zstd decompressor'), False)
    clean20()
    return {'A': a, 'B': b, 'asked after B': after, 'ok': a is not None and not a[1] and b == (1, '') and
            after == [(TOTAL >> 20, False)]}
# (and no block asked for after it: the start's room, see start 14)
f_check('F1e the give-back with no loss: made', f1e)
def f1f():
    reset(NEED + NEED // 2)
    a, b, after, every = b_and_a(25, None, False, warm=True, plain=True)
    reset(10 * NEED)
    return {'A': a, 'B': b, 'asked after B': after, 'ok': a == (1, '') and b == (1, '') and after == [(NEED >> 20, True)]}
f_check('F1f the plain line with no loss: its block whole', f1f)
def lent_any(name, mem, **kw):
    # (lent, with an exception that is not an Exception (KeyboardInterrupt) returned too)
    try:
        return lent(name, mem, **kw)
    except BaseException as e:
        return -1, type(e).__name__
def f1g():
    # (as F1a, B interrupted as its binding returns an outcome that says its work may still run (I1): its GPU paused and
    # its block entered all the same; A, at the head of the line, asks nothing; once B's work has ended, the next call C
    # finds the GPU clear at admit (since L6): the pause ends, B's block goes back, and C is lent its block at once)
    d = 28
    lent(f'warm {d}', T(d), hold=0)
    lent(f'warm {d}', T(d), hold=0)
    del timed[:]
    got = {}
    tb = threading.Thread(target=lambda: got.setdefault('b', lent_any(f'B{d}', T(d), hold=1.0, lost=True, ends='interrupt')))
    tb.start()
    time.sleep(0.3)
    ta = threading.Thread(target=lambda: got.setdefault('a', run_seq([SIZED + WORDS.format('zstd decompressor'), ''], T(d))))
    ta.start()
    ta.join(30); tb.join(30)
    b_end = at('end', f'B{d}')
    after = [(n, ok) for when, n, ok in timed if when >= b_end]
    paused, entered = d in wr._lend_lost, len([e for e in kept_of() if e[1] == d])
    del timed[:]
    # (B's work ended: C finds the GPU clear)
    aside[d] = 0
    c = lent(f'C{d}', T(d), hold=0.0)
    asked_c = [(n, ok) for _, n, ok in timed]
    after_c = (d in wr._lend_lost, len([e for e in kept_of() if e[1] == d]))
    clean20()
    return {'A': got.get('a'), 'B': got.get('b'), 'asked after B': after, 'paused, entered': (paused, entered), 'C': c,
            'C asked': asked_c, 'after C (paused, entries)': after_c,
            'ok': got.get('a') is not None and not got['a'][1] and got.get('b') == (-1, 'KeyboardInterrupt') and after == [] and
            paused and entered == 1 and c == (1, '') and asked_c == [(NEED >> 20, True)] and after_c == (False, 0)}
f_check('F1g B interrupted as its binding returns lost work: nothing asked', f1g)
def f1h():
    # (N1: F1(a)'s generation check. A gets the give-back's words while B and D are under way, and waits at the head of
    # the line; B loses its work; once it has ended, C ends the pause; D ends: A is alone and no GPU is paused, but
    # work was lost since the give-back was decided: no whole-device request. Without the check, A would make one)
    d = 29
    del timed[:]
    got = {}
    td = threading.Thread(target=lambda: got.setdefault('d', lent(f'D{d}', T(d), hold=2.0)))
    td.start()
    time.sleep(0.05)
    tb = threading.Thread(target=lambda: got.setdefault('b', lent(f'B{d}', T(d), hold=1.0, lost=True)))
    tb.start()
    time.sleep(0.3)
    ta = threading.Thread(target=lambda: got.setdefault('a', run_seq([SIZED + WORDS.format('zstd decompressor'), ''], T(d))))
    ta.start()
    tb.join(30)
    time.sleep(0.2)
    paused_b = d in wr._lend_lost
    aside[d] = 0
    got['c'] = lent(f'C{d}', T(d), hold=0.0)
    paused_c = d in wr._lend_lost
    ta.join(30); td.join(30)
    whole = [(n, ok) for _, n, ok in timed if n == TOTAL >> 20]
    clean20()
    return {'A': got.get('a'), 'B': (got['b'][0], got['b'][1][:50]) if got.get('b') else None, 'C': got.get('c'), 'D': got.get('d'),
            'paused after B, after C': (paused_b, paused_c), 'whole-device requests': whole,
            'ok': got.get('a') is not None and not got['a'][1] and got.get('b') is not None and 'may still' in got['b'][1] and
            got.get('c') == (1, '') and got.get('d') == (1, '') and paused_b and not paused_c and whole == []}
f_check('F1h work lost and its pause ended while the give-back waits: none made', f1h)
# 20b. the keeps and the pause after lost work. F2 one object kept under two entries: releasing the older leaves one
# keep. F3 (since L6) _lend_clear, the library's answer for the device deciding: the pause stays on 1 and -1 (and on an
# exception, as -1) and ends on 0; kept entries go back only on 0, and only up to the generation read before the question
# (an entry made while it is asked stays); a loss noted while the library is asked keeps its pause
def f2():
    d = 26
    obj = T(d)
    g = wr._lend_kept_gen[0]
    wr._kept_after_lost_work.extend([obj, obj])
    wr._lend_kept.extend([(g + 1, d, None, obj), (g + 2, d, None, obj)])
    wr._lend_kept_gen[0] = g + 2
    wr._lend_release(d, g + 1)
    left = sum(k is obj for k in wr._kept_after_lost_work)
    entries = [e[0] - g for e in wr._lend_kept if e[3] is obj]
    wr._lend_release(d, g + 2)
    after = sum(k is obj for k in wr._kept_after_lost_work)
    clean20()
    return {'keeps after the first release': left, 'entries left': entries, 'after the second': after,
            'ok': left == 1 and entries == [2] and after == 0}
f_check('F2 one object kept twice: one keep released at a time', f2)
def f3():
    d = 27
    got = {}
    clean20()
    def kept_entry():
        obj = Held('torch', 0)
        wr._kept_after_lost_work.append(obj)
        if hasattr(wr, '_lend_lock'):
            wr._lend_kept_gen[0] += 1
            wr._lend_kept.append((wr._lend_kept_gen[0], d, None, obj))
        else:
            wr._lend_kept.append((next(wr._lend_gen), d, None, obj))
        return obj
    def state(obj):
        return (d in wr._lend_lost, any(k is obj for k in wr._kept_after_lost_work))
    wr._lend_lose(d)
    o = kept_entry()
    for answer in (1, -1, 'raise'):
        saved = wr.pybind11_gpu_set_aside_on
        if answer == 'raise':
            def boom(device):
                raise RuntimeError('a stand-in')
            wr.pybind11_gpu_set_aside_on = boom
        else:
            aside[d] = answer
        try:
            got[f'on {answer}'] = (wr._lend_clear(d), state(o))
        finally:
            wr.pybind11_gpu_set_aside_on = saved
    aside[d] = 0
    got['on 0'] = (wr._lend_clear(d), state(o))
    # (an entry made while the library is asked: past the generation read, it stays; and a loss noted meanwhile)
    wr._lend_lose(d)
    o1 = kept_entry()
    late = []
    saved = wr.pybind11_gpu_set_aside_on
    def racy(device):
        late.append(kept_entry())
        _lose_real(device)
        return 0
    wr.pybind11_gpu_set_aside_on = racy
    try:
        got['racing'] = (wr._lend_clear(d), state(o1), state(late[0]) if late else None)
    finally:
        wr.pybind11_gpu_set_aside_on = saved
    clean20()
    want = {'on 1': (False, (True, True)), 'on -1': (False, (True, True)), 'on raise': (False, (True, True)),
            'on 0': (True, (False, False)), 'racing': (False, (True, False), (True, True))}
    return {'got': got, 'ok': got == want}
f_check('F3 _lend_clear: the pause and the kept memory go only on 0, up to the generation read', f3)
# 20e. (L6) where the library is asked. Q4 admit on a paused GPU asks, and on 0 the call goes on lent (one block); on 1
# it is lent nothing. Q5 a stale pause of ours on another GPU (its work ended) no longer keeps the give-back from being
# made: our paused GPUs are asked first. Q6 an interrupt with its outcome not known (the marker alone): the next call on
# that GPU keeps the pause while the library still has work set aside there, and ends it once it has none
def q4():
    clean20()
    d = 31
    lent('warm31', T(d), hold=0); lent('warm31', T(d), hold=0)
    wr._lend_lose(d)
    del asked[:]
    asks.clear()
    r1 = lent('paused31', T(d), hold=0)
    still = (d in wr._lend_lost, [a for a in asks if a[2]], list(asked))
    aside[d] = 0
    del asked[:]
    asks.clear()
    r2 = lent('clear31', T(d), hold=0)
    after = (d in wr._lend_lost, [a for a in asks if a[2]], d in asked)
    clean20()
    return {'on 1': (r1, still), 'on 0': (r2, after), 'ok': r1 == (1, '') and still[0] and still[1] == [] and d in still[2] and
            r2 == (1, '') and not after[0] and len(after[1]) == 1 and after[2]}
f_check('Q4 admit on a paused GPU asks the library: lent on 0, not on 1', q4)
def q5():
    clean20()
    asks.clear()
    wr._lend_lose(6)
    aside[6] = 0
    try:
        m, e = run_seq([SIZED + WORDS.format('gzip compressor'), ''])
    finally:
        wr._lend_lost.clear()
    made = totals()
    clean20()
    return {'modes': m, 'error': e, 'whole-device requests': made, 'ok': len(m) == 2 and not e and made >= 1}
f_check('Q5 a stale pause of ours on another GPU, clear by the library: the give-back is made', q5)
def q6():
    clean20()
    d = 32
    lent('warm32', T(d), hold=0); lent('warm32', T(d), hold=0)
    r = lent_any('entered32', T(d), ends='entered')
    paused = d in wr._lend_lost
    # (first as if the library had set its work aside, which still runs: the next call keeps the pause)
    aside[d] = 1
    r1 = lent('busy32', T(d), hold=0)
    kept = d in wr._lend_lost
    # (then as if it set nothing aside: its answer is 0)
    aside[d] = 0
    r2 = lent('next32', T(d), hold=0)
    after = d in wr._lend_lost
    clean20()
    return {'interrupt': r, 'paused': paused, 'while set aside': (r1, kept), 'next': r2, 'paused after': after,
            'ok': r == (-1, 'KeyboardInterrupt') and paused and r1 == (1, '') and kept and r2 == (1, '') and not after}
f_check('Q6 an outcome not known: the pause stays while the library has work set aside, and ends once it has none', q6)
# 20c. (I2) _gpu_lost_work, and the sibling library's asked. G1 ours: False at the start; True for the device and for
# None after a lent loss, an inline small call's loss, a loss with CPPZARR_GPU_LEND=0, and an interrupt as the binding
# returns "work may still run"; False for another device; False again after a call on that device works once the library
# says it is clear (since L6); never raises, _lend_lost an object whose methods raise. G3 (L6) our pause kept but the
# library's counts 0 (nothing set aside, nothing marked): False for the device and for None, the pause left as it is;
# counts not 0: True. G2 a stand-in for cpp-tiff's
# wrapper in sys.modules whose _gpu_lost_work says GPU 0 (and any) has lost work: a lent call on GPU 0 is admitted with
# no block (GPU 1's gets one); a call at the head of the line asks nothing; the give-back makes no whole-device request
# (and the call works, its codec's work on the CPU); returning False, or raising, everything as without it
SIB = 'cpptiff.cpptiffwrappers'
def g1():
    got = {}
    clean20()
    got['start'] = (wr._gpu_lost_work(), wr._gpu_lost_work(0))
    def seen(tag, d=0):
        got[tag] = (wr._gpu_lost_work(d), wr._gpu_lost_work(), wr._gpu_lost_work(d + 1))
        # (the lost work ended: the library's answer 0)
        aside.clear()
        lent(f'{tag} after', T(d), hold=0.0)
        got[tag + ', then a call that works'] = (wr._gpu_lost_work(d), wr._gpu_lost_work())
        clean20()
    lent('g1 lent', T(0), lost=True)
    seen('lent')
    try:
        lent_any('g1 interrupt', T(0), lost=True, ends='interrupt')
    except BaseException:
        pass
    seen('interrupted')
    saved = (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of, wr._check_library_stream)
    wr.pybind11_read_zarr_gpu, wr._find_nvcomp = bind19, (lambda: None)
    wr._check_current_stream = lambda a, what: None
    wr._stream_of = lambda a, what='out': None
    wr._check_library_stream = lambda module, device, what, mem=None: None
    try:
        sh = (16, 16, 16)
        for lend0 in (False, True):
            if lend0:
                os.environ['CPPZARR_GPU_LEND'] = '0'
            wr._lend_off = None
            try:
                for i in range(2):
                    rd19(TT(shape=sh))
                clean20()
                rd19(TT(shape=sh), 'lost')
                tag = 'LEND=0' if lend0 else 'inline small'
                got[tag] = (wr._gpu_lost_work(0), wr._gpu_lost_work(), wr._gpu_lost_work(1))
                rd19(TT(shape=sh))
                got[tag + ', then a call that works'] = (wr._gpu_lost_work(0), wr._gpu_lost_work())
                clean20()
            finally:
                os.environ['CPPZARR_GPU_LEND'] = '1'
                wr._lend_off = None
    finally:
        (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of, wr._check_library_stream) = saved
    class Raising:
        def __bool__(self):
            raise RuntimeError('a stand-in')
        def __contains__(self, k):
            raise RuntimeError('a stand-in')
        def __len__(self):
            raise RuntimeError('a stand-in')
    saved_lost = wr._lend_lost
    wr._lend_lost = Raising()
    try:
        got['raising'] = (wr._gpu_lost_work(), wr._gpu_lost_work(0))
    finally:
        wr._lend_lost = saved_lost
    want = {'start': (False, False), 'raising': (False, False)}
    for tag in ('lent', 'interrupted', 'inline small', 'LEND=0'):
        want[tag] = (True, True, False)
        want[tag + ', then a call that works'] = (False, False)
    return {'got': got, 'ok': got == want}
f_check('G1 _gpu_lost_work', g1)
def g3():
    clean20()
    got = {}
    wr._lend_lose(33)
    for force in (0, 1):
        counts['force'] = force
        try:
            got[force] = (wr._gpu_lost_work(33), wr._gpu_lost_work(), wr._gpu_lost_work(34), 33 in wr._lend_lost)
        finally:
            counts['force'] = None
    clean20()
    return {'got': got, 'ok': got == {0: (False, False, False, True), 1: (True, True, False, True)}}
f_check('G3 _gpu_lost_work: a pause of ours with the library counting nothing set aside is False, the pause kept', g3)
def q7():
    # (N3: an interrupt as an inline call's binding returns a clean outcome (holder[1] False): the library is asked, as
    # after any call that ended without "may still run": once its answer is 0 the pause ends and what was kept goes back)
    clean20()
    got = {}
    saved = (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of, wr._check_library_stream)
    wr.pybind11_read_zarr_gpu, wr._find_nvcomp = bind19, (lambda: None)
    wr._check_current_stream = lambda a, what: None
    wr._stream_of = lambda a, what='out': None
    wr._check_library_stream = lambda module, device, what, mem=None: None
    try:
        sh = (16, 16, 16)
        for lend0 in (False, True):
            if lend0:
                os.environ['CPPZARR_GPU_LEND'] = '0'
            wr._lend_off = None
            try:
                for i in range(2):
                    rd19(TT(shape=sh))
                clean20()
                t1 = TT(shape=sh)
                rd19(t1, 'lost')
                st = (0 in wr._lend_lost, kept19(t1))
                aside[0] = 0
                e = rd19(TT(shape=sh), 'interrupt-clean')
                got['LEND=0' if lend0 else 'inline small'] = (st, e, 0 in wr._lend_lost, kept19(t1))
                clean20()
            finally:
                os.environ['CPPZARR_GPU_LEND'] = '1'
                wr._lend_off = None
    finally:
        (wr.pybind11_read_zarr_gpu, wr._find_nvcomp, wr._check_current_stream, wr._stream_of, wr._check_library_stream) = saved
    return {'got': got, 'ok': all(v == ((True, True), 'KeyboardInterrupt', False, False) for v in got.values()) and len(got) == 2}
f_check('Q7 an interrupt as an inline call returns a clean outcome: the library asked, the pause ended', q7)
def g2():
    import types
    got = {}
    sib = types.ModuleType(SIB)
    mode = {'v': True}
    def lost_work(device=None):
        if mode['v'] == 'raise':
            raise RuntimeError('a stand-in')
        return bool(mode['v']) and device in (0, None)
    sib._gpu_lost_work = lost_work
    saved_mod = sys.modules.get(SIB)
    sys.modules[SIB] = sib
    try:
        for v in (True, False, 'raise'):
            mode['v'] = v
            clean20()
            reset(10 * NEED)
            r0 = lent(f'g2 {v} gpu0', T(0), hold=0.0)
            a0 = list(asks)
            asks.clear()
            r1 = lent(f'g2 {v} gpu1', T(1), hold=0.0)
            a1 = list(asks)
            # (the head of the line: B holds a block, A is refused and lines up; the sibling's answer as it is now)
            reset(NEED + NEED // 2)
            lent('warm 0', T(0), hold=0); lent('warm 0', T(0), hold=0)
            mode_v, mode['v'] = mode['v'], False
            del timed[:]
            gotl = {}
            tb = threading.Thread(target=lambda: gotl.setdefault('b', lent('Bs', T(0), hold=1.0)))
            tb.start()
            time.sleep(0.3)
            ta = threading.Thread(target=lambda: gotl.setdefault('a', lent('As', T(0), hold=0.0)))
            ta.start()
            time.sleep(0.3)
            mode['v'] = mode_v
            ta.join(30); tb.join(30)
            b_end = at('end', 'Bs')
            line = [(n, ok) for when, n, ok in timed if when >= b_end]
            # (the give-back: a part not asked for before on GPU 0)
            reset(10 * NEED)
            asks.clear()
            m, e = run_seq([SIZED + WORDS.format({True: 'snappy compressor', False: 'gdeflate compressor', 'raise': 'bitcomp compressor'}[v]), ''], T(0))
            whole = totals()
            got[str(v)] = {'gpu0': (r0, a0), 'gpu1': (r1, a1), 'line': (gotl.get('a'), line), 'give-back': (len(m), e, whole)}
            blocked = v is True
            ok_v = (r0 == (1, '') and r1 == (1, '') and len(a1) == 1 and a1[0][2] and (a0 == [] if blocked else len(a0) == 1)
                    and gotl.get('a') == (1, '') and gotl.get('b') == (1, '') and (line == [] if blocked else line == [(NEED >> 20, True)])
                    and len(m) == 2 and not e and (whole == 0 if blocked else whole >= 1))
            got[str(v)]['ok'] = ok_v
    finally:
        if saved_mod is None:
            sys.modules.pop(SIB, None)
        else:
            sys.modules[SIB] = saved_mod
        clean20()
        reset(10 * NEED)
    return {'got': got, 'ok': all(g['ok'] for g in got.values())}
f_check('G2 cpp-tiff\'s lost work asked', g2)
wr._lend_alloc = _alloc20
if _total0 is not None:
    wr._lend_total = _total0
else:
    del wr._lend_total
for k_, v_ in fres.items():
    res['lost in line ' + k_] = v_
reset(10 * NEED)
# 11b. without the NVIDIA driver (ctypes asked for a name that does not exist in place of libcuda.so.1, as on a machine
# with none): 200 calls on memory known only by its interface leave nothing for the collector (each ctypes.CDLL that
# fails leaves a class in a reference cycle; the driver is tried once a process, here by a first call before the count),
# the collector off meanwhile
import ctypes
_cdll0 = ctypes.CDLL.__init__
def _no_driver(self, name, *a, **k):
    _cdll0(self, 'libcuda_not_here.so.1' if name == 'libcuda.so.1' else name, *a, **k)
saved = (list(wr._lend_cuda), list(wr._lend_gpus), dict(wr._lend_lenders))
wr._lend_cuda.clear(); wr._lend_gpus.clear()
reset(10 * NEED)
wr._lend_lenders[0] = ('torch',)
gc.collect()
ctypes.CDLL.__init__ = _no_driver
try:
    first = lent('no driver, first', Cai(), hold=0)
    gc.collect()
    gc.disable()
    nd = [first] + [lent('no driver', Cai(), hold=0) for _ in range(199)]
    unreachable_nd = gc.collect()
finally:
    gc.enable()
    ctypes.CDLL.__init__ = _cdll0
    wr._lend_cuda[:], wr._lend_gpus[:] = saved[0], saved[1]
    wr._lend_lenders.clear(); wr._lend_lenders.update(saved[2])
res['no driver'] = {'calls': len(nd), 'errors': sorted(set(e for _, e in nd if e))[:3], 'unreachable': unreachable_nd,
                    'ok': len(nd) == 200 and not any(e for _, e in nd) and unreachable_nd == 0}
# 11. 16 threads x 200 calls, random sizes and holds, both allocators: all end, never over budget, nothing left after
reset(3 * NEED, 2 * NEED)
wr._lend_lenders[0] = ('torch', 'cupy')
gc.collect()
errors = []
def worker(i):
    rnd = random.Random(i)
    for k in range(200):
        mem = (T(), C(), Cai())[rnd.randrange(3)]
        need = rnd.choice((NEED // 2, NEED, 2 * NEED))
        r = lent(f'w{i}', mem, hold=rnd.random() * 0.002, kind='rw'[k % 2], need=need,
                 fail_first='x' if rnd.random() < 0.02 else None)
        if r[1]:
            errors.append(r[1][:100])
t0 = time.monotonic()
th = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
[t.start() for t in th]; [t.join(120) for t in th]
# (a list, not a generator expression: on free-threaded Pythons a generator expression's function at module level is
# freed only by the collector, which gc.collect() below would count)
alive = sum([t.is_alive() for t in th])
del th
t = wr._lend_turn(0)
unreachable = gc.collect()
res['many'] = {'seconds': round(time.monotonic() - t0, 2), 'alive': alive, 'errors': errors[:3], 'most': most['out'] >> 20,
               'left': (len(t.queue), len(t.flying), used['torch'], used['cupy']), 'unreachable': unreachable,
               'ok': alive == 0 and not errors and most['out'] <= 5 * NEED and not t.queue and not t.flying and used == {'torch': 0, 'cupy': 0}
               and unreachable == 0}
# 15. (near the end: with the fault it blocks the line for the rest of the process) an entry left in the line by a call that has gone (its thread ended): the next call does not wait for its limit
os.environ['CPPZARR_GPU_TIMEOUT'] = '3'
reset(NEED)
gone_thread = threading.Thread(target=lambda: None)
gone_thread.start(); gone_thread.join()
class Gone:
    done, expires, thread, owner = False, None, gone_thread, staticmethod(lambda: None)
t = wr._lend_turn(0)
ghost = Gone()
t.queue.append(ghost)
t.flying[ghost] = None
used['torch'] = NEED
t0 = time.monotonic(); rb = lent('after a ghost', T(), hold=0.01); waited = time.monotonic() - t0
os.environ.pop('CPPZARR_GPU_TIMEOUT')
res['dead entry'] = {'waited': round(waited, 3), 'next': rb, 'left': (len(t.queue), len(t.flying)),
                     'ok': waited < 1.0 and rb == (1, '') and not t.queue and not t.flying}
used['torch'] = 0
# 15b. an entry left by an earlier call of this very thread (a second interrupt in its leave()), with
# CPPZARR_GPU_TIMEOUT=0 (no expiry): the thread's next call does not wait for it (a watchdog takes it out after 5 s)
os.environ['CPPZARR_GPU_TIMEOUT'] = '0'
reset(NEED)
class Mine:
    done, expires, thread, owner = False, None, threading.current_thread(), wr._lend_me() if hasattr(wr, '_lend_me') else None
mine = Mine()
t.queue.append(mine)
t.flying[mine] = None
used['torch'] = NEED
rescued = []
def rescue():
    if mine in t.queue or mine in t.flying:
        rescued.append(1)
        if mine in t.queue:
            t.queue.remove(mine)
        t.flying.pop(mine, None)
        wake_line(t)
dog = threading.Timer(5, rescue)
dog.start()
t0 = time.monotonic(); rb = lent('after its own thread\'s entry', T(), hold=0.01); waited = time.monotonic() - t0
dog.cancel()
os.environ.pop('CPPZARR_GPU_TIMEOUT')
res['own thread\'s entry'] = {'waited': round(waited, 3), 'next': rb, 'rescued': bool(rescued), 'left': (len(t.queue), len(t.flying)),
                              'ok': waited < 1.0 and rb == (1, '') and not rescued and not t.queue and not t.flying}
used['torch'] = 0
# 15c. an entry without the attributes the pruning reads (as test_gpu_lending's check 17 puts one at the head of the
# line): taken as live, the call behind it waits and goes on once it is taken out, with no AttributeError
os.environ['CPPZARR_GPU_TIMEOUT'] = '3'
reset(NEED)
class Bare:
    pass
bare = Bare()
t.queue.append(bare)
got_b = {}
thb = threading.Thread(target=lambda: got_b.setdefault('r', lent('behind a bare entry', T(), hold=0.01)))
thb.start()
time.sleep(0.3)
lined = len(t.queue)
t.queue.remove(bare)
wake_line(t)
thb.join(30)
os.environ.pop('CPPZARR_GPU_TIMEOUT')
res['bare entry'] = {'lined': lined, 'next': got_b.get('r'), 'left': (len(t.queue), len(t.flying)),
                     'ok': lined == 2 and got_b.get('r') == (1, '') and not t.queue and not t.flying}
# 15d. a live waiter dropped from the line by another thread's waiting call (here its expiry set past while it waits):
# it goes back in line and gets its turn, no IndexError once the line empties. 15e: a stale expiry from admit (a long
# first run) is counted again when the call waits, so it is not dropped. (A live call under way, a stand-in, keeps
# both waiting until it is let go)
os.environ['CPPZARR_GPU_TIMEOUT'] = '5'
_exp0 = wr._lend_expiry
for case in ('15d', '15e'):
    reset(NEED)
    used['torch'] = NEED
    t = wr._lend_turn(0)
    stop = threading.Event()
    holder_th = threading.Thread(target=stop.wait)
    holder_th.start()
    class Busy:
        done, expires, thread, owner = False, None, holder_th, staticmethod(lambda: holder_th)
    busy = Busy()
    t.flying[busy] = None
    got_w = {}
    if case == '15e':
        calls_e = {'n': 0}
        def stale(kind, nbytes):
            calls_e['n'] += 1
            return time.monotonic() - 1.0 if calls_e['n'] == 1 else _exp0(kind, nbytes)
        wr._lend_expiry = stale
    tha = threading.Thread(target=lambda: got_w.setdefault('a', lent('waiter a', T(), hold=0.01)))
    tha.start()
    t0 = time.monotonic()
    while not t.queue and time.monotonic() - t0 < 5:
        time.sleep(0.005)
    wr._lend_expiry = _exp0
    if case == '15d' and t.queue:
        t.queue[0].expires = time.monotonic() - 1.0
    thb = threading.Thread(target=lambda: got_w.setdefault('b', lent('waiter b', T(), hold=0.01)))
    thb.start()
    time.sleep(0.5)
    in_line = len(t.queue)
    t.flying.pop(busy, None)
    used['torch'] = 0
    stop.set()
    wake_line(t)
    tha.join(30); thb.join(30); holder_th.join(5)
    res[case + (' pruned live waiter' if case == '15d' else ' stale expiry')] = {
        'in line before': in_line, 'a': got_w.get('a'), 'b': got_w.get('b'), 'left': (len(t.queue), len(t.flying)),
        'ok': got_w.get('a') == (1, '') and got_w.get('b') == (1, '') and not t.queue and not t.flying}
os.environ.pop('CPPZARR_GPU_TIMEOUT')
used['torch'] = 0
# 21. a lent call made on a thread between two steps of its own wait in line (as a signal handler or a finalizer run there
# would), on a device of its own (5), another thread's call under way for 0.3 s: both return, and nobody is left in line
t5 = wr._lend_turn(5)
nested = {}
class Calls(type(t5.queue)):
    def append(self, w):
        if 'r' not in nested:
            nested['r'] = None
            nested['r'] = lent('nested in the wait', T(5), hold=0.0)
        super().append(w)
stop5 = threading.Event()
th5 = threading.Thread(target=stop5.wait)
th5.start()
class Busy5:
    done, expires, thread, owner = False, None, th5, staticmethod(lambda: th5)
busy5 = Busy5()
reset(NEED)
used['torch'] = NEED
t5.flying[busy5] = None
if hasattr(t5, 'waiters'):
    t5.waiters = Calls()
def ends5():
    used['torch'] = 0
    t5.flying.pop(busy5, None)
    wake_line(t5)
    stop5.set()
threading.Timer(0.3, ends5).start()
tn = threading.Thread(target=lambda: nested.setdefault('outer', lent('waits', T(5), hold=0.0)), daemon=True)
tn.start(); tn.join(10)
if hasattr(t5, 'waiters'):
    t5.waiters = type(t5.queue)()
res['nested in a wait in line'] = {'returned': not tn.is_alive(), 'got': nested, 'left': (len(t5.queue), len(t5.flying)),
                                   'ok': not tn.is_alive() and nested.get('r') == nested.get('outer') == (1, '') and not t5.queue and not t5.flying}
# 22. a lent call made from inside the allocator's block request on the same thread (as PyTorch's out-of-memory
# observers, CuPy's memory hooks or a finalizer could), on device 6: the block asked blind (admit), and as the head of
# the line with the allocator tight (line_up): no wrapper lock is held across an allocator call, and the nested call
# lends nothing and stays out of the line (see 24, which has another thread's call under way), so both return, each with
# one library call, the line empty after (the thread given 10 s)
t6 = wr._lend_turn(6)
_alloc22 = wr._lend_alloc
inner = {}
def alloc_calls_back(m, n, device, stream, *grant):
    if device == 6 and inner.get('armed'):
        inner['armed'] = False
        inner['r'] = lent('nested in a block request', T(6), kind='r', hold=0.0, nb=3 * MiB)
    return _alloc22(m, n, device, stream, *grant)
nest = {}
try:
    wr._lend_alloc = alloc_calls_back
    for path in ('blind', 'head of the line'):
        reset(10 * NEED)
        for _ in range(2):
            lent('outer warm', T(6), kind='w', hold=0.0, nb=40 * MiB)
        if path != 'blind':
            getattr(wr, '_lend_tight', {})[('torch', 6)] = NEED
        inner.clear()
        inner['armed'] = True
        got6 = {}
        th6 = threading.Thread(target=lambda: got6.setdefault('outer', lent('outer', T(6), kind='w', hold=0.0, nb=40 * MiB)), daemon=True)
        th6.start(); th6.join(10)
        nest[path] = {'returned': not th6.is_alive(), 'outer': got6.get('outer'), 'inner': inner.get('r'),
                      'left': (len(t6.queue), len(t6.flying)),
                      'ok': not th6.is_alive() and got6.get('outer') == (1, '') and inner.get('r') == (1, '') and not t6.queue and not t6.flying}
finally:
    wr._lend_alloc = _alloc22
res['nested in a block request'] = {'paths': nest, 'ok': len(nest) == 2 and all(v['ok'] for v in nest.values())}
# 23. CuPy's pool, its free bytes split (device 7): the room the wrapper asks about (free memory and the pool's free
# bytes, 1000 MiB) covers a call's block, but no chunk of the pool holds more than 40 MiB, and the device has 30 MiB
# free. A lent call's first run and its place in the line ask the pool only for a block of a size the wrapper gave
# back to it, or one the device has room for: 5 calls of a kind that needs 100 MiB (its part 50) ask nothing and run
# once each, lent nothing (before: refused at every call, the pool running its collector each time). Then a block of
# 100 MiB given back at ease (device room): the next call, the device short again, is lent it
_alloc23, _free23 = wr._lend_alloc, wr._lend_free
_devfree23 = getattr(wr, '_lend_device_free', None)
pool = {'chunk': 40 * MiB, 'dev': 30 * MiB, 'asked': []}
def frag_alloc(m, n, device, stream, *grant):
    if device == 7 and m == 'cupy':
        pool['asked'].append((n >> 20, n <= pool['chunk']))
        if n > pool['chunk']:
            raise RuntimeError('CUDA out of memory (a stand-in for a split pool)')
    return _alloc23(m, n, device, stream, *grant)
frag = {}
try:
    wr._lend_alloc = frag_alloc
    if _devfree23 is not None:
        wr._lend_device_free = lambda device: pool['dev'] if device == 7 else _devfree23(device)
    reset(10 * NEED, 10 * NEED)
    pool['chunk'], pool['dev'] = 10 * NEED, 10 * NEED
    for _ in range(2):
        lent('frag warm', C(7), kind='r', hold=0.0, nb=6 * MiB)
    pool['chunk'], pool['dev'] = 40 * MiB, 30 * MiB
    # (the block given back by the warm call since split by others: the wrapper's note of it dropped)
    getattr(wr, '_lend_cupy_back', {}).clear()
    del pool['asked'][:]
    runs = [lent('frag', C(7), kind='r', hold=0.0, nb=6 * MiB) for _ in range(5)]
    frag['split'] = {'runs': runs, 'asked': list(pool['asked']),
                     'ok': all(r == (1, '') for r in runs) and not pool['asked']}
    # (a block of 100 MiB given back at ease, then the device short again)
    pool['chunk'], pool['dev'] = 10 * NEED, 10 * NEED
    lent('frag ease', C(7), kind='r', hold=0.0, nb=6 * MiB)
    pool['dev'] = 30 * MiB
    del pool['asked'][:]
    r = lent('frag back', C(7), kind='r', hold=0.0, nb=6 * MiB)
    frag['given back'] = {'run': r, 'asked': list(pool['asked']), 'ok': r == (1, '') and pool['asked'] == [(NEED >> 20, True)]}
finally:
    wr._lend_alloc = _alloc23
    if _devfree23 is not None:
        wr._lend_device_free = _devfree23
res['cupy pool split'] = {'cases': frag, 'ok': all(v['ok'] for v in frag.values())}
# 24. a GPU call made by code the allocator runs inside one of the wrapper's own requests (nested), the allocator with a
# lock of its own held through a request and a give, as CuPy's pool and PyTorch's allocator have, alone and with another
# thread's lent call under way (or in line behind the outer call): read and write, of a small kind and of one that is lent
# 100 MiB (devices 200 on). The requests: a block asked blind (admit); as the head of the line; in the run once more; a
# block given back; the caches given back for nvCOMP's start, PyTorch's and CuPy's; and a block kept after lost work
# released. Each nested call is one library run lending nothing (lend 5), asks no allocator anything (neither its room nor
# its cache), waits for nothing (the limit is 3 s; the other thread's call cannot give its block back while the lock is
# held) and leaves the outer call where it was among the calls under way or in line; what it needed is learnt; the outer
# and the other call work; nothing is left in the line or marked as inside a request. Then the marks after an interrupt in
# a request and in a give, and in a request inside a request
M24 = threading.RLock()
saved24 = {k: getattr(wr, k) for k in ('_lend_alloc', '_lend_free', '_lend_cupy_free_all', '_lend_rooms', '_lend_cached', '_lend_total',
                                       'pybind11_read_zarr_gpu', 'pybind11_write_zarr_gpu', '_find_nvcomp', '_check_current_stream',
                                       '_stream_of', '_check_library_stream', '_lend_off')}
st24 = {'at': None, 'in': None}
asks24, binds24 = [], []
def noted24(name, f):
    def g(*a):
        if st24['in'] == threading.get_ident():
            asks24.append(name)
        return f(*a)
    return g
def hooked24(name, f):
    def g(*a):
        with M24:
            if st24['in'] == threading.get_ident():
                asks24.append(name)
            elif st24['at'] is not None and st24['at'](name, a) and threading.get_ident() == st24['by']:
                st24['at'] = None
                st24['do']()
            return f(*a)
    return g
def bind24(*a, **k):
    lend, ptr, nb, holder, keep_, kept_ = bind_args(a, k)
    binds24.append((lend, ptr, nb))
    r = ('', NEED if st24['big'] else 2 * MiB, 0, 0, False)[:5 if VALUES == 4 else 3]
    holder.append(None)
    holder.append(False)
    holder.append(r)
    return r
def call24(how, big, d):
    st24['big'] = big
    mem = TT(d, (128, 128, 128) if big else (64, 64, 64))
    rd(mem) if how == 'read' else wt(mem)
nests, marks24 = {}, {}
os.environ['CPPZARR_GPU_TIMEOUT'] = '3'
inside24 = lambda: dict(getattr(wr, '_lend_inside', None) or {})
try:
    wr._lend_alloc, wr._lend_free = hooked24('alloc', saved24['_lend_alloc']), hooked24('free', saved24['_lend_free'])
    wr._lend_cupy_free_all = hooked24('free all', lambda device: None)
    for k in ('_lend_rooms', '_lend_cached'):
        setattr(wr, k, noted24(k, saved24[k]))
    wr._lend_total = lambda m, device: TOTAL
    wr.pybind11_read_zarr_gpu = wr.pybind11_write_zarr_gpu = bind24
    wr._find_nvcomp = lambda: None
    wr._check_current_stream = lambda a, what: None
    wr._stream_of = lambda a, what='out': None
    wr._check_library_stream = lambda module, device, what, mem=None: None
    wr._lend_off = False
    d = 200
    for place in ('blind', 'head', 'second', 'free', 'caches torch', 'caches cupy', 'release'):
        for how in ('read', 'write'):
            for other in (False, True):
                mem = C if place == 'caches cupy' else T
                used['torch'] = used['cupy'] = 0
                reset(10 * NEED, 10 * NEED)
                wr._lend_lost.clear()
                for _ in range(2):
                    lent('warm', mem(d), kind='w', hold=0.0, nb=40 * MiB)
                    call24(how, False, d)
                    call24(how, True, d)
                if place == 'release':
                    lent('lost', mem(d), kind='w', hold=0.0, nb=40 * MiB, lost=True)
                room = 2.5 if place in ('free', 'release') else 1.5
                reset(int(room * NEED), int(room * NEED))
                t, got = wr._lend_turn(d), {'nested': []}
                b = threading.Thread(target=lambda: got.setdefault('other', lent('other', mem(d), kind='w', hold=0.3, nb=40 * MiB)), daemon=True)
                def until(f):
                    end = time.monotonic() + 2
                    while not f() and time.monotonic() < end:
                        time.sleep(0.002)
                def do():
                    me = threading.current_thread()
                    # (whether entry c is a call of this thread)
                    here = wr._lend_me() if hasattr(wr, '_lend_me') else me
                    of = lambda c: (c.owner if hasattr(c, 'owner') else c.thread) is here
                    mine = lambda: ([c for c in list(t.queue) if of(c)], [c for c in list(t.flying) if of(c)])
                    if other and not b.ident:
                        b.start()
                        until(lambda: any(not of(c) for c in list(t.queue) + list(t.flying)))
                    was = mine()
                    del asks24[:], binds24[:]
                    st24['in'] = threading.get_ident()
                    hints = {k: v[0] for k, v in wr._lend_hints.items()}
                    try:
                        for big in (False, True):
                            t0 = time.monotonic()
                            try:
                                call24(how, big, d)
                                e = ''
                            except Exception as x:
                                e = f'{type(x).__name__}: {x}'[:100]
                            got['nested'].append((round(time.monotonic() - t0, 2), e))
                    finally:
                        st24['in'] = None
                    got['binds'], got['asks'], got['place kept'] = list(binds24), list(asks24), mine() == was
                    got['was'] = (len(was[0]), len(was[1]))
                    got['learnt'] = sum(v[0] - hints.get(k, 0) for k, v in wr._lend_hints.items() if k[2] == d and threading.current_thread() is me)
                n = {'alloc': 0}
                def at(name, a):
                    if place in ('blind', 'head'):
                        return name == 'alloc'
                    if place == 'second':
                        n['alloc'] += name == 'alloc'
                        return name == 'alloc' and n['alloc'] == 2
                    if place == 'caches torch':
                        return name == 'alloc' and a[1] == TOTAL
                    return name == ('free all' if place == 'caches cupy' else 'free')
                if other and place in ('blind', 'free'):
                    b.start()
                    until(lambda: any(e[1] == 'other' for e in list(log)))
                if place == 'head':
                    wr._lend_tight[('torch', d)] = NEED
                getattr(wr, '_lend_gave_back', set()).clear()
                if place == 'release':
                    aside[d] = 0
                st24.update({'by': threading.get_ident(), 'do': do, 'at': at})
                t0 = time.monotonic()
                fail = {'second': 'stand-in', 'caches torch': WORDS.format('zstd decompressor'), 'caches cupy': WORDS.format('zstd decompressor')}
                got['outer'] = lent('outer', mem(d), kind='w', hold=0.0, nb=40 * MiB, fail_first=fail.get(place))
                got['took'] = round(time.monotonic() - t0, 2)
                if other:
                    b.join(20)
                got['left'] = (len(t.queue), len(t.flying), st24['at'] is None, inside24(), used['torch'], used['cupy'])
                got['ok'] = (len(got['nested']) == 2 and all(s < 1.0 and e == '' for s, e in got['nested']) and
                             got['binds'] == [(5, 0, 0)] * 2 and got['asks'] == [] and got['place kept'] and
                             sum(got['was']) == (0 if place == 'release' else 1) and got['learnt'] >= 2 and
                             got['outer'] == (2 if fail.get(place) else 1, '') and got.get('other', (1, '')) == (1, '') and
                             got['left'] == (0, 0, True, {}, 0, 0) and got['took'] < 2.5)
                st24['at'] = None
                nests[f"{place}, {how}, {'another call' if other else 'alone'}"] = got
                d += 1
    # (the marks: an interrupt raised by the request, by the give; and one request inside another, whose end leaves the
    # outer's mark)
    def raises(f, when):
        def g(*a):
            f(*a) if when else None
            raise KeyboardInterrupt
        return g
    for name in ('_lend_alloc', '_lend_free'):
        used['torch'] = 0
        reset(10 * NEED)
        for _ in range(2):
            lent('warm', T(d), kind='w', hold=0.0, nb=40 * MiB)
        was = getattr(wr, name)
        setattr(wr, name, raises(was, name == '_lend_free'))
        try:
            lent('interrupted', T(d), kind='w', hold=0.0, nb=40 * MiB)
            e = ''
        except KeyboardInterrupt:
            e = 'KeyboardInterrupt'
        finally:
            setattr(wr, name, was)
        t = wr._lend_turn(d)
        marks24[name] = (e, inside24(), len(t.queue), len(t.flying))
        d += 1
    if hasattr(wr, '_lend_inside'):
        me, deep = threading.get_ident(), []
        x = wr._Lend(T(d), 'w', 40 * MiB, 0)
        def inner_request():
            deep.append(dict(wr._lend_inside))
            wr._Lend(T(d), 'w', 40 * MiB, 0).free_all()
            deep.append(dict(wr._lend_inside))
        st24.update({'by': me, 'do': inner_request, 'at': lambda name, a: True})
        x.free_all()
        marks24['depth'] = (deep == [{me: 1}] * 2, inside24())
finally:
    os.environ.pop('CPPZARR_GPU_TIMEOUT')
    for k, v in saved24.items():
        setattr(wr, k, v)
    used['torch'] = used['cupy'] = 0
    aside.clear()
    wr._lend_lost.clear()
    wr._lend_small.clear()
res["nested in the wrapper's own requests"] = {'bad': {k: v for k, v in nests.items() if not v['ok']}, 'cases': len(nests),
                                              'ok': len(nests) == 28 and all(v['ok'] for v in nests.values())}
res["nested: the marks of the wrapper's own requests"] = {
    'got': marks24, 'ok': marks24 == {'_lend_alloc': ('KeyboardInterrupt', {}, 0, 0), '_lend_free': ('KeyboardInterrupt', {}, 0, 0),
                                      'depth': (True, {})}}
# 13. (last: with the fault it leaves the line blocked for the rest of the process) S1: give() raises (its free fails): the call still leaves the line, and a later call does not wait for its limit
os.environ['CPPZARR_GPU_TIMEOUT'] = '3'
reset(NEED)
_free0 = wr._lend_free
def free_fails(m, held):
    raise KeyboardInterrupt
wr._lend_free = free_fails
try:
    lent('give fails', T(), hold=0.01)
    g1 = 'no exception'
except KeyboardInterrupt:
    g1 = 'KeyboardInterrupt'
wr._lend_free = _free0
t = wr._lend_turn(0)
left = (len(t.queue), len(t.flying))
t0 = time.monotonic(); rb = lent('after give fails', T(), hold=0.01); waited = time.monotonic() - t0
os.environ.pop('CPPZARR_GPU_TIMEOUT')
res['give fails'] = {'got': g1, 'left in line': left, 'next waited': round(waited, 3), 'next': rb,
                     'ok': g1 == 'KeyboardInterrupt' and left == (0, 0) and waited < 1.0 and rb == (1, '')}
used['torch'] = 0
res['stand-ins fit'] = {'unfit': unfit[:5], 'ok': not unfit}
print(json.dumps(res))
"""
    env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_GPU_TIMEOUT'}
    env['CPPZARR_GPU_LEND'] = '1'
    # (the script from a file: at about 80 KB it is longer than a Windows command line may be, 32,767 characters)
    script = os.path.join(tmp, 'lend_line_child.py')
    with open(script, 'w', encoding='utf-8') as f:
        f.write(code)
    try:
        child = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True, timeout=600)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        print(f'  the child failed ({type(e).__name__}): {(child.stderr[-1500:] if "child" in dir() else "")}')
        print("the line of lent GPU calls (stand-in allocators)  FAIL")
        return False
    good = True
    for name, v in r.items():
        good = good and v['ok']
        print(f"  {name}: {'OK' if v['ok'] else 'FAIL'} {json.dumps({k: x for k, x in v.items() if k != 'ok'})[:1500]}")
    print(f"the line of lent GPU calls (stand-in allocators)  {'OK' if good else 'FAIL'}")
    return good


def test_interrupt_order(tmp, libs=None):
    """The real bindings with an interrupt (Ctrl-C, here PyErr_SetInterrupt) pending as they return or raise, in the order
    the interpreter gives it: set just before the binding is called with no Python code in between (map driving the
    calls from C), so that it is raised at the first check of the interpreter after the binding, as one that came while
    the GIL was let go is (a child process: signals go to the main thread). Without a GPU: (a) a GPU read the binding
    refuses (an out of the wrong shape): nothing kept, no entry left in the line; (d) errors naming a path that is not
    UTF-8, from a GPU binding's argument check and from a CPU binding: RuntimeError with the bytes replaced, not
    UnicodeDecodeError. With a GPU and CuPy: (c) a clean read: nothing kept; reads whose GPU work may still run (a kernel
    holds the GPU, CPPZARR_GPU_TIMEOUT=2): (b1) through the wrapper, the out kept once; (b2) the raw binding, the out kept
    by the binding, though the caller saw only the interrupt; (b3) the same without an interrupt; (e) a read whose error
    names a file at a path that is not UTF-8: the binding's result with the bytes replaced."""
    gpu = 'cupy' in (libs or []) and cppzarr.gpu_available()[0]
    code = r"""
import ctypes, functools, json, operator, os, signal, sys, time
# (Python's own SIGINT handler: a process started in the background (&) from a shell that is not interactive ignores
# SIGINT, and PyErr_SetInterrupt then does nothing)
signal.signal(signal.SIGINT, signal.default_int_handler)
import numpy as np
import cppzarr
from cppzarr import cppzarrwrappers as wr
tmp, gpu = sys.argv[1], sys.argv[2] == '1'
res = {}
mc = operator.methodcaller('__call__')
def pending(f):
    # (f called with an interrupt pending: PyErr_SetInterrupt and f run from C, by map, with no Python code between)
    def shim(*a, **k):
        p = functools.partial(f, *a, **k)
        return list(map(mc, (ctypes.pythonapi.PyErr_SetInterrupt, p)))[1]
    return shim
def kept_ids():
    return [id(x) for x in wr._kept_after_lost_work]
where = {}
def outcome(f):
    # (how f ended; for a KeyboardInterrupt, where.get('ki'): the function it was raised in, and what it interrupted)
    try:
        f()
        return 'no exception'
    except KeyboardInterrupt as e:
        tb = e.__traceback__
        while tb.tb_next is not None:
            tb = tb.tb_next
        where['ki'] = (tb.tb_frame.f_code.co_name, repr(e.__context__)[:160] if e.__context__ is not None else None)
        return 'KeyboardInterrupt'
    except BaseException as e:
        return f'{type(e).__name__}: {str(e)[:160]}'
real_read = wr.pybind11_read_zarr_gpu
# (a) without a GPU (the binding's argument check comes first): the real binding refuses an out of the wrong shape
p = os.path.join(tmp, 'small.zarr')
cppzarr.write_zarr(p, np.arange(8 * 8 * 8, dtype=np.uint16).reshape(8, 8, 8), chunks=[8, 8, 8])
class Mem:
    def __init__(self, shape):
        self.__cuda_array_interface__ = {'data': (1 << 30, False), 'shape': shape, 'typestr': '<u2', 'version': 3, 'strides': None}
        self.shape, self.ndim, self.dtype = shape, len(shape), np.dtype('<u2')
_nv = wr._find_nvcomp
wr._find_nvcomp = lambda: None
m = Mem((4, 4, 4))
k0 = len(wr._kept_after_lost_work)
wr.pybind11_read_zarr_gpu = pending(real_read)
g = outcome(lambda: wr._read_gpu([(p, None, None, m)], None, 1, None))
wr.pybind11_read_zarr_gpu = real_read
wr._find_nvcomp = _nv
lines = [(len(t.queue), len(t.flying)) for t in list(wr._lend_turns.values())]
res['(a) refused, interrupt pending'] = {'got': g, 'kept': len(wr._kept_after_lost_work) - k0, 'lines': lines,
                                        'ok': g in ('KeyboardInterrupt',) and len(wr._kept_after_lost_work) == k0 and all(l == (0, 0) for l in lines)}
# (d) errors naming a path that is not UTF-8 (bytes given to the bindings, which take them as std::string; joined by
# hand: on Windows os.path.join decodes a bytes path as UTF-8 and raises UnicodeDecodeError itself)
bad = os.fsencode(tmp) + os.sep.encode() + b'no\xffne.zarr'
g1 = outcome(lambda: real_read([(bad, [0, 0, 0], [1, 1, 1], 1 << 30, '<u2', [1, 1, 1])], 'F'))
g2 = outcome(lambda: wr.pybind11_convert_to_v3(bad))
res['(d) not UTF-8'] = {'GPU binding': g1, 'CPU binding': g2,
                        'ok': all(x.startswith('RuntimeError') and '�' in x for x in (g1, g2))}
if gpu:
    import cupy
    dev = cupy.cuda.Device()
    sms = dev.attributes['MultiProcessorCount']
    with open(os.path.join(tmp, 'spin.ptx'), 'w') as f:
        f.write('.version 7.0\n.target sm_70\n.address_size 64\n'
                '.visible .entry spin(.param .u64 ns){\n'
                ' .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n'
                ' ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n'
                'L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n')
    spin = cupy.RawModule(path=os.path.join(tmp, 'spin.ptx')).get_function('spin')
    spin_stream = cupy.cuda.Stream(non_blocking=True)
    a = ((np.arange(128 ** 3, dtype=np.uint64) // 3) % 4093).astype(np.uint16).reshape(128, 128, 128)
    pg = os.path.join(tmp, 'g.zarr')
    cppzarr.write_zarr(pg, a, cname='zstd', chunks=[64, 64, 64])
    # (the path that is not UTF-8: the same array renamed)
    pb = os.path.join(os.fsencode(tmp), b'g\xff.zarr')
    cppzarr.write_zarr(os.path.join(tmp, 'gb.zarr'), a, cname='zstd', chunks=[64, 64, 64])
    os.rename(os.path.join(os.fsencode(tmp), b'gb.zarr'), pb)
    # (a second copy there whose chunk files (not folders) cannot be opened, their mode given back after (e): a read's
    # error names one of them)
    pe = os.path.join(os.fsencode(tmp), b'ge\xff.zarr')
    cppzarr.write_zarr(os.path.join(tmp, 'ge.zarr'), a, cname='zstd', chunks=[64, 64, 64])
    os.rename(os.path.join(os.fsencode(tmp), b'ge.zarr'), pe)
    shut = []
    for top, _, files in os.walk(pe):
        for fn in files:
            if not fn.startswith(b'.') and fn != b'zarr.json':
                shut.append(os.path.join(top, fn))
                os.chmod(shut[-1], 0)
    o = cupy.empty(a.shape, dtype=cupy.uint16, order='F')
    cppzarr.read_zarr(pg, out=o)
    dev.synchronize()
    # (c) a clean read, interrupt pending: nothing kept
    k0 = len(wr._kept_after_lost_work)
    wr.pybind11_read_zarr_gpu = pending(real_read)
    g = outcome(lambda: cppzarr.read_zarr(pg, out=o))
    wr.pybind11_read_zarr_gpu = real_read
    dev.synchronize()
    res['(c) clean, interrupt pending'] = {'got': g, 'kept': len(wr._kept_after_lost_work) - k0,
                                          'right': bool((o.get() == a).all()),
                                          'ok': g == 'KeyboardInterrupt' and len(wr._kept_after_lost_work) == k0 and bool((o.get() == a).all())}
    # (b) reads whose GPU work may still run (a kernel holds the GPU, CPPZARR_GPU_TIMEOUT=2), interrupt pending
    S = cupy.cuda.Stream(non_blocking=True)
    def lost(call, o2):
        # (call: the read; o2: its out. How it ended, and how many times o2 was kept in the process's list)
        os.environ['CPPZARR_GPU_TIMEOUT'] = '2'
        spin((sms * 32,), (64,), (np.uint64(int(6e9)),), stream=spin_stream)
        time.sleep(0.3)
        k0 = len(wr._kept_after_lost_work)
        g = outcome(call)
        os.environ.pop('CPPZARR_GPU_TIMEOUT')
        spin_stream.synchronize()
        dev.synchronize()
        time.sleep(0.5)
        return g, sum(x is o2 for x in wr._kept_after_lost_work[k0:])
    def raw(f, o2, holder, path=None):
        # (the raw binding, given an array at a path that is not UTF-8 (the wrapper takes str); keep and kept where the
        # binding takes them. f is called with no Python code between it and the binding when it is pending(...))
        req = [(path or pb, [0, 0, 0], list(a.shape), o2.data.ptr, '<u2', list(a.shape))]
        try:
            return f(req, 'F', 1, S.ptr, -1, 0, 0, holder=holder, keep=[o2], kept=wr._kept_after_lost_work)
        except TypeError as e:
            if 'keep' not in str(e) and 'incompatible' not in str(e):
                raise
            holder.clear()
            return f(req, 'F', 1, S.ptr, -1, 0, 0, holder=holder)
    def held(h):
        return [h0 if isinstance(h0, bool) or h0 is None else type(h0).__name__ for h0 in h]
    # (b1) through the wrapper (a path in UTF-8): the binding returns, the interrupt is raised after it
    o2 = cupy.empty(a.shape, dtype=cupy.uint16, order='F')
    wr.pybind11_read_zarr_gpu = pending(real_read)
    g, n = lost(lambda: cppzarr.read_zarr(pg, out=o2, stream=S), o2)
    wr.pybind11_read_zarr_gpu = real_read
    res['(b1) work may run, wrapper, interrupt pending'] = {'got': g, 'raised in': where.get('ki'), 'out kept': n,
                                                          'ok': g == 'KeyboardInterrupt' and n == 1}
    # (b2) the raw binding (the interrupt set by pending() around the binding itself, inside raw), interrupt pending: the
    # out kept by the binding, which entered the library (the marker, then the outcome True and the result in holder)
    o3, h = cupy.empty(a.shape, dtype=cupy.uint16, order='F'), []
    where.clear()
    g, n = lost(lambda: raw(pending(real_read), o3, h), o3)
    res['(b2) work may run, binding, interrupt pending'] = {'got': g, 'raised in': where.get('ki'), 'holder': held(h),
                                                          'out kept by the binding': n,
                                                          'ok': g == 'KeyboardInterrupt' and held(h) == [None, True, 'tuple'] and n == 1}
    # (b3) the same without an interrupt: no exception, the error says the work may still run, the out kept by the binding
    o4, h = cupy.empty(a.shape, dtype=cupy.uint16, order='F'), []
    r3 = {}
    g, n = lost(lambda: r3.setdefault('r', raw(real_read, o4, h)), o4)
    err3 = r3['r'][0] if 'r' in r3 else ''
    res['(b3) work may run, binding'] = {'got': g, 'holder': held(h), 'error': err3, 'out kept by the binding': n,
                                       'ok': g == 'no exception' and held(h) == [None, True, 'tuple'] and
                                             'its work may still write into out' in err3 and n == 1}
    # (e) a read whose error names a file at the path that is not UTF-8 (its chunk files cannot be opened): the result's
    # text with the bytes replaced (U+FFFD), nothing kept
    o5, h = cupy.empty(a.shape, dtype=cupy.uint16, order='F'), []
    k0 = len(wr._kept_after_lost_work)
    r5 = {}
    try:
        g = outcome(lambda: r5.setdefault('r', raw(real_read, o5, h, pe)))
    finally:
        for f in shut:
            os.chmod(f, 0o644)
    dev.synchronize()
    err5 = r5['r'][0] if 'r' in r5 else ''
    res['(e) error naming a path that is not UTF-8, binding'] = {'got': g, 'holder': held(h), 'error': err5,
                                                               'kept': len(wr._kept_after_lost_work) - k0,
                                                               'ok': g == 'no exception' and held(h) == [None, False, 'tuple'] and
                                                                     'could not be' in err5 and '\ufffd' in err5 and
                                                                     len(wr._kept_after_lost_work) == k0}
print(json.dumps(res))
"""
    env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_GPU_TIMEOUT'}
    env['CPPZARR_GPU_LEND'] = '1'
    try:
        child = subprocess.run([sys.executable, '-c', code, tmp, '1' if gpu else '0'], env=env, capture_output=True, text=True,
                               timeout=300)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        print(f'  the child failed ({type(e).__name__}): {(child.stderr[-1500:] if "child" in dir() else "")}')
        print("an interrupt pending as a GPU binding returns or raises  FAIL")
        return False
    good = True
    for name, v in r.items():
        good = good and v['ok']
        print(f"  {name}: {'OK' if v['ok'] else 'FAIL'} {json.dumps({k: x for k, x in v.items() if k != 'ok'})[:1500]}")
    print(f"an interrupt pending as a GPU binding returns or raises{'' if gpu else ' (no GPU or CuPy: (a) and (d) only)'}  "
          f"{'OK' if good else 'FAIL'}")
    return good


class _FakeGpuArray:
    # An object that says it is GPU memory (__cuda_array_interface__), for the errors of GPU reads and writes where
    # none can run
    def __init__(self, shape):
        self.__cuda_array_interface__ = {'shape': tuple(shape), 'typestr': '<u2', 'data': (4096, False), 'version': 3,
                                         'strides': None}
        self.shape, self.ndim, self.dtype = tuple(shape), len(shape), np.dtype('<u2')


def test_chunks_of_no_size(tmp):
    """Chunks with a size of 0, or of more bytes than 63 bits count, are an error when an array is made (nothing is
    written then) and when one with such metadata is read or written: they ended the process."""
    path = os.path.join(tmp, 'no_size.zarr')
    data = np.arange(960, dtype=np.uint16).reshape(40, 24)
    big = 2**32
    seen = []

    def refused(what, call, words):
        try:
            call()
            why = 'no error'
        except Exception as e:
            why = str(e)
        if words not in why:
            seen.append(f'{what}: {why}')

    for kw, words in ((dict(chunks=[16, 0]), '16x0 has a size of 0'), (dict(chunks=[0, 0]), '0x0 has a size of 0'), (dict(chunks=[big, big]), 'too large'),
                      (dict(chunks=[16, 0], zarr_format=3), '16x0 has a size of 0'), (dict(chunks=[big, big], zarr_format=3), 'too large'),
                      (dict(chunks=[16, 16], shards=[0, 32], zarr_format=3), 'its shard shape 0x32 has a size of 0'),
                      (dict(chunks=[16, 0], shards=[32, 32], zarr_format=3), 'must be a multiple of chunks')):
        shutil.rmtree(path, ignore_errors=True)
        refused(f'create_zarr {kw}', lambda: cppzarr.create_zarr(path, data.shape, dtype=data.dtype, **kw), words)
        refused(f'write_zarr {kw}', lambda: cppzarr.write_zarr(path, data, **kw), words)
        if os.path.exists(path):
            seen.append(f'{kw}: something was written')
    for zf in (2, 3):
        for chunks in ([16, 0], [0, 0], [big, big]):
            shutil.rmtree(path, ignore_errors=True)
            cppzarr.write_zarr(path, data, chunks=[16, 16], zarr_format=zf)
            m = os.path.join(path, 'zarr.json' if zf == 3 else '.zarray')
            meta = load_json(m)
            if zf == 3:
                meta['chunk_grid']['configuration']['chunk_shape'] = chunks
            else:
                meta['chunks'] = chunks
            with open(m, 'w') as f:
                json.dump(meta, f)
            words = 'too large' if chunks[1] else 'metadataIncomplete' if zf == 3 else 'has a size of 0'
            for what, call in (('read', lambda: cppzarr.read_zarr(path)), ('batch', lambda: cppzarr.read_zarr_batch([(path, [0, 0], [4, 4])])),
                               ('write', lambda: cppzarr.write_zarr(path, data[:4, :4], start_coords=[0, 0], end_coords=[4, 4]))):
                refused(f'v{zf}, metadata with chunks {chunks}, {what}', call, words)
    # an array that is there stays as it was when a write over it is refused
    def files():
        return {os.path.join(r, f): open(os.path.join(r, f), 'rb').read() for r, _, fs in os.walk(path) for f in fs}

    for zf in (2, 3):
        shutil.rmtree(path, ignore_errors=True)
        cppzarr.write_zarr(path, data, chunks=[16, 16], zarr_format=zf)
        before = files()
        for kw in (dict(chunks=[16, 0]), dict(chunks=[big, big]), dict(chunks=[16, 0], zarr_format=3)):
            refused(f'over a v{zf} array, {kw}', lambda: cppzarr.write_zarr(path, data + 1, **kw), 'its chunk shape')
        if files() != before or not np.array_equal(cppzarr.read_zarr(path), data):
            seen.append(f'a refused write changed the v{zf} array that was there')

    # v2 metadata with fewer chunk sizes than axes: the others are 256, then 1 (too large with them, or not)
    vol = np.arange(40 * 24 * 5, dtype=np.uint16).reshape(40, 24, 5)

    def short(chunks, shape=None):
        shutil.rmtree(path, ignore_errors=True)
        cppzarr.write_zarr(path, vol, chunks=[16, 256, 256])
        m = os.path.join(path, '.zarray')
        meta = load_json(m)
        meta['chunks'] = chunks
        meta['shape'] = shape or meta['shape']
        with open(m, 'w') as f:
            json.dump(meta, f)

    short([2**60])
    for what, call in (('read', lambda: cppzarr.read_zarr(path)), ('batch', lambda: cppzarr.read_zarr_batch([(path, [0, 0, 0], [4, 4, 4])])),
                       ('write', lambda: cppzarr.write_zarr(path, vol[:4, :4, :4], start_coords=[0, 0, 0], end_coords=[4, 4, 4])),
                       ('convert_to_v3', lambda: cppzarr.convert_to_v3(path))):
        refused(f'chunks [2**60] of a 3D array, {what}', call, 'is too large')
    if not os.path.exists(os.path.join(path, '.zarray')) or os.path.exists(os.path.join(path, 'zarr.json')):
        seen.append('chunks [2**60] of a 3D array: convert_to_v3 changed its metadata')
    short([16])
    good = np.array_equal(cppzarr.read_zarr(path), vol)
    cppzarr.convert_to_v3(path)
    if not good or not np.array_equal(cppzarr.read_zarr(path), vol):
        seen.append('chunks [16] of a 3D array: other values')
    # an empty array as zarr-python stores it, its shape as its chunks
    short([0, 10], [0, 10])
    if cppzarr.read_zarr(path).shape != (0, 10):
        seen.append('an empty array with a chunk size of 0 does not read as empty')
    for s in seen:
        print('  ' + s)
    print('chunks with a size of 0 or too large to count are errors  ' + ('OK' if not seen else 'FAIL'))
    return not seen


def test_gpu_error_without_gpu(tmp, why):
    """Without a GPU, a read into GPU memory and a write from it raise cppzarr.GpuError (a RuntimeError, with
    work_may_still_run False) that gives gpu_available()'s reason"""
    good = True
    path = os.path.join(tmp, 'gpu_err_nogpu.zarr')
    cppzarr.write_zarr(path, np.zeros((8, 8, 8), dtype=np.uint16), chunks=[4, 4, 4])
    for what, call in (('read', lambda: cppzarr.read_zarr(path, out=_FakeGpuArray((8, 8, 8)))),
                       ('write', lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_err_nogpu_w.zarr'), _FakeGpuArray((8, 8, 8))))):
        try:
            call()
            good = False
            print(f'  a GPU {what} without a GPU did not fail')
        except cppzarr.GpuError as e:
            if not (isinstance(e, RuntimeError) and e.work_may_still_run is False and str(e).startswith('GPU: ') and why in str(e)):
                good = False
                print(f'  a GPU {what} without a GPU: {e!r}, work_may_still_run {e.work_may_still_run}')
        except Exception as e:
            good = False
            print(f'  a GPU {what} without a GPU raised {type(e).__name__}: {e}')
    # (the library's two errors for want of memory for its kernels say what to do; no other one says it)
    for text, told in (('GPU: cuModuleGetFunction: out of memory', True), ('GPU: The GPU kernels could not be loaded (out of memory): the NVIDIA driver may be too old', True),
                       ('GPU: cuModuleGetFunction: named symbol not found', False), ('GPU: Not enough GPU memory for this read (9 MiB more needed, 1 MiB free)', False)):
        try:
            cppzarr.cppzarrwrappers._raise_gpu_error(RuntimeError(text))
            said = 'nothing raised'
        except cppzarr.GpuError as e:
            said = str(e)
        if not (said.startswith(text) and ('make the process\'s first GPU read' in said and 'empty_cache()' in said) == told and (told or said == text)):
            good = False
            print(f'  the error {text!r} became {said!r}')
    print(f"GPU errors without a GPU (cppzarr.GpuError)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_load_lock(tmp):
    """While one thread loads nvCOMP (its file a pipe that nobody writes to for 2 s), Python's other threads go on: the
    calls made around every lent call and gpu_available() return at once, and the setters of nvCOMP's and cuFile's paths
    wait without the GIL"""
    if not sys.platform.startswith('linux'):
        return True
    # (every thread started before the load: glibc before 2.35 makes a thread's start wait for a library being loaded)
    code = '''
import json, threading, time
from cppzarr import cppzarrwrappers as wr
from cppzarr.cppzarr import pybind11_gpu_set_nvcomp, pybind11_gpu_set_cufile
ok, why = wr.pybind11_gpu_available()
loaded, stop, longest, took = [], [], [0.0], {}
begin, go = threading.Event(), threading.Event()
def tick():
    # (from before the load on: begun beside the calls, it could start only once their stop was over)
    t = time.perf_counter()
    while not stop:
        time.sleep(0.001)
        n = time.perf_counter(); longest[0] = max(longest[0], n-t); t = n
def timed(name, call):
    go.wait()
    t = time.perf_counter(); call()
    took[name] = [round(time.perf_counter()-t, 3), bool(loaded)]
def load():
    begin.wait()
    loaded.append(wr.pybind11_gpu_nvcomp_version())
calls = {'capture mode': lambda: wr.pybind11_gpu_relaxed(int),
         'gpu_available': wr.pybind11_gpu_available, 'set_nvcomp': lambda: pybind11_gpu_set_nvcomp('none'),
         'set_cufile': lambda: pybind11_gpu_set_cufile('none')}
threads = [threading.Thread(target=load)] + [threading.Thread(target=timed, args=c) for c in calls.items()]
ticks = threading.Thread(target=tick)
for t in threads + [ticks]: t.start()
begin.set()
time.sleep(0.5)
waits = not loaded
print('waiting', flush=True)
go.set()
for t in threads: t.join()
stop.append(1); ticks.join()
print(json.dumps({'gpu': [ok, why], 'waits': waits, 'longest': round(longest[0], 3), 'took': took, 'nvcomp': loaded[0]}))
'''
    pipe = os.path.join(tmp, 'gpu_load_lock_pipe')
    os.mkfifo(pipe)
    env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_NVCOMP'}
    env['CPPZARR_NVCOMP_LIBRARY'] = pipe
    child = subprocess.Popen([sys.executable, '-c', code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    end = None
    try:
        said_waiting = bool(select.select([child.stdout], [], [], 60)[0])
        time.sleep(2)
        # (both ends, so that this opening never waits; what is written is no library, and the load of it ends)
        end = os.open(pipe, os.O_RDWR)
        os.write(end, b'x'*4096)
        out, err = child.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        child.kill()
        out, err = child.communicate()
    finally:
        # (on any other error or a Ctrl-C the child would wait on the pipe for good)
        if child.poll() is None:
            child.kill()
            child.communicate()
        if end is not None:
            os.close(end)
        os.remove(pipe)
    try:
        r = json.loads(out.strip().splitlines()[-1])
        took = r['took']
        good = (said_waiting and child.returncode == 0 and r['gpu'][0] and r['waits'] and r['longest'] < 0.5 and
                all(took[k][0] < 0.5 and not took[k][1] for k in ('capture mode', 'gpu_available')))
        said = f"Python's longest stop {r['longest']} s of the load's 2; {took}"
    except (ValueError, IndexError, KeyError):
        good, said = False, f'exit code {child.returncode}: {out[-300:]} {err[-600:]}'
    print(f"Python goes on while another thread loads nvCOMP  {'OK' if good else 'FAIL'} ({said})")
    return good


def test_gpu_errors(tmp, rng, libs):
    """The errors of GPU reads and writes: cppzarr.GpuError (a RuntimeError) where the GPU path could not run, with
    work_may_still_run exactly when the call returned while its GPU work may still run, and that memory kept:
    a read and a write with CPPZARR_GPU_TIMEOUT of 1 us (work_may_still_run True, the outputs and the data kept), a
    read and a write of zstd in strict mode without nvCOMP (False), a read and a write in a child made by fork() after
    the parent used CUDA (False); a damaged chunk is a plain RuntimeError, no GpuError"""
    import cupy
    good = True
    from cppzarr import cppzarrwrappers as w
    shape = (256, 256, 512)
    data = ((np.arange(np.prod(shape), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(shape)
    path = os.path.join(tmp, 'gpu_err_big.zarr')
    cppzarr.write_zarr(path, data, cname='zstd', chunks=[64, 64, 64])
    # (the whole device: the work of a call that timed out is on its own streams, not the caller's)
    sync = cupy.cuda.Device().synchronize

    def expect(label, call, work):
        nonlocal good
        try:
            call()
            good = False
            print(f'  {label}: no error')
        except cppzarr.GpuError as e:
            if e.work_may_still_run is not work or not str(e).startswith('GPU: '):
                good = False
                print(f'  {label}: work_may_still_run {e.work_may_still_run}, {str(e)[:300]}')
        except Exception as e:
            good = False
            print(f'  {label}: {type(e).__name__}: {str(e)[:300]}')
        sync()

    old = os.environ.get('CPPZARR_GPU_TIMEOUT')
    kept = len(w._kept_after_lost_work)
    os.environ['CPPZARR_GPU_TIMEOUT'] = '0.000001'
    try:
        expect('a read with a timeout of 1 us', lambda: cppzarr.read_zarr(path, gpu=True), True)
        read_kept = len(w._kept_after_lost_work) - kept
        g = cupy.asarray(np.asfortranarray(data))
        expect('a write with a timeout of 1 us', lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_err_w.zarr'), g, cname='zstd',
                                                                              chunks=[64, 64, 64]), True)
        # (the write's data itself, by identity: since L6 a lent write's admit asks the library, which after sync() finds
        # the GPU clear of the read's work, so that the read's output is let go before the write: counts would not add)
        write_kept = sum(1 for x in w._kept_after_lost_work if x is g)
    finally:
        if old is None:
            os.environ.pop('CPPZARR_GPU_TIMEOUT', None)
        else:
            os.environ['CPPZARR_GPU_TIMEOUT'] = old
    if read_kept != 1 or write_kept != 1:
        good = False
        print(f'  kept after the timeouts: {read_kept} outputs of the read and {write_kept} data of the write (1 and 1 expected)')
    # (the next read is right)
    if not np.array_equal(cppzarr.read_zarr(path, gpu=True).get(), data):
        good = False
        print('  the read after the timeouts differs')
    # (a damaged chunk: a plain RuntimeError)
    bad = os.path.join(tmp, 'gpu_err_bad.zarr')
    cppzarr.write_zarr(bad, data[:64, :64, :64], cname='zstd', chunks=[64, 64, 64])
    chunk = [os.path.join(r, n) for r, _, ns in os.walk(bad) for n in ns if not n.startswith('.')][0]
    # (cut to half its length: a stored chunk shorter than its header says, found before the GPU runs)
    with open(chunk, 'r+b') as f:
        f.truncate(os.path.getsize(chunk) // 2)
    try:
        cppzarr.read_zarr(bad, gpu=True)
        good = False
        print('  a damaged chunk: no error')
    except cppzarr.GpuError as e:
        good = False
        print(f'  a damaged chunk raised GpuError: {e}')
    except RuntimeError:
        pass
    sync()
    # (each in a process of its own: strict mode without nvCOMP; CUDA hidden, where gpu=True's CuPy array cannot be
    # made; a region too big for the GPU's memory; and a child made by fork() after the parent used CUDA through CuPy
    # and PyTorch, with objects that say they are GPU memory and with real CuPy arrays (as data and as out) and PyTorch
    # tensors: each a GpuError with work_may_still_run False. Without PyTorch, its calls are skipped)
    torch_too = 'torch' in libs
    if not torch_too:
        print('  (no PyTorch: the forked child\'s write of a PyTorch tensor skipped)')
    code = r"""
import json, os, sys
import numpy as np, cppzarr
case, path, tmp, torch_too = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == '1'
def attempt(call):
    try:
        call()
        return 'no error'
    except cppzarr.GpuError as e:
        return ['GpuError', e.work_may_still_run, str(e)[:200]]
    except Exception as e:
        return [type(e).__name__, str(e)[:200]]
if case == 'hidden':
    print(json.dumps([attempt(lambda: cppzarr.read_zarr(path, gpu=True))]))
    sys.exit(0)
import cupy
g = cupy.zeros((64, 64, 64), dtype=cupy.uint16)
if torch_too:
    import torch
    t = torch.zeros((64, 64, 64), dtype=torch.int16, device='cuda')
if case == 'strict':
    r = [attempt(lambda: cppzarr.read_zarr(path, gpu=True)), attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_err_s.zarr'), g + 1, cname='zstd'))]
    print(json.dumps(r))
elif case == 'big':
    huge = os.path.join(tmp, 'gpu_err_huge.zarr')
    cppzarr.create_zarr(huge, (400000, 400000, 1), 'uint16', chunks=[4096, 4096, 1])
    print(json.dumps([attempt(lambda: cppzarr.read_zarr(huge, gpu=True)),
                      attempt(lambda: cppzarr.read_zarr_batch([(huge, [0, 0, 0], [400000, 400000, 1])], gpu=True))]))
else:
    cppzarr.read_zarr(path, gpu=True)
    rd, wr = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rd)
        class Fake:
            def __init__(self, shape):
                self.__cuda_array_interface__ = {'shape': shape, 'typestr': '<u2', 'data': (4096, False), 'version': 3, 'strides': None}
                self.shape, self.ndim, self.dtype = shape, len(shape), np.dtype('<u2')
        r = [attempt(lambda: cppzarr.read_zarr(path, out=Fake((256, 256, 512)))),
             attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_err_f.zarr'), Fake((8, 8, 8)))),
             attempt(lambda: cppzarr.read_zarr(path, gpu=True)),
             attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_err_fc.zarr'), g)),
             attempt(lambda: cppzarr.read_zarr(path, [0, 0, 0], [64, 64, 64], out=g)),
             attempt(lambda: cppzarr.read_zarr_batch([(path, [0, 0, 0], [64, 64, 64], g)]))]
        if torch_too:
            r.append(attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_err_ft.zarr'), t)))
        os.write(wr, json.dumps(r).encode())
        os._exit(0)
    os.close(wr)
    print(os.read(rd, 100000).decode())
    os.waitpid(pid, 0)
"""
    for case, more in (('strict', dict(CPPZARR_NVCOMP='0', CPPZARR_GPU_STRICT='1')), ('hidden', dict(CUDA_VISIBLE_DEVICES='')),
                       ('big', {}), ('fork', {})):
        env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_NVCOMP', 'CPPZARR_GPU_STRICT', 'CPPZARR_GPU_TIMEOUT')}
        env.update(more)
        child = subprocess.run([sys.executable, '-c', code, case, path, tmp, '1' if torch_too else '0'], env=env,
                               capture_output=True, text=True)
        try:
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            good = False
            print(f'  {case}: the child failed ({child.returncode}): {child.stderr[-600:]}')
            continue
        # (what each message must name: the strict mode's variable, the fork message for the calls that reach the
        # library in a forked child; CuPy's and PyTorch's own failures say theirs)
        want = {'strict': ['CPPZARR_GPU_STRICT'] * 2, 'hidden': [''], 'big': [''] * 2,
                'fork': ['fork()', 'fork()', '', '', '', ''] + [''] * torch_too}[case]
        if len(r) != len(want) or not all(isinstance(x, list) and x[0] == 'GpuError' and x[1] is False and x[2].startswith('GPU: ') and w in x[2]
                                          for x, w in zip(r, want)):
            good = False
            print(f'  {case}: {r}')
    print(f"GPU errors (cppzarr.GpuError: timeouts, strict, CUDA hidden, too big, fork; a damaged chunk not)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_capture(tmp, libs):
    """GPU reads and writes beside CUDA graph captures, in a process of its own. With PyTorch: beside torch.cuda.graph
    in its default mode (global, which forbids other threads the CUDA calls it holds unsafe and is invalidated when one
    is tried), a thread's read into a tensor, read with gpu=True (with CuPy), write, gpu_release_buffers() and next
    read all work, and the graph is captured and replays; inside a capture on the calling thread, thread-local and
    global, a read given the capturing stream, a read and a write given no stream (their default: out's or the data's
    library's current stream, the one being captured) raise GpuError before anything is queued (work_may_still_run
    False, out untouched, nothing written), and so do writes given another stream whose data the wrapper would first
    copy (repeated axes) or convert (another type) on that current stream; the graph is captured and replays.
    With CuPy: beside a capture on a CuPy Stream() (a blocking stream), in another thread a read given no stream (its
    default: CuPy's current stream there, the legacy default stream, which CUDA lets nobody use then) and a write of
    data the wrapper would copy on that stream raise GpuError in the same way, while a read given a non-blocking stream
    and a write of data as it is work; inside a capture on a non-blocking CuPy stream current on this thread, writes of
    data to copy or convert and reads given no stream (gpu=True's too) raise GpuError, reads given another stream
    (gpu=True's too) work; the graphs are captured and replay. Inside a capture on a non-blocking CuPy stream current
    on this thread that an error has invalidated (its synchronize()), a write and a read given no stream and a read
    given that stream raise GpuError saying so (CuPy's is_capturing raises a plain RuntimeError then), nothing written
    and out untouched, and after end_capture a read and a write on that stream work. With PyTorch, a write given no stream works where torch.cuda has no is_current_stream_capturing
    (PyTorch before 1.10). Skipped, with a note, without PyTorch or CuPy"""
    for lib, what in (('torch', "PyTorch: the torch.cuda.graph cases"), ('cupy', "CuPy: the cases of CuPy's stream capture and of gpu=True")):
        if lib not in libs:
            print(f'  (no {what} skipped)')
    shape = (64, 64, 64)
    data = ((np.arange(np.prod(shape), dtype=np.uint64) // 5) % 3000).astype(np.uint16).reshape(shape)
    path = os.path.join(tmp, 'gpu_capture.zarr')
    cppzarr.write_zarr(path, data, cname='zstd', chunks=[32, 32, 32])
    code = r"""
import json, os, sys, threading
import numpy as np, cppzarr
path, tmp, libs = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
want = cppzarr.read_zarr(path, order='C')
res = {}
def attempt(call):
    try:
        call()
        return 'ok'
    except cppzarr.GpuError as e:
        return ['GpuError', e.work_may_still_run, str(e)[:600]]
    except Exception as e:
        return [type(e).__name__, str(e)[:200]]
def in_thread(calls):
    out = []
    t = threading.Thread(target=lambda: out.extend(attempt(c) for c in calls), daemon=True)
    t.start()
    t.join(300)
    return out if len(out) == len(calls) else out + ['no answer in 300 s']
def back(name):
    return bool(np.array_equal(cppzarr.read_zarr(os.path.join(tmp, name), order='C').astype(np.uint16), want))
def gone(*names):
    return not any(os.path.exists(os.path.join(tmp, n)) for n in names)
# (an existing uint16 array, for writes of data of another type, which the wrapper converts on the host after copying
# it there from the data's current stream)
conv = os.path.join(tmp, 'gpu_capture_conv.zarr')
if 'cupy' in libs:
    import cupy
if 'torch' in libs:
    import torch
    x, y = torch.zeros(1000, device='cuda'), torch.zeros(1000, device='cuda')
    y.copy_(x * 2 + 1)
    y.add_(x)
    # (uint16 tensors, made from host arrays of sevens and compared on the host: PyTorch has few uint16 operations)
    sevens = np.full(want.shape, 7, dtype=np.uint16)
    t1, t2, t3, t4 = (torch.as_tensor(sevens, device='cuda') for _ in range(4))
    td = torch.as_tensor(want.astype(np.int16), device='cuda')
    side = torch.cuda.Stream()
    def graph(body, **kw):
        g = torch.cuda.CUDAGraph()
        r = None
        try:
            with torch.cuda.graph(g, **kw):
                y.copy_(x * 2 + 1)
                r = body()
                y.add_(x)
            x.fill_(3)
            y.zero_()
            g.replay()
            torch.cuda.synchronize()
            x.zero_()
            return r, 'ok' if bool((y == 10).all()) else 'the replayed graph gave other values'
        except Exception as e:
            return r, f'{type(e).__name__}: {str(e)[:200]}'
    # (the library's first GPU call is made beside the capture)
    held = {}
    calls = [lambda: cppzarr.read_zarr(path, out=t1, order='C'),
             lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w1.zarr'), td, chunks=[32, 32, 32], stream=side),
             cppzarr.gpu_release_buffers,
             lambda: cppzarr.read_zarr(path, out=t2, order='C', stream=side)]
    if 'cupy' in libs:
        calls.append(lambda: held.update(g=cppzarr.read_zarr(path, gpu=True, order='C')))
    r, cap = graph(lambda: in_thread(calls))
    torch.cuda.synchronize()
    res['torch_global'] = dict(calls=r, capture=cap, t1=bool((t1.cpu().numpy() == want).all()), t2=bool((t2.cpu().numpy() == want).all()),
                               wrote=r is not None and r[1] == 'ok' and back('gpu_capture_w1.zarr'),
                               gpu_true='g' not in held or bool((cupy.asnumpy(held['g']) == want).all()))
    # (inside a capture on this thread, thread-local and global, torch.cuda.graph's default: a read given the capturing
    # stream, and a write and a read given no stream, whose default is that stream, are refused, and so are writes given
    # another stream whose data the wrapper would first copy (repeated axes) or convert (another type) on the current
    # stream, the one being captured: the copy would be recorded into the graph instead of run)
    tf = torch.as_tensor(want.astype(np.float32) + 1, device='cuda')
    one = torch.as_tensor(np.full((1, 1, 1), 5, dtype=np.int16), device='cuda')
    for mode in ('thread_local', 'global'):
        cppzarr.write_zarr(conv, want, chunks=[32, 32, 32])
        t3, t4 = (torch.as_tensor(sevens, device='cuda') for _ in range(2))
        r, cap = graph(lambda: [attempt(lambda: cppzarr.read_zarr(path, out=t3, order='C', stream=torch.cuda.current_stream())),
                                attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w2.zarr'), td, chunks=[32, 32, 32])),
                                attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w3.zarr'), one.expand(64, 64, 64), chunks=[32, 32, 32], stream=side)),
                                attempt(lambda: cppzarr.write_zarr(conv, tf, start_coords=[0, 0, 0], stream=side)),
                                attempt(lambda: cppzarr.read_zarr(path, out=t4, order='C'))], capture_error_mode=mode)
        torch.cuda.synchronize()
        res['torch_same_thread_' + mode] = dict(calls=r, capture=cap, t3_untouched=bool((t3.cpu().numpy() == 7).all()), t4_untouched=bool((t4.cpu().numpy() == 7).all()),
                                                not_written=gone('gpu_capture_w2.zarr', 'gpu_capture_w3.zarr'), conv_kept=back('gpu_capture_conv.zarr'))
    # (a PyTorch without torch.cuda.is_current_stream_capturing, before 1.10: a write given no stream takes its current
    # stream as not being captured)
    query = torch.cuda.is_current_stream_capturing
    del torch.cuda.is_current_stream_capturing
    try:
        r = attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w9.zarr'), td, chunks=[32, 32, 32]))
    finally:
        torch.cuda.is_current_stream_capturing = query
    res['torch_no_query'] = dict(call=r, wrote=r == 'ok' and back('gpu_capture_w9.zarr'))
if 'cupy' in libs:
    a, b = cupy.zeros(1000, dtype=cupy.float32), cupy.zeros(1000, dtype=cupy.float32)
    cupy.multiply(a, 2, out=b)
    cupy.add(b, a, out=b)
    c1, c2 = (cupy.full(want.shape, 7, dtype=cupy.uint16) for _ in range(2))
    cone, cwant = cupy.full((1, 1, 1), 5, dtype=cupy.uint16), cupy.asarray(want)
    side = cupy.cuda.Stream(non_blocking=True)
    s = cupy.cuda.Stream()
    r, cap = None, 'ok'
    try:
        with s:
            s.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                # (and in that thread, whose current stream is the legacy default stream: a write given a non-blocking
                # stream whose data the wrapper would copy there first is refused, one of data written as it is works)
                r = in_thread([lambda: cppzarr.read_zarr(path, out=c1, order='C'),
                               lambda: cppzarr.read_zarr(path, out=c2, order='C', stream=side),
                               lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w4.zarr'), cupy.broadcast_to(cone, want.shape), chunks=[32, 32, 32], stream=side),
                               lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w5.zarr'), cwant, chunks=[32, 32, 32], stream=side)])
                cupy.add(b, a, out=b)
            finally:
                g = s.end_capture()
            a.fill(3)
            b.fill(0)
            g.launch()
        s.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    res['cupy_blocking'] = dict(calls=r, capture=cap, c1_untouched=bool((c1 == 7).all()), c2=bool((cupy.asnumpy(c2) == want).all()),
                                not_written=gone('gpu_capture_w4.zarr'), wrote=back('gpu_capture_w5.zarr'))
    # (a capture on a non-blocking stream current on this thread: writes given another stream whose data the wrapper
    # would copy or convert on the current stream are refused, and so are reads given no stream, whose default is that
    # stream, gpu=True's too; reads given another stream work, gpu=True's too)
    cppzarr.write_zarr(conv, want, chunks=[32, 32, 32])
    cf = cupy.asarray(want.astype(np.float32) + 1)
    c3, c7 = (cupy.full(want.shape, 7, dtype=cupy.uint16) for _ in range(2))
    held = {}
    s2 = cupy.cuda.Stream(non_blocking=True)
    r, cap = None, 'ok'
    try:
        with s2:
            s2.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                r = [attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w6.zarr'), cupy.broadcast_to(cone, want.shape), chunks=[32, 32, 32], stream=side)),
                     attempt(lambda: cppzarr.write_zarr(conv, cf, start_coords=[0, 0, 0], stream=side)),
                     attempt(lambda: cppzarr.read_zarr(path, out=c3, order='C', stream=side)),
                     attempt(lambda: held.update(g=cppzarr.read_zarr(path, gpu=True, order='C', stream=side))),
                     attempt(lambda: cppzarr.read_zarr(path, out=c7, order='C')),
                     attempt(lambda: held.update(h=cppzarr.read_zarr(path, gpu=True, order='C')))]
                cupy.add(b, a, out=b)
            finally:
                g = s2.end_capture()
            a.fill(3)
            b.fill(0)
            g.launch()
        s2.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    res['cupy_same_thread'] = dict(calls=r, capture=cap, c3=bool((cupy.asnumpy(c3) == want).all()), gpu_true='g' in held and bool((cupy.asnumpy(held['g']) == want).all()),
                                   c7_untouched=bool((c7 == 7).all()), no_gpu_true='h' not in held,
                                   not_written=gone('gpu_capture_w6.zarr'), conv_kept=back('gpu_capture_conv.zarr'))
    # (a capture on a non-blocking stream current on this thread that an error has invalidated: CuPy's is_capturing raises a
    # plain RuntimeError for it, "... an error has invalidated the capture sequence", until the capture is ended. A write
    # and a read given no stream (their default: that stream) and a read given that stream are refused, saying so; after
    # end_capture, which raises for the invalidated capture, a read and a write on that stream work)
    c4, c5, c6 = (cupy.full(want.shape, 7, dtype=cupy.uint16) for _ in range(3))
    s3 = cupy.cuda.Stream(non_blocking=True)
    r, after, said, ended = None, None, None, None
    with s3:
        s3.begin_capture()
        try:
            cupy.multiply(a, 2, out=b)
            try:
                s3.synchronize()
                said = 'synchronize() worked'
            except Exception as e:
                said = f'{type(e).__name__}: {str(e)[:200]}'
            r = [attempt(lambda: s3.is_capturing()),
                 attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w7.zarr'), cwant, chunks=[32, 32, 32])),
                 attempt(lambda: cppzarr.read_zarr(path, out=c4, order='C', stream=s3)),
                 attempt(lambda: cppzarr.read_zarr(path, out=c5, order='C'))]
        finally:
            try:
                s3.end_capture()
                ended = 'ended'
            except Exception as e:
                ended = f'{type(e).__name__}: {str(e)[:200]}'
        def ended_capture():
            if s3.is_capturing():
                raise Exception('still capturing after end_capture')
        after = [attempt(ended_capture),
                 attempt(lambda: cppzarr.read_zarr(path, out=c6, order='C', stream=s3)),
                 attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_capture_w8.zarr'), cwant, chunks=[32, 32, 32]))]
        s3.synchronize()
    cupy.cuda.Device().synchronize()
    res['cupy_invalidated'] = dict(synchronize=said, calls=r, end_capture=ended, after=after, c4_untouched=bool((c4 == 7).all()),
                                   c5_untouched=bool((c5 == 7).all()), c6=bool((cupy.asnumpy(c6) == want).all()),
                                   not_written=gone('gpu_capture_w7.zarr'), wrote=os.path.exists(os.path.join(tmp, 'gpu_capture_w8.zarr')) and back('gpu_capture_w8.zarr'))
print(json.dumps(res))
"""
    try:
        child = subprocess.run([sys.executable, '-c', code, path, tmp, ','.join(libs)], capture_output=True, text=True, timeout=900)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired as e:
        print(f'  the child gave no answer in 900 s: {str(e.stderr or "")[-800:]}')
        print("GPU reads and writes beside CUDA graph captures (torch.cuda.graph, CuPy's begin_capture)  FAIL")
        return False
    except (ValueError, IndexError):
        print(f'  the child failed ({child.returncode}): {child.stderr[-800:]}')
        print("GPU reads and writes beside CUDA graph captures (torch.cuda.graph, CuPy's begin_capture)  FAIL")
        return False

    # (the wrapper's refusal of a write whose data's library's current stream is being captured, and of a read given no
    # stream whose out's library's current stream is)
    current = "the current stream of the data's library"
    current_out = "the current stream of out's library"

    def refused(x, words):
        return isinstance(x, list) and x[0] == 'GpuError' and x[1] is False and x[2].startswith('GPU: ') and words in x[2]

    good = True
    if 'torch' in libs:
        g = r.get('torch_global', {})
        if not (g.get('capture') == 'ok' and g.get('calls') and all(c == 'ok' for c in g['calls']) and g.get('t1') and g.get('t2') and g.get('wrote')
                and g.get('gpu_true')):
            good = False
            print(f'  beside torch.cuda.graph (global) in another thread: {g}')
        for mode in ('thread_local', 'global'):
            t = r.get('torch_same_thread_' + mode, {})
            c = t.get('calls') or [None] * 5
            if not (t.get('capture') == 'ok' and refused(c[0], 'is being captured into a CUDA graph') and refused(c[1], current)
                    and refused(c[2], current) and refused(c[3], current) and refused(c[4], current_out) and isinstance(c[4], list)
                    and 'is being captured into a CUDA graph' in c[4][2] and t.get('t3_untouched') and t.get('t4_untouched')
                    and t.get('not_written') and t.get('conv_kept')):
                good = False
                print(f'  inside torch.cuda.graph ({mode}), on its thread: {t}')
        t = r.get('torch_no_query', {})
        if not (t.get('call') == 'ok' and t.get('wrote')):
            good = False
            print(f'  a write without torch.cuda.is_current_stream_capturing: {t}')
    if 'cupy' in libs:
        b = r.get('cupy_blocking', {})
        c = b.get('calls') or [None] * 4
        if not (b.get('capture') == 'ok' and refused(c[0], "which is this read's default stream, is the legacy default stream") and c[1] == 'ok'
                and b.get('c1_untouched') and b.get('c2')
                and refused(c[2], "is the legacy default stream") and c[3] == 'ok' and b.get('not_written') and b.get('wrote')):
            good = False
            print(f"  beside a capture on a CuPy Stream(): {b}")
        b = r.get('cupy_same_thread', {})
        c = b.get('calls') or [None] * 6
        if not (b.get('capture') == 'ok' and refused(c[0], current) and refused(c[1], current) and c[2] == 'ok' and c[3] == 'ok' and b.get('c3')
                and b.get('gpu_true') and b.get('not_written') and b.get('conv_kept') and refused(c[4], current_out) and refused(c[5], current_out)
                and b.get('c7_untouched') and b.get('no_gpu_true')):
            good = False
            print(f"  inside a capture on a non-blocking CuPy stream, on its thread: {b}")
        b = r.get('cupy_invalidated', {})
        c = b.get('calls') or [None] * 4
        late = b.get('after') or [None] * 3
        invalid = 'a capture that an earlier error has invalidated'
        if not (refused(c[1], current) and isinstance(c[1], list) and invalid in c[1][2] and refused(c[2], invalid)
                and refused(c[3], current_out) and invalid in c[3][2]
                and all(x == 'ok' for x in late) and b.get('c4_untouched') and b.get('c5_untouched') and b.get('c6') and b.get('not_written')
                and b.get('wrote')):
            good = False
            print(f"  inside an invalidated capture on a non-blocking CuPy stream, on its thread: {b}")
    print(f"GPU reads and writes beside CUDA graph captures (torch.cuda.graph, CuPy's begin_capture)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_read_streams(tmp, libs):
    """The cases of _gpu_read_streams_cases, in a process of its own (its streams, kernels and CuPy pool apart from the
    suite's)"""
    code = ("import sys; sys.path.insert(0, sys.argv[3]); import test_python as t; "
            "print('RESULT', t._gpu_read_streams_cases(sys.argv[1], sys.argv[2].split(',')))")
    try:
        child = subprocess.run([sys.executable, '-c', code, tmp, ','.join(libs), os.path.dirname(os.path.abspath(__file__))],
                               capture_output=True, text=True, timeout=1200)
    except subprocess.TimeoutExpired as e:
        print(f'  the child gave no answer in 1200 s: {str(e.stderr or "")[-800:]}')
        print("GPU reads given no stream, on out's current stream (and batches of outs on different streams)  FAIL")
        return False
    lines = child.stdout.splitlines()
    for l in lines:
        if not l.startswith('RESULT'):
            print(l)
    good = 'RESULT True' in lines
    if not good and not any(l.startswith('RESULT') for l in lines):
        print(f'  the child failed ({child.returncode}): {child.stderr[-800:]}')
        print("GPU reads given no stream, on out's current stream (and batches of outs on different streams)  FAIL")
    return good


def _gpu_read_streams_cases(tmp, libs):
    """A GPU read given no stream goes on out's library's current stream, after the work queued there. Each race queues
    on that stream a kernel of one thread that spins for about 0.3 s and one that then fills out (or memory out reuses)
    with 7s, then reads with no stream given: a read on any other stream (the legacy default stream, the default through
    1.9.0) runs first and the 7s overwrite it. Cases: a PyTorch tensor inside torch.cuda.stream() (on two streams); a
    CuPy array and gpu=True (whose array CuPy's pool must make from a block freed while still being filled) under a
    non-blocking CuPy stream; memory known only by a __cuda_array_interface__ (version 3) naming a stream's handle (an
    int and a NumPy integer), and naming 1, 2 or none (right values), or 0, -5 or a bool (GpuError, out untouched); a write
    given no stream of such memory naming a stream filled late there (the 7s must be written). The mixed-stream batch:
    read_zarr_batch with no stream of outs on different streams, each filled late on its own, the later outs' streams
    spinning twice as long as the first's (two memories naming two streams; a CuPy array, a PyTorch tensor and memory
    naming a third stream, in two orders; a first out naming no stream and a CuPy array; a PyTorch out and gpu=True's
    array from a block still being filled): the batch goes on the first out's stream after the others' work, so every
    out must hold the data. Refused with GpuError, the outs untouched and the capture valid: a batch with an out naming
    a stream being captured, and beside a capture on a CuPy Stream() one whose first out names no stream (saying so);
    gpu=True given no stream inside a capture of CuPy's current stream with MemoryAsyncPool, before anything is
    allocated; a converted write (into an array of another type) given no stream of memory naming a stream being
    captured, nothing written. gpu=True given stream= another stream there makes its array on that stream and works. The same kind of batch in a child in which CuPy cannot be imported waits through PyTorch's streams (and
    PyTorch's default stream for memory naming 1). With two GPUs, a batch of outs on both raises the library's error.
    Needs CuPy (its kernels); the PyTorch cases need PyTorch: skipped, with a note, without"""
    if 'cupy' not in libs:
        print('GPU reads given no stream, on out\'s current stream  skipped (no CuPy)')
        return True
    import cupy
    torch = None
    if 'torch' in libs:
        import torch
    good = True

    def check(cond, what):
        nonlocal good
        if not cond:
            good = False
            print(f'  {what}: FAIL')

    shape = (64, 64, 64)
    data = ((np.arange(np.prod(shape), dtype=np.int64) // 5) % 3000).astype(np.int16).reshape(shape)
    path = os.path.join(tmp, 'gpu_streams.zarr')
    cppzarr.write_zarr(path, data, cname='zstd', chunks=[32, 32, 32])
    want = cppzarr.read_zarr(path, order='C')
    # (the library's first GPU read, its setup, before the timed cases)
    cppzarr.read_zarr(path, out=cupy.empty(shape, dtype=np.int16), order='C', stream=cupy.cuda.Stream.null)
    cupy.cuda.Device().synchronize()
    cycles = 400_000_000
    # (one thread spins, as torch.cuda._sleep does, then another kernel fills: behind a spin of 64 blocks of 256 threads
    # that then filled, a read on the legacy default stream got the right data 8 times of 8 on an A100, while behind
    # torch.cuda._sleep it lost the race 8 times of 8)
    kernels = cupy.RawModule(code=r"""
extern "C" __global__ void spin(long long cycles){
    const long long t0 = clock64();
    while(clock64() - t0 < cycles){}
}
extern "C" __global__ void fill(short* p, long long n){
    for(long long i = blockIdx.x*(long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x*blockDim.x) p[i] = 7;
}""")
    spin, fill = kernels.get_function('spin'), kernels.get_function('fill')

    def spin_fill(ptr, n, stream=None, times=1):
        # (on stream, a CuPy stream; by default CuPy's current one; a spin of times x cycles)
        kw = {} if stream is None else dict(stream=stream)
        spin((1,), (1,), (np.int64(times * cycles),), **kw)
        fill((64,), (256,), (np.uint64(ptr), np.int64(n)), **kw)

    def right(a):
        if type(a).__module__.split('.')[0] == 'torch':
            return bool(np.array_equal(a.cpu().numpy(), want))
        return bool(np.array_equal(cupy.asnumpy(a), want))

    class CAI:
        # GPU memory known only by its __cuda_array_interface__ (version 3, naming stream st; or version 2, naming none)
        def __init__(self, arr, st, version=3):
            self.arr, self.shape, self.ndim, self.dtype = arr, arr.shape, arr.ndim, arr.dtype
            self.__cuda_array_interface__ = dict(arr.__cuda_array_interface__, version=version, stream=st)
            if version < 3:
                del self.__cuda_array_interface__['stream']

    def attempt(call):
        try:
            call()
            return 'ok'
        except cppzarr.GpuError as e:
            return ['GpuError', e.work_may_still_run, str(e)[:400]]
        except Exception as e:
            return [type(e).__name__, str(e)[:300]]

    cs = cupy.cuda.Stream(non_blocking=True)
    # PyTorch: a tensor inside torch.cuda.stream()
    if torch is not None:
        # (twice, on two streams: a read on the legacy default stream behind the first stream PyTorch hands out got the
        # right data 2 times of 2 on an A100, behind the next ones it lost the race 14 times of 14)
        for i in range(2):
            ts = torch.cuda.Stream()
            tt = torch.empty(shape, dtype=torch.int16, device='cuda')
            with torch.cuda.stream(ts):
                torch.cuda._sleep(cycles)
                tt.fill_(7)
                cppzarr.read_zarr(path, out=tt, order='C')
                got = tt.clone()
            ts.synchronize()
            check(right(got), f'a read into a PyTorch tensor inside torch.cuda.stream() (stream {i + 1}), after the work there')
    else:
        print('  (no PyTorch: its cases skipped)')
    # CuPy: an array, and gpu=True, under a non-blocking stream
    with cs:
        into = cupy.empty(shape, dtype=np.int16)
        spin_fill(into.data.ptr, into.size)
        cppzarr.read_zarr(path, out=into, order='C')
        got_c = into.copy()
        junk = cupy.empty(shape, dtype=np.int16)
        spin_fill(junk.data.ptr, junk.size)
        ptr = junk.data.ptr
        del junk
        g = cppzarr.read_zarr(path, gpu=True, order='C')
        reused = g.data.ptr == ptr
        got_g = g.copy()
    cs.synchronize()
    check(right(got_c), 'a read into a CuPy array under a non-blocking CuPy stream, after the work there')
    check(reused, "gpu=True's array under a non-blocking CuPy stream made from the block freed while still being filled "
                  "(else the case below tests nothing)")
    check(right(got_g), 'a read with gpu=True under a non-blocking CuPy stream, its array a block still being filled')
    # memory known only by its __cuda_array_interface__: a stream's handle, 1, 2, none, and 0 (refused)
    into = cupy.empty(shape, dtype=np.int16)
    spin_fill(into.data.ptr, into.size, cs)
    cppzarr.read_zarr(path, out=CAI(into, cs.ptr), order='C')
    cupy.cuda.Device().synchronize()
    check(right(into), "a read into memory whose __cuda_array_interface__ names a stream's handle, after the work there")
    # (a handle as a NumPy integer, as some libraries give it)
    into = cupy.empty(shape, dtype=np.int16)
    spin_fill(into.data.ptr, into.size, cs)
    cppzarr.read_zarr(path, out=CAI(into, np.int64(cs.ptr)), order='C')
    cupy.cuda.Device().synchronize()
    check(right(into), "a read into memory whose __cuda_array_interface__ names a stream's handle as a NumPy integer, after the work there")
    for st in (1, 2, None):
        into = cupy.zeros(shape, dtype=np.int16)
        cupy.cuda.Device().synchronize()
        cppzarr.read_zarr(path, out=CAI(into, st), order='C')
        cupy.cuda.Device().synchronize()
        check(right(into), f'a read into memory whose __cuda_array_interface__ names stream {st}')
    into = cupy.full(shape, 7, dtype=np.int16)
    r = attempt(lambda: cppzarr.read_zarr(path, out=CAI(into, 0), order='C'))
    cupy.cuda.Device().synchronize()
    check(isinstance(r, list) and r[0] == 'GpuError' and r[1] is False and r[2].startswith('GPU: ') and 'names the stream 0' in r[2]
          and bool((into == 7).all()), f'a read into memory whose __cuda_array_interface__ names stream 0 refused ({r})')
    r = attempt(lambda: cppzarr.read_zarr(path, out=CAI(into, -5), order='C'))
    check(isinstance(r, list) and r[0] == 'GpuError' and 'names the stream -5' in r[2] and bool((into == 7).all()),
          f'a read into memory whose __cuda_array_interface__ names the stream -5 refused ({r})')
    r = attempt(lambda: cppzarr.read_zarr(path, out=CAI(into, np.bool_(True)), order='C'))
    check(isinstance(r, list) and r[0] == 'GpuError' and 'names the stream' in r[2] and 'True' in r[2],
          f'a read into memory whose __cuda_array_interface__ names the stream np.bool_(True) refused ({r})')

    # A write given no stream of memory known only by its __cuda_array_interface__ goes on the stream it names, after the
    # work there (zeros, filled late with 7s on that stream: written on another stream, the zeros would be written)
    # (after a first GPU write, and behind a spin of about 0.9 s: without the first write, a write on the legacy default
    # stream got the 7s behind a spin of 0.3 s 3 times of 3 on an A100, as its first call's setup likely outlasted it)
    cppzarr.write_zarr(os.path.join(tmp, 'gpu_streams_w0.zarr'), cupy.zeros(shape, dtype=np.int16), chunks=[32, 32, 32],
                       stream=cupy.cuda.Stream.null)
    src = cupy.zeros(shape, dtype=np.int16)
    cupy.cuda.Device().synchronize()
    spin_fill(src.data.ptr, src.size, cs, 3)
    pw = os.path.join(tmp, 'gpu_streams_w.zarr')
    cppzarr.write_zarr(pw, CAI(src, cs.ptr), chunks=[32, 32, 32])
    cupy.cuda.Device().synchronize()
    check(bool((cppzarr.read_zarr(pw) == 7).all()),
          "a write given no stream of memory whose __cuda_array_interface__ names a stream, after the work there")

    # The mixed-stream batch: outs on different streams, each filled late on its own; no stream given
    hs, hs2 = cupy.cuda.Stream(non_blocking=True), cupy.cuda.Stream(non_blocking=True)

    def mixed(kinds):
        # kinds: 'cupy' (CuPy's current stream, cs), 'torch' (PyTorch's current stream, ts), 'cai' (memory naming hs),
        # 'cai2' (memory naming hs2); returns whether every out holds the data
        # (the later outs' streams spin twice as long as the first's, so that a batch on the first out's stream that did
        # not wait for them would find their fills still to come)
        outs, keep = [], []
        cupy.cuda.Device().synchronize()
        with cs, (torch.cuda.stream(ts) if torch is not None else _NoContext()):
            for i, k in enumerate(kinds):
                times = 1 if i == 0 else 2
                if k == 'torch':
                    t = torch.empty(shape, dtype=torch.int16, device='cuda')
                    torch.cuda._sleep(times * cycles)
                    t.fill_(7)
                    outs.append(t)
                    keep.append(t)
                else:
                    a = cupy.empty(shape, dtype=np.int16)
                    spin_fill(a.data.ptr, a.size, {'cupy': None, 'cai': hs, 'cai2': hs2}[k], times)
                    outs.append(a if k == 'cupy' else CAI(a, (hs if k == 'cai' else hs2).ptr))
                    keep.append(a)
            cppzarr.read_zarr_batch([(path, None, None, o) for o in outs], order='C')
        # (once every stream's work is done: an out whose fill the batch did not wait for holds 7s)
        cupy.cuda.Device().synchronize()
        if torch is not None:
            torch.cuda.synchronize()
        return [right(k) for k in keep]

    cases = [['cai', 'cai2']]
    if torch is not None:
        cases += [['cupy', 'torch', 'cai'], ['cai', 'torch', 'cupy']]
    else:
        cases += [['cupy', 'cai'], ['cai', 'cupy']]
    for kinds in cases:
        got = mixed(kinds)
        check(all(got), f'a batch given no stream of outs on different streams {kinds}, each filled late on its own: {got}')
    # (an out whose __cuda_array_interface__ names a stream being captured: refused, the outs untouched, the capture valid)
    a, b = cupy.zeros(1000, dtype=cupy.float32), cupy.zeros(1000, dtype=cupy.float32)
    cupy.multiply(a, 2, out=b)
    o1, o2 = cupy.full(shape, 7, dtype=np.int16), cupy.full(shape, 7, dtype=np.int16)
    cupy.cuda.Device().synchronize()
    sc = cupy.cuda.Stream(non_blocking=True)
    r, cap = None, 'ok'
    try:
        with sc:
            sc.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                r = in_thread_attempt(lambda: cppzarr.read_zarr_batch([(path, None, None, o1), (path, None, None, CAI(o2, sc.ptr))], order='C'), attempt)
                cupy.add(b, a, out=b)
            finally:
                gr = sc.end_capture()
            a.fill(3)
            b.fill(0)
            gr.launch()
        sc.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    check(cap == 'ok' and isinstance(r, list) and r[0] == 'GpuError' and r[1] is False and 'is being captured' in r[2]
          and bool((o1 == 7).all()) and bool((o2 == 7).all()),
          f"a batch given no stream with an out whose __cuda_array_interface__ names a stream being captured (capture: {cap}; {r})")
    # (a batch whose first out names no stream (version 2: the legacy default stream, nothing queued) and whose second, a
    # CuPy array, is filled late on CuPy's current stream)
    a0 = cupy.zeros(shape, dtype=np.int16)
    cupy.cuda.Device().synchronize()
    with cs:
        c = cupy.empty(shape, dtype=np.int16)
        spin_fill(c.data.ptr, c.size)
        cppzarr.read_zarr_batch([(path, None, None, CAI(a0, None, version=2)), (path, None, None, c)], order='C')
    cupy.cuda.Device().synchronize()
    check(right(a0) and right(c), 'a batch given no stream whose first out names no stream and whose CuPy out is filled late')
    # (a batch of a PyTorch out first, on a stream with nothing queued, and gpu=True's new array, made by CuPy's pool on
    # its current stream from a block still being filled there)
    if torch is not None:
        t0 = torch.empty(shape, dtype=torch.int16, device='cuda')
        torch.cuda.synchronize()
        with cs, torch.cuda.stream(torch.cuda.Stream()):
            junk = cupy.empty(shape, dtype=np.int16)
            spin_fill(junk.data.ptr, junk.size)
            ptr = junk.data.ptr
            del junk
            got = cppzarr.read_zarr_batch([(path, None, None, t0), (path, None, None)], order='C', gpu=True)
        cupy.cuda.Device().synchronize()
        torch.cuda.synchronize()
        check(got[1].data.ptr == ptr, "gpu=True's array in a batch made from the block freed while still being filled")
        check(right(t0) and right(got[1]), "a batch given no stream of a PyTorch out and gpu=True's array from a block still being filled")
    # (beside a capture on a blocking CuPy Stream(), in another thread, a batch whose first out names no stream, the legacy
    # default stream, and whose second names a non-blocking stream: refused, saying that out names no stream)
    o1, o2 = cupy.full(shape, 7, dtype=np.int16), cupy.full(shape, 7, dtype=np.int16)
    cupy.cuda.Device().synchronize()
    sb = cupy.cuda.Stream()
    r, cap = None, 'ok'
    try:
        with sb:
            sb.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                r = in_thread_attempt(lambda: cppzarr.read_zarr_batch(
                    [(path, None, None, CAI(o1, None, version=2)), (path, None, None, CAI(o2, hs.ptr))], order='C'), attempt)
                cupy.add(b, a, out=b)
            finally:
                gr = sb.end_capture()
            a.fill(3)
            b.fill(0)
            gr.launch()
        sb.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    check(cap == 'ok' and isinstance(r, list) and r[0] == 'GpuError' and r[1] is False and 'names no stream' in r[2]
          and bool((o1 == 7).all()) and bool((o2 == 7).all()),
          f"beside a capture on a CuPy Stream(), a batch given no stream whose first out names no stream (capture: {cap}; {r})")
    # (gpu=True given no stream inside a capture on a non-blocking CuPy stream current on this thread, with CuPy's
    # stream-ordered pool (MemoryAsyncPool), which would allocate into the capture: refused before CuPy allocates anything)
    pool = cupy.cuda.MemoryAsyncPool()
    asked = []

    def counted(n):
        asked.append(n)
        return pool.malloc(n)
    sa = cupy.cuda.Stream(non_blocking=True)
    r, cap, n_asked = None, 'ok', None
    try:
        with sa:
            sa.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                cupy.cuda.set_allocator(counted)
                try:
                    r = attempt(lambda: cppzarr.read_zarr(path, gpu=True, order='C'))
                    n_asked = len(asked)
                finally:
                    cupy.cuda.set_allocator(cupy.get_default_memory_pool().malloc)
                cupy.add(b, a, out=b)
            finally:
                gr = sa.end_capture()
            a.fill(3)
            b.fill(0)
            gr.launch()
        sa.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    check(cap == 'ok' and isinstance(r, list) and r[0] == 'GpuError' and r[1] is False and 'is being captured' in r[2] and n_asked == 0,
          f"gpu=True given no stream inside a capture of CuPy's current stream with MemoryAsyncPool (capture: {cap}; "
          f"allocations asked {n_asked}; {r})")
    # (with gpu=True given stream= another stream, inside a capture of CuPy's current stream with MemoryAsyncPool: the
    # array is made on the read's stream, not in the capture, and the read works)
    side = cupy.cuda.Stream(non_blocking=True)
    sa = cupy.cuda.Stream(non_blocking=True)
    r, cap, held = None, 'ok', {}
    try:
        with sa:
            sa.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                cupy.cuda.set_allocator(pool.malloc)
                try:
                    r = attempt(lambda: held.update(g=cppzarr.read_zarr(path, gpu=True, order='C', stream=side)))
                finally:
                    cupy.cuda.set_allocator(cupy.get_default_memory_pool().malloc)
                cupy.add(b, a, out=b)
            finally:
                gr = sa.end_capture()
            a.fill(3)
            b.fill(0)
            gr.launch()
        sa.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    check(cap == 'ok' and r == 'ok' and 'g' in held and right(held['g']),
          f"gpu=True given stream= another stream inside a capture of CuPy's current stream with MemoryAsyncPool (capture: {cap}; {r})")
    del held
    # (a write given no stream of memory known only by its __cuda_array_interface__, naming a stream being captured, into
    # an existing array of another type, whose data is copied to host memory to convert it: refused, nothing written, the
    # capture valid)
    pc = os.path.join(tmp, 'gpu_streams_conv.zarr')
    cppzarr.write_zarr(pc, want, chunks=[32, 32, 32])
    srcf = cupy.asarray(want.astype(np.float32) + 1)
    cupy.cuda.Device().synchronize()
    sw = cupy.cuda.Stream(non_blocking=True)
    r, cap = None, 'ok'
    try:
        with sw:
            sw.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                r = attempt(lambda: cppzarr.write_zarr(pc, CAI(srcf, sw.ptr), start_coords=[0, 0, 0]))
                cupy.add(b, a, out=b)
            finally:
                gr = sw.end_capture()
            a.fill(3)
            b.fill(0)
            gr.launch()
        sw.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    check(cap == 'ok' and isinstance(r, list) and r[0] == 'GpuError' and r[1] is False and 'is being captured' in r[2]
          and bool(np.array_equal(cppzarr.read_zarr(pc, order='C'), want)),
          f"a converted write given no stream of memory naming a stream being captured (capture: {cap}; {r})")
    # (outs on two GPUs, of different streams: the library's error, not a failed wait)
    if cupy.cuda.runtime.getDeviceCount() >= 2 and torch is not None:
        t1 = torch.zeros(shape, dtype=torch.int16, device='cuda:0')
        with cupy.cuda.Device(1):
            c1 = cupy.zeros(shape, dtype=np.int16)
            s1 = cupy.cuda.Stream(non_blocking=True)
        with cupy.cuda.Device(1), s1, torch.cuda.stream(torch.cuda.Stream(device='cuda:0')):
            r = attempt(lambda: cppzarr.read_zarr_batch([(path, None, None, t1), (path, None, None, c1)], order='C'))
        check(isinstance(r, list) and 'same GPU' in r[-1], f'a batch given no stream of outs on two GPUs ({r})')
    else:
        print('  (fewer than 2 GPUs, or no PyTorch: the batch of outs on two GPUs skipped)')

    # (without CuPy, the waits go through PyTorch's streams: a tensor on PyTorch's current stream and one known by a
    # __cuda_array_interface__ naming another PyTorch stream, filled late there)
    if torch is not None:
        code = r"""
import sys
sys.modules['cupy'] = None
import numpy as np, torch, cppzarr
path, cycles = sys.argv[1], int(sys.argv[2])
want = cppzarr.read_zarr(path, order='C')
class CAI:
    def __init__(self, t, st):
        self.t = t
        self.__cuda_array_interface__ = dict(t.__cuda_array_interface__, version=3, stream=st)
warm = torch.empty(want.shape, dtype=torch.int16, device='cuda')
cppzarr.read_zarr(path, out=warm, order='C')
torch.cuda.synchronize()
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
t1, t2 = (torch.empty(want.shape, dtype=torch.int16, device='cuda') for _ in range(2))
# (the second out's stream spins twice as long as the first's, the batch's own)
with torch.cuda.stream(s1):
    torch.cuda._sleep(cycles)
    t1.fill_(7)
with torch.cuda.stream(s2):
    torch.cuda._sleep(2 * cycles)
    t2.fill_(7)
with torch.cuda.stream(s1):
    cppzarr.read_zarr_batch([(path, None, None, t1), (path, None, None, CAI(t2, s2.cuda_stream))], order='C')
torch.cuda.synchronize()
# (and memory naming 1, the legacy default stream, PyTorch's default stream, filled late there)
t3 = torch.empty(want.shape, dtype=torch.int16, device='cuda')
torch.cuda.synchronize()
torch.cuda._sleep(2 * cycles)
t2.fill_(7)
with torch.cuda.stream(s1):
    cppzarr.read_zarr_batch([(path, None, None, t3), (path, None, None, CAI(t2, 1))], order='C')
torch.cuda.synchronize()
print('RESULT', bool(np.array_equal(t1.cpu().numpy(), want)), bool(np.array_equal(t2.cpu().numpy(), want)),
      bool(np.array_equal(t3.cpu().numpy(), want)))
"""
        try:
            child = subprocess.run([sys.executable, '-c', code, path, str(cycles)], capture_output=True, text=True, timeout=600)
            line = [l for l in child.stdout.splitlines() if l.startswith('RESULT')]
            check(line == ['RESULT True True True'], f'a batch given no stream of PyTorch outs on two streams, without CuPy '
                                                 f'({line or child.stderr[-600:]})')
        except subprocess.TimeoutExpired:
            check(False, 'a batch given no stream of PyTorch outs on two streams, without CuPy (no answer in 600 s)')
    print(f"GPU reads given no stream, on out's current stream (and batches of outs on different streams)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_byte_order(tmp, libs):
    """GPU data in the other byte order (big-endian: CuPy holds it only as a view, cupy.asarray(bytes).view('>i2')), in
    processes of their own. CuPy 14.2 was seen to report the native type's string ('<i2') in the __cuda_array_interface__
    of such a '>i2' view, whose bytes stay big-endian, once the interface of a native CuPy array of that type had been read
    in the process (by a GPU read or write of one, or by anything else, a bare read of the attribute among them); through
    1.9.0 the wrapper then wrote such views unswapped ([0 256 512 768] for [0 1 2 3]) and read native values into them,
    with no error. Three children: fresh (reads into big-endian outs first, then int16 writes), bare (the flip made by a
    bare read of a native int16 array's interface, then a write and the reads), and after a native GPU write and read
    (writes of int16, int32, float32, float64, complex64, contiguous and strided, int16 and float64 also reversed,
    F-contiguous and 2D, given no stream and a blocking stream; uint16, float16, complex128; 0-d, size-0 and broadcast
    views, which must do what the native data does; converted writes into an int32 array, contiguous and strided; memory
    known only by its __cuda_array_interface__, big-endian or with a dtype of another type than its typestr, refused).
    Writes must store their values; reads into a big-endian out (read_zarr, read_zarr_batch with it after and before a
    native out, and with gpu=True, no array made) must be refused before any GPU work, the outs untouched. Needs CuPy:
    skipped, with a note, without"""
    if 'cupy' not in libs:
        print('GPU data in the other byte order  skipped (no CuPy)')
        return True
    code = r"""
import json, os, sys
import numpy as np, cupy, cppzarr
tmp, phase = sys.argv[1], sys.argv[2]
shape = (16, 16, 16)
def values(dt):
    i = np.arange(np.prod(shape)).reshape(shape)
    if dt.kind == 'c':
        return (i * 0.5 - 7 + 1j * (i % 13 + 0.25)).astype(dt)
    if dt.kind == 'f':
        return (i * 0.5 - 7).astype(dt)
    if dt.kind == 'u':
        return (i % 3000 + 1).astype(dt)
    return (i % 3000 - 1000).astype(dt)
def bigview(x):
    # (x's values stored big-endian, held by CuPy as a view of their bytes)
    be = x.dtype.newbyteorder('>')
    return cupy.asarray(np.ascontiguousarray(x.astype(be)).view(np.uint8)).view(be)
res = {}
def attempt(call):
    try:
        call()
        return 'ok'
    except Exception as e:
        return [type(e).__name__, str(e)[:300]]
native = os.path.join(tmp, f'gpu_be_native_{phase}.zarr')
x16 = values(np.dtype('<i2'))
cppzarr.write_zarr(native, x16, chunks=[16, 16, 16])
def read_into_big():
    # (read_zarr; read_zarr_batch with the big-endian out after a native one and before it; gpu=True's batch with a
    # big-endian out given, under a counting allocator: refused before CuPy makes its array)
    o = bigview(np.full(shape, 7, np.int16))
    before = o.get()
    r = attempt(lambda: cppzarr.read_zarr(native, out=o, order='C'))
    cupy.cuda.Device().synchronize()
    after = o.get()
    batches = []
    for first in (False, True):
        ob, on = bigview(np.full(shape, 7, np.int16)), cupy.full(shape, 7, dtype=np.int16)
        outs = [ob, on] if first else [on, ob]
        rb = attempt(lambda: cppzarr.read_zarr_batch([(native, None, None, x) for x in outs], order='C'))
        cupy.cuda.Device().synchronize()
        batches.append([rb, bool((ob.get() == 7).all()) and bool((on == 7).all())])
    ob = bigview(np.full(shape, 7, np.int16))
    pool, asked = cupy.get_default_memory_pool(), []
    def counted(n):
        asked.append(n)
        return pool.malloc(n)
    cupy.cuda.set_allocator(counted)
    try:
        rg = attempt(lambda: cppzarr.read_zarr_batch([(native, None, None), (native, None, None, ob)], order='C', gpu=True))
    finally:
        cupy.cuda.set_allocator(pool.malloc)
    cupy.cuda.Device().synchronize()
    batches.append([rg, bool((ob.get() == 7).all()) and not asked])
    return dict(call=r, cai=o.__cuda_array_interface__['typestr'], untouched=bool(np.array_equal(after, before)),
                values=[int(v) for v in after.ravel()[:4]], batches=batches)
def write_case(name, v, want, kw, chunks=None):
    p = os.path.join(tmp, f'gpu_be_{phase}_{len(writes)}.zarr')
    r = attempt(lambda: cppzarr.write_zarr(p, v, chunks=chunks or [8, 8, 8][:v.ndim], **kw))
    got = cppzarr.read_zarr(p, order='C') if r == 'ok' else None
    if got is not None and got.shape != want.shape and got.size == want.size:
        got = got.reshape(want.shape)
    writes.append(dict(case=name, call=r, right=got is not None and bool(np.array_equal(got, want)),
                       got=None if got is None else [str(g) for g in got.ravel()[:3]]))
writes = []
if phase == 'fresh':
    res['read_big_out'] = read_into_big()
elif phase == 'bare':
    # (no cppzarr GPU call: the interface of a native int16 CuPy array read, nothing else)
    v = bigview(x16)
    res['cai_before'] = v.__cuda_array_interface__['typestr']
    cupy.zeros(4, np.int16).__cuda_array_interface__
    res['cai_after_bare'] = v.__cuda_array_interface__['typestr']
    write_case('i2 contiguous no stream, after a bare interface read', v, x16, {})
    res['read_big_out'] = read_into_big()
else:
    # (a native GPU write and read)
    cppzarr.write_zarr(os.path.join(tmp, 'gpu_be_trigger.zarr'), cupy.asarray(x16), chunks=[16, 16, 16])
    t = cupy.empty(shape, np.int16)
    cppzarr.read_zarr(os.path.join(tmp, 'gpu_be_trigger.zarr'), out=t, order='C')
    res['native'] = bool(np.array_equal(t.get(), x16))
    res['cai_after_native'] = bigview(x16).__cuda_array_interface__['typestr']
if phase != 'bare':
    for dt in ('<i2', '<i4', '<f4', '<f8', '<c8'):
        x = values(np.dtype(dt))
        for layout in ('contiguous', 'strided', 'reversed', 'F order', '2D'):
            if layout in ('reversed', 'F order', '2D') and dt not in ('<i2', '<f8'):
                continue
            sl = {'contiguous': np.s_[:], 'strided': np.s_[:, ::2], 'reversed': np.s_[::-1, :, 1::3], 'F order': np.s_[:],
                  '2D': np.s_[:, :, 3]}[layout]
            for how in ('no stream', 'stream='):
                # ('F order': an F-contiguous view, the transpose of x.T's bytes)
                base = bigview(np.ascontiguousarray(x.T)).T if layout == 'F order' else bigview(x)
                write_case(f'{dt[1:]} {layout} {how}', base[sl], x[sl], {} if how == 'no stream' else dict(stream=cupy.cuda.Stream()))
        if phase == 'fresh':
            break
if phase == 'after':
    for dt in ('<u2', '<f2', '<c16'):
        x = values(np.dtype(dt))
        write_case(f'{dt[1:]} contiguous no stream', bigview(x), x, {})
    # (0-d, size-0 and broadcast views: whatever the native data does, the same values or the same kind of error)
    same = []
    for name, cut in (('0-d', lambda a: a[1, 2, 3]), ('size-0', lambda a: a[:, :0]),
                      ('broadcast', lambda a: cupy.broadcast_to(a[0:1], shape))):
        out = []
        for v in (cut(cupy.asarray(x16)), cut(bigview(x16))):
            p = os.path.join(tmp, f'gpu_be_odd_{len(same)}_{len(out)}.zarr')
            r = attempt(lambda: cppzarr.write_zarr(p, v, chunks=[8] * max(v.ndim, 1)))
            out.append([r if r == 'ok' else r[0], cppzarr.read_zarr(p, order='C').tolist() if r == 'ok' else None])
        same.append([name, out, out[0] == out[1]])
    res['odd'] = same
    # (converted writes: an int16 big-endian view into an existing int32 array, copied to host memory and converted there)
    conv = []
    for name, sl in (('contiguous', np.s_[:]), ('strided', np.s_[:, :, ::2])):
        p = os.path.join(tmp, f'gpu_be_conv_{name}.zarr')
        cppzarr.write_zarr(p, np.zeros(shape, np.int32), chunks=[8, 8, 8])
        part = x16[sl]
        r = attempt(lambda: cppzarr.write_zarr(p, bigview(x16)[sl], start_coords=[0, 0, 0], end_coords=list(part.shape)))
        want = np.zeros(shape, np.int32)
        want[tuple(slice(0, n) for n in part.shape)] = part
        conv.append([name, r, bool(np.array_equal(cppzarr.read_zarr(p, order='C'), want))])
    res['conv'] = conv
    # (memory known only by its __cuda_array_interface__: big-endian with no dtype, or a dtype of another type than its
    # typestr: writes and reads refused, nothing written, the memory untouched)
    class CAI:
        def __init__(self, arr, typestr, dtype=None):
            self.arr, self.shape, self.ndim = arr, arr.shape, arr.ndim
            self.__cuda_array_interface__ = dict(arr.__cuda_array_interface__, typestr=typestr)
            if dtype is not None:
                self.dtype = np.dtype(dtype)
    cai = []
    for name, ts, dt in (('big-endian, no dtype', '>i2', None), ('dtype int32, typestr <i2', '<i2', np.int32)):
        mem = cupy.full(shape, 7, dtype=np.int16)
        pw = os.path.join(tmp, f'gpu_be_cai_{len(cai)}.zarr')
        rw = attempt(lambda: cppzarr.write_zarr(pw, CAI(mem, ts, dt), chunks=[8, 8, 8]))
        rr = attempt(lambda: cppzarr.read_zarr(native, out=CAI(mem, ts, dt), order='C'))
        cupy.cuda.Device().synchronize()
        cai.append([name, rw, rr, not os.path.exists(pw), bool((mem == 7).all())])
    res['cai'] = cai
    res['read_big_out'] = read_into_big()
res['writes'] = writes
print(json.dumps(res))
"""
    good = True
    for phase in ('fresh', 'bare', 'after'):
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp, phase], capture_output=True, text=True, timeout=600)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired as e:
            print(f'  {phase}: the child gave no answer in 600 s: {str(e.stderr or "")[-800:]}')
            good = False
            continue
        except (ValueError, IndexError):
            print(f'  {phase}: the child failed ({child.returncode}): {child.stderr[-800:]}')
            good = False
            continue
        if phase == 'bare':
            # (CuPy's flip, which the case is for: said, not required)
            print(f"  (a '>i2' view's interface said {r.get('cai_before')!r}, and {r.get('cai_after_bare')!r} after a bare read of "
                  "a native int16 array's interface)")
        if phase == 'after':
            print(f"  (after a native GPU write and read: native right {r.get('native')}, a '>i2' view's interface says "
                  f"{r.get('cai_after_native')!r})")
            if not r.get('native'):
                good = False
                print('  after: the native write and read: FAIL')
            for x in r.get('odd') or [None]:
                if not (isinstance(x, list) and x[2]):
                    good = False
                    print(f'  after: a 0-d, size-0 or broadcast big-endian view, against the native data: {x}')
            for x in r.get('conv') or [None]:
                if not (isinstance(x, list) and x[1] == 'ok' and x[2]):
                    good = False
                    print(f'  after: a converted write of a big-endian view: {x}')
            for x in r.get('cai') or [None]:
                if not (isinstance(x, list) and isinstance(x[1], list) and x[1][0] == 'Exception' and isinstance(x[2], list)
                        and x[2][0] == 'Exception' and x[3] and x[4]):
                    good = False
                    print(f'  after: memory known only by its __cuda_array_interface__: {x}')
        for w in r.get('writes') or [None]:
            if not (isinstance(w, dict) and w['call'] == 'ok' and w['right']):
                good = False
                print(f'  {phase}: a write of a big-endian CuPy view: {w}')
        b = r.get('read_big_out') or {}
        if not (isinstance(b.get('call'), list) and b['call'][0] == 'Exception' and 'byte order' in b['call'][1]
                and b.get('untouched') and len(b.get('batches') or []) == 3
                and all(isinstance(c, list) and c[0] == 'Exception' and 'byte order' in c[1] and u for c, u in b['batches'])):
            good = False
            print(f'  {phase}: a read into a big-endian CuPy out: {b}')
    print(f"GPU data in the other byte order (big-endian CuPy views written swapped, read into refused)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_given_streams(tmp, libs):
    """GPU calls given stream=, in processes of their own. A write given stream= another stream than the one the wrapper
    copies its data on (reversed CuPy data, a big-endian CuPy view, an expanded PyTorch tensor: copied on the data's
    library's current stream) waits there for the copy: the data, filled late on the current stream behind a
    spin of about 0.9 s, must be written as filled (a value of its own for each race; through 1.9.0 the write could read the copy before it was made). Refused
    with GpuError before the wrapper copies, allocates or queues anything (a counting allocator), the capture valid and
    nothing written: inside torch.cuda.graph, a write of reversed CuPy data given the capturing stream (and of strided
    data, which needs no copy: refused by the library); inside a capture on a non-blocking CuPy stream, an expanded
    PyTorch tensor written given that stream; inside torch.cuda.graph, a write of CuPy float data into an existing
    uint16 array (converted on the host) given the capturing stream, which the wrapper used to synchronize; gpu=True
    given stream= a stream being captured with CuPy's MemoryAsyncPool, before anything is allocated. gpu=True given
    stream= a handle works and warns nothing. A write converted on the host (into a uint16 array) given stream= a plain
    handle, its data filled late there, waits for it. Beside a capture on a blocking CuPy Stream(), in another thread, a
    write of reversed data and gpu=True given the legacy default stream are refused before anything is allocated, the
    capture valid. A batch given no stream of outs known only by __cuda_array_interface__ on
    two streams, with neither CuPy nor PyTorch importable, raises GpuError saying so, outs untouched. Without CuPy, an
    expanded PyTorch tensor filled late on a PyTorch stream and written given the per-thread default stream (2), which
    PyTorch has no stream for, waits for its copy on the host and is written as filled. Needs CuPy and PyTorch for most
    cases (skipped, with a note, without)"""
    good = True
    shape = (64, 64, 64)
    data = ((np.arange(np.prod(shape), dtype=np.int64) // 5) % 3000).astype(np.int16).reshape(shape)
    path = os.path.join(tmp, 'gpu_given.zarr')
    cppzarr.write_zarr(path, data, cname='zstd', chunks=[32, 32, 32])
    if 'cupy' in libs and 'torch' in libs:
        code = r"""
import json, os, sys, warnings
import numpy as np, cupy, torch, cppzarr
path, tmp = sys.argv[1], sys.argv[2]
want = cppzarr.read_zarr(path, order='C')
shape = want.shape
res = {}
def attempt(call):
    try:
        call()
        return 'ok'
    except cppzarr.GpuError as e:
        return ['GpuError', e.work_may_still_run, str(e)[:500]]
    except Exception as e:
        return [type(e).__name__, str(e)[:300]]
def gone(*names):
    return not any(os.path.exists(os.path.join(tmp, n)) for n in names)
cycles = 400_000_000
kernels = cupy.RawModule(code='''
extern "C" __global__ void spin(long long cycles){
    const long long t0 = clock64();
    while(clock64() - t0 < cycles){}
}
extern "C" __global__ void fill(short* p, long long n, short v){
    for(long long i = blockIdx.x*(long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x*blockDim.x) p[i] = v;
}''')
spin, fill = kernels.get_function('spin'), kernels.get_function('fill')
# (a) the wrapper's copy on the current stream, the write on another stream given: the write must wait for the copy
cs, ws = cupy.cuda.Stream(non_blocking=True), cupy.cuda.Stream(non_blocking=True)
# (the library's first GPU writes, of data like the races' on their stream, before them: the library's setup, nvCOMP's,
# and the buffers it keeps, whose making or freeing (cuMemFree waits for the whole GPU) would otherwise outlast the spin)
# (and of the races' own kinds, whose first copies load CuPy's and PyTorch's kernels: loading a module waits for the GPU)
nine = cupy.full(shape, 9, dtype=np.int16)
for i, v in enumerate([nine, nine, nine[::-1], nine.view('>i2'), torch.full((1, 64, 64), 9, dtype=torch.int16, device='cuda').expand(shape)]):
    with cs:
        cppzarr.write_zarr(os.path.join(tmp, f'gpu_given_w{i}.zarr'), v, chunks=[32, 32, 32], stream=ws)
cupy.cuda.Device().synchronize()
torch.cuda.synchronize()
# (each race fills its own value, so that a copy's block handed on from an earlier race cannot hold it)
def race_cupy(kind, value):
    with cs:
        src = cupy.zeros(shape, dtype=np.int16)
        # (a block of the copy's size, holding 3s, freed to CuPy's pool on cs: the copy gets it, so that a write that
        # reads it before the copy finds 3s, not the 7s an earlier copy left in a block handed on)
        junk = cupy.full(shape, 3, dtype=np.int16)
        cs.synchronize()
        del junk
        if kind == 'big-endian':
            # (its bytes: a big-endian view of them holds the 7s once filled)
            v = src.view('>i2')
        spin((1,), (1,), (np.int64(3 * cycles),))
        fill((64,), (256,), (np.uint64(src.data.ptr), np.int64(src.size), np.int16(value)))
        if kind == 'reversed':
            v = src[::-1]
        p = os.path.join(tmp, f'gpu_given_race_{kind}.zarr')
        r = attempt(lambda: cppzarr.write_zarr(p, v, chunks=[32, 32, 32], stream=ws))
    cupy.cuda.Device().synchronize()
    want_v = value if kind == 'reversed' else value * 256
    return dict(call=r, filled=r == 'ok' and bool((cppzarr.read_zarr(p) == want_v).all()))
res['race_cupy_reversed'] = race_cupy('reversed', 11)
res['race_cupy_big_endian'] = race_cupy('big-endian', 13)
ts = torch.cuda.Stream()
with torch.cuda.stream(ts):
    one = torch.zeros((1, 64, 64), dtype=torch.int16, device='cuda')
    junk = torch.full(shape, 3, dtype=torch.int16, device='cuda')
    ts.synchronize()
    del junk
    torch.cuda._sleep(3 * cycles)
    one.fill_(17)
    pt = os.path.join(tmp, 'gpu_given_race_torch.zarr')
    r = attempt(lambda: cppzarr.write_zarr(pt, one.expand(shape), chunks=[32, 32, 32], stream=ws))
torch.cuda.synchronize()
cupy.cuda.Device().synchronize()
res['race_torch_expanded'] = dict(call=r, filled=r == 'ok' and bool((cppzarr.read_zarr(pt) == 17).all()))

# (b), (e) inside torch.cuda.graph, given the capturing stream
x, y = torch.zeros(1000, device='cuda'), torch.zeros(1000, device='cuda')
y.copy_(x * 2 + 1)
def graph(body):
    g = torch.cuda.CUDAGraph()
    r = None
    try:
        with torch.cuda.graph(g):
            y.copy_(x * 2 + 1)
            r = body()
            y.add_(x)
        x.fill_(3)
        y.zero_()
        g.replay()
        torch.cuda.synchronize()
        x.zero_()
        return r, 'ok' if bool((y == 10).all()) else 'the replayed graph gave other values'
    except Exception as e:
        return r, f'{type(e).__name__}: {str(e)[:200]}'
asked = []
pool = cupy.get_default_memory_pool()
def counted(n):
    asked.append(n)
    return pool.malloc(n)
ca = cupy.asarray(want)
cupy.cuda.Device().synchronize()
def counting(call):
    del asked[:]
    cupy.cuda.set_allocator(counted)
    try:
        return [attempt(call), len(asked)]
    finally:
        cupy.cuda.set_allocator(pool.malloc)
r, cap = graph(lambda: [counting(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_given_g1.zarr'), ca[::-1], chunks=[32, 32, 32],
                                                            stream=torch.cuda.current_stream())),
                        counting(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_given_g2.zarr'), ca[:, ::2], chunks=[32, 32, 32],
                                                            stream=torch.cuda.current_stream()))])
torch.cuda.synchronize()
# (the strided write, refused by the library, may leave its new array's metadata)
res['torch_graph_copy'] = dict(calls=r, capture=cap, not_written=gone('gpu_given_g1.zarr'))
conv = os.path.join(tmp, 'gpu_given_conv.zarr')
cppzarr.write_zarr(conv, want.astype(np.uint16), chunks=[32, 32, 32])
cf = cupy.asarray(want.astype(np.float32) + 1)
cupy.cuda.Device().synchronize()
r, cap = graph(lambda: attempt(lambda: cppzarr.write_zarr(conv, cf, start_coords=[0, 0, 0], stream=torch.cuda.current_stream())))
torch.cuda.synchronize()
res['torch_graph_convert'] = dict(call=r, capture=cap,
                                  conv_kept=bool(np.array_equal(cppzarr.read_zarr(conv, order='C'), want.astype(np.uint16))))

# (b) inside a capture on a non-blocking CuPy stream: an expanded PyTorch tensor given that stream
a, b = cupy.zeros(1000, dtype=cupy.float32), cupy.zeros(1000, dtype=cupy.float32)
cupy.multiply(a, 2, out=b)
tone = torch.full((1, 64, 64), 5, dtype=torch.int16, device='cuda')
torch.cuda.synchronize()
def cupy_capture(body):
    sc = cupy.cuda.Stream(non_blocking=True)
    r, cap = None, 'ok'
    try:
        with sc:
            sc.begin_capture()
            try:
                cupy.multiply(a, 2, out=b)
                r = body(sc)
                cupy.add(b, a, out=b)
            finally:
                gr = sc.end_capture()
            a.fill(3)
            b.fill(0)
            gr.launch()
        sc.synchronize()
        if not bool((b == 9).all()):
            cap = 'the launched graph gave other values'
    except Exception as e:
        cap = f'{type(e).__name__}: {str(e)[:200]}'
    cupy.cuda.Device().synchronize()
    return r, cap
def torch_counting(call):
    before = torch.cuda.memory_stats().get('allocation.all.allocated', 0)
    r = attempt(call)
    return [r, torch.cuda.memory_stats().get('allocation.all.allocated', 0) - before]
r, cap = cupy_capture(lambda sc: torch_counting(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_given_c1.zarr'), tone.expand(shape),
                                                                           chunks=[32, 32, 32], stream=sc)))
res['cupy_capture_torch'] = dict(call=r, capture=cap, not_written=gone('gpu_given_c1.zarr'))

# (c) gpu=True given stream= the stream being captured, with MemoryAsyncPool: refused before anything is allocated
apool = cupy.cuda.MemoryAsyncPool()
def acounted(n):
    asked.append(n)
    return apool.malloc(n)
def gpu_true(sc):
    del asked[:]
    cupy.cuda.set_allocator(acounted)
    try:
        return [attempt(lambda: cppzarr.read_zarr(path, gpu=True, order='C', stream=sc)), len(asked)]
    finally:
        cupy.cuda.set_allocator(pool.malloc)
r, cap = cupy_capture(gpu_true)
res['gpu_true_captured'] = dict(call=r, capture=cap)
# (g) gpu=True given stream= a handle: works, and warns nothing
hs = cupy.cuda.Stream(non_blocking=True)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    held = {}
    r = attempt(lambda: held.update(g=cppzarr.read_zarr(path, gpu=True, order='C', stream=hs.ptr)))
hs.synchronize()
res['gpu_true_handle'] = dict(call=r, right='g' in held and bool(np.array_equal(cupy.asnumpy(held['g']), want)),
                              warnings=[f'{w.category.__name__}: {str(w.message)[:200]}' for w in caught])
# (e) a converted write given stream= a plain handle: float data filled late on that stream (behind a spin of about 0.9 s),
# copied to host memory on the current stream (the legacy default stream) and converted: it must wait for that stream
conv2 = os.path.join(tmp, 'gpu_given_conv2.zarr')
cppzarr.write_zarr(conv2, np.zeros(shape, np.uint16), chunks=[32, 32, 32])
srcf = cupy.zeros(shape, dtype=np.float32)
cppzarr.write_zarr(conv2, srcf, start_coords=[0, 0, 0], stream=cs.ptr)
cupy.cuda.Device().synchronize()
with cs:
    spin((1,), (1,), (np.int64(3 * cycles),))
    srcf.fill(23)
r = attempt(lambda: cppzarr.write_zarr(conv2, srcf, start_coords=[0, 0, 0], stream=cs.ptr))
cupy.cuda.Device().synchronize()
res['convert_handle'] = dict(call=r, filled=r == 'ok' and bool((cppzarr.read_zarr(conv2) == 23).all()))
# (b), (c) beside a capture on a blocking CuPy Stream(), in another thread whose current stream is non-blocking: a write of
# reversed data and gpu=True's read, given the legacy default stream, which CUDA lets nobody use then: refused before
# anything is allocated (a counting allocator in that thread), the capture valid
import threading
nb, sb = cupy.cuda.Stream(non_blocking=True), cupy.cuda.Stream()
def legacy_given():
    got, mine = [], []
    def counted_here(n):
        mine.append(n)
        return pool.malloc(n)
    cupy.cuda.set_allocator(counted_here)
    try:
        with nb:
            got.append([attempt(lambda: cppzarr.write_zarr(os.path.join(tmp, 'gpu_given_l1.zarr'), ca[::-1], chunks=[32, 32, 32],
                                                            stream=cupy.cuda.Stream.null)), len(mine)])
            del mine[:]
            got.append([attempt(lambda: cppzarr.read_zarr(path, gpu=True, order='C', stream=cupy.cuda.Stream.null)), len(mine)])
    finally:
        cupy.cuda.set_allocator(pool.malloc)
    return got
out, cap = [], 'ok'
try:
    with sb:
        sb.begin_capture()
        try:
            cupy.multiply(a, 2, out=b)
            th = threading.Thread(target=lambda: out.extend(legacy_given()), daemon=True)
            th.start()
            th.join(300)
            cupy.add(b, a, out=b)
        finally:
            gr = sb.end_capture()
        a.fill(3)
        b.fill(0)
        gr.launch()
    sb.synchronize()
    if not bool((b == 9).all()):
        cap = 'the launched graph gave other values'
except Exception as e:
    cap = f'{type(e).__name__}: {str(e)[:200]}'
cupy.cuda.Device().synchronize()
res['legacy_given'] = dict(calls=out, capture=cap, not_written=gone('gpu_given_l1.zarr'))
print(json.dumps(res))
"""
        try:
            child = subprocess.run([sys.executable, '-c', code, path, tmp], capture_output=True, text=True, timeout=900)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired as e:
            print(f'  the child gave no answer in 900 s: {str(e.stderr or "")[-800:]}')
            r, good = None, False
        except (ValueError, IndexError):
            print(f'  the child failed ({child.returncode}): {child.stderr[-800:]}')
            r, good = None, False
        if r is not None:
            def refused(x, words='the stream given'):
                return isinstance(x, list) and x[0] == 'GpuError' and x[1] is False and x[2].startswith('GPU: ') and words in x[2]

            for k in ('race_cupy_reversed', 'race_cupy_big_endian', 'race_torch_expanded'):
                if not (r[k]['call'] == 'ok' and r[k]['filled']):
                    good = False
                    print(f"  a write given stream= another stream than its copy's ({k}): {r[k]}")
            t = r['torch_graph_copy']
            c = t['calls'] or [[None, None]] * 2
            if not (t['capture'] == 'ok' and refused(c[0][0]) and c[0][1] == 0 and isinstance(c[1][0], list) and c[1][0][0] == 'GpuError'
                    and c[1][0][1] is False and t['not_written']):
                good = False
                print(f'  inside torch.cuda.graph, writes of CuPy data given the capturing stream: {t}')
            t = r['torch_graph_convert']
            if not (t['capture'] == 'ok' and refused(t['call']) and t['conv_kept']):
                good = False
                print(f'  inside torch.cuda.graph, a converted write given the capturing stream: {t}')
            t = r['cupy_capture_torch']
            if not (t['capture'] == 'ok' and t['call'] and refused(t['call'][0]) and t['call'][1] == 0 and t['not_written']):
                good = False
                print(f'  inside a CuPy capture, an expanded PyTorch tensor written given the capturing stream: {t}')
            t = r['gpu_true_captured']
            if not (t['capture'] == 'ok' and t['call'] and refused(t['call'][0]) and t['call'][1] == 0):
                good = False
                print(f'  gpu=True given stream= a stream being captured, with MemoryAsyncPool: {t}')
            t = r['gpu_true_handle']
            if not (t['call'] == 'ok' and t['right'] and not t['warnings']):
                good = False
                print(f'  gpu=True given stream= a handle: {t}')
            t = r['convert_handle']
            if not (t['call'] == 'ok' and t['filled']):
                good = False
                print(f'  a converted write given stream= a handle, its data filled late there: {t}')
            t = r['legacy_given']
            c = t['calls'] or []
            if not (t['capture'] == 'ok' and len(c) == 2 and all(refused(x[0], 'legacy default stream') and x[1] == 0 for x in c)
                    and t['not_written']):
                good = False
                print(f'  beside a capture on a CuPy Stream(), a write and gpu=True given the legacy default stream: {t}')
    else:
        print('  (no CuPy or no PyTorch: the cases of given streams beside captures and of the copy before a write skipped)')
    # (d) neither CuPy nor PyTorch: memory and streams of the driver's own, through ctypes
    code = r"""
import ctypes, json, sys
sys.modules['cupy'] = None
sys.modules['torch'] = None
import numpy as np, cppzarr
path = sys.argv[1]
cu = ctypes.CDLL('libcuda.so.1')
def ok(r, what):
    if r != 0:
        raise SystemExit(f'{what}: CUDA error {r}')
ok(cu.cuInit(0), 'cuInit')
dev, ctx = ctypes.c_int(), ctypes.c_void_p()
ok(cu.cuDeviceGet(ctypes.byref(dev), 0), 'cuDeviceGet')
ok(cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), 'cuDevicePrimaryCtxRetain')
ok(cu.cuCtxSetCurrent(ctx), 'cuCtxSetCurrent')
want = cppzarr.read_zarr(path, order='C')
n = want.nbytes
class CAI:
    def __init__(self, ptr, st):
        self.shape, self.ndim, self.dtype = want.shape, want.ndim, want.dtype
        self.__cuda_array_interface__ = dict(shape=want.shape, typestr=want.dtype.str, data=(ptr, False), version=3,
                                             strides=None, stream=st)
outs = []
for i in range(2):
    p, s = ctypes.c_uint64(), ctypes.c_void_p()
    ok(cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(n)), 'cuMemAlloc')
    ok(cu.cuMemsetD8_v2(p, ctypes.c_ubyte(7), ctypes.c_size_t(n)), 'cuMemsetD8')
    ok(cu.cuStreamCreate(ctypes.byref(s), 1), 'cuStreamCreate')
    outs.append((p, s))
ok(cu.cuCtxSynchronize(), 'cuCtxSynchronize')
try:
    cppzarr.read_zarr_batch([(path, None, None, CAI(p.value, s.value)) for p, s in outs], order='C')
    r = 'no error'
except cppzarr.GpuError as e:
    r = 'GpuError ' + str(e)[:300]
except Exception as e:
    r = f'{type(e).__name__} {str(e)[:300]}'
ok(cu.cuCtxSynchronize(), 'cuCtxSynchronize')
untouched = True
for p, _ in outs:
    h = np.empty(n, np.uint8)
    ok(cu.cuMemcpyDtoH_v2(h.ctypes.data_as(ctypes.c_void_p), p, ctypes.c_size_t(n)), 'cuMemcpyDtoH')
    untouched = untouched and bool((h == 7).all())
print('RESULT', json.dumps([r, untouched]))
"""
    try:
        child = subprocess.run([sys.executable, '-c', code, path], capture_output=True, text=True, timeout=600)
        line = [l for l in child.stdout.splitlines() if l.startswith('RESULT ')]
        got = json.loads(line[0][len('RESULT '):]) if len(line) == 1 else None
        if not (got is not None and got[0].startswith('GpuError GPU: ') and 'CuPy or PyTorch' in got[0] and got[1] is True):
            good = False
            print(f'  a batch of outs on two streams without CuPy or PyTorch: {line or child.stderr[-600:]}')
    except subprocess.TimeoutExpired:
        good = False
        print('  a batch of outs on two streams without CuPy or PyTorch: no answer in 600 s')
    if 'torch' in libs:
        code = r"""
import os, sys
sys.modules['cupy'] = None
import numpy as np, torch, cppzarr
tmp = sys.argv[1]
shape = (64, 64, 64)
for i in range(2):
    cppzarr.write_zarr(os.path.join(tmp, f'gpu_given_p{i}.zarr'), torch.full((1, 64, 64), 9, dtype=torch.int16, device='cuda').expand(shape),
                       chunks=[32, 32, 32], stream=2)
torch.cuda.synchronize()
ts = torch.cuda.Stream()
with torch.cuda.stream(ts):
    one = torch.zeros((1, 64, 64), dtype=torch.int16, device='cuda')
    junk = torch.full(shape, 3, dtype=torch.int16, device='cuda')
    ts.synchronize()
    del junk
    torch.cuda._sleep(1_200_000_000)
    one.fill_(19)
    p = os.path.join(tmp, 'gpu_given_ptds.zarr')
    cppzarr.write_zarr(p, one.expand(shape), chunks=[32, 32, 32], stream=2)
torch.cuda.synchronize()
print('RESULT', bool((cppzarr.read_zarr(p) == 19).all()))
"""
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp], capture_output=True, text=True, timeout=600)
            line = [l for l in child.stdout.splitlines() if l.startswith('RESULT ')]
            if line != ['RESULT True']:
                good = False
                print(f'  without CuPy, a write given the per-thread default stream of a copied PyTorch tensor: '
                      f'{line or child.stderr[-600:]}')
        except subprocess.TimeoutExpired:
            good = False
            print('  without CuPy, a write given the per-thread default stream: no answer in 600 s')
    print(f"GPU calls given stream= (a write waits there for its copy; streams checked before the wrapper's work; no CuPy or PyTorch)  "
          f"{'OK' if good else 'FAIL'}")
    return good


class _NoContext:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def in_thread_attempt(call, attempt):
    # attempt(call) in another thread (whose CuPy current stream is the legacy default stream), within 300 s
    import threading
    out = []
    t = threading.Thread(target=lambda: out.append(attempt(call)), daemon=True)
    t.start()
    t.join(300)
    return out[0] if out else 'no answer in 300 s'


def test_gpu(tmp, rng, libs):
    """GPU reads against host reads (see main)"""
    import cupy
    try:
        import torch
    except ImportError:
        torch = None

    def gpu_empty(lib, shape, dt, order):
        if lib == 'cupy':
            return cupy.empty(shape, dtype=dt, order=order)
        tdt = getattr(torch, 'bfloat16' if is_bfloat16(dt) else np.dtype(dt).name)
        if order == 'C':
            return torch.empty(shape, dtype=tdt, device='cuda')
        return torch.empty(shape[::-1], dtype=tdt, device='cuda').permute(*range(len(shape) - 1, -1, -1))

    def host_bytes(lib, a):
        # the output's bytes in its own order, to compare as they are (NaNs too)
        if lib == 'cupy':
            h = a.get(order='A')
        else:
            t = a.cpu()
            if t.dtype == torch.bfloat16:
                t = t.view(torch.int16)
            h = t.numpy()
        return np.asarray(h).tobytes(order='A')

    good = True
    dtypes = [np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.float16, np.float32, np.float64,
              np.complex64, np.complex128, np.bool_]
    if ml_dtypes is not None:
        dtypes.append(ml_dtypes.bfloat16)
    codecs = [('zstd', 1), ('lz4', 5), ('blosclz', 5), ('gzip', 5), ('none', 0)]
    shape = (70, 45, 33)
    arrays = []
    for dt in dtypes:
        d = values_like(rng, np.zeros(shape, dt))
        for cname, clevel in codecs:
            for zf, shards in [(2, None), (3, None), (3, [32, 32, 16])]:
                p = os.path.join(tmp, f"gpu_{np.dtype(dt).name}_{cname}_{zf}_{bool(shards)}.zarr")
                cppzarr.write_zarr(p, d, chunks=[16, 16, 8], cname=cname, clevel=clevel, zarr_format=zf, shards=shards)
                arrays.append((p, dt))
    # some chunks (or shards) missing
    for p, dt in arrays[::7]:
        files = sorted(os.path.join(r, f) for r, _, fs in os.walk(p) for f in fs if f not in ('zarr.json', '.zarray', '.zattrs'))
        for f in files[::4]:
            os.remove(f)
    regions = [([0, 0, 0], list(shape)), ([5, 7, 3], [61, 40, 29]), ([17, 17, 9], [18, 30, 10])]
    tried = 0
    for p, dt in arrays:
        for s, e in regions:
            for order in 'CF':
                ref = cppzarr.read_zarr(p, s, e, order=order)
                want = ref.tobytes(order='A')
                for lib in libs:
                    if lib == 'cupy' and is_bfloat16(dt):
                        continue      # (CuPy has no bfloat16)
                    out = gpu_empty(lib, [b - a for a, b in zip(s, e)], dt, order)
                    try:
                        got = cppzarr.read_zarr(p, s, e, out=out)
                    except Exception as ex:
                        # (a failed GPU read can leave the GPU unusable for the reads after it)
                        print('  GPU read failed:', lib, p, s, e, order, ex)
                        return False
                    tried += 1
                    if got is not out or host_bytes(lib, out) != want:
                        good = False
                        print('  GPU read differs:', lib, p, s, e, order)
                # a new CuPy array (gpu=True) in order; CuPy has no bfloat16
                try:
                    got = cppzarr.read_zarr(p, s, e, order=order, gpu=True)
                except Exception as ex:
                    if not (is_bfloat16(dt) and 'bfloat16' in str(ex)):
                        good = False
                        print('  gpu=True read failed:', p, s, e, order, ex)
                    continue
                tried += 1
                laid_out = got.flags.c_contiguous if order == 'C' else got.flags.f_contiguous
                if (is_bfloat16(dt) or not isinstance(got, cupy.ndarray) or got.dtype != ref.dtype or got.shape != ref.shape
                        or not laid_out or host_bytes('cupy', got) != want):
                    good = False
                    print('  gpu=True read differs:', p, s, e, order)
    # whole arrays into new CuPy arrays in their storage order, as read_zarr's NumPy arrays; and
    # a batch of new ones
    for p, dt in arrays[:60]:
        if is_bfloat16(dt):
            continue
        ref, got = cppzarr.read_zarr(p), cppzarr.read_zarr(p, gpu=True)
        tried += 1
        if (got.dtype != ref.dtype or got.shape != ref.shape or got.flags.c_contiguous != ref.flags.c_contiguous
                or got.flags.f_contiguous != ref.flags.f_contiguous or host_bytes('cupy', got) != ref.tobytes(order='A')):
            good = False
            print('  gpu=True whole-array read differs:', p)
    batch = [(p, [5, 7, 3], [61, 40, 29]) for p, dt in arrays[60:100] if not is_bfloat16(dt)]
    got = cppzarr.read_zarr_batch(batch, gpu=True, num_threads=4)
    good = good and all(isinstance(g, cupy.ndarray) and host_bytes('cupy', g) == cppzarr.read_zarr(p, s, e).tobytes(order='A')
                        for g, (p, s, e) in zip(got, batch))
    # a batch from several arrays (different data types and codecs) into one CuPy buffer each
    batch = [(p, [5, 7, 3], [61, 40, 29]) for p, dt in arrays[:40] if not is_bfloat16(dt)]
    outs = [cupy.empty((56, 33, 26), dtype=cppzarr.read_zarr(p, [0, 0, 0], [1, 1, 1]).dtype) for p, _, _ in batch]
    got = cppzarr.read_zarr_batch([r + (o,) for r, o in zip(batch, outs)], num_threads=4)
    good = good and all(g is o for g, o in zip(got, outs)) and all(
        np.array_equal(o.get(), cppzarr.read_zarr(p, s, e, order='C')) for o, (p, s, e) in zip(outs, batch))
    if torch is not None and 'torch' in libs:
        st = torch.cuda.Stream()
        o = torch.empty((56, 33, 26), dtype=torch.uint16, device='cuda')
        p = [q for q, dt in arrays if dt == np.uint16][0]
        cppzarr.read_zarr(p, [5, 7, 3], [61, 40, 29], out=o, stream=st)
        good = good and np.array_equal(o.cpu().numpy(), cppzarr.read_zarr(p, [5, 7, 3], [61, 40, 29], order='C'))
    # outputs from allocators whose memory belongs to no CUDA context (stream-ordered pools, CUDA's
    # virtual memory API): CuPy's async pool, and PyTorch's expandable segments and cudaMallocAsync
    # backend, each in a process of its own (PyTorch takes its allocator setting at its first
    # allocation)
    p = [q for q, dt in arrays if dt == np.uint16][0]
    want = cppzarr.read_zarr(p, [5, 7, 3], [61, 40, 29], order='C')
    try:
        pool = cupy.cuda.MemoryAsyncPool()
    except Exception:
        pool = None     # (no stream-ordered pools on this GPU or CUDA)
    if pool is not None:
        with cupy.cuda.using_allocator(pool.malloc):
            o = cupy.empty(want.shape, want.dtype)
        cppzarr.read_zarr(p, [5, 7, 3], [61, 40, 29], out=o)
        tried += 1
        if not np.array_equal(o.get(), want):
            good = False
            print('  GPU read into memory from a CuPy async pool differs')
    if torch is not None and 'torch' in libs:
        code = ("import sys, numpy as np, torch, cppzarr\n"
                "o = torch.empty((56, 33, 26), dtype=torch.uint16, device='cuda')\n"
                "cppzarr.read_zarr(sys.argv[1], [5, 7, 3], [61, 40, 29], out=o)\n"
                "w = cppzarr.read_zarr(sys.argv[1], [5, 7, 3], [61, 40, 29], order='C')\n"
                "print('SAME' if np.array_equal(o.cpu().numpy(), w) else 'DIFFERENT')\n")
        for conf in ('expandable_segments:True', 'backend:cudaMallocAsync'):
            r = subprocess.run([sys.executable, '-c', code, p], env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=conf),
                               capture_output=True, text=True)
            tried += 1
            if 'SAME' not in r.stdout:
                good = False
                print('  GPU read into PyTorch memory with', conf, 'failed:', (r.stderr.strip().splitlines() or [r.stdout])[-1])
    # regions whose chunks' stored bytes run over several of the reads' pieces (1 MiB, 4 MiB in runs
    # of 8 MiB or more: such a run's file is opened once for all its pieces), many of one array (its
    # metadata read once for the batch), in one batch with regions of another array (of as many
    # dimensions: a GPU batch's arrays all have the same number)
    runs = os.path.join(tmp, 'gpu_runs.zarr')
    dr = (np.arange(3 * 128 * 192 * 160, dtype=np.uint32).reshape(3, 128, 192, 160) * 2654435761 >> 20).astype(np.uint16)
    cppzarr.write_zarr(runs, dr, chunks=[1, 32, 64, 64], shards=[3, 128, 192, 192], zarr_format=3, cname='zstd', clevel=1)
    runs2 = os.path.join(tmp, 'gpu_runs2.zarr')
    cppzarr.write_zarr(runs2, dr[:, :64, :96, :80] ^ 0x5a5a, chunks=[1, 16, 32, 32], shards=[3, 64, 96, 96], zarr_format=3,
                       cname='zstd', clevel=1)
    batch = [(runs, [t, 0, 0, 0], [t + 1, 128, 192, 160]) for t in range(3)] * 2 + [(runs, [0, 17, 5, 9], [3, 100, 190, 151])]
    batch += [(runs2, [0, 0, 0, 0], [3, 64, 96, 80]), (runs2, [1, 3, 5, 7], [2, 60, 90, 77])]
    outs = [cupy.empty(tuple(b - a for a, b in zip(s, e)), dtype=np.uint16) for q, s, e in batch]
    got = cppzarr.read_zarr_batch([r + (o,) for r, o in zip(batch, outs)], num_threads=4)
    tried += len(batch)
    if not all(np.array_equal(o.get(), cppzarr.read_zarr(q, s, e, order='C')) for o, (q, s, e) in zip(outs, batch)):
        good = False
        print('  GPU batch over runs of several pieces differs')
    # refused: another shape, another data type, a batch of GPU and host outputs, an output
    # that is not contiguous, a batch with an array that is not there, gpu=True with a host
    # output (alone, and in a batch)
    p = [q for q, dt in arrays if dt == np.uint16][0]
    for bad in (lambda: cppzarr.read_zarr(p, [0, 0, 0], [10, 10, 10], out=cupy.empty((10, 10, 9), np.uint16)),
                lambda: cppzarr.read_zarr(p, [0, 0, 0], [10, 10, 10], out=cupy.empty((10, 10, 10), np.int16)),
                lambda: cppzarr.read_zarr_batch([(p, [0, 0, 0], [10, 10, 10], cupy.empty((10, 10, 10), np.uint16)),
                                                 (p, [0, 0, 0], [10, 10, 10], np.empty((10, 10, 10), np.uint16))]),
                lambda: cppzarr.read_zarr(p, [0, 0, 0], [10, 10, 10], out=cupy.empty((10, 10, 20), np.uint16)[:, :, ::2]),
                lambda: cppzarr.read_zarr_batch([(p, [0, 0, 0], [10, 10, 10], cupy.empty((10, 10, 10), np.uint16)),
                                                 (os.path.join(tmp, 'missing.zarr'), [0, 0, 0], [10, 10, 10],
                                                  cupy.empty((10, 10, 10), np.uint16))]),
                lambda: cppzarr.read_zarr(p, [0, 0, 0], [10, 10, 10], out=np.empty((10, 10, 10), np.uint16), gpu=True),
                lambda: cppzarr.read_zarr_batch([(p, [0, 0, 0], [10, 10, 10]),
                                                 (p, [0, 0, 0], [10, 10, 10], np.empty((10, 10, 10), np.uint16))], gpu=True)):
        try:
            bad()
            good = False
            print('  a GPU output that should be refused was not')
        except Exception:
            pass
    print(f"reading into GPU memory ({' and '.join(libs)}, {tried} reads)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_write(tmp, rng, libs):
    """GPU writes against host writes: every data type (bfloat16 from PyTorch), compressors the GPU
    compresses (blosc's zstd and lz4, none) and ones written through host memory (blosclz, gzip),
    both formats, sharded or not, CuPy arrays and PyTorch tensors in C order, F order and strided,
    then regions of other data written into the arrays (converted to their data type on the GPU),
    and a write on a PyTorch stream: the arrays must read the same and hold the same chunk files"""
    try:
        import torch
    except ImportError:
        torch = None
    if 'torch' not in libs:
        torch = None
    cupy = None
    if 'cupy' in libs:
        import cupy

    def chunk_files(p):
        return sorted(os.path.relpath(os.path.join(d, f), p) for d, _, fs in os.walk(p) for f in fs
                      if f not in ('.zarray', 'zarr.json', '.zattrs'))

    def to_gpu(lib, a, layout):
        # a host array on the GPU, C-contiguous (layout 0), F-contiguous (1) or a strided view (2)
        if lib == 'cupy':
            if layout == 2:
                big = cupy.zeros(a.shape[:-1] + (2 * a.shape[-1],), dtype=a.dtype)
                big[..., ::2] = cupy.asarray(a)
                return big[..., ::2]
            return cupy.asarray(np.asarray(a, order='F' if layout == 1 else 'C'))
        tdt = getattr(torch, 'bfloat16' if is_bfloat16(a.dtype) else np.dtype(a.dtype).name)
        src = torch.from_numpy(np.ascontiguousarray(a).view(np.int16) if is_bfloat16(a.dtype) else np.ascontiguousarray(a))
        if is_bfloat16(a.dtype):
            src = src.view(torch.bfloat16)
        t = src.to('cuda')
        assert t.dtype == tdt
        if layout == 1:
            return t.permute(*range(t.ndim - 1, -1, -1)).contiguous().permute(*range(t.ndim - 1, -1, -1))
        if layout == 2:
            big = torch.zeros(t.shape[:-1] + (2 * t.shape[-1],), dtype=t.dtype, device='cuda')
            big[..., ::2] = t
            return big[..., ::2]
        return t

    good, n = True, 0
    shape = (45, 33, 26)
    dtypes = [np.uint8, np.int8, np.uint16, np.int16, np.uint32, np.int32, np.uint64, np.int64, np.float16, np.float32,
              np.float64, np.complex64, np.complex128, np.bool_]
    try:
        import ml_dtypes
        if torch is not None:
            dtypes.append(ml_dtypes.bfloat16)
    except ImportError:
        pass
    configs = [('zstd', 2, None), ('lz4', 2, None), ('zstd', 3, None), ('zstd', 3, [32, 32, 26]), ('lz4', 3, [32, 32, 26]),
               ('blosclz', 2, None), ('gzip', 3, None), ('none', 3, [32, 32, 26])]
    for k, dt in enumerate(dtypes):
        if np.dtype(dt) == np.bool_:
            data = rng.random(shape) > 0.5
        elif np.dtype(dt).kind == 'c':
            data = (rng.integers(0, 200, shape) + 1j * rng.integers(0, 50, shape)).astype(dt)
        else:
            data = rng.integers(0, 100, shape).astype(dt)
        data[:16, :16, :16] = 0
        part = data[3:40, 5:30, 2:20][::-1].copy()
        for c, (cname, zf, shards) in enumerate(configs):
            lib = libs[(k + c) % len(libs)]
            if is_bfloat16(dt) and lib != 'torch':
                continue
            layout = (k + c) % 3
            pc = os.path.join(tmp, f"gw_{np.dtype(dt).name}_{cname}_{zf}_{bool(shards)}_cpu.zarr")
            pg = os.path.join(tmp, f"gw_{np.dtype(dt).name}_{cname}_{zf}_{bool(shards)}_gpu.zarr")
            args = dict(cname=cname, zarr_format=zf, chunks=[16, 16, 13], shards=shards)
            try:
                cppzarr.write_zarr(pc, data, **args)
                cppzarr.write_zarr(pg, to_gpu(lib, data, layout), num_threads=4, **args)
                cppzarr.write_zarr(pc, part, [5, 3, 1], [42, 28, 19])
                cppzarr.write_zarr(pg, to_gpu(lib, part, (layout + 1) % 3), [5, 3, 1], [42, 28, 19])
            except Exception as ex:
                good = False
                print('  GPU write failed:', lib, pg, ex)
                continue
            n += 2
            a, b = cppzarr.read_zarr(pc), cppzarr.read_zarr(pg)
            if a.dtype != b.dtype or a.tobytes() != b.tobytes() or chunk_files(pc) != chunk_files(pg):
                good = False
                print('  GPU write differs from the host write:', lib, pg)
    # regions of other data converted to the array's data type (floats into uint16, with halves and values past
    # its limits), as host data is: as MATLAB converts (matlab_cast), in host memory, then written from there
    for lib in libs:
        pc, pg = os.path.join(tmp, f'gw_conv_{lib}_cpu.zarr'), os.path.join(tmp, f'gw_conv_{lib}_gpu.zarr')
        data = rng.integers(0, 1000, shape).astype(np.uint16)
        part = (rng.random((20, 20, 10)) * 999).astype(np.float32)
        part[0, 0, :4] = [2.5, -1.5, 70000, 0.5]
        cppzarr.write_zarr(pc, data, zarr_format=3)
        cppzarr.write_zarr(pg, to_gpu(lib, data, 0), zarr_format=3)
        cppzarr.write_zarr(pc, part, [5, 5, 5], [25, 25, 15])
        cppzarr.write_zarr(pg, to_gpu(lib, part, 0), [5, 5, 5], [25, 25, 15])
        n += 1
        exp = data.copy()
        exp[5:25, 5:25, 5:15] = matlab_cast(part, np.uint16)
        if cppzarr.read_zarr(pc).tobytes() != cppzarr.read_zarr(pg).tobytes() or not np.array_equal(cppzarr.read_zarr(pg), exp):
            good = False
            print('  GPU write of data converted to the array\'s data type differs:', lib)
    # on a PyTorch stream, data made on it
    if torch is not None:
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            t = torch.arange(45 * 33 * 26, device='cuda', dtype=torch.int32).reshape(shape) % 1000
            p = os.path.join(tmp, 'gw_stream.zarr')
            cppzarr.write_zarr(p, t, zarr_format=3, stream=st)
        n += 1
        if not np.array_equal(cppzarr.read_zarr(p), (np.arange(45 * 33 * 26, dtype=np.int32).reshape(shape) % 1000)):
            good = False
            print('  GPU write on a PyTorch stream differs')
        # (no stream given: the current one, where the data was made, after the GPU spends a while
        # on it: a write on another stream would find zeros)
        with torch.cuda.stream(st):
            t = torch.zeros(shape, device='cuda', dtype=torch.int16)
            torch.cuda._sleep(100_000_000)
            t.fill_(3)
            p = os.path.join(tmp, 'gw_current_stream.zarr')
            cppzarr.write_zarr(p, t, zarr_format=3)
        n += 1
        if not np.array_equal(cppzarr.read_zarr(p), np.full(shape, 3, np.int16)):
            good = False
            print('  GPU write of data made on the current PyTorch stream differs')
    # the buffers kept between calls freed (gpu_release_buffers): the reads and writes after make new ones
    for lib in libs:
        data = rng.integers(0, 1000, shape).astype(np.uint16)
        p = os.path.join(tmp, f'gw_release_{lib}.zarr')
        cppzarr.gpu_release_buffers()
        cppzarr.write_zarr(p, to_gpu(lib, data, 0), zarr_format=3, chunks=[16, 16, 16], shards=[32, 32, 32])
        cppzarr.gpu_release_buffers()
        cppzarr.gpu_release_buffers()
        if lib == 'cupy':
            got = cppzarr.read_zarr(p, order='C', gpu=True).get()
        else:
            o = torch.empty(shape, dtype=torch.uint16, device='cuda')
            cppzarr.read_zarr(p, order='C', out=o)
            got = o.cpu().numpy()
        cppzarr.gpu_release_buffers()
        n += 1
        if not np.array_equal(got, data) or not np.array_equal(cppzarr.read_zarr(p), data):
            good = False
            print('  GPU write or read after gpu_release_buffers differs:', lib)
    print(f"writing from GPU memory ({' and '.join(libs)}, {n} writes)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_nvcomp(tmp, rng, libs):
    """The nvCOMP that GPU reads and writes use. gpu_nvcomp_version() gives (version, '') or (None, why), the
    same each time, and what CPPZARR_TEST_NVCOMP_VERSION expects when it is set ('none', or the start of a
    version such as 6.1): a run meant to test nvCOMP must not pass without it. Then, each in a process of its
    own (Linux): nvCOMP is loaded by the first read that needs it and not before (lazy, with nvCOMP); without
    it (CPPZARR_NVCOMP=0) reads and writes that need none say nothing, the first read of zstd chunks says once
    that nvCOMP is not available and reads the host reader's values, and a write holds the host writer's bytes
    (note); with CPPZARR_GPU_STRICT=1 too such a read and write fail with the reason and nothing is said
    (strict); and with nvCOMP, CPPZARR_GPU_STRICT=1 changes nothing (strictwith)."""
    good = True
    nv, nv_why = cppzarr.gpu_nvcomp_version()
    shaped = ((nv is None and isinstance(nv_why, str) and nv_why != '') or
              (isinstance(nv, str) and re.fullmatch(r'\d+\.\d+\.\d+', nv) is not None and nv_why == ''))
    expect = os.environ.get('CPPZARR_TEST_NVCOMP_VERSION')
    if not shaped or cppzarr.gpu_nvcomp_version() != (nv, nv_why):
        good = False
        print(f'  gpu_nvcomp_version() = {(nv, nv_why)!r}, then {cppzarr.gpu_nvcomp_version()!r}')
    if expect and not ((nv is None) if expect == 'none' else (nv is not None and nv.startswith(expect))):
        good = False
        print(f'  gpu_nvcomp_version() = {(nv, nv_why)!r}, expected {expect}')
    cases = []
    if sys.platform.startswith('linux'):
        shape = (40, 24, 18)
        data = rng.integers(0, 3000, shape).astype(np.uint16)
        paths = {}
        for name, kw in (('none', dict(cname='none', clevel=0)), ('blosclz', dict(cname='blosclz')), ('zstd', dict(cname='zstd')),
                         ('lz4', dict(cname='lz4', zarr_format=3, shards=[32, 16, 18])), ('gzip', dict(cname='gzip'))):
            paths[name] = os.path.join(tmp, f'gpu_nv_{name}.zarr')
            cppzarr.write_zarr(paths[name], data, chunks=[16, 8, 9], **kw)
        code = r"""
import json, os, sys
import numpy as np, cppzarr
case, lib, tmp = sys.argv[1], sys.argv[2], sys.argv[3]
paths = json.loads(sys.argv[4])
if lib == 'cupy':
    import cupy
else:
    import torch
def mapped():
    # whether an nvCOMP is mapped into this process: a file named libnvcomp... (not by a folder's name)
    with open('/proc/self/maps') as f:
        return any(os.path.basename(line.rstrip('\n')).startswith('libnvcomp') for line in f if '/' in line)
def to_gpu(a):
    return cupy.asarray(a) if lib == 'cupy' else torch.from_numpy(a).cuda()
def read(name):
    # a read into GPU memory against the host read; an exception's text when it fails
    want = cppzarr.read_zarr(paths[name], order='C')
    try:
        if lib == 'cupy':
            got = cppzarr.read_zarr(paths[name], order='C', gpu=True).get()
        else:
            out = torch.empty(want.shape, dtype=torch.uint16, device='cuda')
            cppzarr.read_zarr(paths[name], order='C', out=out)
            got = out.cpu().numpy()
    except Exception as e:
        return str(e)
    return np.array_equal(got, want)
def files(p):
    out = {}
    for root, _, names in os.walk(p):
        for n in names:
            if n not in ('.zarray', 'zarr.json', '.zattrs', '.zgroup'):
                with open(os.path.join(root, n), 'rb') as f:
                    out[os.path.relpath(os.path.join(root, n), p)] = f.read()
    return out
def write(name, **kw):
    # a write from GPU memory and the same write from host memory: [the arrays hold files of the same names,
    # with the same bytes, and the GPU's reads back as the data]; an exception's text when the GPU write fails
    d = (np.arange(40 * 24 * 18, dtype=np.uint16).reshape(40, 24, 18) * 7 % 3001).astype(np.uint16)
    pg, ph = os.path.join(tmp, f'gpu_nv_{case}_{name}_g.zarr'), os.path.join(tmp, f'gpu_nv_{case}_{name}_h.zarr')
    cppzarr.write_zarr(ph, d, chunks=[16, 8, 9], **kw)
    try:
        cppzarr.write_zarr(pg, to_gpu(d), chunks=[16, 8, 9], **kw)
    except Exception as e:
        return str(e)
    fg, fh = files(pg), files(ph)
    return [len(fg) > 0 and sorted(fg) == sorted(fh), fg == fh, bool(np.array_equal(cppzarr.read_zarr(pg), d))]
r = {'available': cppzarr.gpu_available()[0], 'mapped0': mapped()}
r['plain'] = [read('none'), read('blosclz'), write('gzip', cname='gzip')]
r['mapped1'] = mapped()
sys.stderr.write('MARK\n')
sys.stderr.flush()
r['zstd'] = [read('zstd'), read('zstd'), read('lz4'), read('gzip')]
r['mapped2'] = mapped()
r['write'] = [write('zstd', cname='zstd'), write('lz4', cname='lz4', zarr_format=3, shards=[32, 16, 18])]
r['version'] = cppzarr.gpu_nvcomp_version()
print(json.dumps(r))
"""
        # (the note's own start on stderr, which CPPZARR_GPU_PROFILE's lines do not hold, and the words an error has)
        said, note = 'cpp-zarr: nvCOMP is not available', 'nvCOMP is not available'
        runs = [('note', dict(CPPZARR_NVCOMP='0')), ('strict', dict(CPPZARR_NVCOMP='0', CPPZARR_GPU_STRICT='1'))]
        if nv is not None:
            runs += [('lazy', {}), ('strictwith', dict(CPPZARR_GPU_STRICT='1'))]
        for case, more in runs:
            env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_NVCOMP', 'CPPZARR_GPU_STRICT', 'CPPZARR_GPU_WRITE_HOST')}
            env.update(more)
            child = subprocess.run([sys.executable, '-c', code, case, libs[0], tmp, json.dumps(paths)], env=env, capture_output=True, text=True)
            try:
                r = json.loads(child.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError):
                good = False
                print(f'  {case}: the child failed ({child.returncode}): {child.stderr[-600:]}')
                continue
            before, _, after = child.stderr.partition('MARK\n')
            # (reads and writes that need no nvCOMP: uncompressed and blosclz chunks, and a gzip array, which is always
            # written through host memory, with the host writer's bytes)
            fine = (r['available'] is True and not r['mapped0'] and not r['mapped1'] and r['plain'] == [True, True, [True, True, True]]
                    and said not in before)
            if case in ('lazy', 'strictwith'):
                # (with nvCOMP: loaded by the first read of zstd chunks; the GPU compresses other bytes)
                fine = (fine and r['zstd'] == [True] * 4 and r['mapped2'] and r['version'] == [nv, ''] and said not in after
                        and all(isinstance(w, list) and w[0] and w[2] for w in r['write']))
            elif case == 'note':
                fine = (fine and r['zstd'] == [True] * 4 and not r['mapped2'] and r['write'] == [[True, True, True]] * 2
                        and after.count(said) == 1 and 'CPPZARR_NVCOMP=0' in after and r['version'][0] is None
                        and 'CPPZARR_NVCOMP=0' in r['version'][1])
            else:
                named = lambda e: isinstance(e, str) and 'CPPZARR_GPU_STRICT' in e and note in e and 'CPPZARR_NVCOMP=0' in e
                fine = fine and all(named(e) for e in r['zstd']) and all(named(e) for e in r['write']) and not r['mapped2'] and said not in after
            cases.append(case)
            if not fine:
                good = False
                print(f'  {case}: {r}; stderr: {child.stderr[-600:]}')
    print(f"the nvCOMP GPU reads and writes use ({nv if nv else 'none: ' + nv_why}; {', '.join(cases) or 'no cases'})  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_nvcomp_start(tmp, libs):
    """nvCOMP's start in a GPU's CUDA context when the caller's allocator caches nearly all of the GPU (Linux, nvCOMP;
    each case a child process: nvCOMP's state, the give-backs and the stderr note are the process's). out is made with
    torch.empty (or cupy.empty), and nothing else runs on the GPU first, so that nvCOMP's start needs its memory: 2 MiB,
    and for zstd decompression about 0.45 MiB a multiprocessor more, which the driver takes beside the caches. Through
    1.9.0 the process's first zstd read then failed with "nvCOMP could not start decompressing (status 1000, ...)" for
    good; through the commit before the give-back it was right but decoded on the CPU (strict: failed). Now a call that
    borrows has its allocator give what it caches on that GPU back to the device (one refused request: one more
    out-of-memory event in torch.cuda.memory_stats()['num_ooms']), once for each nvCOMP codec, GPU and process, and runs
    once more, where nvCOMP starts. Checked: (Y1) PyTorch's cache filled until 10 MiB, and until half the start's reserve,
    are free: the first zstd read is right and nvCOMP's (its CPPZARR_GPU_PROFILE line says no chunk was decoded on the
    host), no note on stderr, num_ooms up by one, the cache given back (PyTorch's reserved memory fell); with
    CPPZARR_GPU_STRICT=1 the same, no error; the cache filled again until 2 to 12 MiB are free (below nvCOMP's 16 MiB
    start reserve, checked), a first lz4 read: its own give-back (num_ooms up by one, nvCOMP's); a zstd read after:
    num_ooms unchanged. Live tensors holding the GPU instead (a small array, half
    the reserve free): PyTorch caches nothing that a give-back would free, so none is asked for: the first read right on
    the CPU with the note, num_ooms unchanged by it and by the next read. A CuPy array with CuPy's pool holding the GPU:
    right and nvCOMP's, the pool's cache given back (its total fell). (Y2) a kind found small on lz4 reads at ease,
    PyTorch's cache then filled, the first two zstd reads of that kind: both right, and the first or the second nvCOMP's
    (the first may go by the answer, kept up to a second, that nothing was cached). (Y3, two GPUs, else skipped) a read's work set aside on GPU 0 (a kernel holds it, CPPZARR_GPU_TIMEOUT=2;
    the wrapper's own pause of GPU 0 cleared, so that the library's guard is what is checked), then the first zstd read
    on GPU 1 with its cache holding the device: right on the CPU, num_ooms of GPU 1 unchanged, nothing given back.
    (off) CPPZARR_GPU_LEND unset, PyTorch's cache filled until half the start's reserve is free: the first zstd read is right
    on the CPU with the note, num_ooms and the cache unchanged; after one torch.cuda.empty_cache() the next is nvCOMP's."""
    if not sys.platform.startswith('linux') or cppzarr.gpu_nvcomp_version()[0] is None or 'torch' not in libs:
        why = 'not Linux' if not sys.platform.startswith('linux') else 'no nvCOMP' if cppzarr.gpu_nvcomp_version()[0] is None else 'no PyTorch'
        print(f'nvCOMP start beside full caches  skipped ({why})')
        return True
    good = True
    big, small = (256, 256, 256), (64, 64, 64)
    paths = {}
    for name, shape, cname, chunks in (('zstd', big, 'zstd', 128), ('lz4', big, 'lz4', 128), ('szstd', small, 'zstd', 32),
                                       ('slz4', small, 'lz4', 32)):
        a = ((np.arange(int(np.prod(shape)), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(shape)
        paths[name] = os.path.join(tmp, f'gpu_nvstart_{name}.zarr')
        cppzarr.write_zarr(paths[name], a, chunks=[chunks] * 3, cname=cname, clevel=1, order='C')
    code = r"""
import json, os, sys, time
import numpy as np, cppzarr
from cppzarr import cppzarrwrappers as wr
mode, d = sys.argv[1], sys.argv[2]
MiB = 1 << 20
P = {k: os.path.join(d, f'gpu_nvstart_{k}.zarr') for k in ('zstd', 'lz4', 'szstd', 'slz4')}
def want(k):
    shape = (256, 256, 256) if k in ('zstd', 'lz4') else (64, 64, 64)
    return ((np.arange(int(np.prod(shape)), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(shape)
res = {}
import torch
dev = 1 if mode == 'twogpu' else 0
if mode == 'twogpu':
    if torch.cuda.device_count() < 2:
        print(json.dumps({'skipped': 'one GPU'}), flush=True)
        os._exit(0)
    import cupy
    sms0 = cupy.cuda.Device(0).attributes['MultiProcessorCount']
    spin = cupy.RawKernel(r'''
extern "C" __global__ void spin(unsigned long long ns){
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while(t - t0 < ns);
}''', 'spin')
    with cupy.cuda.Device(0):
        o0 = cupy.empty((256, 256, 256), cupy.uint16)
        cppzarr.read_zarr(P['zstd'], out=o0)
        cupy.cuda.Device(0).synchronize()
        s0 = cupy.cuda.Stream(non_blocking=True)
        with s0:
            spin((sms0 * 32,), (64,), (np.uint64(20 * 10**9),))
        time.sleep(0.3)
        os.environ['CPPZARR_GPU_TIMEOUT'] = '2'
        try:
            cppzarr.read_zarr(P['zstd'], out=o0)
            res['set aside'] = 'it worked'
        except Exception as e:
            res['set aside'] = str(e)[:120]
        del os.environ['CPPZARR_GPU_TIMEOUT']
    # (the wrapper's own pause of GPU 0 cleared: the library's guard alone keeps GPU 1's call from giving back)
    res['paused'] = sorted({k[0] for k in wr._lend_lost})
    wr._lend_lost.clear()
sms = torch.cuda.get_device_properties(dev).multi_processor_count
need = 16 + sms // 2
lib = 'cupy' if mode == 'cupy' else 'torch'
if lib == 'cupy':
    import cupy
    pool = cupy.get_default_memory_pool()
def new_out(k):
    shape = (256, 256, 256) if k in ('zstd', 'lz4') else (64, 64, 64)
    if lib == 'cupy':
        with cupy.cuda.Device(dev):
            return cupy.empty(shape, cupy.uint16)
    return torch.empty(shape, dtype=torch.uint16, device=f'cuda:{dev}')
def free_now():
    if lib == 'cupy':
        return cupy.cuda.Device(dev).mem_info[0]
    torch.cuda.synchronize(dev)
    return torch.cuda.mem_get_info(dev)[0]
def fill(level, live=False, fine=False):
    # (the allocator's blocks until about level MiB stay free on the device, in steps of 16 MiB at least (PyTorch rounds
    # smaller requests up to segments of 20 MiB); let go into the cache, or kept alive as live tensors. fine: then steps
    # of 10 MiB too (PyTorch rounds 10 MiB and more to 2 MiB), so that what stays free is below level + 10 MiB)
    held, step = [], 4096 * MiB
    def smaller(st):
        return 10 * MiB if fine and st >= 16 * MiB and st // 2 < 16 * MiB else st // 2
    while step >= 16 * MiB or (fine and step == 10 * MiB):
        f = free_now()
        if f - step < level * MiB:
            step = smaller(step)
            continue
        try:
            held.append(cupy.empty(step, cupy.uint8) if lib == 'cupy' else torch.empty(step, dtype=torch.uint8, device=f'cuda:{dev}'))
        except Exception:
            step = smaller(step)
    res.setdefault('free', []).append(free_now() >> 20)
    if live:
        return held
    del held
    return None
def ooms():
    return torch.cuda.memory_stats(dev).get('num_ooms', 0) if lib == 'torch' else 0
def cached():
    return torch.cuda.memory_reserved(dev) if lib == 'torch' else pool.total_bytes()
def read(tag, k, out):
    sys.stderr.write(f'@@ {tag}\n'); sys.stderr.flush()
    o, c = ooms(), cached()
    try:
        cppzarr.read_zarr(P[k], out=out)
        if lib == 'torch':
            torch.cuda.synchronize(dev)
            back = out.cpu().numpy()
        else:
            back = cupy.asnumpy(out)
        got = 'right' if np.array_equal(back, want(k)) else 'WRONG'
    except Exception as e:
        got = f'{type(e).__name__}: {str(e)[:300]}'
    sys.stderr.write(f'@@ end {tag}\n'); sys.stderr.flush()
    res[tag] = {'got': got, 'ooms': ooms() - o, 'cached MiB': [c >> 20, cached() >> 20]}
with (cupy.cuda.Device(dev) if lib == 'cupy' else torch.cuda.device(dev)):
    if mode in ('cache10', 'cachehalf', 'cupy', 'twogpu'):
        out = new_out('zstd')
        fill(10 if mode != 'cachehalf' else need // 2)
        read('first', 'zstd', out)
        if mode in ('cache10', 'cachehalf'):
            # (below nvCOMP's 16 MiB start reserve every time, whatever the GPU: 2 to 12 MiB free; the fill to 10 MiB in
            # steps of 16 left 10 to about 26, and above 16 the lz4 start needs no give-back)
            fill(2, fine=True)
            read('lz4', 'lz4', out)
            read('again', 'zstd', out)
    elif mode == 'off':
        out = new_out('szstd')
        fill(need // 2)
        read('first', 'szstd', out)
        torch.cuda.empty_cache()
        # (for a second after a call made room in vain a later one only asks the free memory: there is enough now)
        read('emptied', 'szstd', out)
    elif mode == 'live':
        out = new_out('szstd')
        held = fill(need // 2, live=True)
        read('first', 'szstd', out)
        read('next', 'szstd', out)
        del held
    elif mode == 'small':
        out = new_out('slz4')
        for i in range(3):
            read(f'at ease {i}', 'slz4', out)
        res['small kinds'] = len(wr._lend_small)
        fill(need // 2)
        read('first', 'szstd', out)
        read('second', 'szstd', out)
res['gave back'] = sorted(str(k) for k in getattr(wr, '_lend_gave_back', ()))
print(json.dumps(res), flush=True)
os._exit(0)
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_STRICT', 'CPPZARR_GPU_PROFILE')}
    env['CPPZARR_GPU_LEND'] = '1'
    env['CPPZARR_GPU_PROFILE'] = '1'
    cases = [('cache10', False), ('cachehalf', False), ('cache10', True), ('live', False), ('cupy', False), ('small', False),
             ('twogpu', False), ('off', False)]
    for mode, strict in cases:
        if mode == 'cupy' and 'cupy' not in libs or mode == 'twogpu' and 'cupy' not in libs:
            print(f'  (no CuPy: the {mode} case skipped)')
            continue
        e = dict(env)
        if strict:
            e['CPPZARR_GPU_STRICT'] = '1'
        if mode == 'off':
            del e['CPPZARR_GPU_LEND']
        label = f'  {mode}{" strict" if strict else ""}'
        try:
            child = subprocess.run([sys.executable, '-c', code, mode, tmp], env=e, capture_output=True, text=True, timeout=600)
            r = json.loads(child.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as x:
            print(f'{label}: the child failed ({type(x).__name__}): {(child.stderr[-800:] if "child" in dir() else "")}  FAIL')
            good = False
            continue
        if 'skipped' in r:
            print(f'{label}  skipped ({r["skipped"]})')
            continue
        # (each read's profile lines, between its markers)
        lines, at = {}, None
        for ln in child.stderr.splitlines():
            if ln.startswith('@@ end '):
                at = None
            elif ln.startswith('@@ '):
                at = ln[3:]
            elif at is not None and ln.startswith('cppzarr GPU read:') and 'regions' in ln:
                lines.setdefault(at, []).append(ln)
        last = lambda t: (lines.get(t) or [''])[-1]
        nv = lambda t: '(0 decoded on the host)' in last(t) and 'chunks decoded on the host' not in last(t)
        host = lambda t: "nvCOMP's start short of GPU memory" in last(t)
        notes = [l for l in child.stderr.splitlines() if l.startswith('cpp-zarr: nvCOMP is not available')]
        g = lambda t: r.get(t, {}).get('got', 'missing')
        oo = lambda t: r.get(t, {}).get('ooms', -1)
        cm = lambda t: r.get(t, {}).get('cached MiB', [0, 0])
        if mode in ('cache10', 'cachehalf', 'cupy'):
            fell = cm('first')[1] < cm('first')[0] // 2
            ok = (g('first') == 'right' and nv('first') and not notes and fell and (mode == 'cupy' or oo('first') == 1) and
                  "(0, 'zstd decompressor')" in r['gave back'])
            # (the fill before the lz4 read left less than nvCOMP's 16 MiB start reserve: else that read needs no give-back,
            # and the check is the fill's to fail, not the library's)
            lz4_short = mode == 'cupy' or (len(r.get('free', [])) > 1 and r['free'][1] < 16)
            if mode != 'cupy':
                ok = ok and lz4_short and g('lz4') == 'right' and nv('lz4') and oo('lz4') == 1 and "(0, 'lz4 decompressor')" in r['gave back'] and \
                    g('again') == 'right' and oo('again') == 0
            print(f"{label}: {r.get('free')} MiB free; first zstd read {g('first')[:160]} {'nvCOMP' if nv('first') else 'NOT nvCOMP'}'s, num_ooms "
                  f"+{oo('first')}, cached {cm('first')} MiB; lz4 {g('lz4')[:80]} +{oo('lz4')}; again +{oo('again')}; notes {len(notes)}; "
                  f"given back {r['gave back']}{'' if lz4_short else ' (the lz4 read began with 16 MiB or more free: the FILL missed)'}  {'OK' if ok else 'FAIL'}")
        elif mode == 'off':
            ok = (g('first') == 'right' and host('first') and len(notes) == 1 and oo('first') == 0 and cm('first')[0] == cm('first')[1] > 1024 and
                  g('emptied') == 'right' and nv('emptied') and oo('emptied') == 0 and r['gave back'] == [])
            print(f"{label}: CPPZARR_GPU_LEND unset, {r.get('free')} MiB free: first {g('first')[:160]} {'on the host' if host('first') else 'NOT on the host'}, "
                  f"num_ooms +{oo('first')}, cached {cm('first')} MiB; after one torch.cuda.empty_cache() {g('emptied')[:160]} "
                  f"{'nvCOMP' if nv('emptied') else 'NOT nvCOMP'}'s; notes {len(notes)}, given back {r['gave back']}  {'OK' if ok else 'FAIL'}")
        elif mode == 'live':
            # (live tensors: PyTorch caches nothing that torch.cuda.empty_cache() would free (the free parts of its
            # segments are not given back), so the wrapper says nothingCached and the library asks no give-back: the
            # read on the host at once, no request made (num_ooms +0), nothing given back)
            ok = (g('first') == 'right' and host('first') and len(notes) == 1 and oo('first') == 0 and g('next') == 'right' and
                  oo('next') == 0 and r['gave back'] == [])
            print(f"{label}: live tensors, {r.get('free')} MiB free: first {g('first')[:160]} {'on the host' if host('first') else 'NOT on the host'}, "
                  f"num_ooms +{oo('first')}, next +{oo('next')}, notes {len(notes)}, given back {r['gave back']}  {'OK' if ok else 'FAIL'}")
        elif mode == 'small':
            # (the at-ease reads found nothing cached and kept that answer for up to a second: the first read after the
            # fill may take the CPU route on it (startShort, the wrapper then looks again at once), so that the give-back
            # and nvCOMP come at the latest with the second, one call later)
            ok = (r.get('small kinds', 0) >= 1 and g('first') == 'right' and g('second') == 'right' and (nv('first') or nv('second')) and
                  "(0, 'zstd decompressor')" in r['gave back'])
            print(f"{label}: a kind small on lz4 reads ({r.get('small kinds')} small kinds), {r.get('free')} MiB free: its first zstd read "
                  f"{g('first')[:160]} {'nvCOMP' if nv('first') else 'NOT nvCOMP'}'s, second {g('second')[:80]} "
                  f"{'nvCOMP' if nv('second') else 'NOT nvCOMP'}'s, num_ooms +{oo('first')} +{oo('second')}, given back {r['gave back']}  "
                  f"{'OK' if ok else 'FAIL'}")
        else:
            ok = ('may still' in r.get('set aside', '') and g('first') == 'right' and host('first') and oo('first') == 0 and
                  r['gave back'] == [])
            print(f"{label}: GPU 1 while GPU 0 has set-aside work ({r.get('set aside', '')[:60]}; paused {r.get('paused')}), {r.get('free')} MiB "
                  f"free: {g('first')[:160]} {'on the host' if host('first') else 'NOT on the host'}, num_ooms of GPU 1 +{oo('first')}, given back "
                  f"{r['gave back']}  {'OK' if ok else 'FAIL'}")
        good = good and ok
    print(f"nvCOMP start beside full caches  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_nvcomp_start_unlent(tmp, libs):
    """A process's first zstd read, and first lz4 write, of a PyTorch tensor and of a CuPy array, with the allocator's
    cache empty and the GPU held by memory neither allocator caches (cuMemAlloc), at a few levels of free memory where
    the device can hold nvCOMP's start but not the call's buffers beside it, and the allocator cannot give the wrapper
    what the call needs (Linux, nvCOMP, PyTorch; each call a child process of its own, so that nvCOMP has not started in
    the context). The wrapper's run once more, given no block, used to call the library as a lending caller again,
    which got the sized error again (GpuError), while the same call with CPPZARR_GPU_LEND=0 was right, the codec's work
    on the CPU (an A100, free memory measured after the fill: reads at 137.9 MiB (a tensor) and 137.9 and 139.9 MiB (a CuPy
    array), the read needing 135; writes at 21.9 to 29.9 MiB, the write's part needing 17 MiB and nvCOMP's start 16
    more). It now runs lending nothing. Checked: at each level, lent and with
    CPPZARR_GPU_LEND=0, the two arms end the same way (right on the host with the stderr note, or right, or the sized
    error), not strict and with CPPZARR_GPU_STRICT=1 (the strict text), and every right call gives the values. Levels:
    reads, the need measured by a lent read at ease plus 2, 4 and 6 MiB; writes, the part's buffers (from the strict text
    of a write with CPPZARR_GPU_LEND=0 with 20 MiB free, or 24 or 28) plus 3, 7 and 11 MiB. These are fill targets: the
    fill leaves up to 2 MiB more free (137.9 to 141.9 MiB and 21.9 to 29.9 MiB measured on an A100)."""
    if not sys.platform.startswith('linux') or cppzarr.gpu_nvcomp_version()[0] is None or 'torch' not in libs:
        why = 'not Linux' if not sys.platform.startswith('linux') else 'no nvCOMP' if cppzarr.gpu_nvcomp_version()[0] is None else 'no PyTorch'
        print(f'nvCOMP start, the run once more lending nothing  skipped ({why})')
        return True
    shape = (256, 256, 256)
    a = ((np.arange(int(np.prod(shape)), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(shape)
    path = os.path.join(tmp, 'gpu_unlent_zstd.zarr')
    cppzarr.write_zarr(path, a, chunks=[128] * 3, cname='zstd', clevel=1, order='C')
    code = r"""
import ctypes, json, os, sys
import numpy as np, cppzarr
from cppzarr import cppzarrwrappers as wr
lib, level, path, op = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
MiB = 1 << 20
shape = (256, 256, 256)
want = ((np.arange(int(np.prod(shape)), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(shape)
res = {}
if lib == 'torch':
    import torch
    out = torch.empty(shape, dtype=torch.uint16, device='cuda:0') if op == 'read' else torch.from_numpy(want).cuda()
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    def free_now():
        torch.cuda.synchronize(0)
        return torch.cuda.mem_get_info(0)[0]
    back = lambda: out.cpu().numpy()
    cached = lambda: torch.cuda.memory_reserved(0) - torch.cuda.memory_allocated(0)
else:
    import cupy
    out = cupy.empty(shape, cupy.uint16) if op == 'read' else cupy.asarray(want)
    cupy.cuda.Device(0).synchronize()
    pool = cupy.get_default_memory_pool()
    pool.free_all_blocks()
    free_now = lambda: cupy.cuda.Device(0).mem_info[0]
    back = lambda: cupy.asnumpy(out)
    cached = lambda: pool.total_bytes() - pool.used_bytes()
# (the fill: raw allocations of the primary context, which neither allocator caches nor can give back)
cu = ctypes.CDLL('libcuda.so.1')
held = []
if level != 'measure':
    for step in [1 << k for k in range(34, 20, -1)]:
        while free_now() - step >= int(level) * MiB:
            p = ctypes.c_uint64()
            if cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(step)):
                break
            held.append(p.value)
    res['free'] = round(free_now() / MiB, 1)
    res['cached'] = cached() >> 20
sys.stderr.write('MARK\n')
sys.stderr.flush()
try:
    if op == 'read':
        cppzarr.read_zarr(path, out=out)
        res['got'] = 'right' if np.array_equal(back(), want) else 'WRONG'
    else:
        w = os.path.join(os.path.dirname(path), f'gpu_unlent_w_{os.getpid()}.zarr')
        cppzarr.write_zarr(w, out, chunks=[128] * 3, cname='lz4', clevel=1, order='C')
        res['got'] = 'right' if np.array_equal(cppzarr.read_zarr(w), want) else 'WRONG'
except Exception as e:
    res['got'] = f'{type(e).__name__}: {e}'
res['need'] = max([max(h[1], h[2]) for h in wr._lend_hints.values()] or [0]) >> 20
for p in held:
    cu.cuMemFree_v2(ctypes.c_uint64(p))
print(json.dumps(res), flush=True)
os._exit(0)
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_STRICT', 'CPPZARR_GPU_PROFILE')}
    env['CPPZARR_GPU_LEND'] = '1'
    said = 'cpp-zarr: nvCOMP is not available'

    def child(lib, level, more, op='read'):
        e = dict(env)
        e.update(more)
        try:
            c = subprocess.run([sys.executable, '-c', code, lib, str(level), path, op], env=e, capture_output=True, text=True, timeout=300)
            r = json.loads(c.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as x:
            return {'got': f'the child failed ({type(x).__name__})', 'kind': 'failed'}
        g = r['got']
        noted = said in c.stderr.partition('MARK\n')[2]
        r['kind'] = ('right on the host' if g == 'right' and noted else 'right' if g == 'right' else
                     'strict' if 'CPPZARR_GPU_STRICT is set' in g and 'nvCOMP is not available' in g else
                     'sized' if 'Not enough GPU memory' in g else 'other')
        return r

    m = child('torch', 'measure', {})
    need = m.get('need', 0)
    if m.get('got') != 'right' or not need:
        print(f"  a lent read at ease to measure its need: {m.get('got', '')[:200]} (need {need} MiB)  FAIL")
        print('nvCOMP start, the run once more lending nothing  FAIL')
        return False
    # (a write's part: the strict text of a first lz4 write with CPPZARR_GPU_LEND=0 where the device holds nvCOMP's start
    # (16 MiB) and not the part's buffers beside it: their need together less the start's)
    sized, w = None, {}
    for level in (20, 24, 28):
        w = child('torch', level, {'CPPZARR_GPU_STRICT': '1', 'CPPZARR_GPU_LEND': '0'}, 'write')
        sized = re.search(r"MiB free of the (\d+) MiB they need together, (\d+) MiB of it for nvCOMP", w.get('got', ''))
        if sized:
            break
    if not sized:
        print(f"  a first lz4 write with CPPZARR_GPU_LEND=0 and {w.get('free')} MiB free to measure its part's buffers: "
              f"{w.get('got', '')[:200]}  FAIL")
        print('nvCOMP start, the run once more lending nothing  FAIL')
        return False
    part = int(sized.group(1)) - int(sized.group(2))
    good, hosts = True, 0
    for op, levels in (('read', (need + 2, need + 4, need + 6)), ('write', (part + 3, part + 7, part + 11))):
        for lib in ('torch', 'cupy'):
            if lib not in libs:
                print(f'  (no CuPy: its {op}s skipped)')
                continue
            for strict in (False, True):
                for level in levels:
                    more = {'CPPZARR_GPU_STRICT': '1'} if strict else {}
                    lent = child(lib, level, more, op)
                    off = child(lib, level, dict(more, CPPZARR_GPU_LEND='0'), op)
                    ok = lent['kind'] == off['kind'] and lent['kind'] in (('strict', 'sized', 'right') if strict else
                                                                         ('right on the host', 'right', 'sized'))
                    hosts += lent['kind'] == 'right on the host'
                    good = good and ok
                    print(f"  {op} {lib}{' strict' if strict else ''} at {level} MiB (lent {lent.get('free')}, CPPZARR_GPU_LEND=0 "
                          f"{off.get('free')} MiB free, cached {lent.get('cached')}/{off.get('cached')}): lent {lent['kind']}"
                          f"{'' if lent['kind'] in ('right', 'right on the host') else ' (' + lent['got'][:160] + ')'}, "
                          f"CPPZARR_GPU_LEND=0 {off['kind']}  {'OK' if ok else 'FAIL'}")
    print(f"nvCOMP start, the run once more lending nothing (a read needs {need} MiB, a write's part {part}; {hosts} lent calls right on "
          f"the host)  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_lent_in_vain(tmp, libs):
    """Reads of 32 MiB with nothing to borrow and too little GPU memory for them whole (Linux, PyTorch, CuPy; a child process for each
    row): with CPPZARR_GPU_LEND=1 the later ones go the way of those with 0, the same values, chunks decompressed on the CPU and parts
    or the same error, not strict and with CPPZARR_GPU_STRICT=1, most in one library call where they succeed; so do batches. Such reads
    went through the CPU, or failed with CPPZARR_GPU_STRICT=1, where 0 read them on the GPU. The driver may refuse a buffer although it
    says there is room, in one process and not in the next, with 0 as with 1: such a read takes smaller parts. So where all are right
    and nothing went through the CPU, but 1 took more parts than 0, both run again in the other order, four turns at most, and the row
    fails if 1 took more in every turn. Anything else that differs fails at once. Without nvCOMP every chunk is decompressed on the CPU,
    with 1 as with 0; and with CPPZARR_GPU_STRICT=1 the first read, with room, must be refused: the error that names both, nothing written
    into the output and no GPU memory kept."""
    if not sys.platform.startswith('linux') or not libs:
        print('reads with nothing to borrow  skipped (not Linux, or neither PyTorch nor CuPy)')
        return True
    a = ((np.arange(256 ** 3, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape((256,) * 3)
    path = os.path.join(tmp, 'gpu_in_vain.zarr')
    cppzarr.write_zarr(path, a, chunks=[64] * 3, cname='zstd', clevel=1, order='C')
    code = r"""
import ctypes, json, os, re, sys, tempfile
import numpy as np, cppzarr
from cppzarr import cppzarrwrappers as wr
lib, path, level, batch = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == 'batch'
want = ((np.arange(256 ** 3, dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape((256,) * 3)
if lib == 'torch':
    import torch
    new = lambda s: torch.empty(s, dtype=torch.uint16, device='cuda:0')
    back = lambda x: x.cpu().numpy()
    empty = torch.cuda.empty_cache
    free = lambda: torch.cuda.mem_get_info(0)[0]
else:
    import cupy
    new = lambda s: cupy.empty(s, cupy.uint16)
    back = cupy.asnumpy
    empty = cupy.get_default_memory_pool().free_all_blocks
    free = lambda: cupy.cuda.Device(0).mem_info[0]
outs = [new((128, 256, 256)), new((128, 256, 256))] if batch else [new((256,) * 3)]
def read():
    if batch:
        cppzarr.read_zarr_batch([(path, [0, 0, 0], [128, 256, 256], outs[0]), (path, [128, 0, 0], [256, 256, 256], outs[1])])
    else:
        cppzarr.read_zarr(path, out=outs[0])
# (nvCOMP started, and the library's kernels loaded, with room; then the device filled with memory that nobody can give back)
for x in outs:
    x[...] = 7
try:
    read()
except cppzarr.GpuError as e:
    if cppzarr.gpu_nvcomp_version()[0] is not None:
        raise
    after = free()
    cppzarr.gpu_release_buffers()
    print(json.dumps({'refused': str(e), 'kept': free() - after, 'written': any((back(x) != 7).any() for x in outs)}), flush=True)
    os._exit(0)
cppzarr.gpu_release_buffers()
empty()
cu, held = ctypes.CDLL('libcuda.so.1'), []
for step in [1 << k for k in range(36, 20, -1)]:
    while free() - step >= level << 20:
        p = ctypes.c_uint64()
        if cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(step)):
            break
        held.append(p.value)
res = {'free': free() >> 20, 'rows': []}
bound, calls = wr.pybind11_read_zarr_gpu, [0]
def counted(*a, **k):
    calls[0] += 1
    return bound(*a, **k)
wr.pybind11_read_zarr_gpu = counted
for i in range(8):
    for x in outs:
        x[...] = 0
    calls[0] = 0
    said, was = tempfile.TemporaryFile(), os.dup(2)
    os.dup2(said.fileno(), 2)
    got = None
    try:
        read()
    except Exception as e:
        # (the library's own words, without the figures and what the wrapper adds)
        got = re.sub(r'[\d.]+', 'N', re.split('; the Python wrapper ran|; if PyTorch or CuPy', f'{type(e).__name__}: {e}')[0])
    finally:
        os.dup2(was, 2)
        os.close(was)
    if got is None:
        got = 'right' if np.array_equal(np.concatenate([back(x) for x in outs]), want) else 'WRONG'
    said.seek(0)
    ways = re.findall(r'chunks \((\d+) decoded on the host\).*? in (\d+) parts', said.read().decode(errors='replace'))
    res['rows'].append([got, ways[-1] if ways else None, calls[0]])
for p in held:
    cu.cuMemFree_v2(ctypes.c_uint64(p))
print(json.dumps(res), flush=True)
os._exit(0)
"""
    env = {k: v for k, v in os.environ.items() if k != 'CPPZARR_GPU_STRICT'}
    env['CPPZARR_GPU_PROFILE'] = '1'

    def child(lib, level, how, **more):
        c = subprocess.run([sys.executable, '-c', code, lib, path, str(level), how], env=dict(env, **more), capture_output=True, text=True,
                           timeout=300)
        try:
            return json.loads(c.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {'free': None, 'rows': [['the child failed: ' + c.stderr[-300:], None, 0]] * 8}

    good, gpu, nvcomp = True, 0, cppzarr.gpu_nvcomp_version()[0] is not None
    # (the chunks decompressed on the CPU where nothing is short: none, or without nvCOMP all 64)
    host = '0' if nvcomp else '64'
    for lib, how, levels in [(m, 'one', (76, 100, 124, 140)) for m in ('torch', 'cupy')] + [('torch', 'batch', (76, 124))]:
        if lib not in libs:
            continue
        if not nvcomp:
            for lend in '10':
                got = child(lib, levels[0], how, CPPZARR_GPU_LEND=lend, CPPZARR_GPU_STRICT='1')
                ok = 'CPPZARR_GPU_STRICT is set' in got.get('refused', '') and 'nvCOMP is not available' in got['refused'] and abs(got['kept']) <= 64 << 10 and not got['written']
                good = good and ok
                print(f"  {lib} {how} strict without nvCOMP, CPPZARR_GPU_LEND={lend}: {'refused, nothing written, ' + str(got['kept']) + ' bytes kept  OK' if ok else f'{got}  FAIL'}")
        for strict in ({}, {'CPPZARR_GPU_STRICT': '1'}) if nvcomp else ({},):
            for level in levels:
                for turn in range(4):
                    order = ('1', '0') if turn % 2 == 0 else ('0', '1')
                    got = {lend: child(lib, level, how, CPPZARR_GPU_LEND=lend, **strict) for lend in order}
                    one, off = got['1'], got['0']
                    rows, plain = one['rows'], off['rows']
                    ok = (off['free'] is not None and 'WRONG' not in str(rows + plain) and rows[0][0] == plain[0][0] and
                          all(x[0] == plain[-1][0] for x in rows[2:]) and
                          (rows[-1][0] != 'right' or sum(x[2] == 1 for x in rows[2:]) >= 3))
                    more = False
                    if ok and any(x[:2] != plain[-1][:2] for x in rows[2:]):
                        # (only the number of parts may differ, all right and on the GPU)
                        ok = all(x[0] == 'right' and x[1] and x[1][0] == host for x in rows + plain)
                        more = ok and any(int(x[1][1]) > int(plain[-1][1][1]) for x in rows[2:])
                    print(f"  {lib} {how}{' strict' if strict else ''} at {level} MiB (free {one['free']}, {off['free']}), turn {turn + 1}, "
                          f"{order[0]} first: 1 {rows[0]} then {rows[-1]}, calls {[x[2] for x in rows]}; 0 {plain[-1]}  "
                          f"{'FAIL' if not ok or (more and turn == 3) else 'MORE PARTS WITH 1, both again' if more else 'OK'}")
                    if not more:
                        break
                gpu += plain[-1][0] == 'right' and plain[-1][1] is not None and plain[-1][1][0] == host
                good = good and ok and not more
    # (else no row shows anything)
    good = good and gpu > 0
    print(f"reads with nothing to borrow go the way of CPPZARR_GPU_LEND=0 ({gpu} rows on the GPU{'' if nvcomp else ', decompressed on the CPU: no nvCOMP'})  "
          f"{'OK' if good else 'FAIL'}")
    return good


def test_gpu_lend_cupy_unasked(tmp, libs):
    """A lent GPU read into CuPy memory with the device held by live CuPy arrays, below what one of the read's parts
    needs with nvCOMP's start beside it (Linux, nvCOMP, CuPy; each level a child process that never imports PyTorch, so
    that CuPy's pool alone lends, and nvCOMP has not started in its context): a 256 MiB zstd read (512^3 uint16, chunks
    128^3) at nvCOMP's start reserve (16 MiB and half a MiB a multiprocessor) plus 24 and plus 42 MiB free (80 and 98
    MiB on a TITAN V), 3 reads each. Each fails its first run with "Not enough GPU memory ... nvCOMP's start", and the
    wrapper runs it once more (_Lend.again). There it used to ask CuPy's pool for the read's whole need (304 MiB on a
    TITAN V), which the pool had to refuse (the device had less free and no block of that size had come back to it),
    after two collections of Python's garbage collector (22 to 40 ms a refusal on a TITAN V: 1.10 to 1.12 times as long
    as with CPPZARR_GPU_LEND=0), and the give-back for nvCOMP's start asked it for the device's whole memory. Now the
    pool is not asked: its free blocks are given back by its free_all_blocks(). The process's allocator is a MemoryPool
    of the test's own that counts its free_all_blocks() calls, and the wrapper's requests of CuPy's pool (_lend_alloc)
    are counted with whether they were given. Since C24 (the sibling library cpp-tiff's design) a pool that caches
    nothing on that GPU makes the wrapper say so to the library (GpuZarrScratch's nothingCached), which then does the
    call as one that lends nothing: so each level runs twice, the pool caching a freed 2 MiB block first ("cached") and
    caching nothing ("nothing"). Checked: cached, the first read: right; the run once more reached; no request of CuPy's
    pool refused; free_all_blocks() called at least once; its later reads (the pool emptied by then): right, no request
    refused. Nothing cached, each read: right, no run once more, CuPy's pool not asked, free_all_blocks() not called.
    (The collector's runs during each read are shown, not checked.) Without nvCOMP (no start to lack room for) or CuPy,
    skipped."""
    if not sys.platform.startswith('linux') or 'cupy' not in libs or cppzarr.gpu_nvcomp_version()[0] is None:
        why = 'not Linux' if not sys.platform.startswith('linux') else 'no CuPy' if 'cupy' not in libs else 'no nvCOMP'
        print(f'a lent read into CuPy memory short of nvCOMP\'s start: CuPy\'s pool not asked where it must refuse  skipped ({why})')
        return True
    shape = (512, 512, 512)
    path = os.path.join(tmp, 'gpu_lend_cupy_unasked.zarr')
    x = (np.arange(shape[0], dtype=np.uint32)[:, None, None] * 3 + np.arange(shape[1], dtype=np.uint32)[None, :, None] * 5 +
         np.arange(shape[2], dtype=np.uint32)[None, None, :] * 7)
    x = (x % 3000).astype(np.uint16) + np.random.default_rng(1).integers(0, 16, shape, dtype=np.uint8)
    cppzarr.write_zarr(path, x, chunks=[128] * 3, cname='zstd', clevel=1, order='C', num_threads=4)
    np.save(os.path.join(tmp, 'gpu_lend_cupy_unasked.npy'), x)
    del x
    code = r"""
import gc, json, os, sys
import numpy as np, cupy, cppzarr
from cppzarr import cppzarrwrappers as wr
path, ref, extra, n, cache = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5] == '1'
MiB = 1 << 20
class Pool(cupy.cuda.MemoryPool):
    frees = 0
    def free_all_blocks(self, stream=None):
        Pool.frees += 1
        return super().free_all_blocks(stream=stream)
pool = Pool()
cupy.cuda.set_allocator(pool.malloc)
asks = []
_alloc = wr._lend_alloc
def alloc(m, nb, device, stream, *grant):
    ok = False
    try:
        r = _alloc(m, nb, device, stream, *grant)
        ok = True
        return r
    finally:
        if m == 'cupy':
            asks.append((nb >> 20, ok))
wr._lend_alloc = alloc
agains = []
_again = wr._Lend.again
def again(self, needed, *a, **k):
    agains.append(int(needed) >> 20)
    return _again(self, needed, *a, **k)
wr._Lend.again = again
gcs = [0]
gc.callbacks.append(lambda phase, info: gcs.__setitem__(0, gcs[0] + (phase == 'start')))
want = np.load(ref)
dev = cupy.cuda.Device(0)
start = 16 + dev.attributes['MultiProcessorCount'] // 2
level = start + extra
out = cupy.empty(want.shape, cupy.uint16)
out.fill(0)
dev.synchronize()
# (live CuPy arrays, 1 GiB down to 2 MiB, until less than level + 2 MiB is free: the pool caches nothing)
held, step = [], 1 << 30
while step >= 2 * MiB:
    if dev.mem_info[0] < (level << 20) + step:
        step //= 2
        continue
    held.append(cupy.empty(step, cupy.uint8))
if cache:
    # (a block freed into the pool: it caches 2 MiB there, the device's free memory as it was)
    x = cupy.empty(2 * MiB, cupy.uint8)
    del x
dev.synchronize()
res = {'level': level, 'free': dev.mem_info[0] >> 20, 'cached': pool.free_bytes() >> 20, 'calls': []}
for i in range(n):
    a0, f0, g0, r0 = len(asks), Pool.frees, gcs[0], len(agains)
    try:
        cppzarr.read_zarr(path, out=out, num_threads=4)
        got = 'right' if np.array_equal(cupy.asnumpy(out), want) else 'WRONG'
    except Exception as e:
        got = f'{type(e).__name__}: {str(e)[:300]}'
    res['calls'].append({'got': got, 'asks': asks[a0:], 'frees': Pool.frees - f0, 'collections': gcs[0] - g0,
                         'again': agains[r0:]})
    out.fill(0)
    dev.synchronize()
res['gave back'] = sorted(str(k) for k in wr._lend_gave_back)
print(json.dumps(res), flush=True)
os._exit(0)
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_STRICT', 'CPPZARR_GPU_PROFILE')}
    env['CPPZARR_GPU_LEND'] = '1'
    good = True
    for extra in (24, 42):
        for cache in ('1', '0'):
            try:
                c = subprocess.run([sys.executable, '-c', code, path, os.path.join(tmp, 'gpu_lend_cupy_unasked.npy'), str(extra), '3', cache],
                                   env=env, capture_output=True, text=True, timeout=600)
                r = json.loads(c.stdout.strip().splitlines()[-1])
            except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
                print(f"  start + {extra} MiB: the child failed ({type(e).__name__}): {(c.stderr[-800:] if 'c' in dir() else '')}  FAIL")
                good = False
                continue
            for i, k in enumerate(r['calls']):
                refused = [a for a in k['asks'] if not a[1]]
                if cache == '1' and i == 0:
                    ok = k['got'] == 'right' and bool(k['again']) and not refused and k['frees'] >= 1 and r['cached'] >= 2
                elif cache == '1':
                    ok = k['got'] == 'right' and not refused
                else:
                    ok = k['got'] == 'right' and not k['again'] and not k['asks'] and k['frees'] == 0
                good = good and ok
                print(f"  {r['level']} MiB ({r['free']} MiB free, {'cached ' + str(r['cached']) + ' MiB' if cache == '1' else 'nothing cached'}) "
                      f"read {i}: {k['got'][:200]}; run once more for {k['again']} MiB; CuPy's pool asked {k['asks']} (refused {len(refused)}); "
                      f"free_all_blocks() {k['frees']}; collections {k['collections']}  {'OK' if ok else 'FAIL'}")
            print(f"  given back {r['gave back']}")
    print(f"a lent read into CuPy memory short of nvCOMP's start: CuPy's pool not asked where it must refuse  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_memory(tmp, libs):
    """GPU reads and writes with too little free GPU memory (a child process fills the GPU with PyTorch tensors, on a
    256 MiB array): a read with half of what it takes at ease, or less, works and gives the same values, in smaller
    parts, and so does one with next to none, decompressed on the CPU where the GPU has no room; with
    CPPZARR_GPU_STRICT=1, which keeps it from the CPU, one of 16 MiB chunks with next to none raises cppzarr.GpuError (work_may_still_run False) that
    says how much it needs and how much is free, and what gives memory back, and keeps no GPU memory. The other checks
    of reads are made strict (with nvCOMP), so that the CPU does not hide what the GPU could not: a read frees the library's own kept buffers (a
    write's) rather than fail; two reads at once with room for little more than one both work, and four with room
    for little more than one read's smallest parts take turns and all work; memory that PyTorch
    caches is named in the error, and the read works once it is emptied; a write with 0.6 of what it takes works and
    reads back the same, and so does one with next to none, through host memory, which with CPPZARR_GPU_STRICT=1 fails as
    a read does; neither keeps GPU memory; at the end gpu_release_buffers() gives back
    everything. Needs CuPy and PyTorch and a GPU with 12 GiB free; skipped, with a note, otherwise."""
    if 'cupy' not in libs or 'torch' not in libs:
        print("GPU reads and writes short of GPU memory  skipped (needs both CuPy and PyTorch with CUDA)")
        return True
    code = r"""
import json, os, shutil, sys, threading
import numpy as np, torch, cupy, cppzarr
tmp = sys.argv[1]
MiB = 1 << 20
SHAPE = (512, 512, 512)
KW = dict(chunks=[64, 64, 64], cname='zstd', clevel=1, order='C')
res = {}

def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]

if free() < 12 * 1024 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB of GPU memory free'}))
    sys.exit(0)

def fill_to(target):
    # PyTorch tensors that leave about target bytes of the device free (2 MiB steps)
    blocks, step = [], 2 * MiB
    n = (free() - target) // step * step
    while n >= step:
        try:
            blocks.append(torch.empty(int(n), dtype=torch.uint8, device='cuda'))
            break
        except torch.OutOfMemoryError:
            n = n // 2 // step * step
    while free() - target >= step:
        try:
            blocks.append(torch.empty(step, dtype=torch.uint8, device='cuda'))
        except torch.OutOfMemoryError:
            # (PyTorch takes small tensors from blocks of 20 MiB: with less than that free it has no room for one more)
            break
    return blocks

def unfill(blocks):
    blocks.clear()
    torch.cuda.empty_cache()

def reset():
    cppzarr.gpu_release_buffers()
    torch.cuda.empty_cache()
    cupy.get_default_memory_pool().free_all_blocks()

def host(t):
    return t.view(torch.int16).cpu().numpy().view(np.uint16)

def sized(e, what):
    # the error of a call the GPU lacks the memory for: sizes, what gives memory back, nothing left running
    m = str(e)
    return (m.startswith(f'GPU: Not enough GPU memory for this {what} (') and 'MiB more needed, ' in m and 'MiB free' in m and
            'torch.cuda.empty_cache()' in m and 'free_all_blocks()' in m and 'cuMemAlloc' not in m and
            'fewer regions' not in m and e.work_may_still_run is False)

x = np.arange(SHAPE[0], dtype=np.uint32)[:, None, None] * 3 + np.arange(SHAPE[1], dtype=np.uint32)[None, :, None] * 5 + \
    np.arange(SHAPE[2], dtype=np.uint32)[None, None, :] * 7
ref = (x % 3000).astype(np.uint16) + np.random.default_rng(1).integers(0, 16, SHAPE, dtype=np.uint8)
src = os.path.join(tmp, 'gpu_mem_src.zarr')
cppzarr.write_zarr(src, ref, **KW)
big = os.path.join(tmp, 'gpu_mem_big.zarr')
cppzarr.write_zarr(big, ref, **dict(KW, chunks=[128, 256, 256]))
out = torch.empty(SHAPE, dtype=torch.int16, device='cuda').view(torch.uint16)
data = torch.from_numpy(ref.view(np.int16)).cuda().view(torch.uint16)
# (the context, the kernels, nvCOMP and PyTorch's own kernels loaded before memory is counted)
small = torch.empty((64, 64, 64), dtype=torch.int16, device='cuda').view(torch.uint16)
cppzarr.read_zarr(src, [0, 0, 0], [64, 64, 64], out=small)
cppzarr.write_zarr(os.path.join(tmp, 'gpu_mem_w0.zarr'), small, **KW)
out.view(torch.int16).fill_(-1)
host(small)
reset()
f_start = free()

def read_ok(src=src):
    out.view(torch.int16).fill_(-1)
    cppzarr.read_zarr(src, out=out)
    return bool(np.array_equal(host(out), ref))

def write_ok(tag):
    p = os.path.join(tmp, f'gpu_mem_{tag}.zarr')
    shutil.rmtree(p, ignore_errors=True)
    try:
        cppzarr.write_zarr(p, data, **KW)
        return bool(np.array_equal(cppzarr.read_zarr(p), ref))
    finally:
        shutil.rmtree(p, ignore_errors=True)

# what a read and a write take at ease (their kept buffers, from none)
f = free()
good = read_ok()
need_r = f - free()
reset()
f = free()
good = write_ok('ease') and good
need_w = f - free()
reset()
res['at ease'] = [good and need_r > 16 * MiB and need_w > 16 * MiB, f'read {need_r >> 20} MiB, write {need_w >> 20} MiB']

# (without nvCOMP, whose own memory a part cannot do without, a call's smallest part can fit in next to nothing)
nvcomp = cppzarr.gpu_nvcomp_version()[0] is not None
# reads at levels of free memory: right values at every one, and strict (without nvCOMP a strict zstd read fails for want of
# that) right values, or the sized error and no memory kept; works from half of its need
strict = os.environ.get('CPPZARR_GPU_STRICT')
bad = []
for on, frac in [(on, frac) for on in ((False, True) if nvcomp else (False,)) for frac in (0.99, 0.75, 0.5, 0.3, 0.15, 0.05, 0)]:
    os.environ['CPPZARR_GPU_STRICT'] = '1' if on else '0'
    blocks = fill_to(int(need_r * frac) if frac else 4 * MiB)
    f = free()
    try:
        if not read_ok():
            bad.append(f'{frac}, strict {on}: wrong values')
    except cppzarr.GpuError as e:
        if not on or frac >= 0.5 or not sized(e, 'read'):
            bad.append(f'{frac}, strict {on}: {str(e)[:200]}')
        if f - free() > 2 * MiB:
            bad.append(f'{frac}, strict {on}: {(f - free()) >> 20} MiB kept after the failure')
    if not frac:
        # (chunks of 16 MiB, which 4 MiB cannot take one at a time: the read above, of 0.5 MiB ones, may find room for a few)
        cppzarr.gpu_release_buffers()
        f = free()
        try:
            if not read_ok(big):
                bad.append(f'16 MiB chunks, strict {on}: wrong values')
            if on:
                bad.append(f'a read of 16 MiB chunks with {f >> 20} MiB free worked with CPPZARR_GPU_STRICT=1')
        except cppzarr.GpuError as e:
            if not on or not sized(e, 'read'):
                bad.append(f'16 MiB chunks, strict {on}: {str(e)[:200]}')
            if f - free() > 2 * MiB:
                bad.append(f'16 MiB chunks, strict {on}: {(f - free()) >> 20} MiB kept after the failure')
    unfill(blocks)
    if not read_ok():
        bad.append(f'{frac}, strict {on}: the next read is wrong')
    reset()
res['reads short of memory'] = [not bad, str(bad)]
# (from here to the writes: still strict with nvCOMP)

# a read with a write's buffers kept and next to nothing free: the library frees them
f = free()
good = write_ok('kept')
kept = f - free()
blocks = fill_to(32 * MiB)
try:
    good = read_ok() and good
    why = 'wrong values'
except cppzarr.GpuError as e:
    good, why = False, str(e)[:200]
unfill(blocks)
reset()
res['kept buffers freed'] = [good or kept < need_r, why if kept >= need_r else f'left out: the write kept {kept >> 20} MiB']

# reads at once: two with room for little more than one at ease, and four with room for little more than one's
# smallest parts (the least free memory one read works with, found by halving, and 1.3 times that: they take turns)
def at_once(outs, level):
    blocks = fill_to(level)
    got = [None] * len(outs)
    bar = threading.Barrier(len(outs))

    def one(i, o):
        bar.wait()
        try:
            o.view(torch.int16).fill_(-1)
            cppzarr.read_zarr(src, out=o)
            got[i] = 'ok' if np.array_equal(host(o), ref) else 'wrong values'
        except Exception as e:
            got[i] = str(e)[:200]

    ths = [threading.Thread(target=one, args=(i, o), daemon=True) for i, o in enumerate(outs)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(180)
    if any(t.is_alive() for t in ths):
        res['reads at once'] = [False, f'hung with {level >> 20} MiB free: {got}']
        print(json.dumps(res))
        os._exit(0)
    unfill(blocks)
    reset()
    return got

more = [torch.empty_like(out) for _ in range(3)]
two = at_once([out, more[0]], int(need_r * 1.15))
lo, hi = 2 * MiB, need_r
while hi - lo > 8 * MiB:
    mid = (lo + hi) // 2 // (2 * MiB) * 2 * MiB
    blocks = fill_to(mid)
    try:
        fits = read_ok()
    except cppzarr.GpuError:
        fits = False
    unfill(blocks)
    reset()
    lo, hi = (lo, mid) if fits else (mid, hi)
four = at_once([out] + more, max(int(hi * 1.3), 8 * MiB))
res['reads at once'] = [two == ['ok'] * 2 and four == ['ok'] * 4, f'two: {two}; four with {int(hi * 1.3) >> 20} MiB free: {four}']
del more
reset()

# memory in PyTorch's cache: the error says what empties it, and the read works after that
# (as little free as the search above found too little for a read: a fixed level fails where a read's smallest part needs less)
big = torch.empty(int((free() - lo) // (2 * MiB) * 2 * MiB), dtype=torch.uint8, device='cuda')
del big
try:
    # (without nvCOMP the read's smallest part fits)
    good, why = read_ok() and not nvcomp, f'it worked with {lo >> 20} MiB free'
except cppzarr.GpuError as e:
    good, why = sized(e, 'read'), str(e)[:300]
torch.cuda.empty_cache()
good = read_ok() and good
reset()
# (and not strict it is right with the memory in the cache)
os.environ['CPPZARR_GPU_STRICT'] = '0'
big = torch.empty(int((free() - lo) // (2 * MiB) * 2 * MiB), dtype=torch.uint8, device='cuda')
del big
try:
    good = read_ok() and good
except cppzarr.GpuError as e:
    good, why = False, 'not strict: ' + str(e)[:300]
torch.cuda.empty_cache()
reset()
res['the caller\'s cache'] = [good, why]

# writes: with 0.6 of what one takes at ease it works on the GPU (strict, so that host memory does not hide that it did not);
# with next to nothing through host memory, and strict the sized error (nvCOMP has started: the shortage is of the write's
# own buffers); nothing kept. (Without nvCOMP a strict zstd write fails for want of that)
bad = []
for frac, on, fails in ((0.6, nvcomp, False), (0, False, False)) + (((0, True, True),) if nvcomp else ()):
    os.environ['CPPZARR_GPU_STRICT'] = '1' if on else '0'
    blocks = fill_to(int(need_w * frac) if frac else 4 * MiB)
    f = free()
    try:
        if not write_ok('short'):
            bad.append(f'{frac}: wrong values')
        elif fails:
            bad.append('a write with 4 MiB free worked with CPPZARR_GPU_STRICT=1')
    except cppzarr.GpuError as e:
        if not fails or not sized(e, 'write'):
            bad.append(f'{frac}: {str(e)[:200]}')
    if not frac and nvcomp and f - free() > 2 * MiB:
        bad.append(f'{frac}: {(f - free()) >> 20} MiB kept')
    unfill(blocks)
    reset()
os.environ.pop('CPPZARR_GPU_STRICT')
if strict is not None:
    os.environ['CPPZARR_GPU_STRICT'] = strict
if not write_ok('after'):
    bad.append('the write after is wrong')
res['writes short of memory'] = [not bad, str(bad)]

reset()
res['all given back'] = [abs(f_start - free()) <= 2 * MiB, f'{(f_start - free()) >> 20} MiB']
print(json.dumps(res))
"""
    # (the library's own kept buffers: the checks size what a call takes by them; lending is test_gpu_lending's)
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_TIMEOUT', 'CPPZARR_GPU_PART_MB', 'CPPZARR_GPU_PART_MAX_MB',
                                                             'CPPZARR_GPU_WRITE_PART_MB', 'PYTORCH_CUDA_ALLOC_CONF')}
    env['CPPZARR_GPU_LEND'] = '0'
    good = True
    try:
        child = subprocess.run([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=900)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        print(f'  the child failed ({type(e).__name__}): {getattr(e, "stderr", None) or (child.stderr[-800:] if "child" in dir() else "")}')
        print("GPU reads and writes short of GPU memory  FAIL")
        return False
    if 'skip' in r:
        print(f"GPU reads and writes short of GPU memory  skipped (needs 12 GiB of GPU memory free: {r['skip']})")
        return True
    want = ('at ease', 'reads short of memory', 'kept buffers freed', 'reads at once', "the caller's cache",
            'writes short of memory', 'all given back')
    for name in want:
        if name not in r or not r[name][0]:
            good = False
            print(f'  {name}: {r.get(name, "not run")}')
    notes = '; '.join(f'{k}: {v[1]}' for k, v in r.items() if k in ('at ease',) or 'left out' in str(v[1]))
    print(f"GPU reads and writes short of GPU memory ({notes})  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_lending(tmp, libs):
    """GPU reads and writes of PyTorch and CuPy memory borrow their GPU buffers from that library's allocator (a child
    process, CPPZARR_GPU_LEND=1): after reads of 128 MiB the caller gets all that was free before them but 64 MiB
    (PyTorch, then CuPy), and reads after it are right; a read with PyTorch's cache holding all but about 16 MiB of
    the device works, as a first read of its kind and with its kind seen; a tensor freed with work queued on stream s
    that writes it, then a read on s at once, 20 times: the values right (the block, often that tensor's memory, is
    used after that work); a read whose block must be allocated while another thread holds a torch.cuda.graph capture
    open: the capture stays valid and replays right; reads whose size jumps up (33 to 63 MiB, one size class) are
    right, the jump lent too little once and the next lent enough, and the block lent comes back down within 16
    calls; reads on the per-thread default stream (handle 2) in two threads, each right after a temporary written for
    50 ms on that thread's stream was freed: 20 of 20 right, PyTorch and CuPy lending; the same on a CuPy stream given
    to reads into a tensor: 20 of 20; a capture begun on a read's stream while it waits in line: the read raises the
    wrapper's capture error (as without the wait), takes no block, and the capture replays right; a read given a stream
    that another thread captures: GpuError, no block from that capture's pool, the capture replays right; reads the
    binding refuses (an out of the wrong shape): nothing kept, the block given back. Without nvCOMP, where these reads need less than the
    64 MiB from which calls are lent, every call is lent.
    Needs CuPy and PyTorch and a GPU with 4 GiB free; skipped, with a note, otherwise."""
    if 'cupy' not in libs or 'torch' not in libs:
        print("GPU reads and writes lent GPU memory  skipped (needs both CuPy and PyTorch with CUDA)")
        return True
    code = r"""
import json, os, sys, threading, time
import numpy as np, torch, cupy, cppzarr
from cppzarr import cppzarrwrappers as wr
tmp = sys.argv[1]
MiB = 1 << 20
res = {}

def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]

if free() < 4 * 1024 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB free'}))
    sys.exit(0)
# (without nvCOMP these reads need less than the 64 MiB from which calls are lent: every call lent, to test lending)
nv, _ = cppzarr.gpu_nvcomp_version()
if nv is None:
    wr._LEND_MIN = 0
# (the blocks lent: (bytes asked, pointer or 0) of each take)
taken = []
_take = wr._Lend.take
def take(self, n):
    r = _take(self, n)
    taken.append((n, self.ptr if r else 0))
    return r
wr._Lend.take = take
rng = np.random.default_rng(5)
SHAPE = (256, 256, 1024)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE) + rng.integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(tmp, 'lend_a.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 64, 64], cname='zstd', clevel=1)
xh = x[:, :, :512]

def tout(shape):
    return torch.empty(shape[::-1], dtype=torch.uint16, device='cuda').permute(*range(len(shape) - 1, -1, -1))

def back(o):
    return o.cpu().numpy() if isinstance(o, torch.Tensor) else cupy.asnumpy(o)

def reset():
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cupy.get_default_memory_pool().free_all_blocks()
    cppzarr.gpu_release_buffers()

# A: after reads of 128 MiB, the caller asks for all that was free before them, but 64 MiB
for lib in ('torch', 'cupy'):
    out = tout(SHAPE) if lib == 'torch' else cupy.empty(SHAPE, dtype=np.uint16, order='F')
    # (all that was free before the reads, but 64 MiB: what the caller could have had without them)
    f0 = free()
    for _ in range(2):
        cppzarr.read_zarr(p, out=out)
    n = (f0 - 64 * MiB) // (2 * MiB) * (2 * MiB)
    try:
        big = torch.empty(n, dtype=torch.uint8, device='cuda') if lib == 'torch' else cupy.empty(n, dtype=np.uint8)
        got, why = True, f'{n >> 20} MiB'
        del big
    except (torch.OutOfMemoryError, cupy.cuda.memory.OutOfMemoryError) as e:
        got, why = False, f'{n >> 20} MiB: {type(e).__name__}: {str(e)[:160]}'
    cppzarr.read_zarr(p, out=out)
    right = np.array_equal(back(out), x)
    res[f'A {lib}'] = [got and right, why + ('' if right else '; the read after it wrong')]
    del out
    reset()

# 8: PyTorch's cache holds all but about 16 MiB of the device; a read into a tensor, first of its kind, then again
out = tout(xh.shape)
def fill_cache():
    blocks, step = [], 1024 * MiB
    while step:
        if free() < 16 * MiB + step:
            step = step // 2 if step > 32 * MiB else 22 * MiB if step > 22 * MiB else 0
            continue
        blocks.append(torch.empty(step, dtype=torch.uint8, device='cuda'))
    left = free()
    del blocks
    return left
for how in ('first of its kind', 'kind seen'):
    left = fill_cache()
    try:
        cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
        good, why = np.array_equal(back(out), xh), f'{left >> 20} MiB free beside {torch.cuda.memory_reserved() >> 20} MiB cached'
    except cppzarr.GpuError as e:
        good, why = False, str(e)[:300]
    res[f'8 {how}'] = [good, why]
    torch.cuda.empty_cache()
reset()

# 9: a tensor freed with 0.3 s of work queued on s and more that writes it, then a read on s at once
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    out = tout(xh.shape)
cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=s)
cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=s)
s.synchronize()
hint = max(v[1] for k, v in wr._lend_hints.items() if k[0] == 'r' and k[1] == 'torch' and k[3] == xh.nbytes.bit_length())
cycles = int(0.3 * cupy.cuda.runtime.getDeviceProperties(torch.cuda.current_device())['clockRate'] * 1e3)
wrong, same = 0, 0
for i in range(20):
    with torch.cuda.stream(s):
        out.zero_()
        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
        torch.cuda._sleep(cycles)
        for k in range(40):
            t.fill_(k + 1)
        ptr = t.data_ptr()
        del t
    taken.clear()
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=s)
    s.synchronize()
    same += bool(taken) and taken[-1][1] == ptr
    wrong += not np.array_equal(back(out), xh)
res['9 stream'] = [wrong == 0 and same > 0, f'{20 - wrong} of 20 right; the block was the freed tensor\'s memory {same} times']
del out
reset()

# 10: a block allocated while another thread holds a torch.cuda.graph capture open
out = tout(xh.shape)
cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
torch.cuda.synchronize()
torch.cuda.empty_cache()
started, done, cap = threading.Event(), threading.Event(), {}
def capture():
    try:
        g = torch.cuda.CUDAGraph()
        a = torch.ones(1 << 20, device='cuda')
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            b = a * 2
            started.set()
            done.wait(60)
            c = b + 1
        a.fill_(2)
        g.replay()
        torch.cuda.synchronize()
        cap['ok'] = bool((c == 5).all())
    except Exception as e:
        cap['err'] = f'{type(e).__name__}: {str(e)[:200]}'
        started.set()
th = threading.Thread(target=capture)
th.start()
started.wait(60)
taken.clear()
# (nothing that waits for the device until the capture has ended: it would invalidate the capture)
try:
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
    rd = True
except Exception as e:
    rd = f'{type(e).__name__}: {str(e)[:200]}'
done.set()
th.join(120)
if rd is True:
    torch.cuda.synchronize()
    rd = np.array_equal(back(out), xh)
res['10 capture'] = [rd is True and cap.get('ok') is True and bool(taken) and taken[0][1] != 0,
                     f'read {rd}; capture {cap}; block {taken[:1]}']
del out
reset()

# 14: the size jumps up (33 to 63 MiB, one size class: a read of one part to one of two), then down
xl, xb = x[:, :, :264], x[:, :, :504]
out, outb = tout(xl.shape), tout(xb.shape)
def timed(o, want):
    taken.clear()
    t0 = time.perf_counter()
    cppzarr.read_zarr(p, [0, 0, 0], list(want.shape), out=o)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, np.array_equal(back(o), want), taken[0][0] if taken else 0
for _ in range(3):
    timed(out, xl)
low = [timed(out, xl) for _ in range(3)]
jump = timed(outb, xb)
high = [timed(outb, xb) for _ in range(3)]
key = [k for k in wr._lend_hints if k[0] == 'r' and k[1] == 'torch' and k[3] == xl.nbytes.bit_length()][0]
need_hi = wr._lend_hints[key][1]
down = [timed(out, xl) for _ in range(20)]
right = all(r[1] for r in low + [jump] + high + down)
back_at = next((i + 1 for i, r in enumerate(down) if r[2] == low[-1][2]), None)
# (without nvCOMP both sizes need the same, two parts of the 32 MB staged at the least: nothing jumps, and the block stays)
grew = need_hi > low[-1][2]
res['14 jump'] = [right and xb.nbytes.bit_length() == xl.nbytes.bit_length() and
                  ((jump[2] < high[0][2] and high[0][2] >= need_hi and back_at is not None and back_at <= 16) or
                   (not grew and all(r[2] == low[-1][2] for r in high + down))),
                  f'lent {low[-1][2] >> 20} MiB, the jump lent {jump[2] >> 20} MiB in {1e3 * jump[0]:.1f} ms against '
                  f'{1e3 * min(r[0] for r in high):.1f} ms after it, lent {high[0][2] >> 20} MiB (it needed {need_hi >> 20}); back to '
                  f'{low[-1][2] >> 20} MiB at call {back_at}; values {"right" if right else "WRONG"}' +
                  ('' if grew else ' (the need did not grow: no jump)')]
del out, outb
reset()

# 15: the per-thread default stream (handle 2, a different stream in each thread): two threads, each 10 times fills a
# temporary for about 50 ms on its own per-thread default stream, frees it, and reads at once on handle 2, PyTorch's and
# then CuPy's allocator lending; and 16: a stream of another library (a CuPy stream's handle, given to reads into a
# tensor), the same, one thread
spin = cupy.RawModule(code=r'''extern "C" __global__ void spin(unsigned long long ns, unsigned char* p, unsigned long long n){
    unsigned long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); unsigned long long t = t0;
    while(t - t0 < ns) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    for(unsigned long long i = threadIdx.x; i < n; i += blockDim.x) p[i] = 0x5a; }''').get_function('spin')
def slow_fill(ptr, n, h):
    # (about 50 ms of a kernel on stream handle h that then writes all of [ptr, ptr + n))
    spin((1,), (256,), (np.uint64(50_000_000), np.uint64(ptr), np.uint64(n)), stream=cupy.cuda.ExternalStream(h))
for lib in ('torch', 'cupy'):
    outs = [tout(xh.shape) if lib == 'torch' else cupy.empty(xh.shape, dtype=np.uint16, order='F') for _ in range(2)]
    for o in outs:
        cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=o, stream=2)
        cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=o, stream=2)
    torch.cuda.synchronize()
    hint = max(v[1] for k, v in wr._lend_hints.items() if k[0] == 'r' and k[1] == lib and k[3] == xh.nbytes.bit_length())
    counts = {'wrong': 0, 'calls': 0, 'errors': []}
    def ptds(o):
        for i in range(10):
            try:
                if lib == 'torch':
                    with torch.cuda.stream(torch.cuda.ExternalStream(2)):
                        o.zero_()
                        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
                        slow_fill(t.data_ptr(), hint, 2)
                        del t
                else:
                    with cupy.cuda.Stream.ptds:
                        o.fill(0)
                        t = cupy.empty(hint, dtype=np.uint8)
                        slow_fill(t.data.ptr, hint, 2)
                        del t
                cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=o, stream=2)
                cupy.cuda.Stream.ptds.synchronize()
                good = np.array_equal(back(o), xh)
            except Exception as e:
                good = False
                counts['errors'].append(f'{type(e).__name__}: {str(e)[:120]}')
            counts['calls'] += 1
            counts['wrong'] += not good
    th = [threading.Thread(target=ptds, args=(o,)) for o in outs]
    [t.start() for t in th]; [t.join(300) for t in th]
    res[f'15 handle 2, {lib}'] = [counts['calls'] == 20 and counts['wrong'] == 0,
                                  f"{counts['calls'] - counts['wrong']} of {counts['calls']} right {counts['errors'][:2]}"]
    del outs
    reset()
cs = cupy.cuda.Stream(non_blocking=True)
out = tout(xh.shape)
for _ in range(2):
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=cs.ptr)
cs.synchronize()
hint = max(v[1] for k, v in wr._lend_hints.items() if k[0] == 'r' and k[1] == 'torch' and k[3] == xh.nbytes.bit_length())
wrong, same = 0, 0
for i in range(20):
    with torch.cuda.stream(torch.cuda.ExternalStream(cs.ptr)):
        out.zero_()
        t = torch.empty(hint, dtype=torch.uint8, device='cuda')
        slow_fill(t.data_ptr(), hint, cs.ptr)
        ptr = t.data_ptr()
        del t
    taken.clear()
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=cs.ptr)
    cs.synchronize()
    same += bool(taken) and taken[-1][1] == ptr
    wrong += not np.array_equal(back(out), xh)
res['16 a CuPy stream given to reads into a tensor'] = [wrong == 0 and same > 0, f'{20 - wrong} of 20 right; the block was the freed '
                                                         f'tensor\'s memory {same} times']
del out
reset()

# 17: a capture begun on the call's stream while it waits in line: the read raises the GpuError it would have raised
# without the wait, takes no block, and the capture stays valid and replays right. (The line held by a stand-in call at its
# head, let go once the capture has begun)
out = tout(xh.shape)
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(2):
        cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
s.synchronize()
turn = wr._lend_turn(torch.cuda.current_device())
class Holder:
    done, expires, owner = False, None, wr._lend_me()
holder = Holder()
turn.queue.append(holder)
got, cap = {}, {}
def reader():
    taken.clear()
    try:
        with torch.cuda.stream(s):
            cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
        got['r'] = 'read'
    except cppzarr.GpuError as e:
        got['r'] = str(e)
    got['taken'] = list(taken)
th = threading.Thread(target=reader)
th.start()
time.sleep(0.3)
g = torch.cuda.CUDAGraph()
a = torch.ones(1 << 20, device='cuda')
torch.cuda.synchronize()
lined = len(turn.queue)
try:
    with torch.cuda.graph(g, stream=s, capture_error_mode='relaxed'):
        b = a * 2
        turn.queue.remove(holder)
        turn.wake()
        th.join(60)
        c = b + 1
    a.fill_(2)
    g.replay()
    torch.cuda.synchronize()
    cap['ok'] = bool((c == 5).all())
except Exception as e:
    cap['err'] = f'{type(e).__name__}: {str(e)[:200]}'
    th.join(60)
res['17 a capture begun during a wait in line'] = [lined == 2 and "the current stream of out's library (torch)" in got.get('r', '') and
                                                   'being captured' in got.get('r', '') and not got.get('taken') and
                                                   cap.get('ok') is True, f"lined up {lined}; the read: {got.get('r', '')[:160]}; "
                                                   f"blocks {got.get('taken')}; capture {cap}"]
del out
reset()

# 18: a read given stream=S while another thread captures S (relaxed): GpuError, no block from the capture's private pool
# (no segment of 64 MiB or more in a pool other than the ordinary one), and the capture replays right
out = tout(xh.shape)
S = torch.cuda.Stream()
for _ in range(2):
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=S)
S.synchronize()
torch.cuda.empty_cache()
started, done, cap, got = threading.Event(), threading.Event(), {}, {}
def capture_s():
    try:
        g = torch.cuda.CUDAGraph()
        a = torch.ones(1 << 20, device='cuda')
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=S, capture_error_mode='relaxed'):
            b = a * 2
            started.set()
            done.wait(60)
            c = b + 1
        a.fill_(2)
        g.replay()
        torch.cuda.synchronize()
        cap['ok'] = bool((c == 5).all())
    except Exception as e:
        cap['err'] = f'{type(e).__name__}: {str(e)[:200]}'
        started.set()
th = threading.Thread(target=capture_s)
th.start()
started.wait(60)
taken.clear()
try:
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out, stream=S)
    got['r'] = 'read'
except Exception as e:
    got['r'] = f'{type(e).__name__}: {str(e)[:160]}'
graph_pool = [(str(sg.get('segment_pool_id')), sg['total_size'] >> 20) for sg in torch.cuda.memory_snapshot()
              if tuple(sg.get('segment_pool_id') or (0, 0)) != (0, 0) and sg['total_size'] >= 64 * MiB]
done.set()
th.join(120)
res['18 a read given a stream another thread captures'] = [got['r'].startswith('GpuError') and 'being captured' in got['r'] and
                                                         not any(ok for _, ok in taken) and not graph_pool and cap.get('ok') is True,
                                                         f"the read: {got['r'][:120]}; blocks {taken}; big segments in a graph's pool "
                                                         f"{graph_pool}; capture {cap}"]
del out
reset()

# 19: a read the binding refuses (an out of the wrong shape) after warm lent reads: nothing kept, the block given back
out, bad = tout(xh.shape), tout((64, 64, 64))
for _ in range(2):
    cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=out)
torch.cuda.synchronize()
k0, a0 = len(wr._kept_after_lost_work), torch.cuda.memory_allocated()
errs = []
for _ in range(3):
    try:
        cppzarr.read_zarr(p, [0, 0, 0], list(xh.shape), out=bad)
    except Exception as e:
        errs.append(f'{type(e).__name__}: {str(e)[:80]}')
kept, held = len(wr._kept_after_lost_work) - k0, (torch.cuda.memory_allocated() - a0) >> 20
res['19 reads the binding refuses'] = [len(errs) == 3 and kept == 0 and held == 0, f'{errs[:1]}; {kept} kept, {held} MiB still allocated']
del out, bad
reset()
print(json.dumps(res))
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_TIMEOUT', 'CPPZARR_GPU_PART_MB', 'CPPZARR_GPU_PART_MAX_MB',
                                                             'CPPZARR_GPU_WRITE_PART_MB', 'PYTORCH_CUDA_ALLOC_CONF')}
    env['CPPZARR_GPU_LEND'] = '1'
    try:
        child = subprocess.run([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=900)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        print(f'  the child failed ({type(e).__name__}): {getattr(e, "stderr", None) or (child.stderr[-1500:] if "child" in dir() else "")}')
        print("GPU reads and writes lent GPU memory  FAIL")
        return False
    if 'skip' in r:
        print(f"GPU reads and writes lent GPU memory  skipped (needs 4 GiB of GPU memory free: {r['skip']})")
        return True
    good = True
    for name in ('A torch', 'A cupy', '8 first of its kind', '8 kind seen', '9 stream', '10 capture', '14 jump', '15 handle 2, torch',
                 '15 handle 2, cupy', '16 a CuPy stream given to reads into a tensor', '17 a capture begun during a wait in line',
                 '18 a read given a stream another thread captures', '19 reads the binding refuses'):
        ok = name in r and r[name][0]
        good = good and ok
        print(f'  {name}: {"OK" if ok else "FAIL"} {r.get(name, ["", "not run"])[1]}')
    print(f"GPU reads and writes lent GPU memory  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_lend_off(tmp, libs):
    """GPU calls with CPPZARR_GPU_LEND unset, the default, on the GPU (a child process): (enough) reads of 2,
    32 and 128 MiB, batches and writes, PyTorch and CuPy, one at a time and from 4 threads: right, and the wrapper asks no
    allocator for anything; (short) a 128 MiB read of 16 MiB chunks and a 32 MiB write with 4 MiB free, where PyTorch or CuPy's pool holds
    1.5 GiB idle: the read borrows one block of it, and is right; the write, and with CPPZARR_GPU_LEND=0 (another child) both,
    get the library's sized error, ending with CPPZARR_GPU_LEND=1 in the fixed words, no allocator asked; and the read of 0.5 MiB chunks is right in either child, with
    CPPZARR_GPU_LEND=0 without asking (with nvCOMP);
    (steps) 3 threads read as the main thread runs training steps of varying batch sizes on the
    same GPU: no step fails, nothing asked, the values right; (2 GiB cached and 220 MiB free) steps that take PyTorch's cached
    2 GiB back beside 4 reading threads: none refused, by PyTorch's allocator or at a launch of the step's own kernels, and as
    the control with CPPZARR_GPU_LEND=1 at least half are (with nvCOMP; without it the number is only told). And with CPPZARR_GPU_LEND=1 (another child): (writes) a write
    short of memory, lent a block, leaves the same files, byte for byte, and no others, as one with memory enough: v2 and
    v3, zstd and lz4, sharded or not, uuid=True and False, whole arrays and regions that cut existing chunks. Without
    nvCOMP a call may do with 4 MiB: that it was short is then not required. Needs PyTorch and CuPy and a GPU with 6 GiB
    free; skipped, with a note, otherwise."""
    if 'cupy' not in libs or 'torch' not in libs:
        print("GPU calls with CPPZARR_GPU_LEND not set and 0, and lent writes' files  skipped (needs both CuPy and PyTorch with CUDA)")
        return True
    code = r"""
import json, os, shutil, sys, threading, time
import numpy as np, torch, cupy, cppzarr
from cppzarr import cppzarrwrappers as wr
tmp = os.path.join(sys.argv[1], 'lend_off_' + sys.argv[2]); os.makedirs(tmp, exist_ok=True)
MiB = 1 << 20
def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]
if free() < 6144 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB free'})); sys.exit(0)
nv = cppzarr.gpu_nvcomp_version()[0] is not None
# (every request the wrapper makes of an allocator, the blocks out, and the caches it empties)
asks, emptied, lock, out = [], [], threading.Lock(), {'n': 0, 'most': 0}
_alloc, _free, _all, _empty = wr._lend_alloc, wr._lend_free, wr._lend_cupy_free_all, torch.cuda.empty_cache
def alloc(m, n, device, stream, *grant):
    with lock: asks.append(n >> 20)
    r = _alloc(m, n, device, stream, *grant)
    with lock: out['n'] += 1; out['most'] = max(out['most'], out['n'])
    return r
def free_(m, held):
    with lock: out['n'] -= 1
    return _free(m, held)
def free_all(device): emptied.append('cupy'); return _all(device)
def empty_cache(*a): emptied.append('torch'); return _empty(*a)
wr._lend_alloc, wr._lend_free, wr._lend_cupy_free_all, torch.cuda.empty_cache = alloc, free_, free_all, empty_cache
# (what each read of the library was told to borrow: 36 an idle block)
lends, library = [], wr.pybind11_read_zarr_gpu
def noting(reqs, order, threads, handle, lend, *rest):
    lends.append(lend)
    return library(reqs, order, threads, handle, lend, *rest)
wr.pybind11_read_zarr_gpu = noting
def clear(): asks.clear(); emptied.clear(); lends.clear(); out['most'] = out['n']
def raw_fill(leave):
    blocks, step = [], 1 << 30
    while step >= 2 * MiB:
        if free() < leave + step: step //= 2; continue
        # (a driver may refuse a block that the memory it counts as free would hold, and give a smaller one)
        try: blocks.append(cupy.cuda.runtime.malloc(step))
        except cupy.cuda.runtime.CUDARuntimeError: step //= 2
    return blocks
def raw_free(blocks):
    for b in blocks: cupy.cuda.runtime.free(b)
def drop():
    torch.cuda.synchronize(); _empty(); cupy.get_default_memory_pool().free_all_blocks(); cppzarr.gpu_release_buffers()
def cached(mib):
    t = torch.empty(mib * MiB, dtype=torch.uint8, device='cuda'); del t
def pooled(mib):
    t = cupy.empty(mib * MiB, dtype=np.uint8); del t
SHAPE = (256, 512, 512)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE)
x += np.random.default_rng(7).integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(tmp, 'r.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 64, 64], order='C', cname='zstd', clevel=1)
E = cupy.empty; T = lambda s, dtype=None: torch.empty(s, dtype=torch.uint16, device='cuda')
BOX = {2: (16, 256, 256), 32: (64, 512, 512), 128: SHAPE}
# (chunks of 16 MiB each, which 4 MiB of GPU memory cannot take one at a time)
big = os.path.join(tmp, 'big.zarr')
cppzarr.write_zarr(big, x, chunks=[128, 256, 256], order='C', cname='zstd', clevel=1)
def host(o): return o.get() if isinstance(o, cupy.ndarray) else o.cpu().numpy()
def rd(o, z=0, p=p):
    s = tuple(o.shape); cppzarr.read_zarr(p, [z, 0, 0], [z + s[0], s[1], s[2]], out=o, num_threads=4)
def right(o, z=0): s = tuple(o.shape); return np.array_equal(host(o), x[z:z + s[0], :s[1], :s[2]])
res = {}
def case(name, f):
    try: ok, got = f()
    except Exception:
        import traceback
        ok, got = False, traceback.format_exc()[-700:]
    res[name] = [bool(ok), str(got)[:900]]
def enough():
    bad = []; clear()
    for mk in (T, E):
        for mib, s in BOX.items():
            o = mk(s, dtype=np.uint16)
            for i in range(4):
                rd(o)
                if not right(o): bad.append(('read', mib, i))
        os_ = [mk((32, 512, 512), dtype=np.uint16) for _ in range(4)]
        for i in range(3):
            cppzarr.read_zarr_batch([(p, [32 * k, 0, 0], [32 * k + 32, 512, 512], o) for k, o in enumerate(os_)], num_threads=4)
            if not all(right(o, 32 * k) for k, o in enumerate(os_)): bad.append(('batch', i))
        g = torch.from_numpy(x[:64]).to('cuda') if mk is T else cupy.asarray(x[:64])
        for i in range(3):
            cppzarr.write_zarr(os.path.join(tmp, 'e.zarr'), g, chunks=[64, 64, 64], cname='zstd', num_threads=4)
        if not np.array_equal(cppzarr.read_zarr(os.path.join(tmp, 'e.zarr')), x[:64]): bad.append('write')
    os_ = [T(BOX[32]) for _ in range(4)]
    def run(k):
        try:
            for i in range(6):
                rd(os_[k], 64 * k)
                if not right(os_[k], 64 * k): bad.append(('thread', k, i))
        except Exception as e: bad.append(('thread', k, str(e)[:200]))
    th = [threading.Thread(target=run, args=(k,)) for k in range(4)]; [t.start() for t in th]; [t.join() for t in th]
    return not bad and not asks and not emptied, dict(requests=len(asks), emptied=len(emptied), bad=bad[:4])
if sys.argv[2] == 'off': case('enough', enough)
def error():
    import re
    ADVICE = ("; if PyTorch or CuPy holds memory idle on this GPU, CPPZARR_GPU_LEND=1, set before the process's first GPU read or write, "
              "lets the library borrow it. Set it only if the program allocates no GPU memory while reads or writes run and leaves some "
              "free: see README.md")
    bad, seen = [], []
    # (strict: a write would go through host memory instead)
    was = os.environ.get('CPPZARR_GPU_STRICT')
    if nv: os.environ['CPPZARR_GPU_STRICT'] = '1'
    for lib, mk in (('PyTorch', T), ("CuPy's pool", E)):
        o = mk(BOX[128], dtype=np.uint16); rd(o, p=big); g = mk(BOX[32], dtype=np.uint16); g[...] = 3
        def wr_(): cppzarr.write_zarr(os.path.join(tmp, 'x.zarr'), g, chunks=[64, 64, 64], cname='zstd', num_threads=4)
        wr_()
        for op, call in (('read', lambda: rd(o, p=big)), ('write', wr_)):
            drop()
            if lib == 'PyTorch': cached(1536)
            else: pooled(1536)
            if op == 'read': o[...] = 0
            blocks = raw_fill(4 * MiB); clear(); e = ''
            try: call()
            except cppzarr.GpuError as x_: e = str(x_)
            finally: raw_free(blocks)
            if op == 'read' and sys.argv[2] == 'off' and nv:
                # (the variable not set: it borrows what lies idle, once, during the one run in the library)
                seen.append(f'{lib}: borrowed {asks} MiB')
                if e or lends != [-1] or len(asks) != 1 or emptied or not right(o): bad.append((lib, op, e[:200], lends[:], asks[:], len(emptied)))
                continue
            if op == 'read' and sys.argv[2] == '0' and set(lends) != {-1}: bad.append((lib, 'asked for more than its own buffers', lends[:]))
            seen.append(e[-430:] if op == 'read' else e[:60])
            if not e:
                if nv: bad.append((lib, op, 'worked'))
                continue
            if not re.match(r'GPU: Not enough GPU memory for this \w+ \(\d+ MiB more needed', e) or asks or emptied: bad.append((lib, op, e[:200], len(asks)))
            elif not e.endswith(ADVICE) or e.count('CPPZARR_GPU_LEND') != 1: bad.append((lib, op, 'not named', e[-300:]))
        # (and of small chunks, which the read can take a few at a time: right with CPPZARR_GPU_LEND=0 too, nobody asked; not set, it may borrow
        # where that is told to be faster, once at most. 6 MiB: a chunk of 512 KiB with the 2 MiB of room beside what zstd decodes takes two pages of 2 MiB, and the
        # small buffers, nvCOMP's among them, may take one more)
        if nv:
            drop(); cached(1536) if lib == 'PyTorch' else pooled(1536); o[...] = 0; blocks = raw_fill(6 * MiB); left = f'{lib}: {free() / MiB:.1f} MiB free'; clear(); e = ''
            try: rd(o)
            except cppzarr.GpuError as x_: e = str(x_)
            finally: raw_free(blocks)
            if e or len(asks) > (sys.argv[2] == 'off') or emptied or lends != [-1] or not right(o): bad.append((left, 'small chunks', e[:200], lends[:], asks[:], len(emptied)))
            seen.insert(0, 'small chunks, '+left)
        drop(); rd(o); wr_()
        if not right(o): bad.append((lib, 'after'))
    os.environ.pop('CPPZARR_GPU_STRICT', None)
    if was is not None: os.environ['CPPZARR_GPU_STRICT'] = was
    return not bad, (seen if not bad else bad[:4])
if sys.argv[2] != 'lent': case('short, ' + sys.argv[2], error)
if sys.argv[2] == '0': print(json.dumps(res)); sys.stdout.flush(); os._exit(0)
def files(q): return {os.path.relpath(os.path.join(d, f), q): open(os.path.join(d, f), 'rb').read() for d, _, fs in os.walk(q) for f in fs}
def writes():
    bad, asked, n = [], 0, 0
    y = x[:128, :256, :256] ^ 5; big = x[:128]
    confs = [dict(zarr_format=2, cname='zstd'), dict(zarr_format=2, cname='lz4'), dict(zarr_format=3, cname='zstd'),
             dict(zarr_format=3, cname='zstd', shards=[128, 128, 128]), dict(zarr_format=3, cname='lz4', shards=[128, 128, 128])]
    for c in confs:
        for uuid in (True, False):
            for region in (False, True):
                kept = {}
                for how in ('enough', 'refused'):
                    q = os.path.join(tmp, f'w_{how}.zarr'); shutil.rmtree(q, ignore_errors=True)
                    if region: cppzarr.write_zarr(q, big, chunks=[32, 64, 64], order='C', clevel=1, **c)
                    g = torch.from_numpy((big if not region else y)[: (128 if not region else 90)].copy()).to('cuda')
                    def write(q):
                        if region: cppzarr.write_zarr(q, g, start_coords=[17, 33, 129], end_coords=[107, 289, 385], chunks=[32, 64, 64], order='C', clevel=1, uuid=uuid, num_threads=4, **c)
                        else: cppzarr.write_zarr(q, g, chunks=[32, 64, 64], order='C', clevel=1, uuid=uuid, num_threads=4, **c)
                    drop(); blocks = []
                    if how == 'refused': cached(2560); blocks = raw_fill(4 * MiB)
                    clear()
                    try: write(q)
                    except Exception as e: bad.append((c, uuid, region, how, str(e)[:250]))
                    finally: raw_free(blocks)
                    asked += bool(asks) if how == 'refused' else 0; n += how == 'refused'
                    if out['n']: bad.append((c, uuid, region, how, 'a block left'))
                    want = big.copy()
                    if region: want[17:107, 33:289, 129:385] = y[:90]
                    if not np.array_equal(cppzarr.read_zarr(q, order='C'), want): bad.append((c, uuid, region, how, 'values'))
                    kept[how] = files(q)
                a, b = kept['enough'], kept['refused']
                if a.keys() != b.keys(): bad.append((c, uuid, region, 'files', sorted(a.keys() ^ b.keys())[:4]))
                else:
                    d = [f for f in a if a[f] != b[f]]
                    if d: bad.append((c, uuid, region, 'bytes', len(d), d[:3], [(len(a[f]), len(b[f])) for f in d[:3]]))
    if nv and asked < n: bad.append(f'only {asked} of {n} were refused')
    return not bad, (f'{asked} of {n} refused', len(bad), bad[:4])
def steps():
    drop(); clear(); bad, stop, reads = [], threading.Event(), [0]
    net = torch.nn.Sequential(torch.nn.Conv3d(1, 16, 3, padding=1), torch.nn.ReLU(), torch.nn.Conv3d(16, 1, 3, padding=1)).cuda()
    opt = torch.optim.SGD(net.parameters(), lr=1e-4)
    def run(k):
        o = T(BOX[32]); i = 0
        try:
            while not stop.is_set():
                z = 64 * ((k + i) % 4); i += 1; rd(o, z)
                if not right(o, z): bad.append('wrong values')
                with lock: reads[0] += 1
        except Exception as e: bad.append('read: ' + str(e)[:250])
    th = [threading.Thread(target=run, args=(k,)) for k in range(3)]; [t.start() for t in th]
    n, t0 = 0, time.monotonic()
    try:
        while time.monotonic() - t0 < 8:
            b = 1 + n % 4; v = torch.rand(b, 1, 64, 64, 64, device='cuda'); loss = ((net(v) - v) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); loss.item(); n += 1
    except Exception as e: bad.append(f'step {n}: {str(e)[:250]}')
    stop.set(); [t.join() for t in th]
    return not bad and n > 4 and reads[0] > 4 and not asks and not emptied, dict(steps=n, reads=reads[0], requests=len(asks), bad=bad[:3])
if sys.argv[2] == 'off': case('steps', steps)
def cached_steps():
    # (the program takes its 2 GiB back in pieces of 32 MiB at each step, all held together, each written to as soon as it is
    # had, beside 4 threads that read without a pause. The device is filled first, then the pieces are taken once)
    lent = sys.argv[2] == 'lent'; drop(); os_ = [T(BOX[32]) for _ in range(4)]
    for o in os_: rd(o)
    piece = lambda: torch.empty(32 * MiB, dtype=torch.uint8, device='cuda')
    # (PyTorch's own kernels for the step loaded while there is room: it cannot load them beside a full GPU)
    piece()[...] = 1
    drop(); blocks = raw_fill((2048 + 220) * MiB); v = [piece() for _ in range(64)]; del v; torch.cuda.synchronize(); clear()
    start = (free() >> 20, (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) >> 20)
    stop, reads, last = threading.Event(), {'right': 0, 'failed': 0}, [None] * 4
    def run(k):
        i = 0
        while not stop.is_set():
            z = 64 * ((k + i) % 4); i += 1; last[k] = None
            try:
                # (off, each read's values compared; lent, each thread's last: a pause for it lets steps through)
                rd(os_[k], z); last[k] = z; r = 'right' if lent or right(os_[k], z) else 'wrong'
            except cppzarr.GpuError: r = 'failed'
            except Exception as e: r = repr(e)[:200]
            with lock: reads[r] = reads.get(r, 0) + 1
    th = [threading.Thread(target=run, args=(k,), daemon=True) for k in range(4)]; [t.start() for t in th]
    time.sleep(0.5); n = refused = launch = 0; t0 = time.monotonic()
    while time.monotonic() - t0 < 5:
        n += 1; v = []
        try:
            for _ in range(64): v.append(piece()); v[-1][...] = 1
            time.sleep(0.004)
        except torch.cuda.OutOfMemoryError: refused += 1
        except RuntimeError as e:
            # (a step's own kernel can find no memory too: "CUDA error: out of memory", not an OutOfMemoryError)
            if 'out of memory' not in str(e): raise
            launch += 1
        v = None; time.sleep(0.001)
    stop.set(); [t.join() for t in th]; raw_free(blocks)
    if not all(z is None or right(os_[k], z) for k, z in enumerate(last)): reads['wrong'] = reads.get('wrong', 0) + 1
    good = n > 10 and reads['right'] > 0 and set(reads) == {'right', 'failed'}; got = dict(steps=n, refused=refused, launches=launch, reads=reads, requests=len(asks), sizes=sorted(set(asks)), start_free_idle=start)
    # (the memory as named when the steps began: an output of the reads in a big block an earlier case left cached would keep
    # that whole block from being given back, and the device would not be full)
    good = good and start[0] <= 260 and 2048 <= start[1] <= 2112
    if not lent: return good and refused + launch == 0 and not asks, got
    # (lent, the control, what the switch's condition is for: at least half of the steps refused. With nvCOMP a read borrows
    # about 150 MiB, four far more than is free)
    if nv: return good and 2 * (refused + launch) >= n, got
    return good, f'{got}; the share of steps refused not checked: without nvCOMP a read needs about 50 MiB, four fit into the 220 MiB free or just not, and from run to run none or all are refused'
# (lent: before the writes, which leave big blocks cached)
case('steps, 2 GiB cached and 220 MiB free, ' + sys.argv[2], cached_steps)
if sys.argv[2] == 'lent': case('writes', writes)
print(json.dumps(res)); sys.stdout.flush(); os._exit(0)
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_LEND', 'CPPZARR_GPU_TIMEOUT', 'CPPZARR_GPU_PART_MB',
                                                             'CPPZARR_GPU_PART_MAX_MB', 'CPPZARR_GPU_WRITE_PART_MB', 'PYTORCH_CUDA_ALLOC_CONF')}
    r = {}
    for mode in ('off', '0', 'lent'):
        child = None
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp, mode], env=dict(env, CPPZARR_GPU_LEND='1' if mode == 'lent' else '0') if mode != 'off' else env,
                                   capture_output=True, text=True, timeout=1200)
            r.update(json.loads(child.stdout.strip().splitlines()[-1]))
        except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
            r[f'the child process ({mode})'] = [False, f'{e!r} {child.stderr[-600:] if child else ""}'[:900]]
    if 'skip' in r:
        print(f"GPU calls with CPPZARR_GPU_LEND not set and 0, and lent writes' files  skipped ({r['skip']})")
        return True
    for name, (good, got) in r.items():
        print(f"  {name}: {'OK' if good else 'FAIL'} {got}")
    good = all(v[0] for v in r.values())
    print(f"GPU calls with CPPZARR_GPU_LEND not set and 0, and lent writes' files  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_lending_contexts(tmp, libs):
    """GPU memory known only by its __cuda_array_interface__ in a CUDA context of its own (not the device's primary one,
    where PyTorch's allocator gives its memory), a child process: reads into it are right before any call has lent on that
    GPU, after PyTorch has lent there (a block of PyTorch's, which the library refuses before it queues anything: the read
    runs on the library's own buffers; at most two such blocks, then none is asked for), and again; and reads into interface-only memory of the primary
    context are still lent. CuPy lending managed memory (its pool on malloc_managed): reads into CuPy arrays are right, and
    every such block goes back to the pool at once; a small read into memory of another
    context, short of memory, run once more with a block of PyTorch's, which the library refuses: it fails with the
    memory error, not "(GpuZarrScratch)".
    Needs PyTorch (and CuPy for the managed case); skipped, with a note, otherwise."""
    if 'torch' not in libs:
        print("GPU reads into memory of another CUDA context  skipped (needs PyTorch with CUDA)")
        return True
    code = r"""
import ctypes, json, os, re, sys
import numpy as np, torch, cppzarr
from cppzarr import cppzarrwrappers as wr

d = sys.argv[1]
SHAPE = (256, 256, 512)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE) + np.random.default_rng(7).integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(d, 'a.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 64, 64], cname='zstd', clevel=1)
torch.zeros(1, device='cuda')
cu = ctypes.CDLL('libcuda.so.1')
taken, refusals = [], []
_take, _refused = wr._Lend.take, wr._lend_refused_scratch


def refused(call, lend, mem, err, *more):
    refusals.append(bool(err and lend.bytes and '(GpuZarrScratch)' in err))
    return _refused(call, lend, mem, err, *more)


wr._lend_refused_scratch = refused


def take(self, n):
    r = _take(self, n)
    taken.append((n >> 20, bool(r), getattr(self, 'frm', None)))
    return r


wr._Lend.take = take


def ck(r, what):
    if r:
        raise SystemExit(f'{what} failed: {r}')


ctx = ctypes.c_void_p()
ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0), 'cuCtxCreate')
ptr = ctypes.c_uint64()
nb = int(np.prod(SHAPE)) * 2
ck(cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nb)), 'cuMemAlloc')
popped = ctypes.c_void_p()
ck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')


class Mem:
    # (F-ordered uint16 memory of SHAPE at ptr)
    def __init__(self, ptr, shape):
        self.__cuda_array_interface__ = {'shape': shape, 'typestr': '<u2', 'data': (ptr, False), 'version': 3,
                                         'strides': tuple(2 * int(np.prod(shape[:k])) for k in range(len(shape)))}


def back():
    out = np.empty(SHAPE, dtype=np.uint16, order='F')
    ck(cu.cuCtxPushCurrent_v2(ctx), 'cuCtxPushCurrent')
    ck(cu.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), ptr, ctypes.c_size_t(nb)), 'cuMemcpyDtoH')
    ck(cu.cuMemsetD8_v2(ptr, ctypes.c_ubyte(0), ctypes.c_size_t(nb)), 'cuMemsetD8')
    ck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
    return out


def read(label):
    taken.clear()
    try:
        cppzarr.read_zarr(p, out=Mem(ptr.value, SHAPE))
        ok = np.array_equal(back(), x)
        why = 'values right' if ok else 'VALUES WRONG'
    except Exception as e:
        ok, why = False, f'{type(e).__name__}: {str(e)[:300]}'
    lines.append([label, ok, f'asked of the allocators {taken}; {why}'])
    return ok


lines = []
good = read('X1 other context, before any lent call (PyTorch holds memory on the GPU)')
good = read('X1b the same again') and good
t = torch.empty(SHAPE[::-1], dtype=torch.uint16, device='cuda').permute(2, 1, 0)
for i in range(3):
    cppzarr.read_zarr(p, out=t)
torch.cuda.synchronize()
good = bool(np.array_equal(t.cpu().numpy(), x)) and good
good = read('X2 other context, after PyTorch has lent') and good
good = read('X3 the same again') and good


class Cai:
    def __init__(self, t):
        self.t = t
        self.__cuda_array_interface__ = dict(t.__cuda_array_interface__)


taken.clear()
t.zero_()
cppzarr.read_zarr(p, out=Cai(t))
torch.cuda.synchronize()
ok = bool(np.array_equal(t.cpu().numpy(), x))
# (lent as the GPU's tensors of its kind are: a block when calls of that kind needed _LEND_MIN or more, as reads with
# nvCOMP do; else the library's slots, the wrapper asking the allocators nothing, as for the tensors (without nvCOMP the
# reads above needed 61 MiB on an A100))
small = not taken and any(k[0] == 'r' and k[1] is Cai for k in wr._lend_small)
lines.append(['X4 interface-only memory of the primary context, lent', ok and (any(g for _, g, _ in taken) or small),
              f'asked of the allocators {taken}' + ('; a small call, kept on the library\'s slots, as tensors of its kind' if small else '')])
for i in range(3):
    good = read(f'X5 the other context, again ({i + 1})') and good
lines.append(['at most two blocks refused for memory of the other context', sum(refusals) <= 2, f'{refusals}'])
print(json.dumps(lines), flush=True)
os._exit(0)
"""
    env = dict(os.environ, CPPZARR_GPU_LEND='1')
    try:
        child = subprocess.run([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=600)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        print(f'  the child failed ({type(e).__name__}): {(child.stderr[-1500:] if "child" in dir() else "")}')
        print("GPU reads into memory of another CUDA context  FAIL")
        return False
    good = True
    for label, ok, why in r:
        good = good and ok
        print(f'  {label}: {"OK" if ok else "FAIL"} {why[:300]}')
    more = r"""
import ctypes, json, os, sys
import numpy as np, cppzarr
from cppzarr import cppzarrwrappers as wr
d, mode = sys.argv[1], sys.argv[2]
MiB = 1 << 20
SHAPE = (256, 256, 512)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE) + np.random.default_rng(7).integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(d, f'b_{mode}.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 64, 64], cname='zstd', clevel=1)
taken = []
_take = wr._Lend.take
def take(self, n):
    r = _take(self, n)
    taken.append((n >> 20, bool(r), self.frm))
    return r
wr._Lend.take = take
res = {}
if mode == 'managed':
    import cupy
    out = cupy.empty(SHAPE, dtype=np.uint16, order='F')
    pool = cupy.cuda.MemoryPool(cupy.cuda.malloc_managed)
    cupy.cuda.set_allocator(pool.malloc)
    errs, right = [], 0
    for i in range(4):
        out.fill(0)
        try:
            cppzarr.read_zarr(p, out=out)
            right += bool(np.array_equal(cupy.asnumpy(out, order='A'), x))
        except Exception as e:
            errs.append(f'{type(e).__name__}: {str(e)[:200]}')
    # (a block is asked for, as only the driver tells what the pool is on, and given back: none was lent. Without nvCOMP these are small
    # calls, for which nothing is asked: as X4 above)
    small = not taken and cppzarr.gpu_nvcomp_version()[0] is None and any(k[0] == 'r' and k[1] is cupy.ndarray for k in wr._lend_small)
    res = {'right': right, 'errors': errs[:2], 'taken': taken, 'used': pool.used_bytes(), 'small': small,
           'ok': right == 4 and not errs and (bool(taken) or small) and not any(t[1] for t in taken) and not pool.used_bytes()}
else:
    import torch
    cu = ctypes.CDLL('libcuda.so.1')
    torch.zeros(1, device='cuda')
    def ck(r, what):
        if r:
            raise SystemExit(f'{what} failed: {r}')
    small = (64, 64, 64)
    nb = 64 * 64 * 64 * 2
    ctx, ptr, popped = ctypes.c_void_p(), ctypes.c_uint64(), ctypes.c_void_p()
    ck(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, 0), 'cuCtxCreate')
    ck(cu.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nb)), 'cuMemAlloc')
    ck(cu.cuCtxPopCurrent_v2(ctypes.byref(popped)), 'cuCtxPopCurrent')
    class Mem:
        def __init__(self):
            self.__cuda_array_interface__ = {'shape': small, 'typestr': '<u2', 'data': (ptr.value, False), 'version': 3,
                                             'strides': (2, 128, 8192)}
    # (PyTorch lends on the GPU; the small reads' kind learnt, never lent a block)
    t = torch.empty(SHAPE[::-1], dtype=torch.uint16, device='cuda').permute(2, 1, 0)
    for _ in range(3):
        cppzarr.read_zarr(p, out=t)
    for _ in range(3):
        cppzarr.read_zarr(p, [0, 0, 0], list(small), out=Mem())
    torch.cuda.synchronize()
    del t
    torch.cuda.empty_cache()
    cppzarr.gpu_release_buffers()
    # (PyTorch's cache holds 256 MiB; the device's free memory 2 MiB)
    room = torch.empty(256 * MiB, dtype=torch.uint8, device='cuda')
    held, step = [], 1 << 30
    while step >= MiB:
        if torch.cuda.mem_get_info()[0] < 2 * MiB + step:
            step //= 2
            continue
        try:
            held.append(torch.empty(step, dtype=torch.uint8, device='cuda'))
        except Exception:
            step //= 2
    del room
    taken.clear()
    try:
        cppzarr.read_zarr(p, [0, 0, 0], list(small), out=Mem())
        got = 'read'
    except Exception as e:
        got = f'{type(e).__name__}: {str(e)[:300]}'
    del held
    res = {'got': got, 'taken': taken, 'ok': '(GpuZarrScratch)' not in got and (got == 'read' or 'Not enough GPU memory' in got)}
print(json.dumps(res), flush=True)
os._exit(0)
"""
    for mode in ('managed', 'context'):
        if mode == 'managed' and 'cupy' not in libs:
            print("  CuPy lending managed memory: skipped (needs CuPy)")
            continue
        try:
            ch = subprocess.run([sys.executable, '-c', more, tmp, mode], env=env, capture_output=True, text=True, timeout=600)
            r2 = json.loads(ch.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            r2 = {'ok': False, 'failed': f'{type(e).__name__}: {(ch.stderr[-800:] if "ch" in dir() else "")}'}
        good = good and r2['ok']
        what = ('CuPy lending managed memory: reads into CuPy arrays' if mode == 'managed' else
                'a small read into memory of another context, short of memory, run once more')
        print(f'  {what}: {"OK" if r2["ok"] else "FAIL"} {json.dumps({k: v for k, v in r2.items() if k != "ok"})[:400]}')
    print(f"GPU reads into memory of another CUDA context  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_lending_pressure(tmp, libs):
    """GPU reads lent GPU memory when the GPU is short of it (child processes; CuPy fills the device with raw allocations):
    8 threads, 6 reads of 32 MiB each into PyTorch tensors at once with 200 MiB free, lent and with CPPZARR_GPU_LEND=0:
    the lent reads do as well as the kept ones (all right); small reads (one chunk of 8 MiB, kept on the library's buffers)
    with PyTorch's cache holding all but 2 MiB of the device: all 4 right (each run once more, lent memory from that
    cache; with the variable empty each borrows by itself, with 0 all fail); a first 64 MiB read with the device full and PyTorch's cache holding less than it needs, in 16 MiB pieces:
    it works (run once more, the allocator having refused what it needed); with
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, reads and writes lent blocks are right; the line's acceptance bar,
    suite-sized (all right lent, and at least as many as with CPPZARR_GPU_LEND=0): all lent at 400 MiB free, 4 threads on
    tensors and 4 on the same memory known only by its interface at 200, 4 on tensors and 4 on CuPy arrays at 200; and
    8 threads writing 3 times each with room for about two writes at once. Needs CuPy and PyTorch and a GPU with 4 GiB
    free; skipped, with a note, otherwise."""
    if 'cupy' not in libs or 'torch' not in libs:
        print("GPU reads lent GPU memory, short of it  skipped (needs both CuPy and PyTorch with CUDA)")
        return True
    code = r"""
import json, os, sys, threading, time
import numpy as np, torch, cupy, cppzarr
from cppzarr import cppzarrwrappers as wr
tmp, mode = sys.argv[1], sys.argv[2]
groups, FREE = (sys.argv[3].split(','), int(sys.argv[4])) if len(sys.argv) > 4 else (['torch'], 200)
MiB = 1 << 20
def free():
    torch.cuda.synchronize()
    return torch.cuda.mem_get_info()[0]
if free() < 4096 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB free'}))
    sys.exit(0)
taken = []
_take = wr._Lend.take
def take(self, n):
    r = _take(self, n)
    taken.append((n >> 20, bool(r)))
    return r
wr._Lend.take = take
SHAPE = (256, 256, 512)
x = ((np.arange(np.prod(SHAPE), dtype=np.uint64) // 7) % 3000).astype(np.uint16).reshape(SHAPE)
x += np.random.default_rng(7).integers(0, 8, SHAPE, dtype=np.uint16)
p = os.path.join(tmp, f'press_{mode}.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 64, 64], cname='zstd', clevel=1)
# (chunks of 8 MiB, which 2 MiB of GPU memory cannot take one at a time)
big = os.path.join(tmp, f'press_big_{mode}.zarr')
if mode == 'small':
    cppzarr.write_zarr(big, x[:128, :256, :128], chunks=[128, 256, 128], cname='zstd', clevel=1)
def tout(shape):
    return torch.empty(shape[::-1], dtype=torch.uint16, device='cuda').permute(*range(len(shape) - 1, -1, -1))
class Cai:
    # (a tensor's memory known only by its __cuda_array_interface__)
    def __init__(self, t):
        self.t = t
        self.__cuda_array_interface__ = dict(t.__cuda_array_interface__)
def gout(g, shape):
    return cupy.empty(shape, dtype=np.uint16, order='F') if g == 'cupy' else tout(shape)
def host(o):
    return cupy.asnumpy(o, order='A') if isinstance(o, cupy.ndarray) else o.cpu().numpy()
def raw_fill(leave):
    blocks, step = [], 1 << 30
    while step >= 2 * MiB:
        if free() < leave + step:
            step //= 2
            continue
        # (a driver may refuse a block that the memory it counts as free would hold, and give a smaller one: 4 MiB refused
        # with 6.3 counted free on an A100, 2 given)
        try:
            blocks.append(cupy.cuda.runtime.malloc(step))
        except cupy.cuda.runtime.CUDARuntimeError:
            step //= 2
    return blocks
def raw_free(blocks):
    for b in blocks:
        cupy.cuda.runtime.free(b)
# (what each call of the library was told to borrow, -1 its own buffers; and the blocks that the allocators gave)
lends, library, given, alloc = [], wr.pybind11_read_zarr_gpu, [], wr._lend_alloc
def noting(reqs, order, threads, handle, lend, *rest):
    lends.append(lend)
    return library(reqs, order, threads, handle, lend, *rest)
def giving(m, *a, **k):
    r = alloc(m, *a, **k)
    given.append(m)
    return r
wr.pybind11_read_zarr_gpu, wr._lend_alloc = noting, giving
res = {}
if mode == 'press':
    # (8 threads, 6 reads of 32 MiB each, the threads' memory by groups: torch, cupy, cai (a tensor known only by its
    # interface), with FREE MiB free; each kind warmed first, then the caches emptied)
    NT, N = 8, 6
    gs = [groups[i * len(groups) // NT] for i in range(NT)]
    outs = [gout(g, (256, 256, 256)) for g in gs]
    for g in set(gs):
        w = gout(g, (256, 256, 256))
        for _ in range(2):
            cppzarr.read_zarr(p, [0, 0, 0], [256, 256, 256], out=Cai(w) if g == 'cai' else w)
        del w
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cupy.get_default_memory_pool().free_all_blocks()
    cppzarr.gpu_release_buffers()
    blocks = raw_fill(FREE * MiB)
    counts = {g: [0, 0] for g in groups}
    lock = threading.Lock()
    errs = []
    def reader(i):
        rng = np.random.default_rng(300 + i)
        for k in range(N):
            z = int(rng.integers(0, 4)) * 64
            try:
                cppzarr.read_zarr(p, [0, 0, z], [256, 256, z + 256], out=Cai(outs[i]) if gs[i] == 'cai' else outs[i])
                cupy.cuda.Device().synchronize()
                good = np.array_equal(host(outs[i]), x[:, :, z:z + 256])
            except cppzarr.GpuError as e:
                good = False
                errs.append(str(e)[:200])
            with lock:
                counts[gs[i]][0 if good else 1] += 1
    th = [threading.Thread(target=reader, args=(i,)) for i in range(NT)]
    t0 = time.monotonic()
    [t.start() for t in th]
    [t.join(300) for t in th]
    secs = time.monotonic() - t0
    raw_free(blocks)
    res = {'ok': sum(v[0] for v in counts.values()), 'total': NT * N, 'by': {g: v[0] for g, v in counts.items()}, 'secs': round(secs, 1),
           'errors': errs[:2]}
elif mode == 'writes':
    # (8 threads, 3 writes of 32 MiB each from PyTorch tensors, with room for about two at once: its need measured by one
    # write first, lent; FREE given, in bytes here: that room, so that both arms run at one level. Never below 64 MiB free:
    # without nvCOMP a write needs about 24 KiB, and a fill to 2.5 times that is not a level the driver keeps)
    NT, N = 8, 3
    xs = [torch.as_tensor(x[:, :, 64 * (i % 4):64 * (i % 4) + 256].astype(np.int16), device='cuda') for i in range(NT)]
    q = os.path.join(tmp, f'press_w_{os.getpid()}')
    for _ in range(2):
        cppzarr.write_zarr(q + '_warm.zarr', xs[0], chunks=[64, 64, 64], cname='zstd', clevel=1)
    need = max([v[1] for k, v in wr._lend_hints.items() if k[0] == 'w'] or [0])
    room = FREE if FREE else max(int(2.5 * need), 64 * MiB) if need else 2048 * MiB
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cppzarr.gpu_release_buffers()
    blocks = raw_fill(room)
    level = free()
    counts, errs, lock = [0, 0], [], threading.Lock()
    def writer(i):
        for k in range(N):
            path = f'{q}_{i}_{k}.zarr'
            try:
                cppzarr.write_zarr(path, xs[i], chunks=[64, 64, 64], cname='zstd', clevel=1)
                good = True
            except cppzarr.GpuError as e:
                good = False
                errs.append(str(e)[:200])
            with lock:
                counts[0 if good else 1] += 1
    th = [threading.Thread(target=writer, args=(i,)) for i in range(NT)]
    t0 = time.monotonic()
    [t.start() for t in th]
    [t.join(300) for t in th]
    secs = time.monotonic() - t0
    raw_free(blocks)
    right = 0
    for i in range(NT):
        for k in range(N):
            try:
                right += np.array_equal(cppzarr.read_zarr(f'{q}_{i}_{k}.zarr'), xs[i].cpu().numpy())
            except Exception:
                pass
    res = {'ok': right, 'total': NT * N, 'room': room, 'free': level >> 20, 'need': need >> 10, 'secs': round(secs, 1), 'errors': errs[:2]}
elif mode == 'small':
    # small reads (8 MiB out, one chunk), their kind seen, with PyTorch's cache holding the room
    o = tout((128, 256, 128))
    cppzarr.read_zarr(big, out=o)
    cppzarr.read_zarr(big, out=o)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    cppzarr.gpu_release_buffers()
    # (its kernel loaded while there is room)
    o.zero_()
    held = [torch.empty(32 * MiB, dtype=torch.uint8, device='cuda') for _ in range(64)]
    blocks = raw_fill(2 * MiB)
    del held
    good = 0
    lends.clear()
    given.clear()
    for i in range(4):
        o.zero_()
        try:
            cppzarr.read_zarr(big, out=o)
            torch.cuda.synchronize()
            good += np.array_equal(o.cpu().numpy(), x[:128, :256, :128])
        except cppzarr.GpuError as e:
            res['error'], res['end'] = str(e)[:200], str(e)[-450:]
    raw_free(blocks)
    res['right'], res['taken'], res['lends'], res['given'] = good, len(taken), lends, len(given)
elif mode == 'refused':
    # a 64 MiB read with the device full and PyTorch's cache holding less than it needs, in 16 MiB pieces: the wrapper's
    # request for the part's buffers is refused (PyTorch empties its cache first) and the read runs once more. A read
    # with room comes first, so that zstd's decompressor has started in the context and the read tests that retry, not
    # nvCOMP's first start (a start short of memory goes to the CPU, or fails with CPPZARR_GPU_STRICT: see
    # test_gpu_nvcomp_start); its block given back and the cache emptied before the device is filled
    o = tout(SHAPE)
    cppzarr.read_zarr(p, out=o)
    torch.cuda.synchronize()
    res['warm'] = bool(np.array_equal(o.cpu().numpy(), x))
    # (with nvCOMP its work memory makes the part need more than the cache's pieces and the device hold: the wrapper's
    # request is refused. Without, the part needs about 31 MiB, which PyTorch's allocator gives after emptying its cache)
    res['nvcomp'] = cppzarr.gpu_nvcomp_version()[0] is not None
    taken.clear()
    torch.cuda.empty_cache()
    held = [torch.empty(16 * MiB, dtype=torch.uint8, device='cuda') for _ in range(12)]
    blocks = raw_fill(2 * MiB)
    del held
    try:
        cppzarr.read_zarr(p, out=o)
        torch.cuda.synchronize()
        res['right'] = bool(np.array_equal(o.cpu().numpy(), x))
    except cppzarr.GpuError as e:
        res['right'], res['error'] = False, str(e)[:300]
    raw_free(blocks)
    res['taken'] = taken
elif mode == 'expandable':
    o = tout(SHAPE)
    ok = True
    for i in range(4):
        o.zero_()
        cppzarr.read_zarr(p, out=o)
        torch.cuda.synchronize()
        ok = ok and np.array_equal(o.cpu().numpy(), x)
    xt = torch.as_tensor(x.astype(np.int16), device='cuda')
    q = os.path.join(tmp, 'press_w.zarr')
    for i in range(3):
        cppzarr.write_zarr(q, xt, chunks=[64, 64, 64], cname='zstd', clevel=1)
    res = {'right': bool(ok and np.array_equal(cppzarr.read_zarr(q), x.astype(np.int16))), 'taken': taken}
print(json.dumps(res))
"""
    base = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_TIMEOUT', 'CPPZARR_GPU_PART_MB', 'CPPZARR_GPU_PART_MAX_MB',
                                                              'CPPZARR_GPU_WRITE_PART_MB', 'PYTORCH_CUDA_ALLOC_CONF')}
    base['CPPZARR_GPU_TIMEOUT'], base['CPPZARR_GPU_LEND'] = '10', '1'

    def child(mode, **env):
        try:
            r = subprocess.run([sys.executable, '-c', code, tmp, mode], env=dict(base, **env), capture_output=True, text=True, timeout=900)
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            return {'failed': f'{type(e).__name__}: {(r.stderr[-800:] if "r" in dir() else "")}'}
    def child2(*args, **env):
        try:
            r = subprocess.run([sys.executable, '-c', code, tmp] + list(args), env=dict(base, **env), capture_output=True, text=True,
                               timeout=900)
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            return {'failed': f'{type(e).__name__}: {(r.stderr[-800:] if "r" in dir() else "")}'}
    lent, kept = child('press'), child('press', CPPZARR_GPU_LEND='0')
    if 'skip' in lent:
        print(f"GPU reads lent GPU memory, short of it  skipped (needs 4 GiB of GPU memory free: {lent['skip']})")
        return True
    # (the acceptance bar of the line, suite-sized: all lent at 400 MiB free; 4 threads on tensors and 4 on memory known only
    # by its interface at 200; 4 on tensors and 4 on CuPy arrays at 200; and writes, lent and with CPPZARR_GPU_LEND=0)
    bars = {}
    for name, groups, free in (('all lent at 400 MiB free', 'torch', '400'), ('tensors and interface-only memory at 200 MiB free', 'torch,cai', '200'),
                               ('PyTorch and CuPy at 200 MiB free', 'torch,cupy', '200')):
        bars[name] = (child2('press', groups, free), child2('press', groups, free, CPPZARR_GPU_LEND='0'))
    wl = child2('writes', 'torch', '0')
    wk = child2('writes', 'torch', str(wl.get('room', 0)), CPPZARR_GPU_LEND='0') if 'room' in wl else {'failed': 'no room measured'}
    # (with nvCOMP the small reads are strict: else the CPU would decompress what the GPU has no room for)
    nvcomp = cppzarr.gpu_nvcomp_version()[0] is not None
    by = {'CPPZARR_GPU_STRICT': '1' if nvcomp else '0'}
    small, refused = child('small', **by), child('refused')
    # (the same small reads with the variable empty: each works, in idle memory that it borrows by itself. With 0: they fail, and
    # their error names the variable)
    alone, off = child('small', CPPZARR_GPU_LEND='', **by), child('small', CPPZARR_GPU_LEND='0', **by)
    expandable = child('expandable', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    rows = {'8 threads at 200 MiB free': ('total' in lent and 'total' in kept and lent['ok'] >= kept['ok'] and lent['ok'] == lent['total'],
                                         f'lent {lent.get("ok")} of {lent.get("total")} right, with CPPZARR_GPU_LEND=0 '
                                         f'{kept.get("ok")} of {kept.get("total")} {lent.get("failed", "")}{kept.get("failed", "")}'),
            'small reads, the room in the cache': (small.get('right') == 4, f'{small.get("right")} of 4 right {small.get("error", "")}'
                                                   f'{small.get("failed", "")}'),
            # (without nvCOMP a read can cut its part to 0.5 MiB and work)
            'small reads, the variable empty': (alone.get('right') == 4 and alone.get('taken') == 0 and
                                                alone.get('lends') == [-1]*4 and (alone.get('given') == 4 or not nvcomp),
                                                f'{alone.get("right")} of 4 right, {alone.get("given")} borrowed {alone.get("error", "")}'
                                                f'{alone.get("failed", "")}'),
            'small reads, CPPZARR_GPU_LEND=0': (off.get('taken') == 0 and off.get('given') == 0 and off.get('lends') == [-1]*4 and
                                                (off.get('right') == 0 or not nvcomp and 'right' in off) and
                                                (off.get('right') == 4 or 'CPPZARR_GPU_LEND=1' in off.get('end', '')),
                                                f'{off.get("right")} of 4 right, {off.get("end", "")}{off.get("failed", "")}'),
            'a refused retry': (refused.get('right') is True and refused.get('warm') is True and
                                (not refused.get('nvcomp') or any(not given for _, given in refused.get('taken', []))), f'{refused}'),
            'expandable segments': (expandable.get('right') is True and any(ok for _, ok in expandable.get('taken', [])),
                                    f'{expandable}')}
    for name, (bl, bk) in bars.items():
        rows[name] = ('total' in bl and 'total' in bk and bl['ok'] == bl['total'] and bl['ok'] >= bk['ok'],
                      f'lent {bl.get("ok")} of {bl.get("total")} right {bl.get("by", "")} in {bl.get("secs")} s, with CPPZARR_GPU_LEND=0 '
                      f'{bk.get("ok")} {bk.get("by", "")} in {bk.get("secs")} s {bl.get("errors", "")}{bl.get("failed", "")}{bk.get("failed", "")}')
    rows['writes, room for about two'] = ('total' in wl and 'total' in wk and wl['ok'] >= wk['ok'] and wl['ok'] == wl['total'],
                                          f'lent {wl.get("ok")} of {wl.get("total")} in {wl.get("secs")} s, with CPPZARR_GPU_LEND=0 {wk.get("ok")} in '
                                          f'{wk.get("secs")} s (lent at {wl.get("free")} MiB free, CPPZARR_GPU_LEND=0 at {wk.get("free")}; a write needed '
                                          f'{wl.get("need")} KiB) {wl.get("errors", "")}'
                                          f'{wk.get("errors", "")}{wl.get("failed", "")}{wk.get("failed", "")}')
    good = True
    for name, (ok, why) in rows.items():
        good = good and ok
        print(f'  {name}: {"OK" if ok else "FAIL"} {str(why)[:300]}')
    print(f"GPU reads lent GPU memory, short of it  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_gate(tmp, libs):
    """A GPU read short of GPU memory beside other threads' reads back to back, on the library's kept buffers
    (CPPZARR_GPU_LEND=0, a child process): with 4 MiB free and the room held by a write's idle kept buffers, the read
    works, 5 times beside one busy thread and 3 times beside two (calls that start while it waits for its turn wait at
    their start, so that it is left alone to free those buffers); and a read that cut its parts down and waited for its
    turn while another read was under way for 2 s (its stream behind a spinning kernel) goes on in parts of their
    planned size again: at most 5 parts (CPPZARR_GPU_PROFILE's line; it took 10 or more cut down). Needs CuPy and a GPU
    with 4 GiB free; skipped, with a note, otherwise."""
    if 'cupy' not in libs:
        print("the entry gate of GPU reads short of memory  skipped (needs CuPy)")
        return True
    code = r"""
import json, os, re, sys, threading, time
import numpy as np, cupy, cppzarr
tmp = sys.argv[1]
MiB = 1 << 20
def free():
    cupy.cuda.Device().synchronize()
    return cupy.cuda.runtime.memGetInfo()[0]
if free() < 4096 * MiB:
    print(json.dumps({'skip': f'{free() >> 20} MiB free'}))
    sys.exit(0)
def fill_to(target):
    blocks, step = [], 1 << 30
    while step >= 2 * MiB:
        if free() < target + step:
            step //= 2
            continue
        try:
            blocks.append(cupy.cuda.runtime.malloc(step))
        except cupy.cuda.runtime.CUDARuntimeError:
            step //= 2
    return blocks
def unfill(blocks):
    for b in blocks:
        cupy.cuda.runtime.free(b)
S = (512, 512, 256)
x = (1000 + 40 * np.random.default_rng(3).standard_normal(S, dtype=np.float32)).clip(0, 65535).astype(np.uint16)
p = os.path.join(tmp, 'gate.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 64, 64], cname='zstd', clevel=1, order='C')
res = {'starve': []}
def kept_write():
    w = cupy.asarray(np.random.default_rng(2).integers(0, 4000, (256, 256, 512), dtype=np.uint16))
    cppzarr.write_zarr(os.path.join(tmp, 'gate_w.zarr'), w, chunks=[64, 64, 64], cname='zstd', clevel=1, order='C')
    del w
    cupy.get_default_memory_pool().free_all_blocks()
for busy, rounds in ((1, 5), (2, 3)):
    for r in range(rounds):
        outA = cupy.empty((256, 256, 256), dtype=np.uint16)
        outsB = [cupy.empty((64, 64, 64), dtype=np.uint16) for _ in range(busy)]
        cppzarr.gpu_release_buffers()
        kept_write()
        for o in outsB:
            cppzarr.read_zarr(p, [0, 0, 0], [64, 64, 64], out=o)
        blocks = fill_to(4 * MiB)
        stop = threading.Event()
        def other(o):
            while not stop.is_set():
                try:
                    cppzarr.read_zarr(p, [0, 0, 0], [64, 64, 64], out=o, num_threads=2)
                except Exception:
                    pass
        th = [threading.Thread(target=other, args=(o,), daemon=True) for o in outsB]
        [t.start() for t in th]
        time.sleep(0.3)
        try:
            cppzarr.read_zarr(p, [0, 0, 0], [256, 256, 256], out=outA, num_threads=4)
            ok = bool(np.array_equal(cupy.asnumpy(outA), x[:256, :256, :256]))
        except Exception as e:
            ok = str(e)[:120]
        stop.set()
        [t.join(60) for t in th]
        unfill(blocks)
        del outA, outsB
        cupy.get_default_memory_pool().free_all_blocks()
        res['starve'].append([busy, ok])
# the re-plan after the turn
with open(os.path.join(tmp, 'spin.ptx'), 'w') as f:
    f.write('.version 7.0\n.target sm_70\n.address_size 64\n.visible .entry spin(.param .u64 ns){\n'
            ' .reg .u64 %t0, %t1, %d, %n;\n .reg .pred %p;\n ld.param.u64 %n, [ns];\n mov.u64 %t0, %globaltimer;\n'
            'L: mov.u64 %t1, %globaltimer;\n sub.u64 %d, %t1, %t0;\n setp.lt.u64 %p, %d, %n;\n @%p bra L;\n ret;\n}\n')
spin = cupy.RawModule(path=os.path.join(tmp, 'spin.ptx')).get_function('spin')
st = cupy.cuda.Stream(non_blocking=True)
outA = cupy.empty(S, dtype=np.uint16)
outB = cupy.empty((64, 64, 64), dtype=np.uint16)
cppzarr.gpu_release_buffers()
kept_write()
cppzarr.read_zarr(p, [0, 0, 0], [64, 64, 64], out=outB, stream=st)
st.synchronize()
blocks = fill_to(4 * MiB)
spin((1,), (1,), (np.uint64(2_000_000_000),), stream=st)
held = threading.Thread(target=lambda: cppzarr.read_zarr(p, [0, 0, 0], [64, 64, 64], out=outB, stream=st, num_threads=1))
held.start()
time.sleep(0.3)
sys.stderr.write('-- the starved read\n')
sys.stderr.flush()
try:
    cppzarr.read_zarr(p, out=outA, num_threads=4)
    res['replan_right'] = bool(np.array_equal(cupy.asnumpy(outA), x))
except Exception as e:
    res['replan_right'] = str(e)[:120]
held.join(60)
unfill(blocks)
print(json.dumps(res))
"""
    env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_PART_MB', 'CPPZARR_GPU_PART_MAX_MB', 'CPPZARR_GPU_WRITE_PART_MB')}
    env.update(CPPZARR_GPU_LEND='0', CPPZARR_GPU_TIMEOUT='10', CPPZARR_GPU_PROFILE='1')
    try:
        child = subprocess.run([sys.executable, '-c', code, tmp], env=env, capture_output=True, text=True, timeout=900)
        r = json.loads(child.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
        print(f'  the child failed ({type(e).__name__}): {(child.stderr[-1500:] if "child" in dir() else "")}')
        print("the entry gate of GPU reads short of memory  FAIL")
        return False
    if 'skip' in r:
        print(f"the entry gate of GPU reads short of memory  skipped (needs 4 GiB of GPU memory free: {r['skip']})")
        return True
    after = child.stderr.split('-- the starved read', 1)[-1]
    m = re.search(r'in (\d+) parts, [0-9.]+ MB read, 134\.2 MB out', after)
    parts = int(m.group(1)) if m else None
    starve_ok = all(ok is True for _, ok in r['starve'])
    replan_ok = r.get('replan_right') is True and parts is not None and parts <= 5
    print(f"  beside busy threads: {sum(ok is True for _, ok in r['starve'])} of {len(r['starve'])} right {r['starve'] if not starve_ok else ''}")
    print(f"  after its turn: {parts} parts, values {r.get('replan_right')}")
    good = starve_ok and replan_ok
    print(f"the entry gate of GPU reads short of memory  {'OK' if good else 'FAIL'}")
    return good


def test_gpu_current_stream(tmp, libs):
    """CuPy's current stream and device, and PyTorch's, are after a GPU call what they were, however the program chose them: reads
    into its arrays, short of memory and with room, new arrays, with stream= too, writes, and an allocator that fails, with
    CPPZARR_GPU_LEND not set, 1 and 0, and with a CUDA context of the program's own, which is current afterwards as well. (Once a "with
    stream:" in the wrapper left the default stream current after use(), with CuPy up to 14.2: the program's next work went there, not
    behind what it had queued.) A child process for each; needs CuPy and 3 GiB free (skipped, with a note, otherwise); the calls for the
    second GPU's arrays only where there is one."""
    label = "the program's current CuPy stream and device after GPU calls"
    if 'cupy' not in libs:
        print(f"{label}  skipped (needs CuPy)")
        return True
    code = r"""
import contextlib, ctypes, json, os, sys, warnings
import numpy as np, cupy as cp, cppzarr
import cppzarr.cppzarrwrappers as wr
tmp, have_torch, own, MiB, cuda = sys.argv[1], sys.argv[2] == '1', sys.argv[3] == '1', 1 << 20, cp.cuda
free = lambda: cuda.runtime.memGetInfo()[0]
if free() < 3 << 30:
    print(json.dumps({'skip': f'{free() >> 20} MiB of GPU memory free, 3072 needed'}))
    sys.exit()
if have_torch:
    import torch
    torch.cuda.set_stream(torch.cuda.Stream())
x = np.tile((np.arange(1 << 20, dtype=np.uint32) * 2654435761 % 4001).astype(np.uint16), 64).reshape(64, 1024, 1024)
p, w = os.path.join(tmp, 'current.zarr'), os.path.join(tmp, 'current_w.zarr')
cppzarr.write_zarr(p, x, chunks=[64, 256, 256], order='C')
gpus = [0] if own else range(min(2, cuda.runtime.getDeviceCount()))
context = 0
def current():
    # (the program's own context made current again: CuPy's get() replaces it)
    if own:
        cuda.driver.ctxSetCurrent(context)
if own:
    c = ctypes.c_void_p()
    if ctypes.CDLL('libcuda.so.1').cuCtxCreate_v2(ctypes.byref(c), 0, 0):
        sys.exit('cuCtxCreate failed')
    context = c.value
def state():
    here = cuda.Device()
    got = [here.id, cuda.driver.ctxGetCurrent()]
    for d in gpus:
        if not own:
            cuda.Device(d).use()
        got.append(cuda.get_current_stream())
    if not own:
        here.use()
    return got + ([torch.cuda.current_device()] + [torch.cuda.current_stream(d) for d in gpus] if have_torch else [])
def same(a, b):
    # (CuPy's streams: the same objects)
    return all(s is t if isinstance(s, (cuda.Stream, cuda.ExternalStream)) else s == t for s, t in zip(a, b))
outs = []
for d in gpus:
    with contextlib.nullcontext() if own else cuda.Device(d):
        outs.append(cp.empty(x.shape, np.uint16))
        outs[-1].fill(0)
other = cuda.Stream(non_blocking=True)
cppzarr.read_zarr(p, out=outs[0])
cppzarr.write_zarr(w, outs[0], chunks=[64, 256, 256])
pool, given, alloc = cp.get_default_memory_pool(), [], wr._lend_alloc
def counted(m, *a, **k):
    r = alloc(m, *a, **k)
    given.append(m)
    return r
wr._lend_alloc = counted
def scene(short, idle):
    # (the first GPU full but for 24 MiB, with idle MiB in the pool for the current stream)
    if short:
        cppzarr.gpu_release_buffers()
    pool.free_all_blocks()
    if idle:
        block = cp.empty(idle * MiB, np.uint8)
    held = cuda.runtime.malloc((free() // MiB - 24) // 2 * 2 * MiB) if short else 0
    if idle:
        del block
    return held
def refuse(n):
    raise cuda.memory.OutOfMemoryError(n, 0, 0)
def call(what):
    # the call, and what then says whether its values are right
    if what == 'an allocator that fails':
        was = cuda.get_allocator()
        cuda.set_allocator(refuse)
        try:
            cppzarr.read_zarr(p, gpu=True, stream=other)
        except (cppzarr.GpuError, cuda.memory.OutOfMemoryError):
            return lambda: True
        finally:
            cuda.set_allocator(was)
        return lambda: False
    if what == 'write':
        cppzarr.write_zarr(w, outs[0], chunks=[64, 256, 256])
        return lambda: bool((cppzarr.read_zarr(w) == x).all())
    out = outs[-1] if what == "the second GPU's array" else outs[0]
    if what.startswith('gpu=True'):
        with warnings.catch_warnings():
            # (CuPy 14 warns of its ExternalStream)
            warnings.simplefilter('error')
            out = cppzarr.read_zarr(p, gpu=True, stream=other.ptr if 'handle' in what else other if 'stream=' in what else None)
    else:
        # (zeros first: the values of the read before would hide one that writes nothing)
        with contextlib.nullcontext() if own else out.device:
            out.fill(0)
            cuda.runtime.deviceSynchronize()
        cppzarr.read_zarr(p, out=out, stream=other if 'stream=' in what else None)
    return lambda: bool((out.get() == x).all())
nvcomp = cppzarr.gpu_nvcomp_version()[0] is not None
res = {'cupy': cp.__version__, 'nvcomp': nvcomp, 'gpus': len(gpus), 'borrowed': 0, 'idle': 0, 'elsewhere': [], 'changed': [], 'wrong': [], 'calls': 0, 'no room': 0,
       'apart': bool(wr._lend_apart(context if own else 0, 0))}
default = [cuda.Stream.null, cuda.Stream.ptds]
@contextlib.contextmanager
def chosen(how):
    # (what is entered here is left as the calls are done; use() is undone by the next one's)
    streams = [cuda.Stream(non_blocking=True) for _ in range(2)]
    if how == 'none':
        yield
    elif how == 's.use()':
        streams[0].use()
        yield
    elif how == 'with s:':
        with streams[0]:
            yield
    elif how == 'with s: t.use()':
        with streams[0]:
            streams[1].use()
            yield
    elif how == 's.use(); with t:':
        streams[0].use()
        with streams[1]:
            yield
    else:
        default[how == 'Stream.ptds.use()'].use()
        yield
calls = (('short', True, 256), ('short, enough idle', True, 1024), ('short, stream=', True, 256), ('short, nothing idle', True, 0), ('with room', False, 0), ('with room, stream=', False, 0),
         ('gpu=True', False, 0), ('gpu=True, stream=', False, 0), ('gpu=True, stream=a handle', False, 0), ('write', False, 0), ('write', True, 256),
         ('an allocator that fails', False, 0)) + ((("the second GPU's array", False, 0),) if len(gpus) > 1 else ())
for how in sys.argv[4:]:
    with chosen(how):
        for what, short, idle in calls:
            before = state()
            if idle and 'stream=' in what:
                # (the pool keeps what is idle by stream; not by "with other:" here, which would change the stream itself)
                other.use()
                held = scene(short, idle)
                before[2].use()
            else:
                held = scene(short, idle)
            if not same(before, state()):
                res['wrong'].append([how, what, 'the test itself changed the stream'])
            del given[:]
            # (not set, or 0: a read that must fail without the idle block, so that it asks for it whatever the time says)
            must = {'CPPZARR_GPU_STRICT': '1', 'CPPZARR_GPU_ASK': 'always'} if what == 'short, enough idle' and nvcomp and os.environ.get('CPPZARR_GPU_LEND') != '1' else {}
            os.environ.update(must)
            try:
                right = call(what)
            except cppzarr.GpuError as e:
                # (short of memory, a call may say so: the stream is looked at all the same)
                if not (short and 'Not enough GPU memory' in str(e)):
                    raise
                # (but not in a block of CuPy's that is as large as the need)
                refused = what == 'short, enough idle' and 'cupy' in given and 'CPPZARR_GPU_LEND' not in os.environ
                right = lambda: not refused
                res['no room'] += 1
            finally:
                for name in must:
                    del os.environ[name]
            after = state()
            if held:
                cuda.runtime.free(held)
            res['calls'] += 1
            res['borrowed'] += 'cupy' in given
            res['idle'] += 'cupy' in given and what == 'short, enough idle'
            if 'cupy' in given and (own or 'stream=' in what or os.environ.get('CUPY_CUDA_PER_THREAD_DEFAULT_STREAM') == '1' or how not in ('none', 'Stream.null.use()')):
                res['elsewhere'].append([how, what])
            if not same(before, after):
                res['changed'].append([how, what, repr(before), repr(after)])
                # (for the next one)
                current()
                before[2].use()
            if not right():
                res['wrong'].append([how, what])
            current()
            del right
# An array made on a stream given by its handle, by CuPy's stream-ordered pool, which goes after that stream: CuPy frees it on the
# object that the wrapper made for the handle, if there still is one, and so on a stream that is gone (the process crashed)
# (not with a context of the program's own: that pool's memory lies in the primary one, where such a stream is none)
cuda.Stream.null.use()
if own:
    print(json.dumps(res))
    sys.exit()
try:
    cuda.set_allocator(cuda.MemoryAsyncPool().malloc)
    cp.empty(8)
except Exception as e:
    # (a driver or GPU without it)
    res['no stream-ordered pool'] = str(e)[:100]
else:
    for _ in range(4):
        s = cuda.Stream(non_blocking=True)
        out = cppzarr.read_zarr(p, gpu=True, stream=s.ptr)
        if not (out.get() == x).all():
            res['wrong'].append('an array that outlives its stream')
        current()
        s.synchronize()
        del s
        del out
print(json.dumps(res))
"""
    bad, seen, calls, gpus, notes = [], '', 0, 0, set()
    some = ('none', 's.use()', 'with s: t.use()')
    for value, ptds, own, hows in ((None, '', 0, some + ('with s:', 's.use(); with t:', 'Stream.null.use()', 'Stream.ptds.use()')), ('1', '', 0, some), ('0', '', 0, some),
                                   (None, '1', 0, some), (None, '', 1, some), ('1', '', 1, some)):
        name = (f"CPPZARR_GPU_LEND {value or 'not set'}{', CUPY_CUDA_PER_THREAD_DEFAULT_STREAM=1' if ptds else ''}"
                f"{', a context of its own' if own else ''}")
        env = {k: v for k, v in os.environ.items() if k not in ('CPPZARR_GPU_LEND', 'CPPZARR_GPU_STRICT', 'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM')}
        env.update({'CPPZARR_GPU_LEND': value} if value else {}, **({'CUPY_CUDA_PER_THREAD_DEFAULT_STREAM': '1'} if ptds else {}))
        child = None
        try:
            child = subprocess.run([sys.executable, '-c', code, tmp, str(int('torch' in libs)), str(own), *hows], env=env, capture_output=True, text=True, timeout=300)
            r = json.loads(child.stdout.strip().splitlines()[-1])
            if child.returncode:
                bad.append(f'{name}: the child ended with {child.returncode}: {child.stderr[-600:]}')
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            bad.append(f"{name}: the child failed ({type(e).__name__}): {(child.stderr[-600:] if child is not None else '')}")
            continue
        if 'skip' in r:
            print(f"{label}  skipped ({r['skip']})")
            return not bad
        if r['changed']:
            bad.append(f"{name}: changed by {len(r['changed'])} of {r['calls']} calls: {r['changed'][:2]}")
        if r['wrong']:
            bad.append(f"{name}: wrong {r['wrong'][:3]}")
        # (memory in a context of the program's own is lent nothing, with 1 neither: _lend_apart)
        if r['apart'] != bool(own):
            bad.append(f"{name}: _lend_apart says {r['apart']}")
        # (with the variable not set a read borrows only on CuPy's legacy default stream: the library asks on a thread of its own, where the
        # per-thread default stream is another one. There one that must fail otherwise borrows each time; the others where that is told to be faster)
        want = len(hows) if value == '1' and not own else 0 if own or ptds or value == '0' else sum(h in ('none', 'Stream.null.use()') for h in hows)
        if (r['borrowed'] < want) if value == '1' and not own else r['nvcomp'] and r['idle'] != want or not want and r['borrowed']:
            bad.append(f"{name}: {r['borrowed']} calls borrowed, {r['idle']} of those that must, {want} should")
        if value is None and r['elsewhere']:
            bad.append(f"{name}: borrowed on another stream: {r['elsewhere'][:3]}")
        calls += r['calls']
        notes.update(['no stream-ordered pool'] if 'no stream-ordered pool' in r else [])
        gpus = max(gpus, r['gpus'])
        seen = f"CuPy {r['cupy']}, {gpus} GPU(s), {calls} calls"
    print(f"{label} ({'; '.join([seen, *notes])})  {'OK' if not bad else f'FAIL ({len(bad)}: {bad})'}")
    return not bad


def test_gpu_own_context(tmp, libs):
    """The CUDA context and devices of a program that has set its own, each case in a process of its own:
    - a context that it made (cuCtxCreate) and has current: reads with gpu=True (on a stream given, a current one, the default one, in a
      batch) and into arrays, and writes, also of data that the wrapper copies on the GPU first (reversed, big-endian) and on a stream
      given, are right, the array of gpu=True lies in that context, and it is current after the call; also with the array on a second GPU,
      and with PyTorch tensors;
    - data on a second GPU, called from a new thread: right, and the first GPU gets no context (but see below for data copied first).
    - writes of data that must be copied first (reversed, big-endian, repeated, into another type), three in a row, with the data in either
      context, on a stream of either given or none, while CuPy has compiled its copy's kernels in no context, in the primary one or in
      the program's own; with data in the primary context also behind work of the program that is still queued on that one's default
      stream (half a second of it): the values of after that work, and the program's own kernels work afterwards;
    - a read into a tensor and an array on two streams of the primary context, the program's own one current: right;
    - an array in the program's own context, called from a thread without one: right, and the device gets no primary context (but nvCOMP's own).
    After each call the thread's device is the one of before too. (Such reads and writes failed, "cuEventRecord: invalid resource handle", or left the device's primary context current, where the
    wrapper switched to the device that was current already.) The cases with a second GPU are skipped, with a note, with one."""
    code = r"""
import ctypes, json, os, sys, threading
import numpy as np, cppzarr
d, lib, g, case = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cu = ctypes.CDLL('libcuda.so.1')
def ck(r, what):
    if r:
        raise SystemExit(f'{what} failed: {r}')
ck(cu.cuInit(0), 'cuInit')
def current():
    c = ctypes.c_void_p()
    ck(cu.cuCtxGetCurrent(ctypes.byref(c)), 'cuCtxGetCurrent')
    return c.value or 0
def active():
    f, on = ctypes.c_uint(), ctypes.c_int()
    ck(cu.cuDevicePrimaryCtxGetState(0, ctypes.byref(f), ctypes.byref(on)), 'cuDevicePrimaryCtxGetState')
    return on.value
p, w = os.path.join(d, 'own_context.zarr'), os.path.join(d, f'own_context_{lib}_{g}_{case.replace(" ", "_")}.zarr')
x, own, thread, bare = cppzarr.read_zarr(p), ctypes.c_void_p(), case.startswith('thread'), case.startswith('bare')
queued, both, copied = case.startswith('queued'), case.startswith('both'), any(k in case for k in ('reversed', 'big', 'type', 'repeated'))
if lib == 'torch':
    # (PyTorch's int16)
    x = x.astype(np.int16)
    p = os.path.join(d, 'own_context_int16.zarr')
def make():
    if not thread:
        ck(cu.cuCtxCreate_v2(ctypes.byref(own), 0, 0), 'cuCtxCreate')
if g == 0 and lib == 'cupy' and not (queued or both):
    make()
if lib == 'cupy':
    import cupy
    if g:
        cupy.cuda.Device(g).use()
    y = {'reversed': lambda: cupy.asarray(x[:, ::-1].copy())[:, ::-1], 'big': lambda: cupy.asarray(x.byteswap()).view('>u2')}
    a = y.get(case.split()[-1], lambda: cupy.asarray(x) if 'write' in case else cupy.empty(x.shape, x.dtype, order='F'))()
    s = cupy.cuda.Stream()
    def kernels():
        # (those of CuPy's copies, and one of the program's own, in the current context: CuPy asks for the GPU's architecture before the first,
        # by cudaSetDevice; and the blocks of memory that it keeps may be of another context)
        here = ctypes.c_void_p(current())
        getattr(cupy.cuda.compiler, '_get_arch', int)()
        if here.value:
            ck(cu.cuCtxSetCurrent(here), 'cuCtxSetCurrent')
        cupy.get_default_memory_pool().free_all_blocks()
        c = cupy.ascontiguousarray(cupy.full((4, 4, 4), 3, np.uint16)[:, ::-1]) + 1
        cupy.ascontiguousarray(cupy.zeros((4, 4, 4, 1, 2), np.uint8)[..., ::-1])
        right = bool((c.get() == 4).all())
        # (get() has made the primary context current)
        if here.value:
            ck(cu.cuCtxSetCurrent(here), 'cuCtxSetCurrent')
        return right
    if 'primary' in case:
        here = ctypes.c_void_p(current())
        cupy.cuda.Device(g).use()
        kernels()
        ck(cu.cuCtxSetCurrent(here), 'cuCtxSetCurrent')
    if queued:
        # (one thread of one block, which waits and then writes every element, of the array and in its order)
        late = cupy.RawKernel('''extern "C" __global__ void late(const unsigned short* a, unsigned short* b, long long n, long long t) {
            long long s = clock64(); while (clock64() - s < t); for (long long i = 0; i < n; ++i) b[i] = a[i]; }''', 'late')
        full, q = a.base if a.base is not None else a, cupy.zeros(8, np.uint16)
        late((1,), (1,), (q, q, 8, 1))
        # (order='A': the array is in F order for some cases, and get() gives C order, by a kernel of CuPy's)
        filled = cupy.asarray(full.get(order='A'))
    if both:
        import torch
        t = torch.zeros(x.shape, dtype=torch.uint16, device='cuda:0')
        on = torch.cuda.Stream()
        torch.cuda.set_stream(on)
        a.fill(0)
    cupy.cuda.Stream.null.synchronize()
    chosen = cupy.cuda.runtime.getDevice
else:
    import torch
    a = torch.from_numpy(x.copy()).to(f'cuda:{g}')
    if 'write' not in case:
        a.zero_()
    if queued:
        x = np.repeat(x[:, :, :1], x.shape[2], axis=2) if 'repeated' in case else x
        full = a[:, :, :1].clone() if 'repeated' in case else a
        filled, m = torch.from_numpy(x[:, :, :full.shape[2]].copy()).cuda(), torch.rand(6144, 6144, device='cuda')
        a = full.expand(x.shape) if 'repeated' in case else a
        torch.mm(m, m)
    s = torch.cuda.Stream(device=g)
    torch.cuda.synchronize(g)
    chosen = torch.cuda.current_device
first = ctypes.c_void_p(current())
if own.value is None:
    make()
if 'mine' in case:
    # (a stream of the program's own context, given or the current one)
    h = ctypes.c_void_p()
    ck(cu.cuStreamCreate(ctypes.byref(h), 0), 'cuStreamCreate')
    class Handle:
        def __cuda_stream__(self):
            return 0, h.value
    s = h.value if lib == 'torch' else cupy.cuda.Stream.from_external(Handle()) if hasattr(cupy.cuda.Stream, 'from_external') else cupy.cuda.ExternalStream(h.value)
    if 'used' in case:
        s.use()
if ' own ' in case:
    kernels()
if bare:
    ck(cu.cuCtxSetCurrent(None), 'cuCtxSetCurrent')
got, mine = {}, []
def call(i=0):
    global a, w
    w = f'{w}_{i}'
    if queued:
        ck(cu.cuCtxSetCurrent(first), 'cuCtxSetCurrent')
        if lib == 'cupy':
            z = np.zeros(full.shape, full.dtype)
            full.data.copy_from_host_async(z.ctypes.data, z.nbytes, cupy.cuda.Stream.null)
            late((1,), (1,), (filled, full, x.size, 600_000_000), stream=cupy.cuda.Stream.null)
            got[f'the work still queued {i}'] = not cupy.cuda.Stream.null.done
        else:
            full.zero_()
            for _ in range(20):
                torch.mm(m, m)
            full.copy_(filled)
            got[f'the work still queued {i}'] = not torch.cuda.default_stream().query()
        ck(cu.cuCtxSetCurrent(own), 'cuCtxSetCurrent')
    before, on = (current(), chosen()), active()
    k = {'stream': s} if 'given' in case else {}
    if case.startswith('gpu=True'):
        if 'batch' in case:
            a = cppzarr.read_zarr_batch([(p, None, None)] * 2, gpu=True, **k)[1]
        elif 'current' in case:
            with s:
                a = cppzarr.read_zarr(p, gpu=True)
        else:
            a = cppzarr.read_zarr(p, gpu=True, **k)
        c = ctypes.c_void_p()
        ck(cu.cuPointerGetAttribute(ctypes.byref(c), 1, ctypes.c_uint64(a.data.ptr)), 'cuPointerGetAttribute')
        mine.append(c.value == own.value)
    elif 'type' in case:
        cppzarr.create_zarr(w, x.shape, np.float32, chunks=[32, 32, 32])
        cppzarr.write_zarr(w, a, [0, 0, 0], list(x.shape), **k)
    elif 'write' in case:
        cppzarr.write_zarr(w, a, chunks=[32, 32, 32], **k)
    elif both:
        cppzarr.read_zarr_batch([(p, None, None, t), (p, None, None, a)])
    else:
        cppzarr.read_zarr(p, out=a, **k)
    got['the context and device current after are those before'] = (current(), chosen()) == before and before[0] == (0 if bare else own.value or 0) and got.get('the context and device current after are those before', True)
    # (but for what nvCOMP does: its first call takes the GPU's primary context, whichever is current, as with 1.9.0; and
    # for data that CuPy copies first, from a new thread: it calls cudaSetDevice before the first kernel it compiles, and the thread's
    # device can be put back by that alone, which makes the context, as in 1.9.0)
    got['no context made on GPU 0'] = active() == on or not (thread or bare) or thread and copied or bare and not copied and bool(cppzarr.gpu_nvcomp_version()[0])
    if copied:
        got[f'right {i}'] = bool(np.array_equal(cppzarr.read_zarr(w), x))
if thread:
    t = threading.Thread(target=call)
    t.start()
    t.join()
else:
    for i in range(3 if copied else 1):
        call(i)
    if copied and lib == 'cupy' and own.value and 'used' not in case and 'primary' not in case:
        # (CuPy keeps a kernel per device, of the context it was first used in: with the primary one's these fail by themselves)
        got["the program's own kernels work after"] = kernels()
if lib == 'torch' and 'write' in case:
    got['CuPy not imported'] = 'cupy' not in sys.modules
if 'write' in case:
    r = cppzarr.read_zarr(w)
elif lib == 'cupy':
    if both:
        ck(cu.cuCtxSetCurrent(first), 'cuCtxSetCurrent')
        torch.cuda.synchronize()
        got['the tensor right'] = bool(np.array_equal(t.cpu().numpy(), x))
    if queued:
        # (the work that was queued: had the read not waited for it, it would write its values now)
        ck(cu.cuCtxSetCurrent(first), 'cuCtxSetCurrent')
        ck(cu.cuStreamSynchronize(None), 'cuStreamSynchronize')
    with cupy.cuda.Device(g):
        # (g is GPU 0: the array lies in the program's context, which cudaSetDevice above has replaced)
        if g == 0 and not both:
            ck(cu.cuCtxSetCurrent(own), 'cuCtxSetCurrent')
        if not both:
            s.synchronize()
        cupy.cuda.Stream.null.synchronize()
        r = a.get(order='A')
else:
    torch.cuda.synchronize(g)
    r = a.cpu().numpy()
got['right'] = bool(np.array_equal(r, x))
got["gpu=True's array in the program's context"] = all(mine)
print(json.dumps(got))
"""
    x = ((np.arange(64 * 64 * 64, dtype=np.uint32) * 7) % 30011).astype(np.uint16).reshape(64, 64, 64)
    cppzarr.write_zarr(os.path.join(tmp, 'own_context.zarr'), x, chunks=[32, 32, 32])
    cppzarr.write_zarr(os.path.join(tmp, 'own_context_int16.zarr'), x.astype(np.int16), chunks=[32, 32, 32])
    if 'torch' in libs:
        import torch
        gpus = torch.cuda.device_count()
    else:
        import cupy
        gpus = cupy.cuda.runtime.getDeviceCount()
    cases = []
    if 'cupy' in libs:
        first = ('gpu=True given', 'gpu=True current', 'gpu=True', 'gpu=True batch given', 'read', 'read given', 'write', 'write given',
                 'write reversed', 'write given reversed', 'write big', 'write given big')
        # (a read into an array of the primary context while CuPy's current stream is of the program's own)
        cases.append(('cupy', 0, 'queued read used mine'))
        # (what the kernels were compiled in first: nothing, 'primary', 'own'; 'queued': data in the primary context; 'mine': a stream of
        # the program's own)
        cases += [('cupy', 0, f'{at}{made}write {k}') for at in ('', 'queued ') for made in ('', 'primary ', 'now own ') for k in ('reversed', 'big')]
        cases += [('cupy', 0, c) for c in ('queued write type', 'write type', 'write given mine reversed', 'queued write given mine reversed', 'queued write used mine reversed',
                                           'write given mine type', 'bare read', 'bare write', 'bare write reversed', 'bare write type')]
        cases += [('cupy', 0, c) for c in first] + [('cupy', 1, c) for c in first[4:] + ('thread read', 'thread write', 'thread write big')]
    if 'torch' in libs:
        cases += [('torch', g, c) for g in (0, 1) for c in ('read', 'read given', 'write', 'write given')]
        cases += [('torch', 0, 'queued write ' + c) for c in ('type', 'repeated', 'given repeated', 'given mine repeated')]
        cases += [('torch', 1, 'thread read'), ('torch', 1, 'thread write')]
    if len(libs) > 1:
        cases.append(('cupy', 0, 'both read'))
    bad, ran = [], 0
    for lib, g, case in cases:
        if g >= gpus:
            continue
        r, ran = None, ran + 1
        try:
            r = subprocess.run([sys.executable, '-c', code, tmp, lib, str(g), case], capture_output=True, text=True, timeout=300)
            got = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError, subprocess.TimeoutExpired) as e:
            got = {f'{type(e).__name__}: {(r.stderr or r.stdout)[-300:] if r is not None else ""}': False}
        if len(got) < 4 or not all(got.values()):
            bad.append((lib, g, case, [k for k, ok in got.items() if not ok]))
    note = '' if gpus > 1 else ', one GPU: not with data on a second one'
    if len(libs) < 2:
        note += f", {'PyTorch' if 'cupy' in libs else 'CuPy'} not asked"
    print(f"GPU calls of a program with a CUDA context and device of its own ({ran} cases{note})  "
          f"{'OK' if ran and not bad else f'FAIL ({len(bad)}: {bad})'}")
    return bool(ran) and not bad


def test_gpu_work_memory(tmp, libs):
    """Reads of an array this library wrote with clevel=9 whose zstd streams need more of nvCOMP's work memory than nvCOMP asks for (8-bit
    RGB of 1,024 colors, about 4 times the decoded bytes): into PyTorch and CuPy arrays, whole and a first part and then the whole (kept
    or borrowed memory, as CPPZARR_GPU_LEND says), right, and the library whose array it is still works after (through 1.9.0 such a read
    ended the process's CUDA context: so each in a process of its own)."""
    code = r"""
import os, sys
import numpy as np, cppzarr
d, lib = sys.argv[1:3]
rng = np.random.default_rng(3)
rgb = rng.integers(0, 256, (1024, 3), dtype=np.uint8)[rng.integers(0, 1024, (16, 256, 683))].reshape(16, 256, 2049)
f = os.path.join(d, f'work_{lib}.zarr')
cppzarr.write_zarr(f, rgb, chunks=[1, 256, 2049], clevel=9, order='C')
if lib == 'torch':
    import torch
    empty, host, works = (lambda s: torch.empty(s, dtype=torch.uint8, device='cuda')), (lambda a: a.cpu().numpy()), (lambda: int(torch.ones(9, device='cuda').sum()) == 9)
else:
    import cupy
    empty, host, works = (lambda s: cupy.empty(s, cupy.uint8)), cupy.asnumpy, (lambda: int(cupy.ones(9).sum()) == 9)
for n in (16, 13, 16):
    if n == 13:
        cppzarr.gpu_release_buffers()
    out = empty((n, 256, 2049))
    cppzarr.read_zarr(f, [0, 0, 0], [n, 256, 2049], out=out)
    assert np.array_equal(host(out), rgb[:n]), f'{n}: other values'
assert works()
print('right')
"""
    bad = {}
    for lib in [l for l in ('cupy', 'torch') if l in libs]:
        r = subprocess.run([sys.executable, '-c', code, tmp, lib], capture_output=True, text=True, timeout=300)
        if r.stdout.strip().splitlines()[-1:] != ['right']:
            bad[lib] = (r.stdout + r.stderr)[-300:]
    print(f"GPU reads of zstd data that needs much work memory  {'OK' if not bad else f'FAIL {bad}'}")
    return not bad


def _checked_frame(b, spoiled):
    """A zstd frame of raw blocks that holds the bytes b, with a checksum of its content (RFC 8878: the low 4 bytes of its XXH64);
    spoiled: with another last byte of it"""
    P1, P2, P3, P4 = 11400714785074694791, 14029467366897019727, 1609587929392839161, 9650029242287828579
    M = (1 << 64) - 1

    def rot(x, r):
        return ((x << r) | (x >> (64 - r))) & M

    def step(acc, w):
        return rot((acc + w * P2) & M, 31) * P1 & M
    n = len(b)
    assert n >= 32 and n % 32 == 0
    v = [(P1 + P2) & M, P2, 0, -P1 & M]
    w = np.frombuffer(b, '<u8').tolist()
    for i in range(0, len(w), 4):
        v = [step(v[k], w[i + k]) for k in range(4)]
    h = sum(rot(v[k], (1, 7, 12, 18)[k]) for k in range(4)) & M
    for k in range(4):
        h = ((h ^ step(0, v[k])) * P1 + P4) & M
    h = (h + n) & M
    h = (h ^ (h >> 33)) * P2 & M
    h = (h ^ (h >> 29)) * P3 & M
    h ^= h >> 32
    f = (0xFD2FB528).to_bytes(4, 'little') + bytes([0xA4]) + n.to_bytes(4, 'little')
    parts = [b[i:i + (1 << 17)] for i in range(0, n, 1 << 17)]
    for i, c in enumerate(parts):
        f += (len(c) << 3 | (i == len(parts) - 1)).to_bytes(3, 'little') + c
    end = bytearray((h & 0xFFFFFFFF).to_bytes(4, 'little'))
    end[3] ^= 0x5A if spoiled else 0
    return f + bytes(end)


def test_gpu_idle_reads(tmp, libs):
    """Whole GPU reads that borrow idle memory of PyTorch's and CuPy's by themselves (CPPZARR_GPU_LEND not set; a GPU full but for 40 MiB,
    in a process of its own), with the library asking wherever it can (CPPZARR_GPU_ASK=always): the values, at least one read that ran in
    memory lent, as much free afterwards as with 0, and that the program is served from what was idle. With 0: none asks. Needs nvCOMP and 3 GB free"""
    if not cppzarr.gpu_nvcomp_version()[0]:
        print('whole GPU reads that borrow idle memory  skipped (no nvCOMP)')
        return True
    p = os.path.join(tmp, 'gpu_idle_reads.zarr')
    # (256 MiB: one of 32 gains nothing by borrowing, so none does)
    n = np.arange(128 * 1024 * 1024, dtype=np.uint64)
    cppzarr.write_zarr(p, ((n // 7 + n % 13) % 3000).astype(np.uint16).reshape(128, 1024, 1024), chunks=[32, 256, 256], order='C')
    code = """
import ctypes, json, sys
import numpy as np
import cppzarr
from cppzarr import cppzarrwrappers as wr
M, driver = 1 << 20, ctypes.CDLL('libcuda.so.1')
if sys.argv[2] == 'torch':
    import torch
    get, out, host = lambda n: torch.empty(n * M, dtype=torch.uint8, device='cuda'), torch.zeros((128, 1024, 1024), dtype=torch.uint16, device='cuda'), lambda t: t.cpu().numpy()
    held = torch.cuda.memory_reserved
else:
    import cupy
    get, out, host = lambda n: cupy.empty(n * M, 'u1'), cupy.zeros((128, 1024, 1024), 'u2'), lambda t: t.get()
    held = cupy.get_default_memory_pool().total_bytes

def free():
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    assert driver.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)) == 0
    return f.value
library, states, reasons, used = wr.pybind11_read_zarr_gpu, [], [], []

def noting(*a, **k):
    got = library(*a, **k)
    states.append(got[6][0] if len(got) > 6 else None)
    reasons.append(got[6][1] if len(got) > 6 else None)
    used.append(got[2] if states[-1] == 3 else 0)
    return got
wr.pybind11_read_zarr_gpu = noting
want = cppzarr.read_zarr(sys.argv[1], order='C')
# (with room: what the first read makes for good)
cppzarr.read_zarr(sys.argv[1], out=out)
cppzarr.gpu_release_buffers()
idle, taken = get(900), []
for step in (512, 64, 8, 2):
    while free() > (40 + step) * M:
        q = ctypes.c_uint64()
        if driver.cuMemAlloc_v2(ctypes.byref(q), ctypes.c_size_t(step * M)):
            break
        taken.append(q)
del idle, states[:], reasons[:], used[:]
was, right, left = held(), True, []
for i in range(6):
    out[...] = 0
    cppzarr.read_zarr(sys.argv[1], out=out)
    right = right and bool((host(out) == want).all())
    # (the program has its idle memory back)
    b = get(900)
    del b
    left.append(free() // M)
print(json.dumps(dict(states=states, reasons=reasons, used=used, right=right, held=held() - was, left=left)))
"""
    bad, said = [], []
    for name in [k for k in ('torch', 'cupy') if k in libs]:
        if name == 'torch':
            import torch
            if not hasattr(torch, 'uint16'):
                continue
        got = {}
        for lend in ('', '0'):
            env = dict(os.environ, CPPZARR_GPU_ASK='always', CPPZARR_GPU_LEND=lend, CPPZARR_GPU_PROFILE='1')
            env.pop('PYTORCH_CUDA_ALLOC_CONF', None)
            run = subprocess.run([sys.executable, '-c', code, p, name], env=env, capture_output=True, text=True, timeout=300)
            if run.returncode:
                bad.append(f'{name}, CPPZARR_GPU_LEND={lend!r}: {run.stderr[-600:]}')
                break
            got[lend] = json.loads(run.stdout.splitlines()[-1])
            # (the first read is known not to: it learns what the card's own way takes)
            if not lend and not all(got[lend]['used'][1:]):
                why = sorted({part.strip() for line in run.stderr.splitlines() for part in line.split(' | ') if 'lent' in part or 'asks' in part})
                print(f"  {name}: not every read borrowed: the lender's states {got[lend]['states']}, reasons {got[lend]['reasons']}; {'; '.join(why)}")
        if len(got) < 2:
            continue
        a, b, left = got['']['used'], got['0'], got['']['left']
        if not (sum(a) > 0 and got['']['right'] and b['right'] and not got['']['held'] and not sum(b['used']) and set(b['states']) == {None} and left == b['left']):
            bad.append(f'{name}: {got}')
        said.append(f'{name}: {sum(x > 0 for x in a)} of {len(a)} in {max(a, default=0) >> 20} MiB lent, {left} MiB free after them, with 0 {b["left"]}')
    if not bad and not said:
        print('whole GPU reads that borrow idle memory  skipped (a PyTorch without uint16, and no CuPy)')
        return True
    good = not bad
    print(f"whole GPU reads that borrow idle memory ({'; '.join(said)})  {'OK' if good else f'FAIL {bad}'}")
    return good


def test_gpu_idle_training(tmp, libs):
    """A training loop of one Python thread with PyTorch, with nothing set: read into a tensor, forward, backward(), optimizer step, 60 times, on a GPU
    full but for 64 MiB beside the memory that PyTorch keeps from the steps before; one loop reads its loss at each step, one does not, so that its
    reads begin while the GPU still works on the step before. The values, every loss, the weights and what PyTorch holds are those of the same loop
    with CPPZARR_GPU_LEND=0, and so is the GPU memory left once gpu_release_buffers() has freed the reads' own (before that they take what there is,
    whatever is missing): of two processes with 0, which may differ by up to 14 MiB, and 2 MiB beside that; every read says what came of it, and
    where the loss is read at least one borrows. How many do depends on what else the machine does: one loan that was held up can keep the later
    reads of a process from borrowing. So only with CPPZARR_TEST_QUIET=1, for a machine on which nothing else runs, they are counted: at least 50
    with the loss read, 10 without, in one of up to three processes. Needs nvCOMP and 4 GB free"""
    name = 'a training loop whose reads borrow idle memory'
    if 'torch' not in libs or not cppzarr.gpu_nvcomp_version()[0]:
        print(f'{name}  skipped (no PyTorch or no nvCOMP)')
        return True
    p = os.path.join(tmp, 'gpu_idle_training.zarr')
    n = np.arange(128 * 1024 * 1024, dtype=np.uint64)
    cppzarr.write_zarr(p, ((n // 7 + n % 13) % 3000).astype(np.int16).reshape(-1, 256, 256), chunks=[32, 128, 128], order='C')
    code = """
import collections, ctypes, json, sys
import torch
import cppzarr
from cppzarr import cppzarrwrappers as wr
M, driver = 1 << 20, ctypes.CDLL('libcuda.so.1')

def free():
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    assert driver.cuMemGetInfo_v2(ctypes.byref(f), ctypes.byref(t)) == 0
    return f.value
library, came = wr.pybind11_read_zarr_gpu, collections.Counter()

def noting(*a, **k):
    got = library(*a, **k)
    q = got[6] if len(got) > 6 else (None, None)
    came['borrowed' if q[0] == 3 else f'state {q[0]}, reason {q[1]}'] += 1
    return got
wr.pybind11_read_zarr_gpu = noting
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
want = torch.from_numpy(cppzarr.read_zarr(sys.argv[1], order='C'))
batch = torch.zeros(want.shape, dtype=torch.int16, device='cuda')
nn = torch.nn
net = nn.Sequential(nn.Conv3d(1, 8, 3, 2, 1), nn.ReLU(), nn.Conv3d(8, 16, 3, 2, 1), nn.ReLU(), nn.Conv3d(16, 1, 1)).cuda()
steps = torch.optim.AdamW(net.parameters(), lr=1e-3)

def step():
    steps.zero_grad(set_to_none=True)
    loss = (net(batch.float()[None, None] / 3000) - 0.5).pow(2).mean()
    loss.backward()
    steps.step()
    return loss.detach()
# (what PyTorch and the first read keep for good, before the rest of the GPU is taken)
cppzarr.read_zarr(sys.argv[1], out=batch)
for i in range(3):
    step()
torch.cuda.synchronize()
cppzarr.gpu_release_buffers()
taken = []
for size in (1024, 128, 16, 2):
    while free() > (64 + size) * M:
        q = ctypes.c_uint64()
        if driver.cuMemAlloc_v2(ctypes.byref(q), ctypes.c_size_t(size * M)):
            break
        taken.append(q)
held, right, losses = torch.cuda.memory_reserved(), True, []
came.clear()
for i in range(60):
    if i % 10 == 0:
        batch.zero_()
    cppzarr.read_zarr(sys.argv[1], out=batch)
    if i % 10 == 0:
        right = right and torch.equal(batch.cpu(), want)
    losses.append(step())
    if sys.argv[2] == 'read':
        losses[-1].item()
torch.cuda.synchronize()
grew, holds = torch.cuda.memory_reserved() - held, torch.cuda.memory_allocated()
cppzarr.gpu_release_buffers()
print(json.dumps(dict(came=came, right=right, grew=grew, holds=holds, left=free(),
                      losses=[float(l) for l in losses], weights=[float(w.double().abs().sum()) for w in net.parameters()])))
"""
    bad, said, quiet = [], [], os.environ.get('CPPZARR_TEST_QUIET') == '1'
    for loop, least in (('read', 50 if quiet else 1), ('queued', 10 if quiet else 0)):
        runs = []
        for lend in ('0', '0', '', '', '') if quiet else ('0', '0', ''):
            env = dict(os.environ, CPPZARR_GPU_LEND=lend, CPPZARR_GPU_PROFILE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
            for k in ('CPPZARR_GPU_ASK', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF'):
                env.pop(k, None)
            run = subprocess.run([sys.executable, '-c', code, p, loop], env=env, capture_output=True, text=True, timeout=300)
            if run.returncode:
                bad.append(f'loss {loop}, CPPZARR_GPU_LEND={lend!r}: {run.stderr[-600:]}')
                break
            got = json.loads(run.stdout.splitlines()[-1])
            runs.append(got)
            zero, borrowed = runs[0], got['came'].get('borrowed', 0)
            # (the driver's own share differs from process to process, with 0 too)
            left = sorted(q['left'] for q in runs[:2])
            beside = left[-1] - left[0] + (2 << 20)
            if len(runs) == 2 and beside > 16 << 20:
                bad.append(f'loss {loop}: two processes with 0 left {left} bytes free, more than 14 MiB apart: nothing to compare with')
            if (not got['right'] or got['grew'] or any(got[k] != zero[k] for k in ('losses', 'weights', 'holds'))
                    or not left[0] - beside <= got['left'] <= left[-1] + beside
                    or (lend == '0' and borrowed)):
                bad.append(f"loss {loop}, CPPZARR_GPU_LEND={lend!r}: values right {got['right']}, PyTorch's memory grew by {got['grew']}, {got['holds']} bytes of it in use (with 0 "
                           f"{zero['holds']}), {got['left']} bytes free "
                           f"(with 0 {left}), losses and weights as with 0 {[got[k] == zero[k] for k in ('losses', 'weights')]}, {got['came']}")
            # (nothing, not used and borrowed: none failed in lent memory, or may still run there)
            if sum(got['came'].values()) != 60 or (lend == '' and any(k[:7] not in ('borrowe', 'state 0', 'state 1', 'state 2') for k in got['came'])):
                bad.append(f"loss {loop}, CPPZARR_GPU_LEND={lend!r}: what came of the 60 reads: {got['came']}")
            if lend == '':
                why = collections.Counter(re.sub(r'[0-9.]{3,}', 'N', part.strip()) for line in run.stderr.splitlines() for part in line.split(' | ') if 'not lent' in part or 'asks nobody' in part)
                print(f"  loss {loop}: {borrowed} of 60 reads of the training loop borrowed: {got['came']}; {got['left']} bytes left, with 0 {left}; {dict(why)}")
                if borrowed >= least:
                    break
        else:
            bad.append(f'loss {loop}: no process borrowed for {least} of its 60 reads')
        said.append(f"loss {loop}: {[r['came'].get('borrowed', 0) for r in runs[2:]]} of 60 reads borrowed")
    print(f"{name} ({'; '.join(said)})  {f'FAIL {bad}' if bad else 'OK'}")
    return not bad


def test_gpu_checksums(tmp, libs):
    """Chunks whose zstd frames carry a checksum of their content, in Zarr v2, v3 and a v3 shard: read right by the CPU and the GPU, and
    where one does not match, an error of the file, not of the GPU, from out= and gpu=True alike (nvCOMP does not compare it)"""
    import cupy
    n = 32
    a = (np.add.outer(np.add.outer(np.arange(2 * n) * 7, np.arange(n) * 3), np.arange(n))).astype('<u2')
    bad = []
    for kind in ('v2', 'v3', 'v3 shard'):
        for spoiled in (False, True):
            f = os.path.join(tmp, f'gpu_checksums_{kind.replace(" ", "_")}{int(spoiled)}.zarr')
            os.makedirs(f)
            c = [_checked_frame(a[i * n:i * n + n].tobytes(), spoiled and i == 1) for i in (0, 1)]
            if kind == 'v2':
                meta = {'zarr_format': 2, 'shape': [2 * n, n, n], 'chunks': [n] * 3, 'dtype': '<u2', 'order': 'C', 'fill_value': 0,
                        'filters': None, 'dimension_separator': '.', 'compressor': {'id': 'zstd', 'level': 1, 'checksum': True}}
                files = {'0.0.0': c[0], '1.0.0': c[1]}
            else:
                little = {'name': 'bytes', 'configuration': {'endian': 'little'}}
                codecs = [little, {'name': 'zstd', 'configuration': {'level': 1, 'checksum': True}}]
                files = {'c.0.0.0': c[0], 'c.1.0.0': c[1]}
                if kind == 'v3 shard':
                    codecs = [{'name': 'sharding_indexed', 'configuration': {'chunk_shape': [n] * 3, 'codecs': codecs, 'index_location': 'end',
                                                                             'index_codecs': [little]}}]
                    files = {'c.0.0.0': c[0] + c[1] + np.array([0, len(c[0]), len(c[0]), len(c[1])], '<u8').tobytes()}
                meta = {'zarr_format': 3, 'node_type': 'array', 'shape': [2 * n, n, n], 'data_type': 'uint16', 'fill_value': 0, 'attributes': {},
                        'chunk_key_encoding': {'name': 'default', 'configuration': {'separator': '.'}}, 'codecs': codecs,
                        'chunk_grid': {'name': 'regular', 'configuration': {'chunk_shape': [2 * n if kind == 'v3 shard' else n, n, n]}}}
            with open(os.path.join(f, '.zarray' if kind == 'v2' else 'zarr.json'), 'w') as g:
                json.dump(meta, g)
            for name, b in files.items():
                with open(os.path.join(f, name), 'wb') as g:
                    g.write(b)
            for name in ['the CPU', 'gpu=True', 'out=, cupy'] + ['out=, torch'] * ('torch' in libs):
                try:
                    if name == 'the CPU':
                        r = cppzarr.read_zarr(f)
                    elif name == 'gpu=True':
                        r = cupy.asnumpy(cppzarr.read_zarr(f, gpu=True))
                    elif name == 'out=, cupy':
                        o = cupy.zeros(a.shape, 'u2')
                        cppzarr.read_zarr(f, out=o)
                        r = cupy.asnumpy(o)
                    else:
                        import torch
                        if not hasattr(torch, 'uint16'):
                            continue
                        o = torch.zeros(a.shape, dtype=torch.uint16, device='cuda')
                        cppzarr.read_zarr(f, out=o)
                        r = o.cpu().numpy()
                    r = 'right' if np.array_equal(r, a) else 'other values'
                except cppzarr.GpuError as e:
                    r = f'a GpuError: {e}'
                except RuntimeError as e:
                    # (the plain CPU read has one message for every failed read)
                    r = 'the error' if 'could not be decompressed' in str(e) or name == 'the CPU' and 'Failed to read the zarr file' in str(e) else str(e)
                if r != ('the error' if spoiled else 'right'):
                    bad.append(f'{kind}{", another checksum" if spoiled else ""}, {name}: {r[:160]}')
    print(f"GPU reads of zstd frames with a checksum of their content  {'OK' if not bad else f'FAIL {bad}'}")
    return not bad


def test_gpu_torch_marks(tmp, libs):
    """Tensors that PyTorch has only marked as conjugated or negated (z.conj(), z.conj().imag: their memory holds the values without):
    writes give the values that PyTorch shows, contiguous or not, with and without a stream and into an array of another type, also in a
    program with a CUDA context of its own (through 1.9.0 the marks were ignored, without an error); such an out= is refused, untouched."""
    if 'torch' not in libs:
        print("GPU writes of tensors marked conjugated or negated  skipped (needs PyTorch with CUDA)")
        return True
    code = r"""
import ctypes, json, os, sys
import numpy as np, torch, cppzarr
d, own = sys.argv[1], sys.argv[2] == 'own'
rng = np.random.default_rng(3)
z = torch.from_numpy((rng.integers(1, 99, (24, 20, 16)) + 1j * rng.integers(1, 99, (24, 20, 16))).astype(np.complex64)).cuda()
views = {'plain': z, 'conj': z.conj(), 'imag of conj': z.conj().imag, 'negated': torch._neg_view(z), 'both': torch._neg_view(z.conj()),
         'conj, permuted': z.conj().permute(2, 0, 1), 'conj, part': z.conj()[::2, 1:9, ::3], 'imag of conj, part': z.conj().imag[::2, 1:9, ::3],
         'conj, repeated': z.conj()[:, :, :1].expand(24, 20, 16), 'both, part': torch._neg_view(z.conj())[1::2, :, 3:]}
want = {k: v.resolve_conj().resolve_neg().cpu().numpy() for k, v in views.items()}
marked = {k: (v.is_conj(), v.is_neg()) for k, v in views.items()}
assert marked['conj'] == (True, False) and marked['imag of conj'] == (False, True) and marked['both'] == (True, True), marked
s = torch.cuda.Stream()
torch.cuda.synchronize()
if own:
    cu, c = ctypes.CDLL('libcuda.so.1'), ctypes.c_void_p()
    assert not cu.cuCtxCreate_v2(ctypes.byref(c), 0, 0)
bad = []
for k, v in views.items():
    for given in (False, True):
        for into in (None, np.complex128 if v.is_complex() else np.float64):
            w, on = os.path.join(d, 'marks.zarr'), {'stream': s} if given else {}
            try:
                if into is None:
                    cppzarr.write_zarr(w, v, chunks=[8, 8, 8], **on)
                else:
                    w = os.path.join(d, f'marks_{np.dtype(into).name}_{len(bad)}_{abs(hash((k, given)))}.zarr')
                    cppzarr.create_zarr(w, v.shape, into, chunks=[8, 8, 8])
                    cppzarr.write_zarr(w, v, [0, 0, 0], list(v.shape), **on)
                r = 'right' if np.array_equal(cppzarr.read_zarr(w), want[k]) else 'WRONG'
            except Exception as e:
                r = f'{type(e).__name__}: {str(e)[:80]}'
            if r != 'right':
                bad.append([k, 'stream' if given else '', 'converted' if into else '', r])
f = os.path.join(d, 'marks_out.zarr')
for k in ('conj', 'imag of conj', 'both'):
    v = views[k]
    cppzarr.write_zarr(f, np.zeros(tuple(v.shape), np.complex64 if v.is_complex() else np.float32), chunks=[8, 8, 8])
    try:
        cppzarr.read_zarr(f, out=v)
        bad.append(['out', k, 'read'])
    except Exception as e:
        if 'conjugated or negated view' not in str(e):
            bad.append(['out', k, str(e)[:80]])
print(json.dumps(bad))
"""
    bad = {}
    for case in ('primary', 'own'):
        r = subprocess.run([sys.executable, '-c', code, tmp, case], capture_output=True, text=True, timeout=300)
        try:
            got = json.loads(r.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            got = r.stderr[-300:]
        if got != []:
            bad[case] = got
    print(f"GPU writes of tensors marked conjugated or negated  {'OK' if not bad else f'FAIL {bad}'}")
    return not bad


def test_gpu_copy_after_stream(tmp, libs):
    """Writes given stream=, of data that is copied or converted first, while work on that stream is what fills the data (a slow kernel): the
    file gets the values of after that work, three times in a row (the copy went on the library's current stream without waiting for it, and
    could give the values of before, without an error). And data in PyTorch's expandable segments, for which the driver names no CUDA context,
    in a program that has a context of its own current."""
    code = r"""
import ctypes, json, os, sys, time
import numpy as np, cppzarr
d, lib = sys.argv[1:3]
x = np.ascontiguousarray((np.arange(48 ** 3, dtype=np.uint32) * 7 % 30011 + 1).astype(np.int16).reshape(48, 48, 48))
bad, ran, i = [], 0, 0
def check(name, a, want, fill, **on):
    global ran, i
    for turn in range(3):
        i += 1
        w = os.path.join(d, f'after_{lib}_{i}.zarr')
        if 'converted' in name:
            cppzarr.create_zarr(w, want.shape, np.float64, chunks=[16, 16, 16])
        pending = fill()
        try:
            if 'converted' in name:
                cppzarr.write_zarr(w, a, [0, 0, 0], list(want.shape), **on)
            else:
                cppzarr.write_zarr(w, a, chunks=[16, 16, 16], **on)
            r = 'right' if np.array_equal(cppzarr.read_zarr(w), want) else 'OLD OR WRONG VALUES'
        except Exception as e:
            r = f'{type(e).__name__}: {str(e)[:90]}'
        ran += 1
        if r != 'right' or not pending:
            bad.append([name, turn, r, 'the work was queued' if pending else 'THE WORK HAD ENDED'])
if lib == 'cupy':
    import cupy
    late = cupy.RawKernel('''extern "C" __global__ void late(const short* a, short* b, long long n, long long t) {
        long long s = clock64(); while (clock64() - s < t); for (long long i = 0; i < n; ++i) b[i] = a[i]; }''', 'late')
    q = cupy.zeros(8, np.int16)
    late((1,), (1,), (q, q, 8, 1))
    filled, full = cupy.asarray(x), cupy.zeros_like(cupy.asarray(x))
    swapped = full.view('>i2')
    for kind, s in (('a non-blocking stream', cupy.cuda.Stream(non_blocking=True)), ('a blocking stream', cupy.cuda.Stream()), ('the per-thread stream', cupy.cuda.Stream.ptds)):
        for name, a, want in (('reversed', full[:, ::-1], x[:, ::-1]), ('big-endian', swapped, x.byteswap()), ('plain', full, x), ('converted', full, x), ('reversed, converted', full[::-1], x[::-1])):
            for now in ('', ', another stream current'):
                (cupy.cuda.Stream(non_blocking=True) if now else cupy.cuda.Stream.null).use()
                def fill():
                    full.fill(0)
                    cupy.cuda.get_current_stream().synchronize()
                    late((1,), (1,), (filled, full, x.size, 200_000_000), stream=s)
                    return not s.done
                check(f'{name}, {kind}{now}', a, want, fill, stream=s)
else:
    import torch
    if lib == 'expandable':
        cu, c = ctypes.CDLL('libcuda.so.1'), ctypes.c_void_p()
    m = torch.rand(4096, 4096, device='cuda')
    filled = torch.from_numpy(x).cuda()
    full, column = torch.zeros_like(filled), torch.zeros_like(filled[:, :1])
    z = torch.zeros(48, 48, 48, dtype=torch.complex64, device='cuda')
    torch.mm(m, m)
    s = torch.cuda.Stream()
    zx = (x + 2j * x).astype(np.complex64)
    zfilled = torch.from_numpy(zx).cuda()
    for name, a, want, to, of in (('repeated', column.expand(48, 48, 48), np.repeat(x[:, :1], 48, axis=1), column, filled[:, :1]), ('plain', full, x, full, filled), ('strided', full[::2, :, 1:9], x[::2, :, 1:9], full, filled),
                                  ('converted', full, x, full, filled), ('conjugated', z.conj(), np.conj(zx), z, zfilled), ('negated', z.conj().imag, -zx.imag, z, zfilled)):
        for now in ('', ', another stream current'):
            if lib == 'expandable':
                # (nothing queued: the program's own context current)
                to.copy_(of)
                torch.cuda.synchronize()
                if not c.value:
                    cu.cuPointerGetAttribute(ctypes.byref(c), 1, ctypes.c_uint64(full.data_ptr()))
                    named = c.value
                    assert not cu.cuCtxCreate_v2(ctypes.byref(c), 0, 0)
                    first = ctypes.c_void_p()
                    assert not cu.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p())) and not cu.cuCtxGetCurrent(ctypes.byref(first))
                cu.cuCtxSetCurrent(c)
                check(f'{name}, expandable segments', a, want, lambda: True)
                cu.cuCtxSetCurrent(first)
                continue
            torch.cuda.set_stream(torch.cuda.Stream() if now else torch.cuda.default_stream())
            def fill():
                to.zero_()
                torch.cuda.current_stream().synchronize()
                with torch.cuda.stream(s):
                    for _ in range(25):
                        torch.mm(m, m)
                    to.copy_(of)
                return not s.query()
            # (once before: what the first one makes, memory among it, can take until its work has ended)
            fill()
            torch.cuda.synchronize()
            check(name + now, a, want, fill, stream=s)
    if lib == 'expandable' and named:
        print('(the driver names a context for this memory)', file=sys.stderr)
    # (the per-thread default stream, which PyTorch has none for)
    if lib == 'torch':
        torch.cuda.set_stream(torch.cuda.default_stream())
        full.copy_(filled)
        torch.cuda.synchronize()
        for name, a, want in (('repeated', full[:, :1].expand(48, 48, 48), np.repeat(x[:, :1], 48, axis=1)), ('converted', full.float(), x)):
            check(name + ', stream=2', a, want, lambda: True, stream=2)
        if 'cupy' in sys.modules:
            bad.append('CuPy imported')
print(json.dumps([ran, bad]))
"""
    wrong, ran = {}, 0
    for lib in [l for l in ('cupy', 'torch') if l in libs] + (['expandable'] if 'torch' in libs else []):
        env = dict(os.environ, **({'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'} if lib == 'expandable' else {}))
        r = subprocess.run([sys.executable, '-c', code, tmp, lib], capture_output=True, text=True, timeout=600, env=env)
        try:
            n, bad = json.loads(r.stdout.strip().splitlines()[-1])
            ran += n
        except (ValueError, IndexError):
            bad = r.stderr[-300:]
        if bad:
            wrong[lib] = bad
    print(f"GPU writes of data copied first go after the work on stream= ({ran} writes)  {'OK' if ran and not wrong else f'FAIL {wrong}'}")
    return bool(ran) and not wrong


def test_gpu_copy_in_other_block(tmp, libs):
    """Writes of data that is copied first, all in the GPU's primary context, where the pool of CuPy or PyTorch has kept blocks of memory from
    when the program had a CUDA context of its own current, and puts the copy into one: the file gets the copy's values, while the work that
    fills the data is still queued before it, on the default stream, a current one and one given (the library waited on the default stream of
    the block's context, which doesn't follow the copy, so the file got what the block had held before, without an error; and it could not use
    a stream given). A write given a stream that is being captured is refused, and one while a stream of the block's context is, as its default
    stream can't be used then; the captures end well."""
    code = r"""
import ctypes, json, os, sys
import numpy as np, cppzarr, cppzarr.cppzarrwrappers as wr
d, lib = sys.argv[1:3]
cu, V, U = ctypes.CDLL('libcuda.so.1'), ctypes.c_void_p, ctypes.c_uint64
x = np.ascontiguousarray((np.arange(256 ** 3, dtype=np.uint32) * 7 % 30011 + 1).astype(np.int16).reshape(256, 256, 256))
z = (x[:, :, ::2] + 2j * x[:, :, 1::2]).astype(np.complex64)
bad, ran, own, first, blocking = [], 0, V(), V(), V()
def ck(r):
    assert not r, r
def current():
    c = V()
    ck(cu.cuCtxGetCurrent(ctypes.byref(c)))
    return c.value
def context_of(ptr):
    c = V()
    ck(cu.cuPointerGetAttribute(ctypes.byref(c), 1, U(ptr)))
    return c.value
if lib == 'cupy':
    import cupy
    late = cupy.RawKernel('''extern "C" __global__ void late(const short* a, short* b, long long n, long long t) {
        long long s = clock64(); while (clock64() - s < t); for (long long i = 0; i < n; ++i) b[i] = a[i]; }''', 'late')
    filled, full = cupy.asarray(x), cupy.zeros_like(cupy.asarray(x))
    late((1,), (1,), (filled, full, 8, 1))
    cases = [('reversed', full[:, ::-1], x[:, ::-1]), ('big-endian', full.view('>i2'), x.byteswap())]
    default, s, handle = cupy.cuda.Stream.null, cupy.cuda.Stream(non_blocking=True), lambda s: s.ptr
    empty, clear, ptr = lambda n: cupy.empty(n, np.uint8), cupy.get_default_memory_pool().free_all_blocks, lambda a: a.data.ptr
    use = lambda s: s.use()
    def fill(s):
        full.fill(0)
        cupy.cuda.get_current_stream().synchronize()
        late((1,), (1,), (filled, full, 8, 400_000_000), stream=s)
        late((1,), (1,), (filled, full, x.size, 1), stream=s)
        return not s.done
else:
    import torch
    filled, zfilled, m = torch.from_numpy(x).cuda(), torch.from_numpy(z).cuda(), torch.rand(6144, 6144, device='cuda')
    full, zfull = torch.zeros_like(filled), torch.zeros_like(zfilled)
    torch.mm(m, m)
    cases = [('repeated', full[:, :1].expand(256, 256, 256), np.repeat(x[:, :1], 256, axis=1)), ('marked', zfull.conj(), np.conj(z))]
    default, s, handle = torch.cuda.default_stream(), torch.cuda.Stream(), lambda s: s.cuda_stream
    empty, clear, ptr = lambda n: torch.empty(n, dtype=torch.uint8, device='cuda'), torch.cuda.empty_cache, lambda a: a.data_ptr()
    use = torch.cuda.set_stream
    def fill(s):
        full.zero_()
        zfull.zero_()
        torch.cuda.current_stream().synchronize()
        with torch.cuda.stream(s):
            for _ in range(20):
                torch.mm(m, m)
            full.copy_(filled)
            zfull.copy_(zfilled)
        return not s.query()
ready, blocks = wr._gpu_ready, []
def noted(*args):
    a = ready(*args)
    blocks.append(context_of(ptr(a)))
    return a
wr._gpu_ready = noted
first.value = current()
ck(cu.cuCtxCreate_v2(ctypes.byref(own), 0, 0))
ck(cu.cuStreamCreate(ctypes.byref(blocking), 0))
ck(cu.cuCtxSetCurrent(first))
for on, now, given, captured in (('the default stream', default, None, None), ('a current stream', s, None, None), ('a stream given', default, s, None), ('a stream given and current', s, s, None),
                                 ('a stream given that is captured', default, s, V(handle(s))), ('a capture in the other context', default, None, blocking),
                                 ('a stream given, a capture in the other context', default, s, blocking)):
    use(now)
    fill(given or now)
    ck(cu.cuCtxSynchronize())
    for name, a, want in cases:
        for turn in range(3):
            del blocks[:]
            clear()
            ck(cu.cuCtxSetCurrent(own))
            kept = [empty(want.nbytes) for _ in range(3)]
            for b in kept:
                ck(cu.cuMemsetD8_v2(U(ptr(b)), 0x55, ctypes.c_size_t(want.nbytes)))
            ck(cu.cuCtxSynchronize())
            del kept, b
            ck(cu.cuCtxSetCurrent(first))
            w = os.path.join(d, f'block_{lib}_{ran}.zarr')
            pending = captured is not None or fill(given or now)
            if captured is not None:
                ck(cu.cuStreamBeginCapture_v2(captured, 1))
            try:
                cppzarr.write_zarr(w, a, chunks=[128, 128, 128], **({} if given is None else {'stream': given}))
                r = 'right' if np.array_equal(cppzarr.read_zarr(w), want) else 'WRONG VALUES'
            except cppzarr.GpuError as e:
                r = f'refused: {e}'
            except Exception as e:
                r = f'{type(e).__name__}: {e}'
            left = os.path.exists(w)
            if captured is not None:
                graph = V()
                ended = cu.cuStreamEndCapture(captured, ctypes.byref(graph))
                if graph.value:
                    ck(cu.cuGraphDestroy(graph))
                refused = r.startswith('refused') and ('is being captured' in r and not left if captured is not blocking else 'captured' in r)
                r = 'right' if refused and not ended else f'{r} (the capture ended with {ended}, a file: {left})'
            # (nothing may still use the blocks when the next turn frees them, also after an error)
            ck(cu.cuCtxSynchronize())
            ran += 1
            block = blocks == [own.value] or captured is not None and captured is not blocking
            if r != 'right' or not pending or not block or current() != first.value:
                bad.append([name, on, turn, r[:250], 'the work was queued' if pending else 'THE WORK HAD ENDED', 'in such a block' if block else 'IN NO SUCH BLOCK', current() == first.value])
print(json.dumps([ran, bad]))
"""
    wrong, ran = {}, 0
    for lib in [l for l in ('cupy', 'torch') if l in libs]:
        r = subprocess.run([sys.executable, '-c', code, tmp, lib], capture_output=True, text=True, timeout=600)
        try:
            n, bad = json.loads(r.stdout.strip().splitlines()[-1])
            ran += n
        except (ValueError, IndexError):
            bad = r.stderr[-300:]
        if bad:
            wrong[lib] = bad
    print(f"GPU writes of data copied into a block of memory of another CUDA context ({ran} writes)  {'OK' if ran and not wrong else f'FAIL {wrong}'}")
    return bool(ran) and not wrong


if __name__ == "__main__":
    main()
