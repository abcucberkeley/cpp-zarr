function test_matlab(mexDir)
% Smoke test for the compiled MATLAB mex files: write small random volumes,
% read them back, and check the data survives the round trip. Also checks a
% bounding-box (region) read, createZarrFile, Zarr v3 writing and
% convertZarrToV3. Errors (non-zero exit under `matlab -batch`) on any failure so
% Jenkins fails the build.
%
% With no argument it auto-detects the platform's mex folder (matching the
% compile_*.m scripts), so Jenkins can call it quote-free right after compiling:
%   matlab -batch "compile_createZarrFile;compile_parallelReadZarr;compile_parallelWriteZarr;compile_convertZarrToV3;addpath ../tests;test_matlab;exit"
% Or pass an explicit folder: test_matlab('../linux')
    if nargin < 1
        if ispc
            mexDir = '../windows';
        elseif ismac
            if strcmp(computer, 'MACI64')
                mexDir = '../mac';
            else
                mexDir = '../macArm';
            end
        else
            mexDir = '../linux';
        end
    end
    addpath(mexDir);

    tmp = tempname;
    mkdir(tmp);
    cleanup = onCleanup(@() rmdir(tmp, 's')); %#ok<NASGU>

    rng(1234567);
    sz = [40 24 18];                       % d0, d1, d2
    types = {'uint8','int8','uint16','int16','uint32','int32','uint64','int64','single','double'};
    dtypes = {'<u1','<i1','<u2','<i2','<u4','<i4','<u8','<i8','<f4','<f8'};

    for k = 1:numel(types)
        t = types{k};
        if any(strcmp(t, {'single','double'}))
            data = cast((rand(sz) - 0.5) * 1000, t);
        elseif t(1) == 'u'
            data = cast(randi([0 200], sz), t);
        else
            data = cast(randi([-100 100], sz), t);   % negatives exercise signed types
        end

        f = fullfile(tmp, ['rt_' t '.zarr']);
        parallelWriteZarr(f, data);

        back = parallelReadZarr(f);
        assert(isa(back, t),            'dtype mismatch for %s: got %s', t, class(back));
        assert(isequal(size(back), sz), 'size mismatch for %s', t);
        assert(isequal(back, data),     'round-trip data mismatch for %s', t);

        % Bounding-box (region) read: 1-indexed [x0 y0 z0 x1 y1 z1], first half of d0.
        h = floor(sz(1)/2);
        sub = parallelReadZarr(f, 'bbox', [1 1 1 h sz(2) sz(3)]);
        assert(isequal(sub, data(1:h, :, :)), 'region read mismatch for %s', t);

        % A non-default compressor should also round trip.
        fz = fullfile(tmp, ['rt_' t '_zstd.zarr']);
        parallelWriteZarr(fz, data, 'cname', 'zstd');
        assert(isequal(parallelReadZarr(fz), data), 'zstd round-trip mismatch for %s', t);

        % C order: createZarrFile sets the order, then bbox writes go through the
        % C-order writer and reads through the C-order reader. The second write is
        % a box that is not chunk-aligned; the data around it must be kept.
        fcz = fullfile(tmp, ['rt_' t '_C.zarr']);
        createZarrFile(fcz, 'shape', sz, 'dtype', dtypes{k}, 'chunks', [16 16 16], 'order', 'C');
        parallelWriteZarr(fcz, data, 'bbox', [1 1 1 sz]);
        assert(isequal(parallelReadZarr(fcz), data), 'C-order round-trip mismatch for %s', t);
        box = [6 4 3 29 13 11];
        patch = data(box(1):box(4), box(2):box(5), box(3):box(6)) + 1;
        parallelWriteZarr(fcz, patch, 'bbox', box);
        expect = data;
        expect(box(1):box(4), box(2):box(5), box(3):box(6)) = patch;
        assert(isequal(parallelReadZarr(fcz), expect), 'C-order bbox write mismatch for %s', t);

        fprintf('PASS  %s\n', t);
    end

    % Data types beyond MATLAB's numeric classes: logical arrays are bool, complex
    % single and double are complex64 and complex128, and float16 and bfloat16 arrays
    % (the dtype option) read as single. Data is converted to an array's data type as
    % MATLAB converts between classes.
    m = rand(sz) > 0.5;
    fb = fullfile(tmp, 'rt_logical.zarr');
    parallelWriteZarr(fb, m);
    meta = jsondecode(fileread(fullfile(fb, '.zarray')));
    b = parallelReadZarr(fb);
    assert(strcmp(meta.dtype, '|b1') && isa(b, 'logical') && isequal(b, m), 'logical round trip mismatch');
    parallelWriteZarr(fb, ~m(5:20, 3:9, 2:7), 'bbox', [5 3 2 20 9 7]);
    m(5:20, 3:9, 2:7) = ~m(5:20, 3:9, 2:7);
    assert(isequal(parallelReadZarr(fb), m), 'logical bbox write mismatch');
    for cls = {'single', 'double'}
        c = complex(cast((rand(sz) - 0.5) * 1000, cls{1}), cast((rand(sz) - 0.5) * 1000, cls{1}));
        for fmt = [2 3]
            fc = fullfile(tmp, sprintf('rt_complex_%s_v%d.zarr', cls{1}, fmt));
            parallelWriteZarr(fc, c, 'zarr_format', fmt, 'chunks', [16 16 16]);
            b = parallelReadZarr(fc);
            assert(isa(b, cls{1}) && ~isreal(b) && isequal(b, c), 'complex %s v%d round trip mismatch', cls{1}, fmt);
            assert(isequal(parallelReadZarr(fc, 'bbox', [3 2 1 30 20 9]), c(3:30, 2:20, 1:9)), 'complex %s bbox read mismatch', cls{1});
            % real data into a complex array (imaginary part 0), and a C-order array
            parallelWriteZarr(fc, real(c(1:10, 1:5, 1:3)), 'bbox', [1 1 1 10 5 3]);
            e = c;  e(1:10, 1:5, 1:3) = complex(real(c(1:10, 1:5, 1:3)), 0);
            assert(isequal(parallelReadZarr(fc), e), 'real data into complex %s array mismatch', cls{1});
        end
        fcc = fullfile(tmp, ['rt_complex_' cls{1} '_C.zarr']);
        createZarrFile(fcc, 'shape', sz, 'dtype', ['complex' num2str(64 * (1 + strcmp(cls{1}, 'double')))], 'chunks', [16 16 16], 'order', 'C');
        parallelWriteZarr(fcc, c, 'bbox', [1 1 1 sz]);
        assert(isequal(parallelReadZarr(fcc), c), 'C-order complex %s mismatch', cls{1});
    end
    % float16 and bfloat16: values they hold exactly, written from single or double
    for spec = {{'float16', '<f2', single(randi([-1000 1000], sz)) / 4}, {'bfloat16', 'bfloat16', single(randi([-100 100], sz))}}
        [name, dt, v] = spec{1}{:};
        fh = fullfile(tmp, ['rt_' name '.zarr']);
        parallelWriteZarr(fh, v, 'dtype', name, 'chunks', [16 16 16]);
        meta = jsondecode(fileread(fullfile(fh, '.zarray')));
        b = parallelReadZarr(fh);
        assert(strcmp(meta.dtype, dt) && isa(b, 'single') && isequal(b, v), '%s round trip mismatch', name);
        parallelWriteZarr(fh, double(v(1:10, 1:5, 1:3)) * 2, 'bbox', [1 1 1 10 5 3]);
        v(1:10, 1:5, 1:3) = v(1:10, 1:5, 1:3) * 2;
        assert(isequal(parallelReadZarr(fh), v), '%s bbox write mismatch', name);
        fh3 = fullfile(tmp, ['rt_' name '_v3.zarr']);
        parallelWriteZarr(fh3, v, 'dtype', name, 'zarr_format', 3, 'chunk_shape', [8 8 8], 'chunks', [16 16 16]);
        meta = jsondecode(fileread(fullfile(fh3, 'zarr.json')));
        assert(strcmp(meta.data_type, name) && isequal(parallelReadZarr(fh3), v), '%s v3 sharded mismatch', name);
    end
    % rounding to float16 (ties to even; too big for float16 is Inf) and to bfloat16
    fr = fullfile(tmp, 'rt_float16_rounding.zarr');
    parallelWriteZarr(fr, [1 + 2^-11, 1 + 3 * 2^-11, 65519, 65520, -1e10, 2^-25, 1.5 * 2^-25, NaN], 'dtype', 'f2');
    assert(isequaln(parallelReadZarr(fr), single([1, 1 + 2^-9, 65504, Inf, -Inf, 0, 2^-24, NaN])), 'float16 rounding mismatch');
    parallelWriteZarr(fr, [1 + 2^-8, 1 + 3 * 2^-8, 3e38], 'dtype', 'bfloat16');
    % (3e38 rounds to bfloat16 0x7f62)
    assert(isequal(parallelReadZarr(fr), [single(1), single(1 + 2^-6), typecast(uint32(hex2dec('7f62')) * 65536, 'single')]), ...
           'bfloat16 rounding mismatch');
    % into an existing integer array, as MATLAB converts: halves away from zero,
    % saturated, NaN to 0
    fu = fullfile(tmp, 'convert_uint8.zarr');
    createZarrFile(fu, 'shape', [1 7], 'dtype', 'uint8', 'chunks', [1 7]);
    x = [-3.5 0.5 1.5 2.49 300 NaN Inf];
    parallelWriteZarr(fu, x, 'bbox', [1 1 1 7]);
    assert(isequal(parallelReadZarr(fu), uint8(x)), 'double into uint8 array mismatch');
    fi = fullfile(tmp, 'convert_int16.zarr');
    createZarrFile(fi, 'shape', [1 4], 'dtype', 'i2', 'chunks', [1 4]);
    y = int32([40000 -40000 7 -7]);
    parallelWriteZarr(fi, y, 'bbox', [1 1 1 4]);
    assert(isequal(parallelReadZarr(fi), int16(y)), 'int32 into int16 array mismatch');
    % refused: complex data into a real array, and a dtype other than an existing array's
    for bad = {{fu, complex(1:7, 1), {}}, {fu, 1:7, {'dtype', 'single'}}}
        try
            parallelWriteZarr(bad{1}{1}, bad{1}{2}, 'bbox', [1 1 1 7], bad{1}{3}{:});
            refused = false;
        catch
            refused = true;
        end
        assert(refused, 'a write that should be refused was not');
    end
    fprintf('PASS  logical, complex, float16 and bfloat16\n');

    % N-dimensional arrays. 2D data is a true 2D array; the old 3D-style
    % arguments (3-value chunks, 6-value bbox) still work on it.
    a2 = cast(randi([0 200], [70 45]), 'uint16');
    f2 = fullfile(tmp, 'nd2.zarr');
    parallelWriteZarr(f2, a2, 'chunks', [32 16 99]);
    meta = jsondecode(fileread(fullfile(f2, '.zarray')));
    assert(isequal(meta.shape(:)', [70 45]) && isequal(meta.chunks(:)', [32 16]), '2D metadata mismatch');
    assert(isequal(parallelReadZarr(f2), a2), '2D round-trip mismatch');
    assert(isequal(parallelReadZarr(f2, 'bbox', [3 5 40 30]), a2(3:40, 5:30)), '2D bbox read mismatch');
    assert(isequal(parallelReadZarr(f2, 'bbox', [3 5 1 40 30 1]), a2(3:40, 5:30)), '2D 6-value bbox read mismatch');
    p = a2(10:50, 7:40) + 1;
    parallelWriteZarr(f2, p, 'bbox', [10 7 50 40]);
    e2 = a2; e2(10:50, 7:40) = p;
    assert(isequal(parallelReadZarr(f2), e2), '2D bbox write mismatch');
    parallelWriteZarr(f2, p - 1, 'bbox', [10 7 1 50 40 1]);
    assert(isequal(parallelReadZarr(f2), a2), '2D 6-value bbox write mismatch');
    % a 2D region written into a [m n 1] array (how 2D data used to be stored)
    f21 = fullfile(tmp, 'nd2_as3d.zarr');
    createZarrFile(f21, 'shape', [70 45 1], 'dtype', '<u2', 'chunks', [32 16 1]);
    parallelWriteZarr(f21, a2, 'bbox', [1 1 70 45]);
    assert(isequal(parallelReadZarr(f21), a2), '2D region into [m n 1] array mismatch');
    fprintf('PASS  2D\n');

    % The compression level: written to the metadata and used (level 0 stores the
    % data uncompressed); a region written into an existing array keeps its level
    a3 = cast(repmat((1:40)', [1 30 20]) + randi([0 3], [40 30 20]), 'uint16');
    sizes = zeros(1, 3);
    levels = [0 1 9];
    for k = 1:numel(levels)
        fl = fullfile(tmp, sprintf('clevel_%d.zarr', levels(k)));
        parallelWriteZarr(fl, a3, 'cname', 'zstd', 'clevel', levels(k));
        meta = jsondecode(fileread(fullfile(fl, '.zarray')));
        assert(meta.compressor.clevel == levels(k), 'clevel %d not in the metadata', levels(k));
        assert(isequal(parallelReadZarr(fl), a3), 'clevel %d round-trip mismatch', levels(k));
        files = dir(fullfile(fl, '**', '*'));
        sizes(k) = sum([files(~[files.isdir]).bytes]);
    end
    assert(sizes(1) > sizes(2) && sizes(1) > sizes(3), 'clevel 0 did not store the data uncompressed');
    fg = fullfile(tmp, 'clevel_gzip.zarr');
    parallelWriteZarr(fg, a3, 'cname', 'gzip', 'clevel', uint8(3));
    meta = jsondecode(fileread(fullfile(fg, '.zarray')));
    assert(meta.compressor.level == 3, 'gzip level not in the metadata');
    assert(isequal(parallelReadZarr(fg), a3), 'gzip clevel round-trip mismatch');
    parallelWriteZarr(fl, a3(1:10, :, :) + 1, 'bbox', [1 1 1 10 30 20], 'clevel', 2);
    meta = jsondecode(fileread(fullfile(fl, '.zarray')));
    assert(meta.compressor.clevel == 9, 'a region write changed the array''s clevel');
    e3 = a3; e3(1:10, :, :) = a3(1:10, :, :) + 1;
    assert(isequal(parallelReadZarr(fl), e3), 'region write with clevel mismatch');
    bad = {-1, 10, 1.5, 'a', [1 2]};
    for k = 1:numel(bad)
        rejected = false;
        try
            parallelWriteZarr(fullfile(tmp, 'clevel_bad.zarr'), a3, 'clevel', bad{k});
        catch e
            rejected = strcmp(e.identifier, 'zarr:inputError');
        end
        assert(rejected, 'clevel %s was not rejected', mat2str(bad{k}));
        rejected = false;
        try
            createZarrFile(fullfile(tmp, 'clevel_bad2.zarr'), 'clevel', bad{k});
        catch e
            rejected = strcmp(e.identifier, 'zarr:inputError');
        end
        assert(rejected, 'createZarrFile accepted clevel %s', mat2str(bad{k}));
    end
    fprintf('PASS  clevel\n');

    % threads sets a call's thread count (0 or [] for the default) and leaves MATLAB's
    % own setting as it was. The stored bytes are the same at any count, also when one
    % chunk is compressed by several of blosc's threads (lz4 at level 1: small blocks)
    a4 = cast(randi([0 1000], [64 64 64]), 'uint16');
    before = maxNumCompThreads;
    counts = {1, 8, 8, 8, 0, []};
    for k = 1:numel(counts)
        ft = fullfile(tmp, sprintf('threads_%d.zarr', k));
        parallelWriteZarr(ft, a4, 'chunks', [64 64 64], 'cname', 'lz4', 'clevel', 1, 'threads', counts{k});
        assert(maxNumCompThreads == before, 'threads %s changed maxNumCompThreads', mat2str(counts{k}));
        assert(isequal(parallelReadZarr(ft, 'threads', counts{k}), a4), 'threads %s round-trip mismatch', mat2str(counts{k}));
        assert(isequal(parallelReadZarr(ft, 'bbox', [5 6 7 60 50 33], 'threads', counts{k}), a4(5:60, 6:50, 7:33)), ...
               'threads %s bbox read mismatch', mat2str(counts{k}));
        fid = fopen(fullfile(ft, '0', '0', '0'), 'r');
        stored = fread(fid, Inf, 'uint8=>uint8');
        fclose(fid);
        if k == 1
            ref = stored;
        else
            assert(isequal(stored, ref), 'threads %s stored other bytes than one thread', mat2str(counts{k}));
        end
    end
    bad = {-1, 1.5, 'a', [1 2]};
    for k = 1:numel(bad)
        rejected = false;
        try
            parallelWriteZarr(fullfile(tmp, 'threads_bad.zarr'), a4, 'threads', bad{k});
        catch e
            rejected = strcmp(e.identifier, 'zarr:inputError');
        end
        assert(rejected, 'threads %s was not rejected by parallelWriteZarr', mat2str(bad{k}));
        rejected = false;
        try
            parallelReadZarr(ft, 'threads', bad{k});
        catch e
            rejected = strcmp(e.identifier, 'zarr:inputError');
        end
        assert(rejected, 'threads %s was not rejected by parallelReadZarr', mat2str(bad{k}));
    end
    assert(maxNumCompThreads == before, 'a rejected threads value changed maxNumCompThreads');
    fprintf('PASS  threads\n');

    for nd = [4 5]
        sz = [9 7 6 5 4];  sz = sz(1:nd);
        ch = [4 3 4 2 3];  ch = ch(1:nd);
        a = cast(randi([0 200], sz), 'uint16');
        lo = 2 * ones(1, nd);  hi = sz - 1;
        idx = arrayfun(@(d) lo(d):hi(d), 1:nd, 'UniformOutput', false);
        for order = {'F', 'C'}
            f = fullfile(tmp, sprintf('nd%d_%s.zarr', nd, order{1}));
            if order{1} == 'F'
                parallelWriteZarr(f, a, 'chunks', ch);
            else
                createZarrFile(f, 'shape', sz, 'dtype', '<u2', 'chunks', ch, 'order', 'C');
                parallelWriteZarr(f, a, 'bbox', [ones(1, nd) sz]);
            end
            assert(isequal(parallelReadZarr(f), a), '%dD %s round-trip mismatch', nd, order{1});
            assert(isequal(parallelReadZarr(f, 'bbox', [lo hi]), a(idx{:})), '%dD %s bbox read mismatch', nd, order{1});
            p = a(idx{:}) + 1;
            parallelWriteZarr(f, p, 'bbox', [lo hi]);
            e = a;  e(idx{:}) = p;
            assert(isequal(parallelReadZarr(f), e), '%dD %s bbox write mismatch', nd, order{1});
        end
        % default chunks: 256 on the first three axes, 1 after
        fdef = fullfile(tmp, sprintf('nd%d_default.zarr', nd));
        parallelWriteZarr(fdef, a);
        meta = jsondecode(fileread(fullfile(fdef, '.zarray')));
        assert(isequal(meta.chunks(:)', [256 256 256 ones(1, nd - 3)]), '%dD default chunks mismatch', nd);
        assert(isequal(parallelReadZarr(fdef), a), '%dD default-chunk round-trip mismatch', nd);
        fprintf('PASS  %dD\n', nd);
    end

    % A 0-dimensional array (scalar): created with an empty shape, read as 1x1
    f0 = fullfile(tmp, 'nd0.zarr');
    createZarrFile(f0, 'shape', [], 'dtype', '<f8');
    meta = jsondecode(fileread(fullfile(f0, '.zarray')));
    assert(isempty(meta.shape), '0-D metadata mismatch');
    assert(isequal(parallelReadZarr(f0), 0), '0-D read mismatch');
    parallelWriteZarr(f0, 3.25, 'bbox', [1 1]);
    assert(isequal(parallelReadZarr(f0), 3.25), '0-D write mismatch');
    fprintf('PASS  0D\n');

    % Many dimensions (70), with partial chunks and a region read
    sz70 = ones(1, 70);  sz70([3 36 67 70]) = [5 3 4 6];
    ch70 = ones(1, 70);  ch70([3 36 67 70]) = [2 2 3 4];
    a70 = cast(randi([0 200], sz70), 'uint16');
    f70 = fullfile(tmp, 'nd70.zarr');
    parallelWriteZarr(f70, a70, 'chunks', ch70);
    assert(isequal(parallelReadZarr(f70), a70), '70-D round-trip mismatch');
    lo = ones(1, 70);  hi = sz70;  lo(3) = 2;  hi(70) = 5;
    idx = arrayfun(@(d) lo(d):hi(d), 1:70, 'UniformOutput', false);
    assert(isequal(parallelReadZarr(f70, 'bbox', [lo hi]), a70(idx{:})), '70-D bbox read mismatch');
    fprintf('PASS  70D\n');

    % 1D arrays read back as column vectors
    f1 = fullfile(tmp, 'nd1.zarr');
    createZarrFile(f1, 'shape', 100, 'dtype', '<u2', 'chunks', 32);
    v = cast((1:100)', 'uint16');
    parallelWriteZarr(f1, v, 'bbox', [1 100]);
    assert(isequal(parallelReadZarr(f1), v), '1D round-trip mismatch');
    assert(isequal(parallelReadZarr(f1, 'bbox', [11 50]), v(11:50)), '1D bbox read mismatch');
    fprintf('PASS  1D\n');

    % Sharding (chunk_shape): round trip, crop writes across shards (with and without
    % temporary files), and a rewrite with all zeros, in both orders; shards in
    % subfolders; and a non-sharded rewrite with all zeros (old chunks must not
    % survive it)
    a = cast(randi([1 200], [70 45 33]), 'uint16');
    for order = {'F', 'C'}
        fs = fullfile(tmp, ['shard_' order{1} '.zarr']);
        createZarrFile(fs, 'shape', size(a), 'dtype', '<u2', 'chunks', [32 32 20], 'chunk_shape', [16 16 10], 'order', order{1});
        parallelWriteZarr(fs, a, 'bbox', [1 1 1 size(a)]);
        assert(isequal(parallelReadZarr(fs), a), 'sharded %s round-trip mismatch', order{1});
        p = a(6:61, 8:40, 4:29) + 1;
        parallelWriteZarr(fs, p, 'bbox', [6 8 4 61 40 29]);
        e = a;  e(6:61, 8:40, 4:29) = p;
        assert(isequal(parallelReadZarr(fs), e), 'sharded %s crop write mismatch', order{1});
        p = a(3:50, 20:44, 2:15) + 2;
        parallelWriteZarr(fs, p, 'bbox', [3 20 2 50 44 15], 'uuid', 0);
        e(3:50, 20:44, 2:15) = p;
        assert(isequal(parallelReadZarr(fs), e), 'sharded %s crop write without uuid mismatch', order{1});
        parallelWriteZarr(fs, zeros(size(a), 'uint16'), 'bbox', [1 1 1 size(a)]);
        assert(~any(parallelReadZarr(fs), 'all'), 'sharded %s zero rewrite mismatch', order{1});
    end
    fsub = fullfile(tmp, 'shard_subfolders.zarr');
    createZarrFile(fsub, 'shape', size(a), 'dtype', '<u2', 'chunks', [16 16 16], 'chunk_shape', [8 8 8], 'subfolders', [2 2 1]);
    parallelWriteZarr(fsub, a, 'bbox', [1 1 1 size(a)]);
    assert(isequal(parallelReadZarr(fsub), a), 'sharded subfolders round-trip mismatch');
    fz = fullfile(tmp, 'zero_rewrite.zarr');
    parallelWriteZarr(fz, a, 'chunks', [16 16 16]);
    parallelWriteZarr(fz, zeros(size(a), 'uint16'), 'chunks', [16 16 16]);
    assert(~any(parallelReadZarr(fz), 'all'), 'zero rewrite mismatch');
    fprintf('PASS  sharding and zero rewrites\n');

    % Zarr v3 ('zarr_format', 3): C order and c/0/0/0 chunk files by default, F order
    % when asked; sharded arrays from createZarrFile with bbox writes into them; an
    % existing array keeps its format; a v2 array converted with convertZarrToV3
    a = cast(randi([1 200], [70 45 33]), 'uint16');
    for order = {'', 'F'}
        fv = fullfile(tmp, ['v3_' order{1} '.zarr']);
        if isempty(order{1})
            parallelWriteZarr(fv, a, 'zarr_format', 3, 'chunks', [32 16 16]);
        else
            parallelWriteZarr(fv, a, 'zarr_format', 3, 'chunks', [32 16 16], 'order', order{1}, 'cname', 'gzip');
        end
        meta = jsondecode(fileread(fullfile(fv, 'zarr.json')));
        transposed = contains(fileread(fullfile(fv, 'zarr.json')), '"transpose"');
        assert(meta.zarr_format == 3 && ~isfile(fullfile(fv, '.zarray')) && isfile(fullfile(fv, 'c', '0', '0', '0')) && ...
               transposed == strcmp(order{1}, 'F'), 'v3 %s metadata mismatch', order{1});
        assert(isequal(parallelReadZarr(fv), a), 'v3 %s round-trip mismatch', order{1});
        p = a(6:61, 8:40, 4:29) + 1;
        parallelWriteZarr(fv, p, 'bbox', [6 8 4 61 40 29]);
        e = a;  e(6:61, 8:40, 4:29) = p;
        assert(isequal(parallelReadZarr(fv), e), 'v3 %s bbox write mismatch', order{1});
    end
    for order = {'C', 'F'}
        fs = fullfile(tmp, ['v3_shard_' order{1} '.zarr']);
        createZarrFile(fs, 'shape', size(a), 'dtype', '<u2', 'chunks', [32 32 20], 'chunk_shape', [16 16 10], ...
                       'order', order{1}, 'zarr_format', 3);
        parallelWriteZarr(fs, a, 'bbox', [1 1 1 size(a)]);
        assert(isequal(parallelReadZarr(fs), a), 'v3 sharded %s round-trip mismatch', order{1});
        p = a(6:61, 8:40, 4:29) + 1;
        parallelWriteZarr(fs, p, 'bbox', [6 8 4 61 40 29], 'uuid', 0);
        e = a;  e(6:61, 8:40, 4:29) = p;
        assert(isequal(parallelReadZarr(fs), e), 'v3 sharded %s crop write mismatch', order{1});
    end
    % (the last one: kept as v3 by writes and createZarrFile without zarr_format)
    parallelWriteZarr(fs, a);
    assert(isfile(fullfile(fs, 'zarr.json')) && ~isfile(fullfile(fs, '.zarray')) && isequal(parallelReadZarr(fs), a), ...
           'v3 rewrite mismatch');
    createZarrFile(fs, 'shape', [10 7 5], 'dtype', '<u2');
    assert(isfile(fullfile(fs, 'zarr.json')) && ~isfile(fullfile(fs, '.zarray')), 'v3 createZarrFile did not keep the format');
    for attempt = 1 : 4
        try
            switch attempt
                case 1, parallelWriteZarr(fs, a(1:2, 1:2, 1:2), 'bbox', [1 1 1 2 2 2], 'zarr_format', 2);
                case 2, parallelWriteZarr(fs, a, 'zarr_format', 2);
                case 3, createZarrFile(fs, 'shape', [10 7 5], 'dtype', '<u2', 'zarr_format', 2);
                case 4, parallelWriteZarr(fullfile(tmp, 'v3_bad.zarr'), a, 'zarr_format', 4);
            end
            refused = false;
        catch ME
            refused = contains(ME.message, 'Zarr v3') || contains(ME.message, 'zarr_format');
        end
        assert(refused, 'Zarr format mismatch %d was not refused', attempt);
    end
    fc2 = fullfile(tmp, 'v2_to_v3.zarr');
    parallelWriteZarr(fc2, a, 'chunks', [32 16 16]);
    fid = fopen(fullfile(fc2, '.zattrs'), 'w');  fprintf(fid, '{"units": "um"}');  fclose(fid);
    convertZarrToV3(fc2);
    meta = jsondecode(fileread(fullfile(fc2, 'zarr.json')));
    assert(~isfile(fullfile(fc2, '.zarray')) && ~isfile(fullfile(fc2, '.zattrs')) && strcmp(meta.attributes.units, 'um') && ...
           isequal(parallelReadZarr(fc2), a), 'converted array mismatch');
    p = a(3:50, 20:44, 2:15) + 2;
    parallelWriteZarr(fc2, p, 'bbox', [3 20 2 50 44 15]);
    e = a;  e(3:50, 20:44, 2:15) = p;
    assert(isequal(parallelReadZarr(fc2), e), 'converted array bbox write mismatch');
    try
        convertZarrToV3(fc2);
        refused = false;
    catch ME
        refused = contains(ME.message, 'not a Zarr v2 array');
    end
    assert(refused, 'converting a v3 array was not refused');
    % shard and inner chunk sizes on every axis of a 4D array (v2 and v3)
    a4 = cast(randi([1 200], [8 12 16 20]), 'uint16');
    for fmt = [2 3]
        f4 = fullfile(tmp, sprintf('shard4d_v%d.zarr', fmt));
        parallelWriteZarr(f4, a4, 'chunks', [4 6 8 10], 'chunk_shape', [2 3 4 5], 'zarr_format', fmt);
        if fmt == 2
            meta = jsondecode(fileread(fullfile(f4, '.zarray')));
            shardShape = meta.chunks(:)';
            innerShape = meta.codecs.configuration.chunk_shape(:)';
        else
            meta = jsondecode(fileread(fullfile(f4, 'zarr.json')));
            shardShape = meta.chunk_grid.configuration.chunk_shape(:)';
            innerShape = meta.codecs.configuration.chunk_shape(:)';
        end
        assert(isequal(shardShape, [4 6 8 10]) && isequal(innerShape, [2 3 4 5]), '4D v%d shard shapes mismatch', fmt);
        assert(isequal(parallelReadZarr(f4), a4), '4D v%d sharded round-trip mismatch', fmt);
    end
    fsub = fullfile(tmp, 'v2_subfolders.zarr');
    createZarrFile(fsub, 'shape', [70 45 33], 'dtype', '<u2', 'chunks', [16 16 16], 'subfolders', [2 2 1]);
    try
        convertZarrToV3(fsub);
        refused = false;
    catch ME
        refused = contains(ME.message, 'subfolders') && isfile(fullfile(fsub, '.zarray'));
    end
    assert(refused, 'converting an array with subfolders was not refused');
    fprintf('PASS  Zarr v3 writing and conversion\n');

    % createZarrFile writes only .zarray metadata; reading it back (no chunks on
    % disk) must return an array of the fill value (0) with the right shape/type.
    fc = fullfile(tmp, 'meta_only.zarr');
    createZarrFile(fc, 'shape', sz, 'dtype', '<u2', 'chunks', [16 16 16]);
    z = parallelReadZarr(fc);
    assert(isequal(size(z), sz) && isa(z, 'uint16') && ~any(z(:)), 'createZarrFile mismatch');
    fprintf('PASS  createZarrFile\n');

    % A missing array and metadata that cannot be read are errors MATLAB can catch: the
    % library reports them by throwing, and the mex files catch that (so this also checks
    % that an exception gets from the library to the mex files)
    for k = 1:3
        caught = '';
        try
            parallelReadZarr(fullfile(tmp, 'no_such_array.zarr'));
        catch e
            caught = e.identifier;
        end
        assert(strcmp(caught, 'zarr:zarrayError'), 'reading a missing array raised "%s", not zarr:zarrayError', caught);
    end
    fbad = fullfile(tmp, 'incomplete.zarr');
    mkdir(fbad);
    fid = fopen(fullfile(fbad, '.zarray'), 'w');
    fprintf(fid, '{"zarr_format": 2}');
    fclose(fid);
    caught = '';
    try
        parallelWriteZarr(fbad, zeros(4, 4, 4, 'uint16'), 'bbox', [1 1 1 4 4 4]);
    catch e
        caught = e.identifier;
    end
    assert(strcmp(caught, 'zarr:zarrayError'), 'writing into incomplete metadata raised "%s", not zarr:zarrayError', caught);
    fprintf('PASS  errors\n');

    % Chunks with a size of 0 (0.5 and -0.0 are cut to it) are refused (MATLAB ended, dividing by it), or too large to
    % count; a 0 in subfolders is an axis without folders, and an array with an axis of size 0 has none (they were made
    % without end)
    fz = fullfile(tmp, 'no_size.zarr');
    x = reshape(uint16(1:960), 40, 24);
    calls = {@() createZarrFile(fz, 'shape', [40 24], 'chunks', [16 0]), 'chunks must be at least 1';
             @() createZarrFile(fz, 'shape', [40 24], 'chunks', [32 32], 'chunk_shape', [0 16], 'zarr_format', 3), 'chunk_shape must be at least 1';
             @() createZarrFile(fz, 'shape', [40 24], 'chunks', [2^32 2^32]), 'too large';
             @() createZarrFile(fz, 'shape', [40 24], 'chunks', [2^40 2^40], 'chunk_shape', [16 16], 'zarr_format', 3), 'too large';
             @() parallelWriteZarr(fz, x, 'chunks', [0 16]), 'chunks must be at least 1';
             @() parallelWriteZarr(fz, x, 'bbox', [16 0]), 'bbox must be at least 1';
             @() parallelWriteZarr(fz, x, 'bbox', [2^40 2^40]), 'too large';
             @() parallelWriteZarr(fz, x, 'chunks', [0.5 16]), 'chunks must be at least 1';
             @() parallelWriteZarr(fz, x, 'chunks', [16 -0.0]), 'chunks must be at least 1';
             @() createZarrFile(fz, 'shape', [40 24], 'chunks', [16 -0.0]), 'chunks must be at least 1';
             @() createZarrFile(fz, 'shape', [40 24], 'chunks', [32 32], 'chunk_shape', [0.5 16], 'zarr_format', 3), 'chunk_shape must be at least 1';
             @() createZarrFile(fz, 'shape', [40 24], 'chunks', [32 32], 'chunk_shape', [16 -0.0], 'zarr_format', 3), 'chunk_shape must be at least 1';
             @() parallelWriteZarr(fz, x, 'chunks', [32 32], 'chunk_shape', [16 0], 'zarr_format', 3), 'chunk_shape must be at least 1'};
    for k = 1:size(calls, 1)
        caught = 'no error';
        said = '';
        try
            calls{k, 1}();
        catch e
            caught = e.identifier;
            said = e.message;
        end
        assert(strcmp(caught, 'zarr:inputError') && contains(said, calls{k, 2}), '%s: %s %s', func2str(calls{k, 1}), caught, said);
        assert(~isfolder(fz), '%s: something was written', func2str(calls{k, 1}));
    end
    % (with these the count that wrapped around is small, 8 and 384 folders, so that this test ends should the fault
    % come back)
    for call = {@() createZarrFile(fz, 'subfolders', 2^53), @() createZarrFile(fz, 'shape', [40 0 5], 'chunks', [16 16 5], 'subfolders', [1 2^53 1])}
        call{1}();
        d = dir(fz);
        assert(isfile(fullfile(fz, '.zarray')) && ~any([d.isdir] & ~ismember({d.name}, {'.', '..'})), '%s: folders were made', func2str(call{1}));
        rmdir(fz, 's');
    end
    parallelWriteZarr(fz, x, 'chunks', [16 8], 'subfolders', [0 2]);
    assert(isequal(parallelReadZarr(fz), x), 'subfolders with a 0');
    % metadata with a chunk size of 0, and with fewer chunk sizes than axes (the others are 256), too large with them
    good = regexprep(fileread(fullfile(fz, '.zarray')), '\s', '');
    for bad = {{'"chunks":[16,0]', 'has a size of 0'}, {'"chunks":[1152921504606846976]', 'is too large'}}
        text = regexprep(good, '"chunks":\[[^\]]*\]', bad{1}{1});
        assert(~strcmp(text, good));
        fid = fopen(fullfile(fz, '.zarray'), 'w');
        fprintf(fid, '%s', text);
        fclose(fid);
        for call = {@() parallelReadZarr(fz), @() parallelWriteZarr(fz, x(1:4, 1:4), 'bbox', [1 1 4 4]), @() convertZarrToV3(fz)}
            caught = 'no error';
            said = '';
            try
                call{1}();
            catch e
                caught = e.identifier;
                said = e.message;
            end
            assert(strcmp(caught, 'zarr:zarrayError') && contains(said, bad{1}{2}), 'metadata, %s: %s %s', func2str(call{1}), caught, said);
            assert(strcmp(fileread(fullfile(fz, '.zarray')), text), '%s changed the metadata', func2str(call{1}));
        end
    end
    rmdir(fz, 's');
    fprintf('PASS  chunks with a size of 0\n');

    % Options as any class gives them: sparse and uuid as logicals (1 byte, which the mex files read as an
    % 8-byte double before) or numbers of any class, and bbox, chunks and shape in integer classes or single
    % (read as doubles before: garbage); other values are refused
    z = zeros(32, 32, 10, 'uint16');
    nChunks = @(f) sum(~cellfun(@isempty, regexp({dir(f).name}, '^\d+\.\d+\.\d+$', 'once')));
    vals = {false, 0, int8(0), single(0), true, 1, uint64(1), int32(-2)};
    for k = 1:numel(vals)
        fs = fullfile(tmp, sprintf('sparse_opt_%d.zarr', k));
        parallelWriteZarr(fs, z, 'chunks', [16 16 5], 'dimension_separator', '.', 'sparse', vals{k});
        assert(nChunks(fs) == 8*(k <= 4), '''sparse'', %s (%s) wrote %d chunk files', mat2str(vals{k}), class(vals{k}), nChunks(fs));
        assert(isequal(parallelReadZarr(fs, 'sparse', vals{k}), z), '''sparse'', %s read mismatch', mat2str(vals{k}));
        fu = fullfile(tmp, sprintf('uuid_opt_%d.zarr', k));
        parallelWriteZarr(fu, a4, 'chunks', [8 8 8 8], 'uuid', vals{k});
        assert(isequal(parallelReadZarr(fu), a4), '''uuid'', %s (%s) round-trip mismatch', mat2str(vals{k}), class(vals{k}));
    end
    bad = {'yes', [true false], [], {false}, 1i};
    for k = 1:numel(bad)
        for opt = {'sparse', 'uuid'}
            caught = '';
            try
                parallelWriteZarr(fullfile(tmp, 'bad_opt.zarr'), z, opt{1}, bad{k});
            catch e
                caught = e.identifier;
            end
            assert(strcmp(caught, 'zarr:inputError'), '''%s'' given a %s (%d values) was accepted (%s)', opt{1}, class(bad{k}), numel(bad{k}), caught);
        end
        caught = '';
        try
            parallelReadZarr(fullfile(tmp, 'sparse_opt_1.zarr'), 'sparse', bad{k});
        catch e
            caught = e.identifier;
        end
        assert(strcmp(caught, 'zarr:inputError'), 'reading with ''sparse'' given a %s (%d values) was accepted (%s)', class(bad{k}), numel(bad{k}), caught);
    end
    fv = fullfile(tmp, 'vector_opts.zarr');
    parallelWriteZarr(fv, a4, 'chunks', [8 8 8 8]);
    box = [2 3 4 5 7 9 11 13];
    for cls = {'int32', 'uint64', 'single', 'uint16', 'int8'}
        b = cast(box, cls{1});
        assert(isequal(parallelReadZarr(fv, 'bbox', b), a4(2:7, 3:9, 4:11, 5:13)), 'bbox as %s mismatch', cls{1});
        fw = fullfile(tmp, ['vector_opts_' cls{1} '.zarr']);
        parallelWriteZarr(fw, a4, 'chunks', cast([8 4 8 16], cls{1}));
        meta = jsondecode(fileread(fullfile(fw, '.zarray')));
        assert(isequal(meta.chunks(:)', [8 4 8 16]) && isequal(parallelReadZarr(fw), a4), 'chunks as %s mismatch', cls{1});
        parallelWriteZarr(fw, a4(2:7, 3:9, 4:11, 5:13) + 1, 'bbox', b);
        w = a4;
        w(2:7, 3:9, 4:11, 5:13) = a4(2:7, 3:9, 4:11, 5:13) + 1;
        assert(isequal(parallelReadZarr(fw), w), 'writing with bbox as %s mismatch', cls{1});
        fc2 = fullfile(tmp, ['created_' cls{1} '.zarr']);
        shp = [40 24 18];
        createZarrFile(fc2, 'shape', cast(shp, cls{1}), 'dtype', '<u2', 'chunks', cast([16 16 16], cls{1}));
        z2 = parallelReadZarr(fc2);
        meta = jsondecode(fileread(fullfile(fc2, '.zarray')));
        assert(isequal(size(z2), shp) && ~any(z2(:)) && isequal(meta.chunks(:)', [16 16 16]), 'createZarrFile with %s options mismatch', cls{1});
    end
    caught = '';
    try
        parallelReadZarr(fv, 'bbox', 'abcdefgh');
    catch e
        caught = e.identifier;
    end
    assert(strcmp(caught, 'zarr:inputError'), 'a bbox of characters was accepted (%s)', caught);
    fprintf('PASS  options of any class\n');

    % Sparse arrays hold their nonzero values only: read as all of their elements, as every version before did,
    % the memory after those went into the file (or MATLAB crashed). Refused before anything is created or
    % changed, whatever the class, the nonzeros and the options; full(data) is written. Options likewise
    S = sparse([1 3 40], [2 5 24], [1.5 2 3], 40, 24);
    data = {S, S ~= 0, S * (1 + 2i), sparse(40, 24), sparse(40, 24) ~= 0, S(:, 2)};
    more = {{}, {'dtype', 'single'}, {'dtype', 'uint16'}, {'zarr_format', 3}};
    fn = fullfile(tmp, 'sparse_new.zarr');
    fe = fullfile(tmp, 'sparse_into.zarr');
    parallelWriteZarr(fe, reshape(1:960, 40, 24), 'chunks', [16 16]);
    held = folderBytes(fe);
    for k = 1:numel(data)
        box = [1 1 size(data{k})];
        for m = 1:numel(more)
            what = sprintf('sparse data %d with options %d', k, m);
            assertRefused(@() parallelWriteZarr(fn, data{k}, more{m}{:}), 'full(data)', what);
            assertRefused(@() parallelWriteZarr(fn, data{k}, 'bbox', box, more{m}{:}), 'full(data)', [what ', bbox']);
            assert(~exist(fn, 'dir') && ~exist(fn, 'file'), '%s: refused, but made the array', what);
            assertRefused(@() parallelWriteZarr(fe, data{k}, more{m}{:}), 'full(data)', [what ', existing array']);
            assertRefused(@() parallelWriteZarr(fe, data{k}, 'bbox', box, more{m}{:}), 'full(data)', [what ', bbox, existing array']);
            assert(isequal(folderBytes(fe), held), '%s: refused, but changed the array', what);
        end
        parallelWriteZarr(fn, full(data{k}));
        assert(isequal(parallelReadZarr(fn), full(data{k})), 'full(sparse data %d) mismatch', k);
        rmdir(fn, 's');
    end
    x = uint16(reshape(1:960, 40, 24));
    for opt = {'chunks', 'subfolders', 'chunk_shape'}
        assertRefused(@() parallelWriteZarr(fn, x, opt{1}, sparse([16 0])), [opt{1} ' cannot be a sparse array'], ['a sparse ' opt{1}]);
        assertRefused(@() createZarrFile(fn, 'shape', [40 24], opt{1}, sparse([16 0])), [opt{1} ' cannot be a sparse array'], ['createZarrFile, a sparse ' opt{1}]);
    end
    assertRefused(@() parallelWriteZarr(fn, x, 'bbox', sparse([1 1 40 24])), 'bbox cannot be a sparse array', 'writing with a sparse bbox');
    assertRefused(@() createZarrFile(fn, 'shape', sparse([40 0 24])), 'shape cannot be a sparse array', 'a sparse shape');
    assert(~exist(fn, 'dir') && ~exist(fn, 'file'), 'a sparse option was refused, but the array was made');
    assertRefused(@() parallelReadZarr(fe, 'bbox', sparse([1 1 40 24])), 'bbox cannot be a sparse array', 'reading with a sparse bbox');
    % (one true or false may be sparse, as an element of a sparse array is: false read as true at times)
    tf = [true false];
    for k = 1:200
        want = tf(1 + mod(k, 2));
        parallelWriteZarr(fn, zeros(4, 4), 'chunks', [4 4], 'dimension_separator', '.', 'sparse', sparse(want));
        assert(isfile(fullfile(fn, '0.0')) == ~want, '''sparse'', sparse(%d) read as %d', want, ~want);
        rmdir(fn, 's');
    end
    fprintf('PASS  sparse data and options are refused\n');

    % Values no size or index can be (NaN, infinite, negative, beyond 2^53), cast to any whole number before, are
    % refused in every option that takes numbers, with nothing made; a bbox start of 0 keeps its own error, and
    % fractions are cut off
    vals = {NaN, Inf, -Inf, -1, -0.5, 1e300, 2^54, single(NaN), single(Inf), int32(-5), int64(-1), intmax('uint64')};
    for k = 1:numel(vals)
        v = vals{k};
        pair = cast([16 16], class(v));
        for at = 1:2
            c = pair;
            c(at) = v;
            what = sprintf('%s %g in place %d', class(v), double(v), at);
            for opt = {'chunks', 'subfolders', 'chunk_shape'}
                assertRefused(@() parallelWriteZarr(fn, x, opt{1}, c), [opt{1} ' must be finite numbers'], [what ' of ' opt{1}]);
                assertRefused(@() createZarrFile(fn, 'shape', [40 24], opt{1}, c), [opt{1} ' must be finite numbers'], ['createZarrFile, ' what ' of ' opt{1}]);
            end
            assertRefused(@() createZarrFile(fn, 'shape', c), 'shape must be finite numbers', [what ' of shape']);
        end
        for at = 1:4
            b = cast([1 1 40 24], class(v));
            b(at) = v;
            what = sprintf('%s %g in place %d of bbox', class(v), double(v), at);
            assertRefused(@() parallelWriteZarr(fn, x, 'bbox', b), 'bbox must be finite numbers', [what ', new array']);
            assertRefused(@() parallelWriteZarr(fe, x, 'bbox', b), 'bbox must be finite numbers', [what ', existing array']);
            assertRefused(@() parallelReadZarr(fe, 'bbox', b), 'bbox must be finite numbers', [what ', read']);
        end
    end
    assertRefused(@() parallelReadZarr(fe, 'bbox', [0 1 40 24]), 'Lower bounds must be at least 1', 'reading with a bbox start of 0');
    assertRefused(@() parallelWriteZarr(fe, x, 'bbox', [1 0 40 24]), 'Lower bounds must be at least 1', 'writing with a bbox start of 0');
    for v = {NaN, single(NaN), Inf, -Inf}
        assertRefused(@() parallelReadZarr(fe, 'threads', v{1}), 'threads must be', 'reading with threads not finite');
        assertRefused(@() parallelWriteZarr(fn, x, 'threads', v{1}), 'threads must be', 'threads not finite');
        assertRefused(@() parallelWriteZarr(fn, x, 'clevel', v{1}), 'clevel must be', 'clevel not finite');
        assertRefused(@() parallelWriteZarr(fn, x, 'zarr_format', v{1}), 'zarr_format must be', 'zarr_format not finite');
        assertRefused(@() createZarrFile(fn, 'clevel', v{1}), 'clevel must be', 'createZarrFile, clevel not finite');
        assertRefused(@() createZarrFile(fn, 'zarr_format', v{1}), 'zarr_format must be', 'createZarrFile, zarr_format not finite');
    end
    assert(~exist(fn, 'dir') && ~exist(fn, 'file') && isequal(folderBytes(fe), held), 'a value was refused, but files were written');
    y = parallelReadZarr(fe);
    assert(isequal(parallelReadZarr(fe, 'bbox', [1.9 2.5 9.9 8.1]), y(1:9, 2:8)), 'a bbox of fractions is not cut off');
    % string objects ("..."), where text is taken as a character vector: an error
    assertRefused(@() parallelReadZarr(string(fe)), 'must be a string', 'reading a file name as a string object');
    assertRefused(@() parallelWriteZarr(string(fn), x), 'must be a string', 'writing a file name as a string object');
    assertRefused(@() createZarrFile(string(fn)), 'must be a string', 'creating a file name as a string object');
    assertRefused(@() convertZarrToV3(string(fe)), 'must be a string', 'converting a file name as a string object');
    assertRefused(@() parallelWriteZarr(fn, x, "chunks", [16 16]), 'is not a string', 'an option''s name as a string object');
    assertRefused(@() parallelWriteZarr(fn, x, 'cname', "zstd"), 'cname must be a string', 'a text value as a string object');
    assert(~exist(fn, 'dir') && isequal(folderBytes(fe), held), 'a string object was refused, but files were written');
    fprintf('PASS  option values that are no size or index, and string objects, are refused\n');

    % paths: a ~ that is not first, spaces, parentheses, $ and backquotes in folder names kept as they are, and
    % (Linux and macOS) a leading ~ expanded to the home folder: arrays written, read, written into, converted to
    % Zarr v3 and created there (a write into "run~2 copy" went to "run~2" before)
    tv = uint16(reshape(0:119, 6, 5, 4));
    td = fullfile(tmp, 'tilde');
    places = {fullfile(td, 'til~de (x)', 'a.zarr'), fullfile(td, 'run~2 copy', 'a.zarr'), ...
              fullfile(td, 'a~b $HOME `id`', 'a.zarr'), fullfile(td, '~c', 'a.zarr')};
    reals = places;
    if ~ispc
        oldHome = getenv('HOME');
        homeBack = onCleanup(@() setenv('HOME', oldHome));
        setenv('HOME', fullfile(td, 'home'));
        places(end+1:end+2) = {'~/b.zarr', '~/d (1)/e~f g.zarr'};
        reals(end+1:end+2) = {fullfile(td, 'home', 'b.zarr'), fullfile(td, 'home', 'd (1)', 'e~f g.zarr')};
    end
    for k = 1:numel(places)
        [~, ~] = mkdir(fileparts(reals{k}));
        parallelWriteZarr(places{k}, tv, 'chunks', [4 4 4]);
        assert(isfile(fullfile(reals{k}, '.zarray')) && isequal(parallelReadZarr(places{k}), tv), ...
            'the array at %s was not written and read at %s', places{k}, reals{k});
        tv2 = tv;
        tv2(1:2, :, :) = tv2(1:2, :, :) + 1;
        parallelWriteZarr(places{k}, tv2(1:2, :, :), 'bbox', [1 1 1 2 5 4]);
        convertZarrToV3(places{k});
        assert(isfile(fullfile(reals{k}, 'zarr.json')) && isequal(parallelReadZarr(places{k}), tv2), ...
            'the array at %s differs after a region write and its conversion to Zarr v3', places{k});
        createZarrFile([places{k} '_c'], 'shape', [6 5 4], 'dtype', 'uint16', 'chunks', [4 4 4]);
        assert(isfile(fullfile([reals{k} '_c'], '.zarray')), 'createZarrFile wrote no array at %s', [reals{k} '_c']);
    end
    assert(~isfolder(fullfile(td, 'run~2')), 'a write into run~2 copy went to run~2');
    clear homeBack
    fprintf('PASS  paths with a ~, spaces and parentheses, and under ~\n');

    % folders named in other scripts: paths are UTF-8 (on Windows the library opened them in the ANSI code page,
    % and the mex files passed MATLAB's names in it): arrays written, found where named as MATLAB sees them (and no
    % folder of another name made), read, written into, converted to Zarr v3 and created there. (The names are made
    % from character codes, so that this file is the same in any encoding MATLAB reads it in.)
    ud = fullfile(tmp, 'utf8');
    names = {['caf' char(233) ' ' char(181) 'm'], char([26085 26412])};
    for k = 1:numel(names)
        fu = fullfile(ud, names{k}, 'a.zarr');
        parallelWriteZarr(fu, tv, 'chunks', [4 4 4]);
        assert(isfile(fullfile(fu, '.zarray')) && isequal(parallelReadZarr(fu), tv), ...
            'the array in the folder "%s" was not written and read there', names{k});
        tv2 = tv;
        tv2(2:3, 2:4, :) = tv2(2:3, 2:4, :) + 7;
        parallelWriteZarr(fu, tv2(2:3, 2:4, :), 'bbox', [2 2 1 3 4 4]);
        assert(isequal(parallelReadZarr(fu, 'bbox', [2 2 1 3 4 4]), tv2(2:3, 2:4, :)), ...
            'a region of the array in "%s" differs', names{k});
        convertZarrToV3(fu);
        assert(isfile(fullfile(fu, 'zarr.json')) && ~isfile(fullfile(fu, '.zarray')) && isequal(parallelReadZarr(fu), tv2), ...
            'the array in "%s" differs after its conversion to Zarr v3', names{k});
        fs = fullfile(ud, names{k}, 's.zarr');
        parallelWriteZarr(fs, tv, 'zarr_format', 3, 'chunk_shape', [2 2 2], 'chunks', [4 4 4]);
        assert(isfile(fullfile(fs, 'zarr.json')) && isequal(parallelReadZarr(fs), tv), ...
            'the sharded array in "%s" was not written and read there', names{k});
        fc = fullfile(ud, names{k}, 'created.zarr');
        createZarrFile(fc, 'shape', [6 5 4], 'dtype', 'uint16', 'chunks', [4 4 4]);
        assert(isfile(fullfile(fc, '.zarray')), 'createZarrFile wrote no array in "%s"', names{k});
    end
    listed = dir(ud);
    listed = sort({listed(~ismember({listed.name}, {'.', '..'})).name});
    assert(isequal(listed, sort(names)), 'folders made in %s: %s', ud, strjoin(listed, ', '));
    fprintf('PASS  paths in other scripts (UTF-8)\n');

    % clear mex frees the buffers reads and writes keep between calls (writes keep those of
    % chunks over 1 MB; on Linux the library itself stays loaded): reads and writes after it
    % give the same data
    fk = fullfile(tmp, 'kept_release.zarr');
    kv = uint16(randi(60000, 1024, 1024, 8));
    parallelWriteZarr(fk, kv, 'chunks', [1024 1024 4]);
    clear mex
    assert(isequal(parallelReadZarr(fk), kv), 'a read after clear mex differs');
    kv = flip(kv, 3);
    rmdir(fk, 's');
    parallelWriteZarr(fk, kv, 'chunks', [1024 1024 4], 'cname', 'lz4');
    assert(isequal(parallelReadZarr(fk), kv), 'a write after clear mex differs');
    clear mex
    rmdir(fk, 's');
    fprintf('PASS  clear mex, and reads and writes after it\n');

    % On Windows clear mex unloads the mex files, so that they can be replaced, also after a write
    % that converts its data and a read that widens float16 values: their conversions run on the
    % library's threads (each Windows mex file has an OpenMP runtime of its own, whose threads, once
    % its own loops had started them, kept it loaded after clear mex, and hung MATLAB as it exited).
    % The library stays loaded until MATLAB exits (see helperfunctions.cpp)
    if ispc
        fw = fullfile(tmp, 'unload_convert.zarr');
        fh = fullfile(tmp, 'unload_half.zarr');
        wv = single(rand(256, 256, 64) * 60000);
        parallelWriteZarr(fw, zeros(256, 256, 64, 'uint16'), 'chunks', [128 128 32]);
        % (a region written into an existing array of another class is converted to the array's)
        parallelWriteZarr(fw, wv, 'bbox', [1 1 1 256 256 64], 'threads', 4);
        parallelWriteZarr(fh, double(wv) / 3, 'dtype', 'float16', 'chunks', [128 128 32]);
        assert(isa(parallelReadZarr(fh, 'threads', 4), 'single'), 'a float16 array was read as another class');
        mexes = {'parallelWriteZarr', 'parallelReadZarr'};
        copies = cell(size(mexes));
        for k = 1:numel(mexes)
            copies{k} = [tempname '.mexw64'];
            copyfile(fullfile(mexDir, [mexes{k} '.mexw64']), copies{k});
        end
        clear mex
        for k = 1:numel(mexes)
            [ok, msg] = copyfile(copies{k}, fullfile(mexDir, [mexes{k} '.mexw64']), 'f');
            assert(ok, '%s stayed loaded after clear mex: %s', mexes{k}, msg);
            delete(copies{k});
        end
        [~, out] = system(sprintf('tasklist /m libcppZarr.dll /fi "PID eq %d" /nh', feature('getpid')));
        assert(contains(lower(out), 'matlab.exe'), 'libcppZarr.dll was unloaded at clear mex: %s', strtrim(out));
        assert(isequal(parallelReadZarr(fw), uint16(wv)), 'a read after clear mex differs from the converted write');
        rmdir(fw, 's');
        rmdir(fh, 's');
        fprintf('PASS  clear mex unloads the mex files on Windows, after conversions, and keeps the library\n');
    end

    % On Linux, arrays of 32 MiB or more that reads make are asked to be backed by huge pages, as the
    % library's own outputs are (hg among the VmFlags of the mapping holding them, /proc/self/smaps),
    % where the kernel gives transparent huge pages only to memory that asks for them (enabled
    % "madvise", on Linux 4.6 and later) or with CPPZARR_MADVISE_HUGEPAGE=1, and not with 0; smaller
    % ones never
    if isunix && ~ismac && isfolder('/sys/kernel/mm/transparent_hugepage')
        checkHugePageHints(tmp);
    end

    % zstd 1.6.0 (CVE-2026-124851): a chunk of the zstd codec itself (not blosc) decoded a part at a
    % time, whose frame declares a window smaller than its matches reach, is reported. Older versions
    % decoded such a frame from bytes the decoder still held from earlier in it, and a frame made for that
    % could copy bytes of earlier chunks, or never written, into the read's output with no error. The chunk
    % (16 MiB of random values repeating every 192 KiB, so that its matches reach 192 KiB back) is rewritten
    % without its content size, with a window of 128 KiB: once the decoder's buffer has turned round (it is
    % the size the biggest frame decoded before on its thread needed: hence 16 MiB) its matches reach beyond
    % the window; and three chunks: fewer chunks than a quarter of the threads are decoded whole, each in one
    % call, which reads only what that call wrote. With a window of 256 KiB, which holds its matches, it
    % reads right.
    zs = [256 256 384];
    zp = 98304;
    zd = zeros(zs, 'uint16');
    zd(1:zp) = randi([0 65535], [1 zp]);
    zd(zp + 1:end) = zd(mod(0:numel(zd) - zp - 1, zp) + 1);
    for w = [17 18]
        fw = fullfile(tmp, sprintf('zstd_window_%d.zarr', w));
        parallelWriteZarr(fw, zd, 'cname', 'zstd', 'chunks', [256 256 128]);
        mt = fileread(fullfile(fw, '.zarray'));
        mt = regexprep(mt, '"compressor"\s*:\s*\{[^}]*\}', '"compressor":{"id":"zstd","level":3}');
        fid = fopen(fullfile(fw, '.zarray'), 'w'); fwrite(fid, mt); fclose(fid);
        parallelWriteZarr(fw, zd, 'bbox', [1 1 1 zs]);
        for ci = 0:2
            cf = fullfile(fw, '0', '0', num2str(ci));
            fid = fopen(cf, 'r'); fr = fread(fid, Inf, 'uint8=>uint8')'; fclose(fid);
            assert(isequal(fr(1:4), uint8([40 181 47 253])), 'the zstd-codec chunk is not a zstd frame');
            d = double(fr(5));
            segOnly = bitand(d, 32) > 0;
            did = [0 1 2 4];
            did = did(bitand(d, 3) + 1);
            if bitshift(d, -6) == 0
                fcs = double(segOnly);
            else
                fcs = 2 ^ bitshift(d, -6);
            end
            at = 6 + ~segOnly;
            fid = fopen(cf, 'w');
            fwrite(fid, [fr(1:4) uint8([bitand(d, 7) (w - 10) * 8]) fr(at:at + did - 1) fr(at + did + fcs:end)], 'uint8');
            fclose(fid);
        end
        % (1 and 8 threads, as given: by default MATLAB's reads take every CPU, and with 12 or more the three
        % chunks are decoded whole, each in one call)
        for th = [1 8]
            for bb = {[1 1 1 zs], [1 1 1 256 256 296]}
                if w == 18
                    assert(isequal(parallelReadZarr(fw, 'bbox', bb{1}, 'threads', th), zd(:, :, 1:bb{1}(6))), ...
                           'a zstd chunk with a window of 256 KiB read wrong');
                else
                    failed = false;
                    try
                        parallelReadZarr(fw, 'bbox', bb{1}, 'threads', th);
                    catch e
                        failed = contains(e.message, 'Decompression error');
                    end
                    assert(failed, 'a zstd chunk whose matches reach beyond its frame''s window was not reported (bbox %s, %d threads)', ...
                           mat2str(bb{1}), th);
                end
            end
        end
    end
    fprintf('PASS  a zstd chunk whose matches reach beyond its frame''s window is reported (zstd 1.6.0)\n');

    % Test arrays written by zarr-python 3 and TensorStore (tests/test_arrays): Zarr v3
    % arrays, and v2 arrays with codecs and fill values cpp-zarr does not write itself.
    % Full and region reads match what zarr-python reads, arrays cpp-zarr cannot read
    % are rejected, and copies of them can be written into and converted
    v3dir = fullfile(fileparts(mfilename('fullpath')), 'test_arrays');
    if isfile(fullfile(v3dir, 'arrays.json'))
        checkTestArrays(v3dir, tmp);
    else
        % made by tests/make_test_arrays.py; CI makes them and requires them
        assert(isempty(getenv('CPPZARR_REQUIRE_TEST_ARRAYS')), 'test arrays not found in %s', v3dir);
        fprintf('SKIP  test arrays not found (make them with tests/make_test_arrays.py)\n');
    end

    % The GPU sections as a GPU run asks for them (CPPZARR_TEST_NVCOMP_VERSION): set to a version (6.1, ...),
    % with CPPZARR_GPU_STRICT=1, so that a read or write that went to the CPU for want of nvCOMP fails them
    % rather than passing on the CPU; set to none, with CPPZARR_NVCOMP=0 (nvCOMP not loaded). The GPU mex
    % files' zarr:noNvcomp warning is checked first (once a session without nvCOMP, never with it).
    nvExpect = getenv('CPPZARR_TEST_NVCOMP_VERSION');
    saved = {getenv('CPPZARR_GPU_STRICT'), getenv('CPPZARR_NVCOMP')};
    restoreEnv = onCleanup(@() restoreGpuEnv(saved)); %#ok<NASGU>
    if strcmp(nvExpect, 'none')
        setenv('CPPZARR_NVCOMP', '0');
    elseif ~isempty(nvExpect)
        setenv('CPPZARR_GPU_STRICT', '1');
    end
    checkNvcompWarning(tmp, nvExpect);

    % GPU reads (parallelReadZarrGPU): what parallelReadZarr reads, as gpuArrays
    checkGpuReads(tmp);

    % GPU writes (parallelWriteZarrGPU): what parallelWriteZarr writes, from gpuArrays
    checkGpuWrites(tmp);

    disp('MATLAB round-trip tests PASSED');
end

function checkHugePageHints(tmp)
% MATLAB gives no array's address, so the mappings with the hint that a read leaves which were not there
% before it are taken as its output's: one of 40 MiB less its partial huge pages at most for a uint16 array
% of 40 MiB and for a float16 one read as single (read into a buffer of 20 MiB and widened into the array),
% two for a complex single array of 40 MiB a part (read into a buffer of 80 MiB and split into them, with
% MATLAB's separate complex API), none for a uint16 array of 16 MiB
    hp = getenv('CPPZARR_MADVISE_HUGEPAGE');
    if isempty(hp)
        [~, rel] = system('uname -r');
        v = sscanf(rel, '%d.%d');
        want = numel(v) == 2 && (v(1) > 4 || (v(1) == 4 && v(2) >= 6));
        mode = '';
        if isfile('/sys/kernel/mm/transparent_hugepage/enabled')
            mode = fileread('/sys/kernel/mm/transparent_hugepage/enabled');
        end
        want = want && contains(mode, '[madvise]');
    else
        want = str2double(hp) ~= 0;
    end
    mib = 2^20;
    cases = {'uint16', uint16(randi(60000, 1024, 1024, 20)), {}, 40 * mib, 1
             'float16', single(randi([-1000 1000], 1024, 1024, 10)) / 4, {'dtype', 'float16'}, 40 * mib, 1
             'complex', complex(single(rand(1024, 1024, 10)), single(rand(1024, 1024, 10))), {}, 40 * mib, 2
             'uint16_16MiB', uint16(randi(60000, 1024, 1024, 8)), {}, 16 * mib, 0};
    for k = 1:size(cases, 1)
        [name, v, opts, bytes, expect] = cases{k, :};
        f = fullfile(tmp, ['hugepages_' name '.zarr']);
        parallelWriteZarr(f, v, opts{:}, 'chunks', [256 256 8]);
        before = hintedMappings();
        b = parallelReadZarr(f);
        after = hintedMappings();
        [~, i] = setdiff(after.range, before.range);
        fresh = sum(after.bytes(i) >= bytes - 4 * mib & after.bytes(i) <= bytes);
        assert(isequal(b, v), 'the %s array read for the huge-page hint differs', name);
        assert(fresh == expect * want, ...
               'a read of a %s array of %d MiB left %d new mappings of its size with the huge-page hint, not %d', ...
               name, bytes / mib, fresh, expect * want);
        clear b
        rmdir(f, 's');
    end
    if want
        fprintf('PASS  huge-page hint on read outputs of 32 MiB or more\n');
    else
        fprintf('PASS  no huge-page hint on read outputs (transparent huge pages not only for memory that asks, CPPZARR_MADVISE_HUGEPAGE=0, or Linux before 4.6)\n');
    end
end

function m = hintedMappings()
% This process's mappings with the huge-page hint (hg among their VmFlags, /proc/self/smaps): each one's
% address range, as text, and its size in bytes
    txt = splitlines(fileread('/proc/self/smaps'));
    m = struct('range', {{}}, 'bytes', []);
    range = '';
    bytes = 0;
    for i = 1:numel(txt)
        t = regexp(txt{i}, '^([0-9a-f]+-[0-9a-f]+) ', 'tokens', 'once');
        if ~isempty(t)
            range = t{1};
        elseif startsWith(txt{i}, 'Size:')
            % (the size in kB, as addresses past flintmax would not be exact as doubles)
            bytes = sscanf(txt{i}(6:end), '%f') * 1024;
        elseif startsWith(txt{i}, 'VmFlags:') && any(strcmp(strsplit(strtrim(txt{i}(9:end))), 'hg'))
            m.range{end + 1} = range;
            m.bytes(end + 1) = bytes;
        end
    end
end

function restoreGpuEnv(saved)
% CPPZARR_GPU_STRICT and CPPZARR_NVCOMP as they were before the GPU sections
    setenv('CPPZARR_GPU_STRICT', saved{1});
    setenv('CPPZARR_NVCOMP', saved{2});
end

function checkNvcompWarning(tmp, nvExpect)
% The GPU mex files' warning zarr:noNvcomp: given by the first GPU read of compressed chunks that went to the
% CPU for want of nvCOMP (nvExpect 'none'), and by no call after it in the session; never with nvCOMP (nvExpect a
% version: such a read would fail in strict mode anyway). With nvExpect empty, which happened is only printed.
    if exist('parallelReadZarrGPU', 'file') ~= 3 || exist('parallelWriteZarrGPU', 'file') ~= 3
        fprintf('SKIP  nvCOMP warning (the GPU mex files were not built)\n');
        return;
    end
    try
        hasGpu = gpuDeviceCount > 0;
    catch
        hasGpu = false;
    end
    if ~hasGpu
        fprintf('SKIP  nvCOMP warning (no GPU MATLAB can use)\n');
        return;
    end
    data = uint16(randi([0 1000], [40 24 18]));
    f = fullfile(tmp, 'gpu_nvwarn.zarr');
    parallelWriteZarr(f, data, 'cname', 'zstd', 'chunks', [16 16 8]);
    lastwarn('', '');
    assert(isequal(gather(parallelReadZarrGPU(f)), data), 'GPU read of zstd chunks (nvCOMP warning check)');
    [~, id1] = lastwarn;
    first = strcmp(id1, 'zarr:noNvcomp');
    lastwarn('', '');
    assert(isequal(gather(parallelReadZarrGPU(f)), data), 'second GPU read (nvCOMP warning check)');
    parallelWriteZarrGPU(fullfile(tmp, 'gpu_nvwarn_w.zarr'), gpuArray(data), 'cname', 'zstd');
    assert(isequal(parallelReadZarr(fullfile(tmp, 'gpu_nvwarn_w.zarr')), data), 'GPU write (nvCOMP warning check)');
    [~, id2] = lastwarn;
    again = strcmp(id2, 'zarr:noNvcomp');
    if strcmp(nvExpect, 'none')
        assert(first && ~again, 'without nvCOMP: warning zarr:noNvcomp %d times at the first read and %d after (1 and 0 expected)', first, again);
        fprintf('PASS  nvCOMP warning (none: once, at the first read)\n');
    elseif ~isempty(nvExpect)
        assert(~first && ~again, 'with nvCOMP %s: warning zarr:noNvcomp given', nvExpect);
        fprintf('PASS  nvCOMP warning (with nvCOMP %s: none, in strict mode)\n', nvExpect);
    else
        fprintf('INFO  nvCOMP warning: %d at the first read, %d after (CPPZARR_TEST_NVCOMP_VERSION not set)\n', first, again);
    end
    % The errors' identifiers: zarr:gpuError where the GPU path could not run (here: CPPZARR_GPU_STRICT=1 without
    % nvCOMP), zarr:readError for a damaged chunk (cut to half its length)
    if strcmp(nvExpect, 'none')
        setenv('CPPZARR_GPU_STRICT', '1');
        try
            parallelReadZarrGPU(f);
            id = '';
        catch e
            id = e.identifier;
        end
        setenv('CPPZARR_GPU_STRICT', '');
        assert(strcmp(id, 'zarr:gpuError'), 'a strict GPU read without nvCOMP gave the error identifier "%s", not zarr:gpuError', id);
    end
    fb = fullfile(tmp, 'gpu_nvwarn_bad.zarr');
    parallelWriteZarr(fb, data, 'cname', 'zstd', 'chunks', [40 24 18]);
    c = dir(fullfile(fb, '**', '*'));
    c = c(~[c.isdir] & ~startsWith({c.name}, '.'));
    assert(numel(c) == 1, 'the damaged array has %d chunk files, not 1', numel(c));
    fid = fopen(fullfile(c.folder, c.name), 'r');
    bytes = fread(fid, inf, '*uint8');
    fclose(fid);
    fid = fopen(fullfile(c.folder, c.name), 'w');
    fwrite(fid, bytes(1:floor(end/2)));
    fclose(fid);
    try
        parallelReadZarrGPU(fb);
        id = '';
    catch e
        id = e.identifier;
    end
    assert(strcmp(id, 'zarr:readError'), 'a GPU read of a damaged chunk gave the error identifier "%s", not zarr:readError', id);
    fprintf('PASS  GPU error identifiers (zarr:gpuError, zarr:readError)\n');
end

function checkGpuReads(tmp)
% parallelReadZarrGPU against parallelReadZarr: every class, compressors decompressed on the GPU
% and on the host, v2, v3 and sharded arrays, missing chunks (fill value 7), regions that cut
% chunks, float16 and bfloat16 as single. Skipped when the mex file was not built or MATLAB has
% no GPU.
    if exist('parallelReadZarrGPU', 'file') ~= 3
        fprintf('SKIP  GPU reads (parallelReadZarrGPU was not built)\n');
        return;
    end
    try
        hasGpu = gpuDeviceCount > 0;
    catch
        hasGpu = false;
    end
    if ~hasGpu
        fprintf('SKIP  GPU reads (no GPU MATLAB can use)\n');
        return;
    end
    sz = [70 45 33];
    specs = {{'uint8', ''}, {'int8', ''}, {'uint16', ''}, {'int16', ''}, {'uint32', ''}, {'int32', ''}, ...
             {'uint64', ''}, {'int64', ''}, {'single', ''}, {'double', ''}, {'logical', ''}, ...
             {'single', 'float16'}, {'single', 'bfloat16'}, {'csingle', ''}, {'cdouble', ''}};
    cnames = {'zstd', 'lz4', 'blosclz', 'gzip'};
    bboxes = {[], [5 7 3 61 40 29], [17 17 9 18 30 10]};
    n = 0;
    for k = 1:numel(specs)
        [cls, dt] = specs{k}{:};
        if strcmp(cls, 'logical')
            data = rand(sz) > 0.5;
        elseif cls(1) == 'c'
            cls = cls(2:end);
            data = complex(cast((rand(sz) - 0.5) * 1000, cls), cast((rand(sz) - 0.5) * 1000, cls));
        elseif ~isempty(dt)
            data = single(randi([-100 100], sz));   % (values float16 and bfloat16 hold)
        else
            data = cast(randi([0 100], sz), cls);
        end
        for c = 1:numel(cnames)
            for layout = 1:3
                f = fullfile(tmp, sprintf('gpu_%d_%s_%d.zarr', k, cnames{c}, layout));
                args = {'cname', cnames{c}, 'chunks', [16 16 8]};
                if ~isempty(dt)
                    args = [args, {'dtype', dt}]; %#ok<AGROW>
                end
                if layout == 2
                    args = [args, {'zarr_format', 3}]; %#ok<AGROW>
                elseif layout == 3
                    args = {'cname', cnames{c}, 'zarr_format', 3, 'chunks', [32 32 16], 'chunk_shape', [16 16 8]};
                    if ~isempty(dt)
                        args = [args, {'dtype', dt}]; %#ok<AGROW>
                    end
                end
                parallelWriteZarr(f, data, args{:});
                if c == 1 && layout == 1 && strcmp(class(data), 'uint16')
                    % missing chunks read as the fill value
                    txt = regexprep(fileread(fullfile(f, '.zarray')), '"fill_value":\s*[^,}]+', '"fill_value": 7');
                    fid = fopen(fullfile(f, '.zarray'), 'w');
                    fwrite(fid, txt);
                    fclose(fid);
                    chunks = dir(fullfile(f, '*.*.*'));
                    for j = 1:4:numel(chunks)
                        delete(fullfile(chunks(j).folder, chunks(j).name));
                    end
                end
                for b = 1:numel(bboxes)
                    if isempty(bboxes{b})
                        want = parallelReadZarr(f);
                        got = parallelReadZarrGPU(f);
                    else
                        want = parallelReadZarr(f, 'bbox', bboxes{b});
                        got = parallelReadZarrGPU(f, 'bbox', bboxes{b});
                    end
                    n = n + 1;
                    assert(isa(got, 'gpuArray') && strcmp(classUnderlying(got), class(want)) && isreal(got) == isreal(want) ...
                           && isequal(size(got), size(want)) && isequaln(gather(got), want), ...
                           'GPU read of %s (bbox %d) differs from the CPU read', f, b);
                end
            end
        end
    end
    % refused: a region outside the array
    f = fullfile(tmp, 'gpu_1_zstd_1.zarr');
    try
        parallelReadZarrGPU(f, 'bbox', [1 1 1 71 45 33]);
        refused = false;
    catch
        refused = true;
    end
    assert(refused, 'a GPU read outside the array was not refused');
    fprintf('PASS  GPU reads (%d)\n', n);
end

function checkGpuWrites(tmp)
% parallelWriteZarrGPU against parallelWriteZarr: every class, compressors the GPU compresses (zstd,
% lz4) and ones written through host memory (blosclz, gzip), v2, v3 and sharded arrays, whole arrays
% and then regions that cut chunks, all-zero chunks (left out), and data converted to the array's
% data type (a region of other data, and float16 and bfloat16 arrays): the two arrays must read the
% same and hold the same chunk files. Skipped when the mex file was not built or MATLAB has no GPU.
    if exist('parallelWriteZarrGPU', 'file') ~= 3
        fprintf('SKIP  GPU writes (parallelWriteZarrGPU was not built)\n');
        return;
    end
    try
        hasGpu = gpuDeviceCount > 0;
    catch
        hasGpu = false;
    end
    if ~hasGpu
        fprintf('SKIP  GPU writes (no GPU MATLAB can use)\n');
        return;
    end
    sz = [70 45 33];
    specs = {'uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'single', 'double', 'logical', ...
             'csingle', 'cdouble'};
    cnames = {'zstd', 'lz4', 'blosclz', 'gzip'};
    n = 0;
    for k = 1:numel(specs)
        cls = specs{k};
        if strcmp(cls, 'logical')
            data = rand(sz) > 0.5;
        elseif cls(1) == 'c'
            cls = cls(2:end);
            data = complex(cast((rand(sz) - 0.5) * 1000, cls), cast((rand(sz) - 0.5) * 1000, cls));
        else
            data = cast(randi([0 100], sz), cls);
        end
        data(1:16, 1:16, 1:8) = 0;
        part = data(30:67, 5:30, 2:20);
        for c = 1:numel(cnames)
            for layout = 1:3
                args = {'cname', cnames{c}, 'chunks', [16 16 8]};
                if layout == 2
                    args = [args, {'zarr_format', 3}]; %#ok<AGROW>
                elseif layout == 3
                    args = {'cname', cnames{c}, 'zarr_format', 3, 'chunks', [32 32 16], 'chunk_shape', [16 16 8]};
                end
                fc = fullfile(tmp, sprintf('gw_%d_%s_%d_cpu.zarr', k, cnames{c}, layout));
                fg = fullfile(tmp, sprintf('gw_%d_%s_%d_gpu.zarr', k, cnames{c}, layout));
                parallelWriteZarr(fc, data, args{:});
                parallelWriteZarrGPU(fg, gpuArray(data), args{:});
                checkSameArrays(fc, fg);
                bbox = [11 12 4 48 37 22];
                parallelWriteZarr(fc, part, 'bbox', bbox);
                parallelWriteZarrGPU(fg, gpuArray(part), 'bbox', bbox);
                checkSameArrays(fc, fg);
                n = n + 2;
            end
        end
    end
    % data converted to the array's data type: a region of doubles written into a uint16 array, and
    % singles into float16 and bfloat16 arrays
    data = uint16(randi([0 1000], sz));
    fc = fullfile(tmp, 'gw_conv_cpu.zarr');
    fg = fullfile(tmp, 'gw_conv_gpu.zarr');
    parallelWriteZarr(fc, data, 'chunks', [16 16 8]);
    parallelWriteZarrGPU(fg, gpuArray(data), 'chunks', [16 16 8]);
    part = (rand(20, 20, 10) - 0.2) * 70000;
    parallelWriteZarr(fc, part, 'bbox', [5 5 5 24 24 14]);
    parallelWriteZarrGPU(fg, gpuArray(part), 'bbox', [5 5 5 24 24 14]);
    checkSameArrays(fc, fg);
    n = n + 1;
    for dt = {'float16', 'bfloat16'}
        data = single(randi([-100 100], sz));
        fc = fullfile(tmp, sprintf('gw_%s_cpu.zarr', dt{1}));
        fg = fullfile(tmp, sprintf('gw_%s_gpu.zarr', dt{1}));
        parallelWriteZarr(fc, data, 'dtype', dt{1}, 'zarr_format', 3);
        parallelWriteZarrGPU(fg, gpuArray(data), 'dtype', dt{1}, 'zarr_format', 3);
        checkSameArrays(fc, fg);
        n = n + 1;
    end
    % reset(gpuDevice), which frees every GPU allocation (the buffers GPU reads and writes keep too),
    % and clear of the GPU mex files, which frees those buffers: the reads and writes after them are
    % right (they made new kernels and buffers)
    if exist('parallelReadZarrGPU', 'file') == 3
        data = uint16(randi([0 1000], sz));
        f = @(i) fullfile(tmp, sprintf('gw_reset_%d.zarr', i));
        parallelWriteZarrGPU(f(1), gpuArray(data), 'zarr_format', 3, 'chunks', [32 32 16], 'chunk_shape', [16 16 8]);
        assert(isequal(gather(parallelReadZarrGPU(f(1))), data), 'GPU read before reset(gpuDevice)');
        reset(gpuDevice);
        assert(isequal(gather(parallelReadZarrGPU(f(1))), data), 'GPU read after reset(gpuDevice)');
        parallelWriteZarrGPU(f(2), gpuArray(data+1), 'cname', 'lz4', 'chunks', [16 16 8]);
        assert(isequal(parallelReadZarr(f(2)), data+1), 'GPU write after reset(gpuDevice)');
        clear parallelReadZarrGPU parallelWriteZarrGPU
        assert(isequal(gather(parallelReadZarrGPU(f(2))), data+1), 'GPU read after clear');
        parallelWriteZarrGPU(f(3), gpuArray(data+2), 'zarr_format', 3);
        assert(isequal(parallelReadZarr(f(3)), data+2), 'GPU write after clear');
        n = n + 1;
    end
    % refused: data that is not a gpuArray
    try
        parallelWriteZarrGPU(fullfile(tmp, 'gw_refused.zarr'), uint8(ones(4, 4)));
        refused = false;
    catch
        refused = true;
    end
    assert(refused, 'parallelWriteZarrGPU wrote an array that is not a gpuArray');
    % and sparse gpuArrays, with nothing created or changed
    S = sparse([1 3 40], [2 5 24], [1.5 2 3], 40, 24);
    fn = fullfile(tmp, 'gw_sparse.zarr');
    fe = fullfile(tmp, 'gw_sparse_into.zarr');
    parallelWriteZarr(fe, reshape(1:960, 40, 24), 'chunks', [16 16]);
    held = folderBytes(fe);
    % (they hold doubles only)
    for v = {S, S * (1 + 2i), sparse(40, 24)}
        g = gpuArray(v{1});
        assert(issparse(g), 'gpuArray(sparse) is not sparse');
        for more = {{}, {'dtype', 'single'}}
            assertRefused(@() parallelWriteZarrGPU(fn, g, more{1}{:}), 'full(data)', 'a sparse gpuArray');
            assertRefused(@() parallelWriteZarrGPU(fe, g, 'bbox', [1 1 40 24], more{1}{:}), 'full(data)', 'a sparse gpuArray, bbox');
        end
        assert(~exist(fn, 'dir') && isequal(folderBytes(fe), held), 'a sparse gpuArray was refused, but files were written');
        parallelWriteZarrGPU(fn, full(g));
        assert(isequal(parallelReadZarr(fn), full(v{1})), 'full(sparse gpuArray) mismatch');
        rmdir(fn, 's');
    end
    fprintf('PASS  GPU writes (%d)\n', n);
end

function assertRefused(call, words, what)
% call fails with zarr:inputError and an error that has the words
    caught = 'no error';
    said = '';
    try
        call();
    catch e
        caught = e.identifier;
        said = e.message;
    end
    assert(strcmp(caught, 'zarr:inputError') && contains(said, words), '%s: %s %s', what, caught, said);
end

function b = folderBytes(p)
% The name and bytes of every file under a folder
    files = dir(fullfile(p, '**', '*'));
    files = files(~[files.isdir]);
    b = cell(numel(files), 2);
    for k = 1:numel(files)
        b{k, 1} = fullfile(files(k).folder, files(k).name);
        fid = fopen(b{k, 1}, 'r');
        b{k, 2} = fread(fid, Inf, 'uint8=>uint8');
        fclose(fid);
    end
end

function checkSameArrays(fc, fg)
% The arrays parallelWriteZarr (fc) and parallelWriteZarrGPU (fg) wrote read the same and hold the
% same chunk files (their bytes may differ: the GPU compresses differently)
    a = parallelReadZarr(fc);
    b = parallelReadZarr(fg);
    assert(strcmp(class(a), class(b)) && isreal(a) == isreal(b) && isequal(size(a), size(b)) && isequaln(a, b), ...
           'GPU write %s reads differently from the CPU write', fg);
    la = dir(fullfile(fc, '**', '*'));
    lb = dir(fullfile(fg, '**', '*'));
    la = la(~[la.isdir] & ~ismember({la.name}, {'.zarray', 'zarr.json', '.zattrs'}));
    lb = lb(~[lb.isdir] & ~ismember({lb.name}, {'.zarray', 'zarr.json', '.zattrs'}));
    ra = sort(cellfun(@(p, q) strrep(fullfile(p, q), fc, ''), {la.folder}, {la.name}, 'UniformOutput', false));
    rb = sort(cellfun(@(p, q) strrep(fullfile(p, q), fg, ''), {lb.folder}, {lb.name}, 'UniformOutput', false));
    assert(isequal(ra, rb), 'GPU write %s holds other chunk files than the CPU write', fg);
end

function checkTestArrays(v3dir, tmp)
% Read every test array (arrays.json) and compare with the values zarr-python reads;
% check the rejected ones are rejected; write into copies of them and convert those
    fixtures = jsondecode(fileread(fullfile(v3dir, 'arrays.json'))).arrays;
    nRead = 0;  nRejected = 0;
    for k = 1 : numel(fixtures)
        if iscell(fixtures), fx = fixtures{k}; else, fx = fixtures(k); end
        fz = fullfile(v3dir, [fx.name '.zarr']);
        if isfield(fx, 'error')
            try
                parallelReadZarr(fz);
                rejected = false;
            catch ME
                rejected = contains(ME.message, fx.error);
            end
            assert(rejected, 'test array %s was not rejected', fx.name);
            nRejected = nRejected + 1;
            continue;
        end
        [cls, v] = fixtureValues(fullfile(v3dir, [fx.name '.bin']), fx.dtype);
        shp = fx.shape(:)';
        % the expected values are in C order: reverse the axes for MATLAB's F order
        if numel(shp) >= 2
            e = permute(reshape(v, fliplr(shp)), numel(shp):-1:1);
        else
            e = v;
        end
        a = parallelReadZarr(fz);
        assert(isa(a, cls) && isequaln(a, e), 'test array %s read mismatch', fx.name);
        if ~isempty(shp)
            s = ones(1, numel(shp));  t = shp;
            s(shp > 2) = 2;  t(shp > 2) = shp(shp > 2) - 1;
            idx = arrayfun(@(p, q) p:q, s, t, 'UniformOutput', false);
            assert(isequaln(parallelReadZarr(fz, 'bbox', [s t]), e(idx{:})), 'test array %s bbox read mismatch', fx.name);
        end
        nRead = nRead + 1;
    end
    % Writes into copies of them: a region, then the whole array, read back; arrays in
    % the opposite byte order are refused and left as they were. Then the v2 ones
    % converted to Zarr v3 (numcodecs zlib cannot be) read the same.
    nWritten = 0;
    for k = 1 : numel(fixtures)
        if iscell(fixtures), fx = fixtures{k}; else, fx = fixtures(k); end
        if isfield(fx, 'error'), continue; end
        cls = fixtureValues('', fx.dtype);
        fw = fullfile(tmp, ['ta_' fx.name '.zarr']);
        copyfile(fullfile(v3dir, [fx.name '.zarr']), fw);
        e = parallelReadZarr(fw);
        shp = size(e);
        if isempty(fx.shape), shp = []; elseif isscalar(fx.shape), shp = fx.shape; end
        % (Zarr v3: a bytes codec in big-endian order; v2: a ">" dtype)
        bigEndian = (isfile(fullfile(fw, 'zarr.json')) && contains(fileread(fullfile(fw, 'zarr.json')), '"big"')) || ...
                    (isfile(fullfile(fw, '.zarray')) && startsWith(jsondecode(fileread(fullfile(fw, '.zarray'))).dtype, '>'));
        before = dir(fullfile(fw, '**', '*'));
        try
            if ~isempty(shp)
                s = ones(1, numel(shp));  t = shp;
                s(shp > 2) = 2;  t(shp > 2) = shp(shp > 2) - 1;
                idx = arrayfun(@(p, q) p:q, s, t, 'UniformOutput', false);
                p = newValues(size(e(idx{:})), cls, ~isreal(e));
                parallelWriteZarr(fw, p, 'bbox', [s t]);
                e(idx{:}) = p;
                assert(isequaln(parallelReadZarr(fw), e), 'region write into test array %s mismatch', fx.name);
                w = newValues(size(e), cls, ~isreal(e));
                parallelWriteZarr(fw, w, 'bbox', [ones(1, numel(shp)) shp]);
            else
                w = newValues([1 1], cls, ~isreal(e));
                parallelWriteZarr(fw, w, 'bbox', [1 1]);
            end
            assert(~bigEndian && isequaln(parallelReadZarr(fw), w), 'write into test array %s mismatch', fx.name);
        catch ME
            after = dir(fullfile(fw, '**', '*'));
            assert(bigEndian && contains(ME.message, 'byte order') && isequal(sort({before.name}), sort({after.name})) && ...
                   isequal(sort([before.bytes]), sort([after.bytes])), 'write into test array %s failed: %s', fx.name, ME.message);
            continue;
        end
        if startsWith(fx.name, 'v2_')
            try
                convertZarrToV3(fw);
                converted = true;
            catch ME
                converted = false;
                assert(contains(fx.name, 'zlib') && contains(ME.message, 'Cannot convert'), 'converting %s failed: %s', fx.name, ME.message);
            end
            assert(~converted || (~contains(fx.name, 'zlib') && isequaln(parallelReadZarr(fw), w)), 'converted %s mismatch', fx.name);
        end
        nWritten = nWritten + 1;
    end
    fprintf('PASS  zarr-python and TensorStore test arrays (%d read, %d rejected, %d written into)\n', nRead, nRejected, nWritten);
end

function [cls, v] = fixtureValues(binFile, dtype)
% The MATLAB class a test array of the data type reads as, and the values in its .bin
% file (C order, little-endian): float16 and bfloat16 as single, complex numbers as
% complex single and double
    d = dtype;
    if any(d(1) == '<>|'), d = d(2:end); end
    classes = struct('u1', 'uint8', 'i1', 'int8', 'u2', 'uint16', 'i2', 'int16', 'u4', 'uint32', 'i4', 'int32', ...
                     'u8', 'uint64', 'i8', 'int64', 'f2', 'single', 'f4', 'single', 'f8', 'double', 'b1', 'logical', ...
                     'bfloat16', 'single', 'c8', 'single', 'c16', 'double');
    cls = classes.(d);
    v = [];
    if isempty(binFile), return; end
    fid = fopen(binFile, 'r', 'ieee-le');
    switch d
        case 'b1'
            v = fread(fid, Inf, 'uint8=>uint8') ~= 0;
        case 'f2'
            v = halfToSingle(fread(fid, Inf, 'uint16=>uint16'));
        case 'bfloat16'
            v = typecast(bitshift(uint32(fread(fid, Inf, 'uint16=>uint16')), 16), 'single');
        case {'c8', 'c16'}
            p = fread(fid, Inf, [cls '=>' cls]);
            v = complex(p(1:2:end), p(2:2:end));
        otherwise
            v = fread(fid, Inf, [cls '=>' cls]);
    end
    fclose(fid);
end

function v = halfToSingle(h)
% float16 bits as single values
    h = double(h);
    s = 1 - 2 * floor(h / 32768);
    e = mod(floor(h / 1024), 32);
    m = mod(h, 1024);
    v = s .* 2 .^ (e - 15) .* (1 + m / 1024);
    v(e == 0) = s(e == 0) .* 2^-14 .* m(e == 0) / 1024;
    v(e == 31 & m == 0) = s(e == 31 & m == 0) * Inf;
    v(e == 31 & m ~= 0) = NaN;
    v = single(v);
end

function w = newValues(sz, cls, cplx)
% Values to write into a test array: whole numbers from 0 to 100, which every type
% holds exactly (true or false for logical arrays)
    if strcmp(cls, 'logical')
        w = randi([0 1], sz) > 0;
    elseif cplx
        w = complex(cast(randi([0 100], sz), cls), cast(randi([0 100], sz), cls));
    else
        w = cast(randi([0 100], sz), cls);
    end
end
