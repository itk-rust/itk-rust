"""Cross-check the `itk filter` and `itk segment` commands against the reference ITK
on random images.

    python -I interop/cli_ops.py path/to/itk WORKDIR [SEED [TRIALS]]
"""
import subprocess, sys, pathlib, collections
import numpy as np, itk
BIN = sys.argv[1]; D = pathlib.Path(sys.argv[2]); D.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
results = collections.defaultdict(list); total = 0

def run(*a):
    p = subprocess.run([BIN, *map(str, a)], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

def meta(i):
    return (tuple(itk.size(i)), np.array(i.GetSpacing()), np.array(i.GetOrigin()), itk.array_from_matrix(i.GetDirection()))

def make(arr, spacing, origin, direction):
    i = itk.image_from_array(arr.copy())
    i.SetSpacing(list(map(float, spacing))); i.SetOrigin(list(map(float, origin)))
    i.SetDirection(itk.matrix_from_array(direction))
    return i

def check(name, ok, detail):
    global total
    total += 1
    if not ok: results[name].append(detail)

def same(name, tag, ours_path, want, tol=0.0, geometry=True, region=None):
    got = itk.imread(str(ours_path))
    g, w = itk.array_from_image(got).astype(np.float64), np.asarray(want if isinstance(want, np.ndarray) else itk.array_from_image(want)).astype(np.float64)
    if g.shape != w.shape:
        check(name, False, (tag, 'shape', g.shape, w.shape)); return
    d = np.abs(g - w)
    if region is not None: d = d[region]
    mx = float(d.max()) if d.size else 0.0
    check(name, mx <= tol, (tag, 'pixels differ', int((d > tol).sum()), 'of', d.size, 'max', mx))
    if geometry and not isinstance(want, np.ndarray):
        a, b = meta(got), meta(want)
        ok = a[0] == b[0] and all(np.allclose(x, y, atol=1e-6) for x, y in zip(a[1:], b[1:]))
        check(name + ' geometry', ok, (tag, a[1:3], b[1:3]))

def op(name, tag, args, out):
    rc, so, se = run(*args)
    if rc != 0:
        check(name, False, (tag, 'exit', rc, se.strip()[:200])); return None
    return so

for trial in range(int(sys.argv[4]) if len(sys.argv) > 4 else 12):
    nd = 2 + trial % 2
    t = [np.uint8, np.int16, np.uint16, np.float32][(trial // 2) % 4]
    size = [int(rng.integers(5, 24)) for _ in range(nd)]
    spacing = rng.uniform(0.4, 3.0, nd); origin = rng.uniform(-50, 50, nd)
    q, _ = np.linalg.qr(rng.normal(size=(nd, nd)))
    if trial % 3 == 0: q = np.eye(nd)
    z = np.indices(size[::-1]).astype(float)
    blob = sum(((z[k] - s / 2) / s) ** 2 for k, s in enumerate(size[::-1]))
    base = np.where(blob < 0.12, 150, 40) + rng.normal(0, 30, size[::-1])
    if t == np.int16: base = base * 7 - 600
    if t == np.uint16: base = base * 100
    if t == np.float32: base = base / 7.3
    if t != np.float32:
        info = np.iinfo(t); arr = np.clip(np.round(base), info.min, info.max).astype(t)
    else: arr = base.astype(t)
    img = make(arr, spacing, origin, q)
    P = D / f't{trial}'; P.mkdir(exist_ok=True)
    src = P / 'in.nrrd'; itk.imwrite(img, str(src))
    tag = (trial, nd, t.__name__, tuple(size))
    F = itk.Image[itk.F, nd]; UC = itk.Image[itk.UC, nd]
    flt = make(arr.astype(np.float32), spacing, origin, q)
    integer = t != np.float32
    o = lambda n: P / (n + '.nrrd')
    interior = tuple(slice(1, -1) for _ in range(nd))

    for r in (1, 2):
        if op('mean', tag, ['filter', 'mean', src, o('mean'), '--radius', r], o) is not None:
            exact = itk.array_from_image(itk.mean_image_filter(flt, radius=r)).astype(np.float64)
            same('mean', tag + (r,), o('mean'), exact, tol=0.5001 if integer else 1e-3)
        if op('median', tag, ['filter', 'median', src, o('median'), '--radius', r], o) is not None:
            same('median', tag + (r,), o('median'), itk.median_image_filter(img, radius=r))
    if op('laplacian', tag, ['filter', 'laplacian', src, o('lap')], o) is not None:
        w = itk.laplacian_image_filter(flt)
        a = np.abs(itk.array_from_image(w)).max()
        same('laplacian', tag, o('lap'), w, tol=1e-4 * max(a, 1))
    if op('gradient', tag, ['filter', 'gradient', src, o('grad')], o) is not None:
        w = itk.gradient_magnitude_image_filter(flt)
        a = np.abs(itk.array_from_image(w)).max()
        same('gradient', tag, o('grad'), w, tol=1e-4 * max(a, 1), region=interior)

    so = op('otsu', tag, ['segment', 'otsu', src, o('otsu')], o)
    if so is not None:
        f = itk.OtsuThresholdImageFilter.New(img); f.SetNumberOfHistogramBins(256); f.Update()
        th = f.GetThreshold(); ours = float(so.split()[-1])
        m = itk.array_from_image(itk.imread(str(o('otsu')))) != 0
        # ITK estimates class means from bin centres; itk-rust sums the values.
        # The two may then differ by a bin. Ours must separate the classes at
        # least as well.
        def spread(mask):
            inside, outside = arr[mask].astype(float), arr[~mask].astype(float)
            if inside.size == 0 or outside.size == 0:
                return 0.0
            return inside.size * outside.size * (inside.mean() - outside.mean()) ** 2
        check('otsu', spread(m) >= spread(arr > th) * (1 - 1e-9), (tag, 'ours', ours, 'itk', th, spread(m), spread(arr > th)))

    lo, hi = float(np.percentile(arr, 55)), float(arr.max())
    if integer: lo = float(int(lo))
    mask = (arr >= lo).astype(np.uint8)
    mimg = make(mask, spacing, origin, q); mp = o('mask'); itk.imwrite(mimg, str(mp))
    seed = np.unravel_index(int(np.argmax(arr)), arr.shape)[::-1]
    if op('grow', tag, ['segment', 'grow', src, o('grow'), '--seed', ','.join(map(str, seed)), '--lower', lo, '--upper', hi], o) is not None:
        idx = itk.Index[nd]()
        for k, v in enumerate(seed): idx[k] = int(v)
        c = itk.ConnectedThresholdImageFilter[type(img), type(img)].New(img)
        c.SetSeed(idx); c.SetLower(arr.dtype.type(lo).item()); c.SetUpper(arr.dtype.type(hi).item()); c.SetReplaceValue(1); c.Update()
        same('grow', tag, o('grow'), c.GetOutput())
    for full in (False, True):
        for mn in (0, 3):
            a = ['segment', 'connected', mp, o('cc'), '--min-size', mn] + (['--full'] if full else [])
            if op('connected', tag, a, o) is not None:
                UL = itk.Image[itk.US, nd]
                cc = itk.connected_component_image_filter(mimg, fully_connected=full, ttype=(UC, UL))
                rl = itk.relabel_component_image_filter(cc, minimum_object_size=mn)
                same('connected', tag + (full, mn), o('cc'), rl)
    K = itk.FlatStructuringElement[nd]
    for r in (1, 2, 3):
        ball = K.Ball(r)
        for name, f in [('dilate', lambda: itk.binary_dilate_image_filter(mimg, kernel=ball, foreground_value=1)),
                        ('erode', lambda: itk.binary_erode_image_filter(mimg, kernel=ball, foreground_value=1)),
                        ('open', lambda: itk.binary_morphological_opening_image_filter(mimg, kernel=ball, foreground_value=1)),
                        ('close', lambda: itk.binary_morphological_closing_image_filter(mimg, kernel=ball, foreground_value=1))]:
            if op(name, tag, ['segment', 'morphology', name, mp, o(name), '--radius', r], o) is not None:
                same(name, tag + (r,), o(name), f())
    if op('fill-holes', tag, ['segment', 'fill-holes', mp, o('fh')], o) is not None:
        same('fill-holes', tag, o('fh'), itk.binary_fillhole_image_filter(mimg, foreground_value=1))

    fac = [int(rng.integers(1, 4)) for _ in range(nd)]
    if op('shrink', tag, ['filter', 'shrink', src, o('shrink'), '--factor', ','.join(map(str, fac))], o) is not None:
        w = itk.bin_shrink_image_filter(img, shrink_factors=fac)
        same('shrink', tag + (tuple(fac),), o('shrink'), w, tol=0 if integer else 1e-4)
    start = [int(rng.integers(0, s - 1)) for s in size]; sz = [int(rng.integers(1, s - a + 1)) for s, a in zip(size, start)]
    if op('crop', tag, ['filter', 'crop', src, o('crop'), '--start', ','.join(map(str, start)), '--size', ','.join(map(str, sz))], o) is not None:
        reg = itk.ImageRegion[nd]()
        reg.SetIndex(start); reg.SetSize(sz)
        same('crop', tag, o('crop'), itk.region_of_interest_image_filter(img, region_of_interest=reg))
    for ax in range(nd):
        npax = nd - 1 - ax
        if op('flip', tag, ['filter', 'flip', src, o('flip'), '--axis', ax], o) is not None:
            same('flip', tag + (ax,), o('flip'), np.flip(arr, npax), geometry=False)
        if nd == 2: continue
        if op('slice', tag, ['filter', 'slice', src, o('slice'), '--axis', ax], o) is not None:
            same('slice', tag + (ax,), o('slice'), np.take(arr, size[ax] // 2, axis=npax), geometry=False)
        if op('mip', tag, ['filter', 'mip', src, o('mip'), '--axis', ax], o) is not None:
            same('mip', tag + (ax,), o('mip'), arr.max(axis=npax), geometry=False)
    mn_, mx_ = (0, 200) if t == np.uint8 else (-100, 1000)
    if t == np.uint16: mn_ = 0
    if op('rescale', tag, ['filter', 'rescale', src, o('rs'), '--min', mn_, '--max', mx_], o) is not None:
        w = itk.rescale_intensity_image_filter(flt, output_minimum=float(mn_), output_maximum=float(mx_))
        same('rescale', tag, o('rs'), w, tol=0.5001 if integer else 1e-3)
    c_, w_ = int(np.median(arr)), max(2, int(arr.max() - arr.min()) // 4 * 2)
    if op('window', tag, ['filter', 'window', src, o('win'), '--center', c_, '--width', w_], o) is not None:
        w = itk.intensity_windowing_image_filter(flt, window_minimum=c_ - w_ / 2, window_maximum=c_ + w_ / 2, output_minimum=0, output_maximum=255)
        same('window', tag, o('win'), w, tol=0.5001)
    new = spacing * rng.uniform(0.5, 2.0, nd)
    for nearest in (False, True):
        a = ['filter', 'resample', src, o('res'), '--spacing', ','.join(map(str, new))] + (['--nearest'] if nearest else [])
        if op('resample', tag, a, o) is not None:
            got = itk.imread(str(o('res')))
            nsz = [max(1, int(np.floor(s * sp / n + 0.5))) for s, sp, n in zip(size, spacing, new)]
            interp = (itk.NearestNeighborInterpolateImageFunction if nearest else itk.LinearInterpolateImageFunction)[type(img), itk.D].New()
            w = itk.resample_image_filter(img, size=nsz, output_spacing=list(map(float, new)), output_origin=img.GetOrigin(), output_direction=img.GetDirection(), interpolator=interp)
            if tuple(itk.size(got)) != tuple(nsz):
                check('resample', False, (tag, 'size', tuple(itk.size(got)), nsz)); continue
            grids = np.meshgrid(*[np.arange(n) for n in nsz[::-1]], indexing='ij')
            inside = np.ones(nsz[::-1], bool)
            for k, g_ in enumerate(grids):
                axis = nd - 1 - k
                inside &= g_ * new[axis] / spacing[axis] <= size[axis] - 1 - 1e-6
            same('resample', tag + (nearest,), o('res'), w, tol=1.0001 if integer else 1e-3, region=inside)

    other = (arr >= np.percentile(arr, 70)).astype(np.uint8) * 1 + (arr >= np.percentile(arr, 90)).astype(np.uint8)
    first = mask + (arr >= np.percentile(arr, 85)).astype(np.uint8)
    a_, b_ = make(first, spacing, origin, q), make(other, spacing, origin, q)
    itk.imwrite(a_, str(o('l1'))); itk.imwrite(b_, str(o('l2')))
    so = op('compare', tag, ['compare', o('l1'), o('l2')], o)
    if so is not None:
        f = itk.LabelOverlapMeasuresImageFilter[UC].New(); f.SetSourceImage(a_); f.SetTargetImage(b_); f.Update()
        for line in so.strip().splitlines()[1:]:
            p = line.split()
            lab = int(p[0]); d, j = float(p[3]), float(p[4])
            check('compare', abs(d - f.GetDiceCoefficient(lab)) < 1e-3 and abs(j - f.GetJaccardCoefficient(lab)) < 1e-3, (tag, lab, d, f.GetDiceCoefficient(lab), j, f.GetJaccardCoefficient(lab)))
    so = op('stats', tag, ['info', '--stats', src], o)
    if so is not None:
        vals = {l.split(':')[0]: l.split(':', 1)[1].strip() for l in so.splitlines() if ':' in l}
        st = itk.StatisticsImageFilter[type(img)].New(img); st.Update()
        for k, v in [('min', st.GetMinimum()), ('max', st.GetMaximum()), ('mean', st.GetMean()), ('sd', st.GetSigma())]:
            check('stats', abs(float(vals[k]) - v) <= 1e-3 * max(1, abs(v)), (tag, k, vals[k], v))

print('checks', total, 'failed', sum(map(len, results.values())))
for k, v in results.items():
    print('==', k, len(v))
    for d in v[:3]: print('  ', d)
sys.exit(1 if results else 0)
