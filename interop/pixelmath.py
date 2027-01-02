"""Compares itk-rust's math, comparison, noise, colour, and intensity filters
with ITK.

usage: pixelmath.py RUNNER WORKDIR, where RUNNER is the `run_pixelmath` example.

The one difference that runs through everything: ITK converts a computed value
to an integer pixel type by truncating (or wrapping, outside the range), while
itk-rust rounds and saturates. So the oracle for most operations is ITK run in
`double`, converted here with itk-rust's rule; where ITK is also wrapped for the
same types, the script checks separately that truncating the oracle gives ITK's
own integer result, which shows the conversion is the only difference.
"""
import pathlib
import subprocess
import sys

import numpy as np
import itk

# So that `python -I`, which leaves the script's directory off the path, finds
# common.py; appended, so that this file never shadows the standard `math`.
sys.path.append(str(pathlib.Path(__file__).resolve().parent))

from common import Check

# The images are tiny: ITK's thread pool only gets in its own way, badly so on
# a busy machine.
itk.MultiThreaderBase.SetGlobalDefaultNumberOfThreads(1)

check = Check()
rng = check.rng

# ITK's Python package has no signed 8-bit image, so i8 is left to the Rust tests.
ALL = [np.uint8, np.uint16, np.int16, np.uint32, np.int32, np.float32, np.float64]
MAIN = [np.uint8, np.int16, np.uint16, np.float32, np.float64]
# Types ITK's Python package instantiates these filters for.
WRAPPED = [np.uint8, np.int16, np.uint16, np.float32, np.float64]
SIZES = {2: [23, 17], 3: [13, 11, 7]}


def is_int(t):
    return np.issubdtype(t, np.integer)


def name_of(t):
    return {np.uint8: "u8", np.int8: "i8", np.uint16: "u16", np.int16: "i16",
            np.uint32: "u32", np.int32: "i32", np.float32: "f32", np.float64: "f64"}[t]


def convert(values, t):
    """itk-rust's conversion: round half away from zero, saturate, NaN to 0."""
    v = np.asarray(values, dtype=np.float64)
    if is_int(t):
        info = np.iinfo(t)
        r = np.sign(v) * np.floor(np.abs(v) + 0.5)
        r = np.where(np.isnan(r), 0.0, r)
        return np.clip(r, info.min, info.max).astype(t)
    with np.errstate(over="ignore"):
        return v.astype(t)


def data(t, size, low=None, high=None):
    """Random pixels with zeros and extremes mixed in, as a NumPy array."""
    shape = size[::-1]
    if is_int(t):
        info = np.iinfo(t)
        lo = max(info.min, -200) if low is None else low
        hi = min(info.max, 250) if high is None else high
        a = rng.integers(lo, hi + 1, shape).astype(t)
        if low is None:
            flat = a.ravel()
            flat[:6] = [0, 1, info.max, info.min, info.max // 2, 3]
    else:
        lo = -20.0 if low is None else low
        hi = 120.0 if high is None else high
        a = rng.uniform(lo, hi, shape).astype(t)
        if low is None:
            flat = a.ravel()
            flat[:6] = [0.0, 1.0, -1.0, 0.5, -2.5, 1000.25]
    return a


def geometry(nd):
    direction, _ = np.linalg.qr(rng.normal(size=(nd, nd)))
    return dict(spacing=rng.uniform(0.4, 3.0, nd), origin=rng.uniform(-50, 50, nd), direction=direction)


def image(array, g):
    return check.image(array.dtype.type, list(array.shape[::-1]), array=array, **g)


def pixels(x):
    return np.array(itk.array_from_image(x))


def placed(name, got, like):
    """The output sits where the input does."""
    ok = tuple(itk.size(got)) == tuple(itk.size(like))
    ok = ok and np.allclose(np.array(got.GetSpacing()), np.array(like.GetSpacing()), atol=1e-5)
    ok = ok and np.allclose(np.array(got.GetOrigin()), np.array(like.GetOrigin()), atol=1e-5)
    ok = ok and np.allclose(itk.array_from_matrix(got.GetDirection()), itk.array_from_matrix(like.GetDirection()), atol=1e-5)
    check.expect(name + " geometry", ok, (tuple(got.GetOrigin()), tuple(like.GetOrigin())))


# This ITK build (Apple arm64) fuses a multiply and an add into one rounding:
# a*a + b*b and (max - min)*s + min are then a unit in the last place from the
# plain expressions itk-rust evaluates. That shows only in double output.
FUSED = 4 * float(np.finfo(np.float64).eps)


def fused(op, out):
    ops = ("binary_magnitude", "ternary_magnitude", "ternary_magnitude_squared", "sigmoid")
    return dict(tol=FUSED, relative=True) if op in ops and out == np.float64 else {}


def ours(name, operation, arrays, g, want, want_type, tag, tol=0.0, relative=False, **options):
    """Runs the runner on the arrays and compares with want."""
    inputs = [image(a, g) for a in arrays]
    result = check.run(name, operation, [check.path(i) for i in inputs], **options)
    if result is None:
        return None
    got = result[0]
    check.expect(name + " type", pixels(got).dtype == want_type, (tag, pixels(got).dtype, want_type))
    check.compare(name, got, want, tol=tol, relative=relative, tag=tag)
    placed(name, got, inputs[0])
    return result


def run_itk(filter_name, arrays, g, **options):
    inputs = [image(a, g) for a in arrays]
    return pixels(getattr(itk, filter_name + "_image_filter")(*inputs, **options))


def native(name, filter_name, arrays, g, oracle, tag, **options):
    """Where ITK wraps the same types, its integer result is the oracle truncated."""
    t = arrays[0].dtype.type
    if t not in WRAPPED:
        return
    got = run_itk(filter_name, arrays, g, **options)
    if is_int(t):
        info = np.iinfo(t)
        finite = np.isfinite(oracle)
        inside = finite & (oracle > info.min - 1) & (oracle < info.max + 1)
        want = np.trunc(np.where(inside, oracle, 0)).astype(t)
        bad = int(((got != want) & inside).sum())
    else:
        want = convert(oracle, t)
        bad = int((~((got == want) | (np.isnan(got) & np.isnan(want)))).sum())
    check.expect(name + " ITK native", bad == 0, (tag, bad, "of", got.size))


# ---- one image -------------------------------------------------------------

UNARY = ["abs", "square", "sqrt", "exp", "log", "log10", "sin", "cos", "tan",
         "asin", "acos", "atan", "bounded_reciprocal", "round", "exp_negative"]
# Filters ITK wraps for floating point input only.
REAL_ONLY = {"sin", "cos", "tan", "atan", "round"}

for op in UNARY:
    for t in ALL:
        for nd in (2, 3):
            size, g = SIZES[nd], geometry(nd)
            if op in ("asin", "acos") and not is_int(t):
                a = data(t, size, -1.2, 1.2)
            else:
                a = data(t, size)
            if op == "bounded_reciprocal" and not is_int(t):
                a.ravel()[2] = -0.75  # -1 would divide by zero, tested below
            kw = {"factor": 0.03} if op == "exp_negative" else {}
            with np.errstate(all="ignore"):
                oracle = run_itk(op, [a.astype(np.float64)], g, **kw)
            for out in {t, np.float32, np.float64}:
                ours(op, op, [a], g, convert(oracle, out), out, (name_of(t), name_of(out), nd),
                     out=name_of(out), **kw)
            if not (op in REAL_ONLY and is_int(t)) and op != "round":
                native(op, op, [a], g, oracle, (name_of(t), nd), **kw)

# ITK's Round goes through an int for float pixels; itk-rust keeps the value.
g = geometry(2)
big = np.array([[3e9, -3e9, 2.5, -2.5, -0.4, 8388609.0]], np.float32)
ours("round large", "round", [big], g, np.array([[3e9, -3e9, 3, -2, 0, 8388609]], np.float32), np.float32, "f32")

# Poles: ITK and itk-rust agree in floating point.
poles = np.array([[-1.0, 0.0, -0.0, np.inf]], np.float64)
for op in ("bounded_reciprocal", "log", "sqrt"):
    with np.errstate(all="ignore"):
        ours(op + " poles", op, [poles], g, run_itk(op, [poles], g), np.float64, "f64")

for t in ALL:
    for nd in (2, 3):
        size, g = SIZES[nd], geometry(nd)
        a = data(t, size)
        a.ravel()[10:20] = 0
        want = (a == 0).astype(np.uint8)
        ours("not", "not", [a], g, want, np.uint8, (name_of(t), nd))
        if t in WRAPPED:
            check.expect("not ITK", bool((run_itk("not", [a], g) == want).all()), name_of(t))

for t in MAIN:
    for nd in (2, 3):
        size, g = SIZES[nd], geometry(nd)
        a = data(t, size)
        for alpha, beta, lo, hi in ((1.0, 0.0, 0.0, 1.0), (17.5, 40.0, -3.0, 250.0), (-8.0, 30.0, 10.0, 200.0)):
            d = a.astype(np.float64)
            oracle = pixels(itk.sigmoid_image_filter(image(d, g), alpha=alpha, beta=beta, output_minimum=lo, output_maximum=hi))
            out = t if not is_int(t) or lo >= np.iinfo(t).min else np.float32
            ours("sigmoid", "sigmoid", [a], g, convert(oracle, out), out, (name_of(t), alpha, nd),
                 alpha=alpha, beta=beta, min=lo, max=hi, out=name_of(out), **fused("sigmoid", out))

# ---- two and three images --------------------------------------------------

def pair(t, size):
    a, b = data(t, size), data(t, size)
    b.ravel()[:6] = 0
    b.ravel()[6:12] = a.ravel()[6:12]
    return a, b


def oracle_of(filter_name, arrays, g, **kw):
    with np.errstate(all="ignore"):
        return run_itk(filter_name, [a.astype(np.float64) for a in arrays], g, **kw)


for t in ALL:
    for nd in (2, 3):
        size, g = SIZES[nd], geometry(nd)
        a, b = pair(t, size)
        x, y = a.astype(np.float64), b.astype(np.float64)
        tag = (name_of(t), nd)

        # These compute in double: compare after conversion.
        for op, kw in (("atan2", {}), ("binary_magnitude", {}), ("pow", {}), ("squared_difference", {}),
                       ("weighted_add", {"alpha": 0.3})):
            if op == "pow":
                aa, bb = data(t, size, 0, 9), data(t, size, 0, 4)
            else:
                aa, bb = a, b
            oracle = oracle_of(op, [aa, bb], g, **kw)
            for out in {t, np.float32, np.float64}:
                ours(op, op, [aa, bb], g, convert(oracle, out), out, (*tag, name_of(out)), out=name_of(out),
                     **fused(op, out), **kw)
            if op not in ("atan2", "weighted_add"):
                native(op, op, [aa, bb], g, oracle, tag, **kw)

        # Earlier itk-filter functions: saturating where ITK wraps.
        for op, f in (("add", lambda p, q: p + q), ("subtract", lambda p, q: p - q),
                      ("multiply", lambda p, q: p * q), ("absolute_difference", lambda p, q: np.abs(p - q))):
            if t in (np.uint32, np.int32):
                continue  # ITK's add of two 32-bit integers is covered by the others
            with np.errstate(all="ignore"):
                want = convert(f(x, y), t)
            ours(op, op, [a, b], g, want, t, tag)
            if t in WRAPPED:
                itk_name = "absolute_value_difference" if op == "absolute_difference" else op
                got = run_itk(itk_name, [a, b], g)
                if is_int(t):
                    info = np.iinfo(t)
                    inside = (f(x, y) >= info.min) & (f(x, y) <= info.max)
                else:
                    inside = np.ones(a.shape, bool)
                check.expect(op + " ITK in range", bool((got[inside] == want[inside]).all()), tag)

        # Same type in ITK too: compare exactly.
        if t in WRAPPED:
            for op in ("divide", "maximum", "minimum", "constrained_value_addition", "constrained_value_difference"):
                want = run_itk(op, [a, b], g)
                extra = {"out": name_of(t)} if op.startswith("constrained") else {}
                ours(op, op, [a, b], g, want, t, tag, **extra)
        if is_int(t) and t in WRAPPED:
            ours("modulus", "modulus", [a, b], g, run_itk("modulus", [a, b], g), t, tag)
            for op in ("and", "or", "xor"):
                ours(op, op, [a, b], g, run_itk(op, [a, b], g), t, tag)

        # Types ITK does not wrap, and filters it does not wrap: NumPy.
        zero = y == 0
        highest = np.iinfo(t).max if is_int(t) else np.finfo(t).max
        with np.errstate(all="ignore"):
            quotient = x / np.where(zero, 1, y)
        if t not in WRAPPED:
            ours("divide", "divide", [a, b], g, np.where(zero, highest, np.trunc(quotient)).astype(t), t, tag)
            ours("modulus", "modulus", [a, b], g,
                 np.where(zero, highest, np.fmod(x, np.where(zero, 1, y))).astype(t), t, tag)
            for op, f in (("and", np.bitwise_and), ("or", np.bitwise_or), ("xor", np.bitwise_xor)):
                ours(op, op, [a, b], g, f(a, b), t, tag)
            ours("maximum", "maximum", [a, b], g, np.maximum(a, b), t, tag)
            ours("minimum", "minimum", [a, b], g, np.minimum(a, b), t, tag)
            for op, f in (("constrained_value_addition", x + y), ("constrained_value_difference", x - y)):
                ours(op, op, [a, b], g, convert(f, t), t, tag)

        c = data(t, size)
        for op in ("ternary_add", "ternary_magnitude", "ternary_magnitude_squared"):
            oracle = oracle_of(op, [a, b, c], g)
            for out in {t, np.float32, np.float64}:
                ours(op, op, [a, b, c], g, convert(oracle, out), out, (*tag, name_of(out)), out=name_of(out),
                     **fused(op, out))
            if t == np.float32:
                # ITK computes these in float for float images; itk-rust
                # computes in double, so only the last bits can differ.
                theirs = run_itk(op, [a, b, c], g)
                result = ours(op + " f32", op, [a, b, c], g, theirs, t, tag, tol=2.0 ** -22,
                              relative=True, out="f32")
        d = data(t, size)
        oracle = oracle_of("nary_add", [a, b, c, d], g)
        for out in {t, np.float32, np.float64}:
            ours("nary_add", "nary_add", [a, b, c, d], g, convert(oracle, out), out, (*tag, name_of(out)), out=name_of(out))
        if t in WRAPPED:
            ours("nary_maximum", "nary_maximum", [a, b, c, d], g, run_itk("nary_maximum", [a, b, c, d], g), t, tag)

# Where ITK takes a floating point divisor to be zero, and what maximum,
# minimum, and the constrained operations do with NaN and infinity.
g = geometry(2)
for t, divisors in ((np.float32, [1.18e-8, 1.19e-8, 1.2e-8, -1.19e-8, -1.2e-8, 1e-30, -0.0, 2.0]),
                    (np.float64, [2.2e-17, 2.22e-17, 2.23e-17, -2.22e-17, -2.23e-17, 1e-300, -0.0, 2.0])):
    b = np.array([divisors], t)
    a = np.ones_like(b)
    ours("divide near zero", "divide", [a, b], g, run_itk("divide", [a, b], g), t, name_of(t))
    a = np.array([[np.nan, 1.0, np.inf, -np.inf, np.nan, 2.0, np.inf, -np.inf]], t)
    b = np.array([[1.0, np.nan, 1.0, 1.0, np.nan, 0.0, np.inf, np.inf]], t)
    for op in ("maximum", "minimum", "constrained_value_addition", "constrained_value_difference", "divide"):
        ours(op + " special", op, [a, b], g, run_itk(op, [a, b], g), t, name_of(t))
    ours("nary_maximum special", "nary_maximum", [a, b], g, run_itk("nary_maximum", [a, b], g), t, name_of(t))

# ---- vector filters taken as separate component images ---------------------

def vector_image(components, g):
    nd = components[0].ndim
    n = len(components)
    kind = itk.Image[itk.CovariantVector[itk.F, n], nd]
    out = kind.New()
    out.SetRegions(list(components[0].shape[::-1]))
    out.Allocate()
    itk.array_view_from_image(out)[:] = np.stack(components, axis=-1)
    out.CopyInformation(image(components[0], g))
    return out


for nd in (2, 3):
    size, g = SIZES[nd], geometry(nd)
    parts = [data(np.float32, size, -3.0, 3.0) for _ in range(nd)]
    vectors = vector_image(parts, g)
    for op, itk_name in (("vector_magnitude", "VectorMagnitudeImageFilter"), ("edge_potential", "EdgePotentialImageFilter")):
        f = getattr(itk, itk_name)[type(vectors), itk.Image[itk.F, nd]].New(vectors)
        f.Update()
        # ITK's vector norm is accumulated in double, as here.
        ours(op, op, parts, g, pixels(f.GetOutput()), np.float32, nd, tol=0.0)

# RGB to luminance. ITK truncates 0.30 R + 0.59 G + 0.11 B computed with
# rounding error, so it can fall one short of a whole value.
r, gr, bl = (data(np.uint8, [300, 200], 0, 255) for _ in range(3))
g = geometry(2)
weighted = 30 * r.astype(int) + 59 * gr.astype(int) + 11 * bl.astype(int)
ours("rgb_to_luminance", "rgb_to_luminance", [r, gr, bl], g, ((weighted + 50) // 100).astype(np.uint8), np.uint8, "u8")
rgb = itk.Image[itk.RGBPixel[itk.UC], 2].New()
rgb.SetRegions([300, 200])
rgb.Allocate()
itk.array_view_from_image(rgb)[:] = np.stack([r, gr, bl], axis=-1)
f = itk.RGBToLuminanceImageFilter[type(rgb), itk.Image[itk.UC, 2]].New(rgb)
f.Update()
short = weighted // 100 - pixels(f.GetOutput()).astype(int)
check.expect("rgb_to_luminance ITK", bool(((short == 0) | ((short == 1) & (weighted % 100 == 0))).all()),
             np.unique(short))

# ---- masking and intensity mapping -----------------------------------------

for t in MAIN:
    for m in (np.uint8, np.int16, np.uint16):
        for nd in (2, 3):
            size, g = SIZES[nd], geometry(nd)
            a = data(t, size)
            mask = data(m, size, max(np.iinfo(m).min, -2), 2)
            for masking, outside in ((0, 0), (2, 7)):
                tag = (name_of(t), name_of(m), masking, nd)
                x, mk = image(a, g), image(mask, g)
                for op, cls in (("mask_with_value", itk.MaskImageFilter), ("mask_negated", itk.MaskNegatedImageFilter)):
                    f = cls[type(x), type(mk), type(x)].New()
                    f.SetInput(x)
                    f.SetMaskImage(mk)
                    f.SetMaskingValue(masking)
                    f.SetOutsideValue(outside)
                    f.Update()
                    want = pixels(f.GetOutput())
                    ours(op, op, [a, mask], g, want, t, tag, masking_value=masking, outside=outside)
                    if op == "mask_with_value" and masking == 0:
                        ours("mask", "mask", [a, mask], g, want, t, tag, outside=outside)

for t in MAIN:
    for nd in (2, 3):
        size, g = SIZES[nd], geometry(nd)
        tag = (name_of(t), nd)
        a = data(t, size, 0 if is_int(t) else -5.0, 100 if is_int(t) else 100.0)
        x = a.astype(np.float64)

        low, high = (10, 80)
        want = pixels(itk.clamp_image_filter(image(a, g), bounds=(low, high)))
        ours("clamp", "clamp", [a], g, want, t, tag, low=low, high=high)
        f = itk.InvertIntensityImageFilter.New(image(a, g))
        f.SetMaximum(100)
        f.Update()
        ours("invert", "invert", [a], g, convert(100.0 - x, t), t, tag, maximum=100)

        shift, scale = 3.25, 1.7
        want = convert((x + shift) * scale, t)
        ours("shift_scale", "shift_scale", [a], g, want, t, tag, shift=shift, scale=scale)
        got = pixels(itk.shift_scale_image_filter(image(a, g), shift=shift, scale=scale))
        if is_int(t):
            exact = (x + shift) * scale
            inside = (exact <= np.iinfo(t).max) & (exact >= np.iinfo(t).min)
            check.expect("shift_scale ITK truncates", bool((got[inside] == np.trunc(exact[inside])).all()), tag)
        else:
            check.expect("shift_scale ITK", bool((got == want).all()), tag)

        # Existing normalize returns f32; ITK computes (x - mean) * (1 / sigma)
        # where itk-rust divides, so the last bit can differ.
        want = pixels(itk.normalize_image_filter(image(x, g))).astype(np.float32)
        ours("normalize", "normalize", [a], g, want, np.float32, tag, tol=2.0 ** -22, relative=True)

        # Rescale and window truncate in ITK; check through double output.
        d = image(x, g)
        oracle = pixels(itk.rescale_intensity_image_filter(d, output_minimum=0.0, output_maximum=255.0))
        ours("rescale_intensity", "rescale_intensity", [a], g, oracle.astype(np.float64), np.float64, tag,
             tol=1e-10, out="f64", min=0, max=255)
        oracle = pixels(itk.intensity_windowing_image_filter(d, window_minimum=20.0, window_maximum=60.0,
                                                               output_minimum=0.0, output_maximum=255.0))
        ours("intensity_window", "intensity_window", [a], g, oracle.astype(np.float64), np.float64, tag,
             tol=1e-10, out="f64", min=0, max=255, center=40, width=40)

        for out in (np.float32, np.float64):
            positive = data(t, size, 0, 100)
            for constant in (1.0, 2500.0):
                if is_int(t):
                    # ITK would truncate the divisor to the integer type.
                    p = positive.astype(np.float64)
                    want = convert(p / convert(p.sum() / constant, out).astype(np.float64), out)
                    tol = 0.0
                else:
                    if t != out:
                        continue
                    want = pixels(itk.normalize_to_constant_image_filter(image(positive, g), constant=constant))
                    tol = 0.0
                ours("normalize_to_constant", "normalize_to_constant", [positive], g, want, out,
                     (*tag, constant, name_of(out)), tol=tol, constant=constant, out=name_of(out))

# Histogram matching, which ITK wraps for float and double. The two compute the
# same expressions; a C++ compiler may fuse a multiply and add, so allow a few
# units in the last place.
for trial in range(40):
    t = np.float32 if trial % 2 == 0 else np.float64
    nd = 2 if trial % 4 < 2 else 3
    size, g = SIZES[nd], geometry(nd)
    other, h = [int(v) + 3 for v in SIZES[nd]], geometry(nd)
    kind = trial % 5
    if kind == 0:
        a, b = rng.normal(100, 30, size[::-1]).astype(t), rng.gamma(2, 50, other[::-1]).astype(t)
    elif kind == 1:
        a, b = rng.integers(0, 20, size[::-1]).astype(t), rng.integers(-50, 1000, other[::-1]).astype(t)
    elif kind == 2:
        a, b = rng.uniform(-1, 1, size[::-1]).astype(t), (rng.uniform(0, 1, other[::-1]) ** 3).astype(t)
    elif kind == 3:
        a, b = rng.normal(100, 30, size[::-1]).astype(t), np.full(other[::-1], 7.0, t)
    else:
        a, b = np.full(size[::-1], 0.1, t), rng.normal(5, 1, other[::-1]).astype(t)
    if kind == 4:
        a = np.full(size[::-1], 0.5, t)  # a value whose mean is exact
    levels, points, mean = int(rng.integers(1, 300)), int(rng.integers(1, 20)), bool(trial % 3)
    if trial < 4:
        levels, points, mean = 256, 1, True  # ITK's defaults
    src, ref = image(a, g), image(b, h)
    f = itk.HistogramMatchingImageFilter[type(src), type(src)].New()
    f.SetSourceImage(src)
    f.SetReferenceImage(ref)
    f.SetNumberOfHistogramLevels(levels)
    f.SetNumberOfMatchPoints(points)
    f.SetThresholdAtMeanIntensity(mean)
    f.Update()
    result = check.run("histogram_matching", "histogram_matching", [check.path(src), check.path(ref)],
                       levels=levels, match_points=points, threshold_at_mean=str(mean).lower())
    if result:
        check.compare("histogram_matching", result[0], f.GetOutput(), tol=4 * float(np.finfo(t).eps),
                      relative=True, tag=(name_of(t), kind, levels, points, mean, nd))

# A constant double image whose mean rounds to above it: ITK's result then
# depends on that rounding; itk-rust gives the reference maximum, as ITK does
# when the mean is exact.
g = geometry(2)
reference = data(np.float64, SIZES[2], -5.0, 20.0)
result = check.run("histogram_matching constant", "histogram_matching",
                   [check.path(image(np.full((17, 23), 0.1), g)), check.path(image(reference, g))])
if result:
    check.expect("histogram_matching constant", bool((pixels(result[0]) == reference.max()).all()),
                 (pixels(result[0])[0, 0], reference.max()))

# ---- comparison ------------------------------------------------------------

for t in MAIN:
    for nd in (2, 3):
        size, g = SIZES[nd], geometry(nd)
        a, b = data(t, size), data(t, size)
        for pattern in ([4] * nd, [2, 3, 5][:nd], [5, 2, 7][:nd], size):
            f = itk.CheckerBoardImageFilter.New(image(a, g))
            f.SetInput1(image(a, g))
            f.SetInput2(image(b, g))
            f.SetCheckerPattern([int(v) for v in pattern])
            f.Update()
            ours("checker_board", "checker_board", [a, b], g, pixels(f.GetOutput()), t,
                 (name_of(t), pattern), pattern=list(pattern))

        a = data(t, size, 0, 2) if is_int(t) else rng.integers(0, 3, size[::-1]).astype(t)
        b = data(t, size, 0, 2) if is_int(t) else rng.integers(-1, 2, size[::-1]).astype(t)
        for x, y in ((a, b), (a, a), (np.zeros_like(a), np.zeros_like(a))):
            f = itk.SimilarityIndexImageFilter.New(image(x, g), image(y, g))
            f.Update()
            result = check.run("similarity_index", "similarity_index",
                               [check.path(image(x, g)), check.path(image(y, g))])
            if result:
                got = float(result[1])
                check.expect("similarity_index", abs(got - f.GetSimilarityIndex()) < 1e-14,
                             (name_of(t), got, f.GetSimilarityIndex()))

for trial in range(24):
    nd = 2 if trial % 2 == 0 else 3
    t = np.float32 if trial % 4 < 2 else np.float64
    size, g = SIZES[nd], geometry(nd)
    truth = rng.random(size[::-1]) < rng.uniform(0.1, 0.6)
    raters = int(rng.integers(2, 6))
    segs = [np.where(truth, rng.random(size[::-1]) < rng.uniform(0.6, 1), rng.random(size[::-1]) > rng.uniform(0.8, 1)).astype(t)
            for _ in range(raters)]
    limit = [None, None, 1, 3][trial % 4] if trial < 16 else None
    weight = [1.0, 0.6, 1.4][trial % 3]
    kind = itk.Image[itk.F if t == np.float32 else itk.D, nd]
    f = itk.STAPLEImageFilter[kind, kind].New()
    for i, s in enumerate(segs):
        f.SetInput(i, image(s, g))
    f.SetForegroundValue(1)
    f.SetConfidenceWeight(weight)
    if limit:
        f.SetMaximumIterations(limit)
    f.Update()
    options = dict(foreground=1, confidence_weight=weight, out=name_of(t))
    if limit:
        options["maximum_iterations"] = limit
    result = check.run("staple", "staple", [check.path(image(s, g)) for s in segs], **options)
    if result:
        lines = result[1].split("\n")
        tag = (trial, nd, name_of(t), limit, weight)
        # Fused multiply-adds (see above) accumulate over the iterations.
        check.compare("staple", result[0], f.GetOutput(), tol=4 * float(np.finfo(np.float32).eps)
                      if t == np.float32 else 1e-13, tag=tag)
        check.expect("staple iterations", int(lines[0]) == f.GetElapsedIterations(),
                     (tag, lines[0], f.GetElapsedIterations()))
        for line, get in ((lines[1], f.GetSensitivity), (lines[2], f.GetSpecificity)):
            got = [float(v) for v in line.split()]
            want = [get(i) for i in range(raters)]
            check.expect("staple rates", np.allclose(got, want, rtol=0, atol=1e-9), (tag, got, want))

# ---- colour ----------------------------------------------------------------
# itk-rust rounds colour components; ITK truncates. The formulas are written out
# here: truncated they must give ITK's output exactly, rounded ours.

def components(name, t):
    z, o = np.zeros_like(t), np.ones_like(t)
    return {
        "Red": (t, z, z), "Green": (z, t, z), "Blue": (z, z, t), "Grey": (t, t, t),
        "Hot": (63.0 / 26.0 * t - 1.0 / 13.0, 63.0 / 26.0 * t - 11.0 / 13.0, 4.5 * t - 3.5),
        "Cool": (t, 1.0 - t, o), "Spring": (o, t, 1.0 - t), "Summer": (t, 0.5 * t + 0.5, 0.4 * o),
        "Autumn": (o, t, z), "Winter": (z, t, 1.0 - 0.5 * t), "Copper": (1.2 * t, 0.8 * t, 0.5 * t),
        "Jet": tuple(1.5 - np.abs(3.95 * (t - c)) for c in (0.7460, 0.492, 0.2385)),
        "HSV": (np.abs(5.0 * (t - 0.5)) - 5.0 / 6.0, 11.0 / 6.0 - np.abs(5.0 * (t - 11.0 / 30.0)),
                11.0 / 6.0 - np.abs(5.0 * (t - 19.0 / 30.0))),
        "OverUnder": (np.where(t == 1, 1.0, np.where(t == 0, 0.0, t)), np.where((t == 0) | (t == 1), 0.0, t),
                      np.where(t == 0, 1.0, np.where(t == 1, 0.0, t))),
    }[name]


colormaps = itk.ScalarToRGBColormapImageFilterEnums
for colormap in ["Red", "Green", "Blue", "Grey", "Hot", "Cool", "Spring", "Summer", "Autumn", "Winter",
                 "Copper", "Jet", "HSV", "OverUnder"]:
    for t in MAIN:
        for nd, extrema in ((2, True), (3, True), (2, False)):
            if not extrema and not is_int(t):
                continue  # ITK then spans the float type's positive values only
            size, g = ([61, 53], geometry(2)) if nd == 2 else (SIZES[3], geometry(3))
            a = data(t, size, 0 if t == np.uint8 else -30 if not t == np.uint16 else 0, 220)
            x = image(a, g)
            f = itk.ScalarToRGBColormapImageFilter[type(x), itk.Image[itk.RGBPixel[itk.UC], nd]].New(x)
            f.SetColormap(getattr(colormaps, "RGBColormapFilter_" + colormap))
            f.SetUseInputImageExtremaForScaling(extrema)
            f.Update()
            theirs = pixels(f.GetOutput())
            v = a.astype(np.float64)
            low, high = (v.min(), v.max()) if extrema else (float(np.iinfo(t).min), float(np.iinfo(t).max))
            u = np.clip((v - low) / (high - low), 0, 1)
            for channel, c in enumerate(components(colormap, u)):
                c = np.clip(c, 0, 1) * 255.0
                tag = (colormap, name_of(t), nd, extrema, channel)
                # A fused multiply-add can tip a component that is exactly a
                # whole number to the other side of the truncation.
                gap = np.abs(theirs[..., channel] - np.trunc(c))
                whole = np.abs(c - np.round(c)) < 1e-9
                check.expect("colormap formula is ITK's", bool(((gap == 0) | (whole & (gap == 1))).all()),
                             (tag, int((gap != 0).sum())))
                options = dict(colormap=colormap, channel=channel)
                if not extrema:
                    options.update(low=low, high=high)
                ours("colormap", "colormap", [a], g, convert(c, np.uint8), np.uint8, tag, **options)

# A constant image, and NaN: ITK's black (or the map's fixed components).
for colormap in ("Grey", "Cool", "Summer", "OverUnder"):
    for a in (np.full((3, 4), 5.0, np.float32), np.array([[np.nan, 0.0, 1.0, 0.25]], np.float32)):
        g = geometry(2)
        x = image(a, g)
        f = itk.ScalarToRGBColormapImageFilter[type(x), itk.Image[itk.RGBPixel[itk.UC], 2]].New(x)
        f.SetColormap(getattr(colormaps, "RGBColormapFilter_" + colormap))
        f.Update()
        theirs = pixels(f.GetOutput())
        for channel in range(3):
            # Rounding may add one where a component is not exact in 8 bits.
            result = check.run("colormap special", "colormap", [check.path(x)], colormap=colormap, channel=channel)
            if result:
                diff = pixels(result[0]).astype(int) - theirs[..., channel].astype(int)
                # The first pixel is NaN, or constant: ITK's value exactly.
                check.expect("colormap special", bool(((diff == 0) | (diff == 1)).all() and diff[0, 0] == 0),
                             (colormap, channel, pixels(result[0]).tolist(), theirs[..., channel].tolist()))

for t in (np.uint8, np.int16, np.uint16):
    for nd in (2, 3):
        size, g = [19, 13] if nd == 2 else SIZES[3], geometry(nd)
        labels = data(t, size, max(np.iinfo(t).min, -40), 100)
        x = image(labels, g)
        for background in (0, 3):
            f = itk.LabelToRGBImageFilter[type(x), itk.Image[itk.RGBPixel[itk.UC], nd]].New(x)
            f.SetBackgroundValue(background)
            f.Update()
            theirs = pixels(f.GetOutput())
            for channel in range(3):
                ours("label_to_rgb", "label_to_rgb", [labels], g, theirs[..., channel], np.uint8,
                     (name_of(t), background, channel), background_value=background, channel=channel)

        grey = data(np.uint8, size, 0, 255)
        positive = data(t, size, 0, 40)
        positive.ravel()[:8] = 0
        colours = []
        for channel in range(3):
            # The label colour, from ITK's own label_to_rgb.
            p = image(positive, g)
            f = itk.LabelToRGBImageFilter[type(p), itk.Image[itk.RGBPixel[itk.UC], nd]].New(p)
            f.Update()
            colours.append(pixels(f.GetOutput())[..., channel].astype(np.float64))
        for opacity in (0.0, 0.3, 0.5, 0.77, 1.0):
            gi, li = image(grey, g), image(positive, g)
            f = itk.LabelOverlayImageFilter[type(gi), type(li), itk.Image[itk.RGBPixel[itk.UC], nd]].New(gi)
            f.SetLabelImage(li)
            f.SetOpacity(opacity)
            f.Update()
            theirs = pixels(f.GetOutput())
            for channel in range(3):
                v = np.where(positive == 0, grey.astype(np.float64),
                             (1.0 - opacity) * grey.astype(np.float64) + opacity * colours[channel])
                tag = (name_of(t), opacity, channel, nd)
                # ITK computes the blend with its own rounding error before
                # truncating, so it may be one below an exact whole value.
                gap = np.trunc(v + 1e-9) - theirs[..., channel]
                whole = np.abs(v - np.round(v)) < 1e-9
                check.expect("label_overlay formula is ITK's", bool(((gap == 0) | (whole & (gap == 1))).all()),
                             (tag, np.unique(gap)))
                ours("label_overlay", "label_overlay", [grey, positive], g, convert(v, np.uint8), np.uint8, tag,
                     opacity=opacity, channel=channel)

# ---- noise -----------------------------------------------------------------
# The random streams differ, so compare distributions: a two sample
# Kolmogorov-Smirnov statistic between the two outputs, at a level that fails
# by chance about once in 100000 runs, and the fractions of changed pixels.

def ks(a, b):
    a, b = np.sort(a.ravel()), np.sort(b.ravel())
    at = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, at, "right") / a.size - np.searchsorted(b, at, "right") / b.size).max()
    return float(d), 2.47 * float(np.sqrt((a.size + b.size) / (a.size * b.size)))


def noise(op, t, value, nd, tag, **kw):
    size = [300, 300] if nd == 2 else [45, 44, 46]
    g = geometry(nd)
    a = np.full(size[::-1], value, t)
    theirs = run_itk(op, [a], g, seed=11, **kw)
    x = image(a, g)
    path = check.path(x)
    first = check.run(op, op, [path], seed=11, **kw)
    again = check.run(op, op, [path], seed=11, **kw)
    other = check.run(op, op, [path], seed=12, **kw)
    if not (first and again and other):
        return
    got = pixels(first[0])
    check.expect(op + " type", got.dtype == t, tag)
    placed(op, first[0], x)
    same = pixels(again[0])
    check.expect(op + " repeatable", bool(((got == same) | (np.isnan(got) & np.isnan(same))).all()), tag)
    if np.unique(theirs).size > 1:
        check.expect(op + " seeded", bool((got != pixels(other[0])).any()), tag)
    d, limit = ks(got.astype(np.float64), theirs.astype(np.float64))
    check.expect(op + " distribution", d <= limit, (tag, d, limit))


for nd in (2, 3):
    for t in MAIN:
        tag = (name_of(t), nd)
        noise("additive_gaussian_noise", t, 100, nd, tag)
        noise("additive_gaussian_noise", t, 100, nd, tag, mean=-7.0, standard_deviation=12.0)
        noise("additive_gaussian_noise", t, 3, nd, tag, standard_deviation=10.0)  # clipped for unsigned
        noise("salt_and_pepper_noise", t, 100, nd, tag)
        noise("salt_and_pepper_noise", t, 100, nd, tag, probability=0.3)
        noise("shot_noise", t, 3, nd, tag)
        noise("shot_noise", t, 30, nd, tag)
        noise("shot_noise", t, 120, nd, tag)
        noise("shot_noise", t, 100, nd, tag, scale=0.1)
        noise("shot_noise", t, 0, nd, tag)
        noise("speckle_noise", t, 100, nd, tag)
        noise("speckle_noise", t, 100, nd, tag, standard_deviation=0.1)
        noise("speckle_noise", t, 100, nd, tag, standard_deviation=2.0)
    noise("shot_noise", np.float32, -20, nd, ("negative", nd))

# A standard deviation of zero leaves the image as it is. ITK is not run: its
# gamma sampler does not return for it.
g = geometry(2)
still = data(np.int16, SIZES[2])
ours("speckle_noise none", "speckle_noise", [still], g, still, np.int16, "std 0", standard_deviation=0, seed=1)

# Values a pixel type cannot go beyond, and NaN: as ITK.
g = geometry(2)
special = np.array([[np.inf, -np.inf, np.nan]], np.float32)
for op in ("additive_gaussian_noise", "speckle_noise"):
    result = check.run(op + " special", op, [check.path(image(special, g))], seed=1)
    if result:
        check.compare(op + " special", result[0], run_itk(op, [special], g, seed=1), tag="inf and NaN")

# ---- refusals --------------------------------------------------------------

def refused(name, operation, arrays, geometries, **options):
    inputs = [check.path(image(a, g)) for a, g in zip(arrays, geometries)]
    args = [check.runner, operation, str(check.path()), *map(str, inputs)]
    for key, value in options.items():
        args += ["--" + key.replace("_", "-"), str(value)]
    done = subprocess.run(args, capture_output=True, text=True)
    check.expect("refused " + name, done.returncode == 1 and "panick" not in done.stderr,
                 (done.returncode, done.stderr[:200]))


a = data(np.float32, SIZES[2])
g, h = geometry(2), geometry(2)
for op in ("maximum", "atan2", "ternary_add", "nary_add", "vector_magnitude", "similarity_index",
           "mask_negated", "checker_board", "staple"):
    refused("grid " + op, op, [a, a, a], [g, h, g], pattern="4,4")
refused("checker pattern 0", "checker_board", [a, a], [g, g], pattern="0,4")
refused("checker pattern large", "checker_board", [a, a], [g, g], pattern="99,4")
refused("checker pattern length", "checker_board", [a, a], [g, g], pattern="4")
refused("normalize zero sum", "normalize_to_constant", [np.array([[1.0, -1.0]], np.float32)], [g])
refused("staple all foreground", "staple", [np.ones((3, 3), np.float32)] * 2, [g, g])
refused("noise deviation", "additive_gaussian_noise", [a], [g], standard_deviation=-1)
refused("probability", "salt_and_pepper_noise", [a], [g], probability=2)
refused("shot scale", "shot_noise", [a], [g], scale=0)
refused("levels", "histogram_matching", [a, a], [g, g], levels=0)
refused("non-finite", "histogram_matching", [np.array([[np.nan, 1.0]], np.float32)] * 2, [g, g])
refused("opacity", "label_overlay", [data(np.uint8, SIZES[2])] * 2, [g, g], opacity=2)

check.finish()
