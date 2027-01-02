"""Compares the morphology, connected component, region growing, and watershed
functions of itk-segmentation with ITK.

    python -I -B morphology.py RUNNER WORKDIR

RUNNER is the built `run_morphology` example.
"""
import itertools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import itk

from common import Check, TYPES

# The connected opening filters warn about degenerate seeds, which are tested.
itk.Object.SetGlobalWarningDisplay(False)

check = Check(seed=7)
rng = check.rng

SIZES = [(23, 19), (13, 11, 9)]
SHAPES = ["ball", "box", "cross", "ball_parametric"]


def arr(image):
    return itk.array_from_image(image)


def like(array, image):
    """An ITK image holding array on the grid of image."""
    out = itk.image_from_array(np.ascontiguousarray(array))
    out.CopyInformation(image)
    return out


def kernel(shape, radius):
    element = itk.FlatStructuringElement[len(radius)]
    r = [int(v) for v in radius]
    if shape == "ball":
        return element.Ball(r)
    if shape == "ball_parametric":
        return element.Ball(r, True)
    if shape == "box":
        return element.Box(r)
    return element.Cross(r)


def joined(values):
    return ",".join(str(int(v)) for v in values)


def seeds(points):
    return ";".join(joined(p) for p in points)


unwrapped = set()


def pair(name, marker, mask, **settings):
    """A two-input ITK filter, or None where ITK has no such type wrapped."""
    try:
        f = getattr(itk, name)[type(mask), type(mask)].New()
    except (KeyError, itk.TemplateTypeError):
        unwrapped.add((name, str(type(mask).__name__)))
        return None
    f.SetMarkerImage(marker)
    f.SetMaskImage(mask)
    for key, value in settings.items():
        getattr(f, "Set" + key)(value)
    f.Update()
    return f.GetOutput()


def build(name, image):
    """An ITK filter reading image, whatever output type is wrapped for it."""
    nd = image.GetImageDimension()
    for output in (type(image), itk.Image[itk.UC, nd], itk.Image[itk.US, nd], itk.Image[itk.SS, nd]):
        try:
            return getattr(itk, name)[type(image), output].New(image)
        except (KeyError, itk.TemplateTypeError):
            pass
    try:
        return getattr(itk, name)[type(image)].New(image)
    except (KeyError, itk.TemplateTypeError):
        unwrapped.add((name, type(image).__name__))
        return None


def basic(name, image, element):
    """ITK's neighbourhood-scanning algorithm, which its box elements skip in
    favour of line decompositions."""
    f = getattr(itk, name)[type(image), type(image), type(element)].New(image)
    f.SetKernel(element)
    f.SetAlgorithm(0)
    f.Update()
    return f.GetOutput()


def renumbered(labels):
    """A label image numbered from 1 without gaps, in the same order."""
    a = arr(labels)
    order = {v: k + 1 for k, v in enumerate(v for v in np.unique(a) if v)}
    out = np.array([order.get(v, 0) for v in a.ravel()], np.uint32).reshape(a.shape)
    return like(out, labels)


def mask_of(image, value=1):
    """The pixels of an ITK output that hold value, as a mask of 0 and 1."""
    return like((arr(image) == value).astype(np.uint8), image)


def noise(dtype, size, levels=None, spread=None):
    """A random array, blocky enough to have plateaus when levels is small."""
    shape = size[::-1]
    if levels:
        values = rng.integers(0, levels, shape)
    else:
        values = rng.integers(0, spread or 200, shape)
    if dtype == np.int16:
        values = values * 3 - 100
    if dtype == np.float32:
        values = values / 4.0 - 7.0
    return values.astype(dtype)


def smooth(dtype, size, levels):
    """Random values averaged over neighbours, then quantised: wide flat zones."""
    a = rng.random(size[::-1])
    for axis in range(a.ndim):
        a = (a + np.roll(a, 1, axis) + np.roll(a, -1, axis)) / 3
    a = np.round((a - a.min()) / (a.max() - a.min()) * levels)
    if dtype == np.int16:
        a = a * 5 - 20
    if dtype == np.float32:
        a = a / 2 - 3
    return a.astype(dtype)


def images(dtype, size):
    """Noise, plateaus, and a smooth field, each with random geometry."""
    yield "noise", check.image(dtype, size)
    yield "plateau", check.image(dtype, size, array=noise(dtype, size, levels=4))
    yield "smooth", check.image(dtype, size, array=smooth(dtype, size, 8))


def run(name, operation, inputs, **options):
    return check.run(name, operation, inputs, **options)


def same(name, operation, paths, want, tag, **options):
    done = run(name, operation, paths, **options)
    if done is not None:
        check.compare(name, done[0], want, tag=tag)
    return done


# ---------------------------------------------------------------- structuring
# elements: the dilation of single bright pixels shows the element's shape.
for radius in [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (7, 7), (1, 3), (4, 2), (6, 1), (0, 4), (9, 5),
               (1, 1, 1), (2, 2, 2), (3, 3, 3), (5, 5, 5), (3, 2, 1), (1, 4, 2), (6, 2, 3), (0, 2, 3)]:
    size = tuple(2 * r + 5 for r in radius)
    a = np.zeros(size[::-1], np.uint8)
    a[tuple(s // 2 for s in size[::-1])] = 200
    image = check.image(np.uint8, size, array=a)
    path = check.path(image)
    for shape in SHAPES:
        element = kernel(shape, radius)
        if shape == "box" and 0 in radius:
            # ITK decomposes a box into lines, and with a zero radius the
            # result can be all zeros.
            want = basic("GrayscaleDilateImageFilter", image, element)
        else:
            want = itk.grayscale_dilate_image_filter(image, kernel=element)
        if shape == "ball_parametric" and 0 in radius and any(radius):
            # With a zero axis ITK builds only the centre pixel; here the
            # ellipsoid in the other axes remains. It holds ITK's.
            done = run("structuring element", "dilate", [path], shape=shape, radius=radius)
            if done is not None:
                got, theirs = arr(done[0]), arr(want)
                ok = np.count_nonzero(theirs) == 1 and np.all(got >= theirs) and np.count_nonzero(got) > 1
                check.expect("structuring element flat", ok, (radius, np.count_nonzero(theirs), np.count_nonzero(got)))
            continue
        same("structuring element", "dilate", [path], want, (shape, radius), shape=shape, radius=radius)

# ---------------------------------------------------------------- grayscale
FILTERS = {
    "dilate": itk.grayscale_dilate_image_filter,
    "erode": itk.grayscale_erode_image_filter,
    "opening": itk.grayscale_morphological_opening_image_filter,
    "closing": itk.grayscale_morphological_closing_image_filter,
    "gradient": itk.morphological_gradient_image_filter,
    "white_top_hat": itk.white_top_hat_image_filter,
    "black_top_hat": itk.black_top_hat_image_filter,
}
for dtype, size in itertools.product(TYPES, SIZES):
    image = check.image(dtype, size)
    path = check.path(image)
    radii = [(1,) * len(size), (2, 3, 1)[: len(size)], (4, 1, 2)[: len(size)]]
    for shape, radius in itertools.product(SHAPES[:3], radii):
        k = kernel(shape, radius)
        for name, function in FILTERS.items():
            want = function(image, kernel=k)
            if name == "gradient" and dtype == np.int16:
                # Values here are small, so nothing wraps.
                pass
            same(name, name, [path], want, (dtype.__name__, size, shape, radius), shape=shape, radius=radius)

# An element wider than the image.
image = check.image(np.int16, (7, 5))
path = check.path(image)
for shape in SHAPES[:3]:
    for name, function in FILTERS.items():
        element = kernel(shape, (9, 8))
        # ITK's line decomposition of a box wider than the image returns the
        # padding value everywhere; its scanning algorithm does not.
        if shape == "box" and name in ("dilate", "erode"):
            want = basic(f"Grayscale{name.title()}ImageFilter", image, element)
        elif shape == "box" and name == "gradient":
            high = basic("GrayscaleDilateImageFilter", image, element)
            low = basic("GrayscaleErodeImageFilter", image, element)
            want = like(arr(high) - arr(low), image)
        else:
            want = function(image, kernel=element)
        same(name, name, [path], want, ("wide", shape), shape=shape, radius=(9, 8))

# ---------------------------------------------------------------- reconstruction
for dtype, size in itertools.product(TYPES, SIZES):
    for label, image in images(dtype, size):
        path = check.path(image)
        a = arr(image)
        tag = (dtype.__name__, size, label)
        # Markers below and above the mask.
        drop = noise(dtype, size, levels=3)
        drop = np.where(drop > np.median(drop), drop, np.median(drop)).astype(np.float64)
        drop = (drop - drop.min()) * 10
        low = np.where(rng.random(a.shape) < 0.1, a, a.min()).astype(dtype)
        high = np.where(rng.random(a.shape) < 0.1, a, a.max()).astype(dtype)
        near = np.maximum(a.astype(np.float64) - drop, float(a.min())).astype(dtype)
        for full in (0, 1):
            t = tag + (full,)
            for marker_array in (low, near):
                marker = like(marker_array, image)
                want = pair("ReconstructionByDilationImageFilter", marker, image, FullyConnected=bool(full))
                if want is not None:
                    same("reconstruction_by_dilation", "reconstruction_dilation", [check.path(marker), path], want, t, full=full)
                geodesic = pair("GrayscaleGeodesicDilateImageFilter", marker, image,
                                FullyConnected=bool(full), RunOneIteration=True)
                if geodesic is not None:
                    geodesic = arr(geodesic)
                    if full:
                        # Fully connected, ITK leaves the pixel itself out of
                        # its own neighbourhood; here it is always in it. (Its
                        # converged result differs from its reconstruction for
                        # the same reason.)
                        geodesic = np.maximum(geodesic, np.minimum(marker_array, a))
                    same("geodesic_dilate", "geodesic_dilate", [check.path(marker), path],
                         like(geodesic.astype(dtype), image), t, full=full)
            marker = like(high, image)
            want = pair("ReconstructionByErosionImageFilter", marker, image, FullyConnected=bool(full))
            if want is not None:
                same("reconstruction_by_erosion", "reconstruction_erosion", [check.path(marker), path], want, t, full=full)
            geodesic = pair("GrayscaleGeodesicErodeImageFilter", marker, image,
                            FullyConnected=bool(full), RunOneIteration=True)
            if geodesic is not None:
                geodesic = arr(geodesic)
                if full:
                    geodesic = np.minimum(geodesic, np.maximum(high, a))
                same("geodesic_erode", "geodesic_erode", [check.path(marker), path],
                     like(geodesic.astype(dtype), image), t, full=full)

            want = itk.grayscale_fillhole_image_filter(image, fully_connected=bool(full))
            same("fillhole", "fillhole", [path], want, t, full=full)
            want = itk.grayscale_grind_peak_image_filter(image, fully_connected=bool(full))
            same("grind_peak", "grind_peak", [path], want, t, full=full)

            h = {np.uint8: 2, np.int16: 7, np.uint16: 150, np.float32: 1.3}[dtype]
            if label != "noise":
                h = {np.uint8: 1, np.int16: 5, np.uint16: 2, np.float32: 0.5}[dtype]
            for name, function in (("h_maxima", itk.h_maxima_image_filter), ("h_minima", itk.h_minima_image_filter),
                                   ("h_convex", itk.h_convex_image_filter), ("h_concave", itk.h_concave_image_filter)):
                want = function(image, height=h, fully_connected=bool(full))
                same(name, name, [path], want, t + (h,), h=h, full=full)

            seed = [int(rng.integers(0, s)) for s in size]
            darkest = [int(v) for v in np.unravel_index(a.argmin(), a.shape)[::-1]]
            brightest = [int(v) for v in np.unravel_index(a.argmax(), a.shape)[::-1]]
            for point in (seed, darkest, brightest):
                want = itk.grayscale_connected_opening_image_filter(image, seed=point, fully_connected=bool(full))
                same("connected_opening", "connected_opening", [path], want, t + (point,), seed=point, full=full)
                want = itk.grayscale_connected_closing_image_filter(image, seed=point, fully_connected=bool(full))
                same("connected_closing", "connected_closing", [path], want, t + (point,), seed=point, full=full)

            q = [float(v) for v in np.quantile(a, [0.3, 0.6, 0.8, 0.95])]
            q = sorted(float(dtype(v)) for v in q)
            f = itk.DoubleThresholdImageFilter[type(image), type(image)].New(image)
            f.SetThreshold1(dtype(q[0]).item())
            f.SetThreshold2(dtype(q[1]).item())
            f.SetThreshold3(dtype(q[2]).item())
            f.SetThreshold4(dtype(q[3]).item())
            f.SetInsideValue(1)
            f.SetOutsideValue(0)
            f.SetFullyConnected(bool(full))
            f.Update()
            done = run("double_threshold", "double_threshold", [path], t=q, full=full)
            if done is not None:
                check.compare("double_threshold", done[0], mask_of(f.GetOutput()), tag=t)

            top = float(np.finfo(np.float32).max) if dtype == np.float32 else int(np.iinfo(dtype).max)
            for name, function, valued in (
                    ("regional_maxima", itk.regional_maxima_image_filter, itk.valued_regional_maxima_image_filter),
                    ("regional_minima", itk.regional_minima_image_filter, itk.valued_regional_minima_image_filter)):
                want = function(image, fully_connected=bool(full), foreground_value=top, background_value=0)
                done = run(name, name, [path], full=full)
                if done is not None:
                    check.compare(name, done[0], mask_of(want, top), tag=t)
                want = valued(image, fully_connected=bool(full))
                same("valued_" + name, "valued_" + name, [path], want, t, full=full)

        for shape, radius in (("box", (1,) * len(size)), ("ball", (2, 1, 1)[: len(size)]), ("cross", (1, 2, 1)[: len(size)])):
            k = kernel(shape, radius)
            for full, preserve in itertools.product((0, 1), (0, 1)):
                t = tag + (shape, radius, full, preserve)
                for name, function in (("opening_by_reconstruction", itk.opening_by_reconstruction_image_filter),
                                       ("closing_by_reconstruction", itk.closing_by_reconstruction_image_filter)):
                    want = function(image, kernel=k, fully_connected=bool(full), preserve_intensities=bool(preserve))
                    same(name, name, [path], want, t, shape=shape, radius=radius, full=full, preserve=preserve)

# A constant image: everything, or nothing, is an extremum.
for dtype in TYPES:
    image = check.image(dtype, (6, 5), array=np.full((5, 6), 9, dtype))
    path = check.path(image)
    for flat in (0, 1):
        for name, function in (("regional_maxima", itk.regional_maxima_image_filter),
                               ("regional_minima", itk.regional_minima_image_filter)):
            f = function(image, foreground_value=1, background_value=0, flat_is_maxima=bool(flat)) if "max" in name \
                else function(image, foreground_value=1, background_value=0, flat_is_minima=bool(flat))
            done = run(name, name, [path], flat=flat)
            if done is not None:
                check.compare(name, done[0], mask_of(f), tag=("constant", flat))
    for name in ("valued_regional_maxima", "valued_regional_minima"):
        want = getattr(itk, name + "_image_filter")(image)
        same(name, name, [path], want, "constant")

# ---------------------------------------------------------------- binary
for dtype, size in itertools.product(TYPES, SIZES):
    # Three values, so that pixels that are neither foreground nor background
    # are seen to be left alone.
    a = (smooth(np.uint8, size, 6) // 2).astype(dtype)
    image = check.image(dtype, size, array=a)
    path = check.path(image)
    fg, bg = 2, 0
    for shape, radius in (("ball", (1,) * len(size)), ("box", (2, 1, 1)[: len(size)]),
                          ("cross", (2, 2, 1)[: len(size)]), ("ball", (3, 2, 2)[: len(size)])):
        k = kernel(shape, radius)
        t = (dtype.__name__, size, shape, radius)
        options = dict(shape=shape, radius=radius, fg=fg, bg=bg)
        want = itk.binary_dilate_image_filter(image, kernel=k, foreground_value=fg, background_value=bg)
        same("binary_dilate", "binary_dilate", [path], want, t, **options)
        want = itk.binary_erode_image_filter(image, kernel=k, foreground_value=fg, background_value=bg)
        same("binary_erode", "binary_erode", [path], want, t, **options)
        want = itk.binary_morphological_opening_image_filter(
            image, kernel=k, foreground_value=fg, background_value=bg)
        same("binary_opening", "binary_opening", [path], want, t, **options)
        want = itk.binary_morphological_closing_image_filter(image, kernel=k, foreground_value=fg)
        same("binary_closing", "binary_closing", [path], want, t, **options)
        if dtype in (np.uint8, np.uint16):
            for full in (0, 1):
                f = itk.BinaryOpeningByReconstructionImageFilter[type(image), type(k)].New(image)
                f.SetKernel(k)
                f.SetForegroundValue(fg)
                f.SetBackgroundValue(bg)
                f.SetFullyConnected(bool(full))
                f.Update()
                same("binary_opening_by_reconstruction", "binary_opening_by_reconstruction", [path],
                     f.GetOutput(), t + (full,), full=full, **options)
                f = itk.BinaryClosingByReconstructionImageFilter[type(image), type(k)].New(image)
                f.SetKernel(k)
                f.SetForegroundValue(fg)
                f.SetFullyConnected(bool(full))
                f.Update()
                same("binary_closing_by_reconstruction", "binary_closing_by_reconstruction", [path],
                     f.GetOutput(), t + (full,), full=full, **options)

# ---------------------------------------------------------------- thinning and pruning (2D)
for trial in range(40):
    dtype = [np.uint8, np.uint16, np.float32][trial % 3]
    size = (int(rng.integers(2, 40)), int(rng.integers(2, 40)))
    if trial % 2:
        a = (rng.random(size[::-1]) < rng.uniform(0.3, 0.95)).astype(dtype)
    else:
        a = (smooth(np.uint8, size, 5) > 2).astype(dtype)
    image = check.image(dtype, size, array=a)
    path = check.path(image)
    t = (dtype.__name__, size, trial)
    # ITK's Python does not wrap thinning for float.
    integral = np.uint16 if dtype == np.float32 else dtype
    want = itk.binary_thinning_image_filter(like(a.astype(integral), image))
    done = run("thinning", "thinning", [path])
    if done is not None:
        check.compare("thinning", done[0], mask_of(like(arr(want), image)), tag=t)
        thin = arr(done[0]).astype(dtype)
        skeleton = like(thin, image)
        for n in (1, 3, 8):
            for source, source_path in ((image, path), (skeleton, check.path(skeleton))):
                want = itk.binary_pruning_image_filter(source, iteration=n)
                same("pruning", "pruning", [source_path], want, t + (n,), iterations=n)
    # Thinning reads any non-zero value as foreground.
    valued = like((a * 7).astype(dtype), image)
    want = itk.binary_thinning_image_filter(like((a * 7).astype(integral), image))
    done = run("thinning", "thinning", [check.path(valued)])
    if done is not None:
        check.compare("thinning", done[0], mask_of(like(arr(want), image)), tag=t + ("values",))

# ---------------------------------------------------------------- components
for dtype, size in itertools.product(TYPES, SIZES):
    label_type = itk.Image[itk.US, len(size)]
    a = (noise(np.uint8, size, levels=5) < 2).astype(np.uint8)
    mask = check.image(np.uint8, size, array=a)
    mask_path = check.path(mask)
    for full in (0, 1):
        t = (dtype.__name__, size, full)
        f = itk.ConnectedComponentImageFilter[type(mask), label_type].New(mask)
        f.SetFullyConnected(bool(full))
        f.Update()
        done = same("connected_component", "connected_component", [mask_path], f.GetOutput(), t, full=full)
        if done is not None:
            check.expect("connected_component count", int(done[1]) == f.GetObjectCount(), t)

        labels = like(arr(f.GetOutput()).astype(np.uint16 if dtype == np.float32 else dtype), mask)
        labels_path = check.path(labels)
        if dtype != np.float32:
            for minimum, sort in itertools.product((0, 2, 5), (0, 1)):
                r = itk.RelabelComponentImageFilter[type(labels), type(labels)].New(labels)
                r.SetMinimumObjectSize(minimum)
                r.SetSortByObjectSize(bool(sort))
                r.Update()
                done = same("relabel", "relabel", [labels_path], r.GetOutput(), t + (minimum, sort), min=minimum, sort=sort)
                if done is not None:
                    count, sizes = (done[1].split("\n") + [""])[:2]
                    want_sizes = [int(v) for v in r.GetSizeOfObjectsInPixels()][: r.GetNumberOfObjects()]
                    got_sizes = [int(v) for v in sizes.split(",") if v]
                    check.expect("relabel count", int(count) == r.GetNumberOfObjects(), t + (minimum, sort))
                    if sort:
                        check.expect("relabel sizes", got_sizes == want_sizes, t + (got_sizes[:8], want_sizes[:8]))
                    else:
                        # ITK lists the sizes in its own order when not sorting.
                        check.expect("relabel sizes", sorted(got_sizes) == sorted(want_sizes), t + (minimum, sort))

        values = smooth(dtype, size, 10)
        image = check.image(dtype, size, array=values)
        path = check.path(image)
        # ITK's Python does not wrap this filter for float: give it the same
        # field scaled to whole numbers, and the threshold scaled alike.
        scale = 2 if dtype == np.float32 else 1
        whole = like((values * 2 + 6).astype(np.uint8), image) if dtype == np.float32 else image
        masked = like(a.astype(dtype), image)
        masked_path = check.path(masked)
        for threshold in (0, 1, 6):
            f = itk.ScalarConnectedComponentImageFilter[type(whole), label_type].New(whole)
            f.SetDistanceThreshold(int(threshold))
            f.SetFullyConnected(bool(full))
            f.Update()
            done = run("scalar_connected_component", "scalar_connected_component", [path],
                       threshold=threshold / scale, full=full)
            if done is not None:
                # ITK leaves gaps where provisional labels merged; the same
                # pixels are grouped, and numbered in the same order.
                check.compare("scalar_connected_component", done[0], renumbered(f.GetOutput()), tag=t + (threshold,))
            f = itk.ScalarConnectedComponentImageFilter[type(whole), label_type].New(whole)
            f.SetDistanceThreshold(int(threshold))
            f.SetFullyConnected(bool(full))
            f.SetMaskImage(like(a.astype(np.uint8 if dtype == np.float32 else dtype), image))
            f.Update()
            done = run("scalar_connected_component mask", "scalar_connected_component",
                       [path, masked_path], threshold=threshold / scale, full=full)
            if done is not None:
                check.compare("scalar_connected_component mask", done[0], renumbered(f.GetOutput()), tag=t + (threshold,))

# ---------------------------------------------------------------- region growing
for dtype, size in itertools.product(TYPES, SIZES):
    nd = len(size)
    for label, image in images(dtype, size):
        path = check.path(image)
        a = arr(image)
        t = (dtype.__name__, size, label)
        points = [[int(rng.integers(0, s)) for s in size] for _ in range(3)]
        corner = [0] * nd
        for chosen in ([points[0]], [corner], points):
            for radius in (0, 1, (2, 1, 1)[:nd]):
                radius = [radius] * nd if isinstance(radius, int) else list(radius)
                q = np.quantile(a, [0.05, 0.9])
                lower, upper = dtype(q[0]).item(), dtype(q[1]).item()
                f = build("NeighborhoodConnectedImageFilter", image)
                if f is None:
                    continue
                for p in chosen:
                    f.AddSeed(p)
                f.SetRadius(radius)
                f.SetLower(lower)
                f.SetUpper(upper)
                f.SetReplaceValue(1)
                f.Update()
                done = run("neighborhood_connected", "neighborhood_connected", [path],
                           seeds=seeds(chosen), lower=lower, upper=upper, radius=radius)
                if done is not None:
                    check.compare("neighborhood_connected", done[0], mask_of(f.GetOutput()), tag=t + (radius, chosen))
            for multiplier, iterations, radius in ((2.5, 4, 1), (1.0, 0, 1), (1.3, 1, 2), (0.7, 5, 1), (0.0, 2, 1)):
                f = build("ConfidenceConnectedImageFilter", image)
                if f is None:
                    continue
                for p in chosen:
                    f.AddSeed(p)
                f.SetMultiplier(multiplier)
                f.SetNumberOfIterations(iterations)
                f.SetInitialNeighborhoodRadius(radius)
                f.SetReplaceValue(1)
                f.Update()
                tag = t + (multiplier, iterations, radius, chosen)
                if not np.isfinite(f.GetVariance()):
                    # The statistics came from a region of one pixel: ITK
                    # divides 0 by 0, and returns nothing, or for integer
                    # pixels whatever a NaN threshold converts to. Here that
                    # variance is 0, so the seeds stay in the region.
                    done = run("confidence_connected one pixel", "confidence_connected", [path], seeds=seeds(chosen),
                               multiplier=multiplier, iterations=iterations, radius=radius)
                    if done is not None:
                        got = arr(done[0])
                        ok = np.all(got >= arr(f.GetOutput())) and all(got[tuple(p[::-1])] == 1 for p in chosen)
                        check.expect("confidence_connected one pixel", ok, tag)
                    continue
                done = run("confidence_connected", "confidence_connected", [path], seeds=seeds(chosen),
                           multiplier=multiplier, iterations=iterations, radius=radius)
                if done is not None:
                    check.compare("confidence_connected", done[0], mask_of(f.GetOutput()), tag=tag)
                    mean, variance = map(float, done[1].split())
                    ok = np.isclose(mean, f.GetMean(), rtol=1e-9, atol=1e-9) and np.isclose(
                        variance, f.GetVariance(), rtol=1e-9, atol=1e-7)
                    check.expect("confidence_connected statistics", ok, tag + (mean, f.GetMean(), variance, f.GetVariance()))
        # Isolated connected: both directions, several tolerances.
        flat = a.ravel()
        for trial in range(6):
            one, two = (int(v) for v in rng.choice(flat.size, 2, replace=False))
            find_upper = trial % 2 == 0
            if (flat[one] > flat[two]) == find_upper:
                one, two = two, one
            first = [int(v) for v in np.unravel_index(one, a.shape)[::-1]]
            second = [int(v) for v in np.unravel_index(two, a.shape)[::-1]]
            firsts, others = [first], [second]
            if trial >= 4:
                firsts.append([int(rng.integers(0, s)) for s in size])
                others.append([int(rng.integers(0, s)) for s in size])
            tolerance = [1, 1, 3, 2, 1, 1][trial]
            if dtype == np.float32:
                tolerance = tolerance / 16
            limits = {}
            if trial >= 2:
                limits = dict(lower=dtype(a.min()).item(), upper=dtype(a.max()).item())
            f = build("IsolatedConnectedImageFilter", image)
            if f is None:
                continue
            for p in firsts:
                f.AddSeed1(p)
            for p in others:
                f.AddSeed2(p)
            if limits:
                f.SetLower(limits["lower"])
                f.SetUpper(limits["upper"])
            f.SetIsolatedValueTolerance(int(tolerance) if dtype != np.float32 else tolerance)
            f.SetFindUpperThreshold(find_upper)
            f.SetReplaceValue(1)
            f.Update()
            tag = t + (firsts, others, find_upper, tolerance, limits)
            done = run("isolated_connected", "isolated_connected", [path], seeds1=seeds(firsts), seeds2=seeds(others),
                       tolerance=tolerance, find_upper=int(find_upper), **limits)
            if done is not None:
                check.compare("isolated_connected", done[0], mask_of(f.GetOutput()), tag=tag)
                value, failed = done[1].split()
                check.expect("isolated_connected value", np.isclose(float(value), float(f.GetIsolatedValue()), rtol=1e-6, atol=0),
                             tag + (value, f.GetIsolatedValue()))
                check.expect("isolated_connected failed", bool(int(failed)) == f.GetThresholdingFailed(), tag)

# ---------------------------------------------------------------- watersheds
for dtype, size in itertools.product(TYPES, SIZES + [(31, 29)]):
    label_type = itk.Image[itk.US, len(size)]
    for label, image in images(dtype, size):
        path = check.path(image)
        a = arr(image)
        markers = np.zeros(a.shape, np.uint16)
        for k in range(1, 7):
            where = tuple(int(rng.integers(0, s)) for s in a.shape)
            markers[where] = k
        # Also a marker wider than a pixel.
        markers[tuple(slice(0, 2) for _ in a.shape)] = 7
        marker_image = like(markers, image)
        marker_path = check.path(marker_image)
        span = float(a.max()) - float(a.min())
        for full, line in itertools.product((0, 1), (0, 1)):
            t = (dtype.__name__, size, label, full, line)
            f = itk.MorphologicalWatershedFromMarkersImageFilter[type(image), label_type].New()
            f.SetInput1(image)
            f.SetInput2(marker_image)
            f.SetFullyConnected(bool(full))
            f.SetMarkWatershedLine(bool(line))
            f.Update()
            same("watershed_from_markers", "watershed_markers", [path, marker_path], f.GetOutput(), t, full=full, line=line)
            for level in (0, span * 0.1, span * 0.3):
                level = float(int(level)) if dtype != np.float32 else float(np.float32(level))
                f = itk.MorphologicalWatershedImageFilter[type(image), label_type].New(image)
                f.SetLevel(int(level) if dtype != np.float32 else level)
                f.SetFullyConnected(bool(full))
                f.SetMarkWatershedLine(bool(line))
                f.Update()
                same("morphological_watershed", "watershed", [path], f.GetOutput(), t + (level,),
                     level=level, full=full, line=line)

# ---------------------------------------------------------------- four dimensions
size = (7, 6, 5, 4)
for dtype in (np.uint8, np.int16):
    image = check.image(dtype, size, array=smooth(dtype, size, 6))
    path = check.path(image)
    t = (dtype.__name__, size)
    for shape, radius in (("ball", (1, 1, 1, 1)), ("box", (1, 2, 0, 1)), ("cross", (2, 1, 1, 1))):
        element = kernel(shape, radius)
        for name in ("dilate", "erode"):
            want = basic(f"Grayscale{name.title()}ImageFilter", image, element)
            same(name + " 4D", name, [path], want, t + (shape,), shape=shape, radius=radius)
    for full in (0, 1):
        want = itk.grayscale_fillhole_image_filter(image, fully_connected=bool(full))
        same("fillhole 4D", "fillhole", [path], want, t, full=full)
        f = itk.MorphologicalWatershedImageFilter[type(image), itk.Image[itk.US, 4]].New(image)
        f.SetFullyConnected(bool(full))
        f.Update()
        same("watershed 4D", "watershed", [path], f.GetOutput(), t, full=full)
        mask = like((arr(image) > arr(image).mean()).astype(np.uint8), image)
        f = itk.ConnectedComponentImageFilter[type(mask), itk.Image[itk.US, 4]].New(mask)
        f.SetFullyConnected(bool(full))
        f.Update()
        same("connected_component 4D", "connected_component", [check.path(mask)], f.GetOutput(), t, full=full)

if unwrapped:
    print("not wrapped in ITK's Python, so not compared:", sorted(unwrapped))
check.finish()
